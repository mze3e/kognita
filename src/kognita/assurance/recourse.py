"""Authenticated owner ingress for conventional-channel complaints.

The institution retains the sensitive records and signed packets. The chain
binds their digests and the exact trust roots used at verification time.
"""
from datetime import timedelta
from typing import Annotated, Literal

from pydantic import Field, AwareDatetime, StringConstraints
from sqlmodel import select, update

from kognita.assurance.records import Record, emit, events, owner
from kognita.assurance.trust import verify_record
from kognita.canonical import canonical_hash
from kognita.memory import _same_person
from kognita.models import Agent, EvidenceEvent, Interaction, InteractionLink, as_utc, utcnow
from kognita.vocabulary import EventType

Digest = Annotated[str, StringConstraints(pattern=r'^[a-f0-9]{64}$', max_length=64)]


class Handoff(Record):
    """Owner-bound external references and role-specific verification keys."""
    client_digest: Digest
    complaint: Digest
    interaction_id: str
    decision_sequence: int
    output: Digest
    model: Digest
    approver: Digest
    reviewer: str
    system: str


class Review(Record):
    """Authorized review of one specific evidenced complaint."""
    issuer: str
    issued_at: AwareDatetime
    expires_at: AwareDatetime
    handoff_hash: Digest
    client_digest: Digest
    complaintOf: Digest
    complaintResolution: Literal['corrected', 'overridden']
    reviewedAt: AwareDatetime
    reason: Digest
    correction: Digest


class Disposition(Record):
    """Independent case-system confirmation bound to the full signed review."""
    issuer: str
    issued_at: AwareDatetime
    expires_at: AwareDatetime
    review_hash: Digest
    client_digest: Digest
    complaintOf: Digest
    complaintResolution: Literal['corrected', 'overridden']
    reviewedAt: AwareDatetime
    redress_minor: Annotated[int, Field(strict=True, ge=0)] | None = None
    currency: Annotated[str, StringConstraints(pattern=r'^[A-Z]{3}$')] | None = None


def _locked_rows(session, name, actor_id):
    # Serialize case transitions per registered workload until caller commit.
    session.exec(update(Agent).where(Agent.name == name).values(name=Agent.name))
    owner(session, name, actor_id)
    return events(session, name, _verify_empty=True)


def _enrolled(session, name, actor, case, principal):
    """The host enrolls both roles outside the workload administration API."""
    import json
    import os
    from kognita.signing import _crypto, _key_id
    forbidden = [actor, principal, *session.exec(select(Agent.name)).all()]
    if (_same_person(case.reviewer, case.system) or any(
            not role.strip() or any(_same_person(role, item) for item in forbidden)
            for role in (case.reviewer, case.system))):
        raise ValueError('independent reviewer and case system required')
    try:
        policy = json.loads(os.environ["KOGNITA_RECOURSE_KEYS"])[name]
        keys = (policy["reviewers"][case.reviewer], policy["systems"][case.system])
        serialization, _, public = _crypto()
        loaded = [serialization.load_pem_public_key(key.encode()) for key in keys]
        if not all(isinstance(key, public) for key in loaded) or _key_id(loaded[0]) == _key_id(loaded[1]):
            raise ValueError('duplicate or unsupported role key')
        return keys
    except Exception as exc:
        raise ValueError('independent institutional enrollment required') from exc


def _original(session, name, case):
    decision = session.exec(select(EvidenceEvent).where(
        EvidenceEvent.sequence == case.decision_sequence,
        EvidenceEvent.event_type == EventType.POLICY_DECISION)).one_or_none()
    interaction = session.get(Interaction, case.interaction_id, populate_existing=True)
    if (not decision or decision.payload['envelope']['agent_name'] != name
            or not interaction or not interaction.client_id.strip()
            or canonical_hash(interaction.client_id) != case.client_digest
            or not session.exec(select(InteractionLink).where(
                InteractionLink.interaction_id == case.interaction_id,
                InteractionLink.correlation_id == decision.correlation_id)).first()):
        raise ValueError('unlinked decision')
    envelope = decision.payload['envelope']
    ref = envelope.get('delegation_id')
    issued = session.exec(select(EvidenceEvent).where(
        EvidenceEvent.event_type == EventType.POLICY_CHANGE,
        EvidenceEvent.correlation_id == f'authority:{ref}',
        EvidenceEvent.sequence < decision.sequence)).all()
    if not ref or not any(
            event.payload.get('action') == 'DELEGATION_ISSUED'
            and event.payload.get('grantee') == name
            and event.payload['body'].get('human') == envelope['principal']
            and event.payload['body'].get('client') == interaction.client_id
            for event in issued):
        raise ValueError('unlinked client')
    return decision


def handoff(session, name, case: Handoff, *, actor_id, evidence):
    """Register one owner-authorized case against a verified original decision."""
    rows = _locked_rows(session, name, actor_id)
    if any(r.payload['action'] == 'CASE_HANDOFF' and
           r.payload['body']['case']['complaint'] == case.complaint for r in rows):
        raise ValueError('already registered complaint')
    decision = _original(session, name, case)
    keys = _enrolled(session, name, actor_id, case, decision.payload['envelope']['principal'])
    return emit(session, evidence, name, 'CASE_HANDOFF', {
        'trust_digest': canonical_hash(list(keys)),
        'case': case.model_dump(mode='json'), 'decision_hash': decision.event_hash,
    }, actor_id=actor_id)


def resolve(session, name, review, disposition, *, actor_id, evidence):
    """Verify both role signatures before recording historical disposition."""
    rows = _locked_rows(session, name, actor_id)
    at = utcnow()
    try:
        digest = review['document']['body']['handoff_hash']
    except (KeyError, TypeError) as exc:
        raise ValueError('missing handoff') from exc
    if any(r.payload['action'] == 'CASE_RESOLVED' and
           r.payload['body']['handoff_hash'] == digest for r in rows):
        raise ValueError('already resolved')
    row = next((r for r in rows if r.event_hash == digest
                and r.payload['action'] == 'CASE_HANDOFF'), None)
    if not row or row.actor_id != actor_id:
        raise ValueError('unknown handoff or changed owner')
    case = Handoff.model_validate(row.payload['body']['case'])
    decision = _original(session, name, case)
    keys = _enrolled(session, name, actor_id, case, decision.payload['envelope']['principal'])
    if (row.payload['body']['trust_digest'] != canonical_hash(list(keys))
            or row.payload['body']['decision_hash'] != decision.event_hash
            or decision.sequence >= row.sequence):
        raise ValueError('changed enrollment or decision')
    human = verify_record(review, Review, {case.reviewer: keys[0]}, at)
    system = verify_record(disposition, Disposition, {case.system: keys[1]}, at)
    if (human.client_digest != case.client_digest or system.client_digest != case.client_digest
            or any(packet.expires_at - packet.issued_at > timedelta(days=30)
                   for packet in (human, system))
            or review['document']['key_id'] == disposition['document']['key_id']
            or system.review_hash != canonical_hash(review)
            or system.complaintOf != case.complaint or human.complaintOf != case.complaint
            or system.complaintResolution != human.complaintResolution
            or system.reviewedAt != human.reviewedAt
            or not as_utc(row.recorded_at) <= human.reviewedAt <= human.issued_at <= system.issued_at
            or (system.redress_minor is not None and not system.currency)):
        raise ValueError('independent matching disposition required')
    return emit(session, evidence, name, 'CASE_RESOLVED', {
        'handoff_hash': digest, 'review_hash': system.review_hash,
        'disposition_hash': canonical_hash(disposition),
        'reviewedAt': human.reviewedAt.isoformat(), 'resolution': human.complaintResolution,
        'reason': human.reason, 'correction': human.correction,
    }, actor_id=actor_id)


def cases(rows):
    """Return case-level historical status from the verified report snapshot."""
    resolved = {r.payload['body']['handoff_hash']: r.sequence for r in rows
                if r.payload['action'] == 'CASE_RESOLVED'}
    return [{'handoff': r.sequence, 'disposition': resolved.get(r.event_hash),
             'status': 'verified' if r.event_hash in resolved else 'unknown'}
            for r in rows if r.payload['action'] == 'CASE_HANDOFF']
