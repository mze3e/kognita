"""Regulated approvals — the human step, bound to what was actually reviewed.

An approval is issued against an ``envelope_hash``, never against a tool name or
a subject id. That hash covers the envelope, the resolved attributes and the
checks, so an approval granted for "discuss product A with client B from
Singapore" cannot be replayed for the same tool from a different location: any
change produces a different hash and no matching approval.
"""

from __future__ import annotations

from datetime import datetime, timedelta
from typing import Sequence

from sqlmodel import Session, select

from kognita.evidence import EvidenceWriter
from kognita.models import Approval, _ApprovalContinuation, as_utc, utcnow
from kognita.vocabulary import ActorType, ApprovalStatus, Classification, EventType



# The queue placeholder for an approval nobody has picked up. It is not a
# signature: a grant that names it is refused.

_UNASSIGNED_APPROVER = "Unassigned (duty desk)"

class ApprovalError(Exception):
    """An approval could not be transitioned as requested."""


def _release_hold(session, approval, evidence, at):
    from kognita.models import GovernanceDecision, _BlastUsage
    decision = session.get(GovernanceDecision, approval.decision_id)
    row = session.get(_BlastUsage, decision.request_id) if decision else None
    if row is not None:
        evidence = evidence or EvidenceWriter(session.get_bind(), clock=lambda: at)
        evidence.emit(session, correlation_id=row.request_id,
            event_type=EventType.APPROVAL, actor_id="governance-pdp",
            payload={"action": "BLAST_RADIUS_HOLD_RELEASED", "citation": "S4-USAGE",
                     "approval_id": approval.id, "request_id": row.request_id})
        session.delete(row)
        session.flush()


def _expire_holds(session, agent_name, evidence, at):
    rows = session.exec(select(_ApprovalContinuation).where(
        _ApprovalContinuation.agent_name == agent_name,
        _ApprovalContinuation.expires_at <= at,
        _ApprovalContinuation.consumed == False).limit(10001)).all()
    for row in rows:
        approval = session.get(Approval, row.approval_id)
        if approval.status in (ApprovalStatus.PENDING, ApprovalStatus.MARKED):
            approval.status = ApprovalStatus.EXPIRED
            approval.decided_at = at
            session.add(approval)
        _release_hold(session, approval, evidence, at)
        row.consumed = True
        session.add(row)
    session.flush()


def _exact_hold(evaluation):
    """Whether a retry keeps the pending approval instead of opening another."""
    from kognita.vocabulary import CheckResult
    envelope = evaluation.envelope
    return bool((envelope.tool == "model_call" and envelope.arguments.get("_governed_run"))
                or evaluation.attributes.get("_signed_tool_run")
                or any(c.check == "KOGNOS-WRITE" and c.result == CheckResult.PASS for c in evaluation.checks))


def _resume(session, evaluation, evidence, at):
    """Atomically spend an exact, live approval; all other checks still apply."""
    from dataclasses import replace
    from sqlalchemy import update
    from kognita.vocabulary import Outcome, CheckResult
    from kognita.envelope import Check
    if evaluation.outcome != Outcome.HUMAN_APPROVAL:
        return evaluation
    if _exact_hold(evaluation):
        # Acquire SQLite's writer reservation even when the first hold
        # does not exist yet. Keep it through record() and checkpointing.
        session.execute(update(_ApprovalContinuation).where(
            _ApprovalContinuation.envelope_hash == evaluation.envelope_hash
        ).values(consumed=_ApprovalContinuation.consumed).execution_options(synchronize_session=False))
    row = session.get(_ApprovalContinuation, evaluation.envelope_hash, populate_existing=True)
    if row is None:
        return evaluation
    approval = session.get(Approval, row.approval_id)
    expiry = as_utc(approval.expires_at)
    live = approval.status == ApprovalStatus.APPROVED and (expiry is None or expiry > at)
    if approval.status in (ApprovalStatus.PENDING, ApprovalStatus.MARKED) and (expiry is None or expiry > at):
        return evaluation
    if not live:
        _release_hold(session, approval, evidence, at)
    spent = session.execute(update(_ApprovalContinuation).where(
        _ApprovalContinuation.envelope_hash == row.envelope_hash,
        _ApprovalContinuation.consumed == False).values(consumed=True)
        .execution_options(synchronize_session=False)) if live else None
    allowed = live and spent.rowcount == 1
    check = Check(check="APPROVAL-CONTINUATION", regime="INTERNAL",
                  citation="APPROVAL-CONTINUATION",
                  result=CheckResult.PASS if allowed else CheckResult.FAIL)
    evidence.emit(session, correlation_id=evaluation.request_id,
        event_type=EventType.APPROVAL, actor_id="governance-pdp",
        payload={"action": "CONTINUED" if allowed else "WITHHELD",
                 "approval_id": approval.id, "envelope_hash": evaluation.envelope_hash,
                 "citation": check.citation})
    return replace(evaluation, outcome=Outcome.ALLOW if allowed else Outcome.DENY,
                   checks=evaluation.checks + (check,))


def open_approval(
    session: Session,
    *,
    decision_id: int,
    envelope_hash: str,
    scope: str,
    evidence: EvidenceWriter,
    correlation_id: str,
    ttl: timedelta = timedelta(hours=48),
    approver_name: str = _UNASSIGNED_APPROVER,
    requester_id: str = "",
    approver_id: str | None = None,
    proposal_id: int | None = None,
    confirmation_required: bool = False,
    now: datetime | None = None,
) -> Approval:
    """Open a pending approval with optional two-signature gating (ADR 0006).

    Args:
        decision_id: The decision this approval guards
        envelope_hash: Hash of the envelope (tamper-evident binding)
        scope: Approval scope (e.g., "LOCAL", "GLOBAL")
        evidence: Evidence writer for recording this event
        correlation_id: Correlation ID for tracing
        ttl: Time-to-live for this approval (default 48 hours)
        approver_name: Deprecated; use approver_id instead
        requester_id: Who requested this approval (ADR 0006)
        approver_id: Who will approve/confirm (may differ from requester)
        proposal_id: Proposal this approval grants (ADR 0007)
        confirmation_required: If True, requires two signatures (mark, then confirm)
        now: Current time (for testing)
    """
    at = now or utcnow()
    approval = Approval(
        decision_id=decision_id,
        envelope_hash=envelope_hash,
        approver_name=approver_name,
        requester_id=requester_id,
        approver_id=approver_id,
        proposal_id=proposal_id,
        scope=scope,
        status=ApprovalStatus.PENDING,
        confirmation_status=ApprovalStatus.PENDING if confirmation_required else None,
        created_at=at,
        expires_at=at + ttl,
    )
    session.add(approval)
    session.flush()
    evidence.emit(
        session,
        correlation_id=correlation_id,
        event_type=EventType.APPROVAL,
        actor_id="governance-pdp",
        payload={
            "action": "OPENED",
            "approval_id": approval.id,
            "envelope_hash": envelope_hash,
            "scope": scope,
            "requester_id": requester_id,
            "approver_id": approver_id,
            "confirmation_required": confirmation_required,
        },
    )
    return approval


def _transition(
    session: Session,
    approval: Approval,
    *,
    status: ApprovalStatus,
    approver_name: str,
    reason: str | None,
    evidence: EvidenceWriter,
    correlation_id: str,
    now: datetime | None = None,
) -> Approval:
    """Single-signature approval transition, and rejection of a marked approval.

    A MARKED two-signature approval can be rejected. It cannot be granted here:
    that second signature is :func:`confirm`.
    """
    approver_name = _identity(approver_name)
    at = now or utcnow()
    if approval.status == ApprovalStatus.MARKED:
        if status != ApprovalStatus.REJECTED:
            raise ApprovalError(
                f"approval {approval.id} is MARKED; confirm() is the second signature"
            )
    elif approval.status != ApprovalStatus.PENDING:
        raise ApprovalError(
            f"approval {approval.id} is already {ApprovalStatus(approval.status).value}"
        )
    expiry = as_utc(approval.expires_at)
    if expiry is not None and expiry <= at:
        approval.status = ApprovalStatus.EXPIRED
        approval.decided_at = at
        session.add(approval)
        session.flush()
        _release_hold(session, approval, evidence, at)
        raise ApprovalError(f"approval {approval.id} expired at {expiry.isoformat()}")

    approval.status = status
    if approval.confirmation_status is not None and status == ApprovalStatus.REJECTED:
        approval.confirmation_status = ApprovalStatus.REJECTED
    approval.approver_name = approver_name
    approval.reason = reason
    approval.approved_at = (
        at if status == ApprovalStatus.APPROVED else approval.approved_at
    )
    approval.decided_at = at
    session.add(approval)
    session.flush()
    evidence.emit(
        session,
        correlation_id=correlation_id,
        event_type=EventType.APPROVAL,
        actor_type=ActorType.HUMAN,
        actor_id=approver_name,
        classification=Classification.C1,
        payload={
            "action": status.value,
            "approval_id": approval.id,
            "envelope_hash": approval.envelope_hash,
            "reason": reason,
        },
    )
    _release_hold(session, approval, evidence, at)
    return approval


def _identity(value: str | None) -> str:
    name = (value or "").strip()
    if not name or name == _UNASSIGNED_APPROVER:
        raise ApprovalError("APPROVAL-IDENTITY: a signature must name a person")
    return name


def mark(
    session: Session,
    approval: Approval,
    *,
    approver_id: str,
    signature: str | None = None,
    evidence: EvidenceWriter,
    correlation_id: str,
    reason: str | None = None,
    now: datetime | None = None,
) -> Approval:
    """First signature of a two-signature approval (ADR 0006).

    Transitions PENDING → MARKED. Data is still held; second signature required.
    """
    at = now or utcnow()
    if approval.status != ApprovalStatus.PENDING:
        raise ApprovalError(
            f"approval {approval.id} is already {ApprovalStatus(approval.status).value}"
        )
    expiry = as_utc(approval.expires_at)
    if expiry is not None and expiry <= at:
        approval.status = ApprovalStatus.EXPIRED
        approval.decided_at = at
        session.add(approval)
        session.flush()
        _release_hold(session, approval, evidence, at)
        raise ApprovalError(f"approval {approval.id} expired at {expiry.isoformat()}")

    approver_id = _identity(approver_id)
    _verify_mounted_approver(session, approval, approver_id, signature)
    requester = _identity(approval.requester_id)
    # Compare canonical identities, including on pre-existing approval rows.
    from kognita.memory import _same_person
    if _same_person(requester, approver_id):
        raise ApprovalError(
            f"approval {approval.id}: requester and approver must differ (separation of duties)"
        )

    approval.status = ApprovalStatus.MARKED
    approval.approver_id = approver_id
    approval.approved_at = at
    session.add(approval)
    session.flush()
    evidence.emit(
        session,
        correlation_id=correlation_id,
        event_type=EventType.APPROVAL,
        actor_type=ActorType.HUMAN,
        actor_id=approver_id,
        classification=Classification.C1,
        payload={
            "action": "MARKED",
            "approval_id": approval.id,
            "envelope_hash": approval.envelope_hash,
            "reason": reason,
        },
    )
    return approval


def confirm(
    session: Session,
    approval: Approval,
    *,
    approver_id: str,
    signature: str | None = None,
    evidence: EvidenceWriter,
    correlation_id: str,
    reason: str | None = None,
    now: datetime | None = None,
) -> Approval:
    """Second signature of a two-signature approval (ADR 0006).

    Transitions MARKED → APPROVED. Data is now released. The confirming party
    must differ from the requester and from the person who marked. ``continue_run``
    calls this when a marked two-signature approval is resolved as granted. It
    does not call this for an approval that is still pending: that signature
    is ``mark``, and skipping it is refused.
    """
    at = now or utcnow()
    if approval.status != ApprovalStatus.MARKED:
        raise ApprovalError(
            f"approval {approval.id} is not in MARKED state (current: {ApprovalStatus(approval.status).value})"
        )
    approver_id = _identity(approver_id)
    _verify_mounted_approver(session, approval, approver_id, signature)
    requester = _identity(approval.requester_id)
    marker = _identity(approval.approver_id)
    from kognita.memory import _norm
    if len({_norm(requester), _norm(marker), _norm(approver_id)}) != 3:
        raise ApprovalError(
            f"approval {approval.id}: the confirming party must differ from "
            "the requester and the marker"
        )
    expiry = as_utc(approval.expires_at)
    if expiry is not None and expiry <= at:
        approval.status = ApprovalStatus.EXPIRED
        approval.decided_at = at
        session.add(approval)
        session.flush()
        _release_hold(session, approval, evidence, at)
        raise ApprovalError(f"approval {approval.id} expired at {expiry.isoformat()}")

    approval.status = ApprovalStatus.APPROVED
    approval.confirmation_status = ApprovalStatus.APPROVED
    approval.confirmed_at = at
    approval.decided_at = at
    session.add(approval)
    session.flush()
    evidence.emit(
        session,
        correlation_id=correlation_id,
        event_type=EventType.APPROVAL,
        actor_type=ActorType.HUMAN,
        actor_id=approver_id,
        classification=Classification.C1,
        payload={
            "action": "CONFIRMED",
            "approval_id": approval.id,
            "envelope_hash": approval.envelope_hash,
            "reason": reason,
        },
    )
    _release_hold(session, approval, evidence, at)
    return approval


def approval_challenge(approval, actor):
    """Canonical bytes for a human signature over one exact approval."""
    from kognita.canonical import canonical_json
    return canonical_json(dict(action="kognita.grant", actor=actor,
        approval_id=approval.id, decision_id=approval.decision_id,
        envelope_hash=approval.envelope_hash, requester=approval.requester_id)).encode()


def _verify_mounted_approver(session, approval, name, signature):
    from kognita.models import GovernanceDecision
    decision = session.get(GovernanceDecision, approval.decision_id)
    if not decision or not any(c.get("check") == "KOGNOS-WRITE" and c.get("result") == "pass"
                               for c in decision.checks):
        return
    _verify_human(session, approval, name, signature, approval_challenge(approval, name))


def _verify_human(session, approval, name, signature, challenge):
    from kognita.models import Agent, GovernanceDecision
    from kognita.memory import _same_person
    decision = session.get(GovernanceDecision, approval.decision_id)
    if not decision:
        raise ApprovalError("APPROVAL-IDENTITY: missing decision")
    if any(_same_person(name, agent) for agent in session.exec(select(Agent.name))):
        raise ApprovalError("APPROVAL-IDENTITY: an agent cannot approve")
    if any(_same_person(name, actor or "") for actor in
           (decision.principal, decision.agent_name, approval.requester_id)):
        raise ApprovalError("APPROVAL-IDENTITY: an independent human is required")
    try:
        import json
        import os
        from kognita.signing import _crypto
        keys = json.loads(os.environ["KOGNITA_APPROVER_KEYS"])
        _, _, public = _crypto()
        public.from_public_bytes(bytes.fromhex(keys[name])).verify(
            bytes.fromhex(signature), challenge)
    except Exception as exc:
        raise ApprovalError("APPROVAL-IDENTITY: authenticated signature required") from exc


def grant(
    session: Session,
    approval: Approval,
    *,
    approver_name: str,
    signature: str | None = None,
    evidence: EvidenceWriter,
    correlation_id: str,
    reason: str | None = None,
    now: datetime | None = None,
) -> Approval:
    """Grant a pending approval. Expiry is enforced here, not at read time.

    A single-signature approval moves PENDING → APPROVED. A two-signature
    approval that is still PENDING is refused: ``mark`` is the first signature
    and ``confirm`` is the second. A two-signature approval already MARKED is
    confirmed by the ``approver_name`` given here, who must not be the marker.
    """
    if (
        approval.confirmation_status is not None
        and approval.status == ApprovalStatus.PENDING
    ):
        raise ApprovalError(
            f"approval {approval.id} needs mark() before it can be confirmed"
        )
    if approval.status == ApprovalStatus.MARKED:
        return confirm(
            session,
            approval,
            approver_id=approver_name,
            signature=signature,
            evidence=evidence,
            correlation_id=correlation_id,
            reason=reason,
            now=now,
        )

    # Single-signature flow. The grant names a real person who is not the
    # requester; the queue placeholder is not a signature.
    name = (approver_name or "").strip()
    if not name or name == _UNASSIGNED_APPROVER:
        raise ApprovalError(
            f"approval {approval.id}: a grant must name the approver"
        )
    from kognita.memory import _same_person
    if _same_person(name, approval.requester_id or ""):
        raise ApprovalError(
            f"approval {approval.id}: the approver must differ from the requester"
        )
    _verify_mounted_approver(session, approval, name, signature)
    from kognita.models import GovernanceDecision, RunRecord
    decision = session.get(GovernanceDecision, approval.decision_id)
    attributes = decision.attributes if decision else {}
    domain = ("kognita.tool-approval" if "_signed_tool_run" in attributes else
              "kognita.model-approval" if decision and decision.tool == "model_call"
              and "_signed_model_run" in attributes else None)
    if domain:
        held_run = attributes["_signed_model_run"] if domain == "kognita.model-approval" else (
            attributes["_signed_tool_run"]["run"])
        from kognita.canonical import canonical_json
        run = session.get(RunRecord, held_run, populate_existing=True)
        if not run or not run.continuation_hash or approval.id not in run.approvals_pending:
            raise ApprovalError("APPROVAL-IDENTITY: missing checkpoint")
        signed = dict(action="grant", actor=name, approvalId=str(approval.id), runId=run.id,
                      checkpoint=run.continuation_hash)
        challenge = canonical_json({"domain": domain, **signed}).encode()
        _verify_human(session, approval, name, signature, challenge)
    return _transition(
        session,
        approval,
        status=ApprovalStatus.APPROVED,
        approver_name=approver_name,
        reason=reason,
        evidence=evidence,
        correlation_id=correlation_id,
        now=now,
    )


def reject(
    session: Session,
    approval: Approval,
    *,
    approver_name: str,
    evidence: EvidenceWriter,
    correlation_id: str,
    reason: str | None = None,
    now: datetime | None = None,
) -> Approval:
    """Reject a pending approval."""
    return _transition(
        session,
        approval,
        status=ApprovalStatus.REJECTED,
        approver_name=approver_name,
        reason=reason,
        evidence=evidence,
        correlation_id=correlation_id,
        now=now,
    )


def expire_stale(
    session: Session,
    *,
    now: datetime | None = None,
    evidence: EvidenceWriter | None = None,
) -> int:
    """Mark every lapsed pending approval as expired. Returns how many.

    When evidence is supplied, each expiry is recorded in the chain.
    """
    at = now or utcnow()
    stale = [
        a
        for a in session.exec(
            select(Approval).where(Approval.status.in_([ApprovalStatus.PENDING, ApprovalStatus.MARKED]))
        ).all()
        if (expiry := as_utc(a.expires_at)) is not None and expiry <= at
    ]
    for approval in stale:
        approval.status = ApprovalStatus.EXPIRED
        approval.decided_at = at
        session.add(approval)
        _release_hold(session, approval, evidence, at)
        if evidence:
            evidence.emit(
                session,
                correlation_id="",
                event_type=EventType.APPROVAL,
                actor_type=ActorType.SYSTEM,
                actor_id="governance-pdp",
                payload={
                    "action": "EXPIRED",
                    "approval_id": approval.id,
                    "envelope_hash": approval.envelope_hash,
                    "reason": "automatic expiry by ttl",
                },
            )
    session.flush()
    return len(stale)


def pending(session: Session, *, now: datetime | None = None) -> Sequence[Approval]:
    """Approvals still awaiting a decision and not yet lapsed."""
    at = now or utcnow()
    return [
        a
        for a in session.exec(
            select(Approval).where(Approval.status == ApprovalStatus.PENDING)
        ).all()
        if a.is_live(at)
    ]


def find_granted(
    session: Session, envelope_hash: str, *, now: datetime | None = None
) -> Approval | None:
    """The live granted approval for this exact envelope, if there is one.

    Matching on the hash is what stops an approval being reused for a materially
    different request that merely looks similar.
    """
    at = now or utcnow()
    for approval in session.exec(
        select(Approval).where(Approval.envelope_hash == envelope_hash)
    ).all():
        if approval.status != ApprovalStatus.APPROVED:
            continue
        expiry = as_utc(approval.expires_at)
        if expiry is None or expiry > at:
            return approval
    return None


__all__ = [
    "ApprovalError",
    "open_approval",
    "mark",
    "confirm",
    "grant",
    "reject",
    "expire_stale",
    "pending",
    "find_granted",
    "propose_document",
    "apply_proposal_tool",
]


def _proposal_hash(proposal):
    from kognita.canonical import canonical_hash
    return canonical_hash({key: getattr(proposal, key) for key in (
        'kind', 'before_snapshot', 'change', 'rationale', 'subject_type',
        'subject_id', 'proposer_id',
    )})


def _propose(session, proposal, *, evidence, correlation_id):
    """Persist a held change and its exact review binding; caller owns commit."""
    from kognita.models import Proposal, _ProposalBinding
    if not isinstance(proposal, Proposal) or proposal.id is not None:
        raise ApprovalError('PROPOSAL-BINDING: expected a new proposal')
    proposal.proposer_id = _identity(proposal.proposer_id)
    if not proposal.change or not set(proposal.change) <= set(proposal.before_snapshot):
        raise ApprovalError('PROPOSAL-BINDING: changed fields require before-state')
    digest = _proposal_hash(proposal)
    with session.begin_nested():
        session.add(proposal)
        session.flush()
        session.add(_ProposalBinding(proposal_id=proposal.id, diff_hash=digest))
        session.flush()
        evidence.emit(session, correlation_id=correlation_id,
                      event_type=EventType.APPROVAL, actor_type=ActorType.AGENT,
                      actor_id=proposal.proposer_id,
                      payload={'action': 'PROPOSED', 'proposal_id': proposal.id,
                               '_diff_hash': digest, 'rule_id': 'PROPOSAL-BINDING',
                               'outcome': 'HUMAN_APPROVAL'})
    return proposal


def _apply_proposal(session, proposal, target, *, diff_hash, approver_id,
                    actor_type, evidence, correlation_id):
    """Human applies a reviewed diff to a local model in the same transaction."""
    from sqlalchemy import inspect, update
    from kognita.models import Proposal, _ProposalBinding
    approver = _identity(approver_id)
    if actor_type != ActorType.HUMAN:
        raise ApprovalError('PROPOSAL-HUMAN: a human must apply the change')
    with session.begin_nested():
        # Claim before reading: concurrent apply attempts cannot both succeed.
        claimed = session.execute(update(_ProposalBinding).where(
            _ProposalBinding.proposal_id == proposal.id,
            _ProposalBinding.diff_hash == diff_hash,
            _ProposalBinding.applied == False,  # noqa: E712
        ).values(applied=True).execution_options(synchronize_session=False))
        if claimed.rowcount != 1:
            raise ApprovalError('PROPOSAL-BINDING: unknown, changed or already applied diff')
        session.refresh(proposal)
        if not isinstance(proposal, Proposal) or _proposal_hash(proposal) != diff_hash:
            raise ApprovalError('PROPOSAL-BINDING: diff changed since proposal')
        if approver == _identity(proposal.proposer_id):
            raise ApprovalError('PROPOSAL-HUMAN: proposer and approver must differ')
        state = inspect(target)
        if not state.persistent or state.session is not session:
            raise ApprovalError('PROPOSAL-TARGET: target must belong to this transaction')
        session.refresh(target)
        fields = {column.key for column in state.mapper.columns
                  if not column.primary_key}
        if (proposal.subject_type != target.__tablename__
                or proposal.subject_id != str(target.id)
                or not set(proposal.change) <= fields
                or not set(proposal.change) <= set(proposal.before_snapshot)
                or any(getattr(target, key, object()) != value
                       for key, value in proposal.before_snapshot.items())):
            raise ApprovalError('PROPOSAL-TARGET: target or before-state changed')
        for key, value in proposal.change.items():
            setattr(target, key, value)
        session.add(target)
        session.flush()
        evidence.emit(session, correlation_id=correlation_id,
                      event_type=EventType.APPROVAL, actor_type=ActorType.HUMAN,
                      actor_id=approver,
                      payload={'action': 'APPLIED', 'proposal_id': proposal.id,
                               '_diff_hash': diff_hash, 'rule_id': 'PROPOSAL-BINDING',
                               'outcome': 'ALLOW'})
    return proposal


def propose_document(session, proposal, *, evidence, correlation_id):
    """Hold a document diff for review without modifying its target (ADR 0007).

    Open an approval with this proposal's id and canonical diff hash as its
    envelope_hash; apply_proposal_tool requires that exact live grant.
    The caller owns the transaction and supplies trusted host identities.
    """
    if proposal.kind != 'document_edit':
        raise ApprovalError('PROPOSAL-BINDING: expected a document edit')
    return _propose(session, proposal, evidence=evidence,
                    correlation_id=correlation_id)


def apply_proposal_tool(session, proposal, target, approval, *, diff_hash,
                        approver_id, actor_type, evidence, correlation_id, now=None):
    """Apply an exact document diff once, with a persisted live human approval.

    Approval.envelope_hash must equal diff_hash and approval.proposal_id must
    name this proposal. The private apply helper checks the stored diff and
    target before-state and atomically records the change and evidence.
    The caller owns commit; identities are supplied by the trusted host.
    """
    from sqlalchemy import inspect
    state = inspect(approval)
    if not state.persistent or state.session is not session:
        raise ApprovalError('PROPOSAL-APPROVAL: expected a persisted approval')
    session.refresh(approval)
    expiry = as_utc(approval.expires_at)
    if (approval.status != ApprovalStatus.APPROVED
            or approval.confirmation_status not in (None, ApprovalStatus.APPROVED)
            or (expiry is not None and expiry <= (now or utcnow()))
            or approval.proposal_id != proposal.id
            or approval.envelope_hash != diff_hash
            or proposal.kind != 'document_edit'):
        raise ApprovalError('PROPOSAL-APPROVAL: exact live approval required')
    return _apply_proposal(session, proposal, target, diff_hash=diff_hash,
                           approver_id=approver_id, actor_type=actor_type,
                           evidence=evidence, correlation_id=correlation_id)
