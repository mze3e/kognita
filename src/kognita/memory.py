"""Institutional standards: what an organization learns, approved and versioned.

A standard is proposed with evidence and takes effect only when the use case
Knowledge Lead approves it. That approval issues a new deployment version. A
standard may cite evidence. It may not carry client content.

Kognita keeps no working or client memory. A knowledge layer outside it does.

The caller owns the transaction and supplies authenticated identities.
"""
from __future__ import annotations

import json
import re
import unicodedata
from dataclasses import dataclass
from datetime import datetime, timezone

from sqlmodel import Session, select

from kognita.approvals import ApprovalError, _identity, _proposal_hash, _propose
from kognita.canonical import canonical_json, hash_text
from kognita.evidence import EvidenceWriter, verify_chain
from kognita.models import (
    EvidenceEvent,
    Interaction,
    Proposal,
    as_utc,
    utcnow,
)
from kognita.retention import RetentionStore
from kognita.vocabulary import ActorType, EventType


_SCOPE = "INSTITUTIONAL"
_TOKEN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._:-]{0,127}$")
_STANDARD_BODY = frozenset({
    "standard_id", "version", "effective", "superseded", "evidence_refs",
    "content", "expiry", "usecase_id",
})


def _code(exc: ValueError) -> str:
    text = str(exc)
    return text if text.startswith("MEMORY_") else "MEMORY_INVALID"


def _now(at: datetime | None) -> datetime:
    if at is None:
        at = utcnow()
    if not isinstance(at, datetime):
        raise ValueError("MEMORY_INVALID")
    stamped = as_utc(at)
    if stamped is None or at.tzinfo is None or at.utcoffset() is None:
        raise ValueError("MEMORY_INVALID")
    return stamped.astimezone(timezone.utc)


def _text(value: object, *, token: bool = False) -> str:
    if not isinstance(value, str) or not value or value != value.strip():
        raise ValueError("MEMORY_INVALID")
    if any(unicodedata.category(ch) == "Cf" or ord(ch) < 32 for ch in value):
        raise ValueError("MEMORY_INVALID")
    if len(value) > 8000:
        raise ValueError("MEMORY_INVALID")
    if token and _TOKEN.fullmatch(value) is None:
        raise ValueError("MEMORY_INVALID")
    return value


def _aware(value: object, code: str = "MEMORY_INVALID") -> datetime:
    if not isinstance(value, datetime) or value.tzinfo is None or value.utcoffset() is None:
        raise ValueError(code)
    stamped = as_utc(value)
    if stamped is None:
        raise ValueError(code)
    return stamped.astimezone(timezone.utc)


def _norm(value: str) -> str:
    folded = unicodedata.normalize("NFKC", value).casefold()
    return "".join(ch for ch in folded if not ch.isspace() and unicodedata.category(ch) != "Cf")


def _bare(value: str) -> str:
    """Letters and digits only, so quoting, punctuation and accents do not hide a copy."""
    folded = unicodedata.normalize("NFKD", unicodedata.normalize("NFKC", value).casefold())
    return "".join(ch for ch in folded if unicodedata.category(ch)[0] in "LN")


def _same_person(left: str, right: str) -> bool:
    return _norm(left) == _norm(right)


@dataclass(frozen=True)
class Standard:
    """One effective-dated institutional standard. Versions are not edited."""

    standard_id: str
    version: str
    effective: datetime
    superseded: datetime | None
    evidence_refs: tuple[str, ...]
    content: str
    expiry: datetime | None = None
    usecase_id: str = ""

    def __post_init__(self) -> None:
        object.__setattr__(self, "standard_id", _text(self.standard_id, token=True))
        object.__setattr__(self, "version", _text(self.version, token=True))
        object.__setattr__(self, "effective", _aware(self.effective, "MEMORY_STANDARD"))
        object.__setattr__(self, "content", _text(self.content))
        object.__setattr__(self, "usecase_id", _text(self.usecase_id, token=True))
        if isinstance(self.evidence_refs, str) or not isinstance(self.evidence_refs, tuple):
            raise ValueError("MEMORY_EVIDENCE")
        refs = tuple(self.evidence_refs)
        if not refs or len(refs) != len(set(refs)):
            raise ValueError("MEMORY_EVIDENCE")
        object.__setattr__(self, "evidence_refs", tuple(_text(ref, token=True) for ref in refs))
        superseded = self.superseded
        if superseded is not None:
            superseded = _aware(superseded, "MEMORY_STANDARD")
        expiry = self.expiry
        if expiry is not None:
            expiry = _aware(expiry, "MEMORY_STANDARD")
            if expiry <= self.effective:
                raise ValueError("MEMORY_STANDARD")
        object.__setattr__(self, "superseded", superseded)
        object.__setattr__(self, "expiry", expiry)


def _iso(at: datetime | None) -> str | None:
    return None if at is None else at.astimezone(timezone.utc).isoformat()


def _parse_time(value: object, code: str) -> datetime | None:
    if value is None:
        return None
    if not isinstance(value, str):
        raise ValueError(code)
    try:
        parsed = datetime.fromisoformat(value)
    except ValueError:
        raise ValueError(code) from None
    return _aware(parsed, code)


def _standard_body(standard: Standard) -> dict:
    return {
        "standard_id": standard.standard_id,
        "version": standard.version,
        "effective": _iso(standard.effective),
        "superseded": _iso(standard.superseded),
        "evidence_refs": list(standard.evidence_refs),
        "content": standard.content,
        "expiry": _iso(standard.expiry),
        "usecase_id": standard.usecase_id,
    }


def _standard_from(body: dict) -> Standard:
    if not isinstance(body, dict) or set(body) != _STANDARD_BODY:
        raise ValueError("MEMORY_STANDARD")
    refs = body["evidence_refs"]
    if not isinstance(refs, list):
        raise ValueError("MEMORY_EVIDENCE")
    return Standard(
        standard_id=body["standard_id"],
        version=body["version"],
        effective=_parse_time(body["effective"], "MEMORY_STANDARD"),
        superseded=_parse_time(body["superseded"], "MEMORY_STANDARD"),
        evidence_refs=tuple(refs),
        content=body["content"],
        expiry=_parse_time(body["expiry"], "MEMORY_STANDARD"),
        usecase_id=body["usecase_id"],
    )


def _deny(session: Session, evidence: EvidenceWriter, correlation_id: str, code: str, **payload) -> None:
    body = {"action": "denied", "allowed": False, "reason": code, "standard_version": ""}
    body.update(payload)
    body["standard_version"] = str(body.get("standard_version") or "")
    evidence.emit(
        session, correlation_id=correlation_id, event_type=EventType.MEMORY_WRITE,
        actor_type=ActorType.SYSTEM, actor_id="memory", payload=body,
    )
    raise ValueError(code)


def _person(value: object, code: str) -> str:
    if not isinstance(value, str):
        raise ValueError(code)
    try:
        name = _identity(value)
    except ApprovalError:
        raise ValueError(code) from None
    if any(unicodedata.category(ch) == "Cf" for ch in name):
        raise ValueError(code)
    return name


def _read(session: Session, digest: object, code: str) -> dict:
    if not isinstance(digest, str) or not digest:
        raise ValueError(code)
    raw = RetentionStore().read(session, digest)
    if raw is None or hash_text(raw) != digest:
        raise ValueError(code)
    try:
        body = json.loads(raw)
    except json.JSONDecodeError:
        raise ValueError(code) from None
    if not isinstance(body, dict):
        raise ValueError(code)
    return body


def _events(session: Session) -> list[EvidenceEvent]:
    return session.exec(
        select(EvidenceEvent).where(EvidenceEvent.event_type == EventType.MEMORY_WRITE)
        .order_by(EvidenceEvent.sequence)
    ).all()


def _mounted_client_pairs(session: Session):
    """Compare signed relationship submissions without copying the vault.

    Standards admission has already verified the evidence chain. Its
    REQUESTED events bind the exact checkpoints, including refused drafts.
    Never trust an edited checkpoint or silently ignore a missing one.
    """
    from kognita.canonical import canonical_hash
    from kognita.models import Continuation

    from sqlalchemy import or_
    tool = EvidenceEvent.payload["envelope"]["tool"].as_string()
    requests = select(EvidenceEvent.correlation_id).where(
        EvidenceEvent.event_type == EventType.POLICY_DECISION,
        or_(tool.in_(("propose", "apply_proposal")), tool.endswith("/propose"),
            tool.endswith("/apply_proposal")))
    for event in session.exec(select(EvidenceEvent).where(
            EvidenceEvent.event_type == EventType.APPROVAL,
            EvidenceEvent.correlation_id.in_(requests),
            EvidenceEvent.actor_id == "governance-pdp")):
        record = event.payload
        if record.get("action") != "REQUESTED" or "continuation_hash" not in record:
            continue
        digest = record["continuation_hash"]
        row = session.get(Continuation, digest, populate_existing=True) if isinstance(digest, str) else None
        if row is None or canonical_hash(row.payload) != digest:
            raise ValueError("MEMORY_STANDARD")
        envelope = row.payload.get("envelope") or {}
        if (envelope.get("tool") or "").split("/")[-1] not in ("propose", "apply_proposal"):
            continue
        args = envelope.get("arguments") or {}
        # Older mounted checkpoints predate the explicit route check.
        # Require the signed relationship shape for those records.
        payload = args.get("payload")
        if args.get("kind") != "relationship" or not isinstance(payload, dict) or not {
                "signature", "client_id", "title", "text", "expires_at"} <= payload.keys():
            continue
        if any(not isinstance(payload[field], str) for field in ("client_id", "text", "title")):
            raise ValueError("MEMORY_STANDARD")
        yield payload["client_id"], payload["text"], payload["title"]


def _client_pairs(session: Session) -> list[tuple[str, str]]:
    """Each known client id with the text of one record about that client."""
    pairs: list[tuple[str, str]] = []
    for row in session.exec(select(Interaction)).all():
        if isinstance(row.client_id, str) and row.client_id.strip():
            pairs.append((row.client_id.strip(), ""))
    from kognita.claims import list_claims
    try:
        claims = list_claims(session)
    except Exception:
        raise ValueError("MEMORY_STANDARD") from None
    for claim in claims:
        pairs.append((claim.client_id, claim.claim))
    # A database from before 1.0 may still hold client memory. Text that was
    # erased cannot be compared, and does not stop new standards. Damaged text does.
    old = [proposal.change.get("body") for proposal in session.exec(select(Proposal).where(Proposal.kind == "relationship_memory"))
           if isinstance(proposal.change, dict)]
    for event in _events(session):
        payload = event.payload or {}
        if payload.get("allowed") is True and payload.get("scope") != _SCOPE:
            old.append({"client_id": payload.get("client_id"), "content": ""})  # Outlives the text.
            digest = payload.get("content_hash")
            if not isinstance(digest, str) or RetentionStore().read(session, digest) is not None:
                old.append(_read(session, digest, "MEMORY_STANDARD"))
    for body in old:
        if not isinstance(body, dict):
            raise ValueError("MEMORY_STANDARD")
        client_id, content = body.get("client_id"), body.get("content")
        pairs.append((client_id if isinstance(client_id, str) else "", content if isinstance(content, str) else ""))
    return pairs


#: A shorter text says too little to be recognized inside another one.
_CONTAINED_TEXT = 12
_CONTAINED_ID = 3


def _copies_text(field: str, text: str, *, content: bool) -> bool:
    """Whether ``field`` repeats client ``text``.

    A short text counts only as the whole of a standard's content. A word
    such as "Meeting" is also a normal standard id or evidence reference.
    """
    for fold in (_norm, _bare):
        folded, token = fold(field), fold(text)
        if token and (content and folded == token or len(token) >= _CONTAINED_TEXT and token in folded):
            return True
    return False


def _names_client(field: str, client_id: str) -> bool:
    for fold in (_norm, _bare):
        folded, token = fold(field), fold(client_id)
        if token and (folded == token or len(token) >= _CONTAINED_ID and token in folded):
            return True
    return False


def _fingerprint(kind: str, folded: str) -> str:
    from hashlib import sha256
    return sha256(f"signed-relationship-v2\0{kind}\0{folded}".encode()).hexdigest()


def _relationship_fingerprints(payload) -> dict:
    """Digest and length of each field, never the text.

    The length lets a later check hash passages of the same size, so a copy
    is found inside a longer text. No part of a field gets a digest of its
    own: digests of short phrases could be guessed one after another.
    """
    return {kind: [len(folded), _fingerprint(kind, folded)]
            for kind, field in (("title", "title"), ("text", "text"), ("client", "client_id"))
            if (folded := _bare(payload[field]) or _norm(payload[field]))}


class _Passages:
    """Digests of every passage of one length in a standard's fields. Each is computed once."""

    def __init__(self, content: str, others=()) -> None:
        self._content = _bare(content) or _norm(content)
        self._others = [_bare(value) or _norm(value) for value in others]
        self._known: dict[tuple[str, int], frozenset[str]] = {}

    def holds(self, kind: str, size: int, digest: str) -> bool:
        if (kind, size) not in self._known:
            self._known[kind, size] = frozenset(
                _fingerprint(kind, passage) for passage in self._of(kind, size))
        return digest in self._known[kind, size]

    def _of(self, kind: str, size: int):
        if len(self._content) == size:
            yield self._content
        if kind == "title":
            return
        if kind == "client":
            yield from (field for field in self._others if len(field) == size)
        if size >= (_CONTAINED_ID if kind == "client" else _CONTAINED_TEXT):
            for field in (self._content, *self._others):
                yield from (field[at:at + size] for at in range(len(field) - size + 1))


def _signed_relationships(session: Session):
    """Fingerprints from verified submissions, including those policy refused at once."""
    attributes = EvidenceEvent.payload["attributes"]
    for record in session.exec(select(attributes).where(
            EvidenceEvent.event_type == EventType.POLICY_DECISION,
            attributes["_signed_relationship"].as_string().is_not(None))):
        if not isinstance(record, dict) or "_signed_relationship" not in record:
            continue
        fingerprints = record["_signed_relationship"]
        if (not isinstance(fingerprints, dict) or not {"text", "client"} <= fingerprints.keys()
                or not fingerprints.keys() <= {"title", "text", "client"}):
            raise ValueError("MEMORY_STANDARD")
        for kind, value in fingerprints.items():
            if (not isinstance(value, list) or len(value) != 2 or type(value[0]) is not int or value[0] < 1
                    or not isinstance(value[1], str) or not re.fullmatch(r"[0-9a-f]{64}", value[1])):
                raise ValueError("MEMORY_STANDARD")
            yield kind, value[0], value[1]


def _holds_client(session: Session, content: str, others=()) -> bool:
    """Whether ``content``, or an identifier in ``others``, repeats a known client record."""
    records = [(client_id, text, "") for client_id, text in _client_pairs(session)]
    records += _mounted_client_pairs(session)
    for client_id, text, title in records:
        if (any(_names_client(field, client_id) for field in (content, *others))
                or _copies_text(content, text, content=True)
                or any(_copies_text(field, text, content=False) for field in others)
                or title and (_bare(title) or _norm(title)) == (_bare(content) or _norm(content))):
            return True
    passages = _Passages(content, others)
    # Read every record: a damaged one must stop the check even after a match.
    return any([passages.holds(*fingerprint) for fingerprint in _signed_relationships(session)])


def _reject_client_standard(session: Session, standard: Standard) -> None:
    if _holds_client(session, standard.content, (
            standard.standard_id, standard.version, standard.usecase_id, *standard.evidence_refs)):
        raise ValueError("MEMORY_CLIENT_CONTENT")


def _in_force(standard: Standard, now: datetime) -> bool:
    if standard.effective > now:
        return False
    if standard.superseded is not None and now >= standard.superseded:
        return False
    if standard.expiry is not None and now >= standard.expiry:
        return False
    return True


class _Catalog:
    def __init__(self) -> None:
        self.folded: dict[tuple[str, str, str], Standard] = {}
        self.heads: dict[tuple[str, str], Standard] = {}

    def versions(self, usecase_id: str, standard_id: str) -> list[Standard]:
        return [
            standard for (usecase, ident, _version), standard in self.folded.items()
            if usecase == usecase_id and ident == standard_id
        ]

    def in_force(self, usecase_id: str, now: datetime, standard_id: str | None = None) -> list[Standard]:
        found = []
        for (usecase, ident, _version), standard in self.folded.items():
            if usecase == usecase_id or not usecase_id:
                if standard_id is None or ident == standard_id:
                    if _in_force(standard, now):
                        found.append(standard)
        return found


def _catalog(session: Session) -> _Catalog:
    catalog = _Catalog()
    order: dict[tuple[str, str], list[str]] = {}
    for event in _events(session):
        payload = event.payload or {}
        if payload.get("scope") != _SCOPE or payload.get("action") != "approve":
            continue
        if payload.get("allowed") is not True:
            continue
        body = _read(session, payload.get("content_hash"), "MEMORY_STANDARD")
        standard = _standard_from(body)
        if standard.superseded is not None:
            raise ValueError("MEMORY_STANDARD")
        if payload.get("standard_id") != standard.standard_id or payload.get("standard_version") != standard.version:
            raise ValueError("MEMORY_STANDARD")
        if payload.get("usecase_id") != standard.usecase_id:
            raise ValueError("MEMORY_STANDARD")
        effective = _parse_time(payload.get("effective"), "MEMORY_STANDARD")
        if effective != standard.effective:
            raise ValueError("MEMORY_STANDARD")
        key = (standard.usecase_id, standard.standard_id, standard.version)
        if key in catalog.folded:
            raise ValueError("MEMORY_VERSION")
        supersedes = payload.get("supersedes") or ""
        if not isinstance(supersedes, str):
            raise ValueError("MEMORY_STANDARD")
        if supersedes:
            previous = catalog.folded.get((standard.usecase_id, standard.standard_id, supersedes))
            if previous is None:
                raise ValueError("MEMORY_STANDARD")
            catalog.folded[(standard.usecase_id, standard.standard_id, supersedes)] = Standard(
                standard_id=previous.standard_id,
                version=previous.version,
                effective=previous.effective,
                superseded=standard.effective,
                evidence_refs=previous.evidence_refs,
                content=previous.content,
                expiry=previous.expiry,
                usecase_id=previous.usecase_id,
            )
        catalog.folded[key] = standard
        order.setdefault((standard.usecase_id, standard.standard_id), []).append(standard.version)
        catalog.heads[(standard.usecase_id, standard.standard_id)] = standard
    return catalog


def _retain(session: Session, body: dict, kind: str, correlation_id: str) -> str:
    return RetentionStore().retain_value(session, body, kind=kind, correlation_id=correlation_id)


def _emit(session, evidence, correlation_id, actor_type, actor_id, payload) -> None:
    evidence.emit(
        session, correlation_id=correlation_id, event_type=EventType.MEMORY_WRITE,
        actor_type=actor_type, actor_id=actor_id,
        payload={"allowed": True, "standard_version": "", **payload},
    )


def _fresh(session: Session, proposal: Proposal, kind: str) -> tuple[Proposal, str]:
    if not isinstance(proposal, Proposal) or proposal.id is None:
        raise ValueError("MEMORY_BINDING")
    row = session.get(Proposal, proposal.id)
    if row is None or row.kind != kind:
        raise ValueError("MEMORY_BINDING")
    session.refresh(row)
    from kognita.models import _ProposalBinding
    binding = session.get(_ProposalBinding, row.id)
    digest = _proposal_hash(row)
    if binding is None or binding.applied or binding.diff_hash != digest:
        raise ValueError("MEMORY_BINDING")
    return row, digest


def _claim(session: Session, proposal_id: int, digest: str) -> None:
    from sqlalchemy import update
    from kognita.models import _ProposalBinding
    claimed = session.execute(update(_ProposalBinding).where(
        _ProposalBinding.proposal_id == proposal_id,
        _ProposalBinding.diff_hash == digest,
        _ProposalBinding.applied == False,  # noqa: E712
    ).values(applied=True).execution_options(synchronize_session=False))
    if claimed.rowcount != 1:
        raise ValueError("MEMORY_BINDING")


def _lead(session: Session, usecase_id: str, approver: str, now: datetime) -> None:
    from kognita.usecases import load_register
    entry = load_register(session, as_of=now).get(usecase_id)
    if entry is None or not entry.knowledge_lead.strip() or not _same_person(approver, entry.knowledge_lead):
        raise ValueError("MEMORY_KNOWLEDGE_LEAD")


def standard_candidate_digest(session, proposal, *, actor_id):
    """Preview the deployment for a pending standard without claiming it."""
    from kognita.assurance.records import owner
    verify_chain(session)
    row, _ = _fresh(session, proposal, "institutional_standard")
    change = row.change
    name = change["agent_name"]
    owner(session, name, actor_id)
    standard = _standard_from(change["body"])
    if standard.usecase_id != change["usecase_id"] or standard.superseded is not None:
        raise ValueError("MEMORY_BINDING")
    _reject_client_standard(session, standard)
    return _standard_candidate(session, name, standard.usecase_id, standard.standard_id,
                               standard.version, pending=standard)[2]


def _standard_candidate(session, agent_name, usecase_id, standard_id, standard_version, pending=None):
    from kognita.registry import _deployment_hash, get
    agent = get(session, agent_name)
    if agent is None or not isinstance(agent.use_cases, list) or usecase_id not in agent.use_cases:
        raise ValueError("MEMORY_VERSION")
    current = (agent.tool_allowlist or {}).get("_deployment")
    if not isinstance(current, dict):
        raise ValueError("MEMORY_VERSION")
    try:
        if _deployment_hash(agent, current) != agent.deployment_hash:
            raise ValueError("MEMORY_VERSION")
    except ValueError as exc:
        if _code(exc) == "MEMORY_VERSION":
            raise
        raise ValueError("MEMORY_VERSION") from None
    catalog = _catalog(session)
    if pending is not None:
        catalog.heads[(usecase_id, standard_id)] = pending
    items = []
    for usecase in agent.use_cases:
        for (owner, _ident), standard in sorted(catalog.heads.items()):
            if owner == usecase:
                items.append({
                    "standard_id": standard.standard_id,
                    "version": standard.version,
                    "effective": _iso(standard.effective),
                    "usecase_id": usecase,
                })
    behavior = canonical_json(items)
    # Dates are Kognita's own. Their digits must not read as a client id.
    if _holds_client(session, "", [item[key] for item in items for key in ("standard_id", "version", "usecase_id")]):
        raise ValueError("MEMORY_CLIENT_CONTENT")
    if not any(item["standard_id"] == standard_id and item["version"] == standard_version and item["usecase_id"] == usecase_id for item in items):
        raise ValueError("MEMORY_VERSION")
    deployment = dict(current)
    deployment["memory_behavior"] = behavior
    deployment = json.loads(canonical_json(deployment))
    allow = {**(agent.tool_allowlist or {}), "_deployment": deployment}
    candidate = type(agent).model_validate(agent.model_dump())
    candidate.tool_allowlist = allow
    digest = _deployment_hash(candidate, deployment)
    return agent, allow, digest


def _deployment_version(session, agent_name: str, usecase_id: str, evidence, approver: str, standard_id: str, standard_version: str) -> str:
    agent, allow, digest = _standard_candidate(session, agent_name, usecase_id, standard_id, standard_version)
    from kognita.assurance.disclosures import require_packet
    from kognita.assurance.records import events
    require_packet(events(session, agent.name, _verify_empty=True), agent.owner_exec, digest, evidence.clock())
    agent.tool_allowlist = allow
    previous = agent.deployment_hash
    agent.deployment_hash = digest
    session.add(agent)
    session.flush()
    evidence.emit(
        session, correlation_id=f"deployment:{agent.name}", event_type=EventType.POLICY_CHANGE,
        actor_type=ActorType.HUMAN, actor_id=approver,
        payload={
            "action": "DEPLOYMENT_APPROVED", "agent": agent.name, "deployment_hash": digest,
            "previous_deployment_hash": previous, "standard_version": standard_version,
            "memory_behavior": allow["_deployment"]["memory_behavior"], "citation": "S1-DEPLOYMENT",
            "_identity": {**agent.model_dump(mode="json"), "deployment_hash": digest},
        },
    )
    return digest


def propose_standard(
    session: Session,
    standard: Standard,
    *,
    evidence: EvidenceWriter,
    correlation_id: str,
    proposer_id: str,
    usecase_id: str,
    agent_name: str,
    now: datetime | None = None,
) -> Proposal:
    """Propose a learned standard. Client content and direct application are refused."""
    _now(now)
    verify_chain(session)
    try:
        proposer = _person(proposer_id, "MEMORY_INVALID")
        agent = _text(agent_name, token=True)
        if not isinstance(standard, Standard) or standard.usecase_id != usecase_id or standard.superseded is not None:
            raise ValueError("MEMORY_STANDARD")
        _reject_client_standard(session, standard)
        catalog = _catalog(session)
        previous = catalog.heads.get((usecase_id, standard.standard_id))
        if previous is not None and (standard.version == previous.version or standard.effective < previous.effective):
            raise ValueError("MEMORY_VERSION")
        if any(item.version == standard.version for item in catalog.versions(usecase_id, standard.standard_id)):
            raise ValueError("MEMORY_VERSION")
        body = _standard_body(standard)
        proposal = Proposal(
            kind="institutional_standard",
            before_snapshot={"body": None if previous is None else _standard_body(previous), "agent_name": agent, "usecase_id": usecase_id},
            change={"body": body, "agent_name": agent, "usecase_id": usecase_id},
            rationale="proposed institutional standard",
            subject_type="standard",
            subject_id=standard.standard_id,
            proposer_id=proposer,
        )
        try:
            return _propose(session, proposal, evidence=evidence, correlation_id=correlation_id)
        except ApprovalError:
            raise ValueError("MEMORY_BINDING") from None
    except ValueError as exc:
        _deny(session, evidence, correlation_id, _code(exc), scope=_SCOPE)


def approve_standard(
    session: Session,
    proposal: Proposal,
    *,
    evidence: EvidenceWriter,
    correlation_id: str,
    approver_id: str,
    actor_type: ActorType,
    now: datetime | None = None,
) -> Standard:
    """Knowledge Lead approval creates the next standard and deployment version."""
    at = _now(now)
    verify_chain(session)
    approver = _person(approver_id, "MEMORY_KNOWLEDGE_LEAD")
    if actor_type != ActorType.HUMAN:
        _deny(session, evidence, correlation_id, "MEMORY_KNOWLEDGE_LEAD")
    try:
        row, digest = _fresh(session, proposal, "institutional_standard")
        if _same_person(approver, row.proposer_id):
            raise ValueError("MEMORY_VERIFIER")
        change = row.change if isinstance(row.change, dict) else {}
        standard = _standard_from(change.get("body"))
        usecase_id = change.get("usecase_id")
        agent_name = change.get("agent_name")
        if usecase_id != standard.usecase_id or not isinstance(agent_name, str):
            raise ValueError("MEMORY_BINDING")
        if standard.superseded is not None:
            raise ValueError("MEMORY_STANDARD")
        _lead(session, usecase_id, approver, at)
        _reject_client_standard(session, standard)
        catalog = _catalog(session)
        if any(item.version == standard.version for item in catalog.versions(usecase_id, standard.standard_id)):
            raise ValueError("MEMORY_VERSION")
        previous = catalog.heads.get((usecase_id, standard.standard_id))
        if previous is not None and (standard.version == previous.version or standard.effective < previous.effective):
            raise ValueError("MEMORY_VERSION")
        before = row.before_snapshot.get("body") if isinstance(row.before_snapshot, dict) else None
        if previous is None and before is not None:
            raise ValueError("MEMORY_BINDING")
        if previous is not None and before != _standard_body(previous):
            raise ValueError("MEMORY_BINDING")
        with session.begin_nested():
            _claim(session, row.id, digest)
            session.refresh(row)
            if _proposal_hash(row) != digest or _standard_from(row.change["body"]) != standard:
                raise ValueError("MEMORY_BINDING")
            stored = _standard_body(standard)
            content_hash = _retain(session, stored, "standard", correlation_id)
            _emit(session, evidence, correlation_id, ActorType.HUMAN, approver, {
                "action": "approve", "scope": _SCOPE,
                "standard_id": standard.standard_id, "standard_version": standard.version,
                "content_hash": content_hash, "usecase_id": usecase_id,
                "effective": _iso(standard.effective),
                "supersedes": "" if previous is None else previous.version,
                "proposal_id": row.id, "agent": agent_name,
            })
            deployment_hash = _deployment_version(
                session, agent_name, usecase_id, evidence, approver, standard.standard_id, standard.version,
            )
            if not deployment_hash:
                raise ValueError("MEMORY_VERSION")
        return _standard_from(stored)
    except ValueError as exc:
        session.expire_all()
        _deny(session, evidence, correlation_id, _code(exc), scope=_SCOPE)


def current_standard(
    session: Session,
    standard_id: str,
    *,
    usecase_id: str,
    now: datetime | None = None,
) -> Standard:
    """The single in-force version. Superseded, expired and future versions are refused."""
    at = _now(now)
    verify_chain(session)
    ident = _text(standard_id, token=True)
    usecase = _text(usecase_id, token=True)
    try:
        found = _catalog(session).in_force(usecase, at, ident)
    except ValueError as exc:
        raise ValueError(_code(exc)) from None
    if len(found) != 1:
        raise ValueError("MEMORY_STANDARD")
    return found[0]


__all__ = [
    "Standard",
    "propose_standard",
    "approve_standard",
    "current_standard",
]
