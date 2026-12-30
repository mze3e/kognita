"""Institution classifications and external references, never legal conclusions."""
from __future__ import annotations

from datetime import datetime, timedelta
from typing import Annotated, Literal

from pydantic import AwareDatetime, Field, StringConstraints, model_validator

from kognita.models import as_utc
from .records import Record, emit, events, owner

Reference = Annotated[str, StringConstraints(strict=True, strip_whitespace=True, min_length=1)]
Digest = Annotated[str, StringConstraints(strict=True, pattern=r"^[0-9a-f]{64}$")]


class Scope(Record):
    """Accountable owner supplies applicability and the complete category sets."""
    classification_ref: Reference
    eu: Literal["provider", "outside", "unknown"] = "unknown"
    outputs: tuple[Reference, ...] = ()
    australia: Literal["solely_automated", "substantial_direct", "mixed", "outside", "unknown"] = "unknown"
    information: tuple[Reference, ...] = ()
    decisions: tuple[Reference, ...] = ()
    modes: dict[Reference, Literal["solely_automated", "substantial_direct"]] = Field(default_factory=dict)
    includes_refusal_or_failure: bool | None = Field(default=None, strict=True)

    @model_validator(mode="after")
    def complete(self):
        if (self.eu == "provider") != bool(self.outputs):
            raise ValueError("Specify output types for in-scope providers only")
        active = self.australia in ("solely_automated", "substantial_direct", "mixed")
        if self.australia == "mixed":
            if set(self.modes) != set(self.decisions) or len(set(self.modes.values())) != 2:
                raise ValueError("Map each decision to its mode")
        elif self.modes:
            raise ValueError("Use mixed scope for category modes")
        if active and not (self.information and self.decisions and self.includes_refusal_or_failure is not None):
            raise ValueError("Classify information, decisions and refusals or failures")
        if not active and (self.information or self.decisions or self.includes_refusal_or_failure is not None):
            raise ValueError("Unexpected disclosure categories")
        for values in (self.outputs, self.information, self.decisions):
            if len(values) != len(set(values)):
                raise ValueError("Duplicate category")
        return self


class OutputTest(Record):
    marking_ref: Reference | None = None
    detection_ref: Reference | None = None
    exception_ref: Reference | None = None
    safety_ref: Reference
    assessed_at: AwareDatetime
    valid_until: AwareDatetime

    @model_validator(mode="after")
    def complete(self):
        if self.exception_ref:
            if self.marking_ref or self.detection_ref:
                raise ValueError("Use test evidence or a documented marking exception")
        elif not (self.marking_ref and self.detection_ref):
            raise ValueError("Missing machine marking or detection test")
        if not timedelta(0) < self.valid_until - self.assessed_at <= timedelta(days=366):
            raise ValueError("Invalid assessment window")
        return self


class Publication(Record):
    version: Reference
    publication_ref: Reference
    published_at: AwareDatetime | None = None
    modes: dict[Reference, Literal["solely_automated", "substantial_direct"]] = Field(default_factory=dict)
    information: dict[Reference, Reference]
    decisions: dict[Reference, Reference]
    refusal_or_failure_ref: Reference | None = None


class Packet(Record):
    candidate_digest: Digest
    scope_event: int = Field(strict=True, gt=0)
    tests: dict[Reference, OutputTest] = Field(default_factory=dict)
    policy: Publication | None = None


def candidate_digest(session, name, deployment, *, actor_id, target_level=None):
    """Preview the exact deployment binding without activating it."""
    from kognita.registry import _deployment_hash
    agent = owner(session, name, actor_id)
    candidate = type(agent).model_validate(agent.model_dump())
    if target_level is not None:
        if type(target_level) is not int or target_level != (agent.autonomy_level or 0) + 1 or target_level > 6:
            raise ValueError("Expected the next autonomy level")
        candidate.autonomy_level = target_level
    candidate.tool_allowlist = {**(agent.tool_allowlist or {}), "_deployment": deployment}
    return _deployment_hash(candidate, deployment)


def configure_scope(session, name, scope: Scope, *, evidence, actor_id):
    """The administration boundary authenticates actor_id before this call."""
    owner(session, name, actor_id)
    scope = Scope.model_validate(scope.model_dump())
    return emit(session, evidence, name, "DISCLOSURE_SCOPE", scope.model_dump(mode="json"),
                actor_id=actor_id, at=evidence.clock()).sequence


def record_packet(session, name, packet: Packet, *, evidence, actor_id):
    owner(session, name, actor_id)
    packet = Packet.model_validate(packet.model_dump())
    rows = events(session, name, _verify_empty=True)
    current = _latest(rows, "DISCLOSURE_SCOPE")
    if not current or current.sequence != packet.scope_event or current.actor_id != actor_id:
        raise ValueError("Current owner classification required")
    now = evidence.clock()
    if packet.policy and packet.policy.published_at and packet.policy.published_at > now:
        raise ValueError("Cannot attest future publication")
    if any(test.assessed_at > now for test in packet.tests.values()):
        raise ValueError("Cannot attest future tests")
    return emit(session, evidence, name, "DISCLOSURE_PACKET", packet.model_dump(mode="json"),
                actor_id=actor_id, at=now).sequence


def _latest(rows, action):
    return next((row for row in reversed(rows) if row.payload.get("action") == action), None)


def gaps(rows, digest: str, at: datetime, *, accountable=None):
    """Evaluate one version against verified evidence available at this instant."""
    current = _latest(rows, "DISCLOSURE_SCOPE")
    if current is None:
        return []
    scope = Scope.model_validate(current.payload["body"])
    issues = []
    if accountable is not None and current.actor_id != accountable:
        issues.append("owner changed")
    if scope.eu == "unknown":
        issues.append("EU applicability unknown")
    if scope.australia == "unknown":
        issues.append("Australian applicability unknown")
    row = _latest(rows, "DISCLOSURE_PACKET")
    packet = Packet.model_validate(row.payload["body"]) if row else None
    if packet and (packet.scope_event != current.sequence or packet.candidate_digest != digest
                   or row.actor_id != current.actor_id):
        packet = None
    for output in scope.outputs:
        test = packet.tests.get(output) if packet else None
        if not test or not test.assessed_at <= as_utc(at) < test.valid_until:
            issues.append(f"EU missing or stale test: {output}")
    if scope.information:
        policy = packet.policy if packet else None
        if not policy:
            issues.append("Australian publication missing")
        for field in ("information", "decisions"):
            mapped = getattr(policy, field) if policy else {}
            issues.extend(f"Australian unmapped {field}: {key}" for key in getattr(scope, field)
                          if key not in mapped)
        if policy and scope.australia == "mixed" and (policy.modes != scope.modes or not policy.published_at):
            issues.append("Australian publication date or decision modes missing or mismatched")
        if scope.includes_refusal_or_failure and not (policy and policy.refusal_or_failure_ref):
            issues.append("Australian refusal or failure unmapped")
    return issues


def disclosure_report(session, name, candidate_digest, *, as_of: datetime):
    """A missing scope is unknown and never proof of compliance."""
    rows = events(session, name, as_of=as_of, _verify_empty=True)
    scope = _latest(rows, "DISCLOSURE_SCOPE")
    return {"configured": scope is not None, "scope": scope.payload["body"] if scope else None,
            "gaps": gaps(rows, candidate_digest, as_of) if scope else ["applicability unknown"]}


def require_packet(rows, owner_name, digest, at):
    issues = gaps(rows, digest, at, accountable=owner_name)
    if issues:
        raise ValueError("DISCLOSURE: " + ", ".join(issues))
