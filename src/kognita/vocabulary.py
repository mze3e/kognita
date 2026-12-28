"""Closed vocabularies.

These are deliberately closed sets rather than free strings: a purpose outside
the registry, or an outcome nobody defined, is the kind of thing that turns an
audit into an argument. Domain packs supply their own *values* for regimes and
rule types, but never new members of these enums.
"""

from __future__ import annotations

from enum import Enum


class Outcome(str, Enum):
    """What the policy decision point concluded.

    ``OBSERVE`` exists for monitor-only deployments, where a decision is recorded
    without gating anything. Nothing in the core produces it; a pack must opt in
    explicitly.
    """

    DENY = "DENY"
    ESCALATE = "ESCALATE"
    HUMAN_APPROVAL = "HUMAN_APPROVAL"
    ALLOW = "ALLOW"
    OBSERVE = "OBSERVE"


class CheckResult(str, Enum):
    """The verdict of a single policy check."""

    PASS = "pass"
    FAIL = "fail"
    ESCALATE = "escalate"
    REQUIRES_HUMAN = "requires_human"


#: Which outcome each failing check result forces. Order matters: see
#: :func:`kognita.governance.resolve_outcome`.
_RESULT_TO_OUTCOME: dict[CheckResult, Outcome] = {
    CheckResult.FAIL: Outcome.DENY,
    CheckResult.ESCALATE: Outcome.ESCALATE,
    CheckResult.REQUIRES_HUMAN: Outcome.HUMAN_APPROVAL,
}

#: Severity order, most severe first. Resolution is fail-closed: the most severe
#: result present decides the outcome, so one FAIL among a hundred passes still
#: denies.
OUTCOME_PRECEDENCE: tuple[Outcome, ...] = (
    Outcome.DENY,
    Outcome.ESCALATE,
    Outcome.HUMAN_APPROVAL,
    Outcome.ALLOW,
)


class Classification(str, Enum):
    """Sensitivity of a piece of data, ordered from least to most restricted.

    Compare with :func:`classification_rank` rather than by string: the ordering
    is what entitlement filtering and the egress guard are built on.
    """

    C0 = "C0"  # public
    C1 = "C1"  # internal
    C2 = "C2"  # confidential — client-identifying
    C3 = "C3"  # restricted — need-to-know


_CLASSIFICATION_ORDER = {c: i for i, c in enumerate(Classification)}


def classification_rank(value: Classification | str) -> int:
    """Position of ``value`` in the sensitivity ordering (C0 = 0 … C3 = 3)."""
    return _CLASSIFICATION_ORDER[Classification(value)]


def at_or_below(value: Classification | str, ceiling: Classification | str) -> bool:
    """True when ``value`` is no more sensitive than ``ceiling``."""
    return classification_rank(value) <= classification_rank(ceiling)


class ActorType(str, Enum):
    """Who or what took an action."""

    HUMAN = "HUMAN"
    AGENT = "AGENT"
    SYSTEM = "SYSTEM"


class EventType(str, Enum):
    """The kinds of event the evidence plane records."""

    ASSURANCE = "ASSURANCE"
    CLAIM = "CLAIM"
    CLAIM_VERIFIED = "CLAIM_VERIFIED"
    #: A registered source version was superseded and its dependents were invalidated.
    SOURCE_SUPERSEDED = "SOURCE_SUPERSEDED"
    LEARNING_EXPORT = "LEARNING_EXPORT"
    #: An approved institutional standard, or a refused proposal or approval of one
    #: (allowed is false). Proposals are not writes. Chains from
    #: before 1.0 can also hold working and relationship memory.
    MEMORY_WRITE = "MEMORY_WRITE"
    POLICY_DECISION = "POLICY_DECISION"
    TOOL_CALL = "TOOL_CALL"
    RETRIEVAL = "RETRIEVAL"
    EXTERNAL_REVIEW_SUBMITTED = "EXTERNAL_REVIEW_SUBMITTED"
    ANCHOR_PUBLISHED = "ANCHOR_PUBLISHED"
    KEY_ROTATED = "KEY_ROTATED"
    KEY_REVOKED = "KEY_REVOKED"
    INCIDENT_OPENED = "INCIDENT_OPENED"
    INCIDENT_UPDATED = "INCIDENT_UPDATED"
    INCIDENT_CLOSED = "INCIDENT_CLOSED"
    REVALIDATION_TRIGGERED = "REVALIDATION_TRIGGERED"
    MODEL_CALL = "MODEL_CALL"
    APPROVAL = "APPROVAL"
    EGRESS = "EGRESS"
    POLICY_CHANGE = "POLICY_CHANGE"
    ERASURE = "ERASURE"
    #: The span of one client journey: opened, and runs or correlation ids attached.
    #: The roadmap names the interaction record; this member is the chain event for it.
    INTERACTION = "INTERACTION"
    ORIGINATION = "ORIGINATION"
    FINAL_DECISION = "FINAL_DECISION"
    #: A send to a client, or a public-lane send. The roadmap names the event.
    CLIENT_COMMUNICATION = "CLIENT_COMMUNICATION"
    #: Pause, override, restrict, recover, observe, and revoke on a live run.
    INTERVENTION = "INTERVENTION"
    #: A client complaint, correction, or other outcome linked to the interaction.
    OUTCOME = "OUTCOME"
    #: An unsafe draft, a verifier block, or other near miss that is not already a decision.
    NEAR_MISS = "NEAR_MISS"
    #: Risk-based review: a screen, a place on the review queue, or a review outcome.
    REVIEW = "REVIEW"
    #: An evaluation result recorded against an agent version and a model version.
    EVALUATION_RECORDED = "EVALUATION_RECORDED"


#: Communication levels, least consequential first. The roadmap names each one.
#: The order is the control floor: a higher level keeps every control below it.
COMMUNICATION_LEVELS: tuple[str, ...] = (
    "general information",
    "house view",
    "contextualized insight",
    "investment discussion",
    "product recommendation",
    "transaction",
)

#: When a client must be told that AI was involved. The roadmap names each one.
DISCLOSURE_TRIGGERS: tuple[str, ...] = (
    "AI generated content",
    "assisted analysis",
    "powers a chatbot",
    "materially contributed to a decision",
)


class ApprovalStatus(str, Enum):
    """Lifecycle of a regulated approval."""

    PENDING = "PENDING"
    MARKED = "MARKED"  # First signature in two-signature approvals
    APPROVED = "APPROVED"
    REJECTED = "REJECTED"
    EXPIRED = "EXPIRED"


class EgressDecision(str, Enum):
    """What the egress guard concluded about an outbound model call."""

    ALLOW = "ALLOW"
    REDACT = "REDACT"
    DENY = "DENY"


class FailureMode(str, Enum):
    """What the gateway does when a call cannot be written to the evidence store.

    ``FAIL_CLOSED`` refuses the call. ``DEGRADED`` may proceed only for a local
    model and content that is not client-identifying, and writes the decision
    and the model evidence once the store accepts them. Nothing in this set
    forwards a call without a decision.
    """

    FAIL_CLOSED = "FAIL_CLOSED"
    DEGRADED = "DEGRADED"


class StaleAction(str, Enum):
    """How a use case handles stale facts."""

    REFRESH = "REFRESH"
    SUPPRESS = "SUPPRESS"
    WARN = "WARN"
