"""The AI gateway — an explicit proxy in front of an OpenAI-compatible provider.

Agents point ``base_url`` at this process. The gateway does not intercept TLS
and it does not install a certificate. It governs the calls a deployment
configures to send here, and nothing else.

One request, in order:

1. Read the body just enough to build an :class:`~kognita.envelope.Envelope`.
   Principal and purpose come from authenticated headers or the bound client
   configuration. ``tool`` is ``model_call``. The subject is the model name.
2. Fill attributes the caller did not supply from the prompt, through
   :func:`kognita.governance.classifier_derived_envelope`. A typed
   classification already on the request is a floor: the classifier still
   runs on the prompt and can only raise it, never suppress or lower it.
3. :func:`kognita.governance.decide` before any byte is forwarded. A denial
   is returned here.
4. On allow, redact with the egress guard and forward to the upstream.
5. Restore redacted spans in the response.
6. Classify the response before it is returned.
7. Record ``MODEL_CALL`` and ``EGRESS`` by hash and reference. The prompt and
   the response are not copied into the evidence. A served version with no
   approved card is not returned. The stored decision stays as recorded, and
   a later ``DENY`` outcome event, linked to that decision and citing the
   model-card rule, records that the body was withheld.

Token totals and cost, when the provider response reports them, are added to
the :class:`~kognita.tools.Run` budget.

Identity, on this gateway only. Calls that do not come through here keep the
behavior they already have.

- Calls require a registered agent with a workload credential or a system
  trigger listed in the authenticated client configuration. Listed triggers
  still undergo all other governance checks and are recorded in evidence.
- Agent names require a matching workload secret in ``agent_credential`` and
  admission by the bound client configuration.

The failure mode is set per use case. A use case is the purpose string on the
envelope; the retention store already records that string as ``use_case``.
The default is fail closed: if the evidence store cannot record the call, the
gateway refuses it. Degraded mode may proceed only for a local model and
content that is not client-identifying, and writes the decision and the model
evidence once the store accepts them. A caller classification can raise that
label and cannot lower it: while the store is down the classifier still runs,
on the values that would be forwarded after JSON parsing, not the raw wire
text and not only the extracted prompt. A call
is never forwarded without a decision. If the policy snapshot cannot be read,
every mode refuses.
"""
from __future__ import annotations

import json
import base64 as _base64
from weakref import WeakValueDictionary as _WeakValueDictionary
import re
import sys
import threading
import time
import urllib.error
import urllib.request
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from datetime import datetime
from functools import lru_cache
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any
from urllib.parse import urlparse

from sqlmodel import Session

from kognita.approvals import ApprovalError
from kognita.canonical import canonical_hash, hash_text
from kognita.classify import PatternClassifier, classifier_record, most_sensitive
from kognita.db import session_scope
from kognita.egress import EgressGuard
from kognita.envelope import Check, Envelope, Evaluation, envelope_hash
from kognita.evidence import EvidenceWriter
from kognita.exceptions import KognitaError
from kognita.governance import (
    classifier_derived_envelope,
    decide,
    load_snapshot,
    record,
    resolve_outcome,
)
from kognita.retention import RetentionStore
from kognita.breaker import circuit_breaker_checks
from kognita.revocation import revocation_checks
from kognita.rules import build_registry
from kognita.usecases import (
    _served_model_citation,
    _matching_cards,
    endpoint_named,
    load_register,
    model_card_link,
    resolve_model_card,
)
from kognita.tools import (
    Run,
    ToolSpec as _ToolSpec,
    _budget_breaches,
    _budget_payload,
    _consume,
    _deny_for_budgets,
    _load_run,
    _refresh_run,
    _save_run,
)
from kognita.vocabulary import (
    ActorType,
    CheckResult,
    Classification,
    EgressDecision,
    EventType,
    FailureMode,
    Outcome,
    classification_rank,
)

_FORWARDED_HEADERS = frozenset({"content-type", "accept"})
# The gateway holds the one key sent upstream; a caller that presents a
# provider credential of its own is a finding (ROADMAP item 15), never a
# header the gateway relays on its behalf.
_CALLER_PROVIDER_KEY_HEADERS = frozenset({"authorization", "x-api-key", "api-key", "x-goog-api-key"})


class _EvidenceStoreUnavailable(KognitaError):
    """Raised when a call cannot be written to the evidence store."""


class _UpstreamUnavailable(KognitaError):
    """The configured upstream could not be reached."""


class _RunNotFound(KognitaError):
    """The request named a run that is not in the store."""


@dataclass
class _DeferredModel:
    """What :meth:`Gateway._emit` needs once the evidence store accepts writes."""

    decision: EgressDecision
    token_map: dict[str, str]
    sent: bool
    sent_body: bytes
    actor_type: ActorType
    actor_id: str
    response_record: dict[str, Any] | None
    tokens: int | None
    cost_usd: float | None
    received_text: str = ""
    response_payload: dict[str, Any] | None = None
    prompt_template_version: str | None = None


@dataclass
class _ModelCardDenial:
    """A served version that is withheld. Written after the stored decision.

    ``check`` names the gate: no approved card, or a revocation or circuit
    breaker that matches the version the provider actually served.
    """

    model: str
    version: str
    citation: str
    check: str = "USE_CASE_MODEL"


@dataclass
class _DeferredEvidence:
    """A decision, and the model evidence of a call that already proceeded.

    Held in the gateway process until the evidence store accepts writes. The
    bytes are what the model was sent and what it returned, so the retained
    hashes match a call that was recorded at the time.
    """

    evaluation: Evaluation
    classification: Classification
    decided_at: datetime
    decision_budget: dict[str, Any] | None
    run: Run | None = None
    save_run: bool = False
    model: _DeferredModel | None = None
    model_card_denial: _ModelCardDenial | None = None
    _revalidation: dict[str, Any] | None = None
    _minimization: dict[str, Any] | None = None
    _delivery: dict[str, Any] | None = None


@dataclass(frozen=True)
class ClientConfiguration:
    """The authenticated client this gateway is bound to.

    ``agent_names`` is the set of agent names the client may present.
    ``system_triggers`` is the set of approved system triggers. ``agent_name``
    and ``system_trigger`` are the identities the session itself carries when
    a request header does not. ``principal`` and ``purpose`` are the
    authenticated values. A request header may repeat them but cannot change
    them: a principal or purpose header that differs is denied, the same way
    an agent name outside ``agent_names`` is.
    """

    principal: str
    purpose: str
    agent_names: frozenset[str] = field(default_factory=frozenset)
    system_triggers: frozenset[str] = field(default_factory=frozenset)
    actor_location: str = ""
    agent_name: str | None = None
    system_trigger: str | None = None
    standalone_http: bool = False

    def __post_init__(self) -> None:
        names = set(self.agent_names)
        if self.agent_name:
            names.add(self.agent_name)
        triggers = set(self.system_triggers)
        if self.system_trigger:
            triggers.add(self.system_trigger)
        object.__setattr__(self, "agent_names", frozenset(names))
        object.__setattr__(self, "system_triggers", frozenset(triggers))


@dataclass
class GatewayResponse:
    """What the gateway returns to the caller. ``evaluation`` is set once one was recorded."""

    status: int
    body: bytes
    headers: dict[str, str] = field(default_factory=dict)
    evaluation: Evaluation | None = None
    response_classifier: dict[str, Any] | None = None


class _GatewayPack:
    """Attributes and rules when a deployment does not pass its own pack.

    Policies in the store still apply. This pack does not invent subjects.
    """

    name = "gateway"

    def load_subjects(self, envelope: Envelope, session: Any) -> dict[str, Any]:
        return {}

    def resolve_attributes(self, envelope: Envelope, subjects: dict[str, Any]) -> dict[str, Any]:
        return {}

    def rules(self) -> dict[str, Any]:
        return build_registry()


Transport = Callable[[str, str, Mapping[str, str], bytes], tuple[int, Mapping[str, str], bytes]]

_MODEL_PATHS = frozenset({
    "/v1/chat/completions", "/v1/completions", "/v1/responses", "/v1/embeddings",
})


def _headers(headers: Mapping[str, str]) -> dict[str, str]:
    return {str(key).lower(): "" if value is None else str(value) for key, value in headers.items()}


def _is_local(url: str) -> bool:
    host = (urlparse(url).hostname or "").lower().strip("[]")
    return host in {"localhost", "127.0.0.1", "::1"}


def _upstream_url(upstream: str, path: str) -> str:
    suffix = path if path.startswith("/") else f"/{path}"
    return upstream.rstrip("/") + suffix


def _content_text(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict):
                text = item.get("text")
                if isinstance(text, str):
                    parts.append(text)
        return "\n".join(part for part in parts if part)
    return ""


def _request_content_text(content: Any) -> tuple[str, bool]:
    """Extract supported content; unknown shapes must fail admission."""
    if content is None:
        return "", True
    if isinstance(content, str):
        return content, True
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, str):
                parts.append(item)
            elif (
                isinstance(item, dict)
                and item.get("type") in (None, "text", "input_text", "output_text")
                and isinstance(item.get("text"), str)
            ):
                parts.append(_forwarded_text(item))
            else:
                return "", False
        return "\n".join(part for part in parts if part), True
    return "", False


# Bounded screening work: a model request may be large, but never unbounded.
_SCREEN_MAX_DEPTH = 64
_SCREEN_MAX_NODES = 100_000
_SCREEN_MAX_CHARS = 4 * 1024 * 1024


def _forwarded_text(payload: Any) -> str:
    """Strings the provider reads after parsing the JSON body.

    The wire text is not that text. A unicode escape is decoded before the
    value is used, so the classifier has to see the parsed value.
    """
    parts: list[str] = []
    nodes = 0
    size = 0

    def walk(value: Any, depth: int) -> None:
        nonlocal nodes, size
        nodes += 1
        if depth > _SCREEN_MAX_DEPTH or nodes > _SCREEN_MAX_NODES:
            raise ValueError("S5-UNSUPPORTED-CONTENT")
        if isinstance(value, str):
            size += len(value) + 1
            if size > _SCREEN_MAX_CHARS:
                raise ValueError("S5-UNSUPPORTED-CONTENT")
            if value:
                parts.append(value)
            return
        if isinstance(value, Mapping):
            for key, item in value.items():
                walk(key, depth + 1)
                walk(item, depth + 1)
            return
        if isinstance(value, list):
            for item in value:
                walk(item, depth + 1)

    walk(payload, 0)
    return "\n".join(parts)


def _redact_payload(payload: Any, redactor: Any) -> tuple[Any, dict[str, str]]:
    """Redact decoded keys and values with one token namespace across the request."""
    token_map: dict[str, str] = {}
    tokens: dict[str, str] = {}
    counters: dict[str, int] = {}

    def walk(value: Any) -> Any:
        if isinstance(value, str):
            text, local = redactor.redact(value)
            replacements: dict[str, str] = {}
            for token, original in local.items():
                if original not in tokens:
                    label = token.rsplit("_", 1)[0]
                    counters[label] = counters.get(label, 0) + 1
                    shared = f"{label}_{counters[label]}]"
                    tokens[original] = shared
                    token_map[shared] = original
                replacements[token] = tokens[original]
            # Substitute once so renumbered tokens cannot collide with local ones.
            if replacements:
                text = re.sub(
                    "|".join(re.escape(token) for token in replacements),
                    lambda match: replacements[match.group(0)], text,
                )
            return text
        if isinstance(value, dict):
            result = {}
            for key, item in value.items():
                redacted_key = walk(key)
                if redacted_key in result:
                    raise ValueError("S5-UNSUPPORTED-CONTENT")
                result[redacted_key] = walk(item)
            return result
        if isinstance(value, list):
            return [walk(item) for item in value]
        return value

    return walk(payload), token_map


def _message_text(message: Mapping[str, Any]) -> tuple[str, bool]:
    """Validate message content and screen all remaining provider-visible fields."""
    text, supported = _request_content_text(message.get("content"))
    calls = message.get("tool_calls", [])
    if not isinstance(calls, list):
        supported = False
        calls = []
    for call in calls:
        function = call.get("function") if isinstance(call, dict) else None
        if not isinstance(function, dict) or not isinstance(function.get("arguments"), str):
            supported = False
    if "function_call" in message:
        function = message["function_call"]
        if not isinstance(function, dict) or not isinstance(function.get("arguments"), str):
            supported = False
    extra = _forwarded_text({
        key: value for key, value in message.items()
        if key not in {"content", "role", "tool_call_id"}
    })
    return "\n".join(part for part in (text, extra) if part), supported


def _prompt_text_and_support(payload: Mapping[str, Any]) -> tuple[str, bool]:
    """Collect provider-visible text and validate request content shapes."""
    # Screen the whole body once so keys share the values' traversal budget.
    try:
        forwarded = _forwarded_text(payload)
    except ValueError:
        return "", False
    parts: list[str] = []
    supported = True
    messages = payload.get("messages")
    if isinstance(messages, list):
        for message in messages:
            if not isinstance(message, dict):
                supported = False
                continue
            text, ok = _message_text(message)
            supported = supported and ok
            if text:
                parts.append(text)
    elif messages is not None:
        supported = False
    for key in ("prompt", "input", "instructions"):
        if key in payload:
            value = payload.get(key)
            if key == "input" and isinstance(value, list):
                input_parts: list[str] = []
                ok = True
                for item in value:
                    if (
                        isinstance(item, dict)
                        and item.get("type") in (None, "message")
                        and item.get("role") in ("user", "assistant", "system", "developer")
                        and "content" in item
                    ):
                        item_text, item_ok = _message_text(item)
                    else:
                        item_text, item_ok = _request_content_text([item])
                    ok = ok and item_ok
                    if item_text:
                        input_parts.append(item_text)
                text = "\n".join(input_parts)
            else:
                text, ok = _request_content_text(value)
            supported = supported and ok
            if text:
                parts.append(text)
    extra = _forwarded_text({
        key: value for key, value in payload.items()
        if key not in {"messages", "prompt", "input", "instructions", "model"}
    })
    if extra:
        parts.append(extra)
    return forwarded, supported


def _prompt_text(payload: Mapping[str, Any]) -> str:
    """The prose the provider will see. Typed fields other than text are left out."""
    text, _ = _prompt_text_and_support(payload)
    return text


def _response_text(payload: Mapping[str, Any]) -> str:
    # Provider extensions and function arguments can also be delivered.
    return _forwarded_text(payload)


def _json_object(text: str) -> dict[str, Any] | None:
    try:
        value = json.loads(text)
    except json.JSONDecodeError:
        return None
    if isinstance(value, dict):
        return value
    return None


def _template_version(headers: Mapping[str, str]) -> str | None:
    value = headers.get("prompt_template_version") or headers.get("prompt-template-version")
    return value or None


def _reported_model(
    requested: str, response: Mapping[str, Any] | None
) -> tuple[str, str | None]:
    """Model name and version as the provider reported them.

    The request names the model that was asked for. A response ``model`` is the
    name the provider says it served. ``model_version`` is that field when the
    provider sends one, otherwise the response ``model`` string. A provider that
    reports neither leaves the version empty.
    """
    if not isinstance(response, dict):
        return requested, None
    reported = response.get("model")
    name = reported if isinstance(reported, str) and reported else requested
    version = response.get("model_version")
    if isinstance(version, str) and version:
        return name, version
    if isinstance(reported, str) and reported:
        return name, reported
    return name, None


def _usage(payload: Mapping[str, Any]) -> tuple[int | None, float | None]:
    """Token total and cost, only when the provider response reports them."""
    usage = payload.get("usage")
    if not isinstance(usage, dict):
        return None, None
    total = usage.get("total_tokens")
    if isinstance(total, bool) or not isinstance(total, (int, float)):
        prompt = usage.get("prompt_tokens")
        completion = usage.get("completion_tokens")
        numbers = [
            value
            for value in (prompt, completion)
            if not isinstance(value, bool) and isinstance(value, (int, float))
        ]
        total = sum(numbers) if numbers else None
    tokens = int(total) if isinstance(total, (int, float)) and not isinstance(total, bool) else None
    cost_value = usage.get("cost_usd", usage.get("cost"))
    if isinstance(cost_value, bool) or not isinstance(cost_value, (int, float)):
        cost = None
    else:
        cost = float(cost_value)
    return tokens, cost


def _with_checks(evaluation: Evaluation, extra: Sequence[Check]) -> Evaluation:
    if not extra:
        return evaluation
    checks = evaluation.checks + tuple(extra)
    return Evaluation(
        request_id=evaluation.request_id,
        outcome=resolve_outcome(checks),
        checks=checks,
        attributes=evaluation.attributes,
        envelope=evaluation.envelope,
        as_of=evaluation.as_of,
        envelope_hash=envelope_hash(evaluation.envelope, evaluation.attributes, checks),
    )


from kognita._fleet import _external_agent

def _credential_checks(session: Session, name: str | None, headers: Mapping[str, str]) -> list[Check]:
    from kognita.credentials import verify

    try:
        valid = bool(name) and verify(session, name, headers.get("agent_credential"))
    except Exception:
        valid = False
    return [Check(check="AGENT_CREDENTIAL", regime="INTERNAL",
                  result=CheckResult.PASS if valid else CheckResult.FAIL,
                  citation="S2-CREDENTIAL: valid workload credential bound to agent required")]


def _identity(
    client: ClientConfiguration, headers: Mapping[str, str]
) -> tuple[str | None, str | None, list[Check]]:
    """Resolve the caller to an agent or a system trigger.

    A matching registered agent is not denied here; the registry and the kill
    switch still run inside :func:`kognita.governance.decide`. An approved
    system trigger is not denied here either. Anything else is.
    """
    claimed = headers.get("agent_name") or None
    agent_name = claimed or client.agent_name
    trigger = headers.get("system_trigger") or client.system_trigger
    if trigger and trigger not in client.system_triggers:
        return agent_name, trigger, [Check(
            check="SYSTEM_TRIGGER", regime="INTERNAL", result=CheckResult.FAIL,
            citation="S2-SYSTEM-TRIGGER: system trigger is not approved for this client configuration",
        )]
    if agent_name:
        if agent_name not in client.agent_names:
            return agent_name, None, [
                Check(
                    check="AGENT_IDENTITY",
                    regime="INTERNAL",
                    result=CheckResult.FAIL,
                    citation=(
                        "agent name does not match the authenticated client configuration"
                    ),
                )
            ]
        return agent_name, None, []

    if trigger and trigger in client.system_triggers:
        return None, trigger, [
            Check(
                check="SYSTEM_TRIGGER",
                regime="INTERNAL",
                result=CheckResult.PASS,
                citation=f"S2-SYSTEM-TRIGGER: approved system trigger {trigger}",
            )
        ]
    return None, None, [
        Check(
            check="AGENT_IDENTITY",
            regime="INTERNAL",
            result=CheckResult.FAIL,
            citation=(
                "no agent name; a registered agent or an approved system trigger is required"
            ),
        )
    ]


def _bound_principal(
    client: ClientConfiguration,
    headers: Mapping[str, str],
    purposes: Sequence[str] = (),
) -> tuple[str, str, list[Check]]:
    """Principal and purpose from the authenticated client configuration.

    Request headers are not authenticated. A principal header that repeats
    the bound principal is accepted; one that names anybody else is denied,
    so a caller cannot borrow a pilot user's name or another subject's
    identity. A purpose header may pick a purpose the deployment configured
    (``purposes``, or the client's own purpose); any other purpose header is
    denied. The envelope carries the bound principal.
    """
    checks: list[Check] = []
    claimed_principal = headers.get("principal") or None
    if claimed_principal is not None and claimed_principal != client.principal:
        checks.append(
            Check(
                check="AGENT_IDENTITY",
                regime="INTERNAL",
                result=CheckResult.FAIL,
                citation="principal header does not match the authenticated client configuration",
            )
        )
    purpose = client.purpose
    claimed_purpose = headers.get("purpose") or None
    if claimed_purpose is not None and claimed_purpose != client.purpose:
        if claimed_purpose in set(purposes):
            purpose = claimed_purpose
        else:
            checks.append(
                Check(
                    check="AGENT_IDENTITY",
                    regime="INTERNAL",
                    result=CheckResult.FAIL,
                    citation=(
                        "purpose header is not a purpose configured for this client"
                    ),
                )
            )
    return client.principal, purpose, checks


def _model_call_spec(agent: Any | None) -> _ToolSpec:
    """The approved-tool shape for ``model_call``, from the agent's own manifest.

    Falls back to the least-privileged read defaults when the agent (or its
    ``model_call`` entry) is missing, so an unconfigured agent gets no extra
    isolation exemptions.
    """
    permission = (agent.tool_allowlist or {}).get("model_call", {}) if agent else {}
    return _ToolSpec(
        name="model_call",
        fn=lambda *_args, **_kwargs: None,
        required_level=permission.get("required_level", 0),
        verb=permission.get("verb", "read"),
        external=bool(permission.get("external", False)),
        client_data=bool(permission.get("client_data", False)),
        public_content=bool(permission.get("public_content", False)),
    )


def _budget_block(
    run: Run, *, classification: Classification, now: datetime
) -> list[str]:
    """Caps already exhausted, plus the caps the next call would cross.

    Token and cost figures from a previous provider response count. This call
    does not yet know its own usage, so a budget that is already spent is a
    denial before anything is forwarded.
    """
    blocked: list[str] = []
    if run.max_tokens is not None and run.tokens_used >= run.max_tokens:
        blocked.append("max_tokens")
    if run.max_cost_usd is not None and run.cost_usd_used >= run.max_cost_usd:
        blocked.append("max_cost_usd")
    for name in _budget_breaches(
        run,
        classification=classification,
        cost_usd=None,
        tokens=None,
        now=now,
    ):
        if name not in blocked:
            blocked.append(name)
    return blocked


def _apply_usage(run: Run, *, tokens: int | None, cost_usd: float | None) -> None:
    if tokens is not None:
        run.tokens_used += tokens
    if cost_usd is not None:
        run.cost_usd_used += cost_usd


class _NoProviderRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *args, **kwargs):
        return None


@lru_cache(maxsize=1)
def _provider_opener() -> urllib.request.OpenerDirector:
    # Built once, as urlopen does. Each new opener loads the CA store again.
    return urllib.request.build_opener(_NoProviderRedirect())


def _urllib_transport(
    method: str, url: str, headers: Mapping[str, str], body: bytes
) -> tuple[int, Mapping[str, str], bytes]:
    request = urllib.request.Request(url, data=body, headers=dict(headers), method=method)
    try:
        with _provider_opener().open(request, timeout=60) as response:
            return response.status, dict(response.headers), response.read()
    except urllib.error.HTTPError as exc:
        if 300 <= exc.code < 400:
            exc.close()
            return 502, {}, b'{"error":"provider redirect refused"}'
        raw = exc.read()
        return exc.code, dict(exc.headers), raw
    except urllib.error.URLError as exc:
        raise _UpstreamUnavailable(str(exc.reason)) from exc


def _json_response(status: int, payload: Mapping[str, Any], **extra: Any) -> GatewayResponse:
    return GatewayResponse(
        status=status,
        body=json.dumps(payload).encode("utf-8"),
        headers={"content-type": "application/json"},
        **extra,
    )


def _annotate_endpoint(response: GatewayResponse, flagged: bool) -> GatewayResponse:
    """Mark whether the upstream is an AI endpoint no use case names.

    The flag is a discovery signal. It does not change the decision.
    """
    headers = dict(response.headers)
    headers["x-kognita-unregistered-ai-endpoint"] = "true" if flagged else "false"
    return replace(response, headers=headers)


def _governed_reply(session, response):
    """Only persisted gateway decisions may attest a non-streaming completion."""
    from kognita.models import Approval, EvidenceEvent, as_utc
    from sqlmodel import select

    evaluation = response.evaluation
    if evaluation is None or not evaluation.decision_id:
        raise _EvidenceStoreUnavailable("no recorded model decision")
    event_id = session.exec(select(EvidenceEvent.id).where(
        EvidenceEvent.correlation_id == evaluation.request_id,
        EvidenceEvent.event_type == EventType.POLICY_DECISION,
    ).order_by(EvidenceEvent.sequence.desc()).limit(1)).first()
    citations = list(dict.fromkeys(c.citation for c in evaluation.basis() if c.citation))
    if not event_id or not citations:
        raise _EvidenceStoreUnavailable("missing decision evidence")
    refs = dict(decisionId=str(evaluation.decision_id), evidenceId=str(event_id),
                outcome=evaluation.outcome.value, citations=citations)
    if evaluation.approval_required:
        approval = session.exec(select(Approval).where(
            Approval.decision_id == evaluation.decision_id,
            Approval.envelope_hash == evaluation.envelope_hash,
        )).one()
        refs.update(approvalId=str(approval.id), expiresAt=as_utc(approval.expires_at).isoformat())
    try:
        payload = json.loads(response.body)
    except (ValueError, UnicodeError):
        payload = None
    if not isinstance(payload, dict):
        return _json_response(502, {"error": "expected a JSON model response"})
    # Never trust references supplied by a model provider.
    for key in ("decisionId", "evidenceId", "approvalId", "citations"):
        payload.pop(key, None)
    payload["governance"] = refs
    return replace(response, body=json.dumps(payload).encode(),
                   headers={**response.headers, "x-kognita-governance": "required"})


def _denied(evaluation: Evaluation) -> GatewayResponse:
    return _json_response(
        403,
        {
            "outcome": evaluation.outcome.value,
            "request_id": evaluation.request_id,
            "checks": [check.to_dict() for check in evaluation.basis()],
        },
        evaluation=evaluation,
    )


def _deferred_response_outcome(evaluation: Evaluation, checks: Sequence[Check]) -> Evaluation:
    final = _with_checks(evaluation, checks)
    attributes = {**final.attributes, "_response_checks": [c.to_dict() for c in checks]}
    return replace(final, attributes=attributes,
        envelope_hash=envelope_hash(final.envelope, attributes, final.checks))


def _copy_run(run: Run) -> Run:
    return replace(run, approvals_pending=list(run.approvals_pending))


def _client_data(classification: Classification) -> bool:
    """True at C2 and above. C2 is client-identifying; C3 is tighter."""
    return classification_rank(classification) >= classification_rank(Classification.C2)


def _degraded_may_proceed(upstream: str, classification: Classification) -> bool:
    """Degraded mode proceeds only for a local model with no client data."""
    return _is_local(upstream) and not _client_data(classification)


def _degraded_label(
    classifier: Any,
    payload: Any,
    classification: Classification,
    hint: Classification | None,
) -> Classification:
    """The label the degraded gate uses once the store has refused the write.

    ``hint`` is the caller classification. It is a floor: the classifier can
    raise it, and the caller cannot lower what the parsed values support.
    Those values are what the provider reads after JSON parsing. The raw wire
    text is not.
    """
    return most_sensitive(
        [classification, classifier.classify(_forwarded_text(payload), hint=hint)]
    )


def _with_classification(evaluation: Evaluation, classification: Classification) -> Evaluation:
    """The same decision, with the label the degraded gate actually used."""
    if evaluation.attributes.get("classification") == classification.value:
        return evaluation
    attributes = dict(evaluation.attributes)
    attributes["classification"] = classification.value
    return replace(
        evaluation,
        attributes=attributes,
        envelope_hash=envelope_hash(evaluation.envelope, attributes, evaluation.checks),
    )


def _refuse_degraded(
    evaluation: Evaluation, classification: Classification, upstream: str
) -> Evaluation:
    """The decision that refuses a degraded call the store cannot record."""
    extra: list[Check] = []
    if not _is_local(upstream):
        extra.append(
            Check(
                check="FAILURE_MODE",
                regime="INTERNAL",
                result=CheckResult.FAIL,
                citation=(
                    "a remote model may not be called while the evidence store is unavailable"
                ),
            )
        )
    if _client_data(classification):
        extra.append(
            Check(
                check="FAILURE_MODE",
                regime="INTERNAL",
                result=CheckResult.FAIL,
                citation=(
                    f"{classification.value} content is client-identifying or tighter and "
                    "may not be sent while the evidence store is unavailable"
                ),
            )
        )
    return _with_checks(evaluation, extra)


def _model_evidence(
    *,
    decision: EgressDecision,
    token_map: Mapping[str, str],
    sent: bool,
    sent_body: bytes,
    actor_type: ActorType,
    actor_id: str,
    response_record: dict[str, Any] | None,
    tokens: int | None,
    cost_usd: float | None,
    received_text: str = "",
    response_payload: Mapping[str, Any] | None = None,
    prompt_template_version: str | None = None,
) -> _DeferredModel:
    payload = dict(response_payload) if response_payload is not None else None
    return _DeferredModel(
        decision=decision,
        token_map=dict(token_map),
        sent=sent,
        sent_body=sent_body,
        actor_type=actor_type,
        actor_id=actor_id,
        response_record=response_record,
        tokens=tokens,
        cost_usd=cost_usd,
        received_text=received_text,
        response_payload=payload,
        prompt_template_version=prompt_template_version,
    )


_held_gateways = _WeakValueDictionary()
# Secrets are never written to a continuation. A resumed call forwards
# without the caller's provider credential.
_UNRETAINED_HEADERS = frozenset({"agent_credential", "authorization", "proxy-authorization",
                                 "x-api-key", "api-key", "x-goog-api-key", "cookie"})


def _gateway_binding(gateway):
    return canonical_hash({
        "upstream": gateway.upstream, "provider": gateway.provider,
        "client": {key: sorted(value) if isinstance(value, frozenset) else value
                   for key, value in vars(gateway.client).items()},
        "purposes": list(gateway.purposes),
        "pack": [type(gateway.pack).__module__, type(gateway.pack).__qualname__,
                 getattr(gateway.pack, "name", None)],
        "store": str(gateway.engine.url),
    })


def _resume_gateway(session, payload, evaluation, run):
    gateway = _held_gateways.get(payload["_gateway_binding"])
    if gateway is None:
        raise ApprovalError("APPROVAL-CONTINUATION: bound gateway is unavailable")
    return gateway._handle(session, "POST", payload["_gateway_path"],
        payload["_gateway_headers"], _base64.b64decode(payload["_gateway_body"]),
        run=run, _held=(payload, evaluation))


class Gateway:
    """OpenAI-compatible proxy. ``transport`` replaces the network in tests.

    ``failure_mode`` maps a use case to :class:`~kognita.vocabulary.FailureMode`.
    A use case is the purpose string on the envelope. A use case with no entry
    fails closed.
    """

    def __init__(
        self,
        *,
        engine: Any,
        evidence: EvidenceWriter,
        upstream: str,
        client: ClientConfiguration,
        pack: Any | None = None,
        purposes: Sequence[str] = (),
        egress: EgressGuard | None = None,
        classifier: Any | None = None,
        transport: Transport | None = None,
        run: Run | None = None,
        provider: str | None = None,
        provider_key: str | None = None,
        failure_mode: Mapping[str, FailureMode | str] | None = None,
    ) -> None:
        self.engine = engine
        self.evidence = evidence
        self.upstream = upstream
        self.provider = provider
        # The gateway's own upstream credential. Never read from a request,
        # never written to evidence, a continuation, or a log line.
        self.provider_key = provider_key
        self.client = client
        self.pack = pack if pack is not None else _GatewayPack()
        self.purposes = purposes
        self.egress = egress if egress is not None else EgressGuard()
        self.classifier = classifier if classifier is not None else PatternClassifier()
        self.transport = transport if transport is not None else _urllib_transport
        self.run = run
        # Keys are use cases. A use case is the purpose string on the envelope.
        # A use case with no entry fails closed. There is no pass-through mode.
        self.failure_mode = {
            str(use_case): FailureMode(mode) for use_case, mode in (failure_mode or {}).items()
        }
        self._incident_pending = []
        self._deferred: list[_DeferredEvidence] = []
        self._deferred_lock = threading.Lock()
        _held_gateways[_gateway_binding(self)] = self

    def serve(self, host: str = "127.0.0.1", port: int = 8080) -> None:
        """Serve ``http://{host}:{port}/v1`` until the process stops.

        The upstream URL is the provider origin, for example
        ``https://api.openai.com``. Clients set ``base_url`` to this server's
        ``/v1`` prefix.
        """
        self._make_server(host, port).serve_forever()

    def _make_server(self, host: str, port: int) -> ThreadingHTTPServer:
        gateway = self

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self) -> None:  # noqa: N802
                try:
                    length = int(self.headers.get("Content-Length", "0") or "0")
                except ValueError:
                    length = 0
                body = self.rfile.read(length) if length > 0 else b""
                result = gateway.handle(self.command, self.path, self.headers, body)
                payload = result.body
                self.send_response(result.status)
                for key, value in result.headers.items():
                    self.send_header(key, value)
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)

            def do_GET(self) -> None:  # noqa: N802
                if self.path != "/health":
                    self._method_not_allowed()
                    return
                # Liveness only. No provider request, inventory or keys.
                self.send_response(204)
                self.send_header("Cache-Control", "no-store")
                self.end_headers()

            def do_PUT(self) -> None:  # noqa: N802
                self._method_not_allowed()

            def _method_not_allowed(self) -> None:
                body = b'{"error":"the gateway only proxies model calls"}'
                self.send_response(405)
                self.send_header("content-type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def log_message(self, fmt: str, *args: Any) -> None:
                sys.stderr.write("%s - %s\n" % (self.log_date_time_string(), fmt % args))

        return ThreadingHTTPServer((host, port), Handler)

    def handle(
        self,
        method: str,
        path: str,
        headers: Mapping[str, str],
        body: bytes,
        *,
        session: Session | None = None,
        run: Run | None = None,
    ) -> GatewayResponse:
        """Govern one request. A supplied ``session`` is left for the caller to commit."""
        # A remote caller cannot select a legacy deployment by dropping a
        # header. Injected sessions and runs are trusted in-process APIs.
        incoming = _headers(headers)
        if session is None and run is None and self.run is None:
            if self.client.standalone_http is True:
                if path == "/v1/runs" or "x-kognita-governance" in incoming:
                    return _json_response(403, {"error": "standalone endpoint"})
            elif incoming.get("delegation_id") and incoming.get("x-kognita-governance") != "required":
                return _json_response(403, {"error": "governed run required"})
        self._flush_deferred()
        self._flush_incidents()
        failures = len(self.evidence.telemetry_failures)
        started = time.perf_counter() if self.evidence.telemetry is not None else None
        if session is None:
            try:
                with session_scope(self.engine) as owned:
                    response = self._handle(owned, method, path, headers, body, run=run)
            except _EvidenceStoreUnavailable:
                response = _json_response(503, {"error": "evidence store unavailable", "rule_id": "R13"})
        else:
            try:
                response = self._handle(session, method, path, headers, body, run=run)
            except _EvidenceStoreUnavailable:
                session.rollback()
                response = _json_response(503, {"error": "evidence store unavailable", "rule_id": "R13"})
        if response.status == 503:
            self._queue_incident("gateway_outage", "R13: gateway evidence unavailable")
        return self._note_telemetry(response, started, failures)

    def _note_telemetry(
        self,
        response: GatewayResponse,
        started: float | None,
        failures: int,
    ) -> GatewayResponse:
        """Export latency beside the decision, then surface an export failure.

        The status, the body, and the evaluation are the decision that was
        already recorded. The header is only set when an export failed.
        """
        if started is not None:
            correlation = ""
            if response.evaluation is not None:
                correlation = response.evaluation.request_id
            self.evidence.observe(
                {
                    "kind": "latency",
                    "seconds": time.perf_counter() - started,
                    "correlation_id": correlation,
                }
            )
        if len(self.evidence.telemetry_failures) == failures:
            return response
        headers = dict(response.headers)
        headers["x-kognita-telemetry-export"] = "failed"
        return replace(response, headers=headers)

    def _store(self, fn: Callable[[], Any]) -> Any:
        try:
            return fn()
        except _EvidenceStoreUnavailable:
            raise
        except Exception as exc:
            raise _EvidenceStoreUnavailable(str(exc)) from exc

    @staticmethod
    def _reserve_writer(session):
        # Reserve before SAVEPOINT reads so concurrent retries queue instead
        # of trying to upgrade competing SQLite read transactions.
        if session.get_bind().dialect.name == "sqlite":
            session.connection().exec_driver_sql("UPDATE evidence_events SET sequence = sequence WHERE 0")

    def _open_run(self, session, headers):
        from uuid import uuid5, NAMESPACE_URL
        from sqlalchemy import update
        from kognita.models import Agent, RunRecord, _RunScope
        from kognita.authority import _lineage_valid
        from kognita._fleet import _run_checks
        from kognita._isolation import _emit

        denied = _json_response(403, {"error": "run unavailable"})
        name, trigger, checks = _identity(self.client, headers)
        principal, purpose, extra = _bound_principal(self.client, headers, self.purposes)
        did = headers.get("delegation_id")
        if (not did or not name or trigger or checks or extra or headers.get("agent_name") != name
                or headers.get("principal") != principal or headers.get("purpose") != purpose
                or any(c.result != CheckResult.PASS for c in _credential_checks(session, name, headers))):
            return denied
        # Serialize creation with run rotation. One delegation has one shared budget.
        session.execute(update(Agent).where(Agent.name == name).values(name=Agent.name))
        now = self.evidence.clock()
        snapshot = load_snapshot(session, as_of=now, _evidence=self.evidence, _agent_name=name)
        agent = snapshot.agents.get(name)
        grant = next((r[3] for r in snapshot._authority if r[0] == did and r[1] == "delegation"), {})
        if (not agent or agent.kill_switch or agent.principal != principal or purpose not in (agent.use_cases or [])
                or not _lineage_valid(did, snapshot._authority, now)
                or grant.get("_run") or grant.get("_parent")
                or grant.get("agent") != name or grant.get("human") != principal
                or grant.get("purpose") != purpose or grant.get("jurisdiction") != self.client.actor_location
                or any(c.result != CheckResult.PASS for c in _credential_checks(session, name, headers))):
            _emit(session, self.evidence, name, "RUN_OPEN_DENIED")
            return denied
        rid = str(uuid5(NAMESPACE_URL, "kognita:delegation:" + did))
        if session.get(RunRecord, rid, populate_existing=True):
            if not session.get(_RunScope, rid, populate_existing=True):
                return denied
            bound = _load_run(session, rid)
            from kognita.tools import _wall_clock_exceeded
            if (bound.control_state != "live" or _wall_clock_exceeded(bound, now)
                    or (bound.max_calls is not None and bound.calls_used >= bound.max_calls)):
                return denied
        else:
            bound = Run(id=rid, max_calls=32, wall_clock_seconds=3600, started_at=now)
        envelope = Envelope(principal=principal, purpose=purpose, agent_name=name,
                            delegation_id=did, tool="open_run", actor_location=self.client.actor_location)
        if any(c.result != CheckResult.PASS for c in _run_checks(session, bound, envelope, self.evidence)):
            return denied
        response = _json_response(200, {"runId": rid})
        response.headers["x-kognita-governance"] = "required"
        return response

    def _handle(
        self,
        session: Session,
        method: str,
        path: str,
        raw_headers: Mapping[str, str],
        body: bytes,
        *,
        run: Run | None,
        _held: Any = None,
        _model_retry: bool = False,
    ) -> GatewayResponse:
        headers = _headers(raw_headers)
        governed = headers.get("x-kognita-governance") == "required"
        if method.upper() != "POST":
            return _json_response(405, {"error": "the gateway only proxies model calls"})
        try:
            payload = json.loads(body.decode("utf-8")) if body else None
        except (UnicodeDecodeError, json.JSONDecodeError):
            return _json_response(400, {"error": "request body is not JSON"})
        if path == "/v1/model-approvals":
            def resolve():
                self._reserve_writer(session)
                with session.begin_nested():
                    return self._model_approval(session, headers, payload)
            return self._store(resolve)
        if path == "/v1/runs":
            if (not governed or payload != {} or self.run or run or _held
                    or "run_id" in headers or "system_trigger" in headers):
                return _json_response(400, {"error": "invalid run request"})
            def allocate():
                self._reserve_writer(session)
                with session.begin_nested():
                    return self._open_run(session, headers)
            return self._store(allocate)
        if not isinstance(payload, dict) or not isinstance(payload.get("model"), str) or not payload["model"]:
            return _json_response(400, {"error": "request body has no model"})
        if payload.get("stream") is True:
            return _json_response(
                400,
                {"error": "a streamed response cannot be restored or classified"},
            )

        typed: Classification | None = None
        if headers.get("classification"):
            try:
                typed = Classification(headers["classification"])
            except ValueError:
                return _json_response(400, {"error": "classification is not a known value"})

        agent_name, trigger, identity_checks = _identity(self.client, headers)
        principal, purpose, principal_checks = _bound_principal(
            self.client, headers, self.purposes
        )
        admitted = trigger if agent_name is None and any(
            check.check == "SYSTEM_TRIGGER" and check.result is CheckResult.PASS
            for check in identity_checks
        ) else None
        if admitted:
            credential_checks = []
        elif _held is None:
            credential_checks = _credential_checks(session, agent_name, headers)
        else:
            from kognita.models import _WorkloadCredential
            digest = _held[0].get("_credential_digest")
            credential = session.get(_WorkloadCredential, digest, populate_existing=True) if digest else None
            credential_checks = [] if credential and not credential.revoked and credential.agent_name == agent_name else [
                Check(check="S2-CREDENTIAL", citation="S2-CREDENTIAL",
                      regime="INTERNAL", result=CheckResult.FAIL)]
        identity_checks = identity_checks + principal_checks + credential_checks
        # An agent holding a provider credential directly is a finding
        # (ROADMAP item 15): the gateway is the only thing that ever sends one
        # upstream. A resumed call never reaches here with these headers —
        # _UNRETAINED_HEADERS already stripped them before the continuation
        # was written.
        caller_provider_headers = sorted(
            key for key in _CALLER_PROVIDER_KEY_HEADERS if headers.get(key)
        )
        if caller_provider_headers:
            identity_checks.append(Check(
                check="S2-PROVIDER-KEY", citation="S2-PROVIDER-KEY",
                regime="INTERNAL", result=CheckResult.FAIL,
            ))
            self._store(lambda: self.evidence.emit(
                session, correlation_id=f"provider-key:{agent_name or trigger or 'unknown'}",
                event_type=EventType.REVIEW, actor_type=ActorType.SYSTEM,
                actor_id="gateway", payload={
                    "action": "REVIEW_FLAG", "agent": agent_name or "",
                    "finding": "provider-key finding", "fields": caller_provider_headers,
                    "citation": "S2-PROVIDER-KEY", "usecase_id": purpose or "",
                },
            ))
        arguments: dict[str, Any] = {}
        # Use the same path for authorization and transport. Only the missing
        # leading slash accepted by _upstream_url is normalized; ambiguous URL
        # syntax (queries, escapes, traversal, duplicate slashes) fails closed.
        path = path if path.startswith("/") else f"/{path}"
        arguments["_model_path"] = path
        if governed and headers.get("run_id"):
            arguments["_governed_run"] = headers["run_id"]
        if path not in _MODEL_PATHS:
            identity_checks.append(Check(
                check="S5-MODEL-ENDPOINT", citation="S5-MODEL-ENDPOINT",
                regime="INTERNAL", result=CheckResult.FAIL,
            ))
        # Binds an approval continuation to this exact request body.
        arguments["_request_sha256"] = canonical_hash(payload)
        template_version = _template_version(headers)
        if headers.get("model_version"):
            arguments["model_version"] = headers["model_version"]
        if template_version:
            arguments["prompt_template_version"] = template_version
        from kognita._isolation import _assurance
        from kognita.assurance.runtime import request_context as assurance_context
        envelope = Envelope(
            context={**assurance_context(headers), "_governed_ingress": True, "_agent_credential": headers.get("agent_credential"),
                     **({"system_trigger": admitted} if admitted else {})},
            principal=principal,
            purpose=purpose,
            tool="model_call",
            actor_location=self.client.actor_location,
            agent_name=agent_name,
            delegation_id=headers.get("delegation_id"),
            assurance_level=_assurance(headers),
            subject_type="model",
            subject_id=payload["model"],
            arguments=arguments,
        )
        now = self.evidence.clock()
        prompt, content_supported = _prompt_text_and_support(payload)
        try:
            bound_run = self._bind_run(session, headers, run)
        except _RunNotFound as exc:
            unbound = "not bound" in str(exc)
            return _json_response(
                403, {"error": "run is not bound to this client" if unbound else "run not found"}
            )

        if governed and run is None and self.run is None:
            from kognita.models import _RunScope
            if bound_run is None or self._store(lambda: session.get(
                    _RunScope, bound_run.id, populate_existing=True)) is None:
                return _json_response(403, {"error": "a host-bound run is required"})

        domain = envelope
        if envelope.subject_type == "model":
            domain = replace(envelope, subject_type=None, subject_id=None)
        subjects = self.pack.load_subjects(domain, session)
        attributes = dict(self.pack.resolve_attributes(envelope, subjects))
        if typed is not None:
            # The header is a floor: it may raise the pack's label, never lower it.
            packed = attributes.get("classification")
            attributes["classification"] = (
                most_sensitive([packed, typed]) if packed else typed
            ).value
        if prompt or typed is not None:
            envelope, attributes = classifier_derived_envelope(
                prompt or "",
                envelope,
                attributes=attributes,
                classifier=self.classifier,
            )
        if governed and bound_run is not None:
            attributes["_signed_model_run"] = bound_run.id
        classification = Classification(attributes.get("classification") or Classification.C1)
        from kognita._fleet import _run_checks
        isolation_checks = self._store(lambda: _run_checks(session, bound_run, envelope, self.evidence))
        identity_checks += isolation_checks
        if any(c.result == CheckResult.FAIL for c in isolation_checks):
            bound_run = None
        provider_name = self.provider or (urlparse(self.upstream).hostname or self.upstream)
        if provider_name and not attributes.get("provider"):
            attributes["provider"] = provider_name

        from kognita.providers import _registered
        if not self._store(lambda: _registered(session, provider_name)):
            identity_checks.append(Check(
                check="R3-UNREGISTERED", citation="R3-UNREGISTERED",
                regime="INTERNAL", result=CheckResult.FAIL,
            ))

        snapshot = self._store(lambda: load_snapshot(session, as_of=now, _evidence=self.evidence, _agent_name=agent_name or ""))
        agent = snapshot.agents.get(agent_name)
        if agent is not None:
            declared = (agent.tool_allowlist or {}).get("_deployment")
            if isinstance(declared, dict):
                current = dict(declared)
                messages = payload.get("messages", [])
                if not isinstance(messages, list):
                    messages = []
                systems = [message.get("content", "") for message in messages
                           if isinstance(message, dict) and message.get("role") in ("system", "developer")]
                current["system_prompt"] = "\n".join(str(value) for value in systems)
                current["tools"] = payload.get("tools", [])
                current["instructions"] = payload.get("instructions", "")
                envelope = replace(envelope, context={**envelope.context, "deployment": current})
        model_spec = _model_call_spec(agent)
        register = self._store(lambda: load_register(session, as_of=now))
        # One register for this request. The model-card link and the endpoint
        # flag read it again; loading it a second time would scan the same rows.
        session.info["_kognita_register"] = register
        usecases = register
        flagged = not endpoint_named(register, self.upstream)

        received = False

        def finish(response: GatewayResponse) -> GatewayResponse:
            if governed and response.status in (200, 403) and response.evaluation is not None:
                response = self._store(lambda: _governed_reply(session, response))
            if received:
                delivery = {
                    "_delivered": response.response_classifier is not None,
                    "_body": response.body.decode("utf-8") if response.response_classifier is not None else None,
                }
                if deferred is not None:
                    deferred._delivery = delivery
                else:
                    self._store(lambda: self._retain_delivery(session, response.evaluation or evaluation,
                        classification, delivery))
            return _annotate_endpoint(response, flagged)

        evaluation = decide(
            envelope,
            snapshot,
            attributes=attributes,
            subjects=subjects,
            rules=self.pack.rules(),
            purposes=self.purposes,
            usecases=usecases,
            engages=getattr(self.pack, "engages", None),
            as_of=now,
        )
        envelope = replace(envelope, context=evaluation.envelope.context)
        from kognita._isolation import _ingest
        self._store(lambda: _ingest(session, bound_run, self.evidence,
            external=_external_agent(session, agent_name),
            client_data=bool(envelope.context.get("_effective_subjects", {}).get("client")) or _client_data(classification), text=prompt,
            correlation_id='content:' + (bound_run.id if bound_run else canonical_hash(envelope.to_dict())),
            _agent_name=agent_name))
        from kognita._isolation import _tool_checks
        if envelope.delegation_id and bound_run is None and _client_data(classification):
            identity_checks.append(Check(check="S5-RUN-REQUIRED", citation="S5-RUN-REQUIRED",
                                         regime="INTERNAL", result=CheckResult.FAIL))
        identity_checks += self._store(
            lambda: _tool_checks(session, envelope, model_spec, bound_run, self.evidence, at=now)
        )
        if prompt and PatternClassifier()._injection(prompt):
            # _tool_checks' own S5-INJECTION only reads envelope.arguments, which
            # for model_call never carries the prompt (the prompt stays out of
            # the hashed/evidenced envelope by design). Without this, a prompt
            # injection is evidenced by _ingest above but never denied, unlike
            # the same text arriving as a governed tool argument.
            identity_checks.append(
                Check(
                    check="S5-INJECTION",
                    regime="INTERNAL",
                    result=CheckResult.FAIL,
                    citation="S5-INJECTION",
                )
            )
        if not content_supported:
            # A content shape this gateway cannot read into text (so cannot
            # classify or screen for injection) is refused rather than
            # silently forwarded as if it carried nothing.
            identity_checks.append(
                Check(
                    check="S5-UNSUPPORTED-CONTENT",
                    regime="INTERNAL",
                    result=CheckResult.FAIL,
                    citation="S5-UNSUPPORTED-CONTENT",
                )
            )
        attributes = {**evaluation.attributes, "_admission_checks": [c.to_dict() for c in identity_checks]}
        evaluation = replace(evaluation, attributes=attributes)
        evaluation = _with_checks(evaluation, identity_checks)
        if bound_run is not None:
            self._store(lambda: _refresh_run(session, bound_run))
            from kognita.intervention import control_checks

            held = self._store(lambda: control_checks(
                session, bound_run, tool="model_call", classification=classification
            ))
            if held:
                evaluation = _with_checks(evaluation, held)
            blocked = _budget_block(bound_run, classification=classification, now=now)
            if blocked:
                evaluation = _deny_for_budgets(evaluation, blocked)

        from kognita.approvals import _resume
        if _held is None:
            evaluation = self._store(lambda: _resume(session, evaluation, self.evidence, now))
        else:
            approved = _held[1]
            satisfied = {c.policy_id for c in approved.checks
                         if c.result == CheckResult.REQUIRES_HUMAN}
            fresh = [c for c in evaluation.checks if c.result != CheckResult.PASS
                     and not (c.result == CheckResult.REQUIRES_HUMAN and c.policy_id in satisfied)]
            # A resume is a new decision over the same approved request: it
            # must get its own request/decision identity so _record() below
            # inserts a fresh row instead of colliding with the HUMAN_APPROVAL
            # decision this continuation was checkpointed against.
            resumed_base = replace(approved, outcome=Outcome.ALLOW,
                                    request_id=evaluation.request_id, decision_id=None)
            evaluation = _with_checks(resumed_base, fresh)

        local = _is_local(self.upstream)
        egress_decision = (
            self.egress.evaluate(classification, destination_is_local=local)
            if evaluation.outcome is Outcome.ALLOW
            else None
        )
        sanitized, token_map = None, {}
        if egress_decision is EgressDecision.REDACT:
            try:
                sanitized, token_map = _redact_payload(payload, self.egress.redactor)
            except ValueError:
                evaluation = _with_checks(evaluation, [Check(
                    check="S5-UNSUPPORTED-CONTENT", regime="INTERNAL",
                    result=CheckResult.FAIL, citation="S5-UNSUPPORTED-CONTENT",
                )])
        if egress_decision is EgressDecision.DENY:
            evaluation = _with_checks(
                evaluation,
                [
                    Check(
                        check="EGRESS",
                        regime="INTERNAL",
                        result=CheckResult.FAIL,
                        citation=(
                            f"{classification.value} content may not be sent to "
                            f"{self.upstream}"
                        ),
                    )
                ],
            )

        actor_type = _actor_type(agent_name, trigger)
        actor_id = _actor_id(agent_name, trigger)
        decision_budget = _budget_payload(bound_run) if bound_run is not None else None
        deferred: _DeferredEvidence | None = None

        if evaluation.outcome is not Outcome.ALLOW:
            egress_model = None
            if egress_decision is EgressDecision.DENY:
                egress_model = _model_evidence(
                    decision=EgressDecision.DENY,
                    token_map={},
                    sent=False,
                    sent_body=b"",
                    actor_type=actor_type,
                    actor_id=actor_id,
                    response_record=None,
                    tokens=None,
                    cost_usd=None,
                    prompt_template_version=template_version,
                )
            try:
                evaluation = self._record(session, evaluation, classification, bound_run, now)
                if evaluation.outcome is Outcome.HUMAN_APPROVAL and bound_run is not None:
                    from kognita.tools import _checkpoint, _approval_for_decision
                    approval = _approval_for_decision(session, evaluation.decision_id or 0)
                    if governed and approval.id in bound_run.approvals_pending:
                        return finish(_denied(evaluation))
                    self._store(lambda: _checkpoint(session, bound_run,
                        envelope=envelope, evaluation=evaluation, approval_id=approval.id,
                        evidence=self.evidence, kind="gateway", pack=self.pack,
                        extra={"_gateway_binding": _gateway_binding(self),
                               "_gateway_path": path,
                               "_gateway_headers": {k: v for k, v in headers.items()
                                                    if k not in _UNRETAINED_HEADERS},
                               "_gateway_body": _base64.b64encode(body).decode("ascii")}))
                if egress_model is not None:
                    self._store(
                        lambda: self._emit_model(
                            session, evaluation, classification, egress_model, bound_run
                        )
                    )
            except _EvidenceStoreUnavailable:
                if governed or not self._is_degraded(purpose):
                    raise
                self._abandon(session)
                self._enqueue(
                    _DeferredEvidence(
                        evaluation=evaluation,
                        classification=classification,
                        decided_at=now,
                        decision_budget=decision_budget,
                        run=_copy_run(bound_run) if bound_run is not None else None,
                        save_run=False,
                        model=egress_model,
                    )
                )
            return finish(_denied(evaluation))

        consumed = False
        try:
            evaluation = self._record(session, evaluation, classification, bound_run, now)
            if evaluation.outcome is not Outcome.ALLOW:
                # record() can still flip ALLOW to a denial (quota recheck,
                # S6-VOLUME anomaly quarantine). The denial is already
                # evidenced; forwarding to upstream now would contradict it.
                return finish(_denied(evaluation))
            if bound_run is not None:
                _consume(bound_run, cost_usd=None, tokens=None, now=now)
                consumed = True
                self._store(lambda: _save_run(session, bound_run))
        except _EvidenceStoreUnavailable:
            if governed or not self._is_degraded(purpose):
                raise
            self._abandon(session)
            classification = _degraded_label(
                self.classifier,
                payload,
                classification,
                typed,
            )
            evaluation = _with_classification(evaluation, classification)
            if not _degraded_may_proceed(self.upstream, classification):
                refused = _refuse_degraded(evaluation, classification, self.upstream)
                self._enqueue(
                    _DeferredEvidence(
                        evaluation=refused,
                        classification=classification,
                        decided_at=now,
                        decision_budget=decision_budget,
                        model=None,
                    )
                )
                return finish(_denied(refused))
            if bound_run is not None and not consumed:
                _consume(bound_run, cost_usd=None, tokens=None, now=now)
            deferred = self._enqueue(
                _DeferredEvidence(
                    evaluation=evaluation,
                    classification=classification,
                    decided_at=now,
                    decision_budget=decision_budget,
                    run=_copy_run(bound_run) if bound_run is not None else None,
                    save_run=bound_run is not None,
                )
            )

        if egress_decision is EgressDecision.REDACT:
            sent_text = json.dumps(sanitized, ensure_ascii=False)
        else:
            sent_text, token_map = body.decode("utf-8"), {}
        sent_body = sent_text.encode("utf-8")
        forward = {
            key: value for key, value in headers.items() if key in _FORWARDED_HEADERS
        }
        if "content-type" not in forward:
            forward["content-type"] = "application/json"
        # The gateway's own credential, never the caller's. With none
        # configured, no provider credential is forwarded at all.
        if self.provider_key:
            forward["authorization"] = f"Bearer {self.provider_key}"
        forward_decision = egress_decision or EgressDecision.ALLOW

        def _failover_response():
            entry = register.get(purpose)
            if entry is None or not entry.failover:
                return None
            from kognita.providers import _registered
            fallback = next((card for card in register.model_cards
                if card.card_id == entry.failover and card.card_id in entry.approved_models
                and card.provider == provider_name
                and card.card_id not in {item.card_id for item in _matching_cards(entry, envelope, register)}), None)
            allowed = (fallback is not None and not _model_retry and deferred is None
                and self._store(lambda: _registered(session, fallback.provider)))
            rule = "R5-FAILOVER" if allowed else "R5-UNAPPROVED-FALLBACK"
            check = Check(check=rule, citation=rule, regime="INTERNAL",
                result=CheckResult.PASS if allowed else CheckResult.FAIL)
            if not allowed:
                from kognita.tools import _response_outcome
                refused = (self._store(lambda: _response_outcome(session, evaluation, [check], self.evidence))
                    if deferred is None else _deferred_response_outcome(evaluation, [check]))
                if deferred is not None:
                    deferred.evaluation = refused
                return _json_response(403, {"error": rule, "outcome": Outcome.DENY.value}, evaluation=refused)
            self._store(lambda: self.evidence.emit(session,
                correlation_id=evaluation.request_id, event_type=EventType.POLICY_DECISION,
                actor_type=ActorType.SYSTEM, actor_id="governance-pdp",
                classification=classification,
                payload={"rule_id": rule, "outcome": Outcome.ALLOW.value,
                    "checks": [check.to_dict()], "decision_id": evaluation.decision_id,
                    "use_case": purpose, "fallback": fallback.card_id,
                    "provider": fallback.provider}))
            return self._handle(session, method, path,
                dict(headers, model_version=fallback.version),
                json.dumps(dict(payload, model=fallback.model)).encode(),
                run=bound_run, _model_retry=True)

        def _outage_response():
            from kognita.tools import _response_outcome
            check = Check(check="R13", citation="R13: upstream unavailable",
                          regime="INTERNAL", result=CheckResult.FAIL)
            refused = (self._store(lambda: _response_outcome(session, evaluation, [check], self.evidence))
                       if deferred is None else _deferred_response_outcome(evaluation, [check]))
            if deferred is not None:
                deferred.evaluation = refused
            return _json_response(502, {"error": "upstream unavailable", "rule_id": "R13",
                                       "outcome": Outcome.DENY.value}, evaluation=refused)

        try:
            status, upstream_headers, upstream_body = self.transport(
                "POST",
                _upstream_url(self.upstream, path),
                forward,
                sent_body,
            )
        except _UpstreamUnavailable:
            self._provider_incident(session, evaluation, deferred)
            self._record_model_evidence(
                session,
                evaluation,
                classification=classification,
                deferred=deferred,
                model=_model_evidence(
                    decision=forward_decision,
                    token_map=token_map,
                    sent=True,
                    sent_body=sent_body,
                    actor_type=actor_type,
                    actor_id=actor_id,
                    response_record=None,
                    tokens=None,
                    cost_usd=None,
                    prompt_template_version=template_version,
                ),
                run=bound_run,
                decision_budget=decision_budget,
                decided_at=now,
            )
            retry_response = _failover_response()
            return finish(retry_response if retry_response is not None else
                _outage_response())

        if status >= 500:
            self._provider_incident(session, evaluation, deferred)
            self._record_model_evidence(
                session,
                evaluation,
                classification=classification,
                deferred=deferred,
                model=_model_evidence(
                    decision=forward_decision,
                    token_map=token_map,
                    sent=True,
                    sent_body=sent_body,
                    actor_type=actor_type,
                    actor_id=actor_id,
                    response_record=None,
                    tokens=None,
                    cost_usd=None,
                    prompt_template_version=template_version,
                ),
                run=bound_run,
                decision_budget=decision_budget,
                decided_at=now,
            )
            retry_response = _failover_response()
            return finish(retry_response if retry_response is not None else
                _outage_response())

        if deferred is None:
            from kognita.incidents import _list, _timeline, _change
            for incident in self._store(lambda: _list(session)):
                if incident["kind"] == "provider_failure" and incident["source"] == self.upstream:
                    timeline = self._store(lambda: _timeline(session, incident["incident_id"]))
                    if timeline[-1].event_type != EventType.INCIDENT_CLOSED:
                        self._store(lambda: _change(session, self.evidence, incident["incident_id"],
                            summary="R13: provider responded", close=True))
        received = True
        try:
            upstream_text = upstream_body.decode("utf-8")
        except UnicodeDecodeError:
            self._record_model_evidence(
                session,
                evaluation,
                classification=classification,
                deferred=deferred,
                model=_model_evidence(
                    decision=forward_decision,
                    token_map=token_map,
                    sent=True,
                    sent_body=sent_body,
                    actor_type=actor_type,
                    actor_id=actor_id,
                    response_record=None,
                    tokens=None,
                    cost_usd=None,
                    prompt_template_version=template_version,
                ),
                run=bound_run,
                decision_budget=decision_budget,
                decided_at=now,
            )
            return finish(
                _json_response(
                    502,
                    {"error": "upstream response could not be classified"},
                    evaluation=evaluation,
                )
            )
        restored = (
            self.egress.redactor.restore(upstream_text, token_map)
            if token_map
            else upstream_text
        )
        restored_payload = _json_object(restored)
        try:
            response_source = _response_text(restored_payload) if restored_payload else restored
        except ValueError:
            from kognita.tools import _response_outcome
            checks = [Check(check="S5-UNSUPPORTED-CONTENT", regime="INTERNAL",
                            result=CheckResult.FAIL, citation="S5-UNSUPPORTED-CONTENT")]
            evaluation = (self._store(lambda: _response_outcome(session, evaluation, checks, self.evidence))
                if deferred is None else _deferred_response_outcome(evaluation, checks))
            return finish(_denied(evaluation))
        response_record = classifier_record(self.classifier, response_source)
        self._store(lambda: _ingest(session, bound_run, self.evidence,
            client_data=_client_data(Classification(response_record['label'])),
            text=response_source, correlation_id=evaluation.request_id, _agent_name=agent_name))
        tokens, cost_usd = _usage(restored_payload) if restored_payload else (None, None)
        if bound_run is not None and (tokens is not None or cost_usd is not None):
            _apply_usage(bound_run, tokens=tokens, cost_usd=cost_usd)
        self._record_model_evidence(
            session,
            evaluation,
            classification=classification,
            deferred=deferred,
            model=_model_evidence(
                decision=forward_decision,
                token_map=token_map,
                sent=True,
                sent_body=sent_body,
                actor_type=actor_type,
                actor_id=actor_id,
                response_record=response_record,
                tokens=tokens,
                cost_usd=cost_usd,
                received_text=upstream_text,
                response_payload=_json_object(upstream_text),
                prompt_template_version=template_version,
            ),
            run=bound_run,
            decision_budget=decision_budget,
            decided_at=now,
        )
        from kognita.tools import _response_outcome
        from kognita.review import _screen_retained_response
        response_attributes = {**evaluation.attributes,
            "classification": response_record["label"], "classifier": response_record}
        response_evaluation = decide(envelope, snapshot, attributes=response_attributes,
            subjects=subjects, rules=self.pack.rules(), purposes=self.purposes,
            usecases=usecases, engages=getattr(self.pack, "engages", None), as_of=now)
        # The pure policy evaluation does not repeat admission accounting.
        action_approval_ids = {p.id for p in snapshot.policies
            if p.rule_type == "REQUIRES_HUMAN_APPROVAL"}
        # Action approvals were consumed at admission. Classification-dependent
        # approval checks must still hold the newly produced answer.
        delivery_checks = [c for c in response_evaluation.checks if c.policy_id is not None
            and c.policy_id not in action_approval_ids and c.result is not CheckResult.PASS]
        if envelope.delegation_id and bound_run is None and _client_data(Classification(response_record["label"])):
            delivery_checks.append(Check(check="S5-RUN-REQUIRED", citation="S5-RUN-REQUIRED",
                regime="INTERNAL", result=CheckResult.FAIL))
        if bound_run is not None:
            from kognita.vocabulary import at_or_below
            self._store(lambda: _refresh_run(session, bound_run))
            if (bound_run.classification_ceiling is not None and not at_or_below(
                response_record["label"], bound_run.classification_ceiling
            )):
                delivery_checks.append(Check(check="BUDGET", regime="INTERNAL",
                    result=CheckResult.FAIL, citation="classification_ceiling"))
        if bound_run is not None:
            for name, used, cap in (
                ("max_tokens", bound_run.tokens_used, bound_run.max_tokens),
                ("max_cost_usd", bound_run.cost_usd_used, bound_run.max_cost_usd),
            ):
                if cap is not None and used > cap:
                    delivery_checks.append(Check(check="BUDGET", regime="INTERNAL",
                        result=CheckResult.FAIL, citation=name))
        if deferred is None:
            held = self._store(lambda: _screen_retained_response(session, evaluation,
                evidence=self.evidence, response_text=response_source,
                output_hash=hash_text(upstream_text), now=self.evidence.clock(), _register=register))
        else:
            # Screening cannot write while degraded. Only asynchronous review
            # may deliver; the retained response is screened on recovery.
            from kognita.review import _criteria_at, CITE_HOLD
            criteria = _criteria_at(session, purpose, now)
            entry = register.get(purpose)
            trace_required = bool(entry and entry.require_reasoning_trace and entry.proposed_tier >= 3)
            held = (None if not trace_required and (criteria is None or
                (criteria.record or {}).get("timing") == "after delivery") else CITE_HOLD)
        if held:
            delivery_checks.append(Check(check="REVIEW", regime="INTERNAL",
                result=CheckResult.FAIL, citation=held))
        content_type = "application/json"
        for key, value in upstream_headers.items():
            if str(key).lower() == "content-type" and value:
                content_type = str(value)
                break
        served_name, served_version = _reported_model(
            payload["model"], restored_payload
        )
        entry = register.get(purpose)
        expected = _matching_cards(entry, envelope, register) if entry is not None else ()
        changed = bool(expected) and not any(
            card.provider == provider_name and card.model == served_name
            and card.version == served_version for card in expected
        )
        if changed:
            fallback = next((card for card in register.model_cards
                if entry.failover == card.card_id and card.card_id in entry.approved_models
                and card.provider == provider_name
                and card.card_id not in {item.card_id for item in expected}), None)
            retry = fallback is not None and not _model_retry and deferred is None and not delivery_checks
            event = dict(
                correlation_id=evaluation.request_id,
                event_type=EventType.REVALIDATION_TRIGGERED,
                actor_type=ActorType.SYSTEM, actor_id="gateway",
                classification=classification,
                payload={"rule_id": "R7-MODEL-CHANGED", "use_case": purpose,
                    "approved_models": [card.card_id for card in expected],
                    "model": served_name, "model_version": served_version,
                    "action": "fall back" if retry else "stop",
                    "fallback": fallback.card_id if retry else ""},
            )
            if deferred is None:
                self._store(lambda: self.evidence.emit(session, **event))
            else:
                deferred._revalidation = event
            # Keep the existing model-card check for readers of earlier evidence.
            if resolve_model_card(register, provider=provider_name, model=served_name,
                    version=served_version or "", use_case=purpose) is None:
                delivery_checks.append(Check(check="USE_CASE_MODEL", regime="INTERNAL",
                    result=CheckResult.FAIL, citation=_served_model_citation(
                        entry, model=served_name, version=served_version or "")))
            delivery_checks.append(Check(check="R7-MODEL-CHANGED", regime="INTERNAL",
                result=CheckResult.FAIL, citation="R7-MODEL-CHANGED: served model differs from the approved version"))
            evaluation = (self._store(lambda: _response_outcome(session, evaluation, delivery_checks, self.evidence))
                if deferred is None else _deferred_response_outcome(evaluation, delivery_checks))
            if deferred is not None:
                deferred.evaluation = evaluation
            denied = finish(_json_response(403, {"outcome": Outcome.DENY.value,
                "error": "R7-MODEL-CHANGED: served model changed; no model card for the requested version",
                "request_id": evaluation.request_id}, evaluation=evaluation))
            if retry:
                return _failover_response()
            if entry.failover and fallback is None:
                return _failover_response()
            return denied
        stopped = self._served_model_stopped(
            evaluation,
            snapshot=snapshot,
            register=usecases,
            provider=provider_name,
            model=served_name or "",
            version=served_version or "",
            at=self.evidence.clock(),
        )
        if stopped is not None:
            delivery_checks.append(Check(check=stopped.check, regime="INTERNAL",
                result=CheckResult.FAIL, citation=stopped.citation))
            evaluation = (self._store(lambda: _response_outcome(session, evaluation, delivery_checks, self.evidence))
                if deferred is None else _deferred_response_outcome(evaluation, delivery_checks))
            if deferred is not None:
                deferred.evaluation = evaluation
            return finish(
                _json_response(
                    403,
                    {
                        "outcome": Outcome.DENY.value,
                        "error": "the served model is revoked or stopped",
                        "request_id": evaluation.request_id,
                    },
                    evaluation=evaluation,
                )
            )
        card = resolve_model_card(
            register,
            provider=self.provider or (urlparse(self.upstream).hostname or self.upstream),
            model=served_name or "",
            version=served_version or "",
            use_case=purpose,
        )
        card_id = "" if card is None else card.card_id
        entry = register.get(purpose) if usecases is not None else None
        if _response_is_material(entry):
            from kognita.claims import _material_texts, _release_covers
            prose = _material_texts(restored_payload if restored_payload is not None else response_source)
            if prose and deferred is not None:
                delivery_checks.append(Check(
                    check="C1-UNKNOWN",
                    regime="INTERNAL",
                    result=CheckResult.FAIL,
                    citation="Claims: material content is released only with a recorded claim that was released",
                ))
            elif prose:
                from kognita.models import Interaction as _Interaction
                named = (headers.get("interaction_id") or "").strip()
                journey = session.get(_Interaction, named) if named else None
                # The client comes from the interaction record, never from a
                # header, and only when that record is for this use case.
                if journey is not None and journey.use_case != purpose:
                    journey = None
                for text in prose:
                    claim_check = self._store(lambda text=text: _release_covers(
                        session, text, audience="rm", usecase_id=purpose,
                        client_id=journey.client_id if journey is not None else "",
                        interaction_id=journey.id if journey is not None else "",
                    ))
                    if claim_check.result is not CheckResult.PASS:
                        delivery_checks.append(claim_check)
                        break
        if entry is not None and entry.approved_models and not card_id:
            delivery_checks.append(Check(check="USE_CASE_MODEL", regime="INTERNAL",
                result=CheckResult.FAIL, citation=_served_model_citation(entry, model=served_name or "", version=served_version or "")))
            evaluation = (self._store(lambda: _response_outcome(session, evaluation, delivery_checks, self.evidence))
                if deferred is None else _deferred_response_outcome(evaluation, delivery_checks))
            if deferred is not None:
                deferred.evaluation = evaluation
            return finish(
                _json_response(
                    403,
                    {
                        "outcome": Outcome.DENY.value,
                        "error": "the served model has no model card",
                        "request_id": evaluation.request_id,
                    },
                    evaluation=evaluation,
                )
            )
        if delivery_checks:
            evaluation = (self._store(lambda: _response_outcome(session, evaluation, delivery_checks, self.evidence))
                if deferred is None else _deferred_response_outcome(evaluation, delivery_checks))
            if deferred is not None:
                deferred.evaluation = evaluation
            return finish(_denied(evaluation))
        from kognita._limits import _minimize
        from kognita.facts import _admit_observed
        outbound = restored_payload if restored_payload is not None else restored
        outbound = self._store(lambda: _admit_observed(
            session, outbound, use_case=purpose, evidence=None if deferred is not None else self.evidence,
            correlation_id=evaluation.request_id, now=now,
        ))
        if outbound is None:
            outbound = {}
        minimization_evidence = self.evidence
        if deferred is not None:
            from types import SimpleNamespace

            def _capture_minimization(_session, **event):
                deferred._minimization = event

            minimization_evidence = SimpleNamespace(emit=_capture_minimization)
        delivered = self._store(lambda: _minimize(
            session, envelope, outbound,
            minimization_evidence, _request_id=evaluation.request_id))
        return finish(
            GatewayResponse(
                status=status,
                body=(delivered if isinstance(delivered, str) else json.dumps(delivered)).encode("utf-8"),
                headers={"content-type": content_type},
                evaluation=evaluation,
                response_classifier=response_record,
            )
        )

    def _retain_delivery(self, session, evaluation, classification, delivery):
        payload = {"_delivered": delivery["_delivered"], "_delivered_hash": "",
                   "citation": "GATEWAY-RESPONSE-DELIVERY"}
        if delivery["_body"] is not None:
            payload["_delivered_hash"] = RetentionStore().retain_text(session,
                delivery["_body"], kind="response", use_case=evaluation.envelope.purpose,
                correlation_id=evaluation.request_id)
        self.evidence.emit(session, correlation_id=evaluation.request_id,
            event_type=EventType.EGRESS, actor_type=ActorType.SYSTEM, actor_id="gateway",
            classification=classification, payload=payload)

    def _is_degraded(self, use_case: str) -> bool:
        return self.failure_mode.get(use_case, FailureMode.FAIL_CLOSED) is FailureMode.DEGRADED

    def _abandon(self, session: Session) -> None:
        """Drop a write the store did not accept, so a later commit cannot keep it."""
        session.rollback()

    def _enqueue(self, item: _DeferredEvidence) -> _DeferredEvidence:
        self._queue_incident("gateway_outage", "R13: gateway evidence unavailable")
        self._queue_incident("degraded_mode", "R13: degraded mode entered")
        with self._deferred_lock:
            self._deferred.append(item)
        return item

    def _provider_incident(self, session, evaluation, deferred):
        from kognita.incidents import _open
        if deferred is not None:
            self._queue_incident("provider_failure", "R13: provider unavailable")
        else:
            try:
                self._store(lambda: _open(session, self.evidence, "provider_failure",
                    summary="R13: provider unavailable", source=self.upstream))
            except _EvidenceStoreUnavailable:
                self._queue_incident("provider_failure", "R13: provider unavailable")
                raise

    def _queue_incident(self, kind, summary):
        with self._deferred_lock:
            if not any(item[0] == kind for item in self._incident_pending):
                from kognita.models import utcnow
                self._incident_pending.append((kind, summary, utcnow()))

    def _flush_incidents(self):
        from kognita.incidents import _open, _change
        with self._deferred_lock:
            if not self._incident_pending or self._deferred:
                return
            try:
                with session_scope(self.engine) as session:
                    for kind, summary, at in self._incident_pending:
                        incident_id = _open(session, self.evidence, kind,
                            summary=summary, source=self.upstream if kind == "provider_failure" else "gateway", at=at)
                        if kind != "provider_failure":
                            _change(session, self.evidence, incident_id,
                                summary="R13: evidence store recovered", close=True)
            except Exception:
                return
            self._incident_pending.clear()

    def _flush_deferred(self) -> None:
        """Write calls that proceeded while the store was down, if it accepts them now."""
        with self._deferred_lock:
            if not self._deferred:
                return
            pending = list(self._deferred)
            try:
                with session_scope(self.engine) as session:
                    for item in pending:
                        self._write_deferred(session, item)
            except _EvidenceStoreUnavailable:
                return
            written = {id(item) for item in pending}
            self._deferred = [item for item in self._deferred if id(item) not in written]

    def _write_deferred(self, session: Session, item: _DeferredEvidence) -> None:
        if item.save_run and item.run is not None:
            run = item.run
            self._store(lambda: _save_run(session, run))
        evaluation = item.evaluation
        classification = item.classification
        run_id = item.run.id if item.run is not None and item.save_run else None
        recorded = self._store(
            lambda: record(
                session,
                evaluation,
                evidence=self.evidence,
                classification=classification,
                budget=item.decision_budget,
                now=item.decided_at,
                run_id=run_id,
            )
        )
        if item._revalidation is not None:
            self._store(lambda: self.evidence.emit(session, **item._revalidation))
        if item._delivery is not None:
            self._store(lambda: self._retain_delivery(session, recorded, classification, item._delivery))
        if item._minimization is not None:
            self._store(lambda: self.evidence.emit(session, **item._minimization))
        model = item.model
        if model is not None:
            decided_at = item.decided_at
            self._store(
                lambda: self._emit_model(
                    session,
                    recorded,
                    classification,
                    model,
                    item.run,
                    at=decided_at,
                )
            )
        if model is not None and model.received_text:
            from kognita.review import _screen_retained_response
            self._store(lambda: _screen_retained_response(session, recorded,
                evidence=self.evidence, response_text=model.received_text,
                output_hash=hash_text(model.received_text), now=self.evidence.clock()))
        denial = item.model_card_denial
        if denial is not None:
            self._store(
                lambda: self._emit_model_card_denial(
                    session,
                    recorded,
                    classification=classification,
                    model=denial.model,
                    version=denial.version,
                    citation=denial.citation,
                    check=denial.check,
                )
            )

    def _served_model_stopped(
        self,
        evaluation: Evaluation,
        *,
        snapshot: Any,
        register: Any,
        provider: str,
        model: str,
        version: str,
        at: datetime,
    ) -> Check | None:
        """A revocation or breaker on the model the provider actually served.

        The decision matched the model the caller asked for. The response
        names the model that answered; a revoked or stopped version there is
        withheld, whatever the request said.
        """
        arguments = dict(evaluation.envelope.arguments or {})
        attributes = dict(evaluation.attributes)
        if provider:
            attributes["provider"] = provider
        if model:
            attributes["model"] = model
        if version:
            arguments["model_version"] = version
            attributes["model_version"] = version
        served = replace(evaluation.envelope, arguments=arguments)
        revocations = snapshot.revocations
        checks = revocation_checks(
            served, revocations, attributes=attributes, register=register
        ) + circuit_breaker_checks(served, snapshot.policies, attributes, at)
        for check in checks:
            if check.result in (CheckResult.FAIL, CheckResult.ESCALATE):
                return check
        return None

    def _record_model_card_denial(
        self,
        session: Session,
        evaluation: Evaluation,
        *,
        classification: Classification,
        deferred: _DeferredEvidence | None,
        model: str,
        version: str,
        citation: str,
        check: str = "USE_CASE_MODEL",
    ) -> None:
        """Append the withhold. A deferred call writes it once the decision has an id."""
        if deferred is not None:
            deferred.model_card_denial = _ModelCardDenial(
                model=model, version=version, citation=citation, check=check
            )
            return
        self._store(
            lambda: self._emit_model_card_denial(
                session,
                evaluation,
                classification=classification,
                model=model,
                version=version,
                citation=citation,
                check=check,
            )
        )

    def _emit_model_card_denial(
        self,
        session: Session,
        evaluation: Evaluation,
        *,
        classification: Classification,
        model: str,
        version: str,
        citation: str,
        check: str = "USE_CASE_MODEL",
    ) -> None:
        """One DENY outcome, linked to the decision already stored. Nothing is updated."""
        if evaluation.decision_id is None:
            raise _EvidenceStoreUnavailable(
                "a withheld model card cannot be linked to a stored decision"
            )
        self.evidence.emit(
            session,
            correlation_id=evaluation.request_id,
            event_type=EventType.POLICY_DECISION,
            actor_type=ActorType.SYSTEM,
            actor_id="governance-pdp",
            classification=classification,
            payload={
                "outcome": Outcome.DENY.value,
                "decision_id": evaluation.decision_id,
                "envelope_hash": evaluation.envelope_hash,
                "checks": [
                    Check(
                        check=check,
                        regime="INTERNAL",
                        result=CheckResult.FAIL,
                        citation=citation,
                    ).to_dict()
                ],
                "model": model,
                "model_version": version,
                "withheld": True,
            },
        )

    def _emit_model(
        self,
        session: Session,
        evaluation: Evaluation,
        classification: Classification,
        model: _DeferredModel,
        run: Run | None,
        *,
        at: datetime | None = None,
    ) -> None:
        self._emit(
            session,
            evaluation,
            classification=classification,
            decision=model.decision,
            token_map=model.token_map,
            sent=model.sent,
            sent_body=model.sent_body,
            actor_type=model.actor_type,
            actor_id=model.actor_id,
            response_record=model.response_record,
            tokens=model.tokens,
            cost_usd=model.cost_usd,
            run=run,
            received_text=model.received_text,
            response_payload=model.response_payload,
            prompt_template_version=model.prompt_template_version,
            at=at,
        )

    def _record_model_evidence(
        self,
        session: Session,
        evaluation: Evaluation,
        *,
        classification: Classification,
        deferred: _DeferredEvidence | None,
        model: _DeferredModel,
        run: Run | None,
        decision_budget: dict[str, Any] | None,
        decided_at: datetime,
    ) -> None:
        """Record model evidence now, or keep it with the deferred decision.

        Fail closed raises when the store cannot take the write. Degraded keeps
        the decision and this evidence together until the store recovers.
        """
        if deferred is not None:
            if run is not None:
                deferred.run = _copy_run(run)
                deferred.save_run = True
            deferred.model = model
            return
        try:
            if run is not None and (model.tokens is not None or model.cost_usd is not None):
                self._store(lambda: _save_run(session, run))
            self._store(
                lambda: self._emit_model(
                    session,
                    evaluation,
                    classification,
                    model,
                    run,
                    at=decided_at,
                )
            )
        except _EvidenceStoreUnavailable:
            if not self._is_degraded(evaluation.envelope.purpose):
                raise
            self._abandon(session)
            self._enqueue(
                _DeferredEvidence(
                    evaluation=evaluation,
                    classification=classification,
                    decided_at=decided_at,
                    decision_budget=decision_budget,
                    run=_copy_run(run) if run is not None else None,
                    save_run=run is not None,
                    model=model,
                )
            )

    def _model_approval(self, session, headers, request):
        """The agent cannot decide. A human signs the action and exact checkpoint."""
        from kognita.approvals import grant, reject, _verify_human
        from kognita.models import Approval, RunRecord
        from kognita.tools import _load_continuation
        from kognita.vocabulary import ApprovalStatus
        from kognita.canonical import canonical_json

        refused = _json_response(403, {"error": "approval unavailable"})
        fields = {"action", "actor", "approvalId", "runId", "checkpoint", "signature"}
        if (not isinstance(request, dict) or set(request) != fields or
                not all(isinstance(v, str) and v and v == v.strip() for v in request.values())
                or any(k in headers for k in ("agent_name", "agent_credential", "delegation_id"))
                or request["action"] not in ("read", "grant", "reject")
                or not request["approvalId"].isascii() or not request["approvalId"].isdigit()
                or len(request["approvalId"]) > 18):
            return refused
        run = session.get(RunRecord, request["runId"], populate_existing=True)
        if not run or not run.continuation_hash:
            return refused
        payload = _load_continuation(session, run.continuation_hash)
        aid = int(request["approvalId"])
        if (canonical_hash(payload) != run.continuation_hash or payload.get("kind") != "gateway"
                or payload.get("_gateway_binding") != _gateway_binding(self)
                or payload.get("approval_id") != aid or aid not in run.approvals_pending
                or payload["_gateway_headers"].get("x-kognita-governance") != "required"
                or payload["_gateway_headers"].get("run_id") != run.id):
            return refused
        approval = session.get(Approval, aid, populate_existing=True)
        if (not approval or approval.decision_id != payload["decision_id"]
                or approval.envelope_hash != payload["envelope_hash"] or approval.confirmation_status is not None):
            return refused
        signed = {k: request[k] for k in fields if k != "signature"}
        challenge = canonical_json({"domain": "kognita.model-approval", **signed}).encode()
        actor = request["actor"]
        try:
            _verify_human(session, approval, actor, request["signature"], challenge)
            if request["action"] == "read":
                if request["checkpoint"] != "current":
                    return refused
                envelope = payload["envelope"]
                return _json_response(200, dict(checkpoint=run.continuation_hash,
                    status=approval.status.value, decisionId=str(approval.decision_id),
                    requester=approval.requester_id, model=envelope.get("subject_id"),
                    purpose=envelope.get("purpose"), expiresAt=approval.expires_at.isoformat()))
            if request["checkpoint"] != run.continuation_hash or approval.status != ApprovalStatus.PENDING:
                return refused
            from sqlalchemy import update
            claimed = session.execute(update(Approval).where(
                Approval.id == aid, Approval.status == ApprovalStatus.PENDING,
                Approval.envelope_hash == approval.envelope_hash,
            ).values(status=ApprovalStatus.PENDING).execution_options(synchronize_session=False))
            if claimed.rowcount != 1:
                return refused
            session.refresh(run)
            if run.continuation_hash != request["checkpoint"]:
                return refused
            decide = grant if request["action"] == "grant" else reject
            proof = {"signature": request["signature"]} if request["action"] == "grant" else {}
            decide(session, approval, approver_name=actor, evidence=self.evidence, **proof,
                   correlation_id=payload["request_id"], now=self.evidence.clock())
            return _json_response(200, {"status": approval.status.value})
        except ApprovalError:
            return refused
 
    def _bind_run(
        self, session: Session, headers: Mapping[str, str], run: Run | None
    ) -> Run | None:
        bound = run if run is not None else self.run
        run_id = headers.get("run_id")
        if bound is not None:
            # A client bound to a run cannot name another one: that would move
            # its spend onto, or draw on, a budget it was not given.
            if run_id and run_id != bound.id:
                raise _RunNotFound("run is not bound to this client")
            return bound
        if run_id:
            try:
                return _load_run(session, run_id)
            except ApprovalError as exc:
                raise _RunNotFound(str(exc)) from exc
            except Exception as exc:
                raise _EvidenceStoreUnavailable(str(exc)) from exc
        return None

    def _record(
        self,
        session: Session,
        evaluation: Evaluation,
        classification: Classification,
        run: Run | None,
        now: datetime,
    ) -> Evaluation:
        if run is not None:
            self._store(lambda: _save_run(session, run))
        budget = _budget_payload(run) if run is not None else None
        run_id = None if run is None else run.id
        return self._store(
            lambda: record(
                session,
                evaluation,
                evidence=self.evidence,
                classification=classification,
                budget=budget,
                now=now,
                run_id=run_id,
            )
        )

    def _emit(
        self,
        session: Session,
        evaluation: Evaluation,
        *,
        classification: Classification,
        decision: EgressDecision,
        token_map: dict[str, str],
        sent: bool,
        sent_body: bytes,
        actor_type: ActorType,
        actor_id: str,
        response_record: dict[str, Any] | None,
        tokens: int | None,
        cost_usd: float | None,
        run: Run | None,
        received_text: str = "",
        response_payload: Mapping[str, Any] | None = None,
        prompt_template_version: str | None = None,
        at: datetime | None = None,
    ) -> None:
        local = _is_local(self.upstream)
        requested = evaluation.envelope.subject_id or ""
        use_case = evaluation.envelope.purpose
        model_name, model_version = _reported_model(
            requested, response_payload if sent else None
        )
        provider = self.provider or (urlparse(self.upstream).hostname or self.upstream)
        if "_kognita_register" in session.info:
            register = session.info["_kognita_register"]
        else:
            register = load_register(session, as_of=at)
        card_id, card_hash = model_card_link(
            session,
            provider=provider,
            model=model_name,
            version=model_version,
            use_case=use_case,
            at=at,
            register=register,
        )
        flagged = not endpoint_named(register, self.upstream)
        store = RetentionStore()
        prompt_hash = ""
        response_hash = ""
        if sent and sent_body:
            prompt_hash = store.retain_text(
                session,
                sent_body.decode("utf-8"),
                kind="prompt",
                use_case=use_case,
                correlation_id=evaluation.request_id,
            )
        if sent and received_text:
            response_hash = store.retain_text(
                session,
                received_text,
                kind="response",
                use_case=use_case,
                correlation_id=evaluation.request_id,
            )
        trace = _reasoning_trace(response_payload) if sent else ""
        trace_hash = store.retain_text(
            session, trace, kind="reasoning_trace", use_case=use_case,
            correlation_id=evaluation.request_id,
        ) if trace else ""
        common: dict[str, Any] = {
            "delegation_id": evaluation.envelope.delegation_id,
            "destination": self.upstream,
            "destination_is_local": local,
            "classification": classification.value,
            "decision": decision.value,
            "redacted_spans": len(token_map),
            "manifest_hash": canonical_hash(sorted(token_map)) if sent else "",
            "sent": sent,
            "response_hash": response_hash,
            "unregistered_ai_endpoint": flagged,
        }
        if response_record is not None:
            common["response_classifier"] = response_record
        if tokens is not None:
            common["tokens"] = tokens
        if cost_usd is not None:
            common["cost_usd"] = cost_usd
        if run is not None:
            common["budget"] = _budget_payload(run)
        self._store(
            lambda: self.evidence.emit(
                session,
                correlation_id=evaluation.request_id,
                event_type=EventType.MODEL_CALL,
                actor_type=actor_type,
                actor_id=actor_id,
                classification=classification,
                payload={
                    **common,
                    "sent_bytes": len(sent_body),
                    "provider": provider,
                    "model": model_name,
                    "model_version": model_version,
                    "prompt_template_version": prompt_template_version,
                    "prompt_hash": prompt_hash,
                    "reasoning_trace": trace_hash,
                    "model_card": card_id,
                    "model_card_hash": card_hash,
                    "standard_version": _standard_version(session, use_case, at),
                },
            )
        )
        self._store(
            lambda: self.evidence.emit(
                session,
                correlation_id=evaluation.request_id,
                event_type=EventType.EGRESS,
                actor_type=actor_type,
                actor_id=actor_id,
                classification=classification,
                payload={
                    **common,
                    "note": "Payload content is not copied to the evidence plane.",
                },
            )
        )


def _reasoning_trace(payload: Mapping[str, Any] | None) -> str:
    """Extract provider accounts only from documented response locations."""
    parts: list[str] = []

    def text(value: Any) -> None:
        if isinstance(value, str) and value.strip():
            parts.append(value)
        elif isinstance(value, list):
            for item in value:
                if isinstance(item, dict):
                    text(item.get("text"))
        elif isinstance(value, dict):
            text(value.get("summary"))
            text(value.get("text"))

    def blocks(value: Any) -> list[Any]:
        return value if isinstance(value, list) else []

    def account(value: Any) -> None:
        if isinstance(value, dict):
            text(value.get("reasoning"))
            text(value.get("reasoning_content"))

    if not payload:
        return ""
    account(payload)
    for choice in blocks(payload.get("choices")):
        if isinstance(choice, dict):
            account(choice.get("message"))
    for block in blocks(payload.get("content")):
        if isinstance(block, dict) and block.get("type") == "thinking":
            text(block.get("thinking"))
    for block in blocks(payload.get("output")):
        if isinstance(block, dict) and block.get("type") == "reasoning":
            text(block.get("summary"))
    return "\n".join(parts)


def _standard_version(session: Session, usecase_id: str, at: datetime | None) -> str:
    from kognita.usecases import _standard_version as _in_force
    return _in_force(session, usecase_id, at)


def _response_is_material(entry: Any) -> bool:
    """Tier 2 and above, and high-materiality use cases, release material output."""
    if entry is None:
        return False
    tier = getattr(entry, "proposed_tier", 0)
    if type(tier) is int and tier >= 2:
        return True
    from kognita.usecases import is_material
    try:
        return bool(is_material(entry))
    except (TypeError, ValueError, AttributeError):
        return True


def _actor_type(agent_name: str | None, trigger: str | None) -> ActorType:
    if agent_name:
        return ActorType.AGENT
    return ActorType.SYSTEM


def _actor_id(agent_name: str | None, trigger: str | None) -> str:
    return agent_name or trigger or "gateway"


__all__ = [
    "ClientConfiguration",
    "Gateway",
    "GatewayResponse",
]
