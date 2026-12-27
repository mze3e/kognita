"""Institutional standards: proposal, Knowledge Lead approval, versions and client content."""
from datetime import datetime, timedelta, timezone
import json

import pytest
from sqlmodel import select

import kognita
from kognita.autonomy import _checks
from kognita.claims import Claim, ClaimType, record_claim
from kognita.envelope import Envelope
from kognita.evidence import verify_chain
from kognita.models import EvidenceEvent, Interaction, InteractionLink, Proposal, RetainedContent, RunRecord, UseCase
from kognita.registry import _deployment_hash, approve_deployment, register
from kognita.vocabulary import ActorType, CheckResult, EventType
from kognita.memory import (
    Standard, approve_standard, current_standard, propose_standard,
)

NOW = datetime(2026, 6, 1, 12, 0, tzinfo=timezone.utc)
LATER = NOW + timedelta(days=10)
CLIENT = "client-1"
OTHER = "client-2"
SENTENCE = "Client may be considering a sale of the riverside property"
_DEPLOYMENT = dict(
    system_prompt="prompt", instructions="instructions", tools=[], permissions=[],
    data_sources=[], orchestration="one step", memory_behavior="none",
)


def _standard(version="1", content="Use the current house view", effective=None, expiry=None, refs=("outcome:12",)):
    return Standard("house-view", version, effective or NOW, None, refs, content, expiry, "advice")


@pytest.fixture
def ready(session, evidence):
    session.add(UseCase(
        usecase_id="advice", version=1, effective_from=datetime(2020, 1, 1, tzinfo=timezone.utc),
        record={"usecase_id": "advice", "knowledge_lead": "knowledge-lead", "version": 1},
    ))
    session.add(Interaction(id="i1", client_id=CLIENT, use_case="advice"))
    session.add(Interaction(id="i2", client_id=OTHER, use_case="advice"))
    session.add(RunRecord(id="run-1", control_state="live", started_at=NOW, wall_clock_seconds=3600))
    session.flush()
    session.add(InteractionLink(interaction_id="i1", run_id="run-1", correlation_id="i1"))
    session.flush()
    agent = register(session, name="advisor", owner_exec="owner")
    agent.purpose = "Prepare advice"
    agent.use_cases = ["advice"]
    agent.permitted_systems = ["research"]
    agent.tool_allowlist = {"read": {"verb": "read", "required_level": 0, "permissions": ["read"], "system": "research"}}
    agent.autonomy_level = 0
    agent.review_date = NOW + timedelta(days=90)
    agent.principal = "alice"
    agent.environment = "test"
    agent.deployment_date = NOW
    agent.model = "fixture-model"
    approve_deployment(session, agent.name, deployment=dict(_DEPLOYMENT), evidence=evidence, actor_id="owner")
    session.flush()
    return session


def _writes(session):
    return [row for row in session.exec(select(EvidenceEvent).where(EvidenceEvent.event_type == EventType.MEMORY_WRITE)) if row.payload.get("allowed") is True]


def _stored(session):
    return " ".join(row.body for row in session.exec(select(RetainedContent)))


def test_names_are_exported():
    for name in (
        "Standard", "propose_standard", "approve_standard", "current_standard",
    ):
        assert name in kognita.__all__
        assert hasattr(kognita, name)
    assert EventType.MEMORY_WRITE.value == "MEMORY_WRITE"


def test_kognita_keeps_no_working_or_client_memory():
    for name in ("MemoryRecord", "MemoryScope", "write_memory", "propose_memory", "verify_memory"):
        assert name not in kognita.__all__ and not hasattr(kognita, name)


def test_memory_events_from_before_are_not_standards(ready, evidence):
    evidence.emit(ready, correlation_id="i1", event_type=EventType.MEMORY_WRITE, actor_type=ActorType.SYSTEM, actor_id="memory", payload={
        "allowed": True, "action": "write", "scope": "RELATIONSHIP", "client_id": CLIENT, "content_hash": "gone", "standard_version": "",
    })
    proposal = propose_standard(ready, _standard(), evidence=evidence, correlation_id="std", proposer_id="agent-1", usecase_id="advice", agent_name="advisor", now=NOW)
    approve_standard(ready, proposal, evidence=evidence, correlation_id="std", approver_id="knowledge-lead", actor_type=ActorType.HUMAN, now=NOW)
    assert current_standard(ready, "house-view", usecase_id="advice", now=NOW).version == "1"


def test_proposal_tamper_and_wrong_kind_do_not_apply(ready, evidence):
    session = ready
    proposal = propose_standard(session, _standard(), evidence=evidence, correlation_id="std", proposer_id="agent-1", usecase_id="advice", agent_name="advisor", now=NOW)
    proposal.change = {**proposal.change, "body": {**proposal.change["body"], "content": "rewritten after review"}}
    session.add(proposal)
    session.flush()
    other = Proposal(kind="policy", before_snapshot={}, change=proposal.change, rationale="r", subject_type="standard", subject_id="house-view", proposer_id="agent-1")
    session.add(other)
    session.flush()
    for wrong in (proposal, other):
        with pytest.raises(ValueError, match="MEMORY_BINDING"):
            approve_standard(session, wrong, evidence=evidence, correlation_id="std", approver_id="knowledge-lead", actor_type=ActorType.HUMAN, now=NOW)
    assert _writes(session) == []


def test_single_client_content_cannot_enter_a_standard(ready, evidence):
    session = ready
    record_claim(session, Claim("c1", CLIENT, SENTENCE, ClaimType.INFERENCE), evidence=evidence, interaction_id="i1")
    for content in (
        SENTENCE,
        f"Learned from {CLIENT}",
        f"Learned from {CLIENT[:6]}\u200b{CLIENT[6:]}",
        "Learned from \uff43lient-1",
        json.dumps({"client_id": CLIENT, "note": SENTENCE}),
    ):
        if "\u200b" in content:
            with pytest.raises(ValueError, match="MEMORY_INVALID"):
                _standard(content=content)
            continue
        with pytest.raises(ValueError, match="MEMORY_CLIENT_CONTENT"):
            propose_standard(session, _standard(content=content), evidence=evidence, correlation_id="std", proposer_id="agent-1", usecase_id="advice", agent_name="advisor", now=NOW)
    with pytest.raises(ValueError, match="MEMORY_CLIENT_CONTENT"):
        propose_standard(session, _standard(refs=(CLIENT,)), evidence=evidence, correlation_id="std", proposer_id="agent-1", usecase_id="advice", agent_name="advisor", now=NOW)
    with pytest.raises(ValueError, match="MEMORY_EVIDENCE"):
        _standard(refs="outcome:12")
    assert not session.exec(select(Proposal).where(Proposal.kind == "institutional_standard")).all()
    assert SENTENCE not in json.dumps([row.payload for row in session.exec(select(EvidenceEvent).where(EvidenceEvent.event_type == EventType.MEMORY_WRITE))])


def test_knowledge_lead_approval_versions_the_deployment(ready, evidence):
    session = ready
    from kognita.registry import get
    agent = get(session, "advisor")
    before = agent.deployment_hash
    proposal = propose_standard(session, _standard(), evidence=evidence, correlation_id="std", proposer_id="agent-1", usecase_id="advice", agent_name="advisor", now=NOW)
    with pytest.raises(ValueError, match="MEMORY_STANDARD"):
        current_standard(session, "house-view", usecase_id="advice", now=NOW)
    with pytest.raises(ValueError, match="MEMORY_KNOWLEDGE_LEAD"):
        approve_standard(session, proposal, evidence=evidence, correlation_id="std", approver_id="owner", actor_type=ActorType.HUMAN, now=NOW)
    with pytest.raises(ValueError, match="MEMORY_KNOWLEDGE_LEAD"):
        approve_standard(session, proposal, evidence=evidence, correlation_id="std", approver_id="knowledge-lead", actor_type=ActorType.AGENT, now=NOW)
    with pytest.raises(ValueError, match="MEMORY_VERIFIER"):
        own = propose_standard(session, _standard(version="9"), evidence=evidence, correlation_id="std", proposer_id="knowledge-lead", usecase_id="advice", agent_name="advisor", now=NOW)
        approve_standard(session, own, evidence=evidence, correlation_id="std", approver_id="knowledge-lead", actor_type=ActorType.HUMAN, now=NOW)
    approved = approve_standard(session, proposal, evidence=evidence, correlation_id="std", approver_id="knowledge-lead", actor_type=ActorType.HUMAN, now=NOW)
    assert approved.version == "1"
    assert current_standard(session, "house-view", usecase_id="advice", now=NOW).version == "1"
    session.refresh(agent)
    assert agent.deployment_hash != before
    assert agent.deployment_hash == _deployment_hash(agent, agent.tool_allowlist["_deployment"])
    behavior = agent.tool_allowlist["_deployment"]["memory_behavior"]
    assert "house-view" in behavior and "\"1\"" in behavior
    assert agent.tool_allowlist["_deployment"]["instructions"] == "instructions"
    assert SENTENCE not in behavior
    event = _writes(session)[-1]
    assert event.payload["standard_version"] == "1"
    assert "Use the current house view" not in json.dumps(event.payload)
    checks = _checks(Envelope(principal="alice", purpose="advice", tool="read", agent_name="advisor"), agent, NOW)
    assert next(check for check in checks if check.check == "S1-DEPLOYMENT").result is CheckResult.PASS
    with pytest.raises(ValueError, match="MEMORY_BINDING"):
        approve_standard(session, proposal, evidence=evidence, correlation_id="std", approver_id="knowledge-lead", actor_type=ActorType.HUMAN, now=NOW)
    verify_chain(session)


def test_superseded_and_expired_standards_cannot_be_used(ready, evidence, engine):
    session = ready
    first = propose_standard(session, _standard(expiry=NOW + timedelta(days=5)), evidence=evidence, correlation_id="std", proposer_id="agent-1", usecase_id="advice", agent_name="advisor", now=NOW)
    approve_standard(session, first, evidence=evidence, correlation_id="std", approver_id="knowledge-lead", actor_type=ActorType.HUMAN, now=NOW)
    original = _approved_body(session)
    second = propose_standard(
        session, _standard(version="2", effective=LATER, content="Use the revised house view"),
        evidence=evidence, correlation_id="std", proposer_id="agent-1", usecase_id="advice", agent_name="advisor", now=NOW,
    )
    approve_standard(session, second, evidence=evidence, correlation_id="std", approver_id="knowledge-lead", actor_type=ActorType.HUMAN, now=NOW)
    assert _approved_body(session) == original
    assert original["superseded"] is None
    assert current_standard(session, "house-view", usecase_id="advice", now=NOW).version == "1"
    assert current_standard(session, "house-view", usecase_id="advice", now=LATER).version == "2"
    with pytest.raises(ValueError, match="MEMORY_VERSION"):
        propose_standard(session, _standard(version="2", effective=LATER, content="edited in place"), evidence=evidence, correlation_id="std", proposer_id="agent-1", usecase_id="advice", agent_name="advisor", now=LATER)
    with pytest.raises(ValueError, match="MEMORY_STANDARD"):
        current_standard(session, "house-view", usecase_id="advice", now=NOW + timedelta(days=5))
    session.commit()
    from sqlmodel import Session
    with Session(engine) as later:
        assert current_standard(later, "house-view", usecase_id="advice", now=LATER).version == "2"
        verify_chain(later)


def _approved_body(session, version="1"):
    from kognita.retention import RetentionStore
    event = next(
        row for row in session.exec(select(EvidenceEvent).where(EvidenceEvent.event_type == EventType.MEMORY_WRITE))
        if row.payload.get("action") == "approve" and row.payload.get("standard_version") == version
    )
    return json.loads(RetentionStore().read(session, event.payload["content_hash"]))


def test_damaged_standard_fails_closed(ready, evidence):
    session = ready
    proposal = propose_standard(session, _standard(), evidence=evidence, correlation_id="std", proposer_id="agent-1", usecase_id="advice", agent_name="advisor", now=NOW)
    approve_standard(session, proposal, evidence=evidence, correlation_id="std", approver_id="knowledge-lead", actor_type=ActorType.HUMAN, now=NOW)
    event = next(row for row in session.exec(select(EvidenceEvent)) if row.payload.get("action") == "approve")
    row = session.get(RetainedContent, event.payload["content_hash"])
    row.body = row.body.replace("house view", "rewritten view")
    session.add(row)
    session.flush()
    with pytest.raises(ValueError, match="MEMORY_STANDARD"):
        current_standard(session, "house-view", usecase_id="advice", now=NOW)
