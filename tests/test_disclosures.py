"""Owner-configured disclosure gates. No legal classification is inferred."""
from datetime import timedelta

import pytest

from conftest import NOW
from fixtures.agents import register
from kognita.assurance.disclosures import (
    Scope, OutputTest, Publication, Packet, configure_scope, record_packet, disclosure_report,
)
from kognita.registry import approve_deployment


def test_customer_disclosure_and_provider_review(session, evidence):
    agent = register(session, name="agent", owner_exec="owner")
    deployment = agent.tool_allowlist["_deployment"]
    def approve(manifest=deployment):
        return approve_deployment(session, "agent", deployment=manifest, evidence=evidence, actor_id="owner")
    from kognita.assurance.disclosures import candidate_digest
    digest = candidate_digest(session, agent.name, deployment, actor_id="owner")
    assert approve().deployment_hash == digest
    def report(at):
        return disclosure_report(session, "agent", digest, as_of=at)
    assert report(NOW)["gaps"] == ["applicability unknown"]
    scope = Scope(classification_ref="review", eu="provider", outputs=("text", "audio"),
                  australia="substantial_direct", information=("contact",), decisions=("credit",),
                  includes_refusal_or_failure=True)
    with pytest.raises(ValueError):
        configure_scope(session, "agent", scope, evidence=evidence, actor_id="agent")
    options = dict(evidence=evidence, actor_id="owner")
    version = configure_scope(session, "agent", scope, **options)
    with pytest.raises(ValueError, match="missing or stale"):
        approve()
    test = OutputTest(marking_ref="marking", detection_ref="detect", safety_ref="evaluation",
                      assessed_at=NOW, valid_until=NOW + timedelta(days=1))
    policy = Publication(version="published", publication_ref="notice", information={"contact": "section A"},
                         decisions={})
    packet = Packet(scope_event=version, candidate_digest=digest, tests={"text": test}, policy=policy)
    record_packet(session, "agent", packet, **options)
    assert report(NOW)["gaps"] == ["EU missing or stale test: audio",
        "Australian unmapped decisions: credit", "Australian refusal or failure unmapped"]
    with pytest.raises(ValueError, match="unmapped"):
        approve()
    evidence.clock = lambda: NOW + timedelta(minutes=1)
    packet = Packet(scope_event=version, candidate_digest=digest, tests={"text": test,
        "audio": OutputTest(exception_ref="exception", safety_ref="evaluation",
                            assessed_at=NOW, valid_until=test.valid_until)},
        policy=policy.model_copy(update={"decisions": {"credit": "section B"},
                                         "refusal_or_failure_ref": "section C"}))
    record_packet(session, "agent", packet, **options)
    assert report(NOW)["gaps"]
    assert not report(evidence.clock())["gaps"]
    assert approve().deployment_hash == digest
    with pytest.raises(ValueError, match="DISCLOSURE"):
        approve({**deployment, "instructions": "changed"})
    evidence.clock = lambda: test.valid_until
    with pytest.raises(ValueError, match="stale"):
        approve()
    configure_scope(session, "agent", scope, **options)
    with pytest.raises(ValueError, match="Current owner"):
        record_packet(session, "agent", packet, **options)
    assert "Australian publication missing" in report(test.valid_until)["gaps"]


def test_unknown_scope_is_not_an_exception(session, evidence):
    agent = register(session, name="agent", owner_exec="owner")
    for value in ("unknown", "outside"):
        configure_scope(session, agent.name, Scope(classification_ref="ref", eu=value, australia=value),
                        evidence=evidence, actor_id="owner")
        def approve():
            approve_deployment(session, agent.name, deployment=agent.tool_allowlist["_deployment"],
                               evidence=evidence, actor_id="owner")
        if value == "unknown":
            with pytest.raises(ValueError, match="unknown"):
                approve()
        else:
            approve()
    with pytest.raises(ValueError):
        OutputTest(exception_ref="ex", assessed_at=NOW, valid_until=NOW + timedelta(days=1))
