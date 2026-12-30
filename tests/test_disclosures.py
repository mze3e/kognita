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


@pytest.mark.parametrize("sql", [
    "DELETE FROM evidence_events",
    "UPDATE evidence_events SET correlation_id='elsewhere'",
    "UPDATE evidence_events SET event_type='TOOL_CALL'",
])
def test_missing_scope_cannot_remove_gate(session, evidence, sql):
    from evidence_guard import lift_evidence_guard
    from kognita.evidence import ChainBreak
    agent = register(session, name="agent", owner_exec="owner")
    deployment = agent.tool_allowlist["_deployment"]
    options = dict(actor_id="owner", evidence=evidence)
    seq = configure_scope(session, agent.name, Scope(classification_ref="review",
        eu="provider", outputs=("text",), australia="outside"), **options)
    with pytest.raises(ValueError, match="DISCLOSURE"):
        approve_deployment(session, "agent", deployment=deployment, **options)
    session.commit()
    lift_evidence_guard(session)
    session.connection().exec_driver_sql(sql + " WHERE sequence=?", (seq,))
    session.commit()
    with pytest.raises(ChainBreak):
        disclosure_report(session, "agent", "0"*64, as_of=NOW)
    with pytest.raises(ChainBreak):
        approve_deployment(session, "agent", deployment=deployment, **options)


def test_mixed_decision_categories_and_date(session, evidence):
    agent = register(session, name="agent", owner_exec="owner")
    options = dict(actor_id="owner", evidence=evidence)
    modes = {"credit": "solely_automated", "insurance": "substantial_direct"}
    info = {"contact": "s1"}
    scope = Scope(classification_ref="review", eu="outside", australia="mixed", modes=modes,
                  information=tuple(info), decisions=tuple(modes), includes_refusal_or_failure=False)
    seq = configure_scope(session, agent.name, scope, **options)
    policy = Publication(version="1", publication_ref="public", information=info,
                         decisions={"credit":"s2", "insurance":"s3"}, published_at=NOW)
    def publish(value):
        record_packet(session, agent.name, Packet(scope_event=seq, candidate_digest="0"*64, policy=value), **options)
        return disclosure_report(session, agent.name, "0"*64, as_of=NOW)["gaps"]
    assert publish(policy)
    assert not publish(policy.model_copy(update={"modes": modes}))
    with pytest.raises(ValueError, match="future"):
        publish(policy.model_copy(update={"published_at": NOW+timedelta(days=1)}))
    with pytest.raises(ValueError, match="window"):
        OutputTest(assessed_at=NOW, valid_until=NOW+timedelta(days=36500),
                   exception_ref="except", safety_ref="check")
