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


PROVIDER = dict(classification_ref="r", eu="provider", outputs=("t",), australia="outside")
ACTIVE = dict(classification_ref="r", eu="outside", australia="solely_automated",
              information=("i",), decisions=("d",), includes_refusal_or_failure=False)
MIXED = {**ACTIVE, "australia": "mixed", "decisions": ("a", "b"),
         "modes": {"a": "solely_automated", "b": "substantial_direct"}}


@pytest.mark.parametrize("base, change", [
    (PROVIDER, {"outputs": ()}), (PROVIDER, {"eu": "outside"}), (PROVIDER, {"outputs": ("t", "t")}),
    (PROVIDER, {"information": ("i",)}), (PROVIDER, {"decisions": ("d",)}),
    (PROVIDER, {"includes_refusal_or_failure": False}),
    (ACTIVE, {"information": ()}), (ACTIVE, {"decisions": ()}), (ACTIVE, {"includes_refusal_or_failure": None}),
    (ACTIVE, {"information": ("i", "i")}), (ACTIVE, {"decisions": ("d", "d")}),
    (ACTIVE, {"modes": {"d": "solely_automated"}}),
    (MIXED, {"modes": {}}), (MIXED, {"modes": {**MIXED["modes"], "c": "solely_automated"}}),
    (MIXED, {"modes": {"a": "solely_automated", "b": "solely_automated"}}),
])
def test_incomplete_scope_is_refused(base, change):
    Scope(**base)
    with pytest.raises(ValueError):
        Scope(**{**base, **change})


def test_output_test_needs_both_checks_or_an_exception():
    window = dict(safety_ref="s", assessed_at=NOW, valid_until=NOW + timedelta(days=366))
    OutputTest(marking_ref="m", detection_ref="d", **window)
    OutputTest(exception_ref="e", **window)
    for refs in ({}, {"marking_ref": "m"}, {"detection_ref": "d"},
                 {"exception_ref": "e", "marking_ref": "m"}, {"exception_ref": "e", "detection_ref": "d"}):
        with pytest.raises(ValueError):
            OutputTest(**refs, **window)
    for until in (NOW, NOW - timedelta(days=1), NOW + timedelta(days=366, seconds=1)):
        with pytest.raises(ValueError, match="window"):
            OutputTest(exception_ref="e", **{**window, "valid_until": until})


def test_changed_owner_cannot_rely_on_the_earlier_classification(session, evidence):
    agent = register(session, name="agent", owner_exec="owner")
    deployment = agent.tool_allowlist["_deployment"]
    scope = Scope(classification_ref="r", eu="outside", australia="outside")
    sequence = configure_scope(session, "agent", scope, evidence=evidence, actor_id="owner")
    agent.owner_exec = "successor"
    session.flush()
    options = dict(evidence=evidence, actor_id="successor")
    with pytest.raises(ValueError, match="owner changed"):
        approve_deployment(session, "agent", deployment=deployment, **options)
    packet = Packet(scope_event=sequence, candidate_digest="0" * 64)
    with pytest.raises(ValueError, match="Current owner"):
        record_packet(session, "agent", packet, **options)
    sequence = configure_scope(session, "agent", scope, **options)
    record_packet(session, "agent", packet.model_copy(update={"scope_event": sequence}), **options)
    approve_deployment(session, "agent", deployment=deployment, **options)


def test_packet_needs_a_scope_and_cannot_attest_the_future(session, evidence):
    register(session, name="agent", owner_exec="owner")
    options = dict(evidence=evidence, actor_id="owner")
    later = NOW + timedelta(seconds=1)
    test = OutputTest(exception_ref="e", safety_ref="s", assessed_at=later, valid_until=NOW + timedelta(days=1))
    with pytest.raises(ValueError, match="Current owner"):
        record_packet(session, "agent", Packet(scope_event=1, candidate_digest="0" * 64), **options)
    sequence = configure_scope(session, "agent", Scope(**PROVIDER), **options)
    packet = Packet(scope_event=sequence, candidate_digest="0" * 64, tests={"t": test})
    with pytest.raises(ValueError, match="future tests"):
        record_packet(session, "agent", packet, **options)
    evidence.clock = lambda: later
    record_packet(session, "agent", packet, **options)


@pytest.mark.parametrize("regime, message", [("eu", "EU applicability"), ("australia", "Australian applicability")])
def test_each_unknown_regime_blocks_alone(session, evidence, regime, message):
    agent = register(session, name="agent", owner_exec="owner")
    options = dict(evidence=evidence, actor_id="owner")
    configure_scope(session, "agent", Scope(**{"classification_ref": "r", "eu": "outside",
                                               "australia": "outside", regime: "unknown"}), **options)
    with pytest.raises(ValueError, match=message):
        approve_deployment(session, "agent", deployment=agent.tool_allowlist["_deployment"], **options)


def test_mixed_publication_needs_a_date(session, evidence):
    register(session, name="agent", owner_exec="owner")
    options = dict(evidence=evidence, actor_id="owner")
    sequence = configure_scope(session, "agent", Scope(**MIXED), **options)
    policy = Publication(version="1", publication_ref="p", information={"i": "s"},
                         decisions={"a": "s", "b": "s"}, modes=MIXED["modes"])
    for published, expected in ((None, 1), (NOW, 0)):
        record_packet(session, "agent", Packet(scope_event=sequence, candidate_digest="0" * 64,
            policy=policy.model_copy(update={"published_at": published})), **options)
        assert len(disclosure_report(session, "agent", "0" * 64, as_of=NOW)["gaps"]) == expected


def test_autonomy_preview_is_the_next_level_only(session, evidence):
    from kognita.assurance.disclosures import candidate_digest
    agent = register(session, name="agent", owner_exec="owner")
    deployment = agent.tool_allowlist["_deployment"]
    for level in (0, 2, True, "1"):
        with pytest.raises(ValueError, match="next autonomy level"):
            candidate_digest(session, "agent", deployment, actor_id="owner", target_level=level)
    agent.autonomy_level = 6
    session.flush()
    with pytest.raises(ValueError, match="next autonomy level"):
        candidate_digest(session, "agent", deployment, actor_id="owner", target_level=7)
