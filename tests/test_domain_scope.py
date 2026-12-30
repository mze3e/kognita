from datetime import datetime, timezone

import pytest
from fixtures.agents import register
from kognita.credentials import issue, revoke
from kognita.envelope import Envelope
from kognita.governance import PolicySnapshot, decide, load_snapshot
from kognita.packs import PackError, resolve_pack
from kognita.packs.scope import Domain, bind_domains
from kognita.vocabulary import CheckResult
from test_packs import _pack_dir


@pytest.fixture
def active(tmp_path):
    def make(name, denied):
        _pack_dir(tmp_path, name, {name: denied})
        pack = resolve_pack(name, user_root=tmp_path / "user")
        return Domain(name, pack, {"actor_location": "string"})
    return (make("audit", "XX"), make("health", "YY"), make("other", "ZZ"))


def controls(snapshot, agent=None, purpose="one"):
    result = decide(Envelope("alice", purpose, "read", agent_name=agent, actor_location="XX",
                             arguments={"actor_location": "XX", "domain":"other"}),
                    snapshot, purposes=["one","two"], engages=lambda *args: False,
                    rules={}, as_of=datetime(2026,1,1,tzinfo=timezone.utc))
    return {c.check: c.result for c in result.checks if c.check.startswith("DOMAIN")}


def test_triggers_all_contribute_and_missing_scope_applies_all(session, active):
    def bind(triggers, facts, packs=active):
        return bind_domains(PolicySnapshot(), session, packs, client_domains=["audit"],
                            trigger_domains=triggers, facts=facts)
    snapshot = bind([["health"],["audit"]], {"actor_location":"YY"})
    expected = {"DOMAIN:audit":CheckResult.PASS, "DOMAIN:health":CheckResult.FAIL}
    assert controls(snapshot) == controls(snapshot, purpose="two") == expected
    for facts in [{}, {"actor_location": 1}, {"actor_location":" "}]:
        assert controls(bind([["health"],None], facts)) == {
            "DOMAIN:"+key:CheckResult.ESCALATE for key in ["audit","health","other"]}
    assert controls(bind([], {}, [])) == {
        "DOMAIN-NO-ACTIVE-CONTROL":CheckResult.FAIL, "DOMAIN-UNKNOWN":CheckResult.FAIL}


@pytest.mark.parametrize("client_facing", [True, False])
def test_unknown_domain_is_refused_wherever_it_is_declared(session, evidence, active, client_facing):
    """A misspelling must not drop the control the declaration meant to select."""
    register(session, name="analyst", owner_exec="owner")
    secret = issue(session, "analyst", evidence=evidence, actor_id="owner")
    def outcome(client, *, agent=None, trigger=()):
        return controls(bind_domains(
            load_snapshot(session), session, iter(active), client_domains=client,
            agent_name="analyst" if agent is not None else None, credential=secret,
            registrations={"analyst": agent}, trigger_domains=trigger,
            facts={"actor_location": "AA"}, client_facing=client_facing,
        ), "analyst" if agent is not None else None)
    refused = CheckResult.FAIL
    assert "DOMAIN-UNKNOWN" not in outcome(["health"], agent=["audit"])
    for typo in ("adit", "Audit", "audit\u200b"):
        assert outcome(["health"], agent=[typo])["DOMAIN-UNKNOWN"] is refused
        assert outcome(["health"], agent=["audit", typo])["DOMAIN-UNKNOWN"] is refused
        assert outcome([typo], agent=["health"])["DOMAIN-UNKNOWN"] is refused
        assert outcome(None, agent=[typo])["DOMAIN-UNKNOWN"] is refused
        assert outcome(["health"], trigger=[["health"], [typo]])["DOMAIN-UNKNOWN"] is refused
        assert outcome([typo], trigger=[None])["DOMAIN-UNKNOWN"] is refused


def test_verified_registration_is_required_for_narrowing(session, evidence, active):
    register(session, name="analyst", owner_exec="owner")
    secret = issue(session, "analyst", evidence=evidence, actor_id="owner")
    def bind(token):
        return bind_domains(load_snapshot(session), session, active, agent_name="analyst",
            credential=token, client_domains=["health"], registrations={"analyst":["audit"]},
            facts={"actor_location":"XX"})
    snapshot = bind(secret)
    assert controls(snapshot, "analyst") == {"DOMAIN:audit":CheckResult.FAIL,"DOMAIN:health":CheckResult.PASS}
    assert controls(snapshot, "other") == {"DOMAIN-IDENTITY":CheckResult.FAIL}
    with pytest.raises(PackError):
        bind("wrong")
    revoke(session, "analyst", secret, evidence=evidence, actor_id="owner")
    with pytest.raises(PackError):
        bind(secret)


def test_bad_declarations_and_collisions_stop_binding(session, active):
    with pytest.raises(PackError, match="Undeclared"):
        Domain("audit", active[0].pack, {"other":"boolean"})
    with pytest.raises(PackError, match="Duplicate"):
        bind_domains(PolicySnapshot(), session, active*2, client_domains=[], facts={})


def test_read_only_snapshot_uses_declared_facts_and_refuses_legacy_activation(tmp_path):
    from kognita.packs.scope import read_domain
    from kognita.packs.catalog import read_pack_files, content_hash
    from test_packs import _load
    _pack_dir(tmp_path, "clinical", {"location": "YY"})
    directory = tmp_path / "user" / "clinical"
    meta = directory / "pack.toml"
    meta.write_text(meta.read_text() + 'ontology = "clinical"\n[facts]\nactor_location = "string"\n')
    digest = content_hash(read_pack_files(directory))
    control = read_domain(directory, expect=digest)
    assert control.name == "clinical"
    assert _load(tmp_path, "clinical") == 1
    meta.write_text(meta.read_text().replace("actor_location", "made_up"))
    with pytest.raises(PackError, match="digest"):
        read_domain(directory, expect=digest)
    with pytest.raises(PackError, match="Undeclared"):
        read_domain(directory, expect=content_hash(read_pack_files(directory)))


@pytest.mark.parametrize("fact", ["relationship_manager", "assigned_editor"])
def test_pack_names_assignment_fact(tmp_path, session, fact):
    from pathlib import Path
    from kognita.packs.catalog import content_hash, read_pack_files
    from kognita.packs.scope import read_domain

    shipped = (Path(__file__).parents[1] / "src/kognita/packs/data/private-banking"
               / "policy/relationship-manager.yaml").read_text()
    _pack_dir(tmp_path, "assignment", {"relationship-manager": "unused"})
    root = tmp_path / "user/assignment"
    (root / "policy/relationship-manager.yaml").write_text(shipped.replace("relationship_manager", fact))
    meta = root / "pack.toml"
    meta.write_text(meta.read_text() + f'ontology = "assignment"\n[facts]\n{fact} = "string"\n')
    domain = read_domain(root, expect=content_hash(read_pack_files(root)))
    for facts, expected in [({fact: "alice"}, CheckResult.PASS), ({fact: "bob"}, CheckResult.FAIL),
                            ({}, CheckResult.FAIL), ({fact: 1}, CheckResult.FAIL)]:
        bound = bind_domains(PolicySnapshot(), session, [domain], client_domains=["assignment"],
                             trigger_domains=[["assignment"]], facts=facts)
        assert controls(bound) == {"DOMAIN:relationship-manager": expected}
    meta.write_text(meta.read_text().replace('"string"', '"boolean"'))
    with pytest.raises(PackError, match="mistyped"):
        read_domain(root, expect=content_hash(read_pack_files(root)))
