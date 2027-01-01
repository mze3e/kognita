"""Offline comparison with the independently staged public banking projection."""
import json
import os
from pathlib import Path
import subprocess
import sys
import tomllib

import pytest

from fixtures.agents import _usecases
from kognita.envelope import Envelope
from kognita.governance import decide, load_snapshot
from kognita.packs import resolve_pack
from kognita.packs.catalog import content_hash, read_pack_files
from kognita.packs.scope import bind_domains, read_domain
from kognita.policy import compile_rules
from kognita.vocabulary import CheckResult, Outcome
from test_packs import AS_OF


def test_projection_agrees_with_the_shipped_controls(tmp_path, session):
    checkout = os.getenv("BANKING_ONTOLOGIES_ROOT")
    if not checkout:
        pytest.skip("requires the public ontology checkout")
    source = Path(checkout)
    root = tmp_path / "preview"
    command = [sys.executable, str(source / "tools/stage_banking.py"),
               str(Path(__file__).resolve().parents[1]), str(root)]
    summary = json.loads(subprocess.check_output(command))
    domain = read_domain(root, expect=content_hash(read_pack_files(root)))
    plan = tomllib.loads((source / "controls/private-banking-preview.toml").read_text())
    fixture = tomllib.loads((source / "tests/fixtures/fictional-discussion.toml").read_text())
    original = resolve_pack("private-banking", user_root=tmp_path, managed_root=tmp_path)
    assert {r.id for r in original.policies.rules} == set(summary["preview"] + summary["deferred"])
    assert len(original.policies.rules) == 16
    assert len(domain.pack.policies.rules) == 10
    assert domain.pack.version == original.version
    assert not domain.pack.clients and not domain.pack.products
    compile_rules(session, original.policies, at=AS_OF)
    session.flush()
    request = Envelope(principal=fixture["principal"], purpose=fixture["purpose"], tool=fixture["tool"],
                       actor_location=fixture["facts"]["rm_location"])
    snapshot = load_snapshot(session, as_of=AS_OF)
    names = [domain.name]
    inputs = plan["inputs"]
    facts = fixture["facts"]
    assert set(inputs.values()) == set(facts)
    for rule in domain.pack.policies.rules:
        payload = rule.rule
        reads = payload.get("flags") or payload.get("allow") or payload.get("deny") or [payload.get("equals")]
        assert list(reads) == [inputs[rule.id]]
    cases = {"standard": facts, "other booking": dict(facts, booking_center="HK"),
             "other domicile": dict(facts, client_domicile="GB")}
    for label, values in cases.items():
        combined = bind_domains(snapshot, session, [domain], client_domains=names,
                                trigger_domains=[names], facts=values)
        def evaluate(current):
            return decide(request, current, attributes={**values, "contact_count": 0},
                          rules=original.rules(), purposes=original.purposes, engages=original.engages,
                          as_of=AS_OF, usecases=_usecases(original.purposes))
        before, after = evaluate(snapshot), evaluate(combined)
        assert before.outcome == after.outcome == Outcome.ALLOW, label
        expected = {c.citation: c.result for c in before.checks}
        projected = [c for c in after.checks if c.check.startswith("DOMAIN:")]
        assert {c.check for c in projected} == {"DOMAIN:" + key for key in inputs}
        assert all(c.result == expected[c.citation] == CheckResult.PASS for c in projected)
