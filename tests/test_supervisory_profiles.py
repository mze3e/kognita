from datetime import timedelta
import json
import subprocess
import sys

import pytest
from sqlmodel import Session

from fixtures.agents import register
from kognita.assurance.reports import conformance_report, record_boundary
from kognita.db import make_engine, create_all
from kognita.evidence import EvidenceWriter


@pytest.mark.parametrize("profile,control", [("ESMA", "external training"), ("RBI-RAAI", "external disposition")])
def test_owner_boundary_in_cli_history(tmp_path, profile, control):
    path = tmp_path / "assurance.db"
    engine = make_engine(path)
    create_all(engine)
    with Session(engine) as session:
        agent = register(session, name="audited", owner_exec="owner")
        from kognita.models import utcnow
        at = utcnow()
        writer = EvidenceWriter(engine, clock=lambda: at + timedelta(seconds=1))
        def record(actor, status):
            record_boundary(session, agent.name, profile, control, status=status,
                            reference="external-review", actor_id=actor, evidence=writer)
        with pytest.raises(ValueError):
            record("other", "external")
        with pytest.raises(ValueError):
            record("owner", "evidenced")
        record("owner", "external")
        writer.clock = lambda: at + timedelta(seconds=2)
        record("owner", "not_applicable")
        session.commit()
        for seconds, expected in enumerate(("gap", "external", "not_applicable")):
            point = at + timedelta(seconds=seconds)
            report = conformance_report(session, agent.name, profile, as_of=point)
            rows = report["expectations"]
            row, = [item for item in rows if item["control"] == control]
            assert row["status"] == expected
            assert all(item["status"] != "evidenced" for item in rows)
            assert report["profile_version"]
        command = [sys.executable, "-m", "kognita", "assurance", "conformance", "--agent", agent.name,
                   "--db", str(path), "--profile", profile, "--as-of", point.isoformat()]
        run = subprocess.run(command, text=True, capture_output=True, timeout=30)
        assert run.returncode == 0, run.stderr
        assert json.loads(run.stdout) == report
    engine.dispose()


def test_boundary_expires_and_cannot_cross_profiles(session, evidence):
    from kognita.models import utcnow
    at = utcnow() + timedelta(seconds=1)
    agent = register(session, name="bounded", owner_exec="owner")
    evidence.clock = lambda: at
    def record(**dates):
        record_boundary(session, agent.name, "ESMA", "external review", status="external",
                        reference="case", actor_id="owner", evidence=evidence, **dates)
    def status(profile, point):
        report = conformance_report(session, agent.name, profile, as_of=point)
        return next(item["status"] for item in report["expectations"] if item["control"] == "external review")
    record()
    assert status("ESMA", at + timedelta(days=1825)) == "gap"
    assert status("RBI-RAAI", at) == "gap"
    for dates in (dict(assessed_at=at+timedelta(hours=1)), dict(review_by=at+timedelta(days=367))):
        with pytest.raises(ValueError):
            record(**dates)
    record(review_by=at+timedelta(hours=1))
    assert status("ESMA", at) == "external"
    assert status("ESMA", at+timedelta(hours=1)) == "gap"


def test_boundary_rejects_foreign_controls_and_loose_evidence(session, evidence):
    from datetime import datetime
    agent = register(session, name="strict", owner_exec="owner")
    def record(profile="ESMA", control="external review", reference="case", **dates):
        return record_boundary(session, agent.name, profile, control, status="external",
                               reference=reference, actor_id="owner", evidence=evidence, **dates)
    record()
    naive = datetime(2026, 1, 1)
    for change in (dict(profile="NIST"), dict(profile="other"), dict(control="A1"),
                   dict(control="external kill switch"), dict(control="external nothing"),
                   dict(reference=""), dict(reference="  "), dict(reference=None), dict(reference=7)):
        with pytest.raises(ValueError, match="A12: scoped"):
            record(**change)
    for dates in (dict(assessed_at=naive), dict(review_by=naive),
                  dict(assessed_at=evidence.clock(), review_by=evidence.clock())):
        with pytest.raises(ValueError, match="A12: invalid"):
            record(**dates)
    agent.deployment_hash = None
    session.flush()
    with pytest.raises(ValueError, match="A12: scoped"):
        record()


def test_boundary_belongs_to_one_owner_and_deployment(session, evidence, monkeypatch):
    from kognita.models import utcnow
    at = utcnow() + timedelta(seconds=1)
    evidence.clock = lambda: at
    agent = register(session, name="moving", owner_exec="owner")
    record_boundary(session, agent.name, "ESMA", "external review", status="external",
                    reference="case", actor_id="owner", evidence=evidence)
    def status():
        report = conformance_report(session, agent.name, "ESMA", as_of=at)
        row, = [r for r in report["expectations"] if r["control"] == "external review"]
        return row["status"], row["boundary_evidence"], len(row["evidence_sequences"])
    assert status() == ("external", "case", 1)
    from kognita.registry import approve_deployment
    original = agent.tool_allowlist["_deployment"]
    approved = agent.deployment_hash
    def approve(deployment):
        nonlocal at
        at += timedelta(seconds=1)
        approve_deployment(session, agent.name, deployment=deployment, evidence=evidence,
                           actor_id=agent.owner_exec)
    approve({**original, "instructions": "changed"})
    assert status() == ("gap", None, 0)
    approve(original)
    assert agent.deployment_hash == approved
    assert status()[0] == "external"
    from kognita.assurance.reports import PROFILES
    with monkeypatch.context() as patched:
        patched.setitem(PROFILES, "ESMA", {**PROFILES["ESMA"], "version": "0" * 64})
        assert status() == ("gap", None, 0)
    assert status()[0] == "external"
    agent.owner_exec = "successor"
    approve(original)
    assert status() == ("gap", None, 0)
