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
