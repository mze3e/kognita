"""Mount safety invariants run even without the optional vault package."""
import pytest


def test_cancellation_and_commit_are_mutually_exclusive():
    from kognita._kognos import WriteRelease
    canceled = WriteRelease()
    assert canceled.cancel(1)
    with pytest.raises(PermissionError):
        canceled.begin()
    committed = WriteRelease()
    committed.begin()
    assert not committed.cancel(1)
    with pytest.raises(PermissionError):
        committed.begin()


def test_recovery_needs_the_same_finished_read_after_restart(tmp_path):
    import os
    from threading import Event
    from sqlmodel import Session
    from kognita import _actions
    from kognita.db import create_all, make_engine
    from kognita.evidence import EvidenceWriter, verify_chain
    from kognita.models import _PendingAction, RunRecord

    if os.name != "posix":
        pytest.skip("Local read recovery requires POSIX file locks")
    db = tmp_path / "evidence.db"
    engine = make_engine(db)
    create_all(engine)
    writer = EvidenceWriter(engine)
    with Session(engine) as session:
        session.add(RunRecord(id="run"))
        session.flush()
        for action in ("active", "missing", "unknown", "replaced"):
            session.add(_PendingAction(id=action, run_id="run"))
            session.flush()
            lifecycle = {"settled": Event()}
            if action == "active":
                lease = _actions._local_read_lease(engine, action, lifecycle)
            if action == "replaced":
                _actions._local_read_lease(engine, action, lifecycle).close()
                original = _actions._read_lock_path(engine, action)
                original.rename(tmp_path / "original")
                original.touch()
            if action == "missing":
                _actions._local_read_lease(engine, action, lifecycle).close()
                _actions._read_lock_path(engine, action).unlink()
            _actions._finish_action(session, action, writer, _lifecycle=lifecycle)
    engine.dispose()
    restarted = make_engine(db)
    writer = EvidenceWriter(restarted)
    with Session(restarted) as session:
        try:
            _actions._reconcile_actions(session, "run", writer)
            assert session.get(_PendingAction, "active") is not None
        finally:
            lease.close()
        _actions._reconcile_actions(session, "run", writer)
        assert session.get(_PendingAction, "active") is None
        assert session.get(_PendingAction, "missing") is not None
        assert session.get(_PendingAction, "unknown") is not None
        assert session.get(_PendingAction, "replaced") is not None
        path = _actions._read_lock_path(restarted, "active")
        assert path.exists()
        session.commit()
        assert verify_chain(session) > 0
        assert not path.exists()


def test_long_database_lock_name(tmp_path):
    from kognita import _actions
    from kognita.db import make_engine
    path = tmp_path / ("a" * 185)
    path.touch()
    other = tmp_path / "other"
    other.touch()
    engine = make_engine(path)
    lock = _actions._read_lock_path(engine, "request")
    assert len(lock.name) < 100
    assert lock != _actions._read_lock_path(make_engine(other), "request")
    assert lock != _actions._read_lock_path(engine, "other")
    lock.touch()


def test_write_gate_rechecks_every_authority(session):
    from datetime import timedelta
    from conftest import NOW
    from kognita.mcp import _mounted_authority_live
    from kognita.models import _Authority

    for key, minutes in (("grant", 10), ("delegate", 20)):
        session.add(_Authority(id=key, kind="delegation", grantee="helper", body={
            "valid_from": NOW.isoformat(),
            "valid_until": (NOW + timedelta(minutes=minutes)).isoformat(),
        }))
    session.flush()
    chain = {"grant", "delegate"}
    assert _mounted_authority_live(session, chain, NOW)
    assert not _mounted_authority_live(session, chain, NOW + timedelta(minutes=10))
    assert not _mounted_authority_live(session, chain | {"missing"}, NOW)
    assert not _mounted_authority_live(session, set(), NOW)


@pytest.mark.parametrize("stop", ["kill", "run", "credential", "ended", "expiry", "signature"])
def test_last_gate_sees_committed_intervention(tmp_path, stop):
    from datetime import timedelta
    from sqlmodel import Session
    from conftest import NOW
    from kognita._kognos import WriteRelease
    from kognita.credentials import issue, revoke
    from kognita.db import create_all, make_engine
    from kognita.evidence import EvidenceWriter
    from kognita.mcp import _begin_mounted_write
    from kognita.models import Agent, RunRecord, _Authority

    engine = make_engine(tmp_path / "gate.db")
    create_all(engine)
    writer = EvidenceWriter(engine)
    with Session(engine) as s:
        agent = Agent(name="agent", owner_exec="owner")
        run = RunRecord(id="run")
        delegation = _Authority(id="auth", kind="delegation", grantee="agent", body={
            "valid_from": NOW.isoformat(), "valid_until": (NOW + timedelta(seconds=1)).isoformat()})
        s.add_all([agent, run, delegation])
        s.flush()
        token = issue(s, "agent", evidence=writer, actor_id="owner")
        s.commit()
        args = ("agent", token, "run", {"auth"})
        prior = WriteRelease()
        from sqlalchemy import event
        statements = []
        event.listen(engine, "before_cursor_execute", lambda conn, cursor, sql, *rest: statements.append(sql))
        _begin_mounted_write(engine, prior, *args, lambda: NOW)
        assert statements[0] == "BEGIN IMMEDIATE"
        assert prior.started
        if stop == "kill":
            agent.kill_switch = True
        elif stop == "run":
            run.control_state = "paused"
        elif stop == "credential":
            revoke(s, "agent", token, evidence=writer, actor_id="owner")
        elif stop == "ended":
            delegation.ended = True
        s.commit()
    gate = WriteRelease()
    with pytest.raises(PermissionError):
        _begin_mounted_write(engine, gate, *args, lambda: NOW + timedelta(seconds=int(stop == "expiry")),
                             lambda: stop != "signature")
    assert not gate.started
    engine.dispose()

def test_other_server_propose_does_not_require_mount_signature(session):
    from kognita.models import Approval, GovernanceDecision
    from kognita.approvals import _verify_mounted_approver
    from kognita.vocabulary import Outcome
    decision = GovernanceDecision(tool="crm/propose", request_id="crm", checks=[],
        envelope_hash="crm", outcome=Outcome.HUMAN_APPROVAL)
    session.add(decision)
    session.flush()
    _verify_mounted_approver(session, Approval(decision_id=decision.id), "bob", None)


def test_unsupported_write_store_refused_at_startup(evidence):
    from types import SimpleNamespace
    from kognita.exceptions import ConfigError
    from test_mcp import _proxy
    engine = SimpleNamespace(dialect=SimpleNamespace(name="postgresql"))
    server = SimpleNamespace(mount=SimpleNamespace(writes={"client": True}))
    with pytest.raises(ConfigError, match="SQLite"):
        _proxy(engine, evidence, None, servers=[server])


def test_latest_decision_reference(session, evidence):
    from kognita.mcp import _latest_decision_event
    from kognita.vocabulary import EventType
    for _ in range(2):
        event = evidence.emit(session, correlation_id="request", actor_id="governance-pdp",
                              event_type=EventType.POLICY_DECISION, payload={"citation": "policy"})
    evidence.emit(session, correlation_id="request", actor_id="governance-pdp",
                  event_type=EventType.APPROVAL, payload={"action": "later"})
    assert _latest_decision_event(session, "request") == event.id
