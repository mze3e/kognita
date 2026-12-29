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
        for action in ("active", "missing", "unknown"):
            session.add(_PendingAction(id=action, run_id="run"))
            session.flush()
            lifecycle = {"settled": Event()}
            if action == "active":
                lease = _actions._local_read_lease(engine, action, lifecycle)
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
        session.commit()
        assert verify_chain(session) > 0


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
