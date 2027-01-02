"""Private execution and compensation controls; never execute on worker DB sessions."""
from __future__ import annotations

from threading import Event, Lock, Thread
from time import monotonic
from weakref import WeakKeyDictionary

from kognita.envelope import Check
from kognita.vocabulary import ActorType, CheckResult, EventType

_lock = Lock()
_active = {}
_compensations = WeakKeyDictionary()
_uncertain = WeakKeyDictionary()


def _matches(spec, permission):
    """Runtime capability metadata must match approved deployment behavior."""
    if not isinstance(permission, dict):
        return False
    compensation = getattr(spec, '_compensation_name', getattr(spec.compensation, '__name__', None))
    return (permission.get('verb') == spec.verb
        and permission.get('required_level') == spec.required_level
        and permission.get('reversible', False) == spec.reversible
        and permission.get('max_duration', 30.0) == spec.max_duration
        and (not spec.reversible or permission.get('compensation') == compensation)
        and all(bool(permission.get(key, False)) == getattr(spec, key)
                for key in ('external', 'client_data', 'public_content')))


def _checks(spec):
    if spec.verb in ('draft', 'queue', 'send', 'execute') and not spec.reversible:
        return [Check(check='S6C-IRREVERSIBLE', regime='INTERNAL',
                      result=CheckResult.REQUIRES_HUMAN, citation='S6C-IRREVERSIBLE')]
    return []


def _stop(*, agent=None, run=None, delegation=None):
    with _lock:
        for key, item in tuple(_active.items()):
            if ((agent and key[0] == agent) or (run and key[1] == run)
                    or (delegation and delegation in key[2])):
                item.set()


def _bounded(fn, *, seconds, agent, run, delegation, cancel=None, _authority=(), _check=None, _lifecycle=None):
    """Return an outcome; cancellation is confirmed only by the transport."""
    if seconds <= 0:
        if _lifecycle is not None:
            _lifecycle['settled'] = Event()
            _lifecycle['settled'].set()
        return 'timeout', None
    done, stop = Event(), Event()
    if _lifecycle is not None:
        _lifecycle['settled'] = done
    result = []
    finished = []
    key = (agent, run, frozenset([delegation, *_authority]), object())
    def work():
        try:
            result.append((True, fn()))
        except BaseException as exc:
            result.append((False, exc))
        finally:
            finished.append(monotonic())
            done.set()
    with _lock:
        _active[key] = stop
    try:
        deadline = monotonic() + seconds
        Thread(target=work, daemon=True).start()
        while not done.wait(min(0.01, max(0, deadline - monotonic()))):
            if _check is not None:
                try:
                    if not _check():
                        stop.set()
                except Exception:
                    stop.set()
            timeout = monotonic() >= deadline
            if stop.is_set() or timeout:
                confirmed = False
                if cancel:
                    cancellation_done = Event()
                    confirmation = []
                    def request_cancel():
                        try:
                            confirmation.append(cancel())
                            if confirmation[-1] is True and _lifecycle is not None:
                                _lifecycle['canceled'] = True
                        except Exception:
                            confirmation.append(False)
                        finally:
                            cancellation_done.set()
                    Thread(target=request_cancel, daemon=True).start()
                    cancellation_done.wait(0.01)
                    confirmed = bool(confirmation and confirmation[0] is True)
                    if confirmation and confirmation[0] == 'connection_aborted':
                        return 'connection_aborted', None
                if done.is_set():
                    if timeout:
                        return 'timeout', None
                    if confirmed and result and not result[0][0]:
                        return ('timeout' if timeout else 'canceled'), None
                    break
                return ('timeout' if timeout else 'canceled' if confirmed else 'cancellation_requested'), None
        if finished[0] > deadline:
            return 'timeout', None
        ok, value = result[0]
        if not ok:
            return 'failed', value
        return 'completed', value
    finally:
        with _lock:
            _active.pop(key, None)


def _register_compensation(session, run_id, spec, envelope, evaluation, evidence):
    from kognita.models import CompensatingAction
    from kognita.retention import RetentionStore
    digest = RetentionStore().retain_value(session, {**evaluation.to_dict(), 'context': {k: v for k, v in envelope.context.items() if k != '_agent_credential'}}, kind='compensation',
                use_case=envelope.purpose, correlation_id=evaluation.request_id)
    row = CompensatingAction(run_id=run_id, name=spec.name, citation='S6C-RECOVER:' + digest)
    session.add(row)
    session.flush()
    _compensations.setdefault(session.get_bind(), {})[(row.id, row.citation)] = (spec.compensation, envelope, evaluation)
    evidence.emit(session, correlation_id=evaluation.request_id, event_type=EventType.INTERVENTION,
                  actor_type=ActorType.SYSTEM, actor_id='governance-pdp',
                  payload={'action': 'register_compensating_action', 'run_id': run_id,
                           'compensating_action_id': row.id, 'name': spec.name, 'citation': 'S6C-RECOVER'})


def _begin_action(session, run_id, spec, envelope, evaluation, evidence):
    from sqlalchemy import update
    from kognita.models import RunRecord, _PendingAction
    # Serialize admission against recovery's pause and pending-action query.
    changed = session.execute(update(RunRecord).where(
        RunRecord.id == run_id, RunRecord.control_state == 'live'
    ).values(control_state='live').execution_options(synchronize_session=False))
    if changed.rowcount != 1:
        raise RuntimeError('S6C-RECOVER: run is stopped; action release refused')
    if spec.reversible:
        _register_compensation(session, run_id, spec, envelope, evaluation, evidence)
    row = _PendingAction(id=evaluation.request_id, run_id=run_id)
    session.add(row)
    evidence.emit(session, correlation_id=evaluation.request_id, event_type=EventType.INTERVENTION,
                  actor_type=ActorType.SYSTEM, actor_id='governance-pdp',
                  payload={'action': '_action_pending', 'run_id': run_id,
                           'name': spec.name, '_compensation': getattr(spec.compensation, '__name__', None),
                           'citation': 'S6C-RECOVER'})
    # External effects must not outlive an uncommitted release intent.
    session.commit()
    return row.id


def _finish_action(session, action_id, evidence, *, _lifecycle=None, _commit=True):
    from kognita.models import _PendingAction
    row = session.get(_PendingAction, action_id)
    if row is not None and _lifecycle and not (
            _lifecycle.get('settled', Event()).is_set() or _lifecycle.get('canceled')):
        with _lock:
            _uncertain.setdefault(session.get_bind(), {})[action_id] = _lifecycle
        evidence.emit(session, correlation_id=action_id, event_type=EventType.INTERVENTION,
                      actor_type=ActorType.SYSTEM, actor_id='governance-pdp',
                      payload={'action': '_action_uncertain', 'run_id': row.run_id,
                               **({'local_read_inode': _lifecycle['local_read_inode']}
                                  if 'local_read_inode' in _lifecycle else {}),
                               'citation': 'S6C-RECOVER'})
        session.commit()
        return
    if row is not None:
        run_id = row.run_id
        session.delete(row)
        evidence.emit(session, correlation_id=action_id, event_type=EventType.INTERVENTION,
                      actor_type=ActorType.SYSTEM, actor_id='governance-pdp',
                      payload={'action': '_action_finished', 'run_id': run_id,
                               '_settlement': ('canceled' if _lifecycle and
                                   _lifecycle.get('canceled') else 'completed'),
                               'citation': 'S6C-RECOVER'})
        if _commit:
            session.commit()
        if _commit and _lifecycle and _lifecycle.get('local_read_inode'):
            try:
                _read_lock_path(session.get_bind(), action_id).unlink(missing_ok=True)
            except OSError:
                pass  # Already settled. A leftover lock file cannot authorize an action.
        with _lock:
            _uncertain.get(session.get_bind(), {}).pop(action_id, None)


def _reconcile_actions(session, run_id, evidence):
    from sqlmodel import select
    from kognita.models import _PendingAction
    # Unknown actions (including after restart) remain pending. Only observed
    # completion or explicit transport confirmation can settle this barrier.
    rows = session.exec(select(_PendingAction.id).where(
        _PendingAction.run_id == run_id).limit(100)).all()
    cleanup = []
    for action_id in rows:
        with _lock:
            lifecycle = _uncertain.get(session.get_bind(), {}).get(action_id)
        if ((lifecycle and (lifecycle['settled'].is_set() or lifecycle.get('canceled')))
                or (not lifecycle and _local_read_stopped(session, action_id, run_id))):
            if not lifecycle or lifecycle.get('local_read_inode'):
                cleanup.append(_read_lock_path(session.get_bind(), action_id))
            _finish_action(session, action_id, evidence, _lifecycle=lifecycle, _commit=False)
    session.flush()
    if cleanup:
        # Recovery can be committed by the caller. Rollback must preserve proof.
        from sqlalchemy import event
        transaction = session.get_transaction()

        def remove_settled(current):
            if current.get_transaction() is not transaction or current.in_nested_transaction():
                return
            for path in cleanup:
                if path is not None:
                    try:
                        path.unlink(missing_ok=True)
                    except OSError:
                        pass

        event.listen(session, "after_commit", remove_settled, once=True)


def _recover(session, steps, evidence, correlation_id, registry=None):
    from sqlmodel import select
    from kognita.models import EvidenceEvent
    # Indexed correlation bounds the search to this run's interaction.
    events = session.exec(select(EvidenceEvent).where(EvidenceEvent.correlation_id == correlation_id,
                         EvidenceEvent.event_type == EventType.INTERVENTION)).all()
    completed = {e.payload.get('compensating_action_id') for e in events
                 if e.payload.get('action') == 'compensation' and e.payload.get('outcome') == 'completed'}
    for step in steps:
        if step['id'] in completed:
            step['outcome'] = 'already_completed'
            continue
        callback = _compensations.get(session.get_bind(), {}).get((step['id'], step['citation']))
        if callback is None and registry is not None and step['citation'].startswith('S6C-RECOVER:'):
            import json
            from kognita.retention import RetentionStore
            from kognita.envelope import Envelope
            from kognita.tools import _evaluation_from_continuation
            retained = RetentionStore().read(session, step['citation'].split(':', 1)[1])
            if retained and step['name'] in registry:
                spec = registry.get(step['name'])
                if spec.reversible and callable(spec.compensation):
                    payload = json.loads(retained)
                    envelope = Envelope(**payload['envelope'], context=payload.get('context', {}))
                    callback = (spec.compensation, envelope, _evaluation_from_continuation(payload, envelope))
        outcome = 'unavailable'
        if callback:
            fn, envelope, evaluation = callback
            try:
                fn(envelope, evaluation, session)
                outcome = 'completed'
            except Exception:
                outcome = 'failed'
        step['outcome'] = outcome
        evidence.emit(session, correlation_id=correlation_id, event_type=EventType.INTERVENTION,
                      actor_type=ActorType.SYSTEM, actor_id='governance-pdp',
                      payload={'action': 'compensation', 'compensating_action_id': step['id'],
                               'name': step['name'], 'outcome': outcome, 'citation': 'S6C-RECOVER'})


def _read_lock_path(engine, action_id):
    """Only file-backed SQLite has a local, operator-owned storage directory."""
    from pathlib import Path
    from hashlib import sha256
    db = engine.url.database
    if engine.dialect.name != 'sqlite' or not db or db == ':memory:' or engine.url.query:
        return None
    database = Path(db).resolve(strict=True)
    digest = sha256(bytes(database) + b"\0" + action_id.encode()).hexdigest()
    return database.with_name(f'.kognita-read-{digest}')


def _local_read_lease(engine, action_id, lifecycle):
    """The worker owns the descriptor until it has left the vault lock."""
    import os
    if os.name != "posix":
        return None
    import fcntl
    path = _read_lock_path(engine, action_id)
    if path is None:
        return None
    stream = path.open('xb')
    try:
        fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        info = os.fstat(stream.fileno())
        lifecycle['local_read_inode'] = [info.st_dev, info.st_ino]
        return stream
    except BaseException:
        stream.close()
        path.unlink(missing_ok=True)
        raise


def _local_read_stopped(session, action_id, run_id):
    """A missing, replaced or still locked file never proves settlement."""
    import os
    from sqlmodel import select
    from kognita.models import EvidenceEvent
    if os.name != "posix":
        return False
    import fcntl
    events = session.exec(select(EvidenceEvent).where(
        EvidenceEvent.correlation_id == action_id,
        EvidenceEvent.event_type == EventType.INTERVENTION,
        EvidenceEvent.actor_type == ActorType.SYSTEM,
        EvidenceEvent.actor_id == 'governance-pdp'))
    proofs = [e.payload.get('local_read_inode') for e in events
              if e.payload.get('action') == '_action_uncertain' and e.payload.get('run_id') == run_id]
    if len(proofs) != 1 or not proofs[0]:
        return False
    try:
        path = _read_lock_path(session.get_bind(), action_id)
        if path is None or path.is_symlink():
            return False
        with path.open('rb') as stream:
            info = os.fstat(stream.fileno())
            if [info.st_dev, info.st_ino] != proofs[0]:
                return False
            fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
            return True
    except OSError:
        return False
