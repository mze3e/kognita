"""Signed domain controls reach every real entry point without host glue per call."""
import json
import threading
from dataclasses import replace
from http.client import HTTPConnection

import pytest

from kognita.db import make_engine
from kognita.governance import load_snapshot
from kognita.packs import PackError
from kognita.packs.ingress import ClientScope, DomainIngress, enroll
from kognita.vocabulary import CheckResult, Outcome
from test_domain_activation import review  # noqa: F401


@pytest.fixture
def managed(session, review):  # noqa: F811
    """One active control that refuses location YY, with facts the test can change."""
    from types import SimpleNamespace
    roots, hashes, sign, apply = review
    target = {"clinic": hashes["clinic"]}
    apply(target, sign(target))
    session.commit()
    seen = []
    state = SimpleNamespace(roots=roots, seen=seen, scope=ClientScope(("clinical",), {"actor_location": "AA"}),
                            withdraw=lambda: apply({}, sign({})))

    def resolve(clients, envelope):
        seen.append(clients)
        return state.scope() if callable(state.scope) else state.scope
    state.ingress = lambda **changes: DomainIngress(**{**dict(roots=roots, resolve=resolve,
        registrations={"dossier-agent": ("clinical",), "worker": ("clinical",)}), **changes})
    return state


REFUSED = ClientScope(("clinical",), {"actor_location": "YY"})


def _labels(body):
    return {c["check"] for c in json.loads(body)["checks"]} if b"checks" in body else body


def _post(server, path, headers, body):
    connection = HTTPConnection("127.0.0.1", server.server_port, timeout=10)
    try:
        connection.request("POST", path, body, headers)
        reply = connection.getresponse()
        return reply.status, reply.read()
    finally:
        connection.close()


def _serve(server):
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return thread


def _held_tool(session, evidence, pack):
    from kognita.credentials import issue
    from kognita.tools import Run, ToolRegistry
    from test_approval_continuation import _tool
    envelope, calls, invoke = _tool(session, evidence, pack)
    secret = issue(session, "worker", evidence=evidence, actor_id="owner")
    run = Run()
    assert invoke(replace(envelope, context={**envelope.context, "_agent_credential": secret}), run).approval_required
    registry = ToolRegistry()
    registry.register("read_note", lambda *_: calls.append(1) or "ok")
    def resume():
        from conftest import NOW
        from kognita.tools import continue_run
        from test_approval_continuation import _approval
        return continue_run(session, run.id, {_approval(session).id: True}, registry=registry,
                            evidence=evidence, approver_name="reviewer", now=NOW)
    return calls, resume, secret


def test_gateway_http_applies_active_controls(session, evidence, engine, managed):
    from test_gateway_run_controls import PATH, _body, _setup
    gateway, backend, headers = _setup(session, evidence)
    if hasattr(gateway.client, "standalone_http"):
        # Where delegated calls need a governed run, this test uses the standalone listener.
        gateway.client = replace(gateway.client, standalone_http=True)
    session.commit()
    with gateway._make_server("127.0.0.1", 0) as server:
        thread = _serve(server)
        try:
            def call(**extra):
                return _post(server, PATH, {**headers, **extra}, _body("hello"))
            # Active controls without an enrolled process never fail open.
            status, body = call()
            assert status == 403 and b"DOMAIN-UNBOUND" in body
            enroll(engine, managed.ingress())
            assert call()[0] == 200
            assert len(backend.calls) == 1
            managed.scope = REFUSED
            status, body = call(domain="other", actor_location="AA")
            assert status == 403 and b"DOMAIN:location" in body
            managed.scope = ClientScope(("clinica1",), {"actor_location": "AA"})
            status, body = call()
            assert status == 403 and b"DOMAIN-UNKNOWN" in body
            assert len(backend.calls) == 1
        finally:
            server.shutdown()
            thread.join(5)


def test_mcp_http_applies_active_controls_and_effective_client(session, evidence, engine, managed):
    from kognita._fleet import _run_checks
    from kognita.envelope import Envelope
    from kognita.tools import Run
    from test_mcp import _Upstream, _call, _proxy
    from test_mcp_client_argument_scope import _delegated
    did, credential = _delegated(session, evidence)
    run = Run()
    _run_checks(session, run, Envelope(principal="alice", purpose="COLLABORATION", tool="read_note",
                                       agent_name="dossier-agent", delegation_id=did), evidence)
    session.commit()
    enroll(engine, managed.ingress())
    backend = _Upstream()
    proxy = _proxy(engine, evidence, backend)
    headers = dict(agent_name="dossier-agent", agent_credential=credential, delegation_id=did,
                   run_id=run.id, principal="alice", purpose="COLLABORATION")
    with proxy._make_server("127.0.0.1", 0) as server:
        thread = _serve(server)
        try:
            assert _post(server, "/mcp", headers, _call())[0] == 200
            assert managed.seen[-1] == ("123",)
            managed.scope = REFUSED
            status, body = _post(server, "/mcp", headers, _call(arguments={"actor_location": "AA"}))
            assert status == 403 and b"DOMAIN:location" in body
            assert len(backend.calls) == 1
        finally:
            server.shutdown()
            thread.join(5)


@pytest.mark.parametrize("change, label", [
    ("facts", "DOMAIN:location"), ("missing", "DOMAIN:location"), ("typo", "DOMAIN-UNKNOWN"),
    ("resolver", "DOMAIN-UNAVAILABLE"), ("drift", "DOMAIN-UNAVAILABLE"), ("restart", "DOMAIN-UNBOUND"),
    ("revoked", "DOMAIN-IDENTITY"),
])
def test_resumed_approval_rechecks_domains(session, evidence, engine, pack, managed, change, label):
    from kognita import governance
    enroll(engine, managed.ingress())
    calls, resume, secret = _held_tool(session, evidence, pack)
    if change == "facts":
        managed.scope = REFUSED
    elif change == "missing":
        managed.scope = ClientScope(("clinical",), {})
    elif change == "typo":
        managed.scope = ClientScope(("clinica1",), {"actor_location": "AA"})
    elif change == "resolver":
        managed.scope = lambda: 1 / 0
    elif change == "drift":
        path = managed.roots["clinic"] / "policy/location.yaml"
        path.write_text(path.read_text().replace("YY", "ZZ"))
    elif change == "revoked":
        from kognita.credentials import revoke
        revoke(session, "worker", secret, evidence=evidence, actor_id="owner")
    else:
        governance._DOMAIN_INGRESS.pop(engine.dialect)
    result = resume()
    assert label in {c.check for c in result.evaluation.checks if c.result is not CheckResult.PASS}
    assert result.evaluation.outcome is not Outcome.ALLOW
    assert result.data is None and not calls


def test_resumed_approval_still_executes_once(session, evidence, engine, pack, managed):
    enroll(engine, managed.ingress())
    calls, resume, _ = _held_tool(session, evidence, pack)
    assert resume().data == "ok"
    assert len(calls) == 1


def test_enrollment_is_single_and_a_second_engine_is_not_exempt(session, tmp_path, engine, managed):
    from kognita.envelope import Envelope
    def labels(at_engine, **envelope):
        from sqlmodel import Session
        with Session(at_engine) as current:
            snapshot = load_snapshot(current)
            return [c.check for c in snapshot._domains.checks(
                Envelope("alice", "P", "read", **envelope), snapshot_time)] if snapshot._domains else None
    from kognita.models import utcnow
    snapshot_time = utcnow()
    enroll(engine, managed.ingress())
    with pytest.raises(PackError, match="already"):
        enroll(engine, managed.ingress())
    assert labels(engine) == ["DOMAIN:location"]
    assert labels(engine.execution_options(marker=1)) == ["DOMAIN:location"]
    assert labels(engine, agent_name="unregistered") == ["DOMAIN-IDENTITY"]
    if engine.url.database not in (None, "", ":memory:"):
        other = make_engine(engine.url.database)
        assert labels(other) == ["DOMAIN-UNBOUND"]
        other.dispose()
    managed.withdraw()
    session.commit()
    assert not labels(engine)


def test_every_registered_trigger_contributes(session, engine, managed):
    from kognita.envelope import Envelope
    from kognita.models import utcnow
    enroll(engine, managed.ingress(triggers={"nightly": ("clinical",), "hourly": ("clinica1",)}))
    snapshot = load_snapshot(session)
    checks = snapshot._domains.checks(Envelope("system", "P", "read", context={"system_trigger": "nightly"}), utcnow())
    assert "DOMAIN-UNKNOWN" in {c.check for c in checks}


def test_no_controls_and_no_enrollment_leave_decisions_alone(session):
    assert load_snapshot(session)._domains is None


def test_invalid_enrollment_and_scope_are_refused(session, engine, managed):
    from kognita.envelope import Envelope
    from kognita.models import utcnow
    with pytest.raises(PackError, match="resolver"):
        managed.ingress(resolve=None)
    for value in (None, lambda *_: None):
        with pytest.raises(PackError, match="Invalid domain ingress"):
            enroll(engine, value)
    enroll(engine, managed.ingress())
    managed.scope = {"domains": None, "facts": {"actor_location": "AA"}, "client_facing": True}
    checks = load_snapshot(session)._domains.checks(Envelope("alice", "P", "read"), utcnow())
    assert [c.check for c in checks] == ["DOMAIN-UNAVAILABLE"]
    from types import SimpleNamespace
    managed.scope = SimpleNamespace(domains=None, facts={"actor_location": "AA"}, client_facing=True)
    checks = load_snapshot(session)._domains.checks(Envelope("alice", "P", "read"), utcnow())
    assert [c.check for c in checks] == ["DOMAIN-UNAVAILABLE"]
