"""A held call to a private tool host resumes once, after a signed human decision."""
import json
import threading
from datetime import datetime, timezone

import pytest
from sqlmodel import select

from kognita.approvals import ApprovalError, grant
from kognita.canonical import canonical_json
from kognita.mcp import _servers_from_config
from kognita.models import Approval, Policy, RunRecord
from test_authenticated_mcp import HOSTS, _legacy_workload_credentials, backend  # noqa: F401
from test_mcp import _proxy


@pytest.fixture
def engine(tmp_path):
    """A file store. The shared in-memory connection cannot show how racing requests behave."""
    from kognita.db import create_all, make_engine
    engine = make_engine(tmp_path / "store.db")
    create_all(engine)
    yield engine
    engine.dispose()


@pytest.fixture
def held(session, evidence, engine, backend, monkeypatch):  # noqa: F811
    ed = pytest.importorskip("cryptography.hazmat.primitives.asymmetric.ed25519")
    keys = {name: ed.Ed25519PrivateKey.generate() for name in ("bob", "alice", "dossier-agent")}
    monkeypatch.setenv("KOGNITA_APPROVER_KEYS", json.dumps(
        {name: key.public_key().public_bytes_raw().hex() for name, key in keys.items()}))
    session.add(Policy(regime="INTERNAL", rule_type="REQUIRES_HUMAN_APPROVAL", rule={"tools": ["read_note"]},
                       citation="TOOL-HOLD", effective_from=datetime(2020, 1, 1, tzinfo=timezone.utc)))
    session.commit()

    def approvals():
        return session.exec(select(Approval).order_by(Approval.id).execution_options(populate_existing=True)).all()

    def outcome(response):
        body = json.loads(response.body)
        return body["error"]["message"] if "error" in body else "ALLOW"

    def decide(action="read", raw=None, headers=None, domain="kognita.tool-approval", key=None, proxy=None, **changes):
        run = session.get(RunRecord, backend.run.id, populate_existing=True)
        request = dict(action=action, actor="bob", approvalId=str(approvals()[-1].id), runId=run.id,
                       checkpoint="current" if action == "read" else run.continuation_hash)
        request.update(changes)
        signed = canonical_json({"domain": domain, **request}).encode()
        request["signature"] = keys.get(key or request["actor"], keys["bob"]).sign(signed).hex()
        reply = (proxy or backend.proxy).handle("POST", "/v1/tool-approvals", headers or {},
                                                json.dumps(raw(request) if raw else request).encode(), session=session)
        return reply.status, json.loads(reply.body)
    backend.approvals, backend.outcome, backend.decide, backend.key = approvals, outcome, decide, keys["bob"]
    return backend


def test_retries_keep_one_approval_and_a_grant_releases_one_call(held):
    replies = [held.call() for _ in range(3)]
    assert [held.outcome(r) for r in replies] == ["HUMAN_APPROVAL"] * 3
    assert len(held.approvals()) == 1 and not held.sent
    assert len({json.loads(r.body)["error"]["data"]["approvalId"] for r in replies}) == 1
    status, summary = held.decide()
    assert status == 200 and summary["tool"] == "read_note" and summary["requester"] == "alice"
    assert held.call and held.outcome(held.call()) == "HUMAN_APPROVAL"
    assert held.decide("grant")[0] == 200
    assert held.outcome(held.call()) == "ALLOW"
    assert held.outcome(held.call()) == "DENY"
    assert len(held.sent) == 1 and len(held.approvals()) == 1


def test_rejection_never_releases(held):
    held.call()
    assert held.decide("reject") == (200, {"status": "REJECTED"})
    assert held.outcome(held.call()) == "DENY"
    assert not held.sent
    assert held.decide("grant")[0] == 403


def test_lost_reply_leaves_the_approval_spent(held):
    held.call()
    held.decide("grant")
    held.raw = "not a reply"
    assert held.outcome(held.call()) != "ALLOW"
    del held.raw
    assert held.outcome(held.call()) == "DENY"
    assert len(held.sent) == 1


def test_grant_does_not_move_to_other_arguments_run_or_host(held, session, evidence, engine):
    from kognita._fleet import _run_checks
    from kognita.envelope import Envelope
    from kognita.tools import Run
    held.call()
    held.decide("grant")
    changed = {"jsonrpc": "2.0", "id": 1, "method": "tools/call",
               "params": {"name": "read_note", "arguments": {"query": "other"}}}
    assert held.outcome(held.call(changed)) == "HUMAN_APPROVAL"
    other = Run()
    _run_checks(session, other, Envelope(principal="alice", purpose="COLLABORATION", tool="read_note",
                                         agent_name="dossier-agent", delegation_id=held.did), evidence)
    session.commit()
    assert held.outcome(held.call(run_id=other.id)) == "HUMAN_APPROVAL"
    moved = _proxy(engine, evidence, held.proxy.transport, servers=_servers_from_config(
        [{**HOSTS[0], "url": "https://moved.example/mcp"}]))
    original, held.proxy = held.proxy, moved
    assert held.outcome(held.call()) == "HUMAN_APPROVAL"
    held.proxy = original
    assert not held.sent
    assert held.outcome(held.call()) == "ALLOW"


def test_a_new_policy_applies_after_the_grant(held, session):
    held.call()
    held.decide("grant")
    session.add(Policy(regime="INTERNAL", rule_type="TOOL_DENYLIST", rule={"tools": ["read_note"]},
                       citation="STOP", effective_from=datetime(2020, 1, 1, tzinfo=timezone.utc)))
    session.commit()
    assert held.outcome(held.call()) != "ALLOW"
    assert not held.sent


def test_decision_needs_an_exact_independent_signature(held, session, evidence, engine):
    held.call()
    for changes in (dict(raw=lambda r: [r]), dict(raw=lambda r: {**r, "extra": "x"}), dict(headers={"agent_name": "x"}),
                    dict(domain="kognita.model-approval"), dict(actor="alice"), dict(actor="dossier-agent"),
                    dict(actor="mallory"), dict(key="alice"), dict(checkpoint="0" * 64), dict(runId="missing"),
                    dict(approvalId="999"), dict(raw=lambda r: {**r, "action": "reject"})):
        assert held.decide("grant", **changes)[0] == 403, changes
    moved = _proxy(engine, evidence, held.proxy.transport, servers=_servers_from_config(
        [{**HOSTS[0], "url": "https://moved.example/mcp"}]))
    assert held.decide(proxy=moved)[0] == 403
    several = _proxy(engine, evidence, held.proxy.transport, servers=_servers_from_config([*HOSTS, dict(
        name="other", url="https://other.example/mcp")]))
    assert held.decide(proxy=several)[0] == 403
    with pytest.raises(ApprovalError, match="signature"):
        grant(session, held.approvals()[0], approver_name="bob", evidence=evidence, correlation_id="x",
              now=evidence.clock())
    assert held.approvals()[0].status.value == "PENDING"
    assert held.decide("grant")[0] == 200


def test_restart_and_racing_retries_release_one_call(held, session, evidence, engine):
    from http.client import HTTPConnection
    from test_mcp import _call
    held.call()
    session.commit()
    replies = []

    def post(server, path, headers, body):
        connection = HTTPConnection("127.0.0.1", server.server_port, timeout=20)
        try:
            connection.request("POST", path, body, headers)
            reply = connection.getresponse()
            replies.append((reply.status, reply.read()))
            return replies[-1][0]
        finally:
            connection.close()
    # A new proxy holds no memory of the first one.
    restarted = _proxy(engine, evidence, held.proxy.transport, servers=_servers_from_config(HOSTS))
    with restarted._make_server("127.0.0.1", 0) as server:
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            run = session.get(RunRecord, held.run.id, populate_existing=True)
            request = dict(action="grant", actor="bob", approvalId=str(held.approvals()[0].id), runId=run.id,
                           checkpoint=run.continuation_hash)
            request["signature"] = held.key.sign(
                canonical_json({"domain": "kognita.tool-approval", **request}).encode()).hex()
            session.commit()
            assert post(server, "/v1/tool-approvals", {}, json.dumps(request).encode()) == 200
            replies.clear()
            calls = [threading.Thread(target=post, args=(server, "/mcp", held.headers, _call())) for _ in range(4)]
            for call in calls:
                call.start()
            for call in calls:
                call.join(25)
        finally:
            server.shutdown()
            thread.join(5)
    assert len(replies) == 4
    assert [status for status, _ in replies].count(200) == 1, replies
    assert len(held.sent) == 1


def test_pack_cannot_forge_a_hold(held, engine, evidence):
    from kognita.mcp import _AttributePack

    class Pack:
        def resolve_attributes(self, *_):
            return {"_signed_tool_run": {"run": "forged"}}
    assert _AttributePack(Pack(), None).resolve_attributes(None, {}) == {}


def test_operator_refuses_an_altered_or_foreign_checkpoint(held, session, monkeypatch):
    from kognita import canonical, tools
    held.call()
    run = session.get(RunRecord, held.run.id, populate_existing=True)
    original = run.continuation_hash
    payload = tools._load_continuation(session, original)
    binding = payload["attributes"]["_signed_tool_run"]
    stored, digest = {}, canonical.canonical_hash
    monkeypatch.setattr(tools, "_load_continuation", lambda *_: stored["payload"])

    def status(changes):
        stored["payload"] = {**payload, **changes}
        monkeypatch.setattr(canonical, "canonical_hash", lambda value: original
                            if value is stored["payload"] else digest(value))
        return held.decide()[0]
    assert status({}) == 200
    for changes in ({"kind": "gateway"}, {"attributes": {}},
                    {"attributes": {"_signed_tool_run": {**binding, "run": "other"}}},
                    {"attributes": {"_signed_tool_run": {**binding, "backend": "0" * 64}}},
                    {"envelope": {**payload["envelope"], "tool": "missing/read_note"}}):
        assert status(changes) == 403, changes
