"""Use real delegation, real credentials and the optional sibling checkout."""
import json

import pytest

from kognita.mcp import _servers_from_config
from kognita.registry import approve_deployment, get
from test_mcp import _call, _proxy
from test_mcp_client_argument_scope import _delegated

pytest.importorskip("kognos")
from kognos.writeback import set_open


@pytest.fixture(autouse=True)
def _legacy_workload_credentials():
    """No implicit credentials."""


def test_connected_mount(session, evidence, engine, tmp_path):
    did, credential = _delegated(session, evidence)
    agent = get(session, "dossier-agent")
    agent.tool_allowlist = {**agent.tool_allowlist, **{
        name: dict(agent.tool_allowlist["read_note"])
        for name in ("whoami", "get_context_pack", "get_passage", "propose")}}
    approve_deployment(session, agent.name, deployment=agent.tool_allowlist["_deployment"],
                       evidence=evidence, actor_id=agent.owner_exec)
    headers = dict(agent_name=agent.name, agent_credential=credential, delegation_id=did)
    root = tmp_path / "vault"
    root.mkdir()
    db = tmp_path / "index.sqlite"
    mount = dict(disclose_governance=True, vault=str(root), index=str(db), grants=[
        dict(agent=agent.name, principal="alice", purpose="COLLABORATION", delegation_id=did,
             collections=["policies"], zones=["advisory"], max_classification="internal")])
    servers = _servers_from_config([{"name": "brain", "kognos": mount}])
    proxy = _proxy(engine, evidence, None, servers=servers)

    def call(name, args, **override):
        return proxy.handle("POST", "/mcp", {**headers, **override},
                            _call(name, args), session=session)

    assert call("whoami", {}, agent_credential="fake").status == 403
    assert call("get_context_pack", {"purpose": "OTHER"}).status == 403
    assert call("propose", {"kind": "relationship", "payload": {"verifier": "fake"}}).status == 403
    assert not db.exists()
    response = call("whoami", {})
    assert response.status == 200, response.body
    body = json.loads(response.body)
    refs = body["result"]["_meta"]["governance"]
    assert refs["decisionId"] == str(response.evaluation.decision_id)
    assert refs["evidenceId"].isdigit() and refs["citations"]
    assert refs["outcome"] == "ALLOW"
    caller = json.loads(body["result"]["content"][0]["text"])
    assert caller == dict(caller_id="dossier-agent", purpose="COLLABORATION",
                          collections=["policies"], zones=["advisory"], max_classification="internal",
                          allow_drafts=False, propose_locked=True)
    assert call("get_context_pack", {"purpose": "COLLABORATION", "query": "test"}).status == 200
    for ref, collection, zone in [("visible", "policies", "advisory"),
                                  ("foreign", "other", "advisory"), ("private", "policies", "other")]:
        (root / f"{ref}.md").write_text(
            f"---\ntitle: Example\ncollection: {collection}\nzones: [{zone}]\n"
            f"classification: internal\napproval_status: approved\n---\n{ref} passage\n")
    assert b"visible passage" in call("get_passage", {"ref": "visible"}).body
    for ref in ("foreign", "private"):
        denied = call("get_passage", {"ref": ref})
        assert denied.status != 200 and b"passage" not in denied.body
    # Delivery adds a second decision when the returned passage needs a run.
    from kognita.models import EvidenceEvent
    from kognita.vocabulary import EventType
    from sqlmodel import select
    with (root / "visible.md").open("a") as stream:
        stream.write("Contact alice@example.org for details.\n")
    withheld = call("get_passage", {"ref": "visible"})
    assert withheld.status == 403 and b"alice@example.org" not in withheld.body
    data = json.loads(withheld.body)["error"]["data"]
    decisions = session.exec(select(EvidenceEvent).where(
        EvidenceEvent.correlation_id == data["request_id"],
        EvidenceEvent.event_type == EventType.POLICY_DECISION
    ).order_by(EvidenceEvent.sequence)).all()
    assert len(decisions) == 2 and decisions[-1].payload["withheld"]
    assert data["evidenceId"] == str(decisions[-1].id)
    set_open(root, True)
    assert call("whoami", {}).status == 502


def test_kontexa_over_http(session, evidence, engine, tmp_path):
    from kognita._fleet import _run_checks
    from kognita.envelope import Envelope
    from kognita.tools import Run

    did, credential = _delegated(session, evidence)
    agent = get(session, "dossier-agent")
    agent.tool_allowlist = {**agent.tool_allowlist, "whoami": dict(agent.tool_allowlist["read_note"])}
    approve_deployment(session, agent.name, deployment=agent.tool_allowlist["_deployment"],
                       evidence=evidence, actor_id=agent.owner_exec)
    run = Run()
    _run_checks(session, run, Envelope(principal="alice", purpose="COLLABORATION",
        tool="whoami", agent_name=agent.name, delegation_id=did), evidence)
    session.commit()
    root = tmp_path / "vault"
    root.mkdir()
    mount = dict(disclose_governance=True, vault=str(root), index=str(tmp_path / "index.sqlite"), grants=[
        dict(agent="dossier-agent", principal="alice", purpose="COLLABORATION", delegation_id=did,
             collections=["policies"], zones=["advisory"], max_classification="internal")])
    servers = _servers_from_config([{"name": "brain", "kognos": mount}])
    proxy = _proxy(engine, evidence, None, servers=servers)
    data = _client_call(proxy, did, run, credential, "whoami", {})
    assert data["status"] == "executed" and data["outcome"] == "ALLOW"
    assert data["decisionId"] and data["evidenceId"] and data["citations"]


def _client_call(proxy, did, run, credential, name, args):
    import subprocess
    import threading
    from pathlib import Path
    checkout = Path(__file__).resolve().parents[2] / "kontexa"
    if not checkout.is_dir():
        pytest.skip("Requires sibling Kontexa checkout")
    with proxy._make_server("127.0.0.1", 0) as http:
        thread = threading.Thread(target=http.serve_forever, daemon=True)
        thread.start()
        try:
            result = subprocess.run(["node", "--input-type=module", "-e", """
import { GovernedToolDispatcher, KognosClient } from './src/index.js';
import { readFileSync } from 'node:fs';
const {port, delegationId, context, name, args} = JSON.parse(readFileSync(0, 'utf8'));
const host = '127.0.0.1:' + port;
const url = 'http://' + host;
const dispatcher = new GovernedToolDispatcher({proxyUrl: url});
const client = new KognosClient({dispatcher, proxyUrl: url + '/mcp', delegationId, allowWrites: true,
    profile: {workspaceRoot: process.cwd(), allowedHosts: [host], allowedSchemes: ['http:'], allowPrivateNetwork: true}});
client.register();
const outcome = await client.call(name, args, context).catch(error => {
  if (!error.outcome) throw error;
  return {status: 'blocked', outcome: error.outcome};
});
console.log(JSON.stringify(outcome));
"""], cwd=checkout, text=True, capture_output=True, timeout=20,
                input=json.dumps(dict(name=name, args=args, port=http.server_port, delegationId=did, context=dict(
                    agentId="dossier-agent", principalId="alice", purpose="COLLABORATION",
                    runId=run.id, workloadToken=credential))))
            assert result.returncode == 0, result.stderr
            assert credential not in result.stdout
            return json.loads(result.stdout)
        finally:
            http.shutdown()
            thread.join()


def test_signed_write(session, evidence, engine, tmp_path, runtime=False, outage=False, level=3, race=False, uncertain=False, parallel=False):
    from datetime import timedelta
    from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
    from sqlmodel import select
    from conftest import NOW
    from kognita import autonomy
    from kognita._fleet import _run_checks
    from kognita_kognos import signed_content
    from kognita.authority import grant_to, delegate, Delegation
    from kognita.envelope import Envelope
    from kognita.tools import Run
    from kognita.approvals import grant, approval_challenge, ApprovalError
    from kognita.models import Approval
    from kognos.server import DirectServer, ServerConfig

    _, credential = _delegated(session, evidence)
    agent = get(session, "dossier-agent")
    agent.tool_allowlist = {**agent.tool_allowlist, "propose": dict(verb="draft", required_level=level,
        permissions=["draft"], system="fixture", client_data=True),
        "get_context_pack": dict(agent.tool_allowlist["read_note"])}
    if parallel:
        agent.tool_allowlist["whoami"] = dict(agent.tool_allowlist["read_note"])
    agent.tool_allowlist = {**agent.tool_allowlist, "apply_proposal": dict(agent.tool_allowlist["propose"])}
    approve_deployment(session, agent.name, deployment=agent.tool_allowlist["_deployment"],
                       evidence=evidence, actor_id=agent.owner_exec)
    autonomy._change(session, agent, 3, evidence, agent.owner_exec, "AUTONOMY_PROMOTED",
                     {"validator": "fixture-validator", "metrics": []})
    from test_usecases import _tier2, approve_rating, activate
    from kognita.usecases import revise
    from fixtures.evaluation import evaluation_thresholds, satisfy_evaluation
    spec = _tier2(usecase_id="COLLABORATION", approved_models=(), evaluation_thresholds=evaluation_thresholds())
    revise(session, spec, evidence=evidence, actor_id="Jane Smith", at=NOW)
    approve_rating(session, spec.usecase_id, spec.control_function, evidence=evidence, at=NOW)
    activate(session, spec.usecase_id, evidence=evidence, actor_id=spec.control_function, at=NOW, status="live")
    satisfy_evaluation(session, evidence, agent)
    from kognita.review import define_risk_criteria
    define_risk_criteria(session, spec.usecase_id, product_complexity_at="high",
        vulnerability_indicators=("bereavement",), profile_deviation_is_high_risk=True,
        minimum_classifier_confidence=0.8, timing="after delivery",
        evidence=evidence, actor_id="reviewer", now=NOW)
    scope = {"client": ["123"]}
    grant_to("alice", "draft", timedelta(hours=2), scope, session=session, evidence=evidence,
             actor_id="admin", now=NOW)
    did = delegate(session, Delegation(human="alice", agent=agent.name, purpose="COLLABORATION",
        client="123", allowed_actions=["draft", "read"], allowed_data=scope, valid_from=NOW,
        valid_until=NOW + timedelta(hours=1), jurisdiction="SG", task_ref="meeting"),
        evidence=evidence, actor_id="alice", now=NOW)
    run = Run()
    env = Envelope(principal="alice", purpose="COLLABORATION", tool="propose",
                   agent_name=agent.name, delegation_id=did)
    _run_checks(session, run, env, evidence)
    root = tmp_path / "vault"
    root.mkdir()
    key = Ed25519PrivateKey.generate()
    write = dict(client_id="123", verifier="bob", public_key=key.public_key().public_bytes_raw().hex(),
                 collection="relationships", zone="advisory", classification="confidential")
    mount = dict(disclose_governance=True, vault=str(root), index=str(tmp_path / "index.sqlite"), grants=[
        dict(agent=agent.name, principal="alice", purpose="COLLABORATION", delegation_id=did,
             collections=["relationships"], zones=["advisory"], max_classification="confidential", write=write)])
    from kognita.exceptions import ConfigError
    write["verifier"] = "Alice"
    with pytest.raises(ConfigError):
        _servers_from_config([{"name": "brain", "kognos": mount}])
    write["verifier"] = "ａlice"
    with pytest.raises(ConfigError):
        _servers_from_config([{"name": "brain", "kognos": mount}])
    write["verifier"] = "bob"
    conflict = {**mount["grants"][0], "delegation_id": "other", "write": {**write, "client_id": "456"}}
    with pytest.raises(ConfigError):
        _servers_from_config([{"name": "brain", "kognos": {**mount, "grants": [*mount["grants"], conflict]}}])
    servers = _servers_from_config([{"name": "brain", "kognos": mount}])
    proxy = _proxy(engine, evidence, None, servers=servers)
    p = dict(client_id="123", title="Meeting", text="Discuss juniper on Thursday",
             expires_at="2099-01-01T00:00:00+00:00")
    args = dict(kind="relationship", payload=p)
    from dataclasses import replace
    signature = key.sign(signed_content(replace(env, arguments=args), root, write)).hex()
    from kognita_kognos import verified
    for bad in ("bad\x1b", "bad\0", "#" + "X" * 5000):
        invalid = replace(env, arguments={"kind": "relationship", "payload": {**p, "text": bad}})
        invalid.arguments["payload"]["signature"] = key.sign(signed_content(invalid, root, write)).hex()
        assert not verified(invalid, root, write)

    signed = replace(env, arguments={"kind": "relationship", "payload": {**p, "signature": signature}})
    assert verified(signed, root, write)
    assert not verified(replace(signed, delegation_id="other"), root, write)
    expired = replace(env, arguments={"kind": "relationship", "payload":
        {**p, "expires_at": "2001-01-01T00:00:00Z"}})
    expired.arguments["payload"]["signature"] = key.sign(signed_content(expired, root, write)).hex()
    assert not verified(expired, root, write)
    session.commit()

    def call():
        return _client_call(proxy, did, run, credential, "propose", args)

    if level != 3:
        p["signature"] = signature
        refused = proxy.handle("POST", "/mcp", dict(agent_name=agent.name, agent_credential=credential,
            delegation_id=did, run_id=run.id), _call("propose", args))
        assert refused.status == 403 and b"KOGNOS-WRITE" in refused.body
        from kognita.memory import Standard, propose_standard
        from kognita.models import EvidenceEvent

        def propose(content="Keep notes short", name="practice", refs=("policy",)):
            propose_standard(session, Standard(name, "1", NOW, None, refs, content, usecase_id="COLLABORATION"),
                evidence=evidence, correlation_id="standards", proposer_id="reviewer",
                agent_name=agent.name, usecase_id="COLLABORATION", now=NOW)
        text = p["text"]
        for copied in (text.upper(), p["title"], "Ｄiscuss juniper on Thursday", f"\u201c{text}.\u201d",
                       "Discuss, juniper; on (Thursday)!", "Díscuss juniper — on Thursday", f"Note: {text}",
                       f"{p['title']} {text}", p["title"] + text, f"{text} and follow up", "*Meeting*",
                       "About client 123", "Ask 1-2-3 first"):
            with pytest.raises(ValueError, match="MEMORY_CLIENT_CONTENT"):
                propose(copied)
        for name, refs in (("123", ("policy",)), ("client-123", ("policy",)), ("practice", ("note:123",)),
                           ("discuss-juniper-on-thursday", ("policy",))):
            with pytest.raises(ValueError, match="MEMORY_CLIENT_CONTENT"):
                propose(name=name, refs=refs)
        # An everyday title is not a client's when it names a standard or a source.
        propose(name="Meeting", refs=("meeting", "Meeting:2"))
        propose("Send an agenda before every meeting", name="agenda")
        records = [row.payload["attributes"]["_signed_relationship"] for row in session.exec(select(EvidenceEvent))
                   if "_signed_relationship" in (row.payload.get("attributes") or {})]
        assert records and text not in str(records) and "juniper" not in str(records)
        assert not list(root.rglob("*.md"))
        return
    assert call()["outcome"] == "DENY"
    p["signature"] = "00" * 64
    assert call()["outcome"] == "DENY"
    p["signature"] = signature
    p["text"] += " altered"
    assert call()["outcome"] == "DENY"
    p["text"] = p["text"].removesuffix(" altered")
    if race:
        from concurrent.futures import ThreadPoolExecutor
        headers = dict(agent_name=agent.name, agent_credential=credential, delegation_id=did, run_id=run.id)
        def submit(_):
            response = proxy.handle("POST", "/mcp", headers, _call("propose", args))
            return json.loads(response.body)["error"]["data"]["approvalId"]
        with ThreadPoolExecutor(2) as pool:
            first, second = pool.map(submit, range(2))
        assert first == second
        assert session.exec(select(Approval)).one().id == int(first)
        p["text"] += " updated"
        p["signature"] = key.sign(signed_content(replace(env, arguments=args), root, write)).hex()
        assert submit(None) != first
        return
    held = call()
    assert held["status"] == "suspended" and held["outcome"] == "HUMAN_APPROVAL"
    if outage:
        retry = call()["checkpoint"]
        assert retry["approvalId"] == held["checkpoint"]["approvalId"]
        assert retry["decisionId"] == held["checkpoint"]["decisionId"]
    assert held["checkpoint"]["approvalId"] and held["checkpoint"]["expiresAt"]
    assert not list(root.rglob("*.md"))
    approval = session.exec(select(Approval)).one()
    for alias in ("alice", "Alice", "ａlice", "dossier-agent", "bob"):
        with pytest.raises(ApprovalError):
            grant(session, approval, approver_name=alias, evidence=evidence,
                  correlation_id="unsigned", now=NOW)
    from unittest.mock import patch
    for alias in ("Alice", "ａlice", "DOSSIER-AGENT"):
        with patch.dict("os.environ", KOGNITA_APPROVER_KEYS=json.dumps({alias: write["public_key"]})):
            with pytest.raises(ApprovalError):
                grant(session, approval, approver_name=alias, evidence=evidence,
                      signature=key.sign(approval_challenge(approval, alias)).hex(),
                      correlation_id="signed-alias", now=NOW)
    enrollment = json.dumps({"bob": write["public_key"]})
    with patch.dict("os.environ", KOGNITA_APPROVER_KEYS=enrollment):
        with pytest.raises(ApprovalError):
            grant(session, approval, approver_name="bob", evidence=evidence,
                  signature="00" * 64, correlation_id="bad-proof", now=NOW)
        grant(session, approval, approver_name="bob", evidence=evidence,
              signature=key.sign(approval_challenge(approval, "bob")).hex(),
              correlation_id="independent-review", now=NOW)
    session.commit()
    result = call()
    assert result["status"] == "executed", result
    assert not list(root.rglob("*.md"))
    proposal = json.loads(result["result"]["result"]["content"][0]["text"])
    application = {**args, "proposal_id": proposal["proposal_id"]}
    def apply():
        return _client_call(proxy, did, run, credential, "apply_proposal", application)
    def approve_application():
        assert not list(root.rglob("*.md"))
        approval = session.exec(select(Approval).order_by(Approval.id.desc())).first()
        with patch.dict("os.environ", KOGNITA_APPROVER_KEYS=enrollment):
            grant(session, approval, approver_name="bob", evidence=evidence,
                  signature=key.sign(approval_challenge(approval, "bob")).hex(),
                  correlation_id="independent-application", now=NOW)
        session.commit()
    if runtime:
        _runtime_resume(proxy, did, run, credential, application, approve_application, NOW, root)
    else:
        assert apply()["outcome"] == "HUMAN_APPROVAL"
        approve_application()
        if parallel:
            import threading
            import urllib.request
            from concurrent.futures import ThreadPoolExecutor
            from kognita.models import EvidenceEvent, _PendingAction
            barrier = threading.Barrier(5)
            with proxy._make_server("127.0.0.1", 0) as server:
                thread = threading.Thread(target=server.serve_forever, daemon=True)
                thread.start()
                def invoke(name):
                    request = urllib.request.Request(f"http://127.0.0.1:{server.server_port}/mcp",
                        _call(name, application if name == "apply_proposal" else {}),
                        headers=dict(agent_name="dossier-agent", agent_credential=credential,
                                     delegation_id=did, run_id=run.id))
                    barrier.wait(timeout=10)
                    with urllib.request.urlopen(request, timeout=25) as reply:
                        return json.load(reply)
                try:
                    with ThreadPoolExecutor(5) as pool:
                        replies = list(pool.map(invoke, ["apply_proposal"] + ["whoami"] * 4))
                    assert all("result" in reply for reply in replies)
                finally:
                    server.shutdown()
                    thread.join(5)
            from kognita.evidence import verify_chain
            assert verify_chain(session) > 0
            events = session.exec(select(EvidenceEvent)).all()
            ids = [e.correlation_id for e in events if e.payload.get("action") == "_action_pending"
                   and e.payload.get("name") == "apply_proposal"]
            assert len(ids) == 1
            assert [e.payload.get("outcome") for e in events if e.correlation_id == ids[0]
                    and e.payload.get("tool") == "apply_proposal" and e.payload.get("citation") == "S6C-IN-FLIGHT"] == ["completed"]
            assert [e.payload["_settlement"] for e in events if e.correlation_id == ids[0]
                    and e.payload.get("action") == "_action_finished"] == ["completed"]
            assert not session.exec(select(_PendingAction)).all()
            session.commit()
            assert apply()["outcome"] == "DENY"
            assert len(list(root.rglob("*.md"))) == 1
            return
        if uncertain:
            from kognita import mcp
            original = mcp._begin_mounted_write
            def lost(*args):
                original(*args)
                raise OSError("lost acknowledgement")
            with patch.object(mcp, "_begin_mounted_write", lost):
                response = proxy.handle("POST", "/mcp", dict(agent_name=agent.name, agent_credential=credential,
                    delegation_id=did, run_id=run.id), _call("apply_proposal", application))
                assert response.status == 502 and b"writeNotStarted" not in response.body
            assert apply()["outcome"] == "DENY"
            return
        if outage:
            from kognita import _actions, mcp
            def direct():
                return proxy.handle("POST", "/mcp", dict(agent_name=agent.name, agent_credential=credential,
                    delegation_id=did, run_id=run.id), _call("apply_proposal", application))
            bounded = _actions._bounded
            def deadline(fn, **kwargs):
                return bounded(fn, **{**kwargs, "seconds": 0})
            with patch.object(_actions, "_bounded", deadline):
                failed = direct()
                assert failed.status == 502 and json.loads(failed.body)["error"]["data"]["writeNotStarted"]
            assert not list(root.rglob("*.md"))
            assert apply()["outcome"] == "HUMAN_APPROVAL"
            approve_application()
            with patch.object(mcp, "_begin_mounted_write", side_effect=PermissionError) as gate:
                failed = direct()
                gate.assert_called_once()
                assert failed.status == 502 and json.loads(failed.body)["error"]["data"]["writeNotStarted"]
            assert not list(root.rglob("*.md"))
            assert apply()["outcome"] == "HUMAN_APPROVAL"
            approve_application()
            set_open(root, True)
            try:
                denied = proxy.handle("POST", "/mcp", dict(agent_name=agent.name, agent_credential=credential,
                    delegation_id=did, run_id=run.id), _call("apply_proposal", application))
                assert denied.status == 502 and json.loads(denied.body)["error"]["data"]["writeNotStarted"]
                assert not list(root.rglob("*.md"))
            finally:
                set_open(root, False)
            assert apply()["outcome"] == "HUMAN_APPROVAL"
            approve_application()
        assert apply()["status"] == "executed"
    assert len(list(root.rglob("*.md"))) == 1
    found = _client_call(proxy, did, run, credential, "get_context_pack",
                         {"query": "juniper", "purpose": "COLLABORATION"})
    assert "juniper" in json.dumps(found), found
    # A separate live client is allowed the same collection in a read-only
    # deployment. Its search cannot rank or return the first client's note.
    other_scope = {"client": ["456"]}
    grant_to("alice", "read", timedelta(hours=2), other_scope, session=session, evidence=evidence,
             actor_id="admin", now=NOW)
    other = delegate(session, Delegation(human="alice", agent=agent.name, purpose="COLLABORATION",
        client="456", allowed_actions=["read"], allowed_data=other_scope, valid_from=NOW,
        valid_until=NOW + timedelta(hours=1), jurisdiction="SG", task_ref="second"),
        evidence=evidence, actor_id="alice", now=NOW)
    second = Run()
    _run_checks(session, second, replace(env, delegation_id=other, tool="get_context_pack"), evidence)
    session.commit()
    reader = {k: v for k, v in mount["grants"][0].items() if k != "write"}
    reader["delegation_id"] = other
    read_config = {**mount, "grants": [reader]}
    other_proxy = _proxy(engine, evidence, None, servers=_servers_from_config([
        {"name": "brain", "kognos": read_config}]))
    hidden = _client_call(other_proxy, other, second, credential, "get_context_pack",
                          {"query": "juniper", "purpose": "COLLABORATION"})
    assert hidden["status"] == "executed" and "juniper" not in json.dumps(hidden)
    if outage:
        from kognita.memory import Standard, propose_standard
        from kognita.models import Continuation
        def promote(content):
            standard = Standard("practice", "1", NOW, None, ("policy",), content, usecase_id="COLLABORATION")
            propose_standard(session, standard, evidence=evidence, correlation_id="standards",
                proposer_id="reviewer", agent_name=agent.name, usecase_id="COLLABORATION", now=NOW)
        for content in (p["title"], "Always " + p["text"].upper(), "Client 123"):
            with pytest.raises(ValueError, match="MEMORY_CLIENT_CONTENT"):
                promote(content)
        promote("Check all calculations twice")
        row = session.exec(select(Continuation)).first()
        row.payload = {}
        session.flush()
        with pytest.raises(ValueError, match="MEMORY_STANDARD"):
            promote("Record material assumptions")
    with pytest.raises(PermissionError):
        DirectServer(ServerConfig(root, tmp_path / "direct.sqlite", {}))


def test_read_intervention_stops_before_dispatch(tmp_path, monkeypatch):
    from threading import Event
    from types import SimpleNamespace
    from kognita_kognos import Mount
    from kognos.index import SqliteIndex

    root = tmp_path / "vault"
    root.mkdir()
    grant = dict(agent="helper", principal="alice", purpose="research", delegation_id="grant",
                 collections=["policies"], zones=["advisory"], max_classification="internal")
    mount = Mount(dict(disclose_governance=True, vault=str(root),
                       index=str(tmp_path / "db"), grants=[grant]))
    env = SimpleNamespace(agent_name="helper", principal="alice", purpose="research",
                          delegation_id="grant", arguments={})
    stop = Event()
    sync = SqliteIndex.sync_vault

    def revoke(index, vault):
        result = sync(index, vault)
        stop.set()
        return result

    monkeypatch.setattr(SqliteIndex, "sync_vault", revoke)
    with pytest.raises(InterruptedError):
        mount.call(env, "whoami", read_stop=stop)
    monkeypatch.setattr(SqliteIndex, "sync_vault", sync)
    from contextlib import contextmanager
    from kognos import service, writeback
    lock = writeback.direct_lock
    dispatch = service.dispatch_mcp_tool
    held = []

    @contextmanager
    def observe_lock(path):
        with lock(path):
            held.append(path)
            try:
                yield
            finally:
                held.pop()

    def observe_dispatch(brain, *args):
        assert held == [root]
        assert brain.index.conn.in_transaction
        return dispatch(brain, *args)

    monkeypatch.setattr(writeback, "direct_lock", observe_lock)
    monkeypatch.setattr(service, "dispatch_mcp_tool", observe_dispatch)
    assert mount.call(env, "whoami")["content"]


def test_runtime_resume(session, evidence, engine, tmp_path):
    test_signed_write(session, evidence, engine, tmp_path, runtime=True)


def _runtime_resume(proxy, did, run, credential, args, approve, now, root):
    """Only the model is scripted. Both calls go through the real MCP listener."""
    import subprocess
    import threading
    from pathlib import Path
    checkout = Path(__file__).resolve().parents[2] / "kontexa"
    if not checkout.is_dir():
        pytest.skip("Requires sibling Kontexa checkout")
    with proxy._make_server("127.0.0.1", 0) as http:
        thread = threading.Thread(target=http.serve_forever, daemon=True)
        thread.start()
        try:
            with subprocess.Popen(["node", "--input-type=module", "-e", """
import { GovernedRuntime, GovernedToolDispatcher, KognitaGatewayClient,
  registerKognosTools, InMemoryCheckpointStore } from './src/index.js';
import {createInterface} from 'node:readline';
const lines = createInterface({input: process.stdin})[Symbol.asyncIterator]();
const {port, delegationId, context, args, clock} = JSON.parse((await lines.next()).value);
Date.now = () => clock;
const host = '127.0.0.1:' + port;
const url = 'http://' + host;
const dispatcher = new GovernedToolDispatcher({proxyUrl: url});
const tools = registerKognosTools(dispatcher, {proxyUrl: url + '/mcp', delegationId, allowWrites: true,
  profile: {workspaceRoot: process.cwd(), allowedHosts: [host], allowedSchemes: ['http:'], allowPrivateNetwork: true}});
const gateway = new KognitaGatewayClient({gatewayUrl: url, delegationId});
gateway.complete = async ({messages}) => {
  const message = messages.length ? {role:'assistant', content:'done'} : {role:'assistant',
    tool_calls:[{id:'write',function:{name:'apply_proposal',arguments:JSON.stringify(args)}}]};
  return {governance:{decisionId:'fixture',evidenceId:'fixture',citations:['fixture']},choices:[{message}]};
};
const store = new InMemoryCheckpointStore();
const runtime = new GovernedRuntime({manifest:{agentId:context.agentId,useCase:context.purpose,
  authorityLevel:'Act with approval',stepCap:3},dispatcher,gateway,checkpointStore:store});
const held = await runtime.run({model:'fixture',messages:[],tools,...context});
const id = held.checkpoint.checkpointId;
console.log(held.status);
await lines.next();
import assert from 'node:assert/strict';
for (const workloadToken of ['wrong-credential', context.workloadToken]) {
  await assert.rejects(runtime.resumeFromCheckpoint(id, 'retry', {workloadToken}), /did not start/);
  console.log((await store.get(id)).status);
  await lines.next();
}
const again = await runtime.resumeFromCheckpoint(id, 'retry', {workloadToken:context.workloadToken});
assert.notEqual((await store.get(again.checkpoint.checkpointId)).approvalId, (await store.get(id)).approvalId);
console.log(again.status);
await lines.next();
const next = again.checkpoint.checkpointId;
const result = await runtime.resumeFromCheckpoint(next, 'retry', {workloadToken:context.workloadToken});
console.log(result.status, (await store.get(next)).status);
"""], cwd=checkout, text=True, stdin=subprocess.PIPE, stdout=subprocess.PIPE) as proc:
                deadline = threading.Timer(45, proc.kill)
                deadline.start()
                try:
                    proc.stdin.write(json.dumps(dict(port=http.server_port, delegationId=did, args=args,
                        clock=int(now.timestamp()*1000), context=dict(agentId="dossier-agent", principalId="alice",
                        purpose="COLLABORATION", runId=run.id, workloadToken=credential))) + "\n")
                    proc.stdin.flush()
                    assert proc.stdout.readline().strip() == "suspended"
                    approve()
                    def retry():
                        proc.stdin.write("retry\n")
                        proc.stdin.flush()
                        return proc.stdout.readline().strip()
                    assert retry() in ("pending", "approved")
                    set_open(root, True)
                    try:
                        assert retry() in ("pending", "approved")
                        assert not list(root.rglob("*.md"))
                    finally:
                        set_open(root, False)
                    assert retry() == "suspended"
                    approve()
                    out, _ = proc.communicate("retry\n", timeout=25)
                    assert proc.returncode == 0 and out.strip() == "finished resumed"
                finally:
                    deadline.cancel()
                    if proc.poll() is None:
                        proc.kill()
        finally:
            http.shutdown()
            thread.join(5)


def test_proven_precommit_failure_requires_new_approval(session, evidence, engine, tmp_path):
    test_signed_write(session, evidence, engine, tmp_path, outage=True)


def test_write_requires_level_three(session, evidence, engine, tmp_path):
    test_signed_write(session, evidence, engine, tmp_path, level=2)

def test_pending_race(tmp_path):
    from conftest import NOW
    from kognita.db import make_engine, create_all
    from kognita.evidence import EvidenceWriter
    from sqlmodel import Session
    engine = make_engine(tmp_path / "race.sqlite")
    create_all(engine)
    with Session(engine) as session:
        test_signed_write(session, EvidenceWriter(engine, clock=lambda: NOW), engine, tmp_path, race=True)
    engine.dispose()


def test_uncertain_commit_stays_spent(session, evidence, engine, tmp_path):
    test_signed_write(session, evidence, engine, tmp_path, uncertain=True)


def test_parallel_http_write(tmp_path):
    from conftest import NOW
    from kognita.db import make_engine, create_all
    from kognita.evidence import EvidenceWriter
    from sqlmodel import Session
    engine = make_engine(tmp_path / "race.sqlite")
    create_all(engine)
    with Session(engine) as session:
        test_signed_write(session, EvidenceWriter(engine, clock=lambda: NOW), engine, tmp_path, parallel=True)
    engine.dispose()
