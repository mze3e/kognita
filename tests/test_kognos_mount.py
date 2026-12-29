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
const client = new KognosClient({dispatcher, proxyUrl: url + '/mcp', delegationId,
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


def test_signed_write(session, evidence, engine, tmp_path):
    from datetime import timedelta
    from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
    from sqlmodel import select
    from conftest import NOW
    from kognita import autonomy
    from kognita._fleet import _run_checks
    from kognita._kognos import signed_content
    from kognita.authority import grant_to, delegate, Delegation
    from kognita.envelope import Envelope
    from kognita.tools import Run
    from kognita.approvals import grant
    from kognita.models import Approval
    from kognos.server import DirectServer, ServerConfig

    _, credential = _delegated(session, evidence)
    agent = get(session, "dossier-agent")
    agent.tool_allowlist = {**agent.tool_allowlist, "propose": dict(verb="draft", required_level=3,
        permissions=["draft"], system="fixture", client_data=True),
        "get_context_pack": dict(agent.tool_allowlist["read_note"])}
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
    write["verifier"] = "bob"
    servers = _servers_from_config([{"name": "brain", "kognos": mount}])
    proxy = _proxy(engine, evidence, None, servers=servers)
    p = dict(client_id="123", title="Meeting", text="Discuss juniper on Thursday",
             expires_at="2099-01-01T00:00:00+00:00")
    args = dict(kind="relationship", payload=p)
    from dataclasses import replace
    signature = key.sign(signed_content(replace(env, arguments=args), root, write)).hex()

    session.commit()

    def call():
        return _client_call(proxy, did, run, credential, "propose", args)

    assert call()["outcome"] == "DENY"
    p["signature"] = "00" * 64
    assert call()["outcome"] == "DENY"
    p["signature"] = signature
    p["text"] += " altered"
    assert call()["outcome"] == "DENY"
    p["text"] = p["text"].removesuffix(" altered")
    held = call()
    assert held["status"] == "suspended" and held["outcome"] == "HUMAN_APPROVAL"
    assert held["checkpoint"]["approvalId"] and held["checkpoint"]["expiresAt"]
    assert not list(root.rglob("*.md"))
    approval = session.exec(select(Approval)).one()
    grant(session, approval, approver_name="bob", evidence=evidence,
          correlation_id="independent-review", now=NOW)
    session.commit()
    result = call()
    assert result["status"] == "executed", result
    assert not list(root.rglob("*.md"))
    proposal = json.loads(result["result"]["result"]["content"][0]["text"])
    application = {**args, "proposal_id": proposal["proposal_id"]}
    def apply():
        return _client_call(proxy, did, run, credential, "apply_proposal", application)
    assert apply()["outcome"] == "HUMAN_APPROVAL"
    assert not list(root.rglob("*.md"))
    approval = session.exec(select(Approval).order_by(Approval.id.desc())).first()
    grant(session, approval, approver_name="bob", evidence=evidence,
          correlation_id="independent-application", now=NOW)
    session.commit()
    assert apply()["status"] == "executed"
    assert len(list(root.rglob("*.md"))) == 1
    found = _client_call(proxy, did, run, credential, "get_context_pack",
                         {"query": "juniper", "purpose": "COLLABORATION"})
    assert "juniper" in json.dumps(found), found
    with pytest.raises(PermissionError):
        DirectServer(ServerConfig(root, tmp_path / "direct.sqlite", {}))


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


def test_read_intervention_stops_before_dispatch(tmp_path, monkeypatch):
    from threading import Event
    from types import SimpleNamespace
    from kognita._kognos import Mount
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
    assert mount.call(env, "whoami")["content"]
