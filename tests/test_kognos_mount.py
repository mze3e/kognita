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
        for name in ("whoami", "get_context_pack", "propose")}}
    approve_deployment(session, agent.name, deployment=agent.tool_allowlist["_deployment"],
                       evidence=evidence, actor_id=agent.owner_exec)
    headers = dict(agent_name=agent.name, agent_credential=credential, delegation_id=did)
    root = tmp_path / "vault"
    root.mkdir()
    db = tmp_path / "index.sqlite"
    mount = dict(vault=str(root), index=str(db), grants=[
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
    set_open(root, True)
    assert call("whoami", {}).status == 502


def test_kontexa_over_http(session, evidence, engine, tmp_path):
    import subprocess
    import threading
    from pathlib import Path
    from kognita._fleet import _run_checks
    from kognita.envelope import Envelope
    from kognita.tools import Run

    checkout = Path(__file__).resolve().parents[2] / "kontexa"
    if not checkout.is_dir():
        pytest.skip("Requires sibling Kontexa checkout")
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
    mount = dict(vault=str(root), index=str(tmp_path / "index.sqlite"), grants=[
        dict(agent="dossier-agent", principal="alice", purpose="COLLABORATION", delegation_id=did,
             collections=["policies"], zones=["advisory"], max_classification="internal")])
    servers = _servers_from_config([{"name": "brain", "kognos": mount}])
    proxy = _proxy(engine, evidence, None, servers=servers)
    with proxy._make_server("127.0.0.1", 0) as http:
        thread = threading.Thread(target=http.serve_forever, daemon=True)
        thread.start()
        try:
            result = subprocess.run(["node", "--input-type=module", "-e", """
import { GovernedToolDispatcher, KognosClient } from './src/index.js';
import { readFileSync } from 'node:fs';
const {port, delegationId, context} = JSON.parse(readFileSync(0, 'utf8'));
const host = '127.0.0.1:' + port;
const url = 'http://' + host;
const dispatcher = new GovernedToolDispatcher({proxyUrl: url});
const client = new KognosClient({dispatcher, proxyUrl: url + '/mcp', delegationId,
    profile: {workspaceRoot: process.cwd(), allowedHosts: [host], allowedSchemes: ['http:'], allowPrivateNetwork: true}});
client.register();
const outcome = await client.call('whoami', {}, context);
console.log(JSON.stringify(outcome));
"""], cwd=checkout, text=True, capture_output=True, timeout=20,
                input=json.dumps(dict(port=http.server_port, delegationId=did, context=dict(
                    agentId="dossier-agent", principalId="alice", purpose="COLLABORATION",
                    runId=run.id, workloadToken=credential))))
            assert result.returncode == 0, result.stderr
            data = json.loads(result.stdout)
            assert data["status"] == "executed" and data["outcome"] == "ALLOW"
            assert data["decisionId"] and data["evidenceId"] and data["citations"]
            assert credential not in result.stdout
        finally:
            http.shutdown()
            thread.join()
