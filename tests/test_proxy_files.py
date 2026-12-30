"""A separate tool host authenticates the proxy, never the workload."""
import json
import os
from pathlib import Path
import secrets
import subprocess
import threading
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import pytest

from kognita._fleet import _run_checks
from kognita.envelope import Envelope
from kognita.mcp import _servers_from_config
from kognita.tools import Run
from test_mcp import _call, _proxy
from test_mcp_client_argument_scope import _delegated


@pytest.fixture(autouse=True)
def _legacy_workload_credentials():
    """Do not mint implicit credentials."""


def test_proxy_to_private_file_host(session, evidence, engine, monkeypatch, tmp_path):
    checkout = Path(__file__).resolve().parents[2] / "kontexa"
    if not checkout.is_dir():
        pytest.skip("Requires paired Kontexa")
    did, credential = _delegated(session, evidence)
    from kognita.registry import get, approve_deployment
    agent = get(session, "dossier-agent")
    agent.tool_allowlist = {**agent.tool_allowlist, **{name: agent.tool_allowlist["read_note"]
                           for name in ("file_read","file_list")}}
    session.flush()
    approve_deployment(session, agent.name, deployment=agent.tool_allowlist["_deployment"],
                       evidence=evidence, actor_id=agent.owner_exec)
    (tmp_path / "guide.txt").write_text("Guide")
    (tmp_path / "other.txt").write_text("Other")
    run = Run()
    _run_checks(session, run, Envelope(principal="alice", purpose="COLLABORATION",
        tool="file_read", agent_name="dossier-agent", delegation_id=did), evidence)
    session.commit()
    secret = secrets.token_hex(32)
    monkeypatch.setenv("KOGNITA_MCP_TEST", secret)
    host = subprocess.Popen(["node", "--input-type=module", "-e", """
import { createServer } from 'node:http';
import { createProxyFileHandler } from './src/index.js';
const handler = await createProxyFileHandler({credential:process.env.KOGNITA_MCP_TEST,
  bindings:[JSON.parse(process.env.FILE_BINDING)]});
const server = createServer(handler);
server.listen(0, '127.0.0.1', () => console.log(server.address().port));
"""], cwd=checkout, text=True, stdout=subprocess.PIPE, env={"PATH": os.environ["PATH"], "KOGNITA_MCP_TEST": secret,
        "FILE_BINDING": json.dumps(dict(workspaceRoot=str(tmp_path),files=["guide.txt"],
            identity=dict(principalId="alice",agentId="dossier-agent",runId=run.id,
                          delegationId=did,purpose="COLLABORATION")))})
    deadline = threading.Timer(35, host.kill)
    deadline.start()
    try:
        url = "http://127.0.0.1:" + str(int(host.stdout.readline())) + "/mcp"
        servers = _servers_from_config([dict(name="notes", url=url, credential_env="KOGNITA_MCP_TEST")])
        with pytest.raises(HTTPError) as error:
            urlopen(Request(url, _call(), headers={"Authorization": "Bearer " + credential}), timeout=5)
        assert error.value.code == 403
        proxy = _proxy(engine, evidence, None, servers=servers)
        with proxy._make_server("127.0.0.1", 0) as http:
            thread = threading.Thread(target=http.serve_forever, daemon=True)
            thread.start()
            try:
                result = subprocess.run(["node", "--input-type=module", "-e", """
import { KognitaMcpDispatcher } from './src/index.js';
import { readFileSync } from 'node:fs';
import assert from 'node:assert/strict';
const {proxyUrl,delegationId,context} = JSON.parse(readFileSync(0,'utf8'));
const dispatcher = new KognitaMcpDispatcher({proxyUrl,delegationId,tools:['file_read','file_list']});
const call = (path, extra={}) => dispatcher.dispatch({toolName:'file_read',args:{path},context:{...context,...extra}});
const answer = await call('guide.txt');
assert.equal(answer.result.content[0].text,'Guide');
const listing = await dispatcher.dispatch({toolName:'file_list',args:{},context});
assert.deepEqual(JSON.parse(listing.result.content[0].text),['guide.txt']);
await assert.rejects(call('other.txt'));
await assert.rejects(call('guide.txt',{workloadToken:'wrong'}));
"""], cwd=checkout, text=True, capture_output=True, timeout=20, env={"PATH": os.environ["PATH"]},
                    input=json.dumps(dict(proxyUrl=f"http://127.0.0.1:{http.server_port}/mcp", delegationId=did,
                        context=dict(runId=run.id, agentId="dossier-agent", purpose="COLLABORATION",
                                     principalId="alice", workloadToken=credential))))
                assert result.returncode == 0, result.stderr
            finally:
                http.shutdown()
                thread.join(5)
    finally:
        deadline.cancel()
        host.kill()
        host.wait(5)
