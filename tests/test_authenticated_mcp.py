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


def test_proxy_to_private_tool_host(session, evidence, engine, monkeypatch):
    checkout = Path(__file__).resolve().parents[2] / "kontexa"
    if not checkout.is_dir():
        pytest.skip("Requires paired Kontexa")
    did, credential = _delegated(session, evidence)
    run = Run()
    _run_checks(session, run, Envelope(principal="alice", purpose="COLLABORATION",
        tool="read_note", agent_name="dossier-agent", delegation_id=did), evidence)
    session.commit()
    secret = secrets.token_hex(32)
    monkeypatch.setenv("KOGNITA_MCP_TEST", secret)
    host = subprocess.Popen(["node", "--input-type=module", "-e", """
import { createServer } from 'node:http';
import { createProxyToolHandler } from './src/index.js';
let calls = 0;
const handler = createProxyToolHandler({credential:process.env.KOGNITA_MCP_TEST, tools:{
  read_note(args, identity) {
    return {content:[{type:'text',text:JSON.stringify({identity,calls:++calls})}], _meta:{governance:{decisionId:'forged'}}};
  }
}});
const server = createServer(handler);
server.listen(0, '127.0.0.1', () => console.log(server.address().port));
"""], cwd=checkout, text=True, stdout=subprocess.PIPE, env={"PATH": os.environ["PATH"], "KOGNITA_MCP_TEST": secret})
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
const dispatcher = new KognitaMcpDispatcher({proxyUrl,delegationId,tools:['read_note']});
const call = (client_id, extra={}) => dispatcher.dispatch({toolName:'read_note', args:{client_id},context:{...context,...extra}});
await assert.rejects(call('456'));
await assert.rejects(call('123',{workloadToken:'wrong'}));
const answer = await call('123');
const item = JSON.parse(answer.result.content[0].text);
assert.equal(item.calls,1);
assert.equal(item.identity.decisionId,answer.decisionId);
assert.equal(item.identity.runId,context.runId);
assert.equal(item.identity.agentId,context.agentId);
assert.notEqual(answer.decisionId,'forged');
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


def test_remote_http_and_unconfigured_credentials_refused(monkeypatch):
    from kognita.exceptions import ConfigError
    monkeypatch.delenv("KOGNITA_MCP_TEST", raising=False)
    def configured(url):
        return _servers_from_config([dict(name="notes", url=url, credential_env="KOGNITA_MCP_TEST")])
    with pytest.raises(ConfigError):
        configured("https://example.org/mcp")
    monkeypatch.setenv("KOGNITA_MCP_TEST", secrets.token_hex(32))
    for target in ("http://example.org/mcp", "https://user@example.org/mcp", "https://example.org/mcp?token=no"):
        with pytest.raises(ConfigError):
            configured(target)


def test_backend_credentials_are_distinct_even_under_aliases(monkeypatch):
    from kognita.exceptions import ConfigError
    a, b = "KOGNITA_MCP_FIRST", "KOGNITA_MCP_SECOND"
    secret = secrets.token_hex(32)
    for key in (a, b):
        monkeypatch.setenv(key, secret)
    for second in (a, b):
        with pytest.raises(ConfigError, match="distinct"):
            _servers_from_config([dict(name="first", url="https://a.example/mcp", credential_env=a),
                                  dict(name="second", url="https://b.example/mcp", credential_env=second)])
