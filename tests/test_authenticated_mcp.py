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
from kognita.mcp import BackendServer, _servers_from_config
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


HOSTS = [dict(name="notes", url="https://notes.example/mcp", credential_env="KOGNITA_MCP_TEST")]


@pytest.fixture
def backend(session, evidence, engine, monkeypatch):
    """Call an authenticated backend whose HTTP reply the test controls."""
    from types import SimpleNamespace
    did, credential = _delegated(session, evidence)
    run = Run()
    _run_checks(session, run, Envelope(principal="alice", purpose="COLLABORATION",
        tool="read_note", agent_name="dossier-agent", delegation_id=did), evidence)
    session.commit()
    secret = secrets.token_hex(32)
    monkeypatch.setenv("KOGNITA_MCP_TEST", secret)
    sent = []
    state = SimpleNamespace(status=200, changes={}, sent=sent, secret=secret, did=did, run=run)

    def transport(_method, _url, headers, body):
        sent.append((headers, json.loads(body)))
        reply = {"jsonrpc": "2.0", "id": sent[-1][1]["id"],
                 "result": {"content": [{"type": "text", "text": "marker"}]}, **state.changes}
        return state.status, {}, json.dumps(state.raw if hasattr(state, "raw") else reply).encode()

    state.proxy = _proxy(engine, evidence, transport, servers=_servers_from_config(HOSTS))
    state.headers = {"agent_name": "dossier-agent", "agent_credential": credential, "delegation_id": did,
        "run_id": run.id, "principal": "alice", "purpose": "COLLABORATION", "x-kognita-governance": "required"}

    def call(message=None, **headers):
        body = json.dumps(message).encode() if message else _call()
        return state.proxy.handle("POST", "/mcp", {**state.headers, **headers}, body, session=session)
    state.call = call
    return state


def test_caller_metadata_never_reaches_the_backend(backend):
    message = json.loads(_call())
    message["params"].update(_meta={"kognita": {"principalId": "mallory", "extra": "x"}}, extra="x")
    message["params"]["arguments"]["_meta"] = {"kognita": {"principalId": "mallory"}}
    reply = backend.call(message)
    assert reply.status == 200, reply.body
    (headers, sent), = backend.sent
    identity = sent["params"]["_meta"]["kognita"]
    assert identity == dict(agentId="dossier-agent", principalId="alice", purpose="COLLABORATION",
        runId=backend.run.id, delegationId=backend.did, decisionId=str(reply.evaluation.decision_id))
    assert set(sent["params"]) == {"name", "arguments", "_meta"}
    assert headers["authorization"] == "Bearer " + backend.secret
    assert backend.headers["agent_credential"] not in json.dumps([headers, sent])


@pytest.mark.parametrize("status, changes", [
    (201, {}), (500, {}), (200, {"jsonrpc": "1.0"}), (200, {"id": "other"}), (200, {"id": None}),
    (200, {"error": {"code": 1, "message": "marker"}}), (200, {"error": None}),
    (200, {"result": None}), (200, {"result": ["marker"]}), (200, {"result": "marker"}),
])
def test_malformed_backend_reply_is_not_delivered(backend, status, changes):
    assert backend.call().status == 200
    backend.status, backend.changes = status, changes
    reply = backend.call()
    assert reply.status == 502
    assert b"marker" not in reply.body


def test_reply_must_be_an_object(backend):
    backend.raw = ["marker"]
    reply = backend.call()
    assert reply.status == 502 and b"marker" not in reply.body


@pytest.mark.parametrize("header, value", [
    ("run_id", ""), ("run_id", "unknown"), ("delegation_id", ""), ("agent_name", ""),
    ("x-kognita-governance", ""), ("x-kognita-governance", "optional"),
    ("principal", ""), ("principal", "mallory"), ("purpose", ""), ("purpose", "OTHER"),
    ("agent_credential", "wrong"),
])
def test_every_identity_header_is_required(backend, header, value):
    assert backend.call(**{header: value}).status == 403
    assert not backend.sent


def test_credential_is_rechecked_on_every_call(backend, monkeypatch):
    from kognita.mcp import BackendServer
    for value in ("", "A" * 64, "a" * 63):
        monkeypatch.setenv("KOGNITA_MCP_TEST", value)
        assert backend.call().status == 502
    monkeypatch.setenv("KOGNITA_MCP_TEST", backend.secret)
    monkeypatch.setenv("KOGNITA_MCP_OTHER", backend.secret)
    server = backend.proxy.servers[0]
    backend.proxy.servers = (server, BackendServer("other", "https://o.example/mcp", credential_env="KOGNITA_MCP_OTHER"))
    message = json.loads(_call(name="notes/read_note"))
    assert backend.call(message).status != 200
    assert not backend.sent
    listing = {"jsonrpc": "2.0", "id": 1, "method": "tools/list"}
    assert backend.call(listing).status != 200
    assert not backend.sent


@pytest.mark.parametrize("change", [
    {"url": "https://notes.example/"}, {"url": "https://notes.example/mcp#part"}, {"url": "https:///mcp"},
    {"url": "https://:pw@notes.example/mcp"}, {"url": "ftp://notes.example/mcp"}, {"url": "/mcp"}, {"url": None},
    {"credential_env": "OPENAI_API_KEY"}, {"credential_env": "KOGNITA_MCP_lower"}, {"credential_env": None},
    {"credential_env": 7}, {"name": ""}, {"name": None},
])
def test_backend_configuration_is_strict(monkeypatch, change):
    from kognita.exceptions import ConfigError
    for name in ("KOGNITA_MCP_TEST", "OPENAI_API_KEY", "KOGNITA_MCP_lower"):
        monkeypatch.setenv(name, secrets.token_hex(32))
    _servers_from_config(HOSTS)
    with pytest.raises(ConfigError):
        _servers_from_config([{**HOSTS[0], **change}])


def test_backend_list_is_strict(monkeypatch):
    from kognita.exceptions import ConfigError
    monkeypatch.setenv("KOGNITA_MCP_TEST", secrets.token_hex(32))
    for value in (None, [], {}, "notes", ["notes"], [HOSTS[0], {"name": "notes", "url": "https://b.example/mcp"}],
                  [{"name": "plain", "url": "mcp"}], [{"name": "plain"}],
                  [{"name": "vault", "kognos": {}, "url": "https://b.example/mcp"}], [{"name": "a/b", "kognos": {}}]):
        with pytest.raises(ConfigError):
            _servers_from_config(value, mount_factory=lambda _config: object())


class _NonDictResultMount:
    """A mount whose call reply is not a dict, as a buggy integration might send."""

    def admits(self, envelope, bare):
        return True

    def call(self, env, bare, release, refs, *, read_stop, authorize, client_id):
        return ["not-a-dict"]


def test_mount_reply_that_is_not_a_dict_refuses_with_a_structured_503(session, evidence, engine):
    """A malformed mount reply must not crash the proxy with an AttributeError.

    Regression test: ``_unavailable`` requires an ``_EvidenceStoreUnavailable``
    instance (it reads ``exc.__cause__`` and ``exc.rpc_id``); passing the raw
    ``rpc_id`` instead raised ``AttributeError`` rather than returning 503.
    """
    did, credential = _delegated(session, evidence)
    run = Run()
    _run_checks(session, run, Envelope(principal="alice", purpose="COLLABORATION",
        tool="read_note", agent_name="dossier-agent", delegation_id=did), evidence)
    session.commit()
    servers = (BackendServer(name="notes", url="https://notes.example/mcp", mount=_NonDictResultMount()),)
    proxy = _proxy(engine, evidence, None, servers=servers)

    response = proxy.handle(
        "POST",
        "/mcp",
        {"agent_name": "dossier-agent", "agent_credential": credential, "delegation_id": did, "run_id": run.id},
        _call(arguments={"client_id": "123"}),
        session=session,
    )

    assert response.status == 503
    assert json.loads(response.body)["error"]["message"] == "evidence store unavailable"
