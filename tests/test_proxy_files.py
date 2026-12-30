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


# The host labels note.txt and need.txt too low. Kognita reads the text itself.
FILES = {False: {"guide.txt": "C1", "note.txt": "C0", "need.txt": "C1"},
         True: {"guide.txt": "C1", "note.txt": "C0", "need.txt": "C1", "labelled.txt": "C2"}}


@pytest.mark.parametrize("client_data", (False, True))
def test_proxy_to_private_file_host(session, evidence, engine, monkeypatch, tmp_path, client_data):
    checkout = Path(__file__).resolve().parents[2] / "kontexa"
    if not checkout.is_dir():
        pytest.skip("Requires paired Kontexa")
    did, credential = _delegated(session, evidence)
    from kognita.registry import get, approve_deployment
    agent = get(session, "dossier-agent")
    agent.tool_allowlist = {**agent.tool_allowlist, **{name: {**agent.tool_allowlist["read_note"],
                           "client_data": client_data} for name in ("file_read","file_list")}}
    session.flush()
    approve_deployment(session, agent.name, deployment=agent.tool_allowlist["_deployment"],
                       evidence=evidence, actor_id=agent.owner_exec)
    (tmp_path / "guide.txt").write_text("Guide")
    (tmp_path / "other.txt").write_text("Other")
    # Each secret is unique, so finding one in a reply or the store is a leak.
    (tmp_path / "note.txt").write_text("Holder S1234567D zebra")
    (tmp_path / "labelled.txt").write_text("walrus plan")
    (tmp_path / "need.txt").write_text("RESTRICTED\npelican price")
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
        "FILE_BINDING": json.dumps(dict(workspaceRoot=str(tmp_path),maxClassification="C2",
            files=[dict(path=p, classification=c) for p, c in dict(FILES[client_data]).items()],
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
const {proxyUrl,delegationId,context,clientData} = JSON.parse(readFileSync(0,'utf8'));
const dispatcher = new KognitaMcpDispatcher({proxyUrl,delegationId,tools:['file_read','file_list']});
const call = (path, extra={}) => dispatcher.dispatch({toolName:'file_read',args:{path},context:{...context,...extra}});
const answer = await call('guide.txt');
assert.equal(answer.result.content[0].text,'Guide');
const listing = await dispatcher.dispatch({toolName:'file_list',args:{},context});
assert(JSON.parse(listing.result.content[0].text).includes('guide.txt'));
const refused = async path => assert.rejects(call(path), error => {
  const shown = JSON.stringify([error, error.message, error.stack, error.cause]);
  assert(!/zebra|walrus|pelican|S1234567D/.test(shown), shown);
  return true;
});
await refused('need.txt');
if (clientData) {
  assert.match((await call('note.txt')).result.content[0].text, /zebra/);
  assert.match((await call('labelled.txt')).result.content[0].text, /walrus/);
} else await refused('note.txt');
await assert.rejects(call('other.txt'));
await assert.rejects(call('guide.txt',{workloadToken:'wrong'}));
"""], cwd=checkout, text=True, capture_output=True, timeout=20, env={"PATH": os.environ["PATH"]},
                    input=json.dumps(dict(proxyUrl=f"http://127.0.0.1:{http.server_port}/mcp", delegationId=did, clientData=client_data,
                        context=dict(runId=run.id, agentId="dossier-agent", purpose="COLLABORATION",
                                     principalId="alice", workloadToken=credential))))
                assert result.returncode == 0, result.stderr
                session.expire_all()
                with engine.connect() as raw:
                    stored = "\n".join(raw.connection.driver_connection.iterdump())
                assert "S5-RESPONSE-CEILING" in stored
                assert "pelican" not in stored
                assert client_data or not any(word in stored for word in ("zebra", "S1234567D"))
            finally:
                http.shutdown()
                thread.join(5)
    finally:
        deadline.cancel()
        host.kill()
        host.wait(5)


def _reply(text="ok", label=None, **changes):
    meta = {} if label is None else {"_meta": {"kognita": {"classification": label}}}
    return {"content": [{"type": "text", "text": text}], **meta, **changes}


@pytest.mark.parametrize("reply, client_data, ceiling, expected", (
    (_reply(), False, None, []),
    (_reply(label="C1"), False, "C1", []),
    (_reply(label="C2"), True, None, []),
    (_reply(label="C2"), False, None, ["S5-RESPONSE-CEILING"]),
    (_reply(label="C3"), True, None, ["S5-RESPONSE-CEILING"]),
    (_reply(label="C2"), True, "C1", ["classification_ceiling"]),
    (_reply("line\nrestricted", label="C0"), True, None, ["S5-RESPONSE-CEILING"]),
    (_reply("re\u200bstricted"), True, None, ["S5-RESPONSE-CEILING"]),
    (_reply("s1234567d"), False, None, ["S5-RESPONSE-CEILING"]),
    (_reply(structuredContent={"a": ["F7654321X"]}), False, None, ["S5-RESPONSE-CEILING"]),
    (_reply(structuredContent={"Restricted": 1}), True, None, ["S5-RESPONSE-CEILING"]),
    (_reply(label="C9"), True, None, ["S5-UNSUPPORTED-CONTENT"]),
    (_reply(label=None, extra="x"), True, None, ["S5-UNSUPPORTED-CONTENT"]),
    (_reply("\x89PNG\x1a"), True, None, ["S5-UNSUPPORTED-CONTENT"]),
    (_reply("\ufffd"), True, None, ["S5-UNSUPPORTED-CONTENT"]),
    (_reply(content=[{"type": "image", "data": "aGk=", "mimeType": "image/png"}]), True, None,
     ["S5-UNSUPPORTED-CONTENT"]),
    (_reply(content=[{"type": "text", "text": "ok", "blob": "aGk="}]), True, None, ["S5-UNSUPPORTED-CONTENT"]),
    ({}, True, None, ["S5-UNSUPPORTED-CONTENT"]),
))
def test_reply_ceiling(reply, client_data, ceiling, expected):
    from kognita._delivery import _delivery_checks
    from kognita.classify import PatternClassifier
    checks = _delivery_checks(reply, PatternClassifier(), client_data=client_data, run_ceiling=ceiling)
    assert [c.citation for c in checks] == expected
    assert "1234567" not in repr(checks)
