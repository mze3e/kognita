"""The real agent runtime, gateway, MCP proxy and tool host in one loopback-only network namespace."""
import json
import os
from pathlib import Path
import secrets
import subprocess
import sys
import threading
import urllib.request

import pytest

from conftest import NOW
from test_authenticated_mcp import _legacy_workload_credentials  # noqa: F401

CHECKOUT = Path(__file__).resolve().parents[2] / "kontexa"
INSIDE = "KOGNITA_TEST_NAMESPACE"
SETUP = """
import fcntl, os, socket, struct, sys
with socket.socket() as handle:
    fcntl.ioctl(handle, 0x8914, struct.pack("16sh", b"lo", 0x41) + bytes(14))
os.execv(sys.argv[1], sys.argv[1:])
"""
HOST = """
import { createServer } from 'node:http';
import { createProxyToolHandler } from './src/index.js';
let calls = 0;
const server = createServer(createProxyToolHandler({ credential: process.env.KOGNITA_MCP_TEST, tools: {
  read_note: (args, identity) => ({ content: [{ type: 'text', text: JSON.stringify({ calls: ++calls, runId: identity.runId }) }] })
} }));
server.listen(0, '127.0.0.1', () => console.log(server.address().port));
"""
AGENT = """
import { GovernedRuntime, KognitaGatewayClient, KognitaMcpDispatcher, FileCheckpointStore } from './src/index.js';
import { readFileSync } from 'node:fs';
import { mock } from 'node:test';
const { gatewayUrl, proxyUrl, delegationId, workloadToken, path, now, checkpoint } = JSON.parse(readFileSync(0, 'utf8'));
mock.timers.enable({ apis: ['Date'], now });
const runtime = new GovernedRuntime({
  checkpointStore: new FileCheckpointStore(path),
  manifest: { agentId: 'dossier-agent', useCase: 'COLLABORATION', authorityLevel: 'Act with approval', stepCap: 3 },
  gateway: new KognitaGatewayClient({ gatewayUrl, delegationId }),
  dispatcher: new KognitaMcpDispatcher({ proxyUrl, delegationId, tools: ['read_note'] })
});
const result = checkpoint ? await runtime.resumeFromCheckpoint(checkpoint, null, { workloadToken })
  : await runtime.run({ model: 'gateway-model', messages: [{ role: 'user', content: 'hello' }],
    principalId: 'alice', purpose: 'COLLABORATION', workloadToken });
console.log(JSON.stringify(result));
"""


def test_runtime_resumes_a_held_tool_in_a_real_namespace(request):
    if not CHECKOUT.is_dir():
        pytest.skip("Requires paired Kontexa")
    command = ["unshare", "-rnm", "sh", "-c", 'mount -t sysfs s /sys && exec "$0" "$@"', sys.executable, "-c", SETUP]
    if sys.platform != "linux" or subprocess.run([*command, sys.executable, "-c", ""], capture_output=True).returncode:
        pytest.skip("Requires permission to create a network namespace")
    result = subprocess.run([*command, sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider",
                             f"{__file__}::test_inside_the_namespace"],
                            env={**os.environ, INSIDE: "1"}, capture_output=True, text=True, timeout=120)
    assert result.returncode == 0 and "1 passed" in result.stdout, result.stdout[-4000:] + result.stderr[-2000:]


@pytest.mark.skipif(INSIDE not in os.environ, reason="Runs inside the namespace of the test above")
def test_inside_the_namespace(session, evidence, engine, monkeypatch, tmp_path):
    from datetime import timedelta

    from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
    from kognita.authority import Delegation, delegate, grant_to
    from kognita.canonical import canonical_json
    from kognita.credentials import issue
    from kognita.mcp import _servers_from_config
    from kognita.registry import approve_deployment, get
    from test_approval_continuation import _hold
    from test_gateway import _gateway, _live
    from test_mcp import _proxy, _register

    _live(session)
    _register(session)
    scope = {"client": ["123"], "model": ["gateway-model"]}
    grant_to("alice", "read", timedelta(hours=2), scope, session=session, evidence=evidence, actor_id="admin", now=NOW)
    did = delegate(session, Delegation(
        human="alice", agent="dossier-agent", purpose="COLLABORATION", client="123", allowed_actions=["read"],
        allowed_data=scope, valid_from=NOW, valid_until=NOW + timedelta(hours=1), jurisdiction="SG",
        task_ref="meeting"), evidence=evidence, actor_id="alice", now=NOW)
    credential = issue(session, "dossier-agent", evidence=evidence, actor_id="Head of Research Ops")
    # The field policy removes tool calls from a model reply unless the agent may receive them.
    agent_row = get(session, "dossier-agent")
    call = "choices.message.tool_calls"
    agent_row.field_allowlist = {**agent_row.field_allowlist, "COLLABORATION": [
        *agent_row.field_allowlist.get("COLLABORATION", []), "choices.message.role", f"{call}.id", f"{call}.type",
        f"{call}.function.name", f"{call}.function.arguments"]}
    approve_deployment(session, agent_row.name, deployment=agent_row.tool_allowlist["_deployment"],
                       evidence=evidence, actor_id=agent_row.owner_exec)
    _hold(session, "read_note")
    session.commit()

    turns = []

    def provider(_method, _url, _headers, body):
        turns.append(json.loads(body))
        message = {"role": "assistant", "content": "done"} if turns[-1]["messages"][-1]["role"] == "tool" else {
            "role": "assistant", "content": None, "tool_calls": [{"id": "c1", "type": "function", "function": {
                "name": "read_note", "arguments": '{"client_id":"123"}'}}]}
        return 200, {}, json.dumps({"model": "gateway-model", "choices": [{"message": message}]}).encode()

    key, secret = Ed25519PrivateKey.generate(), secrets.token_hex(32)
    monkeypatch.setenv("KOGNITA_APPROVER_KEYS", json.dumps({"bob": key.public_key().public_bytes_raw().hex()}))
    monkeypatch.setenv("KOGNITA_MCP_TEST", secret)
    host = subprocess.Popen(["node", "--input-type=module", "-e", HOST], cwd=CHECKOUT, text=True,
                            stdout=subprocess.PIPE, env={"PATH": os.environ["PATH"], "KOGNITA_MCP_TEST": secret})
    deadline = threading.Timer(90, host.kill)
    deadline.start()
    listeners = []
    try:
        servers = _servers_from_config([dict(name="notes", url=f"http://127.0.0.1:{int(host.stdout.readline())}/mcp",
                                             credential_env="KOGNITA_MCP_TEST")])

        def serve(ingress, port=0):
            server = ingress._make_server("127.0.0.1", port)
            threading.Thread(target=server.serve_forever, daemon=True).start()
            listeners.append(server)
            return f"http://127.0.0.1:{server.server_port}"
        gateway = serve(_gateway(engine, evidence, provider))

        def agent(proxy, checkpoint=None):
            result = subprocess.run(["node", "--input-type=module", "-e", AGENT], cwd=CHECKOUT, capture_output=True,
                text=True, timeout=30, env={"PATH": os.environ["PATH"]}, input=json.dumps(dict(
                    gatewayUrl=gateway, proxyUrl=proxy + "/mcp", delegationId=did, workloadToken=credential,
                    path=str(tmp_path / "hold.json"), now=int(NOW.timestamp() * 1000), checkpoint=checkpoint)))
            assert credential not in result.stdout + result.stderr
            return result

        proxy = serve(_proxy(engine, evidence, None, servers=servers))
        held = agent(proxy)
        assert held.returncode == 0, held.stderr
        held = json.loads(held.stdout)
        assert held["status"] == "suspended" and len(turns) == 1
        pending, checkpoint = held["checkpoint"]["pending"], held["checkpoint"]["checkpointId"]

        # The agent process has ended. A second proxy replaces the first one at its address.
        first = listeners.pop()
        first.shutdown()
        first.server_close()
        assert serve(_proxy(engine, evidence, None, servers=servers), first.server_port) == proxy

        def operator(action, digest):
            body = dict(action=action, actor="bob", approvalId=pending["approvalId"], runId=pending["runId"],
                        checkpoint=digest)
            body["signature"] = key.sign(canonical_json({"domain": "kognita.tool-approval", **body}).encode()).hex()
            with urllib.request.urlopen(proxy + "/v1/tool-approvals", json.dumps(body).encode(), timeout=5) as reply:
                return json.load(reply)
        operator("grant", operator("read", "current")["checkpoint"])
        done = agent(proxy, checkpoint)
        assert done.returncode == 0, done.stderr
        assert json.loads(done.stdout)["message"]["content"] == "done"
        output = json.loads(json.loads(turns[1]["messages"][-1]["content"])["content"][0]["text"])
        assert output == {"calls": 1, "runId": pending["runId"]}
        assert agent(proxy, checkpoint).returncode != 0
        assert len(turns) == 2
    finally:
        for server in listeners:
            server.shutdown()
        deadline.cancel()
        host.kill()
        host.wait(5)
