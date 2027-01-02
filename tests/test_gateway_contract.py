"""Opt-in model references with real credentials and a scoped delegation."""
import json

import pytest

from sqlmodel import select

from kognita.models import EvidenceEvent
from kognita.tools import Run
from kognita.vocabulary import EventType
from test_gateway import PATH, _body
from test_gateway_run_controls import _setup


@pytest.fixture(autouse=True)
def _legacy_workload_credentials():
    """Never fabricate a missing credential in the HTTP integration test."""


def test_governed_calls_require_existing_host_bound_run(session, evidence):
    from kognita.tools import _save_run
    gateway, backend, headers = _setup(session, evidence)
    headers["x-kognita-governance"] = "required"
    other = Run()
    _save_run(session, other)
    session.flush()
    for extra in ({}, {"run_id": other.id}):
        result = gateway.handle("POST", PATH, {**headers, **extra}, _body("hello"), session=session)
        assert result.status == 403 and b"choices" not in result.body
    assert not backend.calls


def test_attestation_uses_last_event_and_refuses_empty_basis(session, evidence):
    from dataclasses import replace
    from kognita.gateway import _governed_reply, _EvidenceStoreUnavailable
    gateway, backend, headers = _setup(session, evidence)
    result = gateway.handle("POST", PATH, headers, _body("hello"), session=session, run=Run())
    latest = evidence.emit(session, correlation_id=result.evaluation.request_id,
                           event_type=EventType.POLICY_DECISION, payload={"action": "additional decision"})
    forged = replace(result, body=b'{"decisionId":"bad","evidenceId":"bad","citations":["bad"],"approvalId":"bad"}')
    body = json.loads(_governed_reply(session, forged).body)
    assert set(body) == {"governance"}
    assert body["governance"]["evidenceId"] == str(latest.id)
    with pytest.raises(_EvidenceStoreUnavailable):
        _governed_reply(session, replace(result, evaluation=replace(result.evaluation, checks=())))


def test_model_references_are_from_the_recorded_decision(session, evidence):
    gateway, backend, headers = _setup(session, evidence)
    headers["x-kognita-governance"] = "required"
    backend.response = b'{"model":"gateway-model","choices":[],"decisionId":"fake","governance":{"outcome":"ALLOW","evidenceId":"fake"}}'
    for valid in (True, False):
        if not valid:
            headers["agent_credential"] = "wrong"
        result = gateway.handle("POST", PATH, headers, _body("hello"), session=session, run=Run())
        assert result.status == (200 if valid else 403), result.body
        assert result.headers["x-kognita-governance"] == "required"
        body = json.loads(result.body)
        assert "decisionId" not in body
        refs = body["governance"]
        assert refs["outcome"] == ("ALLOW" if valid else "DENY")
        assert refs["citations"]
        assert refs["decisionId"] == str(result.evaluation.decision_id)
        latest = session.exec(select(EvidenceEvent).where(
            EvidenceEvent.event_type == EventType.POLICY_DECISION,
            EvidenceEvent.correlation_id == result.evaluation.request_id
        ).order_by(EvidenceEvent.sequence.desc())).first()
        assert refs["evidenceId"] == str(latest.id)
    assert len(backend.calls) == 1
    assert "agent_credential" not in backend.calls[0]["headers"]


def test_reopen_never_resets_expired_or_exhausted_budget(session, evidence):
    from datetime import timedelta
    from kognita.models import RunRecord
    gateway, backend, headers = _setup(session, evidence)
    headers.update(principal="alice", purpose="COLLABORATION")
    headers["x-kognita-governance"] = "required"
    def start():
        return gateway.handle("POST", "/v1/runs", headers, b"{}", session=session)
    run = session.get(RunRecord, json.loads(start().body)["runId"])
    run.calls_used = run.max_calls
    session.flush()
    assert start().status == 403
    run.calls_used = 0
    run.started_at = evidence.clock() - timedelta(hours=2)
    session.flush()
    assert start().status == 403
    assert not backend.calls and len(session.exec(select(RunRecord)).all()) == 1


def test_held_model_exposes_only_its_approval(session, evidence):
    from test_approval_continuation import _hold
    from kognita.models import Approval
    gateway, backend, headers = _setup(session, evidence)
    _hold(session, "model_call")
    headers["x-kognita-governance"] = "required"
    result = gateway.handle("POST", PATH, headers, _body("hello"), session=session, run=Run())
    assert result.status == 403 and not backend.calls
    refs = json.loads(result.body)["governance"]
    assert refs["outcome"] == "HUMAN_APPROVAL" and refs["expiresAt"]
    approval = session.get(Approval, int(refs["approvalId"]))
    assert str(approval.decision_id) == refs["decisionId"]


def test_real_kontexa_completion(session, evidence):
    from pathlib import Path
    import subprocess
    import threading
    checkout = Path(__file__).resolve().parents[2] / "kontexa"
    if not checkout.is_dir():
        pytest.skip("Needs the paired Kontexa checkout")
    gateway, backend, headers = _setup(session, evidence)
    run = Run()
    gateway.handle("POST", PATH, headers, _body("hello"), session=session, run=run)
    session.commit()
    backend.calls.clear()
    backend.response = b'{"model":"gateway-model","choices":[{"message":{"role":"assistant","content":"ready"}}]}'
    with gateway._make_server("127.0.0.1", 0) as server:
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            result = subprocess.run(["node", "--input-type=module", "-e", """
import { KognitaGatewayClient } from './src/index.js';
import { readFileSync } from 'node:fs';
import assert from 'node:assert/strict';
const { gatewayUrl, delegationId, context } = JSON.parse(readFileSync(0, 'utf8'));
const client = new KognitaGatewayClient({ gatewayUrl, delegationId });
const body = {model:'gateway-model', messages:[{role:'user',content:'hello'}]};
const response = await client.complete(body, context);
assert.equal(response.choices[0].message.content,'ready');
assert.equal(response.governance.outcome,'ALLOW');
for (const invalid of [{ workloadToken:'wrong' }, { principalId:'mallory' }, { runId:'missing' }]) {
  await assert.rejects(client.complete(body, {...context,...invalid}));
}
"""], cwd=checkout, capture_output=True, text=True, timeout=25, input=json.dumps({
                "gatewayUrl": f"http://127.0.0.1:{server.server_port}",
                "delegationId": headers["delegation_id"],
                "context": dict(agentId=headers["agent_name"], principalId="alice", purpose="COLLABORATION",
                                workloadToken=headers["agent_credential"], runId=run.id)}))
            assert result.returncode == 0, result.stderr
            assert len(backend.calls) == 1
        finally:
            server.shutdown()
            thread.join(5)


def test_unavailable_references_withhold_completion(session, evidence, monkeypatch):
    from kognita import gateway as module
    gateway, backend, headers = _setup(session, evidence)
    headers["x-kognita-governance"] = "required"
    def unavailable(*args):
        raise RuntimeError("unavailable")
    monkeypatch.setattr(module, "_governed_reply", unavailable)
    result = gateway.handle("POST", PATH, headers, _body("hello"), session=session, run=Run())
    assert result.status == 503 and "x-kognita-governance" not in result.headers
    assert b"choices" not in result.body


def test_open_run_bound_and_budget_preserved(session, evidence):
    from kognita.models import RunRecord
    gateway, backend, headers = _setup(session, evidence)
    headers.update(principal="alice", purpose="COLLABORATION")
    headers["x-kognita-governance"] = "required"

    def start(body=b"{}", **changes):
        return gateway.handle("POST", "/v1/runs", {**headers, **changes}, body, session=session)

    for change in (dict(principal="mallory"), dict(agent_credential="wrong"), dict(purpose="OTHER"),
                   dict(delegation_id="wrong"), dict(agent_name="other"), dict(run_id="mine")):
        assert start(**change).status in (400, 403)
    assert start(b'{"max_calls":999}').status == 400
    assert not backend.calls and not session.exec(select(RunRecord)).all()
    result = start()
    assert result.status == 200
    rid = json.loads(result.body)["runId"]
    assert gateway.handle("POST", PATH, dict(headers, run_id=rid), _body("hello"), session=session).status == 200
    assert start().body == result.body
    row = session.get(RunRecord, rid)
    assert row.calls_used == 1
    assert len(backend.calls) == 1


def test_delegated_runtime_opens_run_before_model(session, evidence):
    from pathlib import Path
    import subprocess
    import threading
    from kognita.models import RunRecord
    checkout = Path(__file__).resolve().parents[2] / "kontexa"
    if not checkout.is_dir():
        pytest.skip("Needs paired Kontexa")
    gateway, backend, headers = _setup(session, evidence)
    session.commit()
    backend.response = b'{"model":"gateway-model","choices":[{"message":{"role":"assistant","content":"ready"}}]}'
    with gateway._make_server("127.0.0.1", 0) as server:
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            result = subprocess.run(["node", "--input-type=module", "-e", """
import { GovernedRuntime, GovernedToolDispatcher, KognitaGatewayClient } from './src/index.js';
import { readFileSync } from 'node:fs';
const { gatewayUrl, delegationId, workloadToken } = JSON.parse(readFileSync(0, 'utf8'));
const runtime = new GovernedRuntime({
  manifest: {agentId:'dossier-agent', useCase:'COLLABORATION', authorityLevel:'Act with approval', stepCap:5},
  gateway: new KognitaGatewayClient({gatewayUrl, delegationId}),
  dispatcher: new GovernedToolDispatcher({proxyUrl:gatewayUrl})
});
await runtime.run({model:'gateway-model', messages:[{role:'user',content:'hello'}],
  principalId:'alice',purpose:'COLLABORATION',workloadToken});
"""], cwd=checkout, capture_output=True, text=True, timeout=25, input=json.dumps({
                "gatewayUrl": f"http://127.0.0.1:{server.server_port}",
                "delegationId": headers["delegation_id"], "workloadToken": headers["agent_credential"]}))
            assert result.returncode == 0, result.stderr
            assert len(backend.calls) == 1
            assert session.exec(select(RunRecord)).one().calls_used == 1
        finally:
            server.shutdown()
            thread.join(5)


def test_run_open_refuses_revoked_or_paused(session, evidence):
    from kognita.models import RunRecord
    from kognita.authority import revoke
    gateway, backend, headers = _setup(session, evidence)
    headers.update(principal="alice", purpose="COLLABORATION")
    headers["x-kognita-governance"] = "required"

    def start():
        return gateway.handle("POST", "/v1/runs", headers, b"{}", session=session)

    rid = json.loads(start().body)["runId"]
    row = session.get(RunRecord, rid)
    row.control_state = "paused"
    session.flush()
    assert start().status == 403
    row.control_state = "live"
    revoke(session, headers["delegation_id"], evidence=evidence, actor_id="alice")
    session.flush()
    assert start().status == 403
    assert not backend.calls


@pytest.mark.parametrize("action", ["grant", "reject"])
def test_human_model_decision_is_signed_and_bound(session, evidence, monkeypatch, action):
    from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
    from kognita.canonical import canonical_json
    from test_approval_continuation import _hold
    gateway, backend, headers = _setup(session, evidence)
    headers.update(principal="alice", purpose="COLLABORATION")
    headers["x-kognita-governance"] = "required"
    rid = json.loads(gateway.handle("POST", "/v1/runs", headers, b"{}", session=session).body)["runId"]
    headers["run_id"] = rid
    _hold(session, "model_call")

    def call():
        return gateway.handle("POST", PATH, headers, _body("hello"), session=session)

    aid = json.loads(call().body)["governance"]["approvalId"]
    key = Ed25519PrivateKey.generate()
    monkeypatch.setenv("KOGNITA_APPROVER_KEYS", json.dumps({
        actor: key.public_key().public_bytes_raw().hex() for actor in ("bob", "Alice", "dossier-agent")}))

    def decide(verb, checkpoint="current", actor="bob", auth=None, tamper=False):
        request = dict(action=verb, actor=actor, approvalId=aid, runId=rid, checkpoint=checkpoint)
        signed = canonical_json({"domain": "kognita.model-approval", **request}).encode()
        request["signature"] = key.sign(signed).hex()
        if tamper:
            request["action"] = "grant"
        return gateway.handle("POST", "/v1/model-approvals", auth or {}, json.dumps(request).encode(), session=session)

    from kognita.approvals import grant, ApprovalError
    from kognita.models import Approval, RunRecord
    with pytest.raises(ApprovalError, match="signature"):
        grant(session, session.get(Approval, int(aid)), approver_name="bob",
              evidence=evidence, correlation_id="direct", now=evidence.clock())
    bound = session.get(RunRecord, rid)
    pending = list(bound.approvals_pending)
    bound.approvals_pending = []
    session.flush()
    assert decide("read").status == 403
    bound.approvals_pending = pending
    session.flush()
    prior = gateway.upstream
    gateway.upstream = "https://unrelated.example"
    assert decide("read").status == 403
    gateway.upstream = prior
    assert decide("read", auth=headers).status == 403
    assert decide("read", actor="Alice").status == 403
    assert decide("read", actor="dossier-agent").status == 403
    checkpoint = json.loads(decide("read").body)["checkpoint"]
    assert json.loads(call().body)["governance"]["approvalId"] == aid
    assert json.loads(decide("read").body)["checkpoint"] == checkpoint
    assert decide("reject", checkpoint, tamper=True).status == 403
    assert decide(action, "wrong").status == 403
    assert decide(action, checkpoint).status == 200
    assert decide(action, checkpoint).status == 403
    assert not backend.calls
    assert call().status == (200 if action == "grant" else 403)
    assert call().status == 403
    assert len(backend.calls) == int(action == "grant")


def test_model_hold_across_runtime_restart(session, evidence, monkeypatch, tmp_path):
    from conftest import NOW
    from pathlib import Path
    import subprocess
    import threading
    import urllib.request
    from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
    from kognita.canonical import canonical_json
    from test_approval_continuation import _hold

    checkout = Path(__file__).resolve().parents[2] / "kontexa"
    if not checkout.is_dir():
        pytest.skip("Needs paired Kontexa")
    gateway, backend, headers = _setup(session, evidence)
    _hold(session, "model_call")
    session.commit()
    backend.response = b'{"model":"gateway-model","choices":[{"message":{"role":"assistant","content":"released"}}]}'
    key = Ed25519PrivateKey.generate()
    monkeypatch.setenv("KOGNITA_APPROVER_KEYS", json.dumps({"bob": key.public_key().public_bytes_raw().hex()}))

    def workload(checkpoint=None):
        result = subprocess.run(["node", "--input-type=module", "-e", """
import { GovernedRuntime, GovernedToolDispatcher, KognitaGatewayClient, FileCheckpointStore } from './src/index.js';
import { readFileSync } from 'node:fs';
import { mock } from 'node:test';
const { url, delegationId, workloadToken, path, now, checkpoint } = JSON.parse(readFileSync(0, 'utf8'));
mock.timers.enable({apis:['Date'], now});
const runtime = new GovernedRuntime({
  checkpointStore: new FileCheckpointStore(path),
  manifest: {agentId:'dossier-agent', useCase:'COLLABORATION', authorityLevel:'Act with approval', stepCap:1},
  gateway: new KognitaGatewayClient({gatewayUrl:url, delegationId}),
  dispatcher: new GovernedToolDispatcher({proxyUrl:url})
});
const result = checkpoint ? await runtime.resumeFromCheckpoint(checkpoint, null, {workloadToken})
  : await runtime.run({model:'gateway-model', messages:[{role:'user',content:'hello'}],
    principalId:'alice',purpose:'COLLABORATION',workloadToken});
console.log(JSON.stringify(result));
"""], cwd=checkout, capture_output=True, text=True, timeout=25, input=json.dumps({
            "url": url, "delegationId": headers["delegation_id"], "path": str(tmp_path / "hold.json"),
            "now": int(NOW.timestamp()*1000), "checkpoint": checkpoint, "workloadToken": headers["agent_credential"]}))
        assert result.returncode == 0, result.stderr
        assert headers["agent_credential"] not in result.stdout
        return json.loads(result.stdout)

    def operator(action, checkpoint):
        body = dict(action=action, actor="bob", approvalId=pending["approvalId"],
                    runId=pending["runId"], checkpoint=checkpoint)
        signed = canonical_json({"domain": "kognita.model-approval", **body}).encode()
        body["signature"] = key.sign(signed).hex()
        with urllib.request.urlopen(url + "/v1/model-approvals", json.dumps(body).encode(), timeout=5) as reply:
            return json.load(reply)

    with gateway._make_server("127.0.0.1", 0) as server:
        url = f"http://127.0.0.1:{server.server_port}"
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            held = workload()
            assert held["status"] == "suspended"
            pending = held["checkpoint"]["pending"]
            operator("grant", operator("read", "current")["checkpoint"])
            assert not backend.calls
            assert workload(held["checkpoint"]["checkpointId"])["message"]["content"] == "released"
            assert len(backend.calls) == 1
        finally:
            server.shutdown()
            thread.join(5)


def test_gateway_doctor_without_provider(session, evidence):
    import os
    from pathlib import Path
    import subprocess
    import threading
    checkout = Path(__file__).resolve().parents[2] / "kontexa"
    if not checkout.is_dir():
        pytest.skip("Needs paired Kontexa")
    gateway, backend, _ = _setup(session, evidence)
    with gateway._make_server("127.0.0.1", 0) as server:
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            def doctor(*args, **env):
                return subprocess.run(["node", "bin/kontexa.js", "doctor", *args, "--gateway",
                    f"http://127.0.0.1:{server.server_port}"], cwd=checkout,
                    env={"PATH": os.environ["PATH"], **env}, capture_output=True, text=True, timeout=10)
            assert doctor().returncode == 0
            rejected = doctor(OPENAI_API_KEY="fixture-only")
            assert rejected.returncode != 0 and "fixture-only" not in rejected.stderr
            assert not backend.calls
        finally:
            server.shutdown()
            thread.join(5)


@pytest.fixture
def held_call(session, evidence, monkeypatch):
    """One held model call and a signer enrolled as bob."""
    from types import SimpleNamespace
    from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
    from kognita.canonical import canonical_json
    from kognita.models import Approval, RunRecord
    from test_approval_continuation import _hold
    gateway, backend, headers = _setup(session, evidence)
    headers.update(principal="alice", purpose="COLLABORATION")
    headers["x-kognita-governance"] = "required"
    headers["run_id"] = json.loads(gateway.handle("POST", "/v1/runs", headers, b"{}", session=session).body)["runId"]
    _hold(session, "model_call")
    held = gateway.handle("POST", PATH, headers, _body("hello"), session=session)
    aid = json.loads(held.body)["governance"]["approvalId"]
    key = Ed25519PrivateKey.generate()
    monkeypatch.setenv("KOGNITA_APPROVER_KEYS", json.dumps({"bob": key.public_key().public_bytes_raw().hex()}))
    run = session.get(RunRecord, headers["run_id"])

    def decide(raw=None, **changes):
        request = dict(action="read", actor="bob", approvalId=aid, runId=run.id, checkpoint="current")
        request.update(changes)
        signed = canonical_json({"domain": "kognita.model-approval", **request}).encode()
        request["signature"] = key.sign(signed).hex()
        body = json.dumps(raw(request) if raw else request).encode()
        return gateway.handle("POST", "/v1/model-approvals", {}, body, session=session).status

    assert decide() == 200
    return SimpleNamespace(decide=decide, run=run, approval=session.get(Approval, int(aid)), backend=backend)


def test_model_decision_requires_an_exact_request(held_call):
    decide, checkpoint = held_call.decide, held_call.run.continuation_hash
    for raw in (lambda r: [r], lambda r: {**r, "extra": "x"}, lambda r: {**r, "signature": None},
                lambda r: {k: v for k, v in r.items() if k != "actor"}):
        assert decide(raw) == 403
    for changes in (dict(action="confirm"), dict(action=""), dict(actor=" bob"), dict(approvalId="x"),
                    dict(approvalId="\u0661"), dict(approvalId="9" * 19), dict(approvalId="999"),
                    dict(runId="missing"), dict(checkpoint=checkpoint),
                    dict(action="confirm", checkpoint=checkpoint),
                    dict(action="grant"), dict(action="grant", checkpoint="0" * 64),
                    dict(action="reject"), dict(action="reject", checkpoint="0" * 64)):
        assert decide(**changes) == 403, changes
    assert held_call.approval.status.value == "PENDING"
    assert decide(action="grant", checkpoint=checkpoint) == 200


def test_model_decision_requires_the_stored_checkpoint(session, held_call, monkeypatch):
    """Each altered checkpoint is refused by its own check, not only by its digest."""
    from kognita import canonical as module, tools
    run, decide = held_call.run, held_call.decide
    original = run.continuation_hash
    payload = tools._load_continuation(session, original)
    sent = payload["_gateway_headers"]
    stored, digest = {}, module.canonical_hash
    monkeypatch.setattr(tools, "_load_continuation", lambda _session, _digest: stored["payload"])

    def refused(changes, *, rehash=True):
        stored["payload"] = {**payload, **changes}
        # Pretend the altered checkpoint has the recorded digest, unless the digest is under test.
        monkeypatch.setattr(module, "canonical_hash", lambda value: original
                            if rehash and value is stored["payload"] else digest(value))
        return decide() == 403

    assert not refused({})
    assert not refused({"note": "unrelated"})
    assert refused({"note": "unrelated"}, rehash=False)
    for changes in ({"kind": "tool"}, {"approval_id": payload["approval_id"] + 1},
                    {"decision_id": payload["decision_id"] + 1}, {"envelope_hash": "0" * 64},
                    {"_gateway_binding": "0" * 64},
                    {"_gateway_headers": {**sent, "x-kognita-governance": "optional"}},
                    {"_gateway_headers": {**sent, "run_id": "other"}}):
        assert refused(changes), changes
    run.continuation_hash = None
    session.flush()
    assert decide() == 403
    assert not held_call.backend.calls


def test_two_signature_model_approval_is_not_decided_here(session, held_call):
    from kognita.vocabulary import ApprovalStatus
    held_call.approval.confirmation_status = ApprovalStatus.PENDING
    session.flush()
    assert held_call.decide() == 403


def test_an_enrolled_approver_cannot_share_an_agent_name(session, held_call):
    from fixtures.agents import register
    register(session, name="BOB", owner_exec="owner")
    assert held_call.decide() == 403
    assert held_call.decide(action="grant", checkpoint=held_call.run.continuation_hash) == 403
