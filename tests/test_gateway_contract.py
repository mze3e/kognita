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
