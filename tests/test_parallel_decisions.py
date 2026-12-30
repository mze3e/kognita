import json
import threading
from concurrent.futures import ThreadPoolExecutor
from sqlmodel import Session
from test_deployment_boundary import deployment, _legacy_workload_credentials, REQUIRED, RunRecord, PATH


def test_parallel_human_grants(deployment, monkeypatch):
    from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
    from kognita.canonical import canonical_json
    from test_approval_continuation import _hold
    gateway, backend, post = deployment
    with Session(gateway.engine) as session:
        _hold(session, "model_call")
        session.commit()
    rid = json.loads(post("/v1/runs", **REQUIRED)[1])["runId"]
    aid = json.loads(post(PATH, run_id=rid, **REQUIRED)[1])["governance"]["approvalId"]
    with Session(gateway.engine) as session:
        checkpoint = session.get(RunRecord, rid).continuation_hash
    key = Ed25519PrivateKey.generate()
    monkeypatch.setenv("KOGNITA_APPROVER_KEYS", json.dumps({"bob": key.public_key().public_bytes_raw().hex()}))
    packet = dict(action="grant", actor="bob", approvalId=aid, runId=rid, checkpoint=checkpoint)
    packet["signature"] = key.sign(canonical_json({"domain": "kognita.model-approval", **packet}).encode()).hex()
    barrier = threading.Barrier(6)
    def decide(_):
        barrier.wait(timeout=10)
        return gateway.handle("POST", "/v1/model-approvals", {}, json.dumps(packet).encode()).status
    with ThreadPoolExecutor(6) as pool:
        assert sorted(pool.map(decide, range(6))) == [200] + [403] * 5
    assert not backend.calls
    assert post(PATH, run_id=rid, **REQUIRED)[0] == 200
    assert len(backend.calls) == 1
