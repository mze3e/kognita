"""Signed operator decisions on one held call. The agent cannot decide."""
from __future__ import annotations

_FIELDS = {"action", "actor", "approvalId", "runId", "checkpoint", "signature"}


def _decide_hold(session, headers, request, *, domain, held, summary, evidence):
    """Read, grant or reject the hold a run points at. ``None`` means refused.

    A human signs the action and the exact checkpoint. ``held`` says whether the
    continuation belongs to this ingress. Nothing here calls a provider or tool.
    """
    from sqlalchemy import update
    from kognita.approvals import ApprovalError, _verify_human, grant, reject
    from kognita.canonical import canonical_hash, canonical_json
    from kognita.models import Approval, RunRecord
    from kognita.tools import _load_continuation
    from kognita.vocabulary import ApprovalStatus

    if (not isinstance(request, dict) or set(request) != _FIELDS or
            not all(isinstance(v, str) and v and v == v.strip() for v in request.values())
            or any(k in headers for k in ("agent_name", "agent_credential", "delegation_id"))
            or request["action"] not in ("read", "grant", "reject")
            or not request["approvalId"].isascii() or not request["approvalId"].isdigit()
            or len(request["approvalId"]) > 18):
        return None
    run = session.get(RunRecord, request["runId"], populate_existing=True)
    if not run or not run.continuation_hash:
        return None
    payload = _load_continuation(session, run.continuation_hash)
    aid = int(request["approvalId"])
    if (canonical_hash(payload) != run.continuation_hash or not held(payload, run)
            or payload.get("approval_id") != aid or aid not in run.approvals_pending):
        return None
    approval = session.get(Approval, aid, populate_existing=True)
    if (not approval or approval.decision_id != payload["decision_id"]
            or approval.envelope_hash != payload["envelope_hash"] or approval.confirmation_status is not None):
        return None
    signed = {k: request[k] for k in _FIELDS if k != "signature"}
    challenge = canonical_json({"domain": domain, **signed}).encode()
    actor = request["actor"]
    try:
        _verify_human(session, approval, actor, request["signature"], challenge)
        if request["action"] == "read":
            if request["checkpoint"] != "current":
                return None
            envelope = payload["envelope"]
            return dict(checkpoint=run.continuation_hash,
                status=approval.status.value, decisionId=str(approval.decision_id),
                requester=approval.requester_id, **summary(envelope),
                purpose=envelope.get("purpose"), expiresAt=approval.expires_at.isoformat())
        if request["checkpoint"] != run.continuation_hash or approval.status != ApprovalStatus.PENDING:
            return None
        claimed = session.execute(update(Approval).where(
            Approval.id == aid, Approval.status == ApprovalStatus.PENDING,
            Approval.envelope_hash == approval.envelope_hash,
        ).values(status=ApprovalStatus.PENDING).execution_options(synchronize_session=False))
        if claimed.rowcount != 1:
            return None
        session.refresh(run)
        if run.continuation_hash != request["checkpoint"]:
            return None
        decide = grant if request["action"] == "grant" else reject
        proof = {"signature": request["signature"]} if request["action"] == "grant" else {}
        decide(session, approval, approver_name=actor, evidence=evidence, **proof,
               correlation_id=payload["request_id"], now=evidence.clock())
        return {"status": approval.status.value}
    except ApprovalError:
        return None
