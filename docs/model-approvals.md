# Delegated model approval

For a governed model call with a bound run ID, HTTP 403 with a recorded
HUMAN_APPROVAL identifies a hold. Only a trusted operator with an enrolled
Ed25519 key may read its summary or decide through this API. Keep the key
outside the workload. Use a trusted connection and do not log signed bodies.

POST JSON to /v1/model-approvals with string fields action, actor, approvalId,
runId, checkpoint and signature. Sign the UTF-8 Kognita canonical JSON of
those fields excluding signature, plus domain set to kognita.model-approval.
Encode the signature as hexadecimal. Send no workload headers.

1. Sign action read with checkpoint set to current. Check the requester,
   model, purpose, expiry and decision. Inspect the original request in
   trusted operator storage and verify the returned continuation digest
   before deciding. The summary omits prompts and credentials.
2. Sign a fresh grant or reject with that exact checkpoint. A decision
   records the human identity. It never contacts a provider. Multi-signature
   approvals require the existing separate operator flow.
3. Retry the original model call with the same run and workload identity.
   The gateway rechecks policy and atomically spends a live approval. Stop
   on uncertain delivery and reconcile evidence before another attempt.

One active checkpoint per run is supported. Serialize holds. A new held
request can supersede the run's previous checkpoint. Keep the Python
operator surface isolated from agents. The HTTP signature requirement
does not secure direct access to that trusted process or database.

New governed model holds bind the run into the recorded decision. The Python
grant API also verifies the human signature on the current checkpoint. A
signed read is repeatable while the checkpoint is current. It discloses
the same review metadata and grants no authority. Protect signed reads and
do not expose the operator channel to workloads. Reconcile older pending
approvals before enabling the new deployment.
