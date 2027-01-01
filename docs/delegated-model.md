# Delegated model calls

For non-streaming chat completions set the HTTP header
`X-Kognita-Governance: required`. Send the bound `principal`, `agent_name`,
`agent_credential`, `purpose`, `delegation_id` and existing `run_id`.
The grant and delegation must cover the model. Keep provider credentials
at the gateway and restrict the workload's egress to the gateway.

Check for the same response header, a successful HTTP status and a
`governance` object with `outcome` equal to `ALLOW`, nonempty `citations`,
`decisionId` and `evidenceId`. The gateway supplies these from the recorded
decision and its latest policy evidence. A hold returns HTTP 403 with
the approval ID and expiry. Failure to record evidence cannot authorize
delivery. The unmodified provider response alone is insufficient.

The paired HTTP test exercises the real Kontexa client and Kognita
gateway with a fixture provider. It starts from a previously opened run.
For a new delegation, first open the run as described below. For a recorded
`HUMAN_APPROVAL` hold, suspend the call and use the [operator workflow](model-approvals.md)
at `POST /v1/model-approvals`. The operator reads the checkpoint and grants
or rejects the request. A grant does not call the provider. Resume with the
original request, workload identity and run. Reconcile uncertain delivery
before retrying. Ordinary denials cannot be resumed as holds.

The HTTP listener requires the governance header for delegated calls by
default, including before the first run exists. POST an empty JSON object
to `/v1/runs` with the same credentials and no run ID to open or retrieve
the delegation's persistent budget. Provider redirects are refused.

A separate legacy deployment may explicitly set
`ClientConfiguration(standalone_http=True, ...)`. It cannot create runs
or accept the governed protocol. A delegation that already has a run is
refused without that run on every listener, so a second listener on the
same store cannot continue past a paused or spent budget. Use separate authority stores and
credentials for standalone deployments. The Python session and injected
run interfaces are trusted host APIs and must never be caller-controlled.
