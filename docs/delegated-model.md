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
Run creation and the human decision API are separate work.
