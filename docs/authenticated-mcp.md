# Private MCP tool servers

Configure a backend in the MCP root configuration with a name, an HTTPS
URL ending in /mcp and a credential_env variable named KOGNITA_MCP_ plus
an uppercase identifier. Loopback HTTP is available for isolated local
testing. Use a different 32-byte random bearer credential per backend,
encoded in lowercase hexadecimal. Keep it in the proxy and tool host only.
The network must allow access from the proxy alone.

Calls require a governed workload identity, a live bound run, delegation,
principal and purpose. The proxy builds params._meta.kognita from admitted
identity and persisted decision data. It discards caller metadata. The
backend authenticates the proxy before reading these fields. Tool output
passes through ordinary field minimization before the proxy attaches
decision and evidence references. Only stateless tools/call is supported.
Configure the allowlist explicitly. Discovery, native tool migration and
network isolation remain separate.

## What a reply may contain

Only text and structured JSON are delivered. Images, embedded resources,
control characters and undecodable bytes are refused with
S5-UNSUPPORTED-CONTENT. The tool host may label a reply in
_meta.kognita.classification. That label is a floor: the proxy also
classifies the text and uses the more sensitive result.

A reply above C1 is withheld unless the approved deployment sets
client_data on the tool permission. C3 is always withheld, and a lower
run ceiling applies as well. The refusal and its evidence cite the rule
and never the content. Pattern classification cannot recognize every
sensitive text, so the host must label its material.

## Calls that need approval

A held call returns HUMAN_APPROVAL with its decision, evidence and approval
IDs. The tool host is not contacted. An exact retry in the same run returns
the same approval and opens no other. The hold covers one request, run, tool
host address and proxy identity configuration. A change to any of them needs
its own approval.

An operator with an enrolled Ed25519 key POSTs to /v1/tool-approvals. The
fields, signature and steps match docs/model-approvals.md, with domain set
to kognita.tool-approval. The summary names the tool and omits arguments,
so inspect the original request in trusted operator storage first. The
Python grant API needs the same signature.

After the grant the workload sends the same call again. Current policy,
credentials and run controls apply first. The proxy then spends the approval
before it contacts the tool host, so one approval releases one call. A lost
reply leaves it spent and later retries are refused. Reconcile the effect
and open a new run before another attempt. One active checkpoint per run is
supported, so a second held request replaces the first.

The field policy also applies to model replies. An agent that calls tools
needs choices.message.tool_calls.id, .type, .function.name and
.function.arguments in its approved field_allowlist.
