# ADR 0009. Govern connected knowledge through Kognita

**Status** Proposed for review. Supersedes [ADR 0008](0008-remove-the-graph-engine.md)
on acceptance. The graph engine and its optional dependencies remain removed.

## Decision

Kognos owns the vault, document parsing, knowledge indexes and relationship
notes. Kognita owns registered policies, institutional standards, identity,
authority, approval, evidence and release decisions. The optional
`kognita_kognos` adapter connects them. The decision engine must still
operate offline without importing Kognos or a model provider.

When connected, the workload reaches the MCP proxy. It has neither vault
filesystem access nor a second route to a tool server. Keep those controls
in the host deployment. A request cannot assign its own collection, zone,
classification ceiling or client. Restrict the searchable corpus before
ranking and reject ambiguous grants. The direct server must refuse a
connected vault. Separate vaults when clients need independent availability
or timing isolation.

A verifier independent of the requester and agent signs the relationship
content, scope and expiry. Proposing and applying each require a separate
human approval. The verifier may sign the independent approval as well.
Validate enrolled identities against the human directory. Recheck live
authority before committing. Only a proven cancellation before commitment
permits fresh authorization. An ambiguous write stays blocked until the
operator reconciles the ledger, vault and evidence.

## Consequences

Kognita can retain sensitive material in governed checkpoints. Protect
the checkpoint store as client data. The standards checker compares
chain-bound submissions and legacy records. It cannot establish the
provenance of all material copied from outside those records. Review
source provenance before promoting any passage to a standard.

The existing knowledge rows and search API are temporary. Migrate parsing
and ranking behind the authorization boundary first. Move consumers and
verify classification inheritance, revocation, citations, recovery and
evidence before removing that API. Eastwind remains a separate consumer
with its own approval and dependency constraints.
