# ADR 0009. Govern connected knowledge through Kognita

**Status** Accepted. Supersedes [ADR 0008](0008-remove-the-graph-engine.md). Native search modules `kognita.ingest`, `kognita.retrieval`, and `kognita.vectors` are removed; Kognos owns search and parsing.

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

Existing search integrations must migrate to Kognos and supply a ranker or mount. Kognita retains authorization and pinned retrieval evidence.

Kognita can retain sensitive material in governed checkpoints. Protect
the checkpoint store as client data. The standards checker compares
chain-bound submissions and legacy records. It cannot establish the
provenance of all material copied from outside those records. Review
source provenance before promoting any passage to a standard.

Existing knowledge rows remain governed by Kognita, while parsing and ranking
run in Kognos behind the authorization boundary. Consumers migrating to Kognos
must verify classification inheritance, revocation, citations, recovery and
evidence. Eastwind remains a separate consumer with its own approval and
dependency constraints.

### Deployment limits under review

Use file-backed SQLite evidence for mounted writes. Postgres-backed
mounted writes are unsupported. Keep parallel writes disabled until the
deployment passes independent concurrent HTTP verification. Require one
settled completion per approved apply and reconcile any pending release
against the vault before retrying. The local concurrency test covers one
writer and four simultaneous reads. It cannot establish crash durability
on a network filesystem or after power loss.

A policy denial may occur before a submitted note enters the checkpoint
store. The standards checker cannot identify all such rejected material
or arbitrary copies from external vaults. Keep promotion of material from
these sources blocked until provenance and independent review cover it.
