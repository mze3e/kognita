# Using Kognos for document parsing and ranking

Native Kognita search, vector indexes and document ingestion have been removed. Kognos owns document parsing and search. Configure `kognita_kognos.Mount` for a connected vault and run `kognita serve --mcp --root-config config.json`. Follow the [mount guide](kognos.md) for configuration; do not expose a second HTTP endpoint. Keep scope and grant configuration in trusted application code.

For existing authorized `KnowledgeItem` rows, use `KognosRanking` with the same embedder that created their embeddings. `export_snapshot` creates a scoring snapshot and `SnapshotRanking` reads it. `prepare_snapshot` validates the snapshot against Kognos scoring before publication. The offline owner must protect each snapshot as the complete corpus, including restricted content, and retire old generations under the source retention policy. Request-time filtering does not protect exported files. Use `parse_passages` to obtain Kognos document sections and apply your own classification and storage rules.

The broker authorizes first, filters candidates by zone, classification and revocation, then sends authorized passages to the configured scorer. It records pinned evidence for replay and reconstruction. A missing or failing scorer fails closed. The policy decision and evidence replay need no network or API key.
