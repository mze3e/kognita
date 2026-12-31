# Using Kognos for document parsing and ranking

This optional migration path keeps the existing knowledge rows and embedding
space. Install the matching Kognos package with its document extra. Select
the parser and ranker in trusted application code.

```python
from kognita.embedding import HashingEmbedder
from kognita.ingest import ingest
from kognita.broker import ask
from kognita_kognos.ranking import KognosRanking, parse_passages

ranking = KognosRanking(HashingEmbedder())
items = ingest(session, path, zones=zones, parser=parse_passages, embedder=ranking)
answer = ask(session, question, envelope, pack=pack, embedder=ranking,
             evidence=evidence, purposes=purposes, run=run)
```

Use the same embedding model and dimension that produced the stored vectors.
Supply the same ranker on continuation. An explicit vector index retains
the legacy ranking path. Keep the existing ingestion transaction boundary.

Kognos returns source coordinates from its snapshot. Kognita applies section
classification floors before storing records. The broker checks permission,
zone, classification and revocations before giving passage text to the local
scorer. The scorer returns numbers in input order. Admission, minimization
and evidence remain in Kognita.

This bridge does not move existing rows into a vault. Keep the compatibility
path until all consumers, including Eastwind, can use the replacement.

## Migrate scoring to an offline SQLite generation

Keep the authoritative source ledger and evidence in Kognita. This opt-in
path moves the scoring copy to a local Kognos database. It still reads the
original rows to apply current permissions, construct exact content keys and
return citations. It does not reduce source storage or replace the legacy API.

1. Finish ingestion and commit. Pause imports, updates and reindexing.
2. From an offline owner process, open a fresh read session for **one**
   approved corpus. The export includes the whole database, including
   restricted rows. Store it under the same access and retention controls.
3. Build at a fresh path, compare ordered results and locators in each
   serving scope and then configure readers to use that path.

```python
from sqlmodel import Session
from kognita_kognos.ranking import export_snapshot, SnapshotRanking

with Session(engine) as source:
    count = export_snapshot(source, destination, embedder=embedding_model)
reader = SnapshotRanking(embedding_model, str(destination))
answer = ask(session, question, envelope, pack=pack, embedder=reader,
             evidence=evidence, purposes=purposes, run=run)
```

Use the same reader on continuation. Supplying an explicit vector index
selects that index instead. Build a new generation after changes. A new or
edited passage missing from the selected file causes scoring to fail.
To roll back, select the previous compatible generation or the original
embedder explicitly. Retire old copies under the same deletion policy as
the source. Use the live store for corpora requiring immediate erasure
across copies until deployment automation includes snapshot retirement.

### Rehearse the consumer switch

Kognita's native import and search are temporary compatibility paths. Keep
the same `KnowledgeItem` IDs, source records and `index_item` calls during
the migration. Run the following on a fixed offline copy for each serving
scope with the same deterministic local embedder.

```python
from kognita_kognos.ranking import check_parity

counts = check_parity(session, reader, ["daily limit", "monthly limit"], zone="SG")
```

This compares the default top results in order, including scores as displayed,
source details and location fields. Include representative queries with hits.
An empty scope cannot demonstrate parity. A mismatch stops the rehearsal.
The helper runs retrieval twice. Do not use it to serve requests, or with
a paid provider. Applications with custom indexes or nondefault cutoffs
need their own comparison using those settings. Keep the original reader
until each consumer passes its own checks.

### Prepare a generation for a consumer

Use the original deterministic local model on a stationary database. Pass
the application's actual scopes, limits and cutoffs. Include a query with
hits in every sample. The target must be new and support local hard links.

```python
from kognita_kognos.ranking import SearchSample, prepare_snapshot

with Session(engine) as source:
    reader = prepare_snapshot(
        source, destination, embedder=embedding_model,
        samples=[SearchSample("SG", ("daily limit", "monthly limit"), top_k=5)],
    )
```

Only a successful comparison of every supplied sample exposes the new file.
This checks the chosen examples, not every possible query. Select the
returned reader for `ask` and `retrieve`, or reopen it with `SnapshotRanking`
in another process. The governed-agent scaffold's `search.py` demonstrates
this transition. Source IDs, classification, citations, evidence and source
retirement still depend on the Kognita ledger. Keep native imports, retrieval
and custom index compatibility until all consumers have migrated, including
the separately pinned Eastwind application. No automatic cutover occurs.
