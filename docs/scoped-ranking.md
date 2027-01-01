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
a paid provider. For a custom local index, pass
`reference_index=existing_index` and the actual `top_k` and `min_score`
to `check_parity` or `SearchSample`. The reference lookup uses that index.
The candidate lookup always reads the Kognos generation. A mismatch
leaves the proposed destination absent. At cutover, omit `index` from
serving calls so it cannot override the snapshot scorer. Keep the original reader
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

## Integration order and rollout holds

Use the existing PR bases in order. Recheck the combined tree and the
pinned cross-repository jobs after any rebase. The following is a source
integration plan. A merge alone makes no deployment or package switch.

1. Land **kognita-ontologies #5** before Kognos #16. Its converter tests
   accept ordered lists and tuples. The shared order note lives on the
   coverage branch to avoid conflicting README additions. Start Kognos
   at #14, then integrate #16 and #17. The separate search branch
   follows #14, #15, #18 and **#19**, in that order. #19 batches SQLite
   reads and restores repeated positions before scoring.
2. Keep the Kontexa stack in adjacent order from #7 through #17. In
   particular, integrate #7, #8, #9 and #10 in sequence where the same
   patches have different commit IDs. Check both parents of #14.
3. Integrate Kognita #185 first. The search branch follows #188, #207
   and **#209**. #209 exercises Kognos #19. The connected branch follows
   #187, #192, #193, #194, #195, #199 and #204. Keep #191's knowledge
   boundary decision and the independent #205 policy work in the
   cumulative check.
4. On the assurance branch integrate Kognita #189, #190 and #196 before
   #200 and the domain stack. The domain order is #197, #198, #201,
   #202, #203, #206 and #208. Integrate kognita-ontologies #4, #6, #7
   and **#8** in sequence. #8 stages the banking rehearsal. Integrate
   **Kognita #210** after #208 and ontology #8. Check both the inventory
   and the comparison of decisions and citations. Keep the pinned public
   inputs until replacement commits have passed both jobs.

### Before retiring native search

* Keep the existing APIs for Eastwind while it pins Kognita 0.9.0. Its
  proposal does not migrate the application. Require a separately reviewed
  exercise of import, indexing, retrieval, broker answers, continuation,
  source links and rollback in that application before removing any API.
* For each custom index, compare the old consumer's real index, scopes,
  cutoffs and limits with a staged reader. Retain the old route on any
  mismatch. Verify ordering, displayed scores, source IDs and locators.
  Reopen the file in a fresh process. A serving call with an explicit
  index still takes precedence over the generation.
* The generation stores scoring inputs only. Preserve the Kognita ledger.
  Demonstrate fresh generation creation, deletion and retirement of obsolete
  copies, filesystem support for hard links and a rollback using the same
  embedding model and source corpus. Keep native search until all affected
  consumers and the deployment owner have completed these checks.

### Before moving the live banking pack

Ontology #8 is an offline ten-rule preview. Never activate it as the
complete pack. Keep all sixteen bundled rules in force. The remaining
six are contact frequency, KYC onboarding, suitability reports, client
communication, communication content and AI disclosure. They depend on
the count window, human workflows or delivery-time checks. Require all
six plus existing scenarios and citation parity in the candidate package.
Wait for the owner's package release approval, then coordinate one switch
with the original complete pack available for rollback. Do not maintain
two active copies.

### SQLite concurrency check

Before expanding parallel traffic, run the unchanged 24-call HTTP
overlap test on a file-backed database on the intended host.

```sh
python -m pytest -q tests/test_proxy_overlap.py
```

An intermittent HTTP 503 with SQLite reporting a locked database was
observed on both the prior combined tree and the search migration tree.
In ten alternating, fresh-process runs per tree on one Linux host, three
baseline runs and four migration runs had a failure. The 24 calls per run
produced eight baseline and five migration HTTP 503 responses. A local
SQLAlchemy timing observer recorded five-second SQLite writer waits. The
same core and test files ran in both trees. These observations establish a
pre-existing contention limit on that host, not its cause elsewhere. An isolated pass
does not establish capacity. Hold parallel rollout if any response or
completion record is missing. Check completion evidence before considering
a retry. Keep the existing separate mounted-write conditions in ADR 0009.
