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
