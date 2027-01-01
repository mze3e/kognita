"""Explicit local bridge for corpora indexed before the Kognos cutover."""
from dataclasses import dataclass

from kognita.protocols import Embedder, VectorIndex


@dataclass(frozen=True)
class KognosRanking:
    """Keep the existing embedding space while moving hybrid scores to Kognos."""
    embedder: Embedder

    @property
    def dimension(self):
        return self.embedder.dimension

    @property
    def model(self):
        return self.embedder.model

    def embed(self, text):
        return self.embedder.embed(text)

    def embed_many(self, texts):
        return self.embedder.embed_many(texts)

    scorer_name = "kognos.hybrid"

    def score_authorized_passages(self, query, vector, passages):
        from kognos.ranking import score_passages
        rows = list(passages)
        try:
            return score_passages(query, vector, rows, numpy_compat=True)
        except ValueError:
            # Legacy stores may contain broken float32 blobs. Keep lexical
            # retrieval for those rows. Invalid query embeddings still fail.
            return score_passages(query, vector, rows, damaged="lexical", numpy_compat=True)


def parse_passages(path, *, document):
    """Adapt Kognos source coordinates before Kognita classifies any text."""
    from dataclasses import asdict
    from kognita.exceptions import KognitaError
    from kognita.ingest import Passage, SectionLocator
    from kognos.documents import DocumentError, parse_document

    try:
        sections = parse_document(path, document=document)
    except DocumentError as exc:
        raise KognitaError("Kognos could not verify document sections") from exc
    return [Passage(item.text, SectionLocator(**asdict(item.locator)), item.level, item.document_context)
            for item in sections]


@dataclass(frozen=True)
class SnapshotRanking(KognosRanking):
    """Read one prebuilt scoring generation. Kognita keeps its source ledger."""
    path: str
    scorer_name = "kognos.sqlite.hybrid"

    def _store(self):
        from kognos.passage_store import PassageStore
        return PassageStore(self.path, self.model, self.dimension)

    def score_authorized_passages(self, query, vector, passages):
        from kognos.passage_store import passage_key
        return self._store().score(query, vector, (passage_key(*row) for row in passages),
                                   numpy_compat=True)


def export_snapshot(session, destination, *, embedder):
    """Copy one committed corpus into a new scoring generation, without changing source rows.

    The deployment owner runs this offline for the entire database. Do not
    expose this function as a request operation. Use a fresh read session.
    """
    from sqlmodel import select
    from kognita.models import KnowledgeItem
    from kognos.passage_store import PassageStore

    if session.new or session.dirty or session.deleted:
        raise ValueError("Use a clean source session")
    store = PassageStore(destination, embedder.model, embedder.dimension)

    def rows():
        statement = select(
            KnowledgeItem.title, KnowledgeItem.body, KnowledgeItem.embedding,
            KnowledgeItem.embedding_model, KnowledgeItem.embedding_dim,
        ).order_by(KnowledgeItem.id).execution_options(yield_per=256)
        result = session.exec(statement)
        try:
            for item in result:
                if item.embedding is not None and (item.embedding_model != store.model
                        or item.embedding_dim != store.dimension):
                    raise ValueError("Reindex with the selected model before migration")
                yield item.title, item.body, item.embedding
        finally:
            result.close()
    return store.build(rows())


def check_parity(session, reader: SnapshotRanking, queries, *, zone, ceiling=None, use_case="",
                 top_k=None, min_score=None, reference_index: VectorIndex | None = None):
    """Compare the existing consumer's ordered results offline for one serving scope.

    Run on a stationary copy with the same deterministic local embedder.
    Return only counts. A mismatch stops the check at its one-based position.
    """
    from kognita.retrieval import retrieve

    if isinstance(queries, (str, bytes)):
        raise ValueError("Expected a collection of queries")
    counts = []
    for number, query in enumerate(queries, start=1):
        if not isinstance(query, str) or not query.strip():
            raise ValueError(f"Invalid parity query {number}")
        scope = dict(zone=zone, ceiling=ceiling, use_case=use_case)
        if top_k is not None:
            scope["top_k"] = top_k
        if min_score is not None:
            scope["min_score"] = min_score
        # An explicit index overrides the embedder's scorer. Use it only on
        # the reference side so the candidate always reads the generation.
        expected = retrieve(session, query, embedder=reader.embedder, index=reference_index, **scope)
        actual = retrieve(session, query, embedder=reader, **scope)
        if expected != actual:
            raise ValueError(f"Retrieval mismatch at query {number}")
        counts.append(len(actual))
    if not counts or not any(counts):
        raise ValueError("Include at least one matching query for this scope")
    return tuple(counts)


@dataclass(frozen=True)
class SearchSample:
    """An offline rehearsal for a serving scope and its retrieval settings."""
    zone: str
    queries: tuple[str, ...]
    ceiling: object = None
    use_case: str = ""
    top_k: int | None = None
    min_score: float | None = None
    reference_index: VectorIndex | None = None


def prepare_snapshot(session, destination, *, embedder, samples):
    """Expose a new generation only after every supplied scope passes parity.

    Use a stationary offline corpus and a deterministic, local base embedder.
    The caller owns selection and retirement of generations.
    """
    import os
    from pathlib import Path
    from tempfile import TemporaryDirectory

    if callable(getattr(embedder, "score_authorized_passages", None)):
        raise ValueError("Compare against the original embedder")
    scopes = tuple(samples)
    if not scopes:
        raise ValueError("Provide at least one serving scope")
    target = Path(destination).absolute()
    with TemporaryDirectory(dir=target.parent) as work:
        staged = Path(work) / "candidate.sqlite"
        export_snapshot(session, staged, embedder=embedder)
        reader = SnapshotRanking(embedder, str(staged))
        for scope in scopes:
            check_parity(session, reader, scope.queries, zone=scope.zone, ceiling=scope.ceiling,
                         use_case=scope.use_case, top_k=scope.top_k, min_score=scope.min_score,
                         reference_index=scope.reference_index)
        os.link(staged, target)
    return SnapshotRanking(embedder, str(target))
