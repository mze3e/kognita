"""Explicit local bridge for corpora indexed before the Kognos cutover."""
from dataclasses import dataclass

from kognita.protocols import Embedder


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
