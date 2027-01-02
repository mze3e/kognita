"""Knowledge-item fixtures for governed Kognos ranking tests."""
from __future__ import annotations
from datetime import datetime
from typing import Any, Sequence
from sqlmodel import Session
from kognita.models import KnowledgeItem
from kognita.vocabulary import Classification
from kognita.canonical import item_content_hash
from kognita._passages import entitled_items
from kognita._passages import retrieve as _retrieve
from kognita_kognos.ranking import KognosRanking, SnapshotRanking


def retrieve(session, query, *, embedder, **kwargs):
    if not callable(getattr(embedder, "score_authorized_passages", None)):
        embedder = KognosRanking(embedder)
    return _retrieve(session, query, embedder=embedder, **kwargs)


def index_item(
    session: Session,
    *,
    title: str,
    body: str,
    embedder: Embedder,
    kind: str = "DOCUMENT",
    classification: Classification = Classification.C1,
    zones: Sequence[str] = (),
    source_label: str = "",
    published_at: datetime | None = None,
    index: Any = None,
    document_ref: str = "",
    page: int | None = None,
    section_path: Sequence[str] = (),
    char_start: int | None = None,
    char_end: int | None = None,
    block_char_start: int | None = None,
    block_char_end: int | None = None,
    bbox: dict[str, Any] | None = None,
    classification_rule: str = "",
) -> KnowledgeItem:
    """Embed and store one item with the attributes entitlement is decided on.

    ``index``, when given, records the same embedding bytes in the vec table.
    """
    from kognita.embedding import to_bytes
    from kognita.models import utcnow

    vector = embedder.embed(f"{title} {body}")
    item = KnowledgeItem(
        title=title,
        body=body,
        kind=kind,
        classification=classification,
        classification_rule=classification_rule,
        zones=list(zones),
        source_label=source_label,
        document_ref=document_ref,
        page=page,
        section_path=[str(part) for part in section_path],
        char_start=char_start,
        char_end=char_end,
        block_char_start=block_char_start,
        block_char_end=block_char_end,
        bbox=bbox,
        embedding=to_bytes(vector),
        embedding_dim=embedder.dimension,
        embedding_model=embedder.model,
        published_at=published_at or utcnow(),
    )
    session.add(item)
    session.flush()
    if index is not None:
        if item.id is None or item.embedding is None:
            raise RuntimeError(
                "index_item could not record the embedding in the vec index"
            )
        index.upsert(item.id, item.embedding)
    return item

