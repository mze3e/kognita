"""Governed retrieval — entitlement first, scoring second.

The ordering is the whole design. Filtering happens in SQL *before* anything is
embedded or scored, so an item outside the caller's zone or above their
classification ceiling is never compared, never ranked, and cannot surface
through a relevance score. Filtering after retrieval would mean the ranking had
already seen it — and a top-k that quietly drops entries is a leak of the fact
that they exist.

Every search emits a ``RETRIEVAL`` evidence event recording what was asked, how
large the entitled candidate set was, and which items came back.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import datetime
from typing import Any, Sequence

from sqlmodel import Session, select

from kognita.canonical import canonical_hash
from kognita.embedding import lexical_overlap
from kognita.evidence import EvidenceWriter
from kognita.models import KnowledgeItem, Revocation, as_utc, in_force, utcnow
from kognita.retention import RetentionStore
from kognita.protocols import Embedder
from kognita.vectors import NumpyVectorIndex
from kognita.vocabulary import (
    ActorType,
    Classification,
    EventType,
    at_or_below,
)

#: Weighting between semantic similarity and exact-term overlap.
SEMANTIC_WEIGHT = 0.6
LEXICAL_WEIGHT = 0.4
#: Below this, a hit is noise rather than an answer.
MIN_SCORE = 0.08
TOP_K = 5


def _span(start: int | None, end: int | None) -> list[int] | None:
    """A closed-open range, or nothing when either end is missing."""
    if start is None or end is None:
        return None
    return [start, end]


def item_content_hash(item: KnowledgeItem) -> str:
    """Hash of the item text a retrieval returned.

    The embedding is not part of the hash. A later edit of the title or body
    changes it; a re-index is caught by the embedding model recorded beside it.
    """
    return canonical_hash({"title": item.title, "body": item.body})


@dataclass(frozen=True)
class Retrieved:
    """One entitled, cited fragment."""

    id: int
    title: str
    snippet: str
    kind: str
    classification: Classification
    source_label: str
    published_at: datetime | None
    score: float
    document_ref: str = ""
    page: int | None = None
    section_path: tuple[str, ...] = ()
    char_start: int | None = None
    char_end: int | None = None
    block_char_start: int | None = None
    block_char_end: int | None = None
    classification_rule: str = ""
    warning: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "title": self.title,
            "snippet": self.snippet,
            "kind": self.kind,
            "classification": Classification(self.classification).value,
            "classification_rule": self.classification_rule,
            "source_label": self.source_label,
            "document": self.document_ref,
            "page": self.page,
            "section_path": list(self.section_path),
            "charspan": _span(self.char_start, self.char_end),
            "block_charspan": _span(self.block_char_start, self.block_char_end),
            "score": self.score,
            **({"warning": True} if self.warning else {}),
        }


def entitled_items(
    session: Session,
    *,
    zone: str,
    ceiling: Classification,
) -> list[KnowledgeItem]:
    """Items this caller may see at all — the candidate set, before any scoring.

    Fail-closed: an item with empty zones is not visible in any zone. An item
    with zones=['SG', 'HK'] is visible only in those zones.
    """
    items = session.exec(select(KnowledgeItem)).all()
    return [
        item
        for item in items
        if item.zones
        and zone in item.zones
        and at_or_below(item.classification, ceiling)
    ]


def _revoked_sources(session: Session, at: datetime) -> frozenset[str]:
    """Source values under an open revocation at ``at``."""
    return frozenset(
        str(row.value).strip()
        for row in in_force(session, Revocation, at)
        if row.dimension == "source" and str(row.value).strip()
    )


def _is_revoked_source(item: KnowledgeItem, revoked: frozenset[str]) -> bool:
    """An item whose document or source label is revoked is not a candidate."""
    if not revoked:
        return False
    names = {item.document_ref.strip(), item.source_label.strip()}
    if item.id is not None:
        names.add(str(item.id))
    names.discard("")
    return bool(names & revoked)


def passage_snippet(body: str, query: str) -> str:
    """The paragraph the query matched, not a fixed prefix of the body.

    Paragraphs are blank-line separated. The one with the greatest share of
    the query's tokens wins; a tie keeps the earlier paragraph. A body with
    no blank line is one passage, returned whole.
    """
    paragraphs = [part.strip() for part in re.split(r"\n\s*\n", body) if part.strip()]
    if not paragraphs:
        return body.strip()
    best = min(
        range(len(paragraphs)),
        key=lambda index: (-lexical_overlap(query, paragraphs[index]), index),
    )
    return paragraphs[best]


def _admit_retrieved(session: Session, item: KnowledgeItem, *, use_case: str,
                     evidence: EvidenceWriter | None, correlation_id: str) -> tuple[bool, bool]:
    """Run a FACT item through ``admit_fact``. Other kinds are unchanged.

    A FACT item that cannot be admitted is not returned. A warning means the
    use case asked for the stale value to be shown, not used quietly.
    """
    if str(item.kind).upper() != "FACT":
        return True, False
    import json
    from kognita.facts import _admit_observed
    try:
        body = json.loads(item.body)
    except (TypeError, ValueError):
        body = None
    if not isinstance(body, dict):
        body = {"value": item.body, "source": item.source_label, "data_type": item.kind or "FACT"}
    body.setdefault("data_type", item.kind or "FACT")
    if not body.get("source"):
        body["source"] = item.source_label
    admitted = _admit_observed(
        session, body, use_case=use_case, evidence=evidence,
        correlation_id=correlation_id or "retrieval",
        now=evidence.clock() if evidence is not None else None,
    )
    if not isinstance(admitted, dict):
        return False, False
    return True, admitted.get("warning") is True


def ceiling_for(is_admin: bool) -> Classification:
    """The classification ceiling a principal carries.

    Deliberately coarse in the core: a deployment with real roles supplies its
    own ceiling rather than a boolean.
    """
    return Classification.C3 if is_admin else Classification.C2


def retrieve(
    session: Session,
    query: str,
    *,
    zone: str,
    embedder: Embedder,
    evidence: EvidenceWriter | None = None,
    correlation_id: str = "",
    actor_id: str = "",
    actor_type: ActorType = ActorType.HUMAN,
    is_admin: bool = False,
    ceiling: Classification | None = None,
    index: Any = None,
    top_k: int = TOP_K,
    min_score: float = MIN_SCORE,
    use_case: str = "",
    run: Any = None,
    external: bool = True,
) -> list[Retrieved]:
    """Search the knowledge store within the caller's entitlement.

    Pass the task's ``run`` to retain content provenance across later tools.
    Documents are external by default; only a trusted internal corpus should
    set ``external=False``. C2/C3 results always mark client data.

    Items whose ``document_ref``, ``source_label`` or id is under an open
    ``source`` revocation are never candidates.
    """
    limit = ceiling if ceiling is not None else ceiling_for(is_admin)
    candidates = entitled_items(session, zone=zone, ceiling=limit)
    # A revoked source is excluded before scoring, whether or not the request
    # named it: revocation applies to what retrieval would return.
    revoked = _revoked_sources(session, utcnow())
    excluded = [item for item in candidates if _is_revoked_source(item, revoked)]
    if excluded:
        candidates = [item for item in candidates if not _is_revoked_source(item, revoked)]

    hits: list[Retrieved] = []
    ranked: list[tuple[KnowledgeItem, float]] = []
    selected: list[tuple[KnowledgeItem, float, bool]] = []
    scorer = getattr(embedder, "score_authorized_passages", None) if index is None else None
    scorer_name = (getattr(embedder, "scorer_name", "custom") if callable(scorer)
                   else getattr(index, "name", "custom") if index is not None else "numpy")
    if candidates:
        try:
            query_vector = embedder.embed(query)
            if callable(scorer):
                # The scorer can only see the already filtered snapshot. It
                # returns numbers, never source identities or replacement text.
                import math
                scores = list(scorer(query, query_vector, (
                    (item.title, item.body, item.embedding) for item in candidates)))
                if len(scores) != len(candidates) or any(
                        type(value) not in (int, float) or not math.isfinite(value) for value in scores):
                    raise ValueError("Invalid passage scores")
            else:
                vector_index = index if index is not None else NumpyVectorIndex()
                scored = vector_index.search(
                    query_vector,
                    [(item, item.embedding) for item in candidates],
                    top_k=len(candidates),
                )
                semantic_by_id = {id(item): score for item, score in scored}
                scores = [
                    SEMANTIC_WEIGHT * semantic_by_id.get(id(item), 0.0)
                    + LEXICAL_WEIGHT * lexical_overlap(query, f"{item.title} {item.body}")
                    for item in candidates
                ]
        except Exception:
            if evidence is not None:
                evidence.emit(session, correlation_id=correlation_id, event_type=EventType.RETRIEVAL,
                    actor_type=actor_type, actor_id=actor_id, classification=Classification.C1,
                    payload={"scorer": scorer_name, "outcome": "SCORING_FAILED", "returned_ids": [],
                             "candidate_count": len(candidates)})
            raise
        for item, score in zip(candidates, scores):
            if score >= min_score:
                ranked.append((item, score))
        ranked.sort(key=lambda pair: (-pair[1], pair[0].id or 0))

        for item, score in ranked[:top_k]:
            kept, warning = _admit_retrieved(
                session, item, use_case=use_case, evidence=evidence, correlation_id=correlation_id,
            )
            if not kept:
                continue
            selected.append((item, score, warning))

        hits = [
            Retrieved(
                id=item.id or 0,
                title=item.title,
                snippet=passage_snippet(item.body, query),
                kind=item.kind,
                classification=Classification(item.classification),
                source_label=item.source_label,
                published_at=as_utc(item.published_at),
                score=round(score, 4),
                document_ref=item.document_ref,
                page=item.page,
                section_path=tuple(item.section_path or ()),
                char_start=item.char_start,
                char_end=item.char_end,
                block_char_start=item.block_char_start,
                block_char_end=item.block_char_end,
                classification_rule=item.classification_rule,
                warning=warning,
            )
            for item, score, warning in selected
        ]

    if evidence is not None:
        returned = [(item, score) for item, score, _warning in selected]
        store = RetentionStore()
        items = []
        for item, _score in returned:
            content_hash = item_content_hash(item)
            store.retain_value(
                session,
                {"title": item.title, "body": item.body},
                kind="source",
                use_case=use_case,
                correlation_id=correlation_id,
            )
            items.append(
                {
                    "id": item.id or 0,
                    "content_hash": content_hash,
                    "embedding_model": item.embedding_model,
                    "classification": Classification(item.classification).value,
                    "classification_rule": item.classification_rule,
                    "source_label": item.source_label,
                    "document": item.document_ref,
                    "page": item.page,
                    "section_path": list(item.section_path or []),
                    "charspan": _span(item.char_start, item.char_end),
                    "block_charspan": _span(item.block_char_start, item.block_char_end),
                    "bbox": item.bbox,
                }
            )
        evidence.emit(
            session,
            correlation_id=correlation_id,
            event_type=EventType.RETRIEVAL,
            actor_type=actor_type,
            actor_id=actor_id,
            classification=Classification.C1,
            payload={
                "query": query,
                "zone": zone,
                "ceiling": Classification(limit).value,
                "candidate_count": len(candidates),
                **({"revoked_excluded": len(excluded)} if excluded else {}),
                "returned_ids": [h.id for h in hits],
                "items": items,
                "top_score": hits[0].score if hits else 0.0,
                "embedder": embedder.model,
                "scorer": scorer_name,
            },
        )
    if run is not None and hits:
        from kognita._isolation import _ingest
        writer = evidence or EvidenceWriter(session.get_bind())
        _ingest(session, run, writer, external=external,
                client_data=any(h.classification in (Classification.C2, Classification.C3) for h in hits),
                text="\n".join(item.body for item, _ in ranked[:top_k]),
                correlation_id=correlation_id)
    return hits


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


def reindex(session: Session, embedder: Embedder, *, index: Any = None) -> int:
    """Re-embed every item, e.g. after switching embedder. Returns how many.

    ``index``, when given, replaces each item's vec row so the previous
    vector does not stay in the KNN.
    """
    from kognita.embedding import to_bytes

    items = list(session.exec(select(KnowledgeItem)).all())
    staged: list[tuple[KnowledgeItem, bytes]] = []
    for item in items:
        staged.append((item, to_bytes(embedder.embed(f"{item.title} {item.body}"))))
    if index is not None and staged:
        dimension = len(staged[0][1]) // 4
        current = index.vector_dimension()
        if current is not None and current != dimension:
            index.reset()
    for item, blob in staged:
        item.embedding = blob
        item.embedding_dim = embedder.dimension
        item.embedding_model = embedder.model
        session.add(item)
        if index is not None and item.id is not None:
            index.upsert(item.id, blob)
    session.flush()
    return len(staged)


__all__ = [
    "Retrieved",
    "retrieve",
    "index_item",
    "reindex",
    "entitled_items",
    "ceiling_for",
    "item_content_hash",
    "passage_snippet",
    "MIN_SCORE",
    "TOP_K",
]
