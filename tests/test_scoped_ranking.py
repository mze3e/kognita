"""Use a real broker delegation through the optional scoring bridge."""
import pytest

from kognita.retrieval import index_item, retrieve
from kognita.vocabulary import Classification, Outcome
from kognita_kognos.ranking import KognosRanking
from test_run_binding_broker import _ask, _family, _index


def test_optional_ranker_sees_only_the_authorized_snapshot(session, evidence, monkeypatch):
    ranking = pytest.importorskip("kognos.ranking")
    _, _, env, run = _family(session, evidence)
    embedder = _index(session)
    for zone, label in (("GB", Classification.C1), ("SG", Classification.C3)):
        index_item(session, title="meeting notes", body="hidden material",
                   zones=[zone], classification=label, embedder=embedder)
    from kognita.models import Revocation
    from conftest import NOW
    index_item(session, title="meeting notes", body="withdrawn",
               zones=["SG"], source_label="withdrawn", embedder=embedder)
    session.add(Revocation(dimension="source", value="withdrawn", effective_from=NOW))
    session.flush()
    seen = []
    original = ranking.score_passages
    def observe(query, vector, passages, **kwargs):
        rows = list(passages)
        seen.append([body for _, body, _ in rows])
        return original(query, vector, rows, **kwargs)
    monkeypatch.setattr(ranking, "score_passages", observe)
    bridge = KognosRanking(embedder)
    from dataclasses import replace
    denied = _ask(session, evidence, replace(env, context={"_agent_credential": "invalid"}), run, bridge)
    assert denied.outcome == Outcome.DENY and not seen
    answer = _ask(session, evidence, env, run, bridge)
    assert answer.outcome == Outcome.ALLOW
    assert seen == [["meeting notes confidential fragment"]]
    baseline = retrieve(session, "meeting notes", zone="SG", embedder=embedder)
    actual = retrieve(session, "meeting notes", zone="SG", embedder=bridge)
    assert [hit.id for hit in actual] == [hit.id for hit in baseline]
    assert [hit.score for hit in actual] == pytest.approx([hit.score for hit in baseline])
    monkeypatch.setattr(ranking, "score_passages", lambda *args, **kwargs: [float("nan")])
    with pytest.raises(ValueError, match="Invalid passage scores"):
        retrieve(session, "meeting notes", zone="SG", embedder=bridge)


def test_real_parser_keeps_section_floors_and_offsets(session, tmp_path):
    pytest.importorskip("kognos.documents")
    pytest.importorskip("docling")
    from kognita.embedding import HashingEmbedder
    from kognita.exceptions import KognitaError
    from kognita.ingest import ingest
    from kognita.models import KnowledgeItem
    from kognita_kognos.ranking import parse_passages
    from sqlmodel import select

    path = tmp_path / "sections.html"
    source = "<h1>Restricted annex</h1>\r\n<p>Restricted. ana@example.org</p>\r\n<h2>Public note</h2><p>Details</p>"
    path.write_bytes(source.encode())
    options = dict(zones=["SG"], embedder=KognosRanking(HashingEmbedder()), parser=parse_passages)
    parent, child = ingest(session, path, **options)
    assert parent.classification == child.classification
    assert parent.classification in (Classification.C2, Classification.C3)
    assert source[child.char_start:child.char_end] == "Public note</h2><p>Details"
    assert child.section_path == ["Restricted annex", "Public note"]
    path.write_text("<p hidden>secret</p><p>visible</p>")
    with pytest.raises(KognitaError, match="Kognos"):
        ingest(session, path, **options)
    assert len(session.exec(select(KnowledgeItem)).all()) == 2


def test_scoring_failure_and_explicit_index_are_evidenced(session, evidence, monkeypatch):
    from sqlmodel import select
    from kognita.models import KnowledgeItem, EvidenceEvent
    from kognita.vocabulary import EventType
    from kognita.vectors import NumpyVectorIndex
    from array import array
    ranking = pytest.importorskip("kognos.ranking")
    bridge = KognosRanking(_index(session))
    item = session.exec(select(KnowledgeItem)).one()
    item.embedding = array("f", [float("nan")] * bridge.dimension).tobytes()
    session.flush()
    options = dict(zone="SG", embedder=bridge, evidence=evidence, correlation_id="scores")
    assert retrieve(session, "meeting notes", **options)
    item.embedding = None
    session.flush()
    monkeypatch.setattr(ranking, "score_passages", lambda *args, **kwargs: [])
    with pytest.raises(ValueError, match="Invalid passage scores"):
        retrieve(session, "meeting notes", **options)
    retrieve(session, "meeting notes", index=NumpyVectorIndex(), **options)
    events = session.exec(select(EvidenceEvent).where(EvidenceEvent.event_type == EventType.RETRIEVAL)
                          .order_by(EvidenceEvent.sequence)).all()
    assert [r.payload["scorer"] for r in events] == ["kognos.hybrid", "kognos.hybrid", "numpy"]
    assert events[1].payload["outcome"] == "SCORING_FAILED"


def test_preamble_enforces_floor_and_empty_parser_fails(session, tmp_path):
    pytest.importorskip("kognos.documents")
    pytest.importorskip("docling")
    from kognita.embedding import HashingEmbedder
    from kognita.exceptions import KognitaError
    from kognita.ingest import ingest
    from kognita_kognos.ranking import parse_passages
    path = tmp_path / "preamble.html"
    path.write_text("<p>Restricted. ana@example.org</p><h1>Limits</h1><p>SGD 500</p>")
    options = dict(zones=["SG"], embedder=HashingEmbedder())
    with pytest.raises(KognitaError, match="No passages"):
        ingest(session, path, parser=lambda *a, **kw: [], **options)
    for parser in (parse_passages, None):
        intro, limits = ingest(session, path, parser=parser, **options)
        assert intro.classification == limits.classification == Classification.C3


def test_exact_legacy_scores_and_ties_across_batch_shapes():
    pytest.importorskip("kognos.ranking")
    import numpy as np
    from kognita.embedding import HashingEmbedder, to_bytes, lexical_overlap
    from kognita.vectors import NumpyVectorIndex
    bridge = KognosRanking(HashingEmbedder())
    rng = np.random.default_rng(42)
    for dimension in (7, 64, 129):
        for size in (1, 2, 3, 13, 32, 101):
            query = rng.normal(size=dimension).tolist()
            blobs = [to_bytes(rng.normal(size=dimension).tolist()) for _ in range(size)]
            blobs.extend([blobs[0], None, to_bytes([0.] * dimension)])
            rows = [("meeting", "minutes", blob) for blob in blobs]
            legacy = dict(NumpyVectorIndex().search(query, list(enumerate(blobs)), top_k=len(rows)))
            expected = [.6 * legacy.get(i, 0.) + .4 * lexical_overlap("meeting notes", "meeting minutes")
                        for i in range(len(rows))]
            assert bridge.score_authorized_passages("meeting notes", query, rows) == expected


def test_document_footer_applies_before_any_index_write(session, tmp_path):
    pytest.importorskip("kognos.documents")
    pytest.importorskip("docling")
    from kognita.embedding import HashingEmbedder
    from kognita.ingest import ingest
    from kognita_kognos.ranking import parse_passages
    path = tmp_path / "qualifier.html"
    path.write_text("<h1>A</h1><p>Public</p><h1>B</h1><p>More</p><footer>RESTRICTED</footer>")
    items = ingest(session, path, zones=["SG"], embedder=HashingEmbedder(), parser=parse_passages)
    assert [item.classification for item in items] == [Classification.C3, Classification.C3]
