"""Use a real broker delegation through the optional scoring bridge."""
import pytest

from search_fixtures import index_item, retrieve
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


def test_real_parser_preserves_section_offsets(tmp_path):
    pytest.importorskip("docling")
    from kognita_kognos.ranking import parse_passages

    path = tmp_path / "sections.html"
    source = "<h1>Restricted annex</h1>\r\n<p>Restricted. ana@example.org</p>\r\n<h2>Public note</h2><p>Details</p>"
    path.write_bytes(source.encode())
    parent, child = parse_passages(path, document=path.name)
    assert source[slice(*child.locator.charspan)] == "Public note</h2><p>Details"
    assert list(child.locator.section_path) == ["Restricted annex", "Public note"]


def test_scoring_failure_is_evidenced(session, evidence, monkeypatch):
    from sqlmodel import select
    from kognita.models import KnowledgeItem, EvidenceEvent
    from kognita.vocabulary import EventType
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
    events = session.exec(select(EvidenceEvent).where(EvidenceEvent.event_type == EventType.RETRIEVAL)
                          .order_by(EvidenceEvent.sequence)).all()
    assert [r.payload["scorer"] for r in events] == ["kognos.hybrid", "kognos.hybrid"]
    assert events[1].payload["outcome"] == "SCORING_FAILED"


@pytest.mark.parametrize("embedder", [object(), type("InvalidScorer", (), {"score_authorized_passages": None})()])
def test_empty_corpus_requires_valid_scorer(session, embedder):
    from kognita._passages import retrieve as governed_retrieve

    with pytest.raises(ValueError, match="KognosRanking or SnapshotRanking") as exc:
        governed_retrieve(session, "query", zone="SG", embedder=embedder)
    assert "Mount" not in str(exc.value)
