"""Migration through the public import and retrieval paths."""
import pytest

from kognita.embedding import HashingEmbedder
from search_fixtures import index_item, retrieve
from kognita.vocabulary import Classification, Outcome
from kognita_kognos.ranking import SnapshotRanking, export_snapshot, parse_passages
from test_run_binding_broker import _ask, _family, _index

storage = pytest.importorskip("kognos.passage_store")


def test_broker_snapshot_parity_and_refresh(session, evidence, tmp_path, monkeypatch):
    _, _, env, run = _family(session, evidence)
    model = _index(session)
    for zone, label in [("SG", Classification.C1), ("GB", Classification.C1),
                        ("SG", Classification.C3)]:
        index_item(session, title="meeting notes", body="meeting notes confidential fragment",
                   zones=[zone], classification=label, embedder=model, source_label=zone)
    session.commit()
    path = tmp_path / "gen1.sqlite"
    assert export_snapshot(session, path, embedder=model) == 4
    seen = []
    score = storage.score_passages

    def observe(query, vector, rows, **options):
        batch = list(rows)
        seen.append(len(batch))
        return score(query, vector, batch, **options)

    monkeypatch.setattr(storage, "score_passages", observe)
    reader = SnapshotRanking(model, str(path))
    assert _ask(session, evidence, env, run, reader).outcome == Outcome.ALLOW
    assert seen == [2]

    def hits(embedder):
        return retrieve(session, "meeting notes", zone="SG", embedder=embedder)

    assert hits(reader) == hits(model)
    index_item(session, title="meeting notes", body="new section", zones=["SG"], embedder=model)
    session.commit()
    with pytest.raises(ValueError, match="Rebuild"):
        hits(reader)
    current = tmp_path / "gen2.sqlite"
    assert export_snapshot(session, current, embedder=model) == 5
    assert hits(SnapshotRanking(model, str(current))) == hits(model)


def test_real_import_preserves_citations_and_rollback(session, tmp_path):
    pytest.importorskip("docling")
    html = tmp_path / "guide.html"
    html.write_bytes(b"<h1>Limits</h1>\r\n<p>Daily limit</p><h2>Caps</h2><p>Monthly limit</p>")
    model = HashingEmbedder()
    passages = parse_passages(html, document=html.name)
    items = [index_item(session, title=p.locator.section_path[-1], body=p.text,
                        zones=["SG"], embedder=model, document_ref=p.locator.document,
                        section_path=p.locator.section_path,
                        char_start=p.locator.charspan[0], char_end=p.locator.charspan[1])
             for p in passages]
    session.commit()
    assert len(items) == 2
    good = tmp_path / "good.sqlite"
    assert export_snapshot(session, good, embedder=model) == 2
    expected = retrieve(session, "limit", zone="SG", embedder=model)
    assert len(expected) == 2 and all(hit.char_start is not None for hit in expected)
    assert retrieve(session, "limit", zone="SG", embedder=SnapshotRanking(model, str(good))) == expected
    bad = tmp_path / "wrong.sqlite"
    with pytest.raises(ValueError, match="Reindex"):
        export_snapshot(session, bad, embedder=HashingEmbedder(32))
    assert not bad.exists()
    assert retrieve(session, "limit", zone="SG", embedder=model) == expected


def test_consumer_rehearsal_checks_order_and_scope(session, tmp_path):
    from kognita_kognos.ranking import check_parity

    model = HashingEmbedder()
    for i in range(70):
        index_item(session, title="minutes", body=f"agenda item {i % 7}", zones=["SG"],
                   embedder=model, source_label=f"source {i}")
    session.commit()
    path = tmp_path / "parity.sqlite"
    assert export_snapshot(session, path, embedder=model) == 70
    reader = SnapshotRanking(model, str(path))
    queries = [f"agenda item {i}" for i in range(7)] + ["minutes", "item", "agenda"]
    counts = check_parity(session, reader, queries, zone="SG")
    assert len(counts) == 10 and all(counts)
    with pytest.raises(ValueError, match="matching query"):
        check_parity(session, reader, ["minutes"], zone="GB")
    with pytest.raises(ValueError, match="collection"):
        check_parity(session, reader, "minutes", zone="SG")


def test_paragraph_snippets_live_and_snapshot_are_authorized_and_fail_closed(
        session, evidence, tmp_path, monkeypatch):
    from kognita._passages import retrieve as governed_retrieve
    from kognita.models import EvidenceEvent
    from kognita_kognos.ranking import KognosRanking
    from sqlmodel import select
    import kognos.ranking as ranking

    model = HashingEmbedder()
    index_item(session, title="notes", body="Unrelated introduction.\n\nAlpha beta details.\n\nAlpha beta later.",
               zones=["SG"], embedder=model)
    index_item(session, title="secret", body="Alpha beta restricted.\n\nHidden content.",
               zones=["GB"], embedder=model)
    session.commit()
    path = tmp_path / "paragraphs.sqlite"
    export_snapshot(session, path, embedder=model)
    original = ranking.score_passages
    batches = []

    def observe(query, vector, rows, **kwargs):
        rows = list(rows)
        batches.append(rows)
        return original(query, vector, rows, **kwargs)

    monkeypatch.setattr(ranking, "score_passages", observe)
    live = governed_retrieve(session, "alpha beta", zone="SG", embedder=KognosRanking(model),
                             evidence=evidence, correlation_id="paragraph-live")
    snapshot = governed_retrieve(session, "alpha beta", zone="SG",
                                 embedder=SnapshotRanking(model, str(path)),
                                 evidence=evidence, correlation_id="paragraph-snapshot")
    assert live == snapshot
    assert [hit.snippet for hit in live] == ["Alpha beta details."]
    assert all("restricted" not in row[1] for batch in batches for row in batch)
    events = session.exec(select(EvidenceEvent)).all()
    retrievals = [event for event in events if event.correlation_id in
                  {"paragraph-live", "paragraph-snapshot"}]
    assert len(retrievals) == 2
    assert all(event.payload["items"][0]["content_hash"] for event in retrievals)

    def broken(*args, **kwargs):
        raise RuntimeError("paragraph scoring failed")

    monkeypatch.setattr(ranking, "score_passages", broken)
    with pytest.raises(RuntimeError, match="paragraph scoring failed"):
        governed_retrieve(session, "alpha beta", zone="SG",
                          embedder=SnapshotRanking(model, str(path)), evidence=evidence,
                          correlation_id="paragraph-failed")
