import subprocess
import sys

import pytest
from sqlmodel import select

from kognita import EvidenceEvent, EventType, HashingEmbedder, KnowledgeItem, make_engine, session_scope
from kognita.retrieval import index_item, retrieve
from kognita_kognos.ranking import SearchSample, check_parity, prepare_snapshot

pytest.importorskip("kognos.passage_store")


def test_multiple_scope_cutover_and_rollback(session, tmp_path):
    model = HashingEmbedder()
    for i in range(305):
        index_item(session, title="minutes", body=f"agenda {i % 9}", zones=["SG"], embedder=model)
    session.commit()
    path = tmp_path / "copy.sqlite"
    sample = SearchSample("SG", ("agenda",), top_k=300, min_score=0)
    with pytest.raises(ValueError, match="matching query"):
        prepare_snapshot(session, path, embedder=model, samples=[sample, SearchSample("HK", ("agenda",))])
    assert not path.exists()
    reader = prepare_snapshot(session, path, embedder=model, samples=[sample])
    assert check_parity(session, reader, sample.queries, zone="SG", top_k=300, min_score=0) == (300,)
    with pytest.raises(FileExistsError):
        prepare_snapshot(session, path, embedder=model, samples=[sample])
    assert retrieve(session, "minutes", zone="SG", embedder=model) == retrieve(
        session, "minutes", zone="SG", embedder=reader)


def test_scaffold_search_reopens_persistent_generation(tmp_path):
    root = tmp_path / "example"
    subprocess.run([sys.executable, "-m", "kognita.cli", "scaffold", "--template",
                    "governed-agent", "--dest", str(root)], check=True)
    for action in ("build", "query", "query"):
        subprocess.run([sys.executable, "search.py", action, "example.sqlite"], cwd=root, check=True)
    engine = make_engine(root / "kognita.db")
    try:
        with session_scope(engine) as session:
            events = session.exec(select(EvidenceEvent).where(
                EvidenceEvent.event_type == EventType.RETRIEVAL)).all()
            assert len(events) == 2
            assert all(e.payload["scorer"] == "kognos.sqlite.hybrid" for e in events)
            assert events[0].payload["returned_ids"] == events[1].payload["returned_ids"]
    finally:
        engine.dispose()


def test_scaffold_import_and_build(tmp_path):
    pytest.importorskip("docling")
    root = tmp_path / "study"
    subprocess.run([sys.executable, "-m", "kognita.cli", "scaffold", "--template",
                    "governed-agent", "--dest", str(root)], check=True)
    for arguments in (["import-example"], ["build", "study.sqlite"], ["query", "study.sqlite"]):
        subprocess.run([sys.executable, "search.py", *arguments], cwd=root, check=True)
    engine = make_engine(root / "kognita.db")
    try:
        with session_scope(engine) as session:
            items = session.exec(select(KnowledgeItem).where(KnowledgeItem.document_ref == "study.md")).all()
            assert len(items) == 1 and items[0].char_start is not None
            assert items[0].zones == ["SG"]
    finally:
        engine.dispose()


def test_custom_reference_index_is_used_only_for_existing_results(session, tmp_path):
    from kognita.vectors import NumpyVectorIndex

    class ExistingIndex(NumpyVectorIndex):
        def __init__(self):
            self.calls = 0

        def search(self, query_vector, candidates, *, top_k):
            self.calls += 1
            return super().search(query_vector, candidates, top_k=top_k)

    class LexicalOnly:
        def search(self, query_vector, candidates, *, top_k):
            return []

    model = HashingEmbedder()
    index_item(session, title="minutes", body="agenda", zones=["SG"], embedder=model)
    session.commit()
    reference = ExistingIndex()
    reader = prepare_snapshot(session, tmp_path / "same.sqlite", embedder=model,
                              samples=[SearchSample("SG", ("agenda",), top_k=1, reference_index=reference)])
    assert reference.calls == 1
    assert check_parity(session, reader, ["agenda"], zone="SG", reference_index=reference) == (1,)
    assert reference.calls == 2

    different = tmp_path / "different.sqlite"
    with pytest.raises(ValueError, match="Retrieval mismatch at query 1"):
        prepare_snapshot(session, different, embedder=model, samples=[
            SearchSample("SG", ("agenda",), min_score=0, reference_index=LexicalOnly())])
    assert not different.exists()
    assert retrieve(session, "agenda", zone="SG", embedder=reader)


def test_scaffold_build_existing_generation_keeps_original(tmp_path):
    root = tmp_path / "example"
    subprocess.run([sys.executable, "-m", "kognita.cli", "scaffold", "--template",
                    "governed-agent", "--dest", str(root)], check=True)
    build = [sys.executable, "search.py", "build", "study.sqlite"]
    subprocess.run(build, cwd=root, check=True)
    generation = root / "study.sqlite"
    original = generation.read_bytes()

    repeat = subprocess.run(build, cwd=root, text=True, capture_output=True)
    assert repeat.returncode == 2
    assert "study.sqlite already exists. Choose a new generation path." in repeat.stderr
    assert "Traceback" not in repeat.stderr
    assert generation.read_bytes() == original
