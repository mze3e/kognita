"""Import a fictional study note, check a local generation or run the broker query."""
import argparse
from pathlib import Path

import app
from run_demo import DB, _authenticated_envelope
from kognita import EvidenceWriter, HashingEmbedder, Outcome, ask, make_engine, session_scope
from kognita.tools import Run
from kognita_kognos.ranking import SearchSample, SnapshotRanking, parse_passages, prepare_snapshot


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("import-example", "build", "query"))
    parser.add_argument("generation", nargs="?", type=Path)
    args = parser.parse_args()
    if (args.action == "import-example") != (args.generation is None):
        parser.error("Supply a generation path only for build or query")
    if not DB.is_file():
        parser.error("Run the governed-agent scaffold first")
    engine = make_engine(DB)
    model = HashingEmbedder()
    try:
        with session_scope(engine) as session:
            if args.action == "import-example":
                path = DB.with_name("study.md")
                passages = parse_passages(path, document=path.name)
                if not passages:
                    parser.error("No study sections found")
                items = []
                for passage in passages:
                    locator = passage.locator
                    start, end = locator.charspan if locator.charspan else (None, None)
                    items.append(app.index_item(
                        session, title=locator.section_path[-1] if locator.section_path else path.name,
                        body=passage.text, zones=[app.SITE], embedder=model,
                        classification=app.Classification.C3, document_ref=locator.document,
                        section_path=list(locator.section_path), char_start=start, char_end=end,
                        source_label=locator.as_source_label(), page=locator.page))
                print("Imported", len(items), "study sections")
                return 0
            if args.action == "build":
                try:
                    prepare_snapshot(session, args.generation, embedder=model,
                                     samples=[SearchSample(app.SITE, (app.QUESTION, "sharing charter"))])
                except FileExistsError:
                    parser.error(f"{args.generation} already exists. Choose a new generation path.")
                print("Ready after parity checks for", app.SITE)
                return 0
            evidence = EvidenceWriter(engine)
            envelope = _authenticated_envelope(session, app.ASSIGNED_SUBJECT, evidence)
            answer = ask(session, app.QUESTION, envelope, pack=app.DemoPack(),
                         embedder=SnapshotRanking(model, str(args.generation.absolute())),
                         evidence=evidence, purposes=app.PURPOSES, run=Run())
            print(answer.outcome.value, "results", len(answer.results))
            return 0 if answer.outcome == Outcome.ALLOW and answer.results else 1
    finally:
        engine.dispose()


if __name__ == "__main__":
    raise SystemExit(main())
