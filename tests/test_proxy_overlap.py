"""Overlapping calls to one MCP proxy over HTTP, on a file store."""
import json
import threading
import time
from http.client import HTTPConnection

from sqlmodel import Session, select

from conftest import NOW
from kognita._fleet import _run_checks
from kognita.db import create_all, make_engine
from kognita.envelope import Envelope
from kognita.evidence import EvidenceWriter, verify_chain
from kognita.models import EvidenceEvent
from kognita.providers import _register as register_provider
from kognita.tools import Run
from test_mcp import _call, _proxy, _Upstream
from test_mcp_client_argument_scope import _delegated
from test_providers import _details

CALLS = 24


class _Slow(_Upstream):
    def __call__(self, method, url, headers, body):
        time.sleep(json.loads(body)["params"]["arguments"]["wait"])
        return super().__call__(method, url, headers, body)


def test_every_overlapping_call_is_answered_and_recorded(tmp_path):
    """A tool that ran must not come back as an evidence failure because another call was writing."""
    engine = make_engine(tmp_path / "store.db")
    create_all(engine)
    evidence = EvidenceWriter(engine, clock=lambda: NOW)
    with Session(engine) as session:
        register_provider(session, "127.0.0.1", _details())
        did, credential = _delegated(session, evidence)
        runs = [Run() for _ in range(CALLS)]
        for run in runs:
            _run_checks(session, run, Envelope(principal="alice", purpose="COLLABORATION", tool="read_note",
                                               agent_name="dossier-agent", delegation_id=did), evidence)
        session.commit()
    upstream, statuses = _Slow(), []
    with _proxy(engine, evidence, upstream)._make_server("127.0.0.1", 0) as server:
        threading.Thread(target=server.serve_forever, daemon=True).start()

        def post(index):
            time.sleep(index % 7 * 0.03)
            connection = HTTPConnection("127.0.0.1", server.server_port, timeout=60)
            connection.request("POST", "/mcp", _call(arguments={"client_id": "123", "wait": index % 5 * 0.05}), dict(
                agent_name="dossier-agent", agent_credential=credential, delegation_id=did, run_id=runs[index].id,
                principal="alice", purpose="COLLABORATION"))
            reply = connection.getresponse()
            reply.read()
            connection.close()
            statuses.append(reply.status)

        threads = [threading.Thread(target=post, args=(index,)) for index in range(CALLS)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()
        server.shutdown()
    with Session(engine) as session:
        outcomes = [e.payload["outcome"] for e in session.exec(select(EvidenceEvent))
                    if e.payload.get("citation") == "S6C-IN-FLIGHT"]
        assert verify_chain(session)
    engine.dispose()
    assert statuses == [200] * CALLS
    assert len(upstream.calls) == CALLS and outcomes == ["completed"] * CALLS
