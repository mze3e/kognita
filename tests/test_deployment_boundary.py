"""File-backed HTTP regressions for delegated budgets and provider isolation."""
import json
import threading
import urllib.request
import urllib.error
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest
from sqlmodel import Session, select
from conftest import NOW
from kognita.db import make_engine, create_all
from kognita.evidence import EvidenceWriter
from kognita.gateway import _urllib_transport
from kognita.models import GovernanceDecision, RunRecord
from test_gateway import PATH, _body
from test_gateway_run_controls import _setup


@contextmanager
def serving(server):
    with server:
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            yield "http://127.0.0.1:%d" % server.server_port
        finally:
            server.shutdown()
            thread.join(5)


@pytest.fixture(autouse=True)
def _legacy_workload_credentials():
    """Require actual credentials in HTTP requests."""


@pytest.fixture
def deployment(tmp_path):
    from kognita.providers import _register
    from test_providers import _details
    engine = make_engine(tmp_path / "deployment.db")
    create_all(engine)
    with Session(engine) as session:
        _register(session, "api.openai.com", _details())
        _register(session, "127.0.0.1", _details())
        session.commit()
        gateway, backend, headers = _setup(session, EvidenceWriter(engine, clock=lambda: NOW))
        session.commit()
    headers.update(principal="alice", purpose="COLLABORATION")
    with serving(gateway._make_server("127.0.0.1", 0)) as base:
        def post(path, _base=base, **extra):
            body = b"{}" if path == "/v1/runs" else _body("hello")
            req = urllib.request.Request(_base + path, body, {**headers, **extra})
            try:
                with urllib.request.urlopen(req, timeout=15) as response:
                    return response.status, response.read()
            except urllib.error.HTTPError as exc:
                return exc.code, exc.read()
        yield gateway, backend, post


REQUIRED = {"x-kognita-governance": "required"}


def test_header_cannot_disable_delegated_budget(deployment):
    gateway, backend, post = deployment
    assert post(PATH)[0] == 403
    status, body = post("/v1/runs", **REQUIRED)
    assert status == 200
    rid = json.loads(body)["runId"]
    for state in ("live", "paused", "exhausted"):
        with Session(gateway.engine) as session:
            row = session.get(RunRecord, rid)
            row.control_state = "paused" if state == "paused" else "live"
            row.calls_used = 32 if state == "exhausted" else 0
            session.commit()
        for extra in ({}, {"x-kognita-governance": "optional"}, {"run_id": rid},
                      {**REQUIRED, "run_id": "wrong"}):
            assert post(PATH, **extra)[0] == 403
        if state != "live":
            assert post(PATH, run_id=rid, **REQUIRED)[0] == 403
    assert not backend.calls


def test_parallel_open_one_budget(deployment):
    gateway, backend, post = deployment
    barrier = threading.Barrier(12)
    def open_one(_):
        barrier.wait(timeout=10)
        return post("/v1/runs", **REQUIRED)
    with ThreadPoolExecutor(12) as pool:
        replies = list(pool.map(open_one, range(12)))
    assert [s for s, _ in replies] == [200] * 12
    with Session(gateway.engine) as session:
        assert {json.loads(body)["runId"] for _, body in replies} == {session.exec(select(RunRecord)).one().id}
    assert not backend.calls


def test_no_provider_redirect():
    seen = []
    class Sink(BaseHTTPRequestHandler):
        def do_GET(self):
            seen.append(self.headers.get("Authorization"))
            self.send_response(200)
            self.end_headers()
    class Redirect(BaseHTTPRequestHandler):
        def do_POST(self):
            self.send_response(302)
            self.send_header("Location", sink + "/elsewhere")
            self.end_headers()
    with serving(ThreadingHTTPServer(("127.0.0.1", 0), Sink)) as sink:
        with serving(ThreadingHTTPServer(("127.0.0.1", 0), Redirect)) as source:
            response = _urllib_transport("POST", source, {"Authorization": "Bearer fixture"}, b"{}")
    assert seen == []
    assert response[0] >= 400


def test_explicit_standalone_cannot_issue_runs(deployment):
    from dataclasses import replace
    gateway, backend, post = deployment
    gateway.client = replace(gateway.client, standalone_http=True)
    assert post("/v1/runs", **REQUIRED)[0] == 403
    assert post(PATH)[0] == 200
    assert len(backend.calls) == 1


@contextmanager
def standalone(gateway):
    """A second listener on the same store that runs the legacy protocol."""
    from dataclasses import replace
    from test_gateway import _gateway, _Upstream
    backend = _Upstream(b'{"model":"gateway-model","choices":[]}')
    other = _gateway(gateway.engine, EvidenceWriter(gateway.engine, clock=lambda: NOW), backend,
                     client=replace(gateway.client, standalone_http=True))
    with serving(other._make_server("127.0.0.1", 0)) as base:
        yield base, backend


@pytest.mark.parametrize("state", ["live", "paused", "exhausted"])
def test_standalone_listener_cannot_spend_a_run_bound_delegation(deployment, state):
    gateway, _, post = deployment
    with standalone(gateway) as (base, backend):
        status, body = post(PATH, _base=base)
        assert status == 200, body  # No run yet: an ordinary standalone caller.
        assert len(backend.calls) == 1
        rid = json.loads(post("/v1/runs", **REQUIRED)[1])["runId"]
        with Session(gateway.engine) as session:
            row = session.get(RunRecord, rid)
            row.control_state = "paused" if state == "paused" else "live"
            row.calls_used = 32 if state == "exhausted" else 0
            session.commit()
        assert post(PATH, _base=base)[0] == 403
        assert post(PATH, _base=base, delegation_id="")[0] == 403
        assert len(backend.calls) == 1
        with Session(gateway.engine) as session:
            assert session.get(RunRecord, rid).calls_used == (32 if state == "exhausted" else 0)
            refused = session.exec(select(GovernanceDecision).order_by(GovernanceDecision.id.desc())).first()
            assert refused is not None
