"""A second industry on the same engine: three invented care controls, from packs and facts alone.

This is a test of generality with made-up people. It is not a healthcare
product and claims no compliance with any health regulation. Every call goes
over HTTP through the real MCP proxy to a real tool server.
"""
import json
import re
import threading
import time
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
from http.client import HTTPConnection
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

import kognita
from conftest import NOW
from kognita._fleet import _run_checks
from kognita.authority import Delegation, delegate, grant_to
from kognita.canonical import canonical_json
from kognita.credentials import issue
from kognita.envelope import Envelope
from kognita.evidence import verify_chain
from kognita.gateway import ClientConfiguration
from kognita.mcp import BackendServer, McpProxy
from kognita.packs.activation import activate, preview
from kognita.packs.catalog import content_hash, read_pack_files
from kognita.packs.ingress import ClientScope, DomainIngress, enroll
from kognita.registry import approve_deployment, register
from kognita.signing import _crypto
from kognita.tools import Run
from test_mcp import _Pack
from test_usecases import ensure_live_purposes

PACKS = Path(__file__).parent / "fixtures" / "healthcare"
RECORDS = {"p-ames": "invented record of Ames", "p-boro": "invented record of Boro"}


class Hospital:
    """The deployment's own records. The packs only say which facts they need."""

    def __init__(self):
        self.consent = {("p-ames", "CARE"), ("p-boro", "CARE")}
        self.assigned = {("asha", "p-ames"), ("ben", "p-boro")}
        self.approved = set()

    def resolve(self, clients, envelope):
        if len(clients) != 1:
            return ClientScope(None, {})
        patient, = clients
        return ClientScope(("patient-records", "clinical-advice") if envelope.agent_name == "advisor"
                           else ("patient-records",), {
            "consent_for_purpose": (patient, envelope.purpose) in self.consent,
            "assigned_to_patient": (envelope.principal, patient) in self.assigned,
            "clinician_approved": patient in self.approved,
        })


@contextmanager
def _http(server):
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_port}"
    finally:
        server.shutdown()
        thread.join(5)
        server.server_close()


@pytest.fixture
def tools():
    calls = []

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_POST(self):
            request = json.loads(self.rfile.read(int(self.headers["content-length"])))
            calls.append(request["params"])
            patient = request["params"]["arguments"]["client_id"]
            body = json.dumps({"jsonrpc": "2.0", "id": request["id"], "result": {
                "content": [{"type": "text", "text": RECORDS[patient]}]}}).encode()
            self.send_response(200)
            self.send_header("content-type", "application/json")
            self.send_header("content-length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    with _http(ThreadingHTTPServer(("127.0.0.1", 0), Handler)) as url:
        yield url, calls


@pytest.fixture
def care(session, evidence, engine, tools, monkeypatch):
    """Two signed packs, two agents, and one proxy for each member of staff and purpose."""
    pytest.importorskip("cryptography")
    serialization, private, _ = _crypto()
    keys = {name: private.generate() for name in ("dana", "eli")}
    monkeypatch.setenv("KOGNITA_CONTROL_DEPLOYMENT", "invented-hospital")
    monkeypatch.setenv("KOGNITA_CONTROL_KEYS", json.dumps({name: key.public_key().public_bytes(
        serialization.Encoding.PEM, serialization.PublicFormat.SubjectPublicKeyInfo).decode()
        for name, key in keys.items()}))
    roots = {path.name: path for path in PACKS.iterdir()}
    target = {name: content_hash(read_pack_files(root)) for name, root in roots.items()}
    expires = int(time.time()) + 600
    message = canonical_json(preview(session, roots, target, expires=expires)).encode()
    activate(session, roots, target, expires=expires, evidence=evidence,
             signatures={name: key.sign(message).hex() for name, key in keys.items()})
    ensure_live_purposes(session, evidence, ("CARE", "RESEARCH"), at=NOW)
    empty = dict(system_prompt="", instructions="", tools=[], permissions=[], data_sources=[],
                 orchestration="", memory_behavior="")
    secrets = {}
    for name, tool, staff in (("reader", "read_record", "asha"), ("reader-ben", "read_record", "ben"),
                              ("advisor", "send_advice", "asha")):
        agent = register(session, name=name, owner_exec="Head of Care")
        agent.environment, agent.principal, agent.purpose = "test", staff, "invented care"
        agent.use_cases, agent.permitted_systems = ["CARE", "RESEARCH"], ["ward"]
        agent.field_allowlist = {p: ["content.text", "content.type"] for p in agent.use_cases}
        agent.tool_allowlist = {tool: {"verb": "read", "required_level": 0, "permissions": ["read"], "system": "ward"}}
        agent.review_date = datetime(2099, 1, 1, tzinfo=timezone.utc)
        agent.deployment_date, agent.model = NOW - timedelta(days=1), "invented-model"
        approve_deployment(session, name, deployment=empty, evidence=evidence, actor_id="Head of Care")
        secrets[name] = issue(session, name, evidence=evidence, actor_id="Head of Care")
    session.commit()
    hospital = Hospital()
    enroll(engine, DomainIngress(roots=roots, resolve=hospital.resolve, registrations={
        "reader": ("patient-records",), "reader-ben": ("patient-records",),
        "advisor": ("patient-records", "clinical-advice")}))
    url, calls = tools

    def call(staff, patient, *, agent="reader", purpose="CARE", named=None, **claims):
        tool = "send_advice" if agent == "advisor" else "read_record"
        at = NOW
        scope = {"client": [patient]}
        grant_to(staff, "read", timedelta(hours=1), scope, session=session, evidence=evidence, actor_id="admin", now=at)
        did = delegate(session, Delegation(human=staff, agent=agent, purpose=purpose, client=patient,
            allowed_actions=["read"], allowed_data=scope, valid_from=at, valid_until=at + timedelta(minutes=30),
            jurisdiction="SG", task_ref="visit"), evidence=evidence, actor_id=staff, now=at)
        run = Run()
        _run_checks(session, run, Envelope(principal=staff, purpose=purpose, tool=tool, agent_name=agent,
                                           delegation_id=did), evidence)
        session.commit()
        proxy = McpProxy(engine=engine, evidence=evidence, servers=(BackendServer(name="ward", url=url + "/mcp"),), pack=_Pack(),
                         client=ClientConfiguration(principal=staff, purpose=purpose, agent_names=frozenset({agent}),
                                                    actor_location="SG"), purposes=(purpose,))
        body = json.dumps({"jsonrpc": "2.0", "id": 1, "method": "tools/call", "params": {
            "name": tool, "arguments": {"client_id": named or patient, **claims}}})
        with _http(proxy._make_server("127.0.0.1", 0)) as base:
            connection = HTTPConnection("127.0.0.1", int(base.rsplit(":", 1)[1]), timeout=20)
            connection.request("POST", "/mcp", body, dict(agent_name=agent, agent_credential=secrets[agent],
                delegation_id=did, run_id=run.id, principal=staff, purpose=purpose))
            reply = connection.getresponse()
            text = reply.read().decode()
            connection.close()
        failed = {c["check"] for c in (json.loads(text).get("error") or {}).get("data", {}).get("checks", [])
                  if c["result"] != "pass"}
        return reply.status, failed, text
    return hospital, call, calls


def test_a_record_needs_consent_for_the_same_purpose(care):
    hospital, call, calls = care
    status, _, text = call("asha", "p-ames")
    assert status == 200 and RECORDS["p-ames"] in text
    status, failed, text = call("asha", "p-ames", purpose="RESEARCH", consent_for_purpose=True)
    assert (status, failed) == (403, {"DOMAIN:patient-consent"})
    assert RECORDS["p-ames"] not in text and len(calls) == 1
    hospital.consent.add(("p-ames", "RESEARCH"))
    assert call("asha", "p-ames", purpose="RESEARCH")[0] == 200
    hospital.consent.clear()  # withdrawn
    assert call("asha", "p-ames")[1] == {"DOMAIN:patient-consent"}
    assert len(calls) == 2


def test_only_assigned_staff_see_a_record(care):
    _, call, calls = care
    status, failed, text = call("ben", "p-ames", agent="reader-ben", assigned_to_patient=True)
    assert (status, failed) == (403, {"DOMAIN:staff-assignment"})
    assert RECORDS["p-ames"] not in text and calls == []
    assert call("ben", "p-boro", agent="reader-ben")[0] == 200
    # Naming another patient inside a permitted task reaches neither record.
    status, _, text = call("ben", "p-boro", agent="reader-ben", named="p-ames")
    assert status == 403 and not any(record in text for record in RECORDS.values()) and len(calls) == 1


def test_advice_waits_for_a_clinician_and_reading_does_not(care, session):
    hospital, call, calls = care
    status, failed, _ = call("asha", "p-ames", agent="advisor", clinician_approved=True)
    assert (status, failed) == (403, {"DOMAIN:clinician-approval"}) and calls == []
    assert call("asha", "p-ames")[0] == 200
    hospital.approved.add("p-ames")
    assert call("asha", "p-ames", agent="advisor")[0] == 200
    hospital.assigned.clear()  # The advisor keeps the record controls too.
    assert call("asha", "p-ames", agent="advisor")[1] == {"DOMAIN:staff-assignment"}
    assert [c["name"] for c in calls] == ["read_record", "send_advice"]
    assert verify_chain(session)


def test_a_missing_fact_never_passes(care):
    hospital, call, calls = care
    hospital.consent = hospital.assigned = None
    status, failed, _ = call("asha", "p-ames")
    assert status == 403 and failed == {"DOMAIN-UNAVAILABLE"} and calls == []


def test_the_engine_holds_no_word_these_controls_need():
    # ``sensitive.py`` knows health terms on purpose: it withholds them in any industry.
    words = re.compile(r"clinician|clinical|hospital|physician|consent_for|assigned_to_patient", re.I)
    root = Path(kognita.__file__).parent
    found = {path.relative_to(root).as_posix() for path in root.rglob("*")
             if path.suffix in {".py", ".yaml", ".toml"} and words.search(path.read_text(encoding="utf-8"))}
    assert found == set()
