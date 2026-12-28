"""Use real delegation, real credentials and the optional sibling checkout."""
import json

import pytest

from kognita.mcp import _servers_from_config
from kognita.registry import approve_deployment, get
from test_mcp import _call, _proxy
from test_mcp_client_argument_scope import _delegated

pytest.importorskip("kognos")
from kognos.writeback import set_open


@pytest.fixture(autouse=True)
def _legacy_workload_credentials():
    """No implicit credentials."""


def test_connected_mount(session, evidence, engine, tmp_path):
    did, credential = _delegated(session, evidence)
    agent = get(session, "dossier-agent")
    agent.tool_allowlist = {**agent.tool_allowlist, **{
        name: dict(agent.tool_allowlist["read_note"])
        for name in ("whoami", "get_context_pack", "propose")}}
    approve_deployment(session, agent.name, deployment=agent.tool_allowlist["_deployment"],
                       evidence=evidence, actor_id=agent.owner_exec)
    headers = dict(agent_name=agent.name, agent_credential=credential, delegation_id=did)
    root = tmp_path / "vault"
    root.mkdir()
    db = tmp_path / "index.sqlite"
    mount = dict(vault=str(root), index=str(db), grants=[
        dict(agent=agent.name, principal="alice", purpose="COLLABORATION", delegation_id=did,
             collections=["policies"], zones=["advisory"], max_classification="internal")])
    servers = _servers_from_config([{"name": "brain", "kognos": mount}])
    proxy = _proxy(engine, evidence, None, servers=servers)

    def call(name, args, **override):
        return proxy.handle("POST", "/mcp", {**headers, **override},
                            _call(name, args), session=session)

    assert call("whoami", {}, agent_credential="fake").status == 403
    assert call("get_context_pack", {"purpose": "OTHER"}).status == 403
    assert call("propose", {"kind": "relationship", "payload": {"verifier": "fake"}}).status == 403
    assert not db.exists()
    response = call("whoami", {})
    assert response.status == 200, response.body
    body = json.loads(response.body)
    refs = body["result"]["_meta"]["governance"]
    assert refs["decisionId"] == str(response.evaluation.decision_id)
    assert refs["evidenceId"].isdigit() and refs["citations"]
    assert refs["outcome"] == "ALLOW"
    caller = json.loads(body["result"]["content"][0]["text"])
    assert caller == dict(caller_id="dossier-agent", purpose="COLLABORATION",
                          collections=["policies"], zones=["advisory"], max_classification="internal",
                          allow_drafts=False, propose_locked=True)
    assert call("get_context_pack", {"purpose": "COLLABORATION", "query": "test"}).status == 200
    set_open(root, True)
    assert call("whoami", {}).status == 502
