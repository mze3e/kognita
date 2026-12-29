"""Optional in-process Kognos backend. Only load it for an explicit mount."""
from __future__ import annotations

import json
from pathlib import Path

from kognita.exceptions import ConfigError

READS = frozenset({"whoami", "get_context_pack", "get_passage"})


class Mount:
    def __init__(self, config):
        from kognos.models import CLASSIFICATIONS

        if not isinstance(config, dict) or set(config) != {"vault", "index", "grants", "disclose_governance"}:
            raise ConfigError("Kognos needs vault, index, grants and disclose_governance")
        if config["disclose_governance"] is not True:
            raise ConfigError("Mounted callers require explicit governance reference disclosure")
        self.root = Path(config["vault"]).resolve(strict=True)
        self.db = Path(config["index"]).resolve()
        if not self.root.is_dir() or self.db.is_relative_to(self.root):
            raise ConfigError("Use a vault directory and an index outside it")
        grants = config["grants"]
        if not isinstance(grants, list) or not grants:
            raise ConfigError("Missing Kognos grants")
        self.scopes = {}
        self.writes = {}
        keys = ("agent", "principal", "purpose", "delegation_id")
        for grant in grants:
            if not isinstance(grant, dict) or set(grant) - {"write"} != {*keys, "collections", "zones", "max_classification"}:
                raise ConfigError("Invalid Kognos grant")
            key = tuple(grant[k] for k in keys)
            if not all(isinstance(x, str) and x.strip() for x in key) or key in self.scopes:
                raise ConfigError("Invalid or duplicate Kognos identity")
            for field in ("collections", "zones"):
                names = grant[field]
                if not isinstance(names, list) or not names or not all(isinstance(x, str) and x.strip() for x in names):
                    raise ConfigError("Invalid Kognos scope")
            ceiling = grant["max_classification"]
            if ceiling not in CLASSIFICATIONS:
                raise ConfigError("Invalid Kognos classification")
            self.scopes[key] = (tuple(grant["collections"]), tuple(grant["zones"]), ceiling)

            if "write" in grant:
                write = grant["write"]
                if (not isinstance(write, dict) or set(write) != {
                        "client_id", "verifier", "public_key", "collection", "zone", "classification"}
                        or not all(isinstance(v, str) and v.strip() == v and v and v.isprintable()
                                   for v in write.values())
                        or write["verifier"].casefold() in {key[0].strip().casefold(), key[1].strip().casefold()}
                        or write["collection"] not in grant["collections"] or write["zone"] not in grant["zones"]
                        or write["classification"] != ceiling or ceiling not in ("confidential", "restricted")):
                    raise ConfigError("Invalid Kognos write grant")
                self.writes[key] = dict(write)

    def admits(self, env, name):
        key = (env.agent_name, env.principal, env.purpose, env.delegation_id)
        if name in ("propose", "apply_proposal"):
            applying = name == "apply_proposal"
            if applying != ("proposal_id" in env.arguments):
                return False
            if applying and not isinstance(env.arguments["proposal_id"], str):
                return False
            return key in self.writes and verified(env, self.root, self.writes[key])
        return (key in self.scopes and name in READS
                and env.arguments.get("purpose", env.purpose) == env.purpose)

    def call(self, env, name, release=None, refs=None, *, read_stop=None, authority_live=None):
        from kognos.index import SqliteIndex
        from kognos.models import CallerContext
        from kognos.service import FirmBrainService, dispatch_mcp_tool
        from kognos.writeback import direct_lock, is_open

        if not self.admits(env, name):
            raise PermissionError("KOGNOS-SCOPE")
        collections, zones, ceiling = self.scopes[env.agent_name, env.principal, env.purpose, env.delegation_id]
        caller = CallerContext(env.agent_name, env.purpose, list(collections), list(zones), ceiling,
                               allow_drafts=False, propose_locked=release is None)
        def check_read():
            if read_stop is not None and read_stop.is_set():
                raise InterruptedError("Kognos read stopped")

        check_read()
        with direct_lock(self.root):
            check_read()
            if is_open(self.root):
                raise PermissionError("KOGNOS-MODE")
            index = SqliteIndex(self.db)
            try:
                if read_stop is not None:
                    index.conn.set_progress_handler(read_stop.is_set, 1000)
                check_read()
                if index.sync_vault(self.root)["failed"]:
                    raise PermissionError("KOGNOS-INDEX")
                if name in ("propose", "apply_proposal"):
                    grant = self.writes[env.agent_name, env.principal, env.purpose, env.delegation_id]
                    value = store(index, caller, env, self.root, grant, release, refs, authority_live)
                else:
                    check_read()
                    index.conn.execute("BEGIN")
                    value = dispatch_mcp_tool(FirmBrainService(index), caller, name, dict(env.arguments))
                check_read()
                return {"content": [{"type": "text", "text": json.dumps(value, allow_nan=False)}]}
            finally:
                index.close()


class WriteRelease:
    """Cancellation wins until the final gate enters the commit phase."""

    def __init__(self):
        from threading import Lock
        self.lock = Lock()
        self.started = self.canceled = False

    def cancel(self, _rpc_id):
        with self.lock:
            if self.started:
                return False
            self.canceled = True
            return True

    def begin(self):
        with self.lock:
            if self.canceled or self.started:
                raise PermissionError("KOGNOS-CANCELED")
            self.started = True


def signed_content(env, root, grant):
    from kognita.canonical import canonical_json
    payload = env.arguments["payload"]
    return canonical_json({
        "action": "kognos.relationship", "vault": str(root), "agent": env.agent_name,
        "principal": env.principal, "purpose": env.purpose, "delegation": env.delegation_id,
        "scope": grant, "payload": {k: v for k, v in payload.items() if k != "signature"},
    }).encode()


def verified(env, root, grant):
    try:
        from kognita.signing import _crypto
        _, _, Ed25519PublicKey = _crypto()
        from datetime import datetime, timezone
        if set(env.arguments) - {"proposal_id"} != {"kind", "payload"} or env.arguments["kind"] != "relationship":
            return False
        p = env.arguments["payload"]
        if not isinstance(p, dict) or set(p) != {"title", "text", "client_id", "expires_at", "signature"}:
            return False
        if not all(isinstance(v, str) and v.strip() for v in p.values()):
            return False
        if (p["client_id"] != grant["client_id"] or not p["title"].isprintable()
                or len(p["title"]) > 200 or len(p["text"].encode()) > 65536
                or datetime.fromisoformat(p["expires_at"]) <= datetime.now(timezone.utc)):
            return False
        key = Ed25519PublicKey.from_public_bytes(bytes.fromhex(grant["public_key"]))
        key.verify(bytes.fromhex(p["signature"]), signed_content(env, root, grant))
        return True
    except Exception:
        return False


def store(index, caller, env, root, grant, release, refs, authority_live):
    from hashlib import sha256
    from kognos.service import FirmBrainService
    from kognos.vault import dump_front_matter_value, load_note
    from kognos.writeback import GateDecision

    p = env.arguments["payload"]
    note_id = "relationship/" + sha256(signed_content(env, root, grant)).hexdigest()
    fields = dict(title=p["title"], collection=grant["collection"], zones=[grant["zone"]],
                  classification=grant["classification"], approval_status="approved",
                  verifier=grant["verifier"], written_by=caller.caller_id, client_id=p["client_id"])
    raw = "---\n" + "".join(f"{k}: {dump_front_matter_value(v)}\n" for k, v in fields.items())
    note = load_note(Path("/") / (note_id + ".md"), Path("/"), data=(raw + "---\n" + p["text"] + "\n").encode())

    def gate(*, action, caller, resource, tier, payload):
        applying = "proposal_id" in env.arguments
        if (action != ("apply" if applying else "propose") or tier != "relationship"
                or caller.caller_id != env.agent_name
                or resource != (note_id if applying else tier) or payload["content_hash"] != note.content_hash
                or not verified(env, root, grant)):
            raise PermissionError("KOGNOS-VERIFIER")
        if authority_live is None or not authority_live():
            raise PermissionError("KOGNOS-AUTHORITY")
        release.begin()
        return GateDecision("ALLOW", *refs, reason="KOGNOS-VERIFIER")

    service = FirmBrainService(index, gate=gate)
    if "proposal_id" not in env.arguments:
        proposed = service.propose(caller, "relationship", {
            **fields, "note_id": note_id, "content_hash": note.content_hash, "body": note.body,
        })
        return {"proposal_id": proposed["proposalId"]}
    service.apply_proposal(caller, env.arguments["proposal_id"], note)
    return {"note_id": note_id}
