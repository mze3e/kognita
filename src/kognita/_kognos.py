"""Optional in-process Kognos backend. Only load it for an explicit mount."""
from __future__ import annotations

import json
from pathlib import Path

from kognita.exceptions import ConfigError

READS = frozenset({"whoami", "get_context_pack", "get_passage"})


class Mount:
    def __init__(self, config):
        from kognos.models import CLASSIFICATIONS

        if not isinstance(config, dict) or set(config) != {"vault", "index", "grants"}:
            raise ConfigError("Kognos needs vault, index and grants")
        self.root = Path(config["vault"]).resolve(strict=True)
        self.db = Path(config["index"]).resolve()
        if not self.root.is_dir() or self.db.is_relative_to(self.root):
            raise ConfigError("Use a vault directory and an index outside it")
        grants = config["grants"]
        if not isinstance(grants, list) or not grants:
            raise ConfigError("Missing Kognos grants")
        self.scopes = {}
        keys = ("agent", "principal", "purpose", "delegation_id")
        for grant in grants:
            if not isinstance(grant, dict) or set(grant) != {*keys, "collections", "zones", "max_classification"}:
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

    def admits(self, env, name):
        key = (env.agent_name, env.principal, env.purpose, env.delegation_id)
        return (key in self.scopes and name in READS
                and env.arguments.get("purpose", env.purpose) == env.purpose)

    def call(self, env, name):
        from kognos.index import SqliteIndex
        from kognos.models import CallerContext
        from kognos.service import FirmBrainService, dispatch_mcp_tool
        from kognos.writeback import direct_lock, is_open

        if not self.admits(env, name):
            raise PermissionError("KOGNOS-SCOPE")
        collections, zones, ceiling = self.scopes[env.agent_name, env.principal, env.purpose, env.delegation_id]
        caller = CallerContext(env.agent_name, env.purpose, list(collections), list(zones), ceiling,
                               allow_drafts=False, propose_locked=True)
        with direct_lock(self.root):
            if is_open(self.root):
                raise PermissionError("KOGNOS-MODE")
            index = SqliteIndex(self.db)
            try:
                if index.sync_vault(self.root)["failed"]:
                    raise PermissionError("KOGNOS-INDEX")
                index.conn.execute("BEGIN")
                value = dispatch_mcp_tool(FirmBrainService(index), caller, name, dict(env.arguments))
                return {"content": [{"type": "text", "text": json.dumps(value, allow_nan=False)}]}
            finally:
                index.close()
