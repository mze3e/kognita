# Connecting a Kognos vault through Kognita

This first part of 4A supports whoami, get_context_pack and get_passage.
Install Kognos separately into the serving environment. In the root config
for `kognita serve --mcp --root-config config.json`, use this server entry
in place of an HTTP backend. Replace the example values with the exact
registered delegation and a dedicated index outside the vault.

```json
{
  "name": "brain",
  "kognos": {
    "vault": "/srv/vault",
    "index": "/srv/index.sqlite",
    "grants": [{
      "agent": "research",
      "principal": "alice",
      "purpose": "COLLABORATION",
      "delegation_id": "replace-with-delegation-id",
      "collections": ["policies"],
      "zones": ["advisory"],
      "max_classification": "internal"
    }]
  }
}
```

Keep the vault, index and config inaccessible to the agent. Give each
delegation only collections and zones whose entire contents it may see.
These are the boundaries of Kognos retrieval. Separate different clients'
data before granting access. The deployment still needs approved tool
permissions, fields, workload credentials and a live delegation. Use a
bound run for sensitive content.

## Decision log

* Mount the dispatcher in the proxy so the connected vault exposes no
  second HTTP endpoint and needs no upstream MCP session.
* Match all four identity fields to avoid carrying access across a change
  of principal, purpose or delegation. The agent supplies no vault scope.
* Hold the mode lock through refresh and retrieval. Use a single SQLite
  snapshot and refuse drafts. This serializes access to a vault.
* Keep writes closed until a separately verified write can be bound to
  the exact note and protected against replay and cancellation.

Run the integration test with
`PYTHONPATH=../kognos/src uv run pytest tests/test_kognos_mount.py`.
