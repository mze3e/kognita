# Connecting a Kognos vault through Kognita

The mount supports whoami, get_context_pack, get_passage and optional relationship writes.
Install Kognos separately into the serving environment. In the root config
for `kognita serve --mcp --root-config config.json`, use this server entry
in place of an HTTP backend. Replace the example values with the exact
registered delegation and a dedicated index outside the vault.

```json
{
  "name": "brain",
  "kognos": {
    "vault": "/srv/vault",
    "disclose_governance": true,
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
* Use a separately enrolled Ed25519 key for the person verifying an
  inference. A free-text verifier name cannot establish identity. Keep
  private keys outside the runtime and outside the agent's reach.
* Split proposal and application. Each irreversible operation needs its
  own live Kognita approval. Cancellation is confirmed only before the
  Kognos gate begins committing. Later interruptions retain the existing
  uncertain-action tracking until the worker settles.

Run the integration test with
`PYTHONPATH=../kognos/src uv run pytest tests/test_kognos_mount.py`.

## Enabling relationship memory

Install the signing extra. Use a dedicated collection and zone for one
client, a ceiling of confidential or restricted, and a grant with a
`write` object. Its exact fields are `client_id`, `collection`, `zone`,
`classification`, `verifier` and `public_key`. The classification must
equal the grant ceiling. Configure the verifier's canonical person ID and
their raw Ed25519 public key in hex. The operator must verify that the key
belongs to a different person from the principal and is controlled only
by that verifier. Do not use aliases or shared accounts.

Both tools require an approved draft permission at level 3 with client
data enabled, a matching delegation and a live bound run. For `propose`,
send `kind` equal to `relationship` and a `payload` with string fields
`title`, `text`, `client_id`, `expires_at` (an offset-aware signature
expiry) and `signature` (hex). The verifier signs the bytes returned by
`kognita._kognos.signed_content(envelope, resolved_vault_path, write)`
after checking the full note and its destination. No private key is
needed by the proxy. Invalid signatures are denied before retrieval.

After Kognita approval, retry the exact request to get a proposal ID.
Pass the same arguments and the returned `proposal_id` to
`apply_proposal`. Obtain the separate Kognita approval and retry that
request to create the file. Kognos checks the proposal's author, note
hash, scope and applied status. The signed content determines the note
path so a repeated application cannot overwrite a prior note.

The HTTP integration test uses sibling Kontexa and Kognos checkouts,
Node 22 and the signing extra. It provisions a test deployment, a bound
run and a verifier key. Approval happens through Kognita's Python API.

## Governance reference disclosure

The operator must opt in with `disclose_governance: true` before mounting
the vault. This separately authorizes disclosure of decision and evidence
identifiers, rule citations and release outcome in MCP metadata. A hold
can also disclose its approval identifier and expiry. Vault content still
goes through the approved response field policy. Only the proxy creates
these governance references. A released write records the underlying
decision outcome separately from its release.

A proxy crash during a pending action can leave recovery paused. Avoid
retrying an uncertain write blindly. Check the evidence, pending action
and proposal status before recovery. A timeout does not confirm rollback.

For a file-backed SQLite evidence database on a local POSIX filesystem,
an interrupted mounted read records the identity of a worker lock next
to the database. Recovery checks that the exact file is still present and
can be exclusively locked before treating the read as stopped. Never
replace these files. A missing lock, an unknown action or a write with
unconfirmed settlement stays pending. Lock files from interrupted reads
may remain after recovery. The directory must be private to Kognita.
