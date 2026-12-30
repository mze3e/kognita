# Domain controls for a host decision

Use `kognita.packs.scope.read_domain(root, expect=...)` to inspect a pinned
copy of a control pack. Set `ontology` in pack.toml and declare each rule
input under `[facts]` as string, boolean or integer. The initial subset
supports attribute lists and required boolean flags. A domain pack cannot
provide client records, product records or evaluators. Ordinary pack
loading refuses scoped controls to prevent loss of their restrictions.

The host authenticates the client and supplies the entire active pack set,
trusted facts, client domains, registered agent domains and domains for
every configured system trigger. Call `bind_domains` on a fresh policy
snapshot per request. Pass that returned snapshot to `decide`. A workload
requires a current credential. Missing domain declarations select all
packs. A declared domain that no active pack covers is refused with
`DOMAIN-UNKNOWN`, so a misspelling cannot drop a control. A missing or invalid fact escalates a pass and preserves a refusal.
The scope checks are additive and cannot be removed by an evaluator overlay
or an engagement callback. No active check means client-facing work fails.

This is an opt-in Python host interface. Persistent activation, distribution
discovery and automatic binding at every ingress are separate work.
A digest comparison does not authenticate an approver. Do not use this
interface to activate an unreviewed pack or reuse snapshots across calls.

## Managed activation API

Use a unique, stable KOGNITA_CONTROL_DEPLOYMENT per evidence store and a host-owned KOGNITA_CONTROL_KEYS JSON object mapping individual operator identities to Ed25519 public PEMs. Keep enrollment, independent identity checks, private key custody and database administration outside workload control. Retain historical public keys for verification. Removing a key or later registering its identity as a workload blocks historical verification. Key rotation and recovery need a separate procedure.

Call packs.activation.preview with the full intended name-to-content-hash map, host directories and an integer Unix expiry within one hour. Each operator should inspect both inventories, the named rules, facts and the actual files for each changed hash. Both independently sign the UTF-8 canonical_json of that exact preview. Call activate in a fresh transaction with the same inputs, a mapping of names to hex signatures and the evidence writer. Commit on success and roll back on error. Omission removes a pack. An empty map withdraws all controls. All changes require both signatures, including additions.

Use active_domains on every managed snapshot and pass its complete result to bind_domains. Keep approved directories available by digest. Missing or changed data must stop the operation. This API does not automatically intercept ingress or replace legacy standalone policy administration. Use external evidence head checkpoints to detect database rollback or truncation. Chain verification alone cannot detect restoration of an older consistent database.

## Installed controls

Declare an entry point in the kognita.control_packs group, for example clinical = "example.controls.clinical". The value names a dotted data directory relative to the distribution root. Include pack.toml and listed YAML data there in the wheel. Do not put Python files, symlinks or client and product fixtures in that directory. Only unpacked installations with distribution metadata and a file inventory are supported.

packs.discovery.installed_controls returns the root and observed digest for each candidate. It never loads the entry point. Independently verify the package source, review the actual bytes and pin the approved digest. Discovery alone grants no authority. Install packages only in a trusted environment since Python installation and interpreter startup can themselves execute code.
