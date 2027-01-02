# Domain controls for a host decision

Use `kognita.packs.scope.read_domain(root, expect=...)` to inspect a pinned
copy of a control pack. Set `ontology` in pack.toml and declare each rule
input under `[facts]` as string, boolean or integer. The initial subset
supports attribute lists, required boolean flags and principal equality. A domain pack cannot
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

This is an opt-in Python host interface. To apply the managed set to every
decision without per-call glue, see Automatic binding below.
A digest comparison does not authenticate an approver. Do not use this
interface to activate an unreviewed pack or reuse snapshots across calls.

## Managed activation API

Use a unique, stable KOGNITA_CONTROL_DEPLOYMENT per evidence store and a host-owned KOGNITA_CONTROL_KEYS JSON object mapping individual operator identities to Ed25519 public PEMs. Keep enrollment, independent identity checks, private key custody and database administration outside workload control. Retain historical public keys for verification. Removing a key or later registering its identity as a workload blocks historical verification. Key rotation and recovery need a separate procedure.

Call packs.activation.preview with the full intended name-to-content-hash map, host directories and an integer Unix expiry within one hour. Each operator should inspect both inventories, the named rules, facts and the actual files for each changed hash. Both independently sign the UTF-8 canonical_json of that exact preview. Call activate in a fresh transaction with the same inputs, a mapping of names to hex signatures and the evidence writer. Commit on success and roll back on error. Omission removes a pack. An empty map withdraws all controls. All changes require both signatures, including additions.

Use active_domains on every managed snapshot and pass its complete result to bind_domains. Keep approved directories available by digest. Missing or changed data must stop the operation. Activation takes effect only in enrolled processes, and an unenrolled process refuses every decision while controls are active. This API does not replace legacy standalone policy administration. Use external evidence head checkpoints to detect database rollback or truncation. Chain verification alone cannot detect restoration of an older consistent database.

## Automatic binding

Call packs.ingress.enroll(engine, DomainIngress(...)) once per process before serving. Supply the approved pack roots, a resolve function, and the registered domains of each workload and system trigger. Every snapshot loaded on that engine then carries the signed active set, so the gateway, the MCP proxy, tools, retrieval and approval resume apply the same controls.

resolve(clients, envelope) returns a ClientScope with the client's domains and trusted facts. The clients value holds the client of the live delegation and any client the call names. Take facts from host records, never from envelope arguments. A domains value of None selects every control.

- A workload without a live credential is refused with DOMAIN-IDENTITY.
- A changed pack, a failed resolver or an invalid result is refused with DOMAIN-UNAVAILABLE.
- While any control is active, a process or engine that was not enrolled is refused with DOMAIN-UNBOUND. A restart therefore cannot drop controls in silence.
- A resumed approval is checked again against the current set, facts and credential. A hold never keeps the earlier result.

Enrollment cannot be replaced in a running process. Each decision reads the pack files again and verifies the evidence chain, so measure latency on the target store. Replay of past decisions does not apply current controls.

## Installed controls

Declare an entry point in the kognita.control_packs group, for example clinical = "example.controls.clinical". The value names a dotted data directory relative to the distribution root. Include pack.toml and listed YAML data there in the wheel. Do not put Python files, symlinks or client and product fixtures in that directory. Only unpacked installations with distribution metadata and a file inventory are supported.

packs.discovery.installed_controls returns the root and observed digest for each candidate. It never loads the entry point. Independently verify the package source, review the actual bytes and pin the approved digest. Discovery alone grants no authority. Install packages only in a trusted environment since Python installation and interpreter startup can themselves execute code.

## Assignment checks

A pack can use the existing `PRINCIPAL_EQUALITY` rule with `equals` set to
one fact declared as a string. The host resolves that fact for this decision.
For example, the bundled banking rule names `relationship_manager`. An
unrelated pack can name `assigned_editor` without a loader change. Missing
assignments fail the comparison. The decision still includes existing checks.

The bundled banking scenarios continue to use the original fixture loader.
The compatible rule format lets operators evaluate a data-only projection
before a package migration. It does not activate a second policy or change
the bundled pack's digest.

## Measuring history-dependent cost

From a development checkout with signing dependencies installed, run
`python -m pytest -q -s tests/measure_domain_history.py`. This opt-in
measurement uses the ordinary managed clinic fixture, a synthetic resolver
and a fresh policy snapshot on each decision. It confirms that the domain
check ran. It measures snapshot loading plus decision evaluation in one
session. It excludes event insertion, HTTP, providers and request logging.

One Linux Python 3.12 run gave the following milliseconds after two warmups
per size, with 20 samples and nearest-rank p95.

| Added history events | Median | p95 |
| ---: | ---: | ---: |
| 0 | 13.508 | 17.935 |
| 100 | 30.174 | 44.721 |
| 1,000 | 84.905 | 179.278 |

Plan capacity using representative history sizes. This small sample is
descriptive and does not predict deployment latency. The existing gateway
benchmark and thresholds remain separate. Complete verification still runs
on each decision. Optimization is deferred until an independently reviewed
design preserves all current checks.

For private-banking rule or PWM mapping changes, review the corresponding
external coverage inventory first. Update the ontology revision in
`.github/workflows/pwm-coverage.yml` with the reviewed claims. This job
compares the PR contents to the pinned external inventory. The ontology
repository checks the reverse direction against its own Kognita pin.

### Offline comparison with the external banking projection

With kognita-ontologies #8 checked out alongside this repository, run

```sh
BANKING_ONTOLOGIES_ROOT=../kognita-ontologies python -m pytest -q tests/test_banking_rehearsal.py
```

This uses a temporary directory and a synthetic discussion. It checks the
full sixteen-rule inventory, the ten data-only rule inputs, their individual
results and citations, and the overall outcome with and without the extra
checks. No deployment registration changes. The six remaining rules and
the original fixture projection still require the bundled pack. Never
substitute the preview for that pack. Coordinate relocation with an approved
package release and an explicit consumer rollback plan.
