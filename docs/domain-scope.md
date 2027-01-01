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
