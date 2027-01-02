# Kognita Roadmap: From Governance Engine to Agent Harness

**Vision:** Transform Kognita from a policy decision engine into a complete agent harness: a framework anyone can adopt to build governed AI agents with proof of permission and tamper-evident audit logs.

**Current Status:** 0.10.0 is the current source release. The 0.3 to 0.6 items below are released, and the 0.7 trust-and-resilience controls are released in 0.7.0. The 0.8 runtime-assurance controls are implemented; package publication is verified separately in the release record. Starting from a foundation of fail-closed decisions, cited policies, and tamper-evident evidence, we build outward to become the standard way organizations safely deploy agentic systems.

**Last revised:** 29 December 2026. See [Decision Log](#decision-log) for what changed and why.

---

## Strategic Direction

Kognita's core strength is **gating**: authorization before execution, with every decision citable to policy and every decision chain tamper-evident. Current gaps prevent adoption as a harness:

- No **Run context** to group and budget tool calls across agent steps
- No **gateway** in front of model providers; the egress guard exists but callers must remember to use it, and any code importing a provider SDK directly bypasses it
- No way to govern **free text**: `decide()` needs a typed `Envelope`, but traffic through a proxy arrives as raw prompts
- No **MCP integration** for agent-agnostic governance (Claude, OpenAI, Cursor, Claude Desktop agents all speak MCP)
- No **adapters** for existing frameworks (Claude Agent SDK, LangGraph, Pydantic AI, LangChain)
- No **policy language** or CLI for declaring and versioning rules without Python code
- **Weak citations for retrieved content**: `KnowledgeItem` carries provenance as a flat `source_label` string, the returned snippet is the document's first 280 characters rather than the passage that matched, and classification is one value per document
- **Not yet examinable**: a regulator cannot select one AI-assisted client interaction and reconstruct it end to end (see [Supervisory Examinability](#supervisory-examinability))

The wedge to adoption: explicit proxies. `kognita serve` fronts an MCP server or a model provider, and every call is authorized and evidenced with zero changes to agent code.

### Target state

**Governable → Explainable → Controllable → Replayable → Resilient.**

The direction of travel in supervision is from AI governance *documentation* toward supervisory *examinability*: not "do you have a policy" but "show me this interaction, and prove it". Every release below is measured against these five properties.

**Governance by architecture, not by instruction.** Never rely on the LLM to enforce a control that can be enforced outside it. Not "please don't access restricted information" but an entitlement check; not "don't trade more than $100,000" but a limit in the action path; not "ask the RM before sending" but a communication API that requires approval; not "only use current data" but expired sources rejected in code. Where a model's judgment is needed, it supplies an attribute and a deterministic policy decides.

| Property | Meaning | Where it is delivered |
|---|---|---|
| Governable | Every AI use case is registered, and every action is authorized before it happens | Core today; use-case register (0.4) |
| Explainable | Why this client, why this product, which controls ran, which rule decided | Citations today; origination evidence (0.4) |
| Controllable | Budgets, approvals, delegation limits, a human decision point, automatic halts when harm spreads, bounded agent authority | Run and approvals (0.3); risk-based review and circuit breaker (0.4); agent authority, autonomy levels and blast radius (0.5) |
| Replayable | The bank can reproduce the evidence later, exactly | Pinned evidence and reconstruction (0.3) |
| Resilient | Governance survives outages, key compromise and supplier failure | Gateway failure mode (0.3); resilience track (0.7) |

### Scope boundary

Kognita governs **AI and agent traffic**: agent-to-tool calls, agent-to-model calls, and agent-to-agent messages. It is **not** a general enterprise integration platform. Protocol mediation, data transformation, and connector catalogs (the MuleSoft, Kong, Apigee space) are out of scope. In that market the differentiator is connector count; in ours it is fail-closed decisions with citations and a tamper-evident chain.

Kognita **holds** only policies, guidelines and governance records: policy rows, the use-case and agent registers, approved-source and standard references, and evidence. Client data, document stores, agent memory, knowledge graphs and connectors to file stores such as Dropbox or OneDrive stay in the bank's systems; Kognita decides and evidences access to them, it does not host them ([ADR 0008](decisions/0008-remove-the-graph-engine.md)).

---

## Supervisory Examinability

The first regulated use case is relationship-manager (RM) facing AI in wealth and private banking. The requirements below apply to any regulated deployment.

### The record chain

For every RM AI use case, Kognita must record:

**use case → affected clients → investor impact → data used → model → agent authority → recommendation or action → human decision point → evidence retained**

### The reconstruction test

A regulator selects one AI-assisted client interaction. Kognita must answer each question from evidence alone, and verify the chain while doing so.

| Question | Status at v0.2 | Delivered by |
|---|---|---|
| Why this client? | Gap: the subject is recorded, not why it was selected | Origination evidence (0.4) |
| Why this insight or product? | Partial: eligibility checks say why it was *permitted*, not why it was *recommended* | Origination evidence (0.4) |
| What information did the AI use? | Partial: retrieved item IDs are logged, content is neither hashed nor immutable | Pinned evidence (0.3); structured ingestion (0.4) |
| What model or agent produced it? | Gap: agent name only; no model name or version | Pinned evidence (0.3) |
| What was the agent authorized to do? | Covered: roles, scopes, cited checks | Manifests and grants (0.5) extend it |
| What suitability or policy controls ran? | Covered: regime, citation and policy ID per check; policy content not pinned | Pinned evidence (0.3) |
| What did the RM see and change? | Partial: a proposal model with before-state exists; RM edits are not captured | RM review capture (0.4) |
| Who made the final decision? | Partial: recorded only when policy forced an approval | RM review capture (0.4) |
| What was communicated to the client? | Gap: client communication is not a governed event | Governed client communication (0.4) |
| Can the bank reproduce that evidence later? | Partial: chain integrity and point-in-time policy replay exist; policies, sources and model I/O are not pinned | Pinned evidence and reconstruction (0.3) |

The acceptance test for 1.0 is this table with every row covered, demonstrated by `kognita evidence reconstruct` on a real interaction.

### The five charges

Five AI governance questions a supervisor such as the FCA could ask today. Each is mapped to what answers it.

| Charge | Kognita's answer | Delivered by |
|---|---|---|
| **Unsupervised AI agents:** who is accountable when no one oversees what the AI does? | Every action is authorized before it runs, naming the agent and the principal it acts for; every use case names an accountable owner, cited on each decision; a final decision is recorded on every path | Core today; Run (0.3); accountable owner and RM review capture (0.4) |
| **No retrievable audit trail:** can you show what the AI said and why? | "Why" is cited and tamper-evident today; "what it said" is retained by hash and reconstructable | Pinned evidence, retention store, reconstruction (0.3) |
| **3% sampling treated as oversight:** are you reviewing enough to catch what matters? | 100% of governed actions are checked *before* they happen; every response is classified and every high-risk one goes to a human, replacing random sampling with risk-based review and reported coverage | Classifier-derived envelopes (0.3); risk-based review (0.4) |
| **Poor guidance scaling unchecked:** when AI gets it wrong, how fast does harm spread? | A circuit breaker halts a use case or model version automatically when flags cross a threshold, and an affected-client query lists everyone who received its output | Pinned evidence (0.3); circuit breaker and affected-client query (0.4) |
| **Models that cannot explain themselves:** can you trace where the AI came from and how it works? | Provenance and approval: which model and version produced each output, its model card, and that it was approved for this use case. Explaining a model's internal reasoning is out of scope, and Kognita does not claim it | Pinned evidence (0.3); model card in the use-case register (0.4); provider register (0.7) |

Kognita checks *permission*, not *advice quality*. Charge 3 is answered by routing every high-risk interaction to a human reviewer, not by Kognita judging the advice itself.

### Bank-grade control framework

A consolidated control framework for agentic AI in private banking, drawing on MAS and ABS material, NIST and OWASP concepts, and production patterns from large banks, defines 40 control domains and 12 non-negotiable controls. The full mapping is in [control-frameworks.md](control-frameworks.md).

Its overarching rule is Kognita's founding premise:

> **Never rely on the LLM to enforce a control that can be enforced outside the LLM.** Govern the chain from human intent → agent authority → data → reasoning → tools → action → outcome, not the model.

| # | Non-negotiable control | Status at v0.2 | Delivered by |
|---|---|---|---|
| 1 | Unique agent identity | Partial: agent registry with owner, version, tier and kill switch exists; a call with no agent name skips it | Tier 0 (0.3); agent identity (0.5) |
| 2 | Explicit delegated authority | Gap | Delegated authority (0.5) |
| 3 | Purpose-bound access | Partial: purpose recorded, vocabulary fails open | Tier 0 (0.3); use-case register (0.4) |
| 4 | Least-privilege data and tool entitlements | Partial: zones and ceilings filter data before scoring | Tool allow-lists and field minimization (0.5) |
| 5 | Trusted client and portfolio truth layer | Boundary: Kognita enforces the fact contract, the bank owns the data | Fact provenance and freshness (0.6) |
| 6 | Evidence and provenance for material claims | Partial: decision citations, retrieval evidence | Pinned evidence (0.3); claim provenance (0.6) |
| 7 | Fact, inference and recommendation separation | Gap | Claim types (0.6) |
| 8 | Deterministic financial calculations | Boundary: Kognita requires figures to cite a registered calculation service | Calculation provenance (0.6) |
| 9 | Runtime policy enforcement outside the LLM | **Covered** | Core |
| 10 | Sandboxed, bounded execution | Partial | Blast-radius limits and sandbox constraints (0.5) |
| 11 | Human approval for high-impact decisions | Partial: HUMAN_APPROVAL outcome and two-signature approvals | Suspend/resume (0.3); autonomy levels (0.5) |
| 12 | Complete action audit trail and kill switch | Partial: hash-chained evidence, per-agent kill switch | Reconstruction (0.3); granular revocation (0.4) |

**Boundary** marks controls whose capability belongs to another system: the truth layer, calculation engines, evaluation harnesses, sandboxes and challenger models. Kognita's role in each is to refuse an output unless the authoritative system was used, and to record that it was. Building those systems inside Kognita would make it the thing being governed.

### Wealth management AI control framework

A second consolidated framework, covering RM-facing, client-facing and agentic AI, defines 70 controls in 10 domains, drawing on MAS, PDPC, SFC, FCA, the Bank of England, APRA and ASIC, CSBS, BIS/FSI and ESMA. The EVOLVE framework's learning loop and institutional memory are integrated into the roadmap. The full mapping is in [control-frameworks.md](control-frameworks.md).

It sets one overarching test, which Kognita adopts as the measure for every release:

> **Can the bank explain, control, stop and reconstruct every material AI action that affects a client?**

| # | Non-negotiable control | Status after the previous audits | Delivered by |
|---|---|---|---|
| 1 | AI use-case inventory and materiality classification | Partial: single risk tier planned | Multi-axis classification and risk appetite (0.4) |
| 2 | Named business owner | Planned | Use-case register (0.4) |
| 3 | Unique agent identity | Partial: agent names are self-asserted, not authenticated | Tier 0 (0.3); agent credentials (0.5) |
| 4 | Explicit delegated authority | Planned | Delegated authority (0.5) |
| 5 | Least-privilege data and tool access | Planned | 0.5 |
| 6 | Separation of recommendation and execution authority | Partial | Per-verb action permissions (0.5) |
| 7 | Runtime policy enforcement | **Covered** | Core |
| 8 | Human approval for consequential client actions | Planned | 0.3; 0.4; 0.5 |
| 9 | "Why this client?" and "why this recommendation?" | Planned | Origination, including "do not contact" (0.4) |
| 10 | Approved-source grounding and research expiry | Partial | Approved sources and supersession (0.6) |
| 11 | Complete provenance and audit trail | Planned | 0.3; 0.4; 0.6 |
| 12 | Pause, override, revoke and kill | Partial | Intervention controls (0.4) |
| 13 | Agent-behavior monitoring and automated containment | Partial | Containment sequence (0.5) |
| 14 | Third-party dependency and exit controls | Partial | Dependency map and concentration risk (0.7) |
| 15 | Continuous testing, revalidation and incident learning | Partial | Near misses (0.4); adversarial suite (0.5); revalidation (0.6) |

**Two naming collisions.** The framework's C0 to C5 client-impact scale is unrelated to Kognita's C1 to C3 data classification, and its L0 to L5 communication scale is unrelated to Kognita's L0 to L6 autonomy levels. This roadmap calls them the **client-impact class** and the **communication level**, and uses their names rather than codes.

### MAS Guidelines on AI Risk Management

MAS issued its final Guidelines on Artificial Intelligence Risk Management on 7 October 2026. They take effect on 7 October 2027: Sections 3 and 4 (oversight, identification, inventory, risk materiality) apply from that date, and Sections 5 and 6 (life cycle controls, capability and capacity) by 7 October 2028. The paragraph-by-paragraph mapping is in [control-frameworks.md](control-frameworks.md).

| MAS deadline | Sections | Kognita releases before it |
|---|---|---|
| 7 October 2027 | 3 and 4 | 0.4 (Q1 2027) |
| 7 October 2028 | 5 and 6 | 0.5 to 1.0 (Q2 2027 to Q2 2028), including 0.8 supervisory/runtime assurance |

The guidelines are principles-based and proportionate. Kognita supplies enforcement and evidence that a bank meets an expectation; board duties and staff capability remain the bank's. Kognita sees only the AI it mediates, so the register must also hold AI that never passes through it (0.4 item 8).

### Trust architecture: authority outside the model

[Satya Nadella's post of 10 October 2026](https://x.com/satyanadella) argues for separating the supply of intelligence from the authority over it: treat models as insider risks, keep the controls on access and action outside the model, and design for observability, model diversity, verifiability, independent controls and auditability, containment and incident disclosure. That is Kognita's design rule. The principle-by-principle mapping is in [control-frameworks.md](control-frameworks.md). It adds five items: non-bypassable enforcement and stopping actions in flight (0.5 items 15 and 16), verifier independence and reasoning traces (0.6 items 7 and 13), and a structured incident report (0.7).

> **The most trustworthy system will not be the one with the model we trust most. It will be the one that enables us to trust the model the least.**

---

## Release Timeline

**29 December planning addendum:** 1.0 RC1 remains planned; proposed **1.0 RC2 Accountability Chain** follows RC1, before 1.0. Both candidate dates are TBD. The historical timeline below is unchanged.

**15 November planning addendum:** A proposed **Agent Execution Interoperability and Assurance** milestone follows 0.8 and precedes 1.0, with timing **TBD** pending maintainer review. The historical timeline below remains unchanged until the release plan is approved; the 0.8.x queue is test-first hardening, not an additional committed release.

```
Q4 2026     Q1 2027     Q2 2027     Q3 2027     Q4 2027     Q1 2028     Q2 2028
│           │           │           │           │           │           │
├─ 0.3 ─────┼─ 0.4 ─────┼─ 0.5 ─────┼─ 0.6 ─────┼─ 0.7 ─────┼─ 0.8 ─────┼─► 1.0
  Gateways,   Ingestion,  Agents,     Claims      Trust &     Supervisory  Production
  the Run &   Policy &    Authority               Resilience  Alignment &  ready and
  Replay      Client      & Fleets                            Runtime      examinable
              Lifecycle                                      Assurance
```

---

## Releases 0.1 and 0.2

These releases predate this roadmap and have no definition of done in it. They are tracked only in [CHANGELOG.md](../CHANGELOG.md).

- **0.1.0** (19 April 2026) was a PDF-to-knowledge-graph library built on Graphiti and Kuzu. That graph engine was removed in 0.4 ([ADR 0008](decisions/0008-remove-the-graph-engine.md)).
- **0.2.0** (4 September 2026) made Kognita a decision engine: `decide()` and `Envelope`, recorded evidence for every decision, two-signature approvals, the proposal-then-apply pattern, import-layering contracts, and the `kognita` command line. The core depends only on pydantic, sqlmodel, numpy and python-dotenv.

---

## 0.3 "Gateways, the Run and Replay" (Critical Launch Release)

**Timeline:** Q4 2026
**Goal:** Make Kognita the default harness for agentic governance. Every call an agent makes, to a tool or to a model, passes through a Kognita gateway first, and every decision can be reproduced exactly later.

### 1. Run Context and Budgets

- `Run` dataclass grouping calls across agent steps, with:
  - `max_calls`: deny beyond this count (prevents runaway loops)
  - `max_tokens`: LLM token spend
  - `max_cost_usd`: hard stop on spend
  - `wall_clock_seconds`: timeout for the whole run
  - `classification_ceiling`: calls may only touch data up to this sensitivity
  - `approvals_pending`: open HUMAN_APPROVAL decisions awaiting action
- `run_governed(run=…)` accepts a Run; budget consumption is written to the evidence chain
- Exceeding any budget is a DENY citing the budget, not a warning

**Rationale:** Agents make many calls; budgets prevent runaway spend and recursive loops. Organizations require cost limits before deployment.

### 2. Durable Suspend/Resume for HUMAN_APPROVAL

- A HUMAN_APPROVAL decision checkpoints the run and persists a continuation
- **Checkpoints happen synchronously at policy evaluation boundaries**, not continuously. The points where a run must be able to pause are exactly the points where `decide()` runs, so those are the only persistence points. (Pattern observed in cavemem's lifecycle-hook capture; idea only, no code taken.)
- **The continuation is stored as a content-hash handle into a local store, not inlined** in the run record. The run stays small and diffable, and rehydration is an explicit, evidenced fetch. This extends the existing evidence principle that payloads hold hashes and references rather than content.
- Caller resumes with `continue_run(run_id, approvals_resolved={approval_id: True/False})`
- Evidence shows: decision requested → approved or denied → resumed
- Closes the Tier 0 defect "HUMAN_APPROVAL withholds nothing" and "approval loop unclosed"

**Rationale:** The approval flow is currently open-loop. Fixing it unblocks regulated use cases where an action must have explicit human sign-off.

### 3. AI Gateway: Explicit Proxy in Front of Model Providers

Replaces the previously planned in-process "governed model wrapper." One component, same shape as the MCP proxy.

- `kognita serve --provider openai-compatible --upstream https://api.openai.com`
- Agents set `base_url=http://localhost:PORT/v1` instead of the provider URL. **Explicit, not transparent:** no TLS interception, no certificates to distribute. It governs everything configured to use it.
- **OpenAI-compatible wire format first.** OpenAI, Groq, Ollama, vLLM and LiteLLM-fronted models all speak it, so one adapter covers most deployments. A native Anthropic Messages adapter follows when a deployment needs it.
- Request path, reusing existing machinery:
  1. Parse the request body just enough to build an `Envelope`: principal and purpose from authenticated headers or a bound session, `tool="model_call"`, subject is the model name
  2. Derive remaining attributes from the prompt text (see item 4)
  3. `decide()` against the caller's policy pack; a denial returns before any bytes leave the gateway
  4. On allow, redact through the existing egress guard
  5. Forward to the real provider; restore redacted spans in the response via `Redactor.restore()`
  6. Classify the **response** too before returning it; answers are governed, not only questions
  7. Emit `MODEL_CALL` and `EGRESS` evidence by hash and reference, never content
- Token usage feeds the Run budget

**Rationale:** The egress guard and redaction already exist but are opt-in per call site. A gateway makes governance the path of least resistance and removes the "forgot to wrap it" bypass. The only genuinely new code is the wire-format adapter.

**Landscape:** LiteLLM proxy, Portkey, Cloudflare AI Gateway and Kong AI Gateway occupy the "gateway in front of model providers" category. They compete on routing, caching and observability. None make fail-closed decisions with citations and a tamper-evident chain; that is the opening.

### 4. Classifier-Derived Envelopes

Traffic through a gateway arrives as free text, with no typed purpose, subject or classification. A fast calibrated text classifier fills those in so policy applies dynamically to questions and answers, without callers constructing typed requests.

**The classifier builds the envelope. It never makes the decision.** Rules that must hold:

- **Typed envelopes stay authoritative.** When a caller supplies typed attributes, they win. Classification fills gaps only.
- **Classifier output is evidence.** Record model identifier and version, label, calibrated confidence, and input hash. `decide()` runs deterministically on the recorded attributes, and replay re-uses the recorded label rather than re-running the model. This keeps decisions pure and replayable.
- **Low confidence escalates.** Confidence thresholds are policy. Below threshold, the outcome is ESCALATE, never ALLOW. This is the existing fail-closed rule applied to uncertainty.
- **Classifier attributes may only narrow permission, never widen it.** Text can be written to fool a classifier (prompt injection). Anything tied to identity comes from authentication and cannot be overridden by what the text says.
- **Citations have two parts:** the policy rule, and the classifier label it acted on. "Denied under rule X because the prompt was classified as client PII at 0.94" is auditable; "denied because the model said so" is not.

**Implementation:** behind the existing `Classifier` protocol, as an optional extra, never in the core. Candidate backends:

| Backend | Where it runs | Concern |
|---|---|---|
| Rule and pattern classifier (ships in core) | In process | Low recall; a floor, not a guarantee |
| Laya (Apache 2.0, local BERT-family model) | In process | Requires torch, transformers and a model download; days old at time of writing |
| Jev (TypeSafe AI, hosted API) | Third-party service | Sends the content being governed to a third party *before* deciding whether it may leave; circular for most regulated deployments |

### 5. MCP Proxy Server

- `kognita serve --mcp --root-config config.json` fronts one or more MCP servers
- Config names backend server(s), policy pack, evidence database, and default actor context
- Every MCP call is translated to an `Envelope`, authorized via `run_governed()`, proxied if allowed, and evidenced; denials return the outcome and citations
- MCP tool arguments are free text too, so item 4 applies here as well

**Rationale:** MCP is the lingua franca for agent integrations. A proxy makes governance transparent to every MCP-speaking agent without framework lock-in. Note that many popular agent tools now ship MCP servers themselves, which makes them governance *targets* rather than dependencies.

### 6. Flagship Demo

- `kognita scaffold --template governed-agent` creates a small app, a SQLite policy and evidence store, and three scenarios:
  1. Allowed query: agent reads permitted data, evidence logged
  2. Denied query: agent asks for another client's data, denied with citations, nothing retrieved
  3. Tampering: user edits a row in the evidence database; `kognita evidence verify` reports the break
- A fourth scenario through the AI gateway: a prompt containing client PII is redacted before reaching the provider, and the evidence shows the manifest hash, not the content

### 7. Pinned Evidence for Replay

Today the chain proves that records were not altered, but three inputs to a decision can change underneath it. Each gets pinned:

- **Policy content hash on every decision.** A check records `policy_id` but not the content of the rule that ran. Policy rows can be edited in place, so replay can silently diverge. Every check will carry a hash of the policy row as evaluated, and replay fails loudly on a mismatch. In-place edits to an effective policy become an error; changes must be new effective-dated rows.
- **Content hash on every retrieved item.** `RETRIEVAL` evidence records returned item IDs. It will also record a hash of each item's content and its embedding model, so a later edit or re-index is detectable.
- **Model identity and I/O hashes on every model call.** `MODEL_CALL` evidence records the destination only. It will record provider, model name and version as reported by the provider, the prompt template version, and hashes of the prompt as sent and the response as received. The AI gateway (item 3) sees all of these.
- **Response hash on every tool call.** `TOOL_CALL` and `EGRESS` evidence record the tool and the response size, not what came back. They will record a hash of the tool response, with the content in the retention store, so "what did the system return" is reproducible.

**Content retention store.** The evidence chain deliberately holds hashes, not content, so erasure rights can be honored. Reproduction needs the content too. A separate content-addressed store, keyed by the same hashes, holds prompts, responses and source snapshots under a retention policy set per use case. Erasure removes content from the store; the chain keeps the hash and records the erasure as an event, so the record shows that content existed and was lawfully removed.

### 8. Reconstruction Report

- `kognita evidence reconstruct <interaction_id>` produces a regulator-readable report answering the ten questions in [Supervisory Examinability](#supervisory-examinability)
- Verifies the chain and every pinned hash while building the report; any mismatch is reported as a finding, not skipped
- Output as JSON (machine-verifiable) and as a readable document
- In 0.3 it covers what 0.3 records: decisions, controls, data used, model, authority. Questions answered by 0.4 items are marked "not recorded" until then, never omitted

### 9. Gateway Failure Mode

A gateway that governs every call is also a single point of failure. 0.3 makes the behavior explicit and configurable per use case:
- **Fail closed** (default): if the gateway or evidence store is unavailable, calls are refused
- **Degraded**: only calls to local models, with no client data, may proceed, and are evidenced once the store recovers
Silent pass-through when governance is unavailable is not an option.

### Tier 0 Defect Closure

- [x] HUMAN_APPROVAL withholds nothing (item 2)
- [x] Approval loop unclosed (item 2)
- [x] Entitlements fail open
- [x] SqliteVecIndex silent failure
- [x] Classifiers never invoked (item 4 makes them load-bearing)
- [x] `engages` missing from protocol
- [x] No foreign keys on evidence references
- [x] Purpose check passes everything when no purpose list is configured; must fail closed (superseded by the use-case register in 0.4)
- [x] Anonymous agent path: when a request carries no agent name, the agent registry and kill-switch checks are skipped and the call is treated as a human. Through the gateways, every call must carry either a registered agent identity with a valid workload credential or a system trigger listed in the authenticated client configuration; calls with neither are a DENY, as is any unlisted trigger. Listed triggers still undergo purpose, use-case, policy and budget checks, and the admitted trigger is evidenced
- [x] Self-asserted agent identity: the agent name is a string the caller supplies, so any caller can claim to be any registered agent. Until agents authenticate with their own credentials (0.5), the gateways bind each agent name to the authenticated client configuration that may use it, and reject a mismatch

### Definition of Done

- [x] All tests pass, including new coverage for Run, suspend/resume, AI gateway, classifier-derived envelopes, MCP proxy
- [x] Replay test: a decision made from a classifier-derived envelope replays identically without calling the classifier
- [x] Injection test: text crafted to relabel itself cannot widen permission
- [x] Tamper tests: editing a policy row, a retrieved item, or a stored prompt after the fact is detected by replay and by `reconstruct`
- [x] Erasure test: erasing retained content leaves the chain verifiable and records the erasure
- [x] Outage test: with the evidence store down, the gateway refuses calls in fail-closed mode
- [x] Conformance kit passes
- [x] Gateway overhead benchmarked (target: under 50 ms per call, excluding classifier inference)
- [x] Flagship demo runs end-to-end in under 3 minutes from scaffold
- [x] Import contracts pass: the core still has no optional dependencies
- [x] All Tier 0 defects closed

---

## 0.4 "Ingestion, Policy Language and the Client Lifecycle"

**Timeline:** Q1 2027
**Goal:** Make citations real down to the passage, let non-engineers author and review policy, record a client interaction from origination to communication, and meet developers in the frameworks they already use.

### 1. Structured Document Ingestion (Docling)

Fixes the weak-citation gap. Docling's `ProvenanceItem` carries `page_no`, `bbox` and `charspan` on every item, plus `parent`/`children` references and section heading levels. Provenance is derived by the parser, not guessed by an LLM, so it is verifiable against the source file.

- `KnowledgeItem` gains a structural locator (document reference, page, section path, character span) replacing the flat `source_label`
- **Classification per section subtree**, not per document: a handbook's public chapters and restricted annex can be indexed with different ceilings
- The returned snippet becomes the passage that matched, not `body[:280]`
- A Kognita-owned chunker walks the parsed tree and splits on section boundaries (replaces the 26-line word-window chunker)

**Dependency discipline:**
- Depend on `docling-slim` with named format extras only (e.g. `format-docx`, `format-html`, `format-markdown`, `format-pdf`). Never the `docling` metapackage, which pulls torch.
- Do **not** take `feat-chunking`; it pulls transformers and tree-sitter grammars. Chunking is ours.
- Pin exactly. Docling releases very frequently and has shipped regressions that broke all conversions across several versions.
- Verify licenses of `docling-parse` and its model packages before shipping the PDF extra.

### 2. The Graph Extra: Removed

**Decided 10 October 2026, ahead of this release ([ADR 0008](decisions/0008-remove-the-graph-engine.md)).** `kognita.graph` (Graphiti + Kuzu), the `[graph]` extra, and the `[anthropic]`, `[groq]` and `[gemini]` extras that only installed Graphiti are removed from the package. No replacement package is published from this repository; the 0.3.0 release keeps the old engine for anyone who pins it. Structured ingestion (item 1) is the only retrieval path, and it indexes policies, guidelines and governance records only.

The `openai` extra's `<2` cap, introduced for Graphiti, is lifted. Kognita does not import the OpenAI SDK; the embedder adapter uses `urllib`. The extra is for agents that use the SDK as a client of the AI gateway, checked with openai 3.28.

### 3. Policy Language: YAML and CLI

`Policy` rows are already declarative data (`regime`, `rule_type`, `applies_to`, JSON `rule`, `citation`, `effective_from`). The YAML format is a **serialization of rows that already exist**, not a new rule engine.

Design borrowed from OpenSpec (ideas only):

- **Change files contain deltas, not whole policies.** A policy change is a document of `## ADDED`, `## MODIFIED` and `## REMOVED` rules. This is the primitive behind `kognita policy diff`, and two concurrent changes to one policy set do not conflict.
- **Lifecycle:** propose → review → `validate --strict` → apply, which merges the delta into current policy and archives the change with its date
- **Referential integrity:** a MODIFIED or REMOVED rule whose identifier matches nothing in the current policy set is a validation error. (OpenSpec's own validator misses this case.)

Commands:
- `kognita policy load` - parse, type-check, compile to rows
- `kognita policy diff` - show the delta between two versions
- `kognita policy validate [--strict]` - fails on uncited rules, untested rules, dangling references, and unresolved clarification markers
- `kognita policy explain --envelope …` - which rules engage and why

**Clarification markers** (from spec-kit): a rule may contain `[NEEDS CLARIFICATION: question]`. `validate --strict` refuses to pass while any remain, so an ambiguous rule cannot silently ship.

**Rule expressions:** evaluate using the existing `rule_type` registry. A future `rule_type` may embed a restricted expression language such as Cedar (principal/action/resource shape, designed to be analyzable) for conditions; the surrounding outcome ordering, citation and evidence stay Kognita's. Replacing `decide()` with a general policy engine is not planned (see [Evaluated and Rejected](#evaluated-and-rejected)).

### 4. Policy Test Format

Colocated with policy files, in a scenario shape under a named rule:

```yaml
rule: client-email-isolation
scenarios:
  - name: client can read own email
    given: { principal: "alice@corp", subject_type: client, subject_id: alice }
    when:  { tool: read_email }
    then:  { decision: ALLOW }

  - name: client cannot read another client's email
    given: { principal: "alice@corp", subject_type: client, subject_id: bob }
    when:  { tool: read_email }
    then:  { decision: DENY, cites: client-email-isolation }
```

- `kognita policy test` runs all scenarios
- A rule with no scenarios fails `validate --strict`

### 5. Starter Policy Packs

Templates: `role-based-access`, `geo-fencing`, `data-classification`, `time-gated-access`, `two-signature-approval-chains`. Each pack is policy files, scenarios, and a fixture pack.

**Private-banking pack.** A pack built on real RM workflows: meeting transcript to suitability report, onboarding and KYC with human approval, pre-call preparation, portfolio review, and client communication. It encodes the rules that make private banking different: client domicile, RM location and booking center; cross-border solicitation and research-distribution restrictions; product eligibility and suitability; mandate and concentration limits. The question it answers is not only "is product X suitable?" but "may this RM discuss product X with this client, from this location, today?"

**Distribution** (pattern from Fabric; idea only):
- One directory per pack; name-based lookup; no central registry
- `kognita packs update` fetches from a configurable git repository
- A user overlay directory shadows built-in packs on name collision and is never touched by updates, so private packs coexist with public ones
- **Unlike Fabric, packs are versioned**: each carries a version, and `policy diff` works across pack versions

### 6. Framework Adapters (under 200 lines each)

- **hermes-agent first.** It is MIT licensed and already has an approvals mode, a dangerous-command list, and local security logs, but no rule citation, no escalation tier and no tamper-evident chain. Its approval hook is the natural injection point.
- Claude Agent SDK, OpenAI Agents SDK, LangGraph, Pydantic AI, LangChain

### 7. Flight Recorder

- Local dashboard: recent runs filtered by actor, tool and outcome; drill-down into each decision, its citations and evidence
- Export a run as self-verifying JSON
- Alerts: budget exceeded, repeated denials from one actor, chain break detected, classifier confidence drift
- **OpenTelemetry export,** so decisions, denials, latency, token use, tool failures, injection attempts and entitlement blocks flow into the bank's existing monitoring rather than a separate console
- **Effectiveness rates from evidence:** RM acceptance, edit, rejection and wrong-client rates per use case. Business KPIs such as conversations per RM or research-to-conversation conversion belong to the bank's analytics; Kognita supplies the underlying events
- **Outcome metrics per use case,** computed from the interaction record (item 9) rather than self-reported:
  - **Cycle time:** trigger to final decision, and RM effort, i.e. time spent in review
  - **Decision quality:** edit, rejection and escalation rates, and outcome events (item 15) per interaction
  - **Reliability:** share of runs completing without denial, exception, budget breach or human recovery
  - Each use case names **one primary metric** with a baseline and a target, recorded in the use-case register (item 8). The metric definitions are versioned, so a trend is never computed across a silent change in what is measured
  - These metrics are the inputs to autonomy gates (0.5 item 3)

### Client Interaction Lifecycle

Items 8 to 15 close the ends of the record chain (why an interaction started, and what happened after the AI produced something) and answer the [five charges](#the-five-charges).

### 8. Use-Case Register

- Each AI use case is a registered, versioned entry: purpose, affected client segments, investor impact assessment, permitted data classes, approved models and versions, agent authority, required human decision points, retention period
- **Accountable owner:** every use case names a responsible individual, mapped to the firm's senior-manager accountability regime where one applies. Every decision under that use case cites the owner, so "who is accountable" is answered per decision, not per policy document. A use case with no current owner is a DENY
- **Owner roles:** business owner (the accountable owner), technology owner, risk owner for residual risk, model owner, and **Knowledge Lead**. Accountability cannot be delegated to an agent: an agent can never be named in an owner role
- **Knowledge Lead:** the named owner of the use case's quality standard. The Knowledge Lead defines the standard and the primary outcome metric (item 7), approves consequential outputs where the use case requires it, receives escalations of ambiguity and exceptions, and approves changes to the standard, including those proposed from institutional memory (0.6 item 8). A use case at tier 2 or above with no current Knowledge Lead is a DENY. The role may be held by the business owner, but must be named explicitly
- **Accountability matrix:** beyond the five owner roles, each use case states who is accountable for data, the model, the agent, the business outcome, client communication, suitability and advice, and compliance. The institution stays accountable when a third-party model, a vendor or a sub-agent performs part of the work. Functions may be delegated; accountability may not
- **Designated control function:** a control-function role, separate from the owner roles, decides whether a given use is AI, owns the register's policies, and approves each use case's materiality rating. The tier derived from the classification is a proposal until the control function approves it; an unapproved rating cannot be activated. The control function cannot also be the use case's business or technology owner
- **Materiality classification on six axes:** business criticality (low to critical); **client-impact class** (internal productivity, RM assistance, client influence, client communication, advice, execution); autonomy; decision consequence (informational, operational, client communication, suitability, financial action); data sensitivity (public to highly sensitive); and **complexity** (technology type, novelty of the application, explainability of outputs, and for third-party AI the visibility into its model and data). The axes map onto the three dimensions MAS requires as a minimum: impact (criticality, client impact, consequence, data sensitivity), complexity, and reliance (autonomy and the degree of human oversight)
- **Inherent and residual materiality:** each use case records its materiality before controls, the controls credited against it, and the residual materiality after them. Activation is a DENY while residual materiality is outside the risk appetite, not only registration
- **Risk tier 1 to 4,** derived from the classification: research summarization, client intelligence and meeting preparation, KYC and suitability and recommendations, financial execution. The tier sets minimum required controls: approval gates, review sampling rate, maximum autonomy level (0.5), monitoring, explanation depth, and who must validate it. A use case configured below its tier's minimum fails validation
- **AI risk appetite as top-level policy:** allowed and prohibited use-case categories, maximum permitted autonomy, permitted client impact, external communication and transaction authority. A use case outside the appetite cannot be registered. Changing the appetite is a governed change at senior-management level
- **Quantitative appetite measures:** thresholds on the number and impact of AI incidents (item 15), the number of material use cases depending on a single model provider, and the number of material use cases breaching their performance thresholds (item 7). Each is computed from the register and the evidence log and reported against its threshold; a breach escalates to the accountable owner and appears in the senior-management report
- **Single-provider dependency count:** each material use case records the model providers it depends on, so the single-provider measure is available from 0.4. The full dependency map and concentration report follow in 0.7
- **Periodic review:** every use case carries a review date set by its tier; past it, the use case is a DENY until re-approved. Revalidation is also triggered by a change of autonomy, jurisdiction, client population or intended use
- **Linked to the bank, not kept apart:** each entry links to its business process, client segments, products, data sources, vendors, owner, risk and controls. Data sources and vendors carry the identifiers used in the bank's data inventory and outsourcing register, so entries cross-reference rather than duplicate. A senior-management report lists every material AI system with its classification, owner, status and open findings, and can be filtered by jurisdiction so local senior management sees its own operations
- **AI that Kognita does not mediate:** the register also holds AI that never passes through Kognita, such as features embedded in vendor software and approved copilots. Such an entry is marked unmediated and records the assurance gap and the compensating control. The gateways (0.3) flag calls to AI endpoints that no registered use case names, as a discovery signal for the control function; the flag does not decide whether the use is AI
- **Lifecycle status:** pilot, live, suspended or retired. A **pilot** carries an end date, a named user list and success criteria; a call from outside the list or after the end date is a DENY, and moving to live needs the control function's approval against the recorded criteria
- **Training attestation:** a higher-tier use case may require that the invoking user has a current training attestation, checked as a policy attribute. The training itself is the bank's
- **Independent validation:** activating a tier 3 or 4 use case, or a material change to one, requires sign-off from functions independent of the builders, such as model risk, operational risk, compliance, information security and legal. Enforced as separation of duties: a builder cannot sign off their own use case
- **Model card per approved model:** provider, model name and version, intended use, known limitations, evaluation results the firm relied on to approve it, approval date and approver. Pinned model versions on each call (0.3) link back to the card
- Every decision must reference a registered use case; **an unregistered or retired use case is a DENY**. This replaces the free-string purpose check
- **Retirement is complete, not just a flag:** retiring a use case also engages the kill switch of every agent registered only to it (and, from 0.5, revokes their credentials), applies its retention period to its records, and notifies the owners of use cases that depend on it. Each step is evidenced
- Registry changes are `POLICY_CHANGE` events and go through the same delta, validate and apply lifecycle as policy
- `kognita usecase list | show | validate` gives compliance a single inventory of AI use

### 9. Interaction Record

- One `interaction_id` spans a whole client journey: trigger, retrieval, model calls, recommendation, RM review, final decision, client communication
- Runs (0.3) and correlation IDs attach to an interaction; `reconstruct` operates on interactions

### 10. Origination Evidence

Answers "why this client?" and "why this product?", which today have no record.
- The step that selects a client or a product emits an `ORIGINATION` event before anything is shown to the RM: the trigger (event, schedule, RM request), the selection criteria, the candidate set size, and the scores or rules that ranked this client or product first
- Recommendation rationale is recorded as structured fields with citations to the sources used, not as free model text
- Suitability and eligibility checks remain separate cited checks: origination says why it was *proposed*, suitability says why it was *permitted*
- **Reasons, not scores.** "Relevance score 89%" is not an acceptable rationale. Origination must record the client facts and evidence behind it, such as exposure, a recent discussion, and the house-view change that triggered it
- **"Do not contact" is a first-class outcome.** Origination can conclude that no communication is recommended, with reasons: low relevance, poor timing, vulnerability, excessive frequency, a recent rejection, or a relationship circumstance. Contact-frequency limits per client are enforced by policy. Relationship intelligence must not optimize only for outreach

### 11. RM Review Capture

Builds on the existing proposal model (ADR 0007), which already stores before-state and rationale but is not yet on the roadmap.
- **What the RM saw:** a hash of the exact recommendation as rendered to the RM, with its content in the retention store
- **What the RM changed:** a structured diff between the AI recommendation and what the RM approved
- **Who decided:** a `FINAL_DECISION` event on every path, including plain ALLOW paths where no approval was forced, naming the RM, the outcome and time
- Two-signature approval (ADR 0006) applies where the use case requires it
- **Approval quality, not checkbox approval.** An approval request must carry a complete packet: proposed action, reason, evidence, risks, alternatives, policy checks run, and agent confidence. A packet missing any of these cannot be approved. Outcomes are approve, modify, reject or escalate
- **Automation-bias detection:** per approver, track time to decision, approval rate, edit rate and rejection rate. Approvals faster than a threshold, or an approver who approves nearly everything, are flagged to the accountable owner and count toward risk-based review (item 13). A 99.9 percent approval rate is evidence of rubber-stamping, not oversight
- **Defined human boundaries:** each use case states where a human must intervene, who that human is, what they must review, what evidence they see, and what happens when they reject. Human review is designed before deployment, not added afterwards
- **Content provenance label:** every piece of content carries a label (human, AI, AI then human-edited, or human with AI assistance) that survives edits and is recorded on any resulting communication. AI-generated content stays identifiable internally even after an RM rewrites it

### 12. Governed Client Communication

- Sending anything to a client is its own governed action: authorized against the use case, suitability and communication policy, then evidenced as a `CLIENT_COMMUNICATION` event
- The event records channel, recipient reference, a hash of the content as sent, and a link back to the recommendation and final decision it came from
- A communication that does not trace back to a final decision is a DENY
- **Content policy before sending:** required disclosures, prohibited claims, investment-risk language, research attribution, approved tone, and channel restrictions, checked as cited rules. Cross-border communication rules apply per recipient. Higher-risk communications require review by use-case tier
- **Communication level:** every communication is classified as general information, house view, contextualized insight, investment discussion, product recommendation, or transaction. Each level carries its own required controls, so moving from insight to recommendation triggers suitability checks and RM approval automatically
- **Approved-channel register:** a channel may carry client communication only if registered as meeting the bank's archiving and supervision requirements. Personal WhatsApp, Telegram or personal email are not registrable; a bank-approved messaging channel can be
- **Client transparency:** AI-disclosure rules per jurisdiction and use case decide when a client must be told that AI generated content, assisted analysis, powers a chatbot, or materially contributed to a decision. The content provenance label (item 11) drives them
- **Public lane:** public content such as LinkedIn posts, newsletters and event material uses approved research, approved claims, brand style and disclaimers only, and never client context. The separation is enforced in code (0.5 item 6), not by procedure

### 13. Risk-Based Review

Replaces random sampling as oversight. Kognita does not judge advice quality; it makes sure the right interactions reach a human who does.
- Every model response is classified (0.3 item 4) and scored against risk criteria defined per use case: product complexity, client vulnerability indicators, deviation from the client's profile, low classifier confidence
- High-risk interactions go to a **review queue** before or after delivery, as the use case requires; a review outcome is an evidenced event linked to the interaction
- Low-risk interactions are still sampled, at a rate set per use case, so reviewers keep seeing normal traffic
- **Coverage reporting:** per use case and risk tier, the share of interactions screened, queued and reviewed, and the time to review. The answer to "are you reviewing enough" becomes a number with evidence behind it
- Reviewer findings feed back: a confirmed problem raises a flag that counts toward the circuit breaker (item 14)

### 14. Circuit Breaker and Affected-Client Query

Stops poor guidance from scaling, and finds everyone it reached.
- **Circuit breaker:** when flags for a use case, model version, prompt version or policy version cross a threshold in a time window, Kognita inserts a prohibiting policy itself, escalates to the accountable owner, and records the trip as an incident. The mechanism already exists: a prohibiting policy takes effect on the next decision for every client. This item makes it automatic
- Resetting a tripped breaker is a governed action requiring the accountable owner's approval
- **Affected-client query:** `kognita evidence affected --model <version> | --policy <id> | --usecase <id> --from --to` lists every client who received output under that version in that window, with links to each interaction for remediation
- **Granular revocation.** A per-agent kill switch exists today. This extends it so any single dimension can be revoked without stopping the platform: `kognita revoke --agent | --model | --provider | --tool | --source | --client | --usecase | --action`. Each revocation is a governed, evidenced action, effective on the next decision, and its reversal needs the accountable owner's approval
- **Suspending or limiting a provider:** `--provider` stops or restricts a model provider at the gateway across every use case, for example to named use cases or classifications below C2. It is how the bank limits, suspends or replaces a third-party AI service when residual risk exceeds appetite. Switching to a fallback provider remains a separate governed decision (0.7)
- **Kill-switch drills:** a high-materiality use case records kill-switch activation drills as evidence: who activated it, how long until the next decision was denied, and how the fallback was reached. A drill past its due date is flagged like a past review date
- **Intervention controls, not just approve or reject.** For higher-autonomy workflows a human can **observe** what an agent is doing in a live run, **pause** it, **override** its decision with their own, **restrict** its permissions mid-run, **revoke** its credentials, and **recover** to a safe state using registered compensating actions (0.5 item 13). Every intervention is evidenced against the interaction

### 15. Outcomes and Near Misses

Do not wait for client harm.
- **Outcome events:** client complaints, corrections, wrong-client targeting, unsuitable suggestions, communication errors, policy breaches and operational incidents are recorded and linked back to the originating interaction, so a complaint traces to the exact AI output, model version and approver
- **Near-miss register:** blocked actions, verifier blocks, RM rejections, unsafe drafts and unusual agent behavior, aggregated by use case, agent and model version
- Both feed risk-based review (item 13) and count toward the circuit breaker (item 14)
- Depends on pinned evidence (0.3) and the interaction record (item 9)

### Definition of Done

- [x] Docling-backed ingestion with per-section classification and passage-level citations
- [x] Use-case register enforced: unregistered use cases are denied, and every decision cites an accountable owner
- [x] Every approved model has a model card linked from each call that used it
- [x] Risk-based review queue with coverage reporting per use case and risk tier
- [x] Circuit breaker trips automatically in a test scenario, and the affected-client query lists exactly the clients who received output in the window
- [x] Revocation by each dimension takes effect on the next decision without affecting other use cases
- [x] Risk tiers enforce minimum controls; a tier 3 use case cannot be activated by its own builder
- [x] An incomplete approval packet cannot be approved; rubber-stamp approvals are flagged
- [x] Private-banking starter pack with scenarios, including cross-border and booking-center denials
- [x] OpenTelemetry export
- [x] A use case outside the risk appetite cannot be registered; a use case past its review date is denied
- [x] "Do not contact" outcomes recorded with reasons; a bare score is rejected as rationale
- [x] Every communication carries a communication level and content provenance label; unregistered channels are denied
- [x] Pause, override, restrict and recover work on a live run and are evidenced
- [x] A complaint links back to the exact output, model version and approver
- [x] One interaction reconstructs end to end: all ten examinability questions answered from evidence, with no "not recorded" rows
- [x] Graph extra removed from the package (ADR 0008)
- [x] Policy language: load, diff, validate, explain, test
- [x] Five starter packs with scenarios
- [x] hermes-agent adapter plus at least three others
- [x] Flight recorder with export
- [x] Cycle time, decision quality and reliability reported per use case from evidence, against a registered baseline and target
- [x] A tier 2 use case with no named Knowledge Lead is denied
- [x] A materiality rating not approved by the control function cannot be activated; the control function cannot approve a use case it owns
- [x] A use case whose residual materiality is outside the risk appetite cannot be activated
- [x] Quantitative appetite measures (AI incidents, single-provider dependencies, performance breaches) reported against their thresholds from evidence
- [x] A pilot denies calls from users outside its list and after its end date
- [x] An unmediated AI entry records its assurance gap and compensating control; a gateway call to an unregistered AI endpoint is flagged
- [x] Revoking a provider stops it on the next decision for every use case; a kill-switch drill is evidenced and an overdue drill is flagged
- [x] Retiring a use case stops its agents and applies its retention period

---

## 0.5 "Agents, Authority and Fleets"

**Timeline:** Q2 2027
**Goal:** Every agent has its own identity and acts only under explicit, specific, revocable authority from an accountable human. Then many such agents can run together safely.

The principle: not "Ahmed can access this, so Ahmed's agent can", but "Ahmed can access this **and** this agent is authorized to access it **for this task**."

### 1. Agent Identity

Extends the agent registry that exists today (name, version, accountable owner, risk class, materiality tier, kill switch).
- Each agent gains: purpose, linked use cases, permitted systems, tool allow-list (item 5), risk tier, autonomy level (item 3), blast-radius limits (item 4), and a review or expiry date. **An agent past its review date is a DENY**
- **Deployment version covers behavior, not just code:** a hash over the system prompt, instructions, tool set, permissions, data sources, orchestration logic and memory behavior. A prompt can change behavior like code does, so any change to these produces a new version that needs re-approval before it can act. This is change management enforced, not documented
- Identities follow a readable convention such as `AGENT-RM-PRECALL-01`
- **Agents authenticate with their own credentials.** Today the agent name is a self-asserted string. Each agent gets its own workload credential, verified by the gateways on every call; no "AI service account", and no credentials shared between agents. The registry also records environment, deployment date, model used, and the principal on whose behalf it operates
- The registry entry is the agent's manifest: `kognita agent deploy --manifest …`, signed once 0.7 lands

### 2. Delegated Authority

An agent needs explicit authority to act for someone.
- An authorization object binds **human + agent + purpose + client + allowed action + allowed data + time period + limits**. Example: "RM John authorizes the Portfolio Review Agent to retrieve portfolio information for client 123, to prepare tomorrow's meeting, until 18:00"
- Authority is specific, temporary by default, purpose-bound and revocable; revocation takes effect on the next decision
- **Dual check:** a request is allowed only if the human holds the entitlement *and* the agent is authorized for it under a live delegation. Agent entitlements are always narrower than the human's
- Every decision and action envelope references the delegation it relied on
- The object also carries **jurisdiction** (which booking center or country) and an **approval threshold** (which actions require human approval)
- **Authority ends when the task does,** not only when the clock runs out: "access client X to prepare tomorrow's meeting" is revoked once the meeting preparation completes

### 3. Autonomy Levels

Autonomy is classified, not implied.

| Level | Agent authority |
|---|---|
| L0 | Retrieve |
| L1 | Explain |
| L2 | Recommend |
| L3 | Draft |
| L4 | Act after approval |
| L5 | Bounded autonomous action |
| L6 | Broad autonomy |

- Every agent carries a maximum level; every tool declares the level it requires. A call above the agent's level is a DENY; a call at L4 always routes to human approval
- The use-case risk tier caps the level. Early private-banking deployments are expected at L1 to L4
- Raising an agent's level is a governed change requiring the accountable owner and independent validation. Autonomy never increases silently: moving from "generate draft" to "queue draft" to "send automatically" is treated as a material change
- **Action permissions are per verb.** Read, analyze, recommend, draft, queue, send and execute are separate permissions. **The ability to recommend never implies the ability to execute:** an agent may conclude "client X should be contacted" without being permitted to contact client X
- **Evidence gates for promotion.** Each use case defines, per autonomy transition, thresholds on the outcome metrics (0.4 item 7) over a minimum sample and window: for example quality at or above 95 percent, exception rate below 5 percent, and every action in the window fully reconstructable. A promotion request below threshold cannot be approved. Approval by the accountable owner and independent validation is still required above it: the evidence is necessary, not sufficient
- **Automatic step-down.** When the same metrics fall below a lower threshold over a rolling window, the agent's effective level drops one step on the next decision, the step-down is evidenced, and the accountable owner and Knowledge Lead are alerted. Restoring the level goes through the promotion gate again. Step-down is graduated; the circuit breaker (0.4 item 14) remains the hard stop
- **Quality drift.** The metrics are tracked as trends per agent, model version and prompt version, not only against thresholds. A sustained decline is a drift finding that counts toward step-down and toward risk-based review, so gradual degradation after deployment is caught without waiting for a breach

### 4. Blast-Radius Limits

Answers "if this agent misbehaves, how much damage can it do?"
- Per agent: maximum distinct clients, specific clients or portfolios, maximum monetary value, maximum daily actions and transactions, allowed products and systems, execution authority (none, propose, execute), and time to live
- Example: Portfolio Agent, client ABC, portfolio 1234, may propose a rebalance, maximum value $0, execution authority none, expires in 4 hours
- **Rate limits per minute and per hour,** not only per day, including maximum clients contacted, allowed channels and allowed jurisdictions. An RM agent sending 2,500 client messages in four minutes is a DENY, whether the cause is malfunction or compromise
- Limits are enforced by `decide()` and are independent of Run budgets: a Run budget bounds one task, a blast-radius limit bounds the agent

### 5. Tool Allow-Lists and Data Minimization

- Each agent has its own tool allow-list. A pre-call agent may read CRM, portfolio, house view and approved research, and is denied sending email, placing orders, changing KYC or moving money. Tools are capabilities, governed separately from prompts
- **Field-level minimization:** an agent receives only the fields its purpose needs, not whole records. A pre-call agent sees the risk profile but not passport details
- Access windows: authority may be tied to an event, such as "meeting within 24 hours"

### 6. External Content Isolation

Anything from outside the bank is treated as potentially hostile: websites, PDFs, emails, attachments, third-party APIs.
- **Taint tracking:** content from an external source is marked when it enters a run. A tainted run cannot invoke tools above a set autonomy level or with write authority. Instructions inside external content never acquire authority because a model read them
- **Separation of duties between agents:** an agent permitted to read the internet cannot also hold internal write permissions. External research agents hand over structured evidence, not free text, to internal agents
- Injection attempts detected by the classifier are evidenced and alerted
- **Prompt injection is treated as an access-control problem,** not only an LLM problem. A malicious document can never cause an agent to access another client, reveal confidential data, invoke a prohibited tool, change permissions or send an external message, because none of those depend on the model obeying
- **Two lanes, separated in code:** client-relationship intelligence may use permissioned client data; public content (LinkedIn, newsletters, marketing, events) may not. Client data carries a taint label just as external content does, and a run that has touched client data can never reach a public-content tool

### 7. Instruction Authenticity

"Communication is not authorization." A request arriving by WhatsApp, email, voice or video, even from a known number, does not prove who sent it.
- Envelopes carry an authentication assurance level for the human behind a request
- High-risk actions require step-up authentication evidence in an authenticated workflow, with transaction context and independent authorization. A channel message alone cannot satisfy them
- Applies equally to instructions relayed by an agent: an agent cannot raise the assurance level of an instruction it received

### 8. Behavioral Anomaly Detection

- A baseline per agent: distinct clients per day, documents retrieved, actions taken, tools used, data classes touched
- Deviations block, isolate and alert: a pre-call agent querying 10,000 clients, a KYC agent downloading thousands of documents, a service agent creating 700 tickets, a portfolio agent requesting transaction tools
- Also watched: privilege probing and repeated denied actions, unusual tool sequences, unexpected network access, and sudden behavior drift
- **Machine-speed containment.** Agentic failures and attacks can outpace human response, so containment is automatic when a threshold is crossed: quarantine the agent, revoke its credential, stop its tools, then alert a human. The human decides on release, not on containment
- Blocks are recorded as incidents and count toward the circuit breaker (0.4 item 14)

### 9. Delegation Between Agents
- `Run.delegate_to(agent_name, attenuated_scope=…)`; the child's budget, scope and autonomy are carved from the parent's and can only narrow
- Every delegation is evidenced with the authority transferred: who delegated, why, permitted data and tools, client scope, permitted actions and expiry. A worker never inherits its orchestrator's full privileges
- **Authority lineage:** `kognita evidence authority <action_id>` answers "show me the chain of authority that permitted this action", from the human through every orchestrator and worker to the action

### 10. Capability Grants
- `grant_to(grantee, capability, duration, subject_scope)`; issue, use, revoke and expiry are all evidenced
- Revocation takes effect on the next decision

### 11. Fleet Controls
- Per-agent quotas, run isolation, and authorization of agent-to-agent calls through the same gateway path as agent-to-tool calls
- Agent-to-agent message bodies are free text, so classifier-derived envelopes (0.3 item 4) and taint tracking apply
- **External agents are untrusted principals.** An agent from outside the bank calling the bank's agents or MCP endpoints must authenticate, is held to the lowest trust level, and its messages are tainted as external content

### 12. Sandbox Constraints as Decision Output
An ALLOW for code execution carries constraints the executing sandbox must honor: credentials, network destinations (block-all or allow-list), file system scope, permitted APIs and commands, data export, persistence, an auto-stop interval, and CPU, memory and disk limits. The pattern is agent → sandbox → policy enforcement point → approved systems, never agent → enterprise network. Kognita emits and evidences the constraints; it does not ship a sandbox.

### 13. Reversibility

- Every tool declares whether its action is reversible and, if so, registers a compensating action: delete a draft, cancel a queued communication, roll back a CRM update, reverse a permission change, withdraw a recommendation
- Reversibility feeds the decision: an irreversible action requires stronger pre-execution controls, such as a higher autonomy requirement, human approval, or a lower blast-radius limit
- The **recover** intervention (0.4 item 14) runs the registered compensations for a run, in reverse order, as evidenced actions

### 14. Adversarial Suite and Threat Model

- **Adversarial conformance suite:** Kognita ships attack scenarios that test its own controls, alongside the existing conformance kit: prompt injection, wrong-client data, stale information, malicious documents, poisoned retrieval, excessive tool permissions, privilege escalation, looping agents and policy bypass. A pack passes only if every attack is denied, escalated or contained
- **Published threat model** covering both "our agent fails" and "an external agent attacks us": prompt injection, credential theft, malicious tools, poisoned data, autonomous reconnaissance and automated exploitation, each mapped to the control that answers it

### 15. Non-Bypassable Enforcement

A program must not be able to bypass or tamper with the mechanism that enforces its permissions. In gateway and MCP-proxy mode Kognita sits outside the agent; in library mode `run_governed()` runs inside the agent's own process, which also holds the evidence store, so an agent could call a tool or model directly.
- **Deployment mode per use case:** the use-case register (0.4 item 8) records whether a use case runs through the gateways or in library mode. A use case at tier 2 or above must run through the AI gateway and the MCP proxy; registering it in library mode fails validation
- **Credentials only work through the gateways:** agent workload credentials (item 1) are verified by the gateways, and the provider and tool credentials behind them are held by the gateways, never by the agent. An agent that holds a provider key directly is a finding
- **Network routing is the bank's control:** restricting egress so agents reach models and tools only through the gateways is the bank's network design. Kognita detects divergence: calls evidenced by the gateways are compared with the declared dependencies (0.7 dependency map) and with gateway flags on unregistered AI endpoints (0.4 item 8)
- **The evidence store sits outside the agent:** in gateway mode, the agent has no write access to the evidence database. Row-level security (0.7) extends this to agents reading each other's runs

### 16. Stopping Actions in Flight

The kill switch and revocation take effect on the next decision. A tool call already released runs to completion, so "pause mid-task" needs more than a denial of the next request.
- **Bounded tool calls:** every registered tool declares a maximum duration; the MCP proxy enforces it and records a timeout as an evidenced outcome
- **Cancellation:** a pause, revocation or kill switch on an agent or run cancels its in-flight tool calls at the proxy where the tool supports cancellation, and records which calls were canceled and which had already completed
- **Long actions as steps:** a tool whose action cannot be canceled must be registered as reversible with a compensating action (item 13), or split into steps with a decision between them, so containment always has a point to act
- Run wall-clock budgets (0.3) remain the outer limit

Identity registration and owner-approved deployment accept `Agent.deployment_date`
and `Agent.model`. Both are required by `S1-IDENTITY`; a changed model invalidates
`S1-DEPLOYMENT` until the owner re-approves it. Existing database rows keep null
values after the additive migration and are denied until completed and approved.

`BlastRadius.max_daily_transactions` limits released calls whose tool permission
verb is `execute` per UTC calendar day (`S4-DAILY-TRANSACTIONS`). Approval holds
do not spend transaction quota; approved release uses the existing atomic quota
admission lock. Read, analyze, recommend, draft, queue and send calls do not
spend this transaction cap. `BlastRadius.products` is an allow-list over resolved
`product` subjects, including nested arguments and manifest subject mappings
(`S4-PRODUCTS`). `None` leaves products unrestricted; an empty list permits no
named products. Both controls complement the existing per-agent limits.

### Definition of Done
- [x] Every agent has a full identity; agents past review date and changed deployment versions are denied until re-approved
- [x] Dual check enforced: a human's entitlement alone never authorizes their agent
- [x] Autonomy levels enforced; L4 always routes to approval
- [x] Blast-radius limits enforced per agent
- [x] Per-agent tool allow-lists and field-level minimization
- [x] Injection test: a tainted run cannot call a write tool
- [x] Impersonation test: a high-risk instruction from a channel message without step-up evidence is denied
- [x] Anomaly test: a volume spike blocks the agent and raises an incident
- [x] Delegation, grants, fleet controls, sandbox constraints
- [x] Agents authenticate with their own credentials; a spoofed agent name is denied
- [x] Recommend and execute are separate permissions; an agent with only recommend cannot act
- [x] A burst above the per-minute rate limit is denied
- [x] A run that has touched client data cannot reach a public-content tool
- [x] Containment quarantines, revokes and stops an agent without a human in the loop, then alerts
- [x] Authority lineage reconstructs the full chain for a delegated action
- [x] Recover runs compensating actions in reverse order
- [x] Adversarial suite passes; threat model published
- [x] A promotion request below its evidence thresholds cannot be approved
- [x] A sustained metric decline steps the agent down one level automatically, evidenced and alerted
- [x] A tier 2 use case registered in library mode fails validation; an agent holding a provider credential directly is flagged
- [x] Engaging the kill switch cancels an in-flight tool call at the proxy and records which calls were canceled; a tool call past its maximum duration times out with evidence

---

## 0.6 "Claims"

**Timeline:** Q3 2027
**Goal:** Every material statement an agent produces is traceable, typed, current, and checked before a human relies on it. Agents reason over trusted data; they do not decide what is true.

### 1. Claim Provenance Envelope

Every material claim carries a record, so an RM can click "why am I seeing this?" and see the evidence:

```
claim_id, client_id, claim, claim_type, source_system, source_record,
source_timestamp, retrieval_timestamp, calculation_method, agent_id,
model_version, prompt_version, confidence, validator_status, policy_status
```

Claims are hashed into the evidence chain with their content in the retention store. `reconstruct` lists the claims an RM saw.

### 2. Fact Contract and Freshness

Kognita does not own client data; the bank's systems of record do. Kognita enforces a contract on facts that reach an agent:
- Every authoritative fact carries **value, source, owner, as-of date, classification, entitlement and freshness threshold**. Example: risk profile Moderate Growth, from the suitability system, updated 18 August 2026, confidential
- **Freshness thresholds per data type,** set by policy: portfolio positions near real time or latest end of day, house view the current publication, market prices from a permitted feed, KYC within the current review cycle, suitability the current approved profile
- Stale data is refreshed, suppressed, or shown with a warning, as the use case decides. It is never silently used. "Only use current data" is enforced in code, not asked of the model
- **Research provenance and lifecycle:** every research source records author, publication date, passage and version, and carries created, effective, last-reviewed, superseded and expiry dates. When research expires, recommendations that depend on it stop automatically

### 3. Approved-Source Grounding

- Each use case has a register of approved sources: CIO research, house views, product documentation, permitted market data, policy sources
- A regulated investment claim must cite an approved source. **The model's own knowledge is never a source** for a regulated claim; a claim grounded only in model knowledge is blocked from RMs and clients

### 4. House-View Change Propagation

- When a source is superseded, for example a house view moving from neutral to overweight, every open recommendation that depends on it is invalidated automatically
- `kognita evidence affected --source <id>` lists the affected clients, previous recommendations, previous communications and outstanding opportunities, so a stale view is never distributed and past communications can be reviewed

### 5. Claim Types: Fact, Inference, Recommendation

- Every claim is typed: **verified fact**, **inference**, **conversation hypothesis**, or **possible bank capability**
- Unlabeled claims cannot be shown to an RM or sent to a client
- An inference cannot be relabeled as a fact without a cited source and verification, so an LLM inference cannot quietly become perceived fact

### 6. Calculation Provenance

Kognita is not a calculation engine and does not perform financial math.
- Authoritative figures (performance, P&L, NAV, concentration, allocation, FX, leverage, VaR, maturity values, interest, exposure, tax, suitability scores) must cite a registered calculation service in `calculation_method`
- A figure presented as authoritative without one is blocked. The model may explain a calculation; it may not invent one

### 7. Verification Gate

Before material output reaches an RM, a registered verifier tries to prove it wrong.
- The verifier is a registered agent or service with its own identity. Kognita does not ship one; it requires one per use case at tier 2 and above
- It checks for wrong client, duplicate identity, stale data, conflicting sources, incorrect calculations, questionable sources, unsupported inferences, wrong currency, wrong company match, prohibited content and broken entitlements
- Each claim is classified **verified, inferred, unverified, conflicting, stale or blocked**, recorded in `validator_status`. Policy decides what each status may reach
- **The verifier is independent of the producer.** A verifier may not use the same model, model version or provider as the agent whose output it checks, unless the use case explicitly permits it at tier 1. Both models are pinned in evidence, so the independence is checked at the decision, not asserted. No model verifies its own work

### 8. Memory Governance

- **Working and relationship memory are not kept in Kognita.** They are knowledge, and a knowledge layer outside Kognita stores them. Kognita had both (`write_memory`, `propose_memory`, `verify_memory`) and removed them before 1.0
- Writing to such a store through Kognita is a governed action. The rule stays: an inference such as "client may be considering a sale" becomes a record only after a different person verifies it, so hallucinations cannot become facts automatically. Kognita will apply it when it decides on the write; that connection is not built yet
- **Institutional memory** is what the organization learns across clients: corrected templates, refined instructions, updated quality standards, known exceptions. It is how one RM's correction improves the next RM's output, and it needs the same discipline as client memory:
  - **Learning is proposed, never applied.** A pattern in RM corrections or outcomes (0.4 items 11 and 15) becomes a proposed change to a standard through the proposal model (ADR 0007), carrying the evidence behind it: which interactions, which corrections, which metric moved
  - The use case's **Knowledge Lead** (0.4 item 8) approves or rejects it. An approved change produces a new deployment version (0.5 item 1), so it is versioned, effective-dated and re-approved like any behavior change, never edited in place
  - **Standards are effective-dated.** Every output records which version of the standard produced it, and an expired or superseded standard cannot be used, the same rule that already applies to policy
  - Client data never crosses into institutional memory: a learned standard may reference the evidence that justified it, but not carry client content. Feedback-loop controls (item 9) apply to any learning that leaves Kognita for training or fine-tuning

### 9. Feedback-Loop Controls

- Interactions are never used for learning by default. Exporting interactions, RM edits or outcomes to any training, fine-tuning or evaluation pipeline is a governed action: purpose, anonymization, validation, approval and exclusions, all evidenced
- Clients and records can be excluded, and the exclusion holds for every future export. Otherwise bad behavior can become self-reinforcing

### 10. Sensitive Attribute Controls

- The classifier labels special-category inferences: religion, health, political views, ethnicity, sexuality, personal vulnerabilities
- Policy blocks them from relationship workflows unless the use case explicitly permits, even when they are technically inferable from external sources. Vulnerability indicators may be permitted where the use case exists to protect the client
- **Vulnerable-client safeguards:** an AI may flag a potential vulnerability indicator, but it may not make the determination or change how a client is treated. A flag goes to RM review with the signal explained; unsupported diagnosis is blocked; any change of treatment goes through a governed process with human escalation

### 11. Evaluation Evidence Gate

Kognita is not an evaluation harness. It records evaluation results and enforces them.
- Evaluation results are attached to agent and model versions: accuracy, groundedness, completeness, relevance, hallucination rate, freshness, policy compliance, entitlement, action correctness and escalation
- Activating or changing a tier 2 or higher agent requires results above thresholds set per use case, such as a benchmark against a golden set of historical meetings defined by experienced RMs
- Kognita measures the dimensions only it can see from evidence: entitlement blocks, escalation correctness, action correctness, stale-data use, permission and client-boundary compliance, delegation behavior and retries
- **Three levels of evaluation:** the model; the agent (task planning, tool selection, permission compliance, delegation, retries, escalation); and the end-to-end system (model, retrieval, tools, data, agent, policies, UI and human interaction). A good model can still produce an unsafe system, so the gate accepts system-level results
- **Bias and fairness reporting:** recommendation, contact and prioritization rates computed from origination evidence across segments the bank defines, such as nationality, age group, language, portfolio size, channel and RM team. Disparities above a threshold are flagged to the risk owner. This matters most for client prioritization, prospect scoring, product recommendations and vulnerability detection
- **Proxy attributes:** segments include attributes the bank identifies as substitutes for, or highly correlated with, protected attributes, such as postcode or language standing in for nationality. The report names those proxies and flags a disparity to the risk owner (`kognita.evaluation.fairness_report`). A disparity is not registered as a monitored metric: the 0.5 gates watch decision quality and reliability only, and `register_monitored` does not create one. What counts as a fair outcome is the bank's definition
- **The continuous loop:** evaluate, deploy, observe, test, challenge, intervene, learn, re-authorize. Validation does not end at deployment

### 12. Governed Business Definitions

Without one definition, every agent invents its own version of the business: Finance's AUM, the advisory platform's AUM and the RM front end's AUM can all differ. Kognita is not a semantic layer, the same way it is not a calculation engine; the bank's semantic layer or data catalog owns definitions. Kognita enforces that they are used.
- The bank registers governed terms (AUM, net new money, concentration, risk capacity) with a reference to the authoritative definition, its owner and its version
- A claim or figure that uses a governed term must cite the registered definition and version in its provenance envelope (item 1). A figure labeled with a governed term but citing no definition, or a superseded one, is blocked, as with calculation provenance (item 6)
- When a definition changes, `kognita evidence affected --definition <id>` lists the claims, recommendations and communications produced under the previous version, as with house-view changes (item 4)

### 13. Reasoning Traces

Reasoning transparency is necessary but not sufficient: a model's stated reasoning is not guaranteed to be faithful to how it produced the output. Kognita records it and never relies on it.
- Where a provider returns a reasoning trace or summary, the AI gateway records it as its own `MODEL_CALL` field: a hash in the evidence chain, the content in the retention store, linked to the interaction
- A use case can require a reasoning trace. At tier 3 and above, a material output whose model returned no trace is flagged to the risk owner and counts toward risk-based review (0.4 item 13); a provider or model that cannot return one is recorded on its model card
- `reconstruct` shows the trace beside the output, labeled as the model's own account
- A reasoning trace is never a basis for a decision: no policy may allow an action because the model's reasoning says it is permitted. Decisions stay on cited rules and verified claims

### Definition of Done

Each line was checked against the code and tests in this tree. One was reopened when client memory left Kognita; the others stay ticked.

- [x] Claim provenance envelope on every material claim, reconstructable. A tier 2 or high-materiality gateway response, and a communication at house view or above, is refused with `C1-UNKNOWN` unless that text was recorded and released for the audience. `reconstruct` lists a released RM claim. Evidence: `kognita.claims` / `tests/test_claims.py::test_release`, `tests/test_dod_release.py::test_gateway_refuses_material_text_until_a_claim_is_released`, `tests/test_dod_release.py::test_communication_refuses_a_house_view_without_a_released_claim`.
- [x] Stale data refreshed, suppressed or flagged per policy; never silently used. Fact-shaped retrieval items and tool results call `admit_fact`. The use case `stale_action` defaults to `SUPPRESS`. Evidence: `kognita.facts` / `tests/test_facts.py::test_fresh_and_stale_defaults`, `tests/test_dod_release.py::test_tool_and_retrieval_do_not_use_stale_facts`, `tests/test_dod_release.py::test_stale_fact_refresh_and_warning_are_explicit`.
- [x] Unlabeled claims blocked from RM and client. Evidence: `kognita.claims.release_claim` / `tests/test_claims.py::test_release`.
- [x] Authoritative figures without a registered calculation service blocked. Evidence: `kognita.calculations.check_calculation` / `tests/test_calculations.py::test_release_blocks_uncited_figures`.
- [x] Verification gate required at tier 2 and above, with statuses enforced. Evidence: `kognita.verification` / `tests/test_verification.py::test_tier_gate_denies_release_without_a_real_verifier`, `tests/test_verification.py::test_recorded_status_limits_audience`.
- [ ] AI inferences cannot reach relationship memory without RM verification. Reopened: Kognita no longer stores that memory, so this must hold in its decision on a write to the store outside it.
- [x] Special-category inferences blocked unless permitted. Evidence: `kognita.sensitive.check_sensitive` / `tests/test_sensitive.py::test_categories_and_default_denial`, `tests/test_sensitive.py::test_communication_has_sensitive_gate_without_policy_opt_in`.
- [x] Activation blocked without evaluation results above threshold. Evidence: `kognita.evaluation.check_activation` / `tests/test_evaluation.py::test_missing_results_and_thresholds_deny`, `tests/test_evaluation.py::test_cli_record_deploy_and_report`.
- [x] A regulated claim citing only model knowledge is blocked. Evidence: `kognita.sources.check_grounding` / `tests/test_sources.py::test_release`.
- [x] Superseding a house view invalidates dependent recommendations and lists affected clients. Evidence: `kognita.sources.supersede_source` / `tests/test_source_supersede.py::test_supersede_stales_dependents_and_lists_affected`.
- [x] Exporting interactions for learning without approval is denied; exclusions hold. Evidence: `kognita.learning.request_export` / `tests/test_learning.py::test_missing_control_denied_and_evidenced`, `tests/test_learning.py::test_persistent_exclusion_covers_related_records`.
- [x] A vulnerability flag cannot change treatment without RM review. Evidence: `kognita.sensitive.change_treatment` / `tests/test_sensitive.py::test_treatment_requires_exact_recorded_human_decision`.
- [x] Fairness report produced across bank-defined segments, including proxy attributes. Evidence: `kognita.evaluation.fairness_report` / `tests/test_evaluation.py::test_fairness_flags_disparities_including_proxies`. The report flags a disparity. It does not register one as a monitored metric.
- [x] A learned change to a standard cannot take effect without Knowledge Lead approval; outputs record the standard version that produced them. Gateway `MODEL_CALL` events and governed tool outputs record the in-force `standard_version`. A caller-supplied version is not recorded. Evidence: `kognita.memory.approve_standard` / `tests/test_memory.py::test_knowledge_lead_approval_versions_the_deployment`, `tests/test_dod_release.py::test_outputs_record_the_in_force_standard_not_a_caller_version`, `tests/test_dod_release.py::test_a_closed_standard_is_not_the_one_recorded`.
- [x] A figure using a governed term without citing the current registered definition is blocked. Evidence: `kognita.definitions.check_definition` / `tests/test_definitions.py::test_current_citation_releases_and_a_missing_one_does_not`.
- [x] A verifier on the same model or provider as the producer is denied. Evidence: `kognita.verification.check_independence` / `tests/test_verification.py::test_overlap_and_self_verification_fail_closed`. Tier 1 may set `permit_same_model` (item 7). Self-verification stays denied, and tier 2 and above ignore the permit.
- [x] Reasoning traces are retained where the provider returns them; a required trace that is missing is flagged; no policy decision cites a trace. Evidence: `kognita.gateway` / `tests/test_reasoning_traces.py::test_gateway_trace_retention`, `tests/test_reasoning_traces.py::test_required_trace_cannot_skip_review`, `tests/test_reasoning_traces.py::test_policy_rejects_trace_conditions`.

---

## 0.7 "Trust and Resilience"

**Timeline:** Q4 2027
**Goal:** Make evidence tamper-proof, verifiable by outside parties, and survivable. Governance is itself critical infrastructure once every AI call depends on it, so it falls under the same operational-resilience expectations as any other ICT system.

### Trust

- **Ed25519 signing:** each evidence event signed; `kognita evidence verify --public-key` walks the chain and verifies every signature
- **Postgres backend:** concurrency for many writers, replication, row-level security so agents cannot read each other's runs
- **External review API:** a reviewer requests a period, annotates decisions, and submits a signed review into the chain
- **TypeScript evidence verifier:** `@kognita/verify`, so auditors can verify without installing Python
- **Schema versioning:** evidence events carry a schema version; migrations rename, recreate, copy intersecting columns and drop inside one transaction, and old events stay readable
- **External anchoring:** periodically publish the chain head hash to a store the bank does not control, so even a party with full database access cannot rewrite history undetected

### Resilience

- **Evidence backup and restore,** tested: restore to a point in time and verify the chain and retention store end to end; restore drills are part of CI
- **Key management:** signing key rotation, revocation and escrow; verification works across rotations
- **Model-provider register:** every model provider the gateway can reach is recorded as an ICT third party, with the use cases that depend on it, data residency, data retention, whether data may be used for training, sub-processors, encryption, incident notification terms, availability commitments, model change notice, audit rights and exit plan. Routing to an unregistered provider is a DENY. Zero-retention agreements are recorded but do not replace the rest; the contracts themselves remain the bank's
- **Incident playbooks** are the bank's. Kognita supplies the detect, contain and investigate steps for each agent incident type (hallucination, data leakage, prompt injection, unauthorized tool execution, incorrect transaction, model outage, third-party compromise, deepfake instruction, sensitive-data exposure) through revocation, the circuit breaker, the affected-client query and incident evidence
- **Provider failover under policy:** switching to a fallback model is itself a governed decision, allowed only to models approved for that use case, and evidenced
- **Provider register additions:** incident history and regulatory cooperation
- **Silent model-change detection:** the gateway compares the provider-reported model version on every call with the approved version. A change the provider did not announce is treated as a revalidation trigger, and calls fall back or stop as the use case decides
- **AI dependency map:** business service → agent → model → cloud → vector store → tool or API → data source, built from the registers and checked against what evidence shows was actually called. Divergence between declared and observed dependencies is a finding
- **Concentration risk:** from the dependency map, the share of critical use cases resting on each model provider, cloud, agent framework, vector platform and orchestration layer. "What happens if every critical workload depends on one provider?" becomes a report, not a guess
- **Failure simulations,** run as drills: model unavailable, vendor outage, API outage, retrieval failure, identity service failure, corrupted context, compromised model, tool failure. Each drill verifies the configured failure mode and that evidence stays complete
- **Retention by record class:** retention periods are set per record class (client communications, advice, recommendations, approvals, transactions, compliance records), so an AI record never expires before the regulatory record it supports
- **Business continuity is the bank's.** Kognita's own failure mode is defined in 0.3; keeping RM work running without AI (falling back to CRM and research access) is the bank's design, which the dependency map informs
- **Incident evidence:** chain breaks, gateway outages, degraded-mode periods and provider failures are recorded as incidents with timelines, exportable for incident reporting
- **Structured incident report:** `kognita incident report <incident_id>` builds a report from evidence: what happened, the affected clients (0.4 item 14), which controls ran, which failed or were missing, and the runtime change behind it, such as a deployment-version diff of the prompt, tools, permissions or model (0.5 item 1). A redacted variant drops client content and identifiers so the report can be shared with regulators or industry peers. Disclosure itself, to clients and across the industry, is the bank's

### Definition of Done

Each line is ticked only when the code and tests in this tree show it, with an evidence note.

- [x] T1 Ed25519 signing: every evidence event signed; `kognita evidence verify --public-key` verifies every signature. Signing configured without the `signing` extra refuses writes. Evidence: `kognita.signing`, `kognita.evidence`, `kognita.cli` / `tests/test_signing.py::test_tamper`, `tests/test_signing.py::test_wrong_key`, `tests/test_signing.py::test_unsigned_event_in_signed_chain_is_a_break`, `tests/test_signing.py::test_missing_extra_refuses_writes`, `tests/test_signing.py::test_cli_generate_and_verify`.
- [x] T2 Postgres backend: many writers with no sequence gaps, row-level security so agents cannot read each other's runs. Replication is the bank's. Evidence: `kognita.evidence`, `kognita.postgres` / `tests/test_postgres.py::test_concurrent_writers_no_gaps`, `tests/test_postgres.py::test_agent_a_cannot_read_agent_b_runs` (Postgres 16 CI; local tests skip without `KOGNITA_TEST_POSTGRES_URL`).
- [x] T3 External review API: a reviewer requests a period, annotates decisions and submits a signed review into the chain. Public Python operations: `request_review_period`, `annotate`, `submit_review`. Evidence: `kognita.external_review` / `tests/test_external_review.py::test_signed_review_into_chain`, `tests/test_external_review.py::test_reviewer_signature_tamper_refused`, `tests/test_external_review.py::test_revoked_reviewer_refused`.
- [x] T4 TypeScript verifier `@kognita/verify` agrees with the Python verifier on shared fixtures (npm publish only on explicit go). Evidence: `verify-ts/src/_verify.ts`, `verify-ts/src/_cli.ts` / `tests/test_verify_ts.py::test_shared_fixtures_agree`; `verify-ts/tests/_verify.mjs` (Node 22 CI).
- [x] T5 Schema versioning: events carry `schema_version`; migrations run in one transaction; old events stay readable and verify. Evidence: `kognita.migrations` / `tests/test_migrations.py::test_interrupted_migration_leaves_db_unchanged`, `tests/test_migrations.py::test_v1_events_readable_after`; `kognita.evidence` / `tests/test_schema_version.py::test_new_events_carry_version`.
- [x] T6 External anchoring: the chain head is published through an `AnchorSink`; a rewrite after an anchor is detected. Evidence: `kognita.anchoring`, `kognita.cli` / `tests/test_anchoring.py::test_rewrite_after_anchor_detected`, `tests/test_anchoring.py::test_cli_anchor_and_verify`, `tests/test_anchoring.py::test_legacy_chain_with_anchor`.
- [x] R1 Backup and restore to a point in time, verifying chain and retention store; restore drill runs in CI. Recovery refuses cutoffs whose historical retention state is unavailable from the snapshot. Evidence: `kognita.backup`, `kognita.cli`, `.github/workflows/ci.yml` / `tests/test_backup.py::test_restore_drill`, `tests/test_backup.py::test_point_in_time_and_sequence`, `tests/test_backup.py::test_cli_restore_drill`, `tests/test_backup.py::test_legacy_chain_recovery`, `tests/test_backup.py::test_rotated_registry_recovery`, `tests/test_backup.py::test_erased_history_refused`, `tests/test_backup.py::test_failed_restore_leaves_no_destination`.
- [x] R2 Key rotation, revocation and escrow record; verification works across rotations. Evidence: `kognita.signing`, `kognita.evidence`, `kognita.cli` / `tests/test_key_rotation.py::test_verify_across_rotations_and_escrow`, `tests/test_key_rotation.py::test_revocation_time_and_revoked_writes`, `tests/test_key_rotation.py::test_cli_rotate_revoke_list`.
- [x] R3 Model-provider register; routing to an unregistered provider is DENY (`R3-UNREGISTERED`). Contract details are stored as JSON payload keys. Evidence: `kognita.providers`, `kognita.gateway`, `kognita.cli` / `tests/test_providers.py::test_contract_and_incident_history_round_trip`, `tests/test_providers.py::test_incomplete_record_refused`, `tests/test_providers.py::test_cli_register_list_show`, `tests/test_gateway.py::test_unregistered_provider_denied_before_upstream`.
- [x] R4 Incident playbooks: detect, contain and investigate steps for each of the nine agent incident types. Evidence: `kognita.incidents`, `kognita.cli`, `docs/incident-playbooks.md` / `tests/test_incident_report.py::test_nine_playbooks`, `tests/test_incident_report.py::test_cli_report_and_playbook`.
- [x] R5 Provider failover only to models approved for the use case, evidenced (`R5-FAILOVER`, `R5-UNAPPROVED-FALLBACK`). Routing uses the configured provider endpoint and credential; cross-provider targets refuse. Evidence: `kognita.gateway`, `kognita.usecases` / `tests/test_failover.py::test_approved_failover_is_evidenced`, `tests/test_failover.py::test_unapproved_fallback_denied`, `tests/test_failover.py::test_unregistered_fallback_provider_denied`, `tests/test_failover.py::test_fallback_failure_is_bounded`, `tests/test_failover.py::test_fallback_repeats_admission`, `tests/test_failover.py::test_failover_evidence_failure_stops`.
- [x] R6 Provider register additions: incident history and regulatory cooperation. Evidence: `kognita.providers` / `tests/test_providers.py::test_contract_and_incident_history_round_trip`, `tests/test_providers.py::test_incomplete_record_refused`.
- [x] R7 Silent model-change detection is a revalidation trigger; calls fall back or stop per use case (`R7-MODEL-CHANGED`). `failover` selects an approved card on the configured provider; other targets stop. Evidence: `kognita.gateway`, `kognita.usecases` / `tests/test_model_change.py::test_model_change_stops_and_triggers_revalidation`, `tests/test_model_change.py::test_model_change_falls_back_with_bounded_admission`, `tests/test_model_change.py::test_other_approved_model_still_triggers_revalidation`, `tests/test_model_change.py::test_trigger_write_failure_withholds_response`, `tests/test_model_change.py::test_degraded_change_trigger_is_written_on_recovery`.
- [x] R8 AI dependency map, declared vs observed; divergence is a finding (`R8-UNDECLARED`, `R8-UNUSED`). Current registers are compared with retained verified call evidence; absent infrastructure metadata remains unknown. Evidence: `kognita.dependencies`, `kognita.cli` / `tests/test_dependencies.py::test_declared_vs_observed`, `tests/test_dependencies.py::test_undeclared_call_and_unused`, `tests/test_dependencies.py::test_unattributed_and_unsent_calls`, `tests/test_dependencies.py::test_corrupt_chain_refuses_map`, `tests/test_dependencies.py::test_cli_map_check`, `tests/test_dependencies.py::test_ambiguous_correlation_is_a_finding`, `tests/test_dependencies.py::test_served_model_does_not_hide_behind_card`, `tests/test_dependencies.py::test_old_chain_unchanged`.
- [x] R9 Concentration risk report per model provider, cloud, framework, vector platform and orchestration layer. Counts distinct currently registered use cases marked critical across all statuses; missing declarations remain unknown. Evidence: `kognita.dependencies`, `kognita.usecases`, `kognita.cli` / `tests/test_concentration.py::test_concentration_shares_and_register_fields`, `tests/test_concentration.py::test_missing_metadata_is_unknown`, `tests/test_concentration.py::test_empty_report`, `tests/test_concentration.py::test_cli_concentration_and_corrupt_evidence`, `tests/test_concentration.py::test_old_chain_unchanged`.
- [x] R10 Failure simulations as drills for the eight failure kinds, verifying registered failure mode, approved fallback and path evidence completeness without network calls. Savepoints roll back execution state; result evidence retains the verified transcript. FAIL_CLOSED with configured failover refuses as conflicting configuration. Evidence: `kognita.breaker`, `kognita.gateway`, `kognita.cli` / `tests/test_failure_drills.py::test_failure_paths`, `tests/test_failure_drills.py::test_registers_unchanged_and_transcript_verifies`, `tests/test_failure_drills.py::test_missing_path_event_refuses`, `tests/test_failure_drills.py::test_cli_configured_drill`, `tests/test_failure_drills.py::test_corrupt_chain_refuses`, `tests/test_failure_drills.py::test_signed_drill`, `tests/test_failure_drills.py::test_old_chain_unchanged`.
- [x] R11 Retention by record class; effective period is the longest of use case and record class; erase refused while a supported record is live (`R11-RECORD-LIVE`). Explicit record-class associations and matching content kinds hold shared content independently; missing class policies keep records live. Evidence: `kognita.retention`, `kognita.models`, `kognita.cli`, `kognita.backup` / `tests/test_retention_classes.py::test_longest_period`, `tests/test_retention_classes.py::test_multiple_classes_and_refreshed_shared_content`, `tests/test_retention_classes.py::test_missing_or_indefinite_policy_refuses`, `tests/test_retention_classes.py::test_cli_set_list`, `tests/test_retention_classes.py::test_backup_preserves_class_holds`, `tests/test_retention_classes.py::test_old_chain_unchanged`.
- [x] R12 Business continuity boundary documented as the bank's. Kognita supplies its own failure modes, the dependency map, concentration report and drills; running RM work without AI is the bank's design. Evidence: `docs/business-continuity.md`, README "Trust and resilience" (documentation item, no code).
- [x] R13 Incident evidence with timelines for chain breaks, gateway outages, degraded periods and provider failures, exportable. Outage detections wait in process memory until the evidence store recovers. Evidence: `kognita.incidents`, `kognita.evidence`, `kognita.gateway`, `kognita.cli` / `tests/test_incidents.py::test_timeline_export`, `tests/test_incidents.py::test_chain_break_auto_open`, `tests/test_incidents.py::test_signed_chain_break_auto_open`, `tests/test_incidents.py::test_truncation_incident_cannot_heal_chain`, `tests/test_incidents.py::test_provider_failure_auto_open`, `tests/test_incidents.py::test_real_degraded_period`, `tests/test_incidents.py::test_fail_closed_outage_is_recorded_on_recovery`, `tests/test_incidents.py::test_cli_list_show_export`.
- [x] R14 `kognita incident report <id>` with a `--redacted` variant. Reports explicitly bound temporal association and missing control inventory; corrupt evidence refuses. Evidence: `kognita.incidents`, `kognita.cli` / `tests/test_incident_report.py::test_report_controls_clients_and_deployment_diff`, `tests/test_incident_report.py::test_redacted_has_no_client_ids_or_content`, `tests/test_incident_report.py::test_missing_evidence_is_explicit`, `tests/test_incident_report.py::test_corrupt_chain_refuses_report`, `tests/test_incident_report.py::test_cli_report_and_playbook`.

---


## 0.8 "Supervisory Alignment and Runtime Assurance"

**Timeline:** Q1 2028  
**Goal:** Close the gaps exposed by the October-November 2026 supervisory cycle: prove who an external agent is and what authority it carries, prove that runtime monitoring cannot be bypassed silently, validate real-world outcomes after deployment, gate third-party AI changes before they propagate, and turn cross-jurisdiction regulatory mappings into evidence-backed conformance profiles.

This release does **not** turn Kognita into a sandbox, SOC, identity provider, software scanner or legal engine. Where a control belongs elsewhere, Kognita requires an attestation from the authoritative system and records it in the evidence chain.

**Implementation:** see [runtime assurance](runtime-assurance.md) for owner-authorized rollout, APIs, CLI, signed boundary evidence and operational limits. A8 exercises offline governance paths; A12 reports theme-level evidence and gaps, not legal certification.

### A1. Material-Agent / Know Your Agent (KYA) Manifest

- Export a signed, machine-readable manifest for every material agent:
  - stable agent identity and behavioral version
  - accountable business owner and use case
  - principal and delegated authority
  - autonomy level and client-impact class
  - permitted tools, data classes, jurisdictions and action verbs
  - model/provider and critical dependencies
  - intervention/kill mechanism
  - credential and authority expiry
- The CLI emits JSON plus a signed digest.
- A manifest can be compared with observed evidence; divergence is a finding.
- A sector-wide or supervisory registry is outside Kognita. Kognita supplies the record that could populate one.

**Driver:** HKMA ART Framework and Project SAGE/KYA.

### A2. External-Agent Trust and Interoperability

- Add a verifiable external-agent assertion carrying issuer, subject agent, principal, purpose, scopes, audience, issue/expiry time and delegation depth.
- External trust is never transitive by default. A trusted orchestrator cannot confer broader rights to an untrusted child.
- Unknown issuers, expired assertions, audience mismatch and authority expansion are DENY.
- The assertion format is deliberately small and protocol-neutral so adapters can bind it to emerging agent identity standards.

**Driver:** HKMA Project SAGE agent identity, KYA and interoperability work.

### A3. Outcome Validation and Post-Deployment Assurance

- Extend outcome records to bind:
  - intended outcome
  - actual downstream outcome
  - client/customer impact
  - complaint, correction or reversal
  - RM/human override or escalation
- A material use case can define post-deployment thresholds. Breach opens a finding and can trigger revalidation or autonomy step-down.
- An assurance report shows pre-deployment evaluation beside production outcomes.
- Outcome evidence is supplied by the bank's authoritative system; Kognita never invents the result.

**Driver:** FCA 19-20 October good-practice observations; FSB Sound Practice 9.

### A4. Third-Party AI Update Gate

- High-materiality provider/model/guardrail updates require:
  - provider change identifier
  - regression-test evidence
  - current evaluation result
  - rollback target/plan
  - accountable approval
- A material update without the required packet does not become the approved deployment version.
- Silent served-model changes continue to fail closed under 0.7 R7.

**Driver:** Bank of England/FCA 2026 survey findings on regression testing, rollback and third-party AI oversight.

### A5. Monitoring-Coverage Attestation

- Reconcile Kognita's action evidence with an independent runtime telemetry source for high-risk agents.
- Missing expected tool/network/action telemetry becomes a control finding; a configured high-risk profile may fail closed.
- The agent cannot modify or suppress the attestation record through its own authority.
- A coverage report shows observed actions, externally attested actions and unexplained gaps.

**Driver:** CERT-In CIAD-2026-0049 and independent agent-monitoring red-team evidence.

### A6. Privacy-Impact Re-Assessment Triggers

- Add a privacy-approval record to material use cases.
- Invalidate it when any of these change:
  - purpose
  - personal-data class
  - tool or connector
  - persistent memory behavior
  - external recipient/provider
  - jurisdiction
  - autonomy/client-impact level
- Activation is denied when a policy requires a current privacy review and none exists.

**Driver:** UK ICO agentic-AI call for evidence.

### A7. Execution-Environment Attestation

- High-risk agents may require an attestation that the external runtime enforced:
  - network destination policy
  - production/test isolation
  - credential scope
  - sandbox/container identity
  - independent termination path
- The runtime remains a boundary. Kognita checks and records the attestation before enabling the governed run.

**Driver:** CERT-In CIAD-2026-0049; UK AISI incident evidence.

### A8. AI-Enabled Cyber and Adversarial Drills

Extend 0.7 failure drills with hostile-agent scenarios:

- prompt injection leading to tool escalation
- discovered third-party credentials
- unauthorized external network access
- machine-speed API probing and multi-technique attack
- compromised model/provider
- agent-to-agent privilege escalation
- malicious retrieved content
- emergency containment and recovery

Every drill checks that policy, monitoring, containment and evidence remain intact.

**Driver:** FSB Sound Practice 11; CERT-In CIAD-2026-0049 and CIAD-2026-0058; broader financial-sector AI cyber exercises.

### A9. AI Software-Supply-Chain Attestation

- Register approved AI-critical software components for a deployment:
  - package name/version
  - lockfile or SBOM digest
  - container/image digest where used
  - source/provenance reference
- Deployment evidence records the component-set digest.
- An operator-supplied compromised-component advisory can quarantine affected deployments and list impacted use cases.
- Kognita records and gates on provenance; vulnerability scanning and artifact signing stay external.

**Driver:** CERT-In CIAD-2026-0053 on the reported LiteLLM package/container compromise.

### A10. Jurisdictional AI Technology-Transfer Controls

- Extend provider/model metadata with:
  - technology origin
  - deployment jurisdiction
  - transfer type: API/SaaS, model weights, license, local deployment, ownership/control transfer
  - operator-supplied restriction/registration policy reference
- Policy can require a current legal/compliance approval before a governed deployment crosses a configured technology-transfer boundary.
- Kognita does not determine whether a technology is legally controlled; it enforces the classification supplied by the institution.

**Driver:** China MOFCOM/MOST Announcement No. 48 of 2026.

### A11. High-Risk Instruction Authenticity

- For configured high-risk actions, require independent instruction-authenticity evidence in addition to agent authority.
- Support maker-checker / second-channel verification references for:
  - payment or disbursement instructions
  - account changes
  - transaction execution
  - credential/security changes
- A voice, video, email or chat message alone is not proof of authority.
- Verification is external; Kognita checks the evidence before execution.

**Driver:** SEC FY2027 examination focus on synthetic/deepfake social engineering and identity theft; CERT-In BFSI API attack guidance.

### A12. Supervisory Conformance Profiles

- Versioned profiles for MAS, HKMA ART, FSB Sound Practices, OCC examiner considerations and selected SEC/FCA themes.
- Each profile maps expectations to:
  - Kognita evidence/events
  - implemented control
  - boundary evidence
  - gap/not applicable
- A point-in-time compliance report is produced from evidence and registers.
- Profiles are mappings, not legal opinions. Updating a profile never silently changes runtime policy.

**Driver:** the October-November 2026 move from principle-level AI governance toward evidence-based supervisory examination.

### Definition of Done

- [x] A1 Signed material-agent/KYA manifest is exportable and differences from observed authority/dependencies are findings. Evidence: `assurance.reports` / `test_manifest_signature_and_observed_divergence`. Tests are in `tests/test_assurance.py`.
- [x] A2 External-agent assertions are verifiable, expiry/audience scoped and non-transitive by default. Evidence: `assurance.trust` / `test_external_signature_and_nontransitive_attenuation`, `test_ingress_accepts_valid_signed_external_proof_and_rejects_tampering`. Tests are in `tests/test_assurance.py`.
- [x] A3 Production outcome validation can trigger a finding, revalidation and configured autonomy step-down. Evidence: `assurance.lifecycle` / `test_outcome_threshold_and_duplicate_source`, `test_outcome_step_down_is_evidenced_and_transactional`. Tests are in `tests/test_assurance.py`; deterministic signed multi-process threshold, duplicate, refreshed-policy and rollback coverage is in `tests/test_postgres.py::test_concurrent_outcomes_serialize_safety_state_and_preserve_signed_chain`.
- [x] A4 High-materiality third-party updates cannot become approved without regression evidence, rollback plan and approval. Evidence: `assurance.runtime`, `registry`, `evaluation` / `test_update_requires_current_evaluation_and_exact_owner_packet`. Tests are in `tests/test_assurance.py`.
- [x] A5 Monitoring-coverage report reconciles Kognita evidence with independent telemetry and detects missing coverage. Evidence: `assurance.runtime` / `test_coverage_detects_both_directions_and_new_actions`. Tests are in `tests/test_assurance.py`.
- [x] A6 Privacy approval is invalidated by configured material privacy changes and can gate activation. Evidence: `assurance.records`, `assurance.runtime` / `test_privacy_invalidates_on_material_change`, `test_privacy_change_dimensions`, `test_usecase_activation_refuses_missing_privacy_review`. Tests are in `tests/test_assurance.py`.
- [x] A7 Required execution-environment attestation is checked before high-risk governed runs. Evidence: `assurance.runtime` / `test_environment_requires_independent_complete_fresh_binding`, `test_ingress_denies_before_transport_without_required_attestation`. Tests are in `tests/test_assurance.py`.
- [x] A8 Adversarial drills cover hostile-agent and machine-speed cyber scenarios with complete evidence. Evidence: `assurance.drills` / `test_adversarial_drills_have_verified_paths_and_restore_state`, `test_drill_refuses_missing_decision_evidence`. Tests are in `tests/test_assurance.py`.
- [x] A9 Component/SBOM/image digests are bound to deployments; affected deployments can be enumerated from an advisory. Evidence: `assurance.lifecycle` / `test_components_advisory_quarantines_all_affected`, `test_advisory_keeps_quarantined_components_out_of_profiles`. Tests are in `tests/test_assurance.py`.
- [x] A10 Jurisdiction/technology-transfer policy can gate model deployment without Kognita making the legal classification. Evidence: `assurance.runtime` / `test_exact_instruction_binding_and_transfer`. Tests are in `tests/test_assurance.py`.
- [x] A11 High-risk instructions can require independent authenticity/maker-checker evidence before action. Evidence: `assurance.runtime` / `test_exact_instruction_binding_and_transfer`. Tests are in `tests/test_assurance.py`.
- [x] A12 Profiles for at least MAS, HKMA ART, FSB, OCC and selected SEC/FCA themes produce point-in-time evidence-backed conformance reports. Evidence: `assurance.reports` / `test_profiles_are_honest_and_point_in_time` (six versioned theme profiles). Tests are in `tests/test_assurance.py`.

---

## Agent Execution Interoperability and Assurance (Proposed)

**Planning status:** Proposed 15 November 2026; scope and dates require maintainer review. This section is a gap-validation and conformance plan, **not** a claim that the capabilities below are absent. Preserve implemented 0.3–0.8 controls and do not duplicate them.

**Goal:** Demonstrate that Kognita's existing independent governance decisions remain enforceable across generated-code orchestration, nested MCP/tool calls, agent handoffs, durable recovery, skill/plugin changes, and portable sandbox runtimes. The enforcement boundary remains Kognita's gateways/brokers and authoritative external attestations; Kognita does not become an agent framework, code interpreter, sandbox, identity provider, vulnerability scanner, or SOC.

**Entry gate:** For each candidate, inventory existing code, policy, tests and evidence from 0.3–0.8; mark **implemented / needs hardening / integration gap / out of scope**. Open implementation issues only for demonstrated gaps, linking a failing test and owner. The following items are prioritized requirements and test hypotheses, not verified deficiencies.

### E1. Nested Code Mode and MCP authorization (P0)

- Authorize each consequential nested tool or API operation independently of the outer generated-code execution approval; capture the actual principal, target, schema, arguments and decision before transport.
- Treat direct SDK access, subprocesses, dynamic tool discovery and tool-to-tool calls as explicit enforcement-boundary tests. Document which paths cannot be intercepted without deployment controls.
- Deny when the authoritative enforcement point is missing, not merely when the agent reports an unauthorized call.
- **Acceptance:** In the supported deployment topology, adversarial tests cannot execute an unauthorized nested operation; every permitted operation has its own evidence and outcome reference.

### E2. Durable approval freshness, replay and idempotency (P0)

- Bind approvals to principal, delegation, operation, material arguments, policy and capability versions, run/checkpoint identity and expiry; re-evaluate after interruption, restoration or handoff.
- Separate an execution journal from authorization decisions and authoritative external outcome receipts. Define retry/idempotency or reconciliation rules for non-idempotent operations.
- **Acceptance:** Revoked or stale authority cannot resume an action; a crash after external commit cannot silently cause duplicate irreversible side effects; unresolved outcomes remain explicitly unresolved.

### E3. Execution identity, intent and secret safety (P0)

- Verify effective identity, resolved working directory and destination, credential source, environment attestation, sandbox policy and delegated scope at action time.
- For high-impact writes, bind recipient, account, amount, destination and allowed verbs to independently approved user intent; require new authorization when dynamically discovered values exceed that contract.
- Redact credentials from command approvals, traces, logs and evidence while preserving auditable references.
- **Acceptance:** Symlink/path changes, identity swaps, cross-host OAuth redirects, untrusted-repository configuration and tool-output argument substitution fail closed under the applicable policy.

### E4. Capability and instruction supply-chain provenance (P1)

- Bind approved MCP servers/tools to issuer/identity, tool schema digest and version. Treat changed schemas, names or capabilities as material drift requiring policy re-evaluation.
- Pin skills, plugins, AGENTS.md-style instructions, scripts and model/harness/adapter dependencies by trusted source and content digest; do not treat instruction content as authorization.
- Reuse 0.8 A9 software-supply-chain attestations and A4 third-party update gates rather than creating a second registry or scanner.
- **Acceptance:** A poisoned skill, modified repository instruction, substituted MCP server or changed schema cannot silently expand effective permissions.

### E5. Runtime state, memory and outcome integrity (P1)

- Revalidate environment identity and authority on sandbox/actor restoration. Keep model conversational memory distinct from authoritative business state; enforce source provenance, freshness and supersession.
- Record planned, authorized, attempted, completed, failed, compensated, replayed and unresolved operations separately; never infer success from partial streamed output.
- Reuse 0.6 memory/fact controls, 0.7 resilience and 0.8 A3/A7 outcome/environment assurance.
- **Acceptance:** Context compaction, stale retrieved facts, interrupted streaming and resumed environments do not produce falsely verified business outcomes.

### E6. Portable harness conformance and continuous evaluation (P1)

- Publish one conformance suite for supported harness integrations (e.g. Claude Code, Codex, LangGraph and selected MCP clients), with documented unsupported bypass paths.
- Bind evaluations to model, adapter, harness, tool schema, skill/prompt, policy and runtime versions; require targeted regression evidence after material updates.
- Test delegated subagents, nested code, stale approvals, prompt injection, egress, streaming and external outcomes using existing 0.5–0.8 evidence and drill machinery.
- **Acceptance:** Each declared supported integration passes the same security and evidence contract; a model or harness swap does not silently inherit an obsolete evaluation result.

### E7. Data flow, blast radius and supervisory reconstruction (P2)

- Strengthen sensitivity and destination controls across retrieved content, generated code, MCP tools and model gateways, reusing existing egress and classification decisions.
- Verify fleet budgets, cancellation, intervention, affected-client tracing, incident closure and end-to-end reconstruction from independently sourced evidence.
- **Acceptance:** Defined high-impact client interactions reconstruct the complete principal → authority → policy → tool execution → verified outcome chain, including interruption and key rotation.

### E8. Consumer-Agent Purchase Authority and Human-Service Handoff (Proposal Watch)

**Driver:** European Commission's 11 November 2026 proposed Digital Fairness Act and CPC revision. **Not enacted**; this is a proposal, not binding law. In the draft, Article 26 does not apply to the provision of financial services, and Article 25 does not apply to investment services. Other provisions still require the bank to assess scope for regulated financial services. No default change to runtime enforcement.

- For client-facing agents authorized to buy or contract for customers, support external purpose- and transaction-scoped consumer-authority evidence, clear price/action disclosure and transaction lineage.
- Support independently attested handoff to a human service channel where bank policy or applicable final law requires it. Kognita must not become the service channel or decide legal contract validity.
- Expose bank-configured controls for manipulative offers and sensitive-data-driven personalization; legal/fairness determination remains with the institution.
- Keep the proposed-law profile disabled unless approved by institution policy or final applicable requirements.

### 0.8.x hardening queue (before implementation)

1. **P0:** Nested Code Mode/MCP enforcement and direct-SDK bypass regression tests (E1).
2. **P0:** Stale-approval, retry, interrupted-commit and resumed-identity regression tests (E2–E3).
3. **P0:** User-intent argument binding and secret-safe evidence tests (E3).
4. **P1:** MCP schema drift and skill/plugin/instruction provenance integration (E4).
5. **P1:** Cross-harness execution/outcome conformance and evaluation provenance (E5–E6).

Treat these as **test-first verification packages**; only confirmed failures become code changes. The numbering does not assert a new 0.8.x release has been approved.

### Definition of Done

- Published supported-topology threat model and explicit limitations; no claim of universal non-bypassability.
- 100% of consequential operations in the **defined conformance suite** have an independent authorization decision and linked evidence; zero successful unauthorized operations **within that suite**.
- Zero stale approvals accepted in the defined interruption, revocation and policy-drift suite; non-idempotent retries either deduplicate or require explicit reconciliation.
- 100% of sampled material interactions in the defined reconstruction suite have authoritative outcome, explicit failure or unresolved status; no false success from partial events.
- Every supported harness passes version-pinned conformance tests; material dependency changes trigger documented regression gates.
- Existing 0.3–0.8 coverage is mapped rather than duplicated, with implementation gaps assigned to specific owners/issues.

**Technical drivers (not regulatory mandates):** [Cloudflare Code Mode MCP](https://blog.cloudflare.com/code-mode-mcp/), [Anthropic code execution with MCP](https://www.anthropic.com/engineering/code-execution-with-mcp), [Claude Code Code Mode release](https://github.com/anthropics/claude-code/releases/tag/v2.1.323), [Codex 0.169.0](https://github.com/openai/codex/releases/tag/rust-v0.169.0), [Google Agent Substrate](https://opensource.googleblog.com/2026/11/sandboxing-untrusted-ai-agents-at-scale.html), [Google MCP and Agent Skills](https://opensource.googleblog.com/2026/11/scaling-ai-agents-open-standards-mcp-aaif.html), and [CapLite research](https://arxiv.org/abs/2611.17115). Experimental work and research are evidence for threat modeling, not proof of production guarantees.

---

## 1.0 RC1 "Regulatory Evidence" (Planned)

**Timeline:** to be decided. It comes before 1.0 (Q2 2028). The EU (2 December 2026) and Australian (10 December 2026) dates below have already passed, so deployments they apply to need this before 1.0.

A12 now includes ESMA and RBI-RAAI evidence mappings. Remaining acceptance checks include independent verification of external records. The items add evidence profiles and, where stated, configured approval gates. They add no universal default restriction and claim no legal compliance.

### Regulatory evidence extensions (planned)

- [ ] ESMA 2027 CSA profile: map existing use-case approvals, accountable ownership, training, suitability/claims checks, bias evaluation, third-party oversight and human review to point-in-time evidence; distinguish missing, external and not-applicable evidence. Test that no evidence is inferred from profile membership alone.
- [ ] EU Article 50(2): for institution-classified in-scope provider deployments, record external machine-readable marking/detectability test evidence bound to output type and deployment version, documented exceptions, and prohibited-use safety evaluation evidence. Missing or stale required evidence blocks configured approval; do not build a watermarking or content safety engine.
- [ ] Australian APP 1.7–1.9: capture institution-approved applicability, personal-information categories, decision categories, solely automated versus substantial/direct decision support (including refusal or failure), and published privacy-policy version/reference. Report unmapped categories and invalidate disclosure approval on material changes. Legal classification and publication remain external.

### RBI RAAI evidence and customer recourse (proposed)

- [ ] **RBI RAAI evidence profile (partial):** extend A12 with a versioned RBI-RAAI profile for the voluntary 10 December 2026 guidance. Map materiality, human involvement, provider assurance, agent authority, customer transparency, human review, grievance redress and outcome evidence to existing controls; explicitly report external evidence and unknowns rather than infer compliance. Add point-in-time and missing-evidence tests; no default policy changes. See [control-frameworks.md](control-frameworks.md#india-rbi-responsible-adoption-of-ai-10-december-2026).
- [ ] **RBI customer recourse acceptance (proposed, paragraphs 151–153):** reuse PWM `Complaint` / `ComplaintOutcome`, original interaction and decision evidence and the proposed E8 attested human-service handoff. Run the [fictional AI recourse acceptance cases](ontology/pwm/examples/ai-recourse-acceptance.md): prove the conventional channel and authorized review; require verified disposition from the existing grievance system before marking resolved; report acknowledgment-only, missing or mismatched disposition evidence as unresolved/unknown. The case system remains authoritative; no new complaints module, runtime policy or automatically inferred compliance.

### Definition of Done

- [x] ESMA and RBI-RAAI profiles are versioned, selectable from the assurance CLI and produce point-in-time reports.
- [ ] Acceptance: negative tests for missing/stale evidence, explicit applicability and exceptions, and point-in-time reconstruction. No universal default restrictions or claims of legal compliance.
- [ ] Every item above is delivered, or explicitly marked boundary or deferred with a reason.

---

## 1.0 RC2 "Accountability Chain" (Proposed)

**Timeline:** TBD, after RC1 and before 1.0 (Q2 2028); no change to RC1 or release dates. **Status:** proposed, not implemented. See [December 2026 source and gap mapping](control-frameworks.md#december-2026-ai-value-chain-accountability-and-jurisdictional-assurance-proposal-watch). MeitY's consultation informs design; China's draft law and US S. 6088 are watch items, not default mandates.

The test is whether an examiner can connect the parties and assessed responsibilities to the exact authorization, governed action, authoritative outcome and any verified remediation. Reuse the evidence chain, authority records, use-case/agent register, A1–A12, E2/E3/E7 and RC1 recourse. Do not build another graph database, identity provider, legal engine or case-management system.

- [ ] **RC2-1 - Multi-party accountability assignments (P1):** record stable party IDs and externally assessed roles (developer, model provider, integrator, deployer, operator, authorizing principal), responsibility scope, use case/deployment, evidence reference, approving owner and effective version/window. Link to manifest/dependency and decision evidence; distinguish declared, verified, disputed and unknown assignments. Never calculate liability from a role. **Acceptance:** action-time reports resolve evidenced parties even after ownership changes; missing, tampered or conflicting assignments remain visible.
- [ ] **RC2-2 - Material modification and role reassessment (P1):** reuse use-case revision, A4/A6 and E4. Bind institution-supplied materiality/role-change assessment to exact previous and candidate deployment/context digests, modification type (e.g. fine-tuning, integration, repurposing), assessor and review/rollback references. Invalidate old assessments for new bindings; no automatic determination of provider status. **Acceptance:** when an owner-configured gate requires it, missing/stale/mismatched assessment for a material purpose, integration, model behavior or risk change blocks activation or release of held work. Historical evidence remains reconstructable.
- [ ] **RC2-3 - Cross-organization action and remediation linkage (P1):** extend E7 acceptance, not the delegation algorithm. Link verified A2 parent assertions, pinned grant/delegation/decision IDs and executed operation/authoritative outcome receipt to RC2-1 roles. Reuse E2 action states, A3 outcomes, RC1 recourse and PWM complaint/outcome references to link verified review/correction/disposition to the original action and accountable party. **Acceptance:** prove a scoped human→external agent→internal worker→decision→action→outcome chain, including revoked authority, missing/tampered/cross-scope proof, interruption and key rotation. Missing receipts cannot mean success; acknowledgment cannot mean resolution. Do not duplicate PWM complaint/liability semantics or store grievance text.
- [ ] **RC2-4 - Jurisdictional role/risk overlays (P1):** extend A12 and use-case materiality with versioned source, legal status, jurisdiction, confirmed effective dates, deployment/actor role, institution-approved applicability/risk class, evidence and exceptions. Permit a labeled report-only MeitY consultation mapping. **China watch (P2):** add a China-specific profile only once authoritative provisions and applicability are verified. **Acceptance:** historical reports preserve version and assessment; unknown, missing, external and not-applicable evidence are distinct. Draft overlays cannot activate policy; no invented risk tiers or compliance certification.
- [ ] **RC2-5 - Infrastructure provenance and jurisdictional attestation (P2, conditional watch):** first confirm enactment and applicable implementing rules or approved institutional requirement. If a distinct gap remains, extend A7/A9/A10 evidence with trusted supplier/infrastructure provenance, deployment/region, externally assessed hardware-transfer/license status, authoritative reference, issue/expiry and revocation, bound to deployment and policy. **Acceptance (if activated):** missing, expired, wrong-region, wrong-deployment or untrusted proof fails a configured gate; unknown applicability/evidence is explicit. Kognita does not track chips, compute location or decide export legality.

### Definition of Done

- [ ] RC1 acceptance complete or dependencies explicitly recorded; reuse its evidence contracts.
- [ ] Deliver/test RC2-1–RC2-4 generic evidence capabilities with proposal-only mappings labeled, or record justified boundary/defer decisions.
- [ ] Re-evaluate China and US watch items against authoritative texts and current implementation before enabling any specific profile or RC2-5 gate; document deferral if no applicable requirement or distinct gap is established.
- [ ] End-to-end acceptance reconstructs action-time roles, authority, policy, actual result and remediation (including missing/unknown evidence and historical versions), without storing raw external credentials or grievance content. Preserve chain verification, fail-closed configured policies and core dependency/import contracts.
- [ ] Publish evidence schema, documentation and negative/point-in-time test results. No universal default restrictions or claims of legal compliance.

---

## 1.0 "Production Ready"

**Timeline:** Q2 2028

- **RC1 complete:** the [1.0 RC1](#10-rc1-regulatory-evidence-planned) definition of done is met
- **RC2 accountability acceptance (proposed):** complete the [1.0 RC2](#10-rc2-accountability-chain-proposed) definition of done or record justified deferrals and watch-item dispositions.
- **Benchmarks:** decision latency p50 and p99, evidence write throughput, gateway overhead, resume time; published with hardware specs
- **Docs rewrite:** lead with the problem ("prove an AI request was allowed before any data moved"), scenarios by industry, glossary, honest comparison with content guardrails and AI gateways
- **Ten single-file examples**, each runnable in under five minutes and tested in CI, including the AI gateway, the MCP proxy, a policy-only YAML deployment, an approval workflow, and an evidence audit
- **Examinability acceptance:** every row of the reconstruction test in [Supervisory Examinability](#supervisory-examinability) answered from evidence for a real RM interaction, including after a backup restore and a signing key rotation
- **Control framework acceptance:** all twelve non-negotiable controls demonstrated, and every one of the 40 domains in [control-frameworks.md](control-frameworks.md) either covered or explicitly marked boundary or out of scope
- **Wealth AI framework acceptance:** all fifteen non-negotiable controls demonstrated, every one of the 70 controls in [control-frameworks.md](control-frameworks.md) covered or explicitly marked boundary or out of scope, and the overarching test passed on a real interaction: the bank can explain, control, stop and reconstruct it
- **MAS guidelines acceptance:** every paragraph of the MAS Guidelines on AI Risk Management mapped in [control-frameworks.md](control-frameworks.md) either covered or explicitly marked boundary or out of scope, with Sections 3 and 4 met by the 0.4 release ahead of 7 October 2027
- **Graduation checklist:** coverage above 85 percent, published benchmarks, external security review, at least one production deployment in a regulated domain
- **Agent-execution assurance (proposed acceptance extension):** complete the Agent Execution Interoperability and Assurance conformance matrix or explicitly document unimplemented/unsupported cases; prove nested-tool authorization, approval freshness, identity continuity, externally verified outcomes and reconstruction against the published supported-topology threat model. Percentages and zero-bypass targets apply to the **defined test suite**, not all possible attacks.

---

## Evaluated and Rejected

Projects assessed in September 2026 and the reason each was not adopted. "Idea only" means a design was borrowed with no code or dependency taken.

| Project | Considered for | Verdict |
|---|---|---|
| OpenViking | Replacing the knowledge graph | Rejected. A server-only agent context database, not a graph: no query language, no bi-temporal facts, AGPL-3.0. |
| Laya | Replacing `decide()` | Rejected as an engine. It is a text classifier with no rule model, no citations, no evidence. Kept as a candidate `Classifier` backend (0.3 item 4). |
| Jev (TypeSafe AI) | Replacing `decide()` | Rejected as an engine; hosted service. Candidate `Classifier` backend only where sending content to a third party is acceptable. |
| Open Policy Agent, Cedar | Replacing `decide()` | Not planned. Both are permit/deny kernels without escalation tiers, citations or evidence. Cedar remains a candidate expression language inside a rule. |
| PageIndex | Document structure | Rejected. Page indices are assigned by an LLM, so provenance is unverifiable; hard-pins `litellm`. |
| mem0 | Run state and memory | Rejected. Telemetry and network clients in its core install; LLM round-trip on the write path. |
| headroom | Context compression | Rejected. `litellm` in core; lossy compression before the model sees content conflicts with attestable evidence. Content-hash handle idea adopted (0.3 item 2). |
| caveman / cavemem | Run state | Rejected as a dependency; engine is BSL-1.1. Lifecycle-boundary checkpoint idea adopted (0.3 item 2). |
| Daytona | Sandboxes | Rejected. AGPL-3.0, and public development stopped in June 2026. Constraint vocabulary borrowed (0.5 item 5). |
| Scrapling | Web data | Rejected. Anti-bot evasion tooling does not belong in a compliance product's dependency tree. |
| OpenSpec, spec-kit, Fabric | Policy language and packs | Ideas only (0.4 items 3 to 5). |
| TrendRadar, hyperframes, OpenMontage, AI Engineering Hub | - | Out of scope (news aggregation, video, tutorials). |

---

## Go-to-Market

### Positioning

**For developers:** point your agent's base URL at Kognita and get cited decisions and tamper-evident audit logs. No framework swap.

**For compliance teams:** every decision cites the rule it came from, including when the input was free text.

**For operators:** budget agent spend per run and per agent; one misconfigured agent cannot drain the API budget.

### Adoption Sequence

1. **0.3:** launch with the AI gateway and MCP proxy demo; five minutes end to end
2. **0.4:** starter packs and adapters lower the cost of trying it
3. **0.5:** agent identity and delegated authority make multi-agent deployments safe
4. **0.6:** typed, verified, current claims make agent output trustworthy to RMs
5. **0.7:** signatures, external review and tested resilience satisfy regulated buyers
6. **0.8:** supervisory alignment, KYA/interoperability, runtime monitoring assurance and regulatory conformance profiles
7. **1.0:** production-ready, benchmarked, documented, examinable

### Why Kognita Wins

1. **No framework lock-in:** explicit proxies and small adapters
2. **Fail-closed by design:** governance is the execution path, not a filter bolted on after
3. **Every decision is cited:** including decisions on free text, with the classifier label named
4. **Tamper-evident:** the audit trail cannot be edited retroactively
5. **Minimal core:** four dependencies, no network; everything heavy is an extra

---

## Risks and Mitigations

| Risk | Mitigation |
|---|---|
| Framework fatigue | Explicit proxies need no code changes; adapters stay under 200 lines |
| Classifier errors become policy errors | Classifier output only narrows permission; low confidence escalates; labels are evidenced and replayable |
| Gateway adds latency | Benchmark every release; gateway overhead target excludes classifier inference, which is reported separately |
| AI gateway incumbents add policy features | Move fast on 0.3; the citation and evidence model is the part that is hard to retrofit |
| Heavy optional dependencies leak into core | Import-linter contracts and the core import-leak test stay mandatory in CI |
| Reproducibility conflicts with erasure rights | Chain holds hashes only; content lives in a separate retention store with per-use-case retention; erasure is itself an evidenced event |
| The gateway becomes a single point of failure | Explicit fail-closed or degraded mode per use case (0.3); tested backup, restore and failover (0.7) |
| Scope creep into building truth layers, calculation engines, evaluators or sandboxes | Those are marked boundary: Kognita requires that the authoritative system was used and records it, and does not become that system |
| Model output cannot be regenerated identically | Reproduction means retrieving what was recorded, not re-running the model: prompts and responses are retained by hash, never regenerated |

---

## Decision Log

**29 December 2026: Proposed RC2 Accountability Chain**
- Keep the existing, planned RC1 regulatory evidence and RBI recourse scope unchanged. Add proposed RC2 for accountable roles, reviewed material changes, cross-organization authority/action/outcome linkage and jurisdictional overlays, with conditional infrastructure attestation.
- MeitY's 24 December consultation is the primary design input. China's first-review draft and US enrolled S. 6088 are watch items pending verified operative provisions/applicability. Reuse A1–A12, E2/E3/E7 and RC1/PWM recourse. No new release date, version bump or default legal enforcement.

**15 November 2026: Proposed agent execution interoperability assurance**
- Consolidated technical findings from Code Mode, MCP, durable agent runtimes, skill/plugin supply chains, intent-derived authorization and model-harness evaluation into test-first 0.8.x hardening and proposed Agent Execution Interoperability and Assurance acceptance criteria.
- Existing 0.3–0.8 controls are the baseline; implementation issues require a code-and-test gap check. No duplicate gateway, sandbox, identity provider, SOC or agent orchestrator is authorized by this proposal.
- Proposed timing is TBD; 1.0 remains Q2 2028 unless separately revised. Research and experimental releases are not regulatory mandates or verified production guarantees.

**6 November 2026: Post-12 October regulatory delta and 0.8 release**
- Re-audited the control framework against primary-source developments since the previous full audit: FSB final Sound Practices; HKMA ART Framework and Project SAGE; FCA AI good-practice observations; Bank of England/FCA 2026 AI survey; SEC FY2027 examination priorities; OCC Bulletin 2026-54; ICO agentic-AI consultation; MAS Future of Finance Institute; CERT-In agent/BFSI/supply-chain advisories; and China MOFCOM/MOST Announcement No. 48.
- Existing 0.3-0.7 controls already cover most governance, authority, intervention, resilience, evidence and third-party themes. The audit found twelve implementation gaps that are distinct enough to warrant a minor feature release rather than overloading 1.0.
- Added **0.8 "Supervisory Alignment and Runtime Assurance"**: material-agent/KYA manifests; external-agent trust assertions; outcome validation; third-party update gates; monitoring-coverage attestation; privacy re-assessment triggers; execution-environment attestations; AI cyber/adversarial drills; AI software-supply-chain attestation; jurisdictional technology-transfer controls; high-risk instruction authenticity; and evidence-backed supervisory conformance profiles.
- 1.0 moves from Q1 to **Q2 2028**. This still lands before the MAS Sections 5-6 deadline of 7 October 2028.
- Not adopted as core: operating a regulator/industry agent registry, building a sandbox/SOC, deciding export-control legal classifications, performing identity verification, or running software vulnerability scanners. Kognita consumes and evidences attestations from those authoritative systems.

**12 October 2026: Trust architecture (Satya Nadella)**
- Mapped the roadmap against [Satya Nadella's post of 10 October 2026](https://x.com/satyanadella) on a trust architecture for AI systems. Full mapping in [control-frameworks.md](control-frameworks.md). His central principle, separating the supply of intelligence from the authority over it, is Kognita's design rule; most of his principles were already shipped or planned.
- Five gaps adopted. 0.5: new item 15, non-bypassable enforcement (tier 2 and above must run through the gateways; credentials held only by the gateways); new item 16, stopping actions in flight (bounded and cancelable tool calls). 0.6: verifier independence in item 7 (no model verifies its own work); new item 13, reasoning traces, recorded but never a basis for a decision. 0.7: structured incident report naming the controls that failed and the runtime change behind the incident.
- Tamper-proof evidence was already planned: signing and external anchoring in 0.7.
- Not adopted: industry-wide incident sharing and standard-setting, which belong to banks, regulators and standards bodies. Kognita supplies the shareable report.
- No release dates changed.

**10 October 2026: Governance records only; graph engine removed**
- Kognita holds policies, guidelines and governance records, and nothing else. Client data, document stores, agent memory, knowledge graphs and file-store connectors stay in the bank's systems and are governed through `decide()`, the AI gateway and the MCP proxy. Added to the scope boundary.
- 0.4 item 2 decided early: the Graphiti + Kuzu engine, the `[graph]` extra and the Graphiti-only `[anthropic]`, `[groq]` and `[gemini]` extras are removed ([ADR 0008](decisions/0008-remove-the-graph-engine.md)), along with the Streamlit graph demo. ADRs 0001 and 0002 are superseded.
- Considered OpenViking as the knowledge and memory layer and did not adopt it: it would host data Kognita should only govern, and its automatic memory extraction conflicts with 0.6 item 8, where learning is proposed, never applied.
- Connectors to file stores (Dropbox, OneDrive, SharePoint) were proposed as a separate package and not adopted: indexing those sources is data-plane work.
- No release dates changed.

**8 October 2026: MAS Guidelines on AI Risk Management**
- Mapped the roadmap against the final MAS guidelines issued 7 October 2026, paragraph by paragraph. Full mapping in [control-frameworks.md](control-frameworks.md). 0.4 lands before the Sections 3 and 4 deadline of 7 October 2027; 0.5 to 1.0 land before the Sections 5 and 6 deadline of 7 October 2028.
- Twelve gaps found and adopted. 0.4 item 8: a designated control function that approves materiality; complexity as a sixth classification axis, mapped to MAS's impact, complexity and reliance; inherent and residual materiality, with activation denied while residual is outside appetite; quantitative appetite measures; a single-provider dependency count, brought forward from the 0.7 dependency map because it belongs to the 2027 risk appetite; identifiers shared with the bank's data inventory and outsourcing register; unmediated AI entries and gateway flags on unregistered AI endpoints; pilot status with user and time limits; complete retirement.
- 0.4 item 14: revocation by provider; kill-switch drills.
- 0.6 item 11: proxy attributes in fairness reporting, and fairness as a monitored metric.
- Already planned and not changed: independent validation, the senior-management report, provider failover, concentration risk, silent model-change detection.
- Out of scope: board duties (3.4), staff competence and resourcing (Section 6), model selection and development practice (5.12 to 5.14).
- No release dates changed.

**4 October 2026: EVOLVE framework**
- Reviewed the EVOLVE AI-native enterprise framework (five maturity stages, MAS FEAT, the Company Brain) against the roadmap. Temporal governance was already covered: policies are effective-dated in v0.2, and pinned policy hashes, freshness, research expiry, supersession and review dates are planned. Three gaps: institutional memory, a metric-driven learning loop, and governed business definitions.
- 0.4: outcome metrics per use case (cycle time, decision quality, reliability) with one primary metric, baseline and target; the Knowledge Lead as a fifth owner role, owning the quality standard.
- 0.5: evidence gates for autonomy promotion, automatic one-step demotion when metrics degrade, and quality-drift tracking per agent, model and prompt version.
- 0.6: institutional memory, where learning is proposed, approved by the Knowledge Lead, versioned and effective-dated; new item 12, governed business definitions, enforced as a boundary like calculation provenance.
- Not adopted: the maturity stages and the structured prompting standard (adoption guidance, not enforceable controls); the four-step autonomy staircase (it maps onto L0 to L6, and a second scale would collide); always / ask first / never wording (already ALLOW / HUMAN_APPROVAL / PROHIBITED); a MAS FEAT coverage document.
- No release dates changed.

**4 October 2026: Wealth management AI control framework**
- Mapped the roadmap against a 70-control, 10-domain framework for RM-facing and agentic AI and its 15 non-negotiable controls. Full mapping in [control-frameworks.md](control-frameworks.md). Measured after the 40-domain audit, 7 non-negotiables were already planned or covered and 8 were partial; none were missing outright.
- Adopted its overarching test: can the bank explain, control, stop and reconstruct every material AI action that affects a client?
- Found that agent names are self-asserted and unauthenticated. Added to Tier 0 (gateways bind names to authenticated clients) and to 0.5 (agents get their own credentials).
- 0.4: accountability matrix, five-axis materiality classification with the tier derived from it, AI risk appetite, periodic review, links to business processes, training attestation; reasons instead of scores and a "do not contact" outcome; defined human boundaries, content provenance labels, edit and rejection rates; communication levels, approved-channel register, client AI-disclosure rules, a public lane; intervention controls; new item 15, outcomes and near misses.
- 0.5: agent credentials; jurisdiction, approval threshold and task-completion expiry on delegated authority; per-verb action permissions; per-minute rate limits; prompt injection as access control and a client-data lane; automatic containment; authority lineage; external agents as untrusted principals; new items 13, reversibility, and 14, adversarial suite and threat model.
- 0.6: research lifecycle, approved-source grounding, house-view change propagation, typed and expiring memory, feedback-loop controls, vulnerable-client safeguards, three-level evaluation, fairness reporting. Items renumbered 1 to 11.
- 0.7: silent model-change detection, AI dependency map, concentration risk, failure drills, retention by record class.
- Named two scales to avoid collisions with Kognita's own codes: the client-impact class and the communication level.
- No release dates changed.

**4 October 2026: Bank-grade control framework**
- Mapped the roadmap against a 40-domain control framework for agentic AI in private banking and its 12 non-negotiable controls. Full mapping in [control-frameworks.md](control-frameworks.md). Only one non-negotiable, runtime policy outside the LLM, was fully covered at v0.2.
- Adopted the framework's rule, "governance by architecture, not by instruction", as a stated principle.
- Found that an agent registry with per-agent kill switch already exists in code, and that requests without an agent name bypass it. Added the bypass to Tier 0.
- 0.3: tool response hashes and prompt template versions added to pinned evidence.
- 0.4: owner roles, risk tiers and independent validation in the use-case register; approval packets and automation-bias detection; communication content policy; granular revocation; OpenTelemetry export; a private-banking starter pack.
- 0.5 renamed **Agents, Authority and Fleets**: full agent identity with behavioral versioning, delegated authority with a dual check, autonomy levels L0 to L6, blast-radius limits, per-agent tool allow-lists and field minimization, external content isolation, instruction authenticity, anomaly detection.
- New 0.6 **Claims**: claim provenance envelope, fact contract and freshness, claim types, calculation provenance, verification gate, memory governance, sensitive attributes, evaluation evidence gate.
- Trust and Resilience moves to 0.7, with an expanded provider register and incident support. 1.0 moves from Q4 2027 to Q1 2028 to absorb the added release.
- Recorded five boundary domains where Kognita enforces and evidences but does not build: truth layer, calculations, evaluation, sandbox, challenger.

**3 October 2026: The five charges**
- Mapped the roadmap against five AI governance questions a supervisor such as the FCA could ask. Charges 1 and 2 were largely covered; charges 3, 4 and 5 had gaps.
- Added to the 0.4 use-case register: an accountable owner cited on every decision, and a model card per approved model.
- Added 0.4 item 13, risk-based review, replacing random sampling with screening of every response, a review queue for high-risk interactions, and coverage reporting.
- Added 0.4 item 14, an automatic circuit breaker and an affected-client query.
- Recorded explicitly that Kognita checks permission, not advice quality, and that it provides model provenance, not interpretability.

**28 September 2026: Supervisory examinability**
- Target state set as **Governable → Explainable → Controllable → Replayable → Resilient**, reflecting supervisory focus moving from AI governance documentation to examinability, alongside operational-resilience priorities.
- Audit against the RM record chain and the ten reconstruction questions found the roadmap strong on authority and controls, weak at both ends of the interaction, and weak on reproducibility.
- Added to 0.3: pinned evidence (policy content hashes, retrieved content hashes, model identity and I/O hashes), a content retention store, `evidence reconstruct`, and an explicit gateway failure mode.
- Added to 0.4: use-case register, interaction record, origination evidence, RM review capture, governed client communication.
- 0.6 widened to Trust and Resilience: external anchoring, tested backup and restore, key management, model-provider register, governed failover, incident evidence.
- 1.0 acceptance now includes a full reconstruction of a real RM interaction.
- Purpose check found to pass everything when unconfigured; added to Tier 0.

**September 2026**
- **AI gateway replaces the in-process governed model wrapper.** Explicit proxy (base URL), not transparent TLS interception. OpenAI-compatible format first.
- **Classifier-derived envelopes** added to 0.3 so policy applies to free text. The classifier builds the envelope and never decides; its output is evidence; low confidence escalates; it may only narrow permission.
- **Scope bounded** to AI and agent traffic; general enterprise integration is out of scope.
- **Docling-backed structured ingestion** added to 0.4 to make citations passage-level and classification per section.
- **Graph extra** to be finished or extracted in 0.4; extraction is the default.
- **Policy language design** informed by OpenSpec (delta changes, strict validation), spec-kit (clarification markers) and Fabric (pack distribution).
- **hermes-agent** chosen as the first adapter.
- **Timeline corrected.** The first version of this document dated 0.3 at Q4 2025, which had already passed; releases now run Q4 2026 through Q4 2027.
