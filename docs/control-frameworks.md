# AI Control Frameworks: Wealth Management and Agentic AI Coverage

**Last revised:** 29 December 2026. Companion to [ROADMAP.md](ROADMAP.md).

**Attribution:** This document maps two control frameworks and one supervisory guideline against Kognita:
- A **40-domain bank-grade agentic AI control framework** for wealth management and private banking, drawing on supervisory material (MAS, ABS), security references (NIST, OWASP), and production patterns described for large banks.
- A **70-control wealth management framework**, consolidating material from MAS, PDPC, SFC, FCA, the Bank of England, APRA and ASIC, CSBS, BIS/FSI and ESMA.
- Integration of the **EVOLVE framework** for continuous learning and institutional memory, authored by Ahmed Muzammil under Creative Commons Attribution Share-Alike 4.0 (CC BY SA 4.0).
- The **MAS Guidelines on Artificial Intelligence Risk Management**, issued 7 October 2026, mapped paragraph by paragraph in [section VII](#vii-mas-guidelines-on-ai-risk-management-october-2026).
- The **trust architecture** set out in [Satya Nadella's post of 10 October 2026](https://x.com/satyanadella), mapped principle by principle in [section VIII](#viii-trust-architecture-authority-outside-the-model-satya-nadella-october-2026).

The frameworks overlap heavily. Statuses below are measured against the current roadmap.

The 0.6 claim controls named in those rows ship in 0.6.0. The checklist, and the module and test for each item, is the 0.6 Definition of Done in [ROADMAP.md](ROADMAP.md). Fairness reporting includes proxy attributes. A disparity is flagged to the risk owner and is not registered as a monitored metric.

## The Overarching Test

> **Can the bank explain, control, stop and reconstruct every material AI action that affects a client?**

Kognita adopts this as the single test every release is measured against. *Explain* is citations and origination evidence; *control* is the decision point, authority and limits; *stop* is revocation, intervention and containment; *reconstruct* is pinned evidence and the reconstruction report.

## The Design Rule

> **Never rely on the LLM to enforce a control that can be enforced outside the LLM.**
>
> Do not govern the model. Govern the complete chain from human intent → agent authority → data → reasoning → tools → action → outcome.

This is Kognita's founding premise and the core of the EVOLVE framework's governance approach.

## Status Legend

| Status | Meaning |
|---|---|
| **Covered** | Shipped (v0.3.0 or earlier) |
| **Planned** | On the roadmap |
| **Added** | A gap found by audit, now on the roadmap |
| **Gap** | A gap found by audit, not yet on the roadmap |
| **Partial** | Some shipped or planned; the rest added |
| **Boundary** | Kognita enforces and evidences; capability belongs to another system or contracts |
| **Out of scope** | Not a software control Kognita can provide |

## Naming Collisions to Avoid

The frameworks use labels that clash with Kognita's own:
- The 70-control framework's **C0 to C5** client-impact scale is unrelated to Kognita's **C1 to C3** data classification. We call the framework's scale the **client-impact class** (internal productivity, RM assistance, client influence, client communication, advice, execution).
- The 70-control framework's **L0 to L5** communication scale is unrelated to Kognita's **L0 to L6** agent autonomy levels. We call the framework's scale the **communication level** (general information, house view, contextualized insight, investment discussion, product recommendation, transaction).
- The EVOLVE framework's five maturity **stages** (Experimental, Enabled, Embedded, Empowered, Evolved) are adoption milestones, not enforceable controls. Kognita enforces what each stage requires, not the stage itself.

---

## I. The Twelve Non-Negotiables (Bank-Grade Framework)

| # | Control | Status | Kognita Today | Delivered By |
|---|---|---|---|---|
| 1 | Unique agent identity | Partial | Agent registry with version, accountable owner, risk class, materiality tier; unregistered agents denied. **Gap:** a call with no agent name skips the check | Tier 0 fix (0.3); full agent identity (0.5) |
| 2 | Explicit delegated authority | Added | Approvals bind to an envelope hash; agent-to-agent grants planned | Delegated authority object (0.5) |
| 3 | Purpose-bound access | Partial | Purpose in every envelope; closed vocabulary optional and fails open when unset | Tier 0 fix (0.3); use-case register (0.4) |
| 4 | Least-privilege data and tool entitlements | Partial | Zones and classification ceilings filter data before scoring; explicit tool registry | Per-agent tool allow-lists and field minimization (0.5) |
| 5 | Trusted client and portfolio truth layer | Boundary | Retrieval returns entitled, cited items. Fact-shaped values go through `admit_fact` (`kognita.facts`, `tests/test_dod_release.py`) | Fact provenance and freshness contract (0.6) |
| 6 | Evidence and provenance for material claims | Partial | Citations on decisions; retrieval evidence. A released claim is required before material gateway or house-view text goes out (`kognita.claims`, `tests/test_dod_release.py`) | Pinned evidence (0.3); claim provenance envelope (0.6) |
| 7 | Fact, inference and recommendation separation | Added | Unlabeled claims are blocked from RM and client release (`kognita.claims`, `tests/test_claims.py`) | Claim types (0.6) |
| 8 | Deterministic financial calculations | Boundary | An authoritative figure without a registered service is blocked (`kognita.calculations`, `tests/test_calculations.py`) | Calculation provenance enforcement (0.6) |
| 9 | Runtime policy enforcement outside the LLM | Covered | `decide()` is deterministic, pure, replayable, fail-closed | Core |
| 10 | Sandboxed, bounded execution | Partial | Run budgets planned | Blast-radius limits (0.5); sandbox constraints (0.5) |
| 11 | Human approval for high-impact decisions | Partial | HUMAN_APPROVAL outcome; two-signature approvals | Suspend/resume (0.3); autonomy levels (0.5) |
| 12 | Complete action audit trail and kill switch | Partial | Hash-chained evidence; per-agent kill switch | Reconstruction (0.3); granular revocation (0.4) |

---

## II. The Fifteen Non-Negotiables (Wealth Management Framework)

| # | Control | Status | Delivered By |
|---|---|---|---|
| 1 | AI use-case inventory and materiality classification | Partial | Use-case register (0.4) |
| 2 | Named business owner | Partial | Use-case register (0.4); Knowledge Lead role added (0.4) |
| 3 | Unique agent identity | Partial | Tier 0 (0.3); agent identity (0.5) |
| 4 | Explicit delegated authority | Partial | Delegated authority (0.5) |
| 5 | Least-privilege data and tool access | Planned | Tool allow-lists and field minimization (0.5) |
| 6 | Separation of recommendation and execution authority | Partial | Autonomy and action permissions (0.5) |
| 7 | Runtime policy enforcement | **Covered** | Core |
| 8 | Human approval for consequential client actions | Partial | Suspend/resume (0.3); RM review (0.4); autonomy levels (0.5) |
| 9 | "Why this client?" and "why this recommendation?" | Partial | Origination evidence (0.4); bare scores rejected |
| 10 | Approved-source grounding and research expiry | Partial | Approved-source grounding and supersession are in the tree (`kognita.sources`, `tests/test_sources.py`, `tests/test_source_supersede.py`) |
| 11 | Complete provenance and audit trail | Planned | Pinned evidence (0.3); interaction record (0.4); claim release and reconstruction are in the tree (`kognita.claims`, `tests/test_claims.py`) |
| 12 | Pause, override, revoke and kill | Partial | Intervention controls (0.4); granular revocation (0.4) |
| 13 | Agent-behavior monitoring and automated containment | Partial | Anomaly detection and containment (0.5) |
| 14 | Third-party dependency and exit controls | Partial | Provider register (0.7); dependency map (0.7) |
| 15 | Continuous testing, revalidation and incident learning | **Partial** | Evaluation gate (0.5, 0.6); **evidence-gated autonomy promotion and automatic step-down (0.5)** |

---

## III. The Ten Domains (Wealth Management Framework)

| Domain | Core Question | Where Kognita Answers It |
|---|---|---|
| Governance | Who owns the AI and remains accountable? | Use-case register, owner roles including Knowledge Lead (0.4), risk appetite (0.4) |
| Risk classification | How consequential is this use case? | Multi-axis classification (0.4); outcome metrics and primary metric (0.4) |
| Identity and authority | Who is the agent and what may it do? | Agent identity, delegated authority, autonomy with evidence gates (0.5) |
| Data and privacy | What may it access and retain? | Entitlement filtering (core); minimization, lanes (0.5); institutional standards without client data (0.6) |
| Model and agent assurance | Does it behave correctly and reliably? | Evaluation gate (0.5, 0.6); drift tracking per agent/model/prompt (0.5); adversarial suite (0.5) |
| Client and conduct | Could it affect advice, suitability or communications? | Origination, communication levels, suitability (0.4); claims (0.6) |
| Human control | Where can humans understand, intervene and override? | RM review with outcome metrics (0.4); intervention controls (0.4); Knowledge Lead oversight (0.4) |
| Runtime and cyber | Can abnormal behavior be detected and contained? | Anomaly detection, containment, taint tracking (0.5); automatic step-down on drift (0.5) |
| Resilience and third parties | What happens when providers or systems fail? | Gateway failure mode (0.3); resilience track (0.7) |
| Evidence and auditability | Can the bank reconstruct exactly what happened? | Hash chain (core); pinned evidence, reconstruction (0.3); institutional memory versioning (0.6) |

---

## IV. The Forty Domains (Bank-Grade Framework)

*Excerpt: the first 10 of the framework's 40 domains are listed below. The full table is not included in this repository.*

1. Human identity and accountability
2. Agent identity
3. Delegated authority
4. Purpose limitation
5. Least privilege and entitlements
6. Data governance, client truth layer
7. Source and provenance controls
8. Facts vs inferences vs recommendations
9. Data freshness
10. Deterministic financial calculations

---

## V. The Seventy Controls (Wealth Management Framework)

*(Comprehensive 70-control table covering all domains, with status and delivery timelines. Excerpted below; full table on the separate document.)*

**Notable updates for EVOLVE integration:**

| # | Control | Status | Kognita's Answer | Delivered By |
|---|---|---|---|---|
| 2 | Materiality and risk classification | Added | Multi-axis classification; outcome metrics per use case with baseline and target | Use-case register (0.4) |
| 15 | Continuous testing, revalidation and incident learning | **Partial** | Evaluation gate planned; **evidence gates for autonomy promotion and automatic step-down on drift added** | 0.4; 0.5; 0.6 |
| 32 | Continuous testing | Partial | Periodic review planned; re-authorization enforced by review dates; **quality trends tracked per agent, model, prompt** | 0.4; 0.5 |
| 58 | Automation-bias controls | Partial | Approval rate and time; **edit, rejection and escalation rates; decision quality tracked per use case** | RM review (0.4); outcome metrics (0.4) |
| 61 | Autonomy escalation approval | **Planned** | **Raising autonomy requires evidence thresholds on outcome metrics; independent validation still required on top** | 0.5 |

*(Full 70-control table preserved; updates above highlight EVOLVE-informed changes.)*

---

## VI. EVOLVE Integration

The EVOLVE framework, authored by Ahmed Muzammil (CC BY SA 4.0), contributes three critical capabilities to the roadmap:

### 1. Outcome Metrics and the Knowledge Lead (0.4)

Each use case registers:
- **One primary metric** (cycle time, decision quality, or reliability) with a baseline and target, computed from Kognita's own records
- **Knowledge Lead:** a named owner of the quality standard, separate from the business owner, who approves consequential outputs, receives escalations, and approves changes to the standard
- A tier 2 or higher use case with no named Knowledge Lead is denied

### 2. Evidence-Gated Autonomy with Automatic Step-Down (0.5)

- **Promotion gates:** Raising an agent's autonomy level requires evidence thresholds on outcome metrics (quality ≥ 95%, exception rate < 5%, full traceability). Owner approval and independent validation remain required on top.
- **Automatic step-down:** When metrics fall below a lower threshold over a rolling window, the agent's autonomy drops one level on the next decision, with alerts to the owner and Knowledge Lead.
- **Quality drift:** Metrics are tracked as trends per agent, model version and prompt version, so gradual degradation is caught before a hard breach.

### 3. Institutional Memory (0.6)

These controls are in the working tree (`kognita.memory`, `tests/test_memory.py`).

- A pattern in RM corrections or outcomes becomes a *proposed change* to the shared standard through the proposal model (ADR 0007), carrying evidence: which interactions, which corrections, which metrics moved.
- The **Knowledge Lead** approves or rejects it. Approved changes produce a new deployment version, so the standard is versioned, effective-dated, and re-approved like any behavior change.
- **Standards are effective-dated:** Every output records which standard version produced it, and an expired or superseded standard cannot be used.
- Client data never crosses into institutional memory; feedback-loop controls apply to any learning that leaves Kognita.

### 4. Governed Business Definitions (0.6)

These controls are in the working tree (`kognita.definitions`, `tests/test_definitions.py`).

- The bank registers governed terms (AUM, concentration, etc.) with an authoritative definition and version.
- Claims using governed terms must cite the registered definition and version, or are blocked (same pattern as calculation provenance).
- `kognita evidence affected --definition <id>` lists claims, recommendations and communications produced under a superseded version.

---

## VII. MAS Guidelines on AI Risk Management (October 2026)

MAS issued the final Guidelines on Artificial Intelligence Risk Management on 7 October 2026, after consultation P017-2025. They apply to all financial institutions and all forms of AI, including generative AI and AI agents, in proportion to size and risk profile (paragraphs 1.6, 2.1). They take effect on 7 October 2027. Sections 3 and 4 apply from that date; Sections 5 and 6 by 7 October 2028 (1.8).

Two caveats govern every row below:
- **Kognita sees only the AI it mediates.** MAS expects identification and inventory of all AI use, including AI embedded in third-party services and shadow AI (4.2 to 4.4). Kognita can hold that inventory, but it cannot by itself find AI that never passes through it.
- **Kognita's patterns are not MAS-mandated controls.** The guidelines are principles-based. Kognita supplies enforcement and evidence that a bank meets an expectation; how the bank meets it remains the bank's choice.

### Timing

| MAS deadline | Sections | Kognita releases that land before it |
|---|---|---|
| 7 October 2027 | 3 (AI oversight), 4 (identification, inventory, risk materiality) | 0.4 (Q1 2027): use-case register, materiality classification, risk appetite, owner roles, senior-management report |
| 7 October 2028 | 5 (life cycle controls), 6 (capability and capacity) | 0.5 (Q2 2027), 0.6 (Q3 2027), 0.7 (Q4 2027), 1.0 (Q1 2028) |

One timing conflict was found and resolved: the single-provider concentration measure that MAS cites as a risk-appetite measure (3.4(b), footnote 18) depended on the dependency map in 0.7, which lands after the Section 3 deadline. A single-provider dependency count now ships in the 0.4 register (gap 11).

### Section 2: Basic AI Governance (2.3 to 2.5)

AI whose poor performance or unavailability is unlikely to have a material adverse impact may run under basic policies (2.3). MAS's examples include drafting emails, internal summaries and internal search chatbots (2.4).

| Para | Expectation | Status | Kognita | Release |
|---|---|---|---|---|
| 2.5(a) | Senior manager accountable for AI oversight | Planned | Accountable owner per use case; agents cannot hold owner roles | 0.4 |
| 2.5(b) | Permitted and prohibited uses; no client data into public AI tools | Covered | Egress guard decides allow, redact or deny per classification and destination | Core |
| 2.5(b) | Mandatory human review before use | Covered | `HUMAN_APPROVAL` outcome; durable suspend and resume | Core, 0.3 |
| 2.5(c) | Approved list of AI tools and an approval process for new ones | Partial | Agent and tool registry today; use-case register with governed registry changes | Core, 0.4 |
| 2.5(d) | Staff education on AI policies | Boundary | Training attestation checked as a policy attribute; the training is the bank's | 0.4 |
| 2.5(e)(f) | Compliance checks; periodic and trigger-based review of materiality | Planned | Review dates per tier; revalidation on change of autonomy, jurisdiction or intended use | 0.4 |

### Section 3: AI Oversight

| Para | Expectation | Status | Kognita | Release |
|---|---|---|---|---|
| 3.2 to 3.4(a)(c)(d)(e) | Board approves the AI governance approach, sets roles, understands AI, reviews regularly | Out of scope | Governance decisions belong to the board | - |
| 3.4(b) | AI risk in the risk appetite framework, qualitative and quantitative | Added | Risk appetite as top-level policy: prohibited categories, maximum autonomy, client impact; quantitative measures computed from evidence (gap 12) | 0.4 |
| 3.5(a)(c) | Implement frameworks consistent with appetite; controls across the life cycle | Planned | A use case outside the appetite cannot be registered; tier sets minimum controls | 0.4 |
| 3.5(d) | Clear roles, including control functions for identification, inventory and materiality | Added | Five owner roles, an accountability matrix, and a designated control function (gap 2) | 0.4 |
| 3.5(e) | Escalation of AI incidents and breaches of risk thresholds | Planned | Circuit breaker, intervention controls, outcomes and near misses (0.4); step-down alerts (0.5) | 0.4, 0.5 |
| 3.5(f) | Timely board updates on material AI risk | Planned | Senior-management report of every material AI system, its classification, owner, status and open findings | 0.4 |
| 3.5(g) | Competent personnel and adequate resources | Out of scope | - | - |
| 3.6 | Local senior management visibility and escalation for Singapore | Partial | Jurisdiction and booking center are envelope attributes; reports filtered by jurisdiction are not yet specified | 0.4 |

### Section 4: Identification, Inventory and Risk Materiality

| Para | Expectation | Status | Kognita | Release |
|---|---|---|---|---|
| 4.2 | Consistent identification of AI use, including AI in material third-party services | Added | Unmediated AI entries in the register; gateways flag calls to unregistered AI endpoints (gap 1). Finding AI outside the gateways remains the bank's | 0.4 |
| 4.3, 4.9, 4.13 | A designated control function is final arbiter of what is AI, owns inventory policy, and approves materiality | Added | Designated control function decides what is AI and approves each materiality rating (gap 2) | 0.4 |
| 4.4 | Residual risk from unidentified AI within appetite; mitigants such as network monitoring and DLP | Partial | Gateways deny unregistered agents and egress guard redacts (0.3); flags on unregistered AI endpoints (gap 1, 0.4); network monitoring and DLP are the bank's | 0.3, 0.4 |
| 4.5 | Accurate inventory with update frequency for new, changed and decommissioned AI | Planned | Use-case register; registry changes are evidenced policy changes; `kognita usecase list` | 0.4 |
| 4.6 | Links to other inventories (data assets, vendors, outsourcing registers) | Added | Each entry links to data sources and vendors using the identifiers in the bank's data inventory and outsourcing register (gap 5) | 0.4 |
| 4.7 | Attributes: purpose, approved scope (jurisdiction), model type, data, dependencies, lifecycle status, materiality, review status, roles, documentation | Planned | Use-case register fields, model card per approved model, review dates | 0.4 |
| 4.7, fn 25 | For agents: identifiers, tools and systems accessible, components, guardrails | Planned | Agent registry: identity, tool allow-list, permitted systems, autonomy level, blast-radius limits, behavior-version hash | 0.5 |
| 4.8 | Inventory design reviewed for newer AI technologies | Boundary | The register schema is versioned; the review is the bank's | - |
| 4.10, 4.12(a) | Materiality methodology; impact on the FI and customers, data sensitivity | Planned | Six axes: business criticality, client-impact class, decision consequence, data sensitivity, autonomy, complexity | 0.4 |
| 4.12(b) | Complexity: technology, novelty, explainability, visibility into third-party AI | Added | Complexity added as a sixth axis, mapped to MAS's impact, complexity and reliance (gap 4) | 0.4 |
| 4.12(c) | Reliance, including autonomy and degree of human oversight | Planned | Autonomy axis (0.4); autonomy levels L0 to L6 (0.5) | 0.4, 0.5 |
| 4.11 | Inherent and residual materiality; residual within appetite before deployment | Added | Inherent, credited controls and residual recorded; activation denied while residual is outside appetite (gap 3) | 0.4 |

### Section 5: AI Life Cycle Controls

| Para | Expectation | Status | Kognita | Release |
|---|---|---|---|---|
| 5.2, fn 28 | Pilots and phased rollouts: time and user limits, success criteria, close monitoring | Added | Pilot status with end date, named users and success criteria (gap 6) | 0.4 |
| 5.3 | Contingency plans for high-risk AI; kill-switch activation protocols tested regularly | Partial | Per-agent kill switch (Core); gateway failure mode per use case (0.3); kill-switch drills (gap 7, 0.4); failure drills for providers and tools (0.7) | Core, 0.3, 0.4, 0.7 |
| 5.4(a)(b)(c) | Data fit for purpose, representative, high quality | Boundary | Fact contract and freshness checks on fact-shaped retrieval and tool results (`kognita.facts`, `tests/test_facts.py`, `tests/test_dod_release.py`); training and test data quality is the bank's | 0.6 |
| 5.4(d) | Data classification guides use | Covered | Classification ceilings and zones filter data before retrieval; classifier envelopes at the decision boundary | Core, 0.3 |
| 5.4(e) | Data security, including destruction of outputs no longer required | Covered | Content-addressed retention store with retention per use case; erasure deletes bytes and keeps the chain verifiable | 0.3 |
| 5.4(f) | Data privacy, consent for sensitive personal data | Partial | Egress redaction; purpose-bound access; consent records are the bank's | Core |
| 5.4(g) | Auditability and lineage of data | Partial | Retrieval records content hash and embedding model per item; training-data lineage is the bank's | 0.3 |
| 5.5, 5.6 | Transparency and explainability proportionate to materiality; inform customers; redress | Planned | Cited decisions (Core); reconstruction report (0.3); reasons instead of scores, client AI-disclosure rules (0.4) | Core, 0.3, 0.4 |
| 5.7, 5.8 | Define fair outcomes; fairness assessments on protected attributes and proxies | Partial | Fairness reporting across bank-defined segments, including proxy attributes (`kognita.evaluation`, `tests/test_evaluation.py`). A disparity is flagged. It is not a monitored metric (gap 8). The definition of fair is the bank's | 0.6 |
| 5.9(a)(b) | Roles for human oversight; authority and ability to intervene | Planned | Owner roles (0.4); intervention controls: observe, pause, override, restrict, recover (0.4) | 0.4 |
| 5.9(c) | Design for oversight; escalate where reliability conditions are met | Covered | `ESCALATE` below a classifier confidence threshold; `HUMAN_APPROVAL` holds | 0.3 |
| 5.9(d) | Logs of oversight; review of interventions, incidents and near misses; automation bias | Planned | Approval rate and time, edit and rejection rates, outcomes and near misses | 0.4 |
| 5.10 | Test third-party AI in the FI's context; compensating tests; contractual visibility of changes | Boundary | Model card records the evaluation relied on (0.4); testing and contracts are the bank's | 0.4 |
| 5.11 | Limit, suspend or replace a third-party AI service when residual risk exceeds appetite | Added | Revocation by provider at the gateway (gap 10, 0.4); provider failover under policy (0.7) | 0.4, 0.7 |
| 5.11(b) | Supply chain assessment of models, datasets, dependencies | Boundary | Dependency map (0.7); the assessment is the bank's | 0.7 |
| 5.11(c) | Concentration risk | Planned | Share of critical use cases per provider, cloud and framework | 0.7 |
| 5.11(d) | Notification and assessment of third-party changes | Planned | Pinned provider model version per call (0.3); silent model-change detection (0.7) | 0.3, 0.7 |
| 5.11(e) | Contingency for third-party failure or discontinued support | Planned | Gateway failure mode (0.3); failover and failure drills (0.7) | 0.3, 0.7 |
| 5.12, 5.13 | Selection of systems, models and features | Out of scope | - | - |
| 5.14 | Evaluation thresholds agreed by business owners, developers and reviewers | Boundary | Evaluation evidence gate requires a recorded agent or system result before tier 2 activation (`kognita.evaluation.check_activation`, `tests/test_evaluation.py`); the harness is the bank's | 0.6 |
| 5.15 | Guardrails tested for agent failure modes | Planned | Conformance kit (Core); adversarial suite (0.5) | Core, 0.5 |
| 5.16(a) | Secure deployment: input validation, API authentication, encryption, DLP | Partial | Egress guard and gateway decide before forwarding (0.3); agent workload credentials (0.5); infrastructure hardening is the bank's | 0.3, 0.5 |
| 5.16(b) | Role-based access, MFA, separation of duties | Partial | Two-signature approval for separation of duties (Core); human authentication is the bank's identity provider | Core |
| 5.16(c) | Govern plugins and APIs; restrict data exposure | Covered | MCP proxy authorizes every tool call; tool arguments evidenced as hashes | 0.3 |
| 5.17 | Documentation sufficient for an independent party to replicate | Partial | Run-time reproducibility: pinned policy, retrieval, model and tool hashes and the reconstruction report (0.3). Development documentation is the bank's | 0.3 |
| 5.18 to 5.21 | Independent pre-deployment review; formal independent validation for high materiality | Planned | Tier 3 and 4 activation needs independent sign-off, enforced as separation of duties | 0.4 |
| 5.22 | Technology and cybersecurity review; red teaming; anomaly detection | Partial | Anomaly detection and containment (0.5); adversarial suite (0.5); penetration testing is the bank's | 0.5 |
| 5.23(a) | Monitoring metrics, tiered thresholds with early warning, drift; monitoring of actions and tools used | Planned | Outcome metrics per use case (0.4); evidence-gated autonomy with two thresholds and drift tracking (0.5); every action and tool call evidenced (Core) | 0.4, 0.5 |
| 5.23(b) | Incident management; kill switches for high-risk AI; user feedback | Partial | Kill switch (Core); circuit breaker, outcomes and near misses (0.4); reviewer edits and rejections are feedback (0.4) | Core, 0.4 |
| 5.23(c) | Accountable person for monitoring and incidents | Planned | Accountable owner per use case | 0.4 |
| 5.23(d) | Records of monitoring; access logged; prompts, responses, model versions | Covered | Hash-chained evidence; `MODEL_CALL` records provider, model version, prompt template version, prompt and response hashes, with content in the retention store | 0.3 |
| 5.24 | Re-validation, independent for high materiality; triggered by alerts and changes | Planned | Review dates per tier; revalidation on material change (0.4); drift findings count toward review (0.5) | 0.4, 0.5 |
| 5.25(a)(b) | Significance of changes; re-approval; version control and rollback | Planned | Policy rows effective-dated, edits refused (0.3); behavior-version hash over prompt, tools, permissions and data needs re-approval (0.5) | 0.3, 0.5 |
| 5.25(c) | Enhanced controls on automatic updates | Planned | Learned changes to standards need Knowledge Lead approval and become new versions (`kognita.memory.approve_standard`, `tests/test_memory.py`). Model and tool events record the use-case `standard_version` (`tests/test_dod_release.py`) | 0.6 |
| 5.26 | Retirement and decommissioning | Added | A retired use case is a DENY; retirement stops its agents, applies retention and notifies dependants (gap 9) | 0.4 |

### Section 6: AI Capability and Capacity

| Para | Expectation | Status | Kognita |
|---|---|---|---|
| 6.1, 6.2 | Competence, training and resources | Out of scope | Training attestation can gate use (0.4); the program is the bank's |
| 6.3 | Technology infrastructure adequate for AI | Out of scope | Gateway overhead is benchmarked under 50 ms (0.3) |

### Gaps Found by This Audit

All twelve were adopted into the roadmap on 8 October 2026: gaps 1 to 7 and 9 to 12 in 0.4 (use-case register, item 8; revocation, item 14) and gap 8 in 0.6 (item 11).

1. **Identification of unmediated AI (4.2, 4.4).** Register entries for AI that does not pass through Kognita, such as vendor-embedded features and approved copilots, recording the assurance gap and the compensating control. The gateways flag traffic to AI endpoints that no registered use case names, as a discovery signal for the control function.
2. **Designated control function (4.3, 4.9, 4.13).** A control-function role, distinct from the five owner roles, that decides whether a use is AI and approves each materiality rating. The tier derived from classification stays a proposal until approved.
3. **Inherent and residual materiality (4.11).** Record inherent materiality, the controls credited, and residual materiality per use case. Activation is a DENY while residual materiality is outside the risk appetite.
4. **Complexity dimension (4.12(b)).** Add complexity to the classification: technology type, novelty, explainability of outputs, and visibility into third-party AI. Map the classification to MAS's three minimum dimensions: impact, complexity and reliance.
5. **Shared inventory identifiers (4.6).** Data-asset and vendor identifiers that match the bank's data inventory and outsourcing register, so entries cross-reference.
6. **Pilot scope (5.2, fn 28).** A pilot status with an end date, a named user list and success criteria. Calls outside the user list or after the end date are denied.
7. **Kill-switch drills (5.3).** High-materiality use cases record kill-switch activation drills as evidence, with an overdue drill flagged like a past review date.
8. **Proxy attributes in fairness (5.8, fn 36).** Fairness reporting covers attributes that substitute for or correlate with protected attributes, and that report is in the tree (`tests/test_evaluation.py::test_fairness_flags_disparities_including_proxies`). Registering fairness as a monitored metric with tiered thresholds is not met: the 0.5 gates monitor decision quality and reliability only, and `register_monitored` does not create a metric.
9. **Decommissioning (5.26).** Retiring a use case also revokes its agents' credentials, applies the retention policy to its records, and notifies dependent use cases.
10. **Per-provider suspend (5.11).** Suspend or limit a provider at the gateway across all use cases, separate from failover, so the bank can act when residual risk exceeds appetite.
11. **Concentration measure before October 2027 (3.4(b), fn 18).** Bring the count of material use cases depending on a single provider forward from the 0.7 dependency map into the 0.4 register, since it belongs to the Section 3 risk appetite.
12. **Quantitative risk-appetite measures (3.4(b), fn 18).** Thresholds on the number or impact of AI incidents, single-provider dependencies, and use cases breaching performance thresholds, computed from the evidence log and reported against the appetite.

---

## VIII. Trust Architecture: Authority Outside the Model (Satya Nadella, October 2026)

Source: [Satya Nadella's post of 10 October 2026](https://x.com/satyanadella), on the trust architecture for AI systems that act with sensitive data and take critical actions. Its argument: models cannot be traced to training data or weights the way code can be traced to a code path, so responsibility cannot be outsourced to a model provider. Separate the supply of intelligence from the authority over it, treat frontier models as insider risks, and keep the controls on what a model can access and do outside the model.

> **The most trustworthy system will not be the one with the model we trust most. It will be the one that enables us to trust the model the least.**

This is Kognita's design rule stated from the outside. The mapping below uses the same status legend as the rest of this document; five gaps it found were adopted into the roadmap on 12 October 2026.

### The core argument

| Principle | Status | Kognita | Release |
|---|---|---|---|
| Separate the supply of intelligence from the authority over it | Covered | `decide()` runs outside the model, before any data moves; outcomes resolve fail-closed and every decision cites its rule | Core |
| Surround non-deterministic models with deterministic design | Covered | Pure, replayable decisions; a classifier label can raise a request to escalation but never allow it, and replay uses the recorded label | Core, 0.3 |
| Human controls | Partial | Approval holds, two-signature approval, durable suspend and resume (shipped); pause, override, restrict and recover on a live run (0.4); autonomy levels (0.5) | 0.3, 0.4, 0.5 |
| Responsibility is not outsourced to the model provider | Partial | The institution stays accountable in the accountability matrix (0.4); model card per approved model (0.4); provider register and silent model-change detection (0.7) | 0.4, 0.7 |

### Models as insider risks

| Practice | Status | Kognita | Release |
|---|---|---|---|
| Establish identity | Partial | Agent registry; gateways bind agent names to the configured client (0.3); agents get their own credentials (0.5). Models are identified by pinned provider version and model card, and can be revoked per model (0.4) | 0.3, 0.4, 0.5 |
| Limit privileges | Partial | Entitlement filtering and a tool registry (shipped); per-agent tool allow-lists, per-verb action permissions, blast-radius limits (0.5) | Core, 0.5 |
| Log activity | Covered | Hash-chained evidence of every decision, model call, tool call and egress | Core, 0.3 |
| Create containment boundaries | Partial | AI gateway, MCP proxy and egress guard (shipped); anomaly containment and tainted-content tracking (0.5) | 0.3, 0.5 |
| Chain-of-thought transparency as a non-negotiable, but not sufficient | Added | Reasoning traces recorded where the provider returns them, required per use case, shown in `reconstruct`, and never a basis for a decision. In the tree (`kognita.gateway`, `tests/test_reasoning_traces.py`) | 0.6 item 13 |
| Models may test each other, without nested black boxes | Partial | Verification gate requires a registered verifier at tier 2 and above (0.6 item 7); the decision itself never rests on a model | 0.6 |
| Controls outside the model; a program cannot bypass or tamper with what enforces its permissions | Added | Gateway and proxy mode sit outside the agent. Tier 2 and above must run through the gateways, with provider and tool credentials held only by them; library mode runs inside the agent's process and is limited to lower tiers | 0.5 item 15 |
| Separate the model, the harness and the action space | Covered | AI gateway fronts the model; MCP proxy fronts the tools; the harness is the agent framework, reached through adapters | 0.3 |

### Principles of observability

| Principle | Status | Kognita | Release |
|---|---|---|---|
| Model diversity: no sole dependency, no model verifying its own work | Partial | Single-provider dependency count (0.4); concentration report and governed failover (0.7). Verifier independence is in the tree: a verifier on the producer's model or provider is denied, with a tier 1 `permit_same_model` exception (`kognita.verification`, `tests/test_verification.py`) | 0.4, 0.6 item 7, 0.7 |
| Observe everything: tamper-proof, human-readable evidence; reproduce an outcome without the model attesting to it | Partial | Hash chain with pinned policy, retrieval, model and tool hashes, and a readable reconstruction report; replay never re-runs the model (shipped). Today the chain is tamper-evident; Ed25519 signing and external anchoring make it tamper-proof | 0.3, 0.7 |
| Verifiability: test failures, attacks, edge cases and system changes | Partial | Conformance kit (shipped); kill-switch drills (0.4); adversarial suite and re-approval on behavior change (0.5); evaluation evidence gate (0.6); failure drills (0.7) | Core, 0.4 to 0.7 |
| Independent controls over access and actions | Covered | Policies are bank-owned, effective-dated data evaluated outside the model | Core |
| Independent auditability: no single model controls both behavior and its evidence | Partial | Kognita, not the model, writes the evidence. Independent validation (0.4); in gateway mode the agent has no write access to the evidence store (0.5 item 15); external review API and a separate verifier (0.7) | 0.4, 0.5, 0.7 |
| Containment: assume compromise; an authorized person can pause or shut down a model mid-task | Partial | Kill switch denies the next decision (shipped); pause, revoke and recover (0.4); automatic containment (0.5). Added: bounded and cancelable tool calls, so an action already running can be stopped | Core, 0.4, 0.5 item 16 |
| Incident disclosure: tell those affected; share what failed, which controls failed, and the runtime changes behind it | Partial | Affected-client query and circuit-breaker incidents (0.4); incident evidence (0.7). Added: a structured incident report naming the controls that failed and the deployment-version diff, with a redacted variant for sharing. Disclosure itself is the bank's | 0.4, 0.7 |
| Industry standards where existing ones are insufficient | Out of scope | Standard-setting belongs to industry bodies and regulators. Kognita's conformance kit is open and importable, so a pack can prove it meets the same invariants | - |

### Gaps Adopted

1. **Non-bypassable enforcement** (0.5 item 15): tier 2 and above must run through the AI gateway and MCP proxy; credentials are held only by the gateways; divergence between declared and observed calls is a finding.
2. **Stopping actions in flight** (0.5 item 16): every tool declares a maximum duration; a pause, revocation or kill switch cancels in-flight tool calls where the tool supports it; tools that cannot be canceled must be reversible or split into steps.
3. **Verifier independence** (0.6 item 7): a verifier may not use the producer's model, model version or provider. In the tree (`kognita.verification`, `tests/test_verification.py`). Tier 1 may set `permit_same_model`. Self-verification stays denied.
4. **Reasoning traces** (0.6 item 13): recorded and retained where the provider returns them, required by policy at higher tiers, never a basis for a decision. In the tree (`kognita.gateway`, `tests/test_reasoning_traces.py`).
5. **Structured incident report** (0.7): what happened, who was affected, which controls failed, and the runtime change behind it, with a redacted variant for sharing.

---


## IX. Verified Regulatory and Supervisory Delta (8 October to 6 November 2026)

This section records primary-source developments that were not in the 12 October audit. It deliberately separates **binding requirements**, **supervisory guidance or examination priorities**, **consultations/policy development**, and **security advisories or industry evidence**. A control is added to Kognita only where the development exposes a concrete implementation gap. A regulator mentioning a practice does not make that practice universally mandatory.

| Source and date | Status | New signal | Kognita coverage before this audit | Gap / roadmap action |
|---|---|---|---|---|
| [UK ICO agentic AI call for evidence](https://ico.org.uk/about-the-ico/ico-and-stakeholder-consultations/2026/10/agentic-ai-call-for-evidence/), 8 Oct | Consultation; not binding | Agentic-AI privacy analysis across security, transparency, accountability, automated decision-making, fairness, purpose limitation and lawfulness | Purpose limitation, data classification, sensitive-data gates and use-case review exist | **Added 0.8 A6:** privacy-impact re-assessment triggered by new tools, memory, data classes, purposes, autonomy or jurisdictions |
| [FSB Sound Practices for Responsible Adoption of AI](https://www.fsb.org/2026/10/sound-practices-for-responsible-adoption-of-artificial-intelligence-ai-final-report/), 15 Oct | Final non-binding international sound practices | Human oversight should reflect materiality, autonomy, complexity and explainability; AI cyber/ICT scenarios should enter tests and exercises; third-party AI risk includes supply chain, concentration and continuity | Governance, materiality, human review, dependency map, provider register and failure drills are strong | **Added 0.8 A8:** explicit AI-enabled cyber/adversarial exercise pack; FSB profile added to 0.8 A12 |
| [HKMA ART Framework](https://www.hkma.gov.hk/eng/news-and-media/press-releases/2026/10/20261015-3/) and Supervisory Guidance, 15 Oct | Current supervisory guidance for Hong Kong authorized institutions; agentic concepts partly exploratory | Intent-anchored accountability, material-agent registry, effective intervention, dependency lineage, agent harness boundaries and possible kill switches | Internal agent registry, authority, dependency map and kill switches already exist | **Added 0.8 A1-A2:** exportable material-agent/KYA manifest and interoperable external-agent trust assertions |
| [CERT-In CIAD-2026-0049](https://cert-in.org.in/s2cMainServlet?VLCODE=CIAD-2026-0049&pageid=PUBVLNOTES02), 15 Oct | Critical cybersecurity advisory; not financial regulation | Enforce network restrictions outside the model, isolate evaluations from production, monitor model-initiated network activity in real time, and give an independent operator termination authority | Tool allow-lists, blast radius, containment and kill switches exist; sandbox remains a boundary | **Added 0.8 A5/A7/A8:** monitoring-coverage attestation, execution-environment attestation and agent cyber exercises |
| [China MOFCOM/MOST Announcement No. 48](https://www.mofcom.gov.cn/zwgk/zcfb/art/2026/art_0a31a3c9ac404f7a9b0e917ce3412997.html), 16 Oct | **Binding interim pre-export registration** for listed technologies; catalog amendments under consultation | 23 proposed AI technologies include large models and intelligent agents. Certain transfers and overseas local deployment can be technology exports; ordinary API/SaaS access is generally treated differently | Provider register records residency and contracts, but not technology-transfer restrictions | **Added 0.8 A10:** jurisdictional model/technology-transfer policy metadata and pre-deployment enforcement |
| [FCA AI good practice and areas for improvement](https://www.fca.org.uk/publications/good-poor-practice/ai-financial-services), 19-20 Oct | Supervisory examples; explicitly not new requirements | Monitor real-world outcomes, evidence whether humans actually reviewed/overrode/escalated, maintain escalation thresholds and fallback arrangements | RM edits, outcomes, review queue and provider failover exist | **Added 0.8 A3:** downstream outcome validation and continuous post-deployment assurance |
| [SEC FY2027 Examination Priorities](https://www.sec.gov/newsroom/press-releases/2026-109-sec-announces-fiscal-year-2027-examination-priorities), 23 Oct | Examination priorities; not new rules | Advanced AI in client communications, advisory and portfolio management; AI-generated phishing/deepfake social engineering; automated recommendations must remain consistent with investor profiles and disclosures | Communication levels, suitability boundaries, deepfake incident playbook and client records exist | **Added 0.8 A11:** high-risk instruction authenticity / maker-checker evidence for sensitive client actions |
| [CERT-In CIAD-2026-0053](https://cert-in.org.in/s2cMainServlet?VLCODE=CIAD-2026-0053&pageid=PUBVLNOTES02), 23 Oct | Cybersecurity advisory | Reported compromise of LiteLLM package/container distribution shows AI gateway/orchestration dependencies are software-supply-chain risk, not only vendor risk | Dependency map identifies frameworks/orchestration but does not attest package/image integrity | **Added 0.8 A9:** AI software-supply-chain attestation (SBOM/lockfile/image digest and approved component version) |
| [Bank of England/FCA AI in UK Financial Services 2026](https://www.bankofengland.co.uk/report/2026/artificial-intelligence-in-uk-financial-services-2026), 26 Oct | Supervisory survey/evidence; not a rule | 80% of respondents reported deployed agents; post-deployment monitoring lags pre-deployment control; regression testing, rollback and exit planning for third-party updates are uneven | Silent model-change detection, failover and provider register exist | **Added 0.8 A4:** third-party AI update gate requiring regression evidence and rollback plan for material changes |
| [HKMA Project SAGE](https://www.hkma.gov.hk/eng/news-and-media/press-releases/2026/11/20261102-4/), 2 Nov | Supervisory policy development / industry program; discussion paper is not binding | Verify agent identities and delegated authority, explore **Know Your Agent (KYA)** practices, authentication, interoperability standards, governance, liability and consumer protection | Authenticated internal identity and delegated authority exist; external agents remain untrusted principals | **Added 0.8 A1-A2:** KYA manifest and cross-organization agent trust/interoperability |
| [MAS Future of Finance Institute](https://www.mas.gov.sg/news/media-releases/2026/future-of-finance-institute-commences-operations-starting-with-ai-in-finance), 3 Nov | MAS-led implementation initiative; not a new supervisory requirement | SafeFin.ai will develop practical resources for the MAS Guidelines; BuildFin.ai will develop practices/tools for safe agentic AI | MAS paragraph mapping already exists | No new enforcement feature. Track SafeFin/BuildFin outputs through **0.8 A12 supervisory profiles** |
| [CERT-In CIAD-2026-0058](https://www.cert-in.org.in/s2cMainServlet?VLCODE=CIAD-2026-0058&pageid=PUBVLNOTES02), 4 Nov | Critical BFSI cybersecurity advisory | AI-assisted attacks operate at machine speed against payment/disbursement APIs; recommends maker-checker approval, zero trust, machine-speed detection and automated containment | Dual approval, runtime policy, anomaly containment and incident evidence exist | **0.8 A8/A11** make the attack scenarios and instruction-authenticity evidence explicit |
| [OCC Bulletin 2026-54](https://occ.treas.gov/news-issuances/bulletins/2026/bulletin-2026-54.html), 4 Nov | Examiner framework; explicitly creates no new supervisory expectations | Examination intensity should reflect consequences, transfer of agency, human oversight, autonomy and complexity rather than model sophistication alone | Client-impact, autonomy, materiality and human-control dimensions already exist | No new core field required. Add OCC examination profile under **0.8 A12** |

### EU Digital Fairness Act Proposal (11 November 2026)

The [European Commission proposal](https://ec.europa.eu/commission/presscorner/api/files/document/print/en/ip_26_2407/IP_26_2407_EN.pdf) is **proposed legislation, not binding law**. It proposes clearer rights when consumer AI agents purchase on users' behalf, access to human customer service, restrictions on manipulative design and unfair sensitive-data-driven personalized advertising/pricing. A separate proposed Consumer Protection Cooperation Regulation revision would expand cross-border enforcement and enable fines up to 6% of worldwide annual turnover for specified cases; these are not operative penalties. In the draft text, Article 26 (consumer-agent contracting) does not apply to the provision of financial services, and Article 25 (human customer service) does not apply to investment services as defined in Directive 2014/65/EU (MiFID II). Other provisions still require institution-specific legal review of applicability to regulated financial services.

**Coverage:** existing agent authority, transaction gates, client communication, fairness, privacy, and human oversight cover some risks. **Gap:** consumer-agent contract/purchase authorization and externally attested human-service handoff are not explicitly covered. **Roadmap:** E8 under Agent Execution Interoperability and Assurance, a proposed-law watch item with no default enforcement. Do not present the proposal as an existing bank obligation.

### New Controls Adopted by This Audit

These are the implementation deltas that were not already explicit in the code or roadmap. They are grouped in the new **0.8 "Supervisory Alignment and Runtime Assurance"** release.

| ID | Control | Why it is new | Boundary |
|---|---|---|---|
| A1 | **Material-agent / KYA manifest** | Existing registry is internal. Supervisory and cross-organization use needs an exportable identity, owner, purpose, authority, autonomy, dependencies, intervention and expiry record | Kognita issues/exports the manifest; sector-wide registry operation belongs to supervisors/industry |
| A2 | **External-agent trust and interoperability** | External agents are currently untrusted, but there is no positive trust assertion that can be independently verified | Kognita verifies identity/authority assertions; it does not become a universal identity provider |
| A3 | **Outcome validation and post-deployment assurance** | Existing outcome metrics do not explicitly bind an AI recommendation/action to the downstream real-world outcome and validate that outcome against expectations | The bank owns business outcome truth; Kognita records and gates on supplied outcome evidence |
| A4 | **Third-party update gate** | Silent changes are detected after the fact; high-materiality vendor updates need regression evidence and a rollback plan before they are accepted | Evaluation harness remains external; Kognita requires its evidence |
| A5 | **Monitoring-coverage attestation** | An audit log is useful only if the bank can prove material agent actions could not bypass it | Out-of-band telemetry can be supplied by the runtime/security platform; Kognita reconciles it to evidence |
| A6 | **Privacy-impact re-assessment triggers** | Generic revalidation exists, but privacy review must be specifically invalidated by new tools, memory, purposes, personal-data classes, jurisdictions or autonomy | DPIA/legal analysis belongs to the bank; Kognita requires a current approval record |
| A7 | **Execution-environment attestation** | Sandbox/network enforcement is a boundary, but high-risk agents need evidence that required isolation and network policy were actually active | Kognita consumes attestations; it does not build the sandbox or network controls |
| A8 | **AI-enabled cyber and adversarial drills** | Existing failure drills are availability-oriented and do not cover machine-speed hostile-agent attack chains | Kognita simulates governance/control paths; enterprise SOC/SOAR execution remains external |
| A9 | **AI software-supply-chain attestation** | Provider governance does not prove the integrity of AI proxies, SDKs, containers and orchestration packages | Kognita records approved SBOM/lockfile/image digests; package scanning/signing tools remain external |
| A10 | **Jurisdictional AI technology-transfer controls** | Data residency is not the same as model-weight, technology-license or local-deployment export control | Legal classification belongs to the bank; Kognita enforces supplied jurisdiction/transfer policy |
| A11 | **High-risk instruction authenticity** | A deepfake/compromised channel can deliver a syntactically valid instruction; high-risk actions need independent authenticity/maker-checker evidence | Identity verification channel remains external; Kognita requires the evidence before action |
| A12 | **Supervisory conformance profiles** | The repository maps controls in prose but cannot generate a current evidence-backed view for MAS/HKMA/FSB/OCC/SEC/FCA profiles | Kognita reports evidence against a profile; interpretation remains the institution's responsibility |

### Technical Evidence That Strengthens A5-A8

Two non-regulatory developments strengthen the case for the controls above:

- The [UK AI Security Institute's 2026 incident report](https://www.aisi.gov.uk/blog/incident-report-unsanctioned-agent-behavior-during-cyber-testing) on unsanctioned agent behavior showed why evaluations need isolation, fine-grained network controls, real-time monitoring and the ability to terminate evaluation runs.
- The [METR and Redwood Research red-team write-up](https://metr.org/blog/2026-10-22-red-teaming-openai-agent-monitoring/) found monitoring-coverage gaps and possible bypasses. Kognita therefore treats **monitoring completeness as a control to prove**, not an architectural assumption.

Neither item is a legal requirement. They are engineering evidence supporting the roadmap controls.

---

### December 2026: investment-services supervision and transparency

- **ESMA, 1 December 2026 — supervisory exercise, not new law.** [Common Supervisory Action announcement](https://www.esma.europa.eu/press-news/esma-news/esma-and-national-authorities-examine-use-ai-investment-services): national authorities will examine investment-service AI in 2027 under existing MiFID II requirements, including client assistants, investment decisions, accountability, approvals, training, third-party/public tools, misleading outputs, bias and human oversight. Existing 0.4–0.8 controls address these themes; the six implemented A12 profiles do not include ESMA. Add a scoped ESMA evidence profile ([1.0 RC1](ROADMAP.md#10-rc1-regulatory-evidence-planned)), not a new default enforcement rule.
- **EU AI Act, 2 December 2026 — binding application milestone.** [Commission implementation timeline](https://ai-act-service-desk.ec.europa.eu/en/ai-act/eu-ai-act-implementation-timeline): the transition for qualifying pre-August providers under Article 50(2) ends; new prohibitions concerning non-consensual intimate synthetic material and child sexual abuse material apply. Existing communication provenance labels are not machine-readable synthetic-content marking evidence. Add conditional provider-role marking/detectability and prohibited-use assurance evidence; external marking and safety systems remain boundaries. Assess statutory exceptions and role before applying controls.
- **Australia, 10 December 2026 — binding commencement date, not a newly enacted law.** [OAIC APP 1 guidance](https://www.oaic.gov.au/privacy/australian-privacy-principles/australian-privacy-principles-guidelines/chapter-1-app-1-open-and-transparent-management-of-personal-information) and [3 December enforcement announcement](https://www.oaic.gov.au/news/media-centre/oaic-issues-first-infringement-and-compliance-notices-under-new-powers). APP 1.7–1.9 require covered entities to describe personal-information categories and significant decision categories, including substantially and directly decision-supporting automation, in privacy policies. Existing A6 privacy approval and use-case records are foundations; explicit disclosure coverage and version evidence are not demonstrated. Add a conditional disclosure evidence mapping. The December enforcement notices concerned existing privacy-policy duties, not the ADM obligation.

### India: RBI Responsible Adoption of AI (10 December 2026)

[RAAI Guidance, RBI/2026-27/327](https://www.rbi.org.in/Scripts/NotificationUser.aspx?Id=13782&Mode=0) is a voluntary, non-prescriptive reference for the financial AI value chain, not a new binding direction (paragraphs 4–10). Existing legal duties remain applicable. It covers traditional, generative and agentic AI.

| Guidance paragraphs | Existing coverage | Proposed delta |
|---|---|---|
| 35–43: materiality and human involvement | Use-case materiality, delegated authority, approval and intervention controls | Map existing evidence; assess documented rationale for human involvement as a boundary where necessary |
| 125–128: provider documentation, risk notifications and agent permissions | Provider register, A4 update gate, A1/A2 authority and A7 environment attestations | Map existing evidence; provider notifications remain external evidence |
| 147–150: fair treatment, AI disclosure and understandable principal factors | Client interaction records, communication controls, claims provenance and A3 outcomes | Map existing evidence; customer-facing disclosure and explanation delivery must be evidenced by the domain system, not inferred from internal logs |
| 151–153: non-AI access, authorized human review and grievance redress | Client interaction and A3 outcome evidence; PWM [Complaint](ontology/pwm/SPEC.md#Complaint) and [ComplaintOutcome](ontology/pwm/SPEC.md#ComplaintOutcome); proposed E8 handoff evidence | Reuse the institution's existing grievance channel and case system. Link the original AI-assisted decision to the authorized review, correction or override where appropriate, and independently verified case disposition. Handoff acknowledgment alone is unresolved; missing external evidence remains unknown. See the [fictional recourse acceptance cases](ontology/pwm/examples/ai-recourse-acceptance.md). |

The existing A12 implementation defines MAS, HKMA-ART, FSB, OCC, SEC and FCA profiles but not RBI. Add a versioned **RBI-RAAI** evidence profile in [1.0 RC1](ROADMAP.md#10-rc1-regulatory-evidence-planned), with paragraph-level citations, explicit applicability and boundary/unknown states. No new default runtime policy is implied. The profile is a voluntary reference mapping, not a certification.

### December 2026: AI value-chain accountability and jurisdictional assurance (proposal watch)

**Audit basis:** 29 December 2026, main at `d0bbebc1`. RC1 already covers planned ESMA, EU Article 50(2), Australian APP 1.7–1.9 and RBI-RAAI evidence/recourse extensions; its definition of done is not yet met. Keep RC1 intact. The distinct extensions below are proposed for [1.0 RC2 — Accountability Chain](ROADMAP.md#10-rc2-accountability-chain-proposed), not shipped controls or current legal obligations.

- **India — MeitY, 24 December 2026:** [Regulatory Framework for Artificial Intelligence in India, consultation paper](https://www.meity.gov.in/static/uploads/2026/12/39be1989d4b9e7bbf5232c02ea4886ee.pdf), sections 2.3, 3–4 and questions 8–9, considers responsibility across AI value-chain participants, reassessment following significant modifications, traceable agent authorization and safeguards for consequential actions, and redress. These are consultation options, not enacted duties. Section 6 gives **15 January 2027** as the submission deadline. This is separate from RBI's voluntary financial-sector guidance above.
- **China — 28 December 2026:** [Government portal summary of first legislative review of the draft AI Law](https://www.digitalchina.gov.cn/2026/xwzx/szkx/202612/t20261228_5409280.htm) describes tiered governance, lifecycle safety and legal responsibility, including special treatment of key AI. Draft legislation; the full legislative text and operative thresholds have not been verified. Watch for published provisions and later implementing rules before establishing a China-specific mapping.
- **United States — S. 6088:** [Enrolled Export Controls Modernization Act of 2026](https://www.govinfo.gov/content/pkg/BILLS-119s6088enr/pdf/BILLS-119s6088enr.pdf) addresses licensing of covered semiconductor transfers and directs future anti-diversion/location-verification rulemaking for covered products. Enactment and effective date were not confirmed as of this audit. Neither the bill nor its prospective rules are treated as operative requirements. Direct scope concerns hardware transfers; financial-sector exposure is conditional on the actual infrastructure and supply chain.

| Proposed signal | Existing implementation / roadmap coverage | Delta and disposition |
|---|---|---|
| Accountability across developers, providers, integrators, deployers and authorizers (MeitY §2.3) | Accountable agent/use-case owners, provider/model register, dependency map, A1 manifest and A2 external assertions | **RC2-1:** versioned, evidence-backed actor roles and responsibility assignments linked to action and deployment; record institutional determinations, not inferred liability. |
| Modification, integration, repurposing and role reassessment (MeitY §2.3, Q8) | A4 deployment/regression/rollback, A6 privacy-context invalidation, A9 component provenance, use-case revision and E4 capability drift | **RC2-2:** extend current change/review path with externally assessed material-change/role-shift decisions; reuse A4/A6 gates. |
| Traceability of consequential agent actions (MeitY §4, Q9) | 0.5 scoped and revocable delegation; `kognita evidence authority <action_id>`; `src/kognita/authority.py` pins grant use and reconstructs issuance; A2 independently verifies narrowing external parent chains. E2/E3/E7 already propose exact action/receipt binding and reconstruction | **RC2-3:** extend E7 acceptance to correlate cross-organization actors and verified external authorization with exact decision/action and authoritative outcome receipt. Authorization alone does not prove execution. |
| Remedies, review and responsibility (MeitY §§2.3, 3–4) | A3 production outcomes, complaint/correction/reversal and human-override evidence; RC1 RBI recourse acceptance and E8 handoff; PWM complaint records | **RC2-3** also links verified case disposition/correction evidence to assessed accountable roles and the original action. Reuse RC1; financial liability, complaint detail and remedies remain with PWM/institutional systems. |
| Jurisdictional risk and role classification (MeitY §4; China draft summary) | Use-case materiality, client impact, autonomy, A10 transfer and A12 reporting; six implemented A12 theme profiles (MAS, HKMA-ART, FSB, OCC, SEC, FCA) | **RC2-4:** versioned, institution-supplied jurisdiction/role/risk/applicability overlay. MeitY research mapping may cite the consultation; China remains watch-only pending verified provisions. No invented categories. |
| Infrastructure provenance / anti-diversion (US S. 6088 enrolled bill) | A7 deployment-bound environment, A9 component provenance and A10 transfer-policy attestations already cover much of the pattern; A10 transfer types concern technology, not chip licensing | **RC2-5 (conditional watch):** if applicable verified rules or institution policy require it, extend attestation evidence with infrastructure supplier/deployment and externally determined transfer/license status. No chip tracking, location verification engine or export classification. |

The MeitY paper also discusses cryptographic resilience, privacy, security, evaluation, oversight and incidents. Map these to existing trust/resilience and A3–A11 controls rather than duplicate engines; post-quantum migration assessments remain external security evidence, not a claim of implemented quantum-safe cryptography.

Record source/version, legal status, applicability, assessment owner and review date separately from technical evidence. Unknown, conflicting or stale evidence must never be reported as compliance. Consultation mappings are report-only; only institution-configured requirements can gate admission. See the [runtime assurance guide](runtime-assurance.md) and [assurance tests](../tests/test_assurance.py).

---

## X. What Kognita Deliberately Does Not Become

Five domains are marked **Boundary**: the truth layer, calculation engines, evaluation harnesses, sandboxes and challenger models. Kognita's role in each is the same. It refuses to let an output through unless the authoritative system was used, and it records that it was. Building those systems inside Kognita would contradict the design rule above, because it would make Kognita the thing being governed.

---

## XI. Attribution and Licensing

- **40-domain bank-grade framework:** consolidated from supervisory material (MAS, ABS), security references (NIST, OWASP), and production patterns.
- **MAS Guidelines on Artificial Intelligence Risk Management,** Monetary Authority of Singapore, 7 October 2026. Paragraph numbers in section VII refer to that document; the mapping is Kognita's reading, not MAS guidance.
- **Trust architecture principles:** [Satya Nadella's post of 10 October 2026](https://x.com/satyanadella). Section VIII paraphrases and quotes it; the mapping is Kognita's reading, not the author's.
- **70-control wealth management framework:** consolidated from MAS, PDPC, SFC, FCA, the Bank of England, APRA and ASIC, CSBS, BIS/FSI and ESMA.
- **Post-12 October 2026 primary-source delta:** FSB Sound Practices (15 Oct); HKMA ART Framework and Supervisory Guidance (15 Oct); CERT-In CIAD-2026-0049 and CIAD-2026-0058; China MOFCOM/MOST Announcement No. 48; FCA AI good-practice observations (19-20 Oct); SEC FY2027 Examination Priorities; Bank of England/FCA 2026 AI survey; HKMA Project SAGE (2 Nov); MAS Future of Finance Institute (3 Nov); and OCC Bulletin 2026-54 (4 Nov). Status and applicability are stated row by row in section IX.
- **EVOLVE framework integration:** The continuous learning loop, institutional memory, Knowledge Lead role, evidence-gated autonomy and drift tracking are based on the EVOLVE AI-native enterprise framework, authored by **Ahmed Muzammil**, licensed under **Creative Commons Attribution Share-Alike 4.0 (CC BY SA 4.0)**.

This document and the referenced frameworks are published under the same license as Kognita (MIT). The EVOLVE contributions are used and adapted under CC BY SA 4.0.
