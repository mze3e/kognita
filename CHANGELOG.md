# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Breaking changes

- Removed native search and parsing modules `kognita.ingest`, `kognita.retrieval`, and `kognita.vectors`, the `docling`, `vec`, and `local-embeddings` extras, and the local embedding server example.
- Broker retrieval requires an authorized Kognos scorer. Pinned evidence, replay, reconstruction and the retrieval failure drill retain their governance responsibilities.
- Migrate document parsing and search to Kognos. Configure `kognita_kognos.Mount` and run `kognita serve --mcp --root-config config.json` (see the [mount guide](docs/kognos.md); do not expose a second HTTP endpoint), or use `KognosRanking` or `SnapshotRanking` for authorized stored passages. See [the migration guide](docs/scoped-ranking.md).

## [0.10.0] - 2027-01-02

This release ships the integration stack merged in #211 (source pull requests #185, #187 to #210 and #191), and the fixes in #184 and #205. Releases before 1.0 may break compatibility between minor versions. It is not a production-readiness or security sign-off.

### Integration

- Delegated model calls return gateway evidence, and delegated run creation is bound to a persistent budget.
- Human model decisions are authenticated, and runtime restart is tested. Stateless MCP tools are authenticated, and the backend identity is bound to the proxy decision.
- Connected deployment credentials and gateway liveness are checked.
- Configured approvals are gated on provider tests and disclosure evidence. Separate reviewer and case-system evidence is verified for grievance dispositions.
- Signed domain controls: two enrolled operators are required for managed domain changes, installed domain controls are discovered without loading plugins, signed domain controls apply to every decision on an enrolled engine, typed domain controls are bound to authenticated host scope, and control packs cannot widen claim audiences.
- Calls to private tool hosts can be held and resumed with a signed human decision. Governed workspace file reads are tested against the separate Kontexa host.
- Signed client drafts are rejected before promotion even after policy refusal.
- Kognos parsing and scoring can be used behind broker controls, and scoring inputs can migrate to an optional Kognos snapshot. Scaffold search can run through persistent Kognos generations.
- ESMA and RBI-RAAI evidence can be reported at a selected instant. The engine is proven on an invented healthcare domain, staged banking data is compared with the live rule inventory offline, and assignment fields are read from scoped domain packs.
- The proposed knowledge boundary and standards limits are documented (#191).


### Removed

- Working and relationship memory: `MemoryRecord`, `MemoryScope`, `write_memory`, `propose_memory` and `verify_memory`. Kognita no longer stores working or client memory; it governs access to the layer that does. Institutional standards stay, with `Standard`, `propose_standard`, `approve_standard` and `current_standard`. Evidence chains that hold earlier memory events still verify. A standard is still refused when it contains the id of a client with an interaction or a claim, or the text of a client claim. In a database that still holds client memory from an earlier version, its client ids and text are refused too. Text that retention has erased can no longer be compared, and damaged text stops new standards until it is resolved. Finish or reject pending relationship memory proposals before upgrading, because this version cannot verify them. PWM keeps its memory scope codes, which cite an earlier Kognita release; they are no longer compared with Kognita's source.

### Changed

- The standards check also compares signed relationship submissions retained in approval checkpoints. It can miss embedded client IDs shorter than 3 characters and text shorter than 12 characters. Check the provenance of copied material before approving a standard.

- The PWM ontology, shapes, examples, profiles and specification are relicensed from CC BY-SA 4.0 to MIT, matching Kognita and FIBO (author decision, 6 Dec 2026). The license IRI in the Turtle headers is now `https://opensource.org/licenses/MIT`, and the ontology header carries a `dcterms:rights` note that versions published before 6 Dec 2026 were released under CC BY-SA 4.0. No version change. The EVOLVE reference record keeps its own CC BY-SA 4.0 license.

### Added

- The MCP proxy can mount a connected Kognos vault. It binds reads to an authenticated delegation and requires independent verification and separate approvals to propose and apply relationship notes. See [Connecting Kognos](docs/kognos.md).
- PWM now also ships `docs/ontology/pwm/pwm.owl`, a deterministic RDF/XML serialization of `pwm.ttl`, generated by `tools/build.py` and checked for graph isomorphism. SHACL shapes stay in Turtle. No version change.

### Fixed

- `kognita packs load` and `kognita serve --pack` no longer let one pack replace another pack's rule. Rule ids were shared by every pack, so a second pack with a rule of the same id closed the first pack's rule and put its own in force, and evidence recorded only `modified`. A rule now belongs to the pack that loaded it, for as long as the stored rule is the one that pack loaded. A load that names a rule in force or scheduled for another pack is refused before any rule is written and exits with status 1, even when the two rules are the same. It appends `POLICY_CHANGE` with action `PACK_LOAD_REFUSED`, once for repeated identical refusals. If the refusal cannot be recorded, as when a signed chain needs a signing key, the command says so and still refuses.
- A pack no longer replaces a rule the operator changed, whether by `kognita policy load` or `supersede_policy()`. Loading a pack's rule with `kognita policy load` takes it over, even when the rule is the same, and a pack may then load only an identical copy.
- A closed rule comes back into force when it is loaded again. The load reported success while the rule stayed closed. It now starts at the time of the load, not at the file's earlier `effective_from`.
- `supersede_policy()` reads the row again under a lock before replacing it. Given a copy read before another writer replaced the rule, it inserted a second version and both were in force; it now raises `PolicyEditError`. A row whose end is already set, even in the future, is refused with `policy is already closed`. A caller in a transaction that keeps its own snapshot (an explicit `BEGIN` on SQLite, or repeatable read or serializable on PostgreSQL) can get a database error or `ValueError` instead, and nothing is written. On PostgreSQL every call now waits for a running policy load, with or without evidence; without that wait both could leave a version in force. A call also refuses a row that was never stored, and a row whose rule was edited in place.
- A pack load now prints the rules an earlier version loaded that this version no longer has. They stay in force, as before.
- `LOAD` events for a pack record its `version`, its `origin`, any `dropped` rules, and under `rules` the hash of each stored rule the pack owns. A pack whose only change is a scheduled rule now appends an event, so on a signed chain that load needs a writer that can sign, as other loads already do. A load that cannot be recorded now prints why and exits with status 1, not a traceback.
- `kognita policy load` and `kognita packs load` now read the policy changes in evidence first. If any of those records was altered, every policy load is refused, including one that tightens policy, until the evidence is investigated.
- `supersede_policy()` keeps the rule's `id` when the new rule leaves it out.
- On PostgreSQL, `supersede_policy()` with evidence takes the evidence lock before the policy row, the same order as a load.
- **What existing deployments should check.** Ownership is read from evidence, including loads before this change. A load that worked before is now refused, and `kognita serve --pack` does not start, in four cases: two loaded packs contain the same rule id, even with identical rules; one pack had already replaced another's rule; you loaded a rule with `kognita policy load` and the pack's version of it differs; or a new pack version changes a scheduled rule that was loaded before this change, because no event recorded it. The message names the rule. To resolve it, load the version you want with `kognita policy load <rule file>`. `kognita policy load` of a directory still treats that directory as the whole policy and closes every rule in force outside it, including pack rules. Scheduled rules are not closed. For a pack rule loaded before this change, a change made without evidence cannot be detected, for example by `supersede_policy()`: the rule still belongs to the pack, which may replace it again. Load your version of it with `kognita policy load` to take it over.

- A change file that a load refuses no longer alters the policy directory. `kognita policy load change.md --policy DIR` rewrote the files and archived the change before it wrote the rows, so a refused load left the two different and the same change could not be loaded again. The files are now written last and put back if the load fails. If the process is killed between the two, the files can be ahead of the rows: check the directory, then run `kognita policy load DIR`.
- A start time with an offset other than UTC now has the same policy hash before and after it is stored, and a day limit starts at midnight UTC for a clock in any time zone. An hourly or minute limit no longer counts an action exactly one window old when that instant is midnight.
- When a call is refused with 503 because evidence cannot be written, the `kognita.gateway` or `kognita.mcp` log now names the kind of failure. The response to the caller is unchanged.

### Documentation

- The PWM README/status, handover, roadmap and PWM change log now record #173: ROBOT 1.9.11, `tools/check.py`, OWL 2 DL and HermiT, and evidence and register export checks in CI.

## [0.9.0] - 2026-11-19

This release is a minor version because it renames identifiers and values (see Changed, below). Releases before 1.0 may break compatibility between minor versions.

### Ontology (PWM)

- PWM 0.8 (18 Nov 2026): brings PWM level with Kognita 0.8 in one release that covers milestones 0.6 to 0.8. New module 12 for trust and resilience (signing keys, rotation and revocation, anchors, recovery bundles, external reviews, the provider register, failover and model-change detection, the dependency map, concentration, failure drills, retention by record class, incident reports), runtime assurance (assurance policy, agent manifest, external-agent assertions, deployment attestations, update approvals, approved components and advisories, technology transfer classification, production outcomes, conformance reports) and the milestone 0.6 records found missing (verifier independence, evaluation evidence, fairness reports, reasoning traces, claim envelope, memory governance, learning exports and exclusions, sensitive attributes). Every Kognita vocabulary enum now has a PWM code list with equal notations, checked by `tests/test_kognita_vocabulary.py`; all 31 event types are present; a mismatch it found (`POSSIBLE_BANK_CAPABILITY`) is fixed. Ranges for ten properties, reasoning axioms (disjoint classes and functional properties), and example data for every class and property, enforced by `tests/test_example_coverage.py`. See `docs/ontology/pwm/CHANGELOG.md` and `REVIEW_0.5.md`.
- PWM uses US English throughout. Nine PWM terms are renamed (`AuthorisedSignatory`, `BehaviourAnomaly`, `BehaviourBaseline`, `BookingCentre`, `bookingCentreCode`, `CommContextualisedInsight`, `InternationalOrganisationPEP`, `UnusualAgentBehaviour`, `VerbAnalyse`) and `PossibleProviderCapability` becomes `PossibleBankCapability`; each old IRI stays declared as a deprecated alias for one version.
- PWM roadmap renumbered: the business-scope and supervisory-readiness releases are 0.9 and 0.10, so they no longer share a number with Kognita 0.8. The source is pinned to Kognita 0.8.0.
- PWM 0.10 (19 Nov 2026): builds the roadmap's 0.9 and 0.10 scope in one release. New module 13 for business scope (costs and charges, inducement disclosure, product approval and target market review, complaint outcomes, periodic suitability review, orders, executions, allocations, best-execution records, corporate actions, income, CRS and FATCA reporting records, lending facilities, performance provenance). New artifacts under `docs/ontology/pwm`: the MAS AIRG paragraph map, an AI inventory profile, ten reconstruction queries, a mapping table for 114 Kognita vocabulary values and 25 policies, a JSON-LD context with a round trip that reads a signed Kognita evidence export as PWM RDF, five jurisdiction profiles and a code-list profile. All datatypes are now in the OWL 2 datatype map. Kognita #173 (22 November 2026) wired the reasoner, `tools/check.py`, and evidence and register export checks into CI; citation verification, FIBO alignment of the operations terms, and the live inventory register remain open. See `docs/ontology/pwm/CHANGELOG.md` and `GAP_ANALYSIS.md`.

### Changed

- **Breaking: US English for identifiers, values and modules.** Variables, functions, string values, reason codes, policy-pack data and docs now use US spelling. Renamed values and keys that appear in stored data or configuration: action verb `analyse` to `analyze`; assurance transfer type `licence` to `license`; drill scenario `unauthorised-network` to `unauthorized-network`; deployment key `memory_behaviour` to `memory_behavior`; policy attribute `booking_centre` to `booking_center`, with pack files `booking-centre*.yaml` renamed to `booking-center*.yaml` and the `private-banking` pin recomputed; check codes `C1-LABELLED` and `C1-UNLABELLED` to `C1-LABELED` and `C1-UNLABELED`; the outcome `cancelled` to `canceled`; the export field and CLI flag `anonymisation` to `anonymization`; the fairness metric key `prioritisation_rate` to `prioritization_rate`; and helper names such as `_authorised_human`.
- Compatibility kept: the `--anonymisation` flag still works, assurance policies stored with `licence` load as `license`, and deployments stored with `memory_behaviour` are still read.
- **What existing deployments must do:** delegations and agent tool lists stored with the verb `analyse` must be re-registered with `analyze`; deployment-bound attestations whose digests cover `memory_behaviour` or the old verb must be refreshed, because the digest input changed; policy overlays that name `booking_centre` must be updated. Evidence chains written before the change still verify, since stored events are not rewritten.

### Documentation

- Prose in the README, roadmap, control frameworks, runtime assurance and the other docs uses US English. Inline code, CLI flags and runtime values are unchanged.
- The PWM README describes the current state; history moved to a generated `docs/ontology/pwm/CHANGELOG.md`.

### Continuous integration

- A PWM job regenerates every generated PWM artifact and fails on any difference, then runs the SHACL validation and the PWM tests, including the Kognita vocabulary parity check.

## [0.8.0] - 2026-11-09

### Fixed

- Pending edits are flushed and retained interactions refreshed before outcome validation; externally deleted expired evidence objects still produce a chain break, with an incident-recording attempt on the public `verify_chain` path. Conflicting pending interaction edits are refused instead of overwriting committed changes.

- Concurrent outcome submissions serialize before governing-state reads, preventing duplicate acceptance, missed adverse thresholds and lost autonomy reductions. Real PostgreSQL process tests verify signed chains, exact sequence continuity, refreshed policy and atomic rollback.

- Chain verification refreshes every stored event before hashing, including retained non-assurance ORM objects after raw database tampering.

- Offline drill transcripts preserve the configured payload redaction hook before simulated evidence is retained.

- Signed assurance CLI writes accept a separate evidence-chain signer; mapped tool subjects cannot replace the invoked tool in external trust checks. A4 reports require the current policy digest, and drill evidence omissions raise explicit errors.

- Historical assurance replay uses the recorded sequence and time cutoff so later actions do not change a past monitoring decision; live checks still see current actions. PostgreSQL 12 is the minimum server version for transactional enum upgrades.

- Review corrections: good outcomes no longer retrigger adverse thresholds; required revalidation writes roll back on failure; exact instruction records, normalized manifest datetimes and deployment-specific update reports select the correct evidence. Admission and advisories verify one batch while preserving old-row tamper detection. Existing PostgreSQL event enums receive an idempotent assurance upgrade during initialization.
- TypeScript package metadata targets 0.8.0 with public package exports compatible with the published 0.7.0 verifier and generated type declarations.

### Ontology (PWM)

- PWM 0.1 to 0.3 (2 and 3 Nov 2026, #160, #162, #163): first public draft (ten modules, a reference register where every term cites its grounds, OWL 2 DL with SKOS code lists, SHACL shapes, a synthetic example and negative tests); FIBO grounding re-verified against a pinned commit and EU sustainability preferences; runs, budgets, durable approvals, gateway calls, classifier evidence, pinned checks, retention and reconstruction coverage.
- PWM 0.4 and 0.5 (5 Nov 2026, #164, #165): ingestion, declarative policy, review queues, circuit breaker and outcomes; agent identity, scoped authority, autonomy, blast radius, fleets, sandbox output and enforcement attestations.
- PWM roadmap from 0.1 to 1.0, following the Kognita milestones (#166).
- PWM 0.5 review fixes (4 Nov 2026): remove the duplicate liveStatusSubject, liveStatusValue and observedAt fields so every live authority observation uses one format; make a delegation's permitted data class a checked ceiling (DelegationCeilingShape); reject an agent whose effective autonomy exceeds its maximum (AgentAutonomyShape); list union range members in SPEC instead of a generated ID; derive the README counts in the build. Rebuild the ontology and specification.
- PWM 0.5 review: merge the 0.4 live-status and evidence-chain checks; require dated risk committee, data governance committee or CRO approval for firm limits and promotion gates; correct classification ranks, UTC review expiry and completed human approval checks; clarify field scope and constraint messages. Rebuild the ontology and specification.
- PWM 0.4: add NEW FastContext AuthorityLiveStatus for decision-time revocation and kill-switch checks, with SHACL rules and negative fixtures. Keep authority and switch definitions in SlowContext. Fail ontology builds on broken example evidence chains.

### Added

- 0.8 supervisory alignment and runtime assurance: owner-configured signed KYA manifests and external-agent assertions; deployment-bound privacy, monitoring, environment, transfer and instruction attestations; candidate-bound third-party update evaluation and regression/rollback approval; authoritative production outcomes with revalidation/step-down; approved component digests and advisory quarantine; eight offline hostile-agent decision drills; versioned evidence-backed MAS/HKMA/FSB/OCC/SEC/FCA theme reports and `kognita assurance` commands. Existing deployments opt in through an accountable-owner policy. Adds the `ASSURANCE` evidence event and optional `EvaluationResult.deployment_hash`; no new core dependencies or database columns. See `docs/runtime-assurance.md`.

- Correct the 0.8 assurance documentation after PR #167 review: cite the AISI and METR/Redwood technical evidence, align the claims with those sources, and include selected SEC/FCA themes in the A12 acceptance criterion.

## [0.7.0] - 2026-10-31

### Documentation

- README 0.7 trust and resilience section, `docs/business-continuity.md` for R12, and evidence notes for every 0.7 definition-of-done item.

### Added

- R11 record-class retention via `RecordClassRetention` and `kognita retention class set|list`. Explicit `record_classes` on retained content support client communications, advice, recommendations, approvals, transactions and compliance records; a matching `kind` also adds a class hold. Each class and use-case period must elapse before erasure, with `R11-RECORD-LIVE` refusal for live or unconfigured holds. Shared content preserves independent class holds, including across backup and restore. CLI periods use days or `none` for an indefinite hold.

- R10: `kognita drill simulate <kind> --usecase <id>` reads registered `failure_mode`, approved models and failover. Eight offline faults exercise gateway, retrieval/fact admission, governed tools, credential checks, integrity checks and model-change detection. Savepoints restore live state; result evidence retains the verified path transcript. Unknown inputs, corrupt chains, incomplete evidence and conflicting FAIL_CLOSED/failover configuration refuse. Gateway outages now record R13 DENY decisions.

- R9 concentration report via `kognita deps concentration`: distinct critical use-case shares per provider, cloud, framework, vector platform and orchestration layer. Use-case registration accepts `cloud`, `framework`, `vector_platform` and `orchestration`; absent declarations are reported as unknown. Analysis verifies local evidence and preserves legacy chains.

- R8 local dependency map from current use-case, agent and model registers, compared with verified model, tool and retrieval evidence via `kognita deps map|check`. Divergence emits `R8-UNDECLARED` or `R8-UNUSED`; ambiguous attribution is a finding and corrupt evidence refuses analysis. Missing infrastructure metadata remains unknown.

- R14 verified incident reports with timeline, affected clients, recorded control failures and missing evidence, and deployment comparisons; `kognita incident report <id> [--redacted]`. Redacted reports expose fixed labels and aggregate counts only. R4 static detect, contain and investigate guidance for nine incident types via `kognita incident playbook <type>` and `docs/incident-playbooks.md`.

- R13 incident timelines for chain breaks, gateway outages, degraded periods and provider failures, reusing `record_incident`, with `kognita incident list|show|export`. Store outages retain detection times in a process-local queue until recovery; process termination can lose pending records. Verification still refuses detected corruption if incident recording is unavailable.

- R5 governed failover on provider connection failures, HTTP 5xx responses and model changes. An approved fallback card on the configured, registered provider gets one retry through full admission, with `R5-FAILOVER` decision evidence before retry. Invalid, cross-provider and exhausted targets refuse with `R5-UNAPPROVED-FALLBACK`; unavailable evidence prevents fallback.

- R7 gateway detection of served model changes against the card selected at admission, with `R7-MODEL-CHANGED` refusal and `REVALIDATION_TRIGGERED` evidence, including deferred recovery. Use-case `failover` defaults to stopping; setting an approved card ID permits one fallback attempt through full admission on the configured provider. Cross-provider targets stop until governed provider routing is implemented.

- R3 and R6 local ICT third-party provider register with complete contract details, incident history and regulatory cooperation; `kognita provider register|list|show`. Gateway admission denies unregistered or incomplete providers with `R3-UNREGISTERED` before forwarding. Contract details are stored as JSON payload keys.

- T4 independent TypeScript verifier `@kognita/verify` and `kognita-verify` CLI with zero runtime dependencies, built-in Ed25519 and SHA-256, shared Python agreement fixtures, and Node 22 CI. No npm publication workflow.

- T3 public external review API (`request_review_period`, `annotate`, `submit_review`) with immutable sequence periods, annotations, reviewer signatures checked against the authenticated R2 registry, and `EXTERNAL_REVIEW_SUBMITTED` evidence. Independent verification checks reviewer signatures.

- R1 recovery bundles with chain, retained bodies and holds, retention policies, replayed key registry and anchors; `kognita backup create|verify|restore PATH`, sequence/time recovery, and a CI restore drill. Restore requires a new SQLite destination, verifies before publication, and refuses unavailable historical retention state. Existing `--public-key` and repeatable `--anchors` supply independent trust inputs.

- Optional `postgres` backend with transaction-scoped evidence writer locking, append-only guards, forced run RLS via `kognita db rls apply`, and Postgres 16 integration CI (T2). Trusted brokers bind `run.agent_id`; replication and role provisioning remain operator responsibilities.

- External file checkpoints through `AnchorSink` and `FileAnchorSink`, `ANCHOR_PUBLISHED` evidence, `kognita evidence anchor PATH [PRIVATE_PATH]`, and `evidence verify --anchors PATH` (repeatable). T6 verification detects rewritten or truncated anchored prefixes. Keep checkpoint files in separately controlled storage; network sinks remain future extras.

- Key rotation, revocation and escrow evidence with a chain-derived private registry, verification across rotations, and `kognita keys rotate|revoke|list` (R2). Inactive keys and signatures at or after a revocation cutoff fail closed.

- Optional Ed25519 evidence signing with `signing`, `EvidenceSigner`, signature and key ID fields, `kognita keys generate`, and `kognita evidence verify --public-key`. Configured signing refuses writes without its extra (T1). Legacy evidence hashes remain unchanged.

- `kognita db migrate|status` upgrades legacy SQLite evidence tables in one transaction, preserves hashes, indexes and guards, and rolls back interrupted migrations (T5).

- Evidence events carry `schema_version`: new events use version 2 and hash the version; existing rows default to version 1 and retain their original hashes. Exports and verification support both versions (T5 part 1).

## [0.6.1] - 2026-10-31

Patch release closing bypasses found in review of 0.6.0. No new public names beyond those already on main.

### Added

- `release_scope` on a use case sets how tightly a claim release is tied to its target: `usecase` (default; the release must name the request's use case), `client` (and the claim must be about the request's client) or `interaction` (and the release must have been made in the request's interaction). The gateway reads an `interaction_id` header and takes the client from the stored interaction, never from a header, and only when that interaction is for the request's purpose. Public-lane sends take `usecase_id`. An unknown scope fails closed as `interaction`.

### Fixed

- A claim invalidated after its release, for example by superseding its source, no longer covers text on the gateway or communication paths. The cover check reads the latest snapshot of each claim.
- The claim cover check no longer re-verifies the whole evidence chain on every material response; it reads only claim events. Chain verification stays in `reconstruct`, replay and `evidence verify`.
- A value that carries `value` and `as_of` but lacks the rest of the fact contract is admitted, and so suppressed, instead of passing through as plain data.
- `verify_claim` pins the producer: the provider, model and version must match a recorded `MODEL_CALL`, or the verification is denied `C7-PIN`.

### Changed

- Source lifecycle CLI aliases and house-view supersession regression coverage, preserving stale release and distribution safeguards.

## [0.6.0] - 2026-10-30

Release 0.6 "Claims" work: material claims are typed, grounded in approved sources, checked for calculation provenance, governed definitions and freshness, and verified by an independent verifier before they reach an RM or client. It also adds memory governance, learning export controls, sensitive-attribute and vulnerable-client safeguards, an evaluation evidence gate with fairness reporting, and retained reasoning traces. All seventeen 0.6 Definition of Done items are met; see docs/ROADMAP.md.

### Added

- Material gateway responses and house-view communications are released only when a recorded claim was released for that audience. The denial cites `C1-UNKNOWN`.
- Retrieval and tool results admit fact-shaped values through `admit_fact`. Stale facts are refreshed, flagged, or removed according to the use case `stale_action` (default `SUPPRESS`).
- Gateway `MODEL_CALL` events and governed tool outputs record the in-force `standard_version`. A caller-supplied version is ignored, and a closed standard is not the one recorded.
- Govern working, relationship and institutional memory. Inferences become relationship records only after RM verification of a proposal. A Knowledge Lead approval issues a new effective-dated standard and deployment version. Outputs record `standard_version`.
- Evaluation evidence gate for tier 2 and higher agents. `kognita eval record` stores agent, system, or model results, and `kognita agent deploy` refuses activation until an agent-level or system-level result for that agent version and model version meets every use-case `evaluation_thresholds` value. `kognita eval report` computes recommendation, contact, and prioritization rates from origination evidence across bank-defined segments, including proxy attributes, and flags disparities above the threshold to the risk owner.
- House-view change propagation. `supersede_source` records `SOURCE_SUPERSEDED` and sets dependent open recommendations and claims to `validator_status` `STALE`, which blocks release. `affected_by_source` and `kognita evidence affected --source <id>` list affected clients, previous recommendations, previous communications and outstanding opportunities. `kognita source register`, `supersede` and `list` manage the register.

- Registered calculation services and fail-closed release checks. An authoritative figure must cite a registered service in `calculation_method`. Kognita performs no financial math.
- Verification gate for material claim release: a registered independent verifier is required at tier 2 and above, both models are pinned in evidence, and validator status limits RM and client audiences. Reconstruction checks retained verifier identities.
- Governed business definitions. Register a term with its authoritative definition reference, owner, version and effective date. A claim that uses a registered term must cite the current version in `definition_ref`, or release is denied. `kognita definition register` and `kognita definition list` maintain the register. `kognita evidence affected --definition <id>` lists claims, recommendations and communications produced under a previous version; `--from` and `--to` are optional with that filter.

- Approved-source registers, retained source lifecycle evidence and fail-closed grounding checks on RM and client claim releases.

- Typed, retained claim records with evidenced release checks, guarded fact relabeling, reconstruction and claims CLI inspection.

- Fact contracts, policy freshness thresholds, fail-closed refresh and suppression, explicit stale warnings, research lifecycle checks, and retained admission evidence.

- Govern learning export requests with explicit controls, distinct approval, persistent client and record exclusions, and retained decision evidence, available through `kognita export request` and `kognita export exclude`.

- Sensitive-category gates, pluggable detection and vulnerability signals requiring a recorded RM decision before treatment changes.

- Retained provider reasoning traces, reconstruction as the model's own account, required-trace risk review, and rejection of trace-based policy rules.

### Documentation

- README documents the 0.6 claims controls, including release order, gateway enforcement and `standard_version` recording, with examples checked against the library and CLI. The 0.6 checklist names the module and test for each item. No checklist item was unticked. Fairness reporting is not a monitored metric.

## [0.5.2] - 2026-10-20

### Documentation

- Documentation: README describes all 0.5 features; no code changes.

## [0.5.1] - 2026-10-20

### Breaking changes

- Agent identity requires `deployment_date` and `model` for S1-IDENTITY admission.
- Caller-supplied provider keys are refused; the gateway holds the upstream credential.
- Agent gateway responses are minimized to purpose-specific field allow-lists, and forwarding is limited to four inference endpoints.
- MCP HTTP write tools require reversibility with a named compensation tool.
- File, image and audio attachments are refused when their content cannot be inspected.
- Tier 2+ use cases cannot execute through the library path.
- Classifier input hashes include argument keys and nested content.

### Added

- Record deployment date and model with additive nullable identity columns; enforce owner-approved deployments, review expiry and changed-deployment checks through both HTTP ingresses.
- Add atomic daily transaction limits and resolved product allow-lists to blast-radius controls.
- Export `propose_document` and `apply_proposal_tool`; bind proposals and distinct-human approval to the exact diff before atomic application.
- Deliver containment and step-down alerts through recorder alerts and OpenTelemetry to the owner and Knowledge Lead; signal in-flight MCP cancellation.
- Exercise nine adversarial scenarios through gateway and MCP HTTP for every shipped pack, with attack-specific controls and evidence.

### Fixed

- Authenticate library workload credentials before tools or retrieval; revoke authority on run revocation and exclusive use-case retirement, and refresh cached authorization rows across sessions.
- Require a use-case register, enforce complete agent identity, and scan deployment manifests for provider credentials. Deny and flag caller provider keys without retaining secrets in evidence or continuations.
- Resolve primary and additional subjects consistently; deny conflicts and enforce tool argument-to-subject mappings against delegated scope.
- Resolve mapped client scope consistently for authority, client limits, anomaly monitoring, taint and evidence, including broker isolation and ingest checks.
- Bind MCP calls to valid runs, preserve workload and delegation taint across missing or rotated run IDs, and require bound runs for delegated sensitive inputs, retrieval and responses across ingress paths.
- Preserve retrieved external taint and enforce run isolation and purpose-specific field minimization on broker summaries, snippets, citations, graph data and resumed retrieval.
- Admit client-listed system triggers through gateway and MCP credentials and live polling; deny removed triggers, stopped runs, unlisted triggers and uncredentialed agent claims.
- Carry credentials and delegation IDs through framework adapters; preserve tool execution metadata, isolate concurrent callback bindings, and release approved re-invocation results and Hermes hooks correctly.
- Apply gateway live-run pause, override, restriction, recovery, tool isolation, external-authority, step-up and injection controls before forwarding; deny omitted approved instructions.
- Restrict gateway routes and bind the normalized inference path into authorization, approval and evidence.
- Screen and redact decoded gateway JSON keys and values, every message role and function arguments; refuse unsupported shapes, traversal-limit violations and redaction key collisions. Refuse opaque attachments and support Responses message-shaped input with equivalent controls.
- Screen every gateway response field, re-evaluate classification and confidence policies, enforce run ceilings, apply field allow-lists, and retain the exact restored and minimized delivery bytes with hashes and delivery status.
- Feed retained gateway and tool responses into risk review and withhold before-delivery holds; withhold responses crossing token or cost caps while retaining usage evidence. Persist served-model denials as delivered decisions and replay those restrictions.
- Persist exact-request, single-use approval continuations for gateway, tools and retrieval. Consume the exact current approval before execution; older grants cannot bypass a hold or authorize repeat execution. Release rejected or expired holds without changing approval hashes for volatile quota usage.
- Bind continuations to credential digests; recheck live credentials, delegation, sandbox constraints, resolved retrieval permissions, taint, lane, assurance and step-up controls on resume. Screen resumed responses and hold delivery when explicit human review lacks risk criteria.
- Require non-blank approval packet text and distinct named requester, marker and confirmer identities; escalate blank policy citations with CITATION-REQUIRED while preserving denials.
- Persist pending tool actions and compensations before execution. Keep uncertain or timed-out actions pending until observed completion or confirmed cancellation; reconcile late effects before recovery.
- Abort default MCP HTTP connections on kill switches and deadlines, distinguish socket abortion from confirmed cancellation, and require compensation for uncancellable mutations.
- Keep recovery paused and retryable while actions are in flight or compensation fails; mark recovery complete only after every compensation succeeds and skip already completed compensation steps.
- Detect truncated evidence exports and missing or unreadable head checkpoints. Reconstruct child delegations and assurance in replay, fail closed on missing authority evidence, and preserve successful gateway admission checks in replay.
- Serialize quota reservation, parent-to-child budget admission and anomaly counter creation/updates across workers, including atomic per-minute and daily limits.
- Enforce rolling 24-hour anomaly volume ceilings across UTC midnight; bind accepted step-up evidence to host-recorded hashes and deny elevated assurance without a persisted run floor. Cover inclusive/exclusive receipt-window boundaries.
- Complete the 0.5 definition-of-done checks and clarify the CI core import-leak description; stabilize in-flight HTTP cancellation verification under load.

### Migration from 0.5.0

- **Agent identity:** supply `deployment_date` and `model` at registration/deployment. Existing agent rows need both fields set and owner re-approval of the deployment; incomplete identities fail S1-IDENTITY.
- **Provider credentials:** remove caller `authorization`, `x-api-key`, `api-key` and `x-goog-api-key` provider headers. Run the gateway with `kognita serve --provider-key` or `KOGNITA_PROVIDER_KEY` instead.
- **Response fields:** configure purpose-specific field allow-lists and adapt consumers to the minimized gateway response; agent responses return only allow-listed fields. Approved system-trigger calls without an agent bypass agent field minimization.
- **Inference routes:** use only `/v1/chat/completions`, `/v1/completions`, `/v1/responses` or `/v1/embeddings`. Other routes are refused.
- **MCP HTTP writes:** tools declared as `draft`, `queue`, `send` or `execute` must declare `reversible: true` and a non-blank `compensation` tool name in the agent tool allow-list. That tool receives the original arguments to undo effects during recovery. Closing an HTTP connection is not confirmed backend cancellation; read tools do not require compensation.
- **Attachments:** remove file/image/audio content parts and provide supported text inputs; opaque attachments are refused before forwarding.
- **Execution mode:** route tier 2+ use cases through governed gateway/MCP ingress. Library execution is denied at call time, even if registration previously succeeded.
- **Library credentials:** named agents calling `broker.ask` or `run_governed` directly must pass a live workload credential in `envelope.context['_agent_credential']`; calls without one fail S2-CREDENTIAL even if no credential was ever issued.
- **Classifier evidence:** argument keys and nested content are now classified. Old and new evidence input hashes for the same call differ; do not compare them as identical classifier inputs.

### Known issues

- Append-only evidence triggers exist only on SQLite; other databases do not receive those trigger protections.
- `Policy.citation` defaults to an empty string at model level; `decide()` neutralizes empty citations through CITATION-REQUIRED escalation, preserving denials.
- Anomaly buckets use UTC calendar days, except the rolling 24-hour volume window.
- There is no circuit-breaker window-boundary regression test.
- Run budgets can overshoot by one call; usage known only after execution is accounted for before response release.

## [0.5.0] - 2026-10-19

0.5 "Agents, Authority and Fleets". This is an alpha release. Not every 0.5 definition-of-done item is met, and an independent four-way review found open defects. Both are listed below under "Known open items". Read them before you rely on 0.5 controls.

### Known open items

0.5 definition-of-done items still open (partial):

- **1. Full agent identity.** Some identity fields are still optional, and deployment date and model used are not recorded fields. Review-date expiry and changed-deployment denial are not yet shown end to end through both gateways.
- **4. Blast-radius limits.** There is no daily transaction counter and no allowed-products limit. Quota admission is not atomic, so concurrent calls can exceed a per-minute or daily limit.
- **14. Automatic containment.** The human alert is an evidence event only, with no delivery. An anomaly does not cancel a backend call that is already running.
- **17. Adversarial suite.** The suite runs through a test harness, not end to end through the gateway and MCP proxy with a shipped pack.
- **19. Automatic step-down.** The alert is an evidence event only. Step-down is demonstrated through snapshot loading, not through a gateway or MCP request.
- **20. Provider credential detection.** Only declared metadata is scanned. An undeclared provider credential held by an agent is not detected.
- **21. In-flight cancellation.** The default transport has no cancellation hook. A timed-out or killed call's result is withheld and evidenced, but the backend call keeps running.

Known open review findings (fixes are planned for 0.5.1):

- A run's taint and binding can be shed by omitting or rotating `run_id` on the MCP proxy.
- The agent-to-agent delegation budget check is not atomic.
- The framework adapters (hermes-agent, openai-agents, langgraph, pydantic-ai) cannot pass an agent credential or a delegation id, so registered-agent calls through them are denied.
- Gateway model calls do not apply live-run interventions (pause, override, restrict, recover), the tool isolation checks (public-content lane, external authority, step-up, injection), or a human-approval continuation.
- `broker.ask` skips run isolation and the field allow-list.
- An envelope whose `subjects` and `subject_id` disagree is authorized on one and executed on the other.
- Evidence export verification does not detect truncation, and `verify_chain` skips the head check when the head row is missing.
- After a human approval the envelope hash changes, so the grant is not found, and a rejected hold does not release its quota.
- Approved system triggers are always denied on the gateway and MCP proxy (a product decision is pending).
- Proposal-then-apply is not implemented, and the response review-queue screener is not called from any response path.
- Replay drops child delegations and the assurance level for 0.5 decisions.
- The first two-signature signer may be blank, and policy citations may be empty.
- Smaller items: `decide()` without a use-case register, anomaly day buckets and their concurrent update, workload credentials surviving retirement, token and cost caps applied one call late, approval packet text validation, and stale cached agent rows across sessions.

### Changed

- Add tool reversibility and compensation, stronger irreversible-action approval, bounded MCP execution and cancellation evidence, reverse recovery, adversarial conformance checks and a published threat model.

- Complete delegated-run isolation, inherited restrictions, bounded authority reads and historical lineage; verify fleet quotas, authenticated MCP agent messages and restrictive sandbox output with S6b regression tests.

- Add bounded agent delegation, reserved child budgets, live authority lineage checks, run isolation, external-agent taint, authority reconstruction CLI, and evidenced sandbox constraints for execution decisions.

- Add bounded per-agent behavioral baselines, automatic anomaly quarantine, credential revocation, tool admission stops, incident evidence, and owner alerts.

- Isolate external and client data across runs and approval continuations, reject conflicting agent duties, evidence injection alerts, and require transaction-bound step-up evidence for high-risk tool calls.

- Enforce per-agent blast-radius and rolling rate limits independently of run budgets, with bounded indexed usage reads and checks at approval release.
- Minimize tool results by purpose-specific field paths and evidence each projection; support event-bound delegation windows.


- Add task-bound delegated authority, dual human entitlement checks, approval thresholds, and evidenced capability grant lifecycle.

- Add per-agent hashed workload credentials with evidenced issue and revocation, gateway and MCP authentication, deployment mode validation, and provider-key review findings.


### Fixed

- Security: an MCP delegation scoped to one client no longer authorizes a tool call whose arguments (`client`, `client_id`, `clientId`, or a matching `allowed_data` dimension) name a different or conflicting client; `S3-DELEGATION` now fails closed on that mismatch.
- Provision the governed-agent scaffold with an approved behavior manifest and explicit read-only model-call permissions matching its gateway request.
- Stop the gateway from consuming run budget and forwarding to the upstream once `record()` flips an allowed decision to DENY (quota recheck, S6-VOLUME anomaly quarantine); the denial is now returned immediately instead of a 200 response.
- Treat a caller-supplied classification header as a floor instead of a bypass: the gateway and MCP proxy now always run the classifier, so the header can raise the effective label but can no longer suppress redaction or the egress ceiling.

### Added

- Agent identity manifests, additive SQLite migration, deployment approval and review expiry gates.
- Explicit tool verbs and autonomy requirements, use-case risk caps and mandatory L4 approval.
- Evidence-gated autonomy promotion, automatic drift step-down with owner and Knowledge Lead alerts, and `kognita agent deploy --manifest`.

## [0.4.1] - 2026-10-18

### Fixed

- The SQLite `evidence_head_strictly_forward` trigger uses a plain string in `RAISE`. An expression with `||` was a syntax error on SQLite before 3.47 (including the library linked into CPython on GitHub Actions), so `create_all` failed and every store open was refused.


## [0.4.0] - 2026-10-18

### Added

- Circuit breaker and revocation (roadmap 0.4 item 14). `kognita.breaker` and `kognita.revocation`. A registered threshold on a use case, model version, prompt version, or policy version inserts a `CIRCUIT_BREAKER` policy when the counted flags in its window reach it, escalates to the accountable owner, and records an incident. Nothing trips until a threshold is registered, and there is no built-in default. A count at or above that threshold trips it. The trip is an incident of impact 1. Flags are confirmed-problem review flags, recorded outcomes, recorded near misses, and denials that are not themselves a breaker, a revocation, or a kill switch. The breaker is applied on the next decision even when a pack's `engages` would skip it. Reset closes that policy and requires the accountable owner and a citation. `kognita evidence affected --model | --policy | --usecase --from --to` lists clients who received model output or released tool output in the window, with each interaction. A denial is not receipt. `kognita revoke` stops one of `--agent`, `--model`, `--provider`, `--tool`, `--source`, `--client`, `--usecase`, or `--action`. The agent dimension engages the existing kill switch. `set_kill_switch(False)` is refused, and cites the revocation, while that agent revocation is open. `--provider` can be limited to `--limit-usecase` and an exclusive `--below` classification. `kognita reinstate` closes a revocation when an accountable owner cites the rule. Reinstating a provider needs every accountable owner of every use case that lists it; one owner records `REINSTATE_PENDING` and leaves the revocation in force. A revoked dimension denies until that reinstatement. A high-materiality use case records a kill-switch drill (`kognita drill run`) naming who activated it, how long until the next decision was denied, and how the fallback was reached. `kognita drill due` sets the next date. A drill past its due date denies a pilot or live high-materiality use case, and one with no drill scheduled is already overdue when the decision is given the register. The interval after a completed drill is `DRILL_DAYS` (90). The gateway records `attributes["provider"]` on each decision.
- Starter packs and the private-banking pack (roadmap 0.4 item 5). The five templates are `role-based-access`, `geo-fencing`, `data-classification`, `time-gated-access`, and `two-signature-approval-chains`. `private-banking` adds booking center, RM location, client domicile, cross-border solicitation, research distribution, eligibility, suitability, mandate, concentration, relationship-manager principal equality, contact frequency, KYC and suitability-report human approval, and client communication. Each pack is policy files plus scenarios and passes `kognita policy validate --strict`. `PRINCIPAL_EQUALITY` requires the principal to equal one named attribute. `kognita packs list`, `show`, `load`, `update`, and `diff` look packs up by directory name. A user directory shadows a built-in pack of the same name, and `--overlay` merges policy files onto a pack; the same rule id is the user's. `kognita packs update` fetches from `https://github.com/mze3e/kognita` and installs only when a local `sha256:` pin or an `hmac:` signature matches. A bad pin, a bad signature, a missing pin, or a source that cannot be reached keeps the installed pack and appends `POLICY_CHANGE` with action `PACK_UPDATE_REFUSED`. A pack load appends `POLICY_CHANGE` with `source_hash` when stored rows change. `kognita serve --pack` loads that pack into the AI gateway. A pack does not skip a tripped `CIRCUIT_BREAKER` or an open revocation. Deciding does not fetch.
- Use-case register core (`kognita.usecases`). A decision given a register must name a registered use case, and a passing check cites that use case's accountable owner. This replaces the free-text purpose list for that call. The purpose list remains when no register is supplied. An agent cannot hold an owner role or an accountability seat. A tier 2 or higher use case with no Knowledge Lead is denied. Tier minimum controls are enforced at validation, activation, and decision. A tier 3 or 4 use case cannot be signed off or activated by one of its builders. Risk appetite and residual materiality are checked at registration and again at activation. A materiality rating the designated control function has not approved cannot be activated, and the control function cannot approve a use case it owns. A use case past its review date is denied, and activation after that date waits until the designated control function approves the materiality rating again. Tier floors and review periods are constants in `kognita.usecases`. A change of purpose or category clears activation. A pilot denies callers outside its user list and calls after its end date. Registry changes, including appetite changes, are `POLICY_CHANGE` evidence events. `kognita usecase list`, `show`, and `validate` read the register.
- Use-case register completion. An approved model is a model card (`provider/model@version`: intended use, known limitations, evaluation results, approver, approval date). A use case cannot name a model that has no card. A model call links the card id and content hash on its `MODEL_CALL` evidence. The gateway does not return a served model version that does not match an approved card. The stored decision is left as recorded, and a later `DENY` outcome event, linked to that decision and citing the model-card rule, records that the body was withheld. An unmediated entry records an assurance gap and a compensating control; a decision that cites it is a denial. A use case names the AI endpoints it uses on `ai_endpoints`. The gateway sets `x-kognita-unregistered-ai-endpoint` when the upstream is an endpoint no non-retired use case names. The flag does not change the decision. Appetite may set thresholds for AI incident count, AI incident impact, material use cases on one model provider, and material use cases breaching a registered primary-metric target. Material means residual materiality high or critical, or tier 3 or 4. A live use case with a primary metric and no measurement counts as a performance breach and is reported as unmeasured; a pilot does not. An incident that names no use case counts in every filtered report. `senior_management_report` lists material use cases and those measures, and, when written with evidence, records one `APPETITE_BREACH` per accountable owner of each breached measure. Retiring a use case engages the kill switch of every agent registered only to it, writes its retention period and erases content already past that period, and notifies the owners of use cases that depend on it. A later decision on a dependent is a denial while that dependency stays retired. A decision with no register still uses the purpose list. That check cites the agent's accountable owner, or the principal when the call names no agent. No owner fails closed.
- Policy language. `kognita policy load` parses a YAML policy file, type-checks it, and compiles it to policy rows. A plain load refuses an uncited rule. `kognita policy diff` prints a change as `## ADDED`, `## MODIFIED` and `## REMOVED` rules. `kognita policy validate --strict` fails on an uncited rule, a rule with no colocated scenario, a dangling reference, and an unresolved `[NEEDS CLARIFICATION: ...]` marker. An untested rule fails only that strict check and a change load. `kognita policy explain --envelope` reports which rules engage and the citation of each check. `kognita policy test` runs the scenarios beside the policy files. Loading a change file merges that delta into the current policy set, archives the change with the date, and compiles the result. A load that changes stored rows appends a `POLICY_CHANGE` evidence event recording the rule ids added, modified and removed, and the source file hash. `python -m kognita` starts the same command line as the `kognita` script.
- Structured document ingestion in `kognita.ingest`. `ingest` parses markdown, HTML or DOCX through Docling into one knowledge item per section. Each item stores a section locator (document reference, page, section path, a document-global character range, the parser's block span and bounding box) and the rule that classified that section. A nested section cannot be classified below its parent, and a preamble's classification is a floor for every later section. An explicit public marking does not lower a section below C1. Retrieval returns the passage that matched, and the retrieval evidence records the locator. The chunker is Kognita's. The `[docling]` extra pins `docling-slim[format-docx,format-html,format-markdown]==2.140.0`. It does not install `format-pdf`, Docling's chunking extra, or the `docling` metapackage. Core imports do not load Docling. PDF is refused until section headings can be read without torch.
- Framework adapters for Hermes Agent, the OpenAI Agents SDK, LangGraph and Pydantic AI. Each one is its own extra (`hermes-agent`, `openai-agents`, `langgraph`, `pydantic-ai`) and stays under 200 lines. Tool calls go through `run_governed` and model calls go through `Gateway.handle`, so a refusal cites the rule that decided it and does not call the tool or the provider. The core does not import any of the four frameworks; an import-linter contract says so. The adapters' tests run with no framework installed. A second test for each extra runs when that extra is installed. `hermes-agent` cannot be installed beside `openai`, `openai-agents`, `langgraph`, `pydantic-ai` or `docling`.
- Outcome metrics, near misses, and the review queue (roadmap 0.4 items 7, 13 and 15, for the measures that read the interaction record). `kognita.outcomes` computes cycle time, decision quality and reliability from interactions, runs and final decisions. Cycle time is mean seconds from open to the latest final decision, with RM effort reported beside it. Decision quality is the share of decided interactions with no edit, no rejection, no escalation and no outcome event. Reliability is the share of attached runs that finished with a policy allow or a final decision of allow, approve or modify, and without a denial, a failing budget check, a recorded exception, a recorded human recovery, or an open continuation. Each definition is version `METRIC_DEFINITION_VERSION`. A published snapshot is an `OUTCOME` event with action `METRIC`. `metric_trend` does not average two definition versions. A named primary metric with no measurement is a breach. `record_outcome` refuses a complaint, and every other outcome kind, unless the interaction has exactly one model-response hash, a model version and a final-decision approver. The link is that hash. Blocked actions and RM rejections are counted from decisions. Recording those near-miss kinds again is refused. Verifier blocks, unsafe drafts and unusual agent behavior are recorded. `define_risk_criteria` stores an effective-dated criteria version. `screen_interaction` and `screen_response` score a response and queue a high-risk interaction, or a low-risk one chosen by a deterministic sample of the use case's sampling rate. A missing criteria row, a missing classifier, or an omitted vulnerability answer is high risk. `coverage_report` gives, per use case and risk tier, the share of interactions with a model response that were screened, queued and reviewed, and the mean time to review. An empty denominator is unmeasured. `record_review_finding` records `confirmed problem` or `cleared` without rewriting the screen. A confirmed problem appends a `REVIEW` event with action `REVIEW_FLAG`. Crossing a registered circuit-breaker threshold inserts the prohibiting policy. The finding does not rewrite the screen. `review_blocks_delivery` returns a citation while a before-delivery review is still queued or a confirmed problem stands. `kognita usecase metrics` and `kognita usecase coverage` print the reports. Once an interaction exists for a use case, the appetite performance measure uses the computed primary metric. With no interaction it still uses the latest self-reported `PRIMARY_METRIC`. A pilot with no measurement stays out of that appetite count.
- Flight recorder (roadmap 0.4 item 7). `kognita recorder` reads runs, decisions, citations, alerts, and effectiveness rates from the evidence chain. `runs` filters by actor, tool, and outcome. `show` drills into one run. `export` writes that run as self-verifying JSON: the chain from the start, with the run marked, checked by the same verifier as the store. A run the chain does not name is refused. Alerts are budget exceeded, repeated denials from one actor (`REPEATED_DENIALS`), a chain break, and classifier confidence drift (`CONFIDENCE_DRIFT_MIN_SAMPLE`, `CONFIDENCE_DRIFT_DROP`, one series per classifier model and version). Effectiveness rates are RM acceptance, edit, rejection, and wrong-client targeting, per use case, definition version `EFFECTIVENESS_DEFINITION_VERSION`. A rate with no denominator is unmeasured. Injection attempts and entitlement blocks stay unmeasured until an evidence event records them. A decision export carries both signals as unmeasured in that case, and carries a count only when the event records the attempt or the block. OpenTelemetry is the `[otel]` extra (`opentelemetry-api`, `opentelemetry-sdk`, `opentelemetry-exporter-otlp-proto-http`). `kognita serve --otel` attaches it only when `OTEL_EXPORTER_OTLP_ENDPOINT` is set. The engine does not import it. An export failure is written to stderr, kept on `EvidenceWriter.telemetry_failures`, and, on the gateway, set on `x-kognita-telemetry-export`. The decision event is unchanged. A decision now names `run_id` once the run row exists, so the recorder can find it.
- Governed client communication (roadmap 0.4 item 12), live-run intervention, and complaints. A client send is a `CLIENT_COMMUNICATION` event. It carries a communication level and a content provenance label, and it links the channel, the recipient reference, the content hash, and the final decision. A send with no final decision is a denial. An unregistered channel is a denial. Personal WhatsApp, Telegram, and personal email cannot be registered. Content rules are `CONTENT_POLICY` and `AI_DISCLOSURE`. House view and above needs a research attribution. Investment discussion and above needs a cross-border rule and a use case whose tier can be read. Product recommendation and above needs a suitability pass, an RM approval, and investment-risk language. A transaction is sent only when the content is the approved text. Tier 3 and above, from investment discussion upward, does not accept a plain allow. Tier 4, from product recommendation upward, needs a confirmer. AI provenance needs a disclosure rule to have decided whether the client must be told. A public send is denied when a client is named, and when the run it names has touched client data: the run is on a client interaction, or evidence on the run is classification C2 or above. A run id that is not recorded is a denial. A transaction after modify stays a denial until the approved full text is retained separately from the diff. Do-not-contact still denies the send. `pause_run`, `override_run`, `restrict_run`, and `recover_run` act on a live run attached to an interaction and append an `INTERVENTION` event. They do not rewrite a stored decision. A paused, recovered, or revoked run is denied on the next governed call. A deny override denies the next call. An allow override is recorded and does not outrank a later policy denial. Restrict adds tools to a denylist and can only lower the classification ceiling. Recover records compensating actions registered for the run, latest first, and stops the run. A complaint is recorded by `record_complaint`, which delegates to `kognita.outcomes.record_outcome` with kind `client complaint`. That is the one `OUTCOME` event and the one complaint payload. A client send calls `review_blocks_delivery` before it is sent. A before-delivery review that is still queued, or a confirmed problem on that timing, is a denial. An after-delivery item does not hold the send. `reconstruct` answers "What was communicated to the client?" from client sends.
- Interaction record, origination, and RM review (roadmap 0.4 items 9 to 11). One `interaction_id` spans the journey; runs and correlation ids attach to it, and `reconstruct` reads that span. Origination records why a client or product was selected as structured facts with citations. A bare score is refused. "Do not contact" is an outcome with a closed set of reasons. While it stands for a client, a later recommendation, an RM approve or modify, and any tool call a `CONTACT_FREQUENCY` policy lists under `tools` are refused. Other tool calls are unaffected. `reverse_do_not_contact` lifts the bar only when an authorized human records a cited reversal. A `CONTACT_FREQUENCY` policy that a recommendation would cross is recorded as do-not-contact and cites that policy. RM review stores a hash of the recommendation as rendered, a structured diff, and a content provenance label. AI-generated content that an RM edits stays `AI then human-edited`. Approve and modify require a complete approval packet and a human boundary defined beforehand. A two-signature gate records `FINAL_DECISION` only after `confirm_review`. `FINAL_DECISION` is also recorded for an allow or a deny when `run_governed` or `ask` is given an `interaction_id`. Approvals faster than the boundary's threshold, or an approver at or above a 99.9 percent approval rate over at least `RUBBER_STAMP_MIN_DECISIONS` (10) RM reviews, are flagged on that decision to the accountable owner named on the use-case register. Client communication is answered when a client send is on the interaction. A journey with no send still marks that question "not recorded".

### Fixed

- Resume, evidence head and affected clients (cross-review round 3). A held call records the identity of the pack that decided it (name, class, version and rule types). When `continue_run` re-checks a policy that came into force during the hold, it uses that pack's rules, `engages` scope and freshly loaded subjects, so a prohibition scoped to an unrelated dataset is skipped and a pack's own rule type is evaluated rather than reported as unevaluable. A pack is found again once `run_governed` or `ask` has used it in the running process. When it cannot be found, no longer matches, or fails while loading subjects, every policy that came into force during the hold escalates with a `PACK_CONTEXT` check whose citation gives the reason, and the call is not released. A continuation written before this change records no pack and is treated the same way. The `evidence_head` checkpoint only moves strictly forward: after the last event is removed, an append that would reuse its sequence is refused, and a store created with the earlier trigger is upgraded by `create_all`. `kognita evidence affected` no longer lists a model response the gateway withheld after recording it. The evidence tamper hook is no longer part of the public API; it lives in the test helpers, and the governed-agent demo rewrites a payload directly.
- Use-case register, resume and circuit breaker (cross-review round 2). Execution paths (`run_governed`, `ask`, the MCP proxy and the AI gateway) always decide against the use-case register. An empty register denies with `USE_CASE_REGISTERED` and does not fall back to the purpose list. `decide` without a register still uses that list, as do replay and policy scenarios. A held call re-evaluates policies that were not in force at the checkpoint before it is released. A denial, an escalation, or a human-approval requirement this grant does not satisfy withholds the action. The stored decision is kept, and the `RESUMED` event lists the new checks. Circuit-breaker evaluation windows flags by when they were recorded, then loads the decisions those flags cite by correlation id, including a decision older than the window. `--purposes` and a pack's purpose list constrain the purpose header. They do not authorize the call.
- Ingestion, budgets, affected clients and the roadmap (cross-review round 1). A passage whose parsed text differs from the raw source only by decoded HTML entities (`&amp;` is `&`), Markdown backslash escapes, or folded whitespace is located in a decoded view of the source and mapped back to exact source offsets, so `Tom &amp; Jerry` in HTML or Markdown ingests with a correct character range. A passage the source does not contain is still refused. A gateway bound to a run refuses a `run_id` header that names another run (`403`, "run is not bound to this client") and does not call the provider. `kognita evidence affected` lists released output that has no interaction, such as a gateway or MCP call, under `unlinked` as "client unknown" instead of leaving it out; a `--usecase` query matches it on the decision's purpose. The roadmap status line says v0.3.0 is the latest release and 0.4 is implemented on main and unreleased, and a short section records that 0.1 and 0.2 are tracked only in the changelog.
- Identity, authority and revocation on every path (cross-review round 1). The AI gateway and the MCP proxy take the principal from the bound client configuration. A `principal` header that names anybody else is a denial (`AGENT_IDENTITY`) and is not forwarded. A `purpose` header may pick a purpose the deployment configured (`--purposes`, or the client's own purpose); any other purpose header is a denial. Once a store has registered any use case, the register governs `run_governed`, `ask`, the MCP proxy and the gateway, including when nothing is in force at that instant; a store that never registered one keeps the purpose list. A single-signature grant in `continue_run` or `grant` must name the approver, cannot use the unassigned queue placeholder, and cannot be the requester. A held call re-reads the agent registry and kill switch, the register, open revocations, overdue drills and circuit breakers before it is released; a gate that closed while it waited withholds the call, the stored decision is kept, and the `RESUMED` event lists the checks that withheld it. The gateway re-checks open revocations and circuit breakers against the provider, model and version the provider actually served, and withholds the body with a `DENY` outcome linked to the stored decision on a match. Retrieval excludes items whose document reference, source label or id is under an open `source` revocation before scoring, whether or not the request named it.
- Evidence integrity, replay and retention (cross-review round 1). On SQLite, `create_all` installs triggers that refuse an UPDATE or DELETE on evidence rows, and an `evidence_head` checkpoint that records the last sequence and hash on every insert, only moves strictly forward, and cannot be deleted. A store created earlier gains both, and the checkpoint is backfilled from its last event. `verify_chain` and `reconstruct` compare the chain's tail with the checkpoint, so events removed from the end are reported. Replay with an envelope uses each agent's kill-switch state as the chain recorded it at the decision, not the current registry, and raises `ReplayMismatch` when the replayed outcome or envelope hash differs from the recorded one. Retained content that several use cases store is held per use case: each store adds or extends that use case's reference, and retention erases the body only when every reference has passed its use case's period.
- A gateway decision loads the policy rows, revocations, kill-switch drill dues, use cases, model cards, and risk appetite that are in force at that instant. Closed history stays in the tables and is not read. Those windows are indexed. The register loaded for the decision is the one the model-card link and the unregistered-endpoint flag use, so the call does not read it again. Circuit-breaker evaluation reads evidence inside the widest open threshold window, on an index of `recorded_at`, and does not walk the whole chain. The predecessor read on the evidence chain was already the latest sequence. Overhead was flat in evidence rows (p95 about 10 ms at 0, 1,000, and 10,000 rows) and grew with closed history: 1,000 closed rows of policies, revocations, drill dues, and use cases pushed p95 to about 80 ms, and 10,000 closed use-case versions to about 430 ms. After the bound read, 10,000 closed rows of each of those tables stays near an empty store (p95 about 9 ms). The 50 ms and 25 ms caps are unchanged. A sample that misses them is measured once more, and a failure reports both samples. The filled-store test keeps 10,000 evidence rows and 2,000 closed rows of each of those tables under the same caps.
- `mark` and `confirm` are exported from `kognita`. `continue_run` confirms a two-signature approval that is already marked. The confirming party is the `confirmer` argument when it is passed, and `approver_name` when `confirmer` is omitted. A blank confirmer is a missing signature. The confirming party must differ from the marker and the requester. A missing or duplicate signature does not confirm the approval and does not resume the run. A true resolution while that approval is still pending does not grant it and does not resume the run. A single-signature hold is unchanged: `continue_run` still grants it.
- The wheel build no longer adds the built-in packs twice. They ship once, at `kognita/packs/data`, as part of the package.
### Removed

- The Graphiti + Kuzu graph engine: `kognita.graph`, the `[graph]` extra, and the `[anthropic]`, `[groq]` and `[gemini]` extras, which installed only Graphiti. The Streamlit graph demo under `examples/` is removed with it. Kognita holds policies, guidelines and governance records only (ADR 0008). Touching a removed name such as `kognita.Kognita` or `kognita.GraphEngine` raises an `AttributeError` that names ADR 0008; anyone who still needs the engine can pin `kognita[graph]==0.3.0`. `kognita doctor` no longer lists graph, Anthropic, Groq or Gemini packages. `graphiti_core` and `kuzu` stay on the core's forbidden-import list.

### Changed

- The gateway overhead benchmark no longer treats the slowest call as the gate. Five warm-up calls are dropped, then 100 calls are measured. The 95th percentile must stay under 50 ms and the mean under 25 ms. The maximum is printed. One stalled call on a shared runner is not the measure. The gateway path is unchanged.
- The `openai` extra no longer caps the SDK below version 2. The cap existed for Graphiti. Kognita does not import the SDK (the embedder adapter uses `urllib`); the extra is for agents that call the AI gateway with it. openai 3.28 was checked through `kognita serve`: the provider received the redacted prompt, the client received the restored values, and a call with no agent name was denied without reaching the provider.
- The README and the package description were brought up to date for 0.3.0. The roadmap status line now says v0.3.0 is shipped.
- `docs/control-frameworks.md` maps the MAS Guidelines on Artificial Intelligence Risk Management (7 October 2026) paragraph by paragraph, with timing against the MAS deadlines. "Covered" now means shipped in v0.3.0 or earlier.
- The roadmap adopts the twelve gaps that mapping found. 0.4's use-case register gains a designated control function, complexity as a sixth materiality axis, inherent and residual materiality, quantitative risk-appetite measures, a single-provider dependency count, shared inventory identifiers, unmediated AI entries, pilot status and complete retirement; 0.4 revocation gains `--provider` and kill-switch drills; 0.6 fairness reporting covers proxy attributes. No release dates changed.
- `docs/control-frameworks.md` maps the trust architecture in Satya Nadella's post of 10 October 2026 (authority kept outside the model, models treated as insider risks, and seven observability principles) principle by principle. The roadmap adopts its five gaps: non-bypassable enforcement and stopping actions in flight (0.5 items 15 and 16), verifier independence and reasoning traces (0.6 items 7 and 13), and a structured incident report (0.7). No release dates changed.

### Fixed

- `EgressPolicy` no longer treats localhost as trusted. A local destination skips redaction only when `trust_local=True`.

## [0.3.0] - 2026-10-06

### Added

- Gateway overhead on `kognita serve`. The benchmark times an allowed `POST /v1/chat/completions` through the gateway built by `kognita serve --provider openai-compatible --upstream https://api.openai.com`, with `--purpose COLLABORATION`, `--purposes COLLABORATION`, `--agent dossier-agent`, and principal `alice`. The prompt is `Email ana@example.org about the notes`. `_urllib_transport` forwards the call to a local stand-in that returns a fixed completion, so the provider is not called. Overhead for a call is its wall time minus time inside `PatternClassifier.classify` and `PatternClassifier.calibrated_confidence` (the prompt and the response) minus time inside the stand-in. The decision path is the one already on main. The test fails when a call's overhead is not under 50 ms. On Linux 6.12.94+ x86_64, 4 CPUs, Intel(R) Xeon(R) Processor, MemTotal 16398384 kB, a sample of 30 sequential calls, none dropped, measured a maximum overhead of 37.010 ms and a mean of 9.469 ms. Classifier inference on that run averaged 0.041 ms per call, and the stand-in averaged 0.001 ms per call.

- Gateway failure mode, per use case. A use case is the purpose string already recorded as `use_case`. The default is `FAIL_CLOSED`: if the evidence store cannot record the call, the gateway refuses it and does not call the provider. `DEGRADED` may proceed only for a local model and content below classification C2 (C2 is client-identifying), and writes the decision and the model evidence once the store accepts writes again. A call is never forwarded without a decision. `kognita serve --failure-mode` sets the mode for `--purpose`.

- Reconstruction report: `kognita evidence reconstruct <interaction_id>` answers the ten reconstruction-test questions from the evidence chain and the retention store. The same command writes JSON and a readable document. It checks the chain and every pinned hash while building the report; a mismatch is a finding and the rest of the report is still written. Questions that belong to origination, RM review capture, and governed client communication are present and marked "not recorded". The report does not re-run the classifier, the model, or a tool.

- Pinned evidence for replay. Every policy check records the hash of the policy row as evaluated, and replay fails if that row's content no longer matches. An in-place edit of an effective policy is refused; a change is a new effective-dated row via `supersede_policy`. `RETRIEVAL` records a content hash and embedding model for each returned item. `MODEL_CALL` records the provider, the model name and version reported by the provider, the prompt template version, and hashes of the prompt as sent and the response as received. `TOOL_CALL` and `EGRESS` record a hash of the tool response. Prompts, responses, and source snapshots live in a content-addressed retention store keyed by those hashes, with a retention period per use case. Erasure deletes the bytes and appends an `ERASURE` event; the chain keeps the hash and still verifies.

- Flagship demo: `kognita scaffold --template governed-agent` creates a small app and a SQLite policy and evidence store. `run_demo.py` runs four scenarios: an allowed read with evidence, a denial with citations and no retrieval, redaction of `ana@example.org` through the AI gateway into a local stand-in (evidence stores the manifest hash, not the prompt), and an edited evidence row that `kognita evidence verify` reports as a break.

- MCP proxy: `kognita serve --mcp --root-config <config>`. The config names the backend MCP servers, the policy pack, the evidence database, and the default actor context. Every MCP call becomes an envelope and is authorized with `run_governed()`. The backend is contacted only when that call is released: an allow, or a human approval that already has a live grant. A denial, an escalation, and an ungranted human approval return the outcome and the citations and do not call the backend. A released call returns the proxied result. `POLICY_DECISION` evidence stores a hash and size of the tool arguments, not the arguments. Free-text tool arguments are classified only when a typed classification is missing; the classifier does not decide. A call with no agent name is denied. An agent name is accepted only when the bound client configuration lists it. An approved system trigger is a system actor. If the evidence store cannot record the call, the proxy refuses it and does not forward.

- AI gateway: `kognita serve --provider openai-compatible --upstream <url>`. Agents point `base_url` at the local gateway. The proxy speaks the OpenAI-compatible wire format, decides before any byte is forwarded, redacts through the egress guard, restores redacted spans, and classifies the response. `MODEL_CALL` and `EGRESS` evidence record hashes and references, not content. Token totals and cost reported by the provider count against the Run budget. A call with no agent name is denied, and an agent name is accepted only when the bound client configuration lists it. An approved system trigger is admitted and is not treated as a human. If the evidence store cannot record the call, the gateway refuses it.

- Classifier-derived envelopes at the decision boundary. `ask` classifies the question, and `run_governed` classifies free-text arguments, using the pattern classifier already in core. Typed attributes stay authoritative. Identity, purpose and subject references are not taken from the text. The recorded model, version, label, calibrated confidence and input hash are what `decide()` replays, so replay does not run the classifier. Below a `CLASSIFIER_CONFIDENCE` policy threshold the outcome is ESCALATE, never ALLOW. A citation that acted on a classifier label names both the policy rule and that label.

- `Run` budgets on `run_governed` and `ask`: call count, wall clock, classification ceiling, and cost when the caller already knows it. Token spend is recorded when the call site supplies it. Exceeding a budget is a DENY that cites that budget, and the consumption is written to the evidence chain.
- Durable suspend and resume for `HUMAN_APPROVAL`. A hold checkpoints at the policy decision and stores a content-hash continuation; `continue_run(run_id, approvals_resolved={approval_id: True/False})` resumes it. Evidence records the decision requested, then approved or rejected, then resumed.

### Fixed

- The 0.3 rollup "All Tier 0 defects closed" is ticked. Each box under "Tier 0 Defect Closure" was already ticked, and each claim still matches this commit. `HUMAN_APPROVAL` withholds the tool and the retrieval until a live grant. `continue_run` closes the approval loop. An empty or missing zone list is not visible. `SqliteVecIndex.search` returns the candidate stored with the embedding. Classifiers run at the decision boundary, and a typed classification still wins. `DomainPack.engages` is on the protocol. Evidence references are foreign keys. A missing or empty purpose list fails closed. Through the AI gateway and the MCP proxy, a call with no agent name is a denial, a registered agent and an approved system trigger are not, and an agent name outside the bound client configuration is a denial. The decision path was not changed.

- The conformance kit already passes. `TestDemoPackConformance` runs every `ConformanceCase` against the demo fixture pack in the normal test suite: fail-closed outcome precedence, a pure and deterministic `decide`, a citation on every check, a denial that names its basis, an unregistered agent denied, recorded decisions and refusals, an intact evidence chain, and a human approval bound to the envelope hash. None of those cases is skipped or expected-fail. The decision path was not changed.

- Text that relabels itself cannot widen permission. A classification written into the text, including every value from `C0` to `C3`, is not applied as a typed classification. The pattern classifier's hint may raise a classification and may not lower it, and `decide` on that label is not more permissive than the unhinted label under the same policy. A typed classification still replaces the label, including a lower one. The decision path was not changed.

- `DomainPack.engages` is already on the protocol, and the gap note that it is missing is stale. `run_governed`, `ask`, and the test harness pass the pack's `engages` into `decide`. A policy the pack does not engage is skipped. A policy it engages is evaluated. A pack that omits the method fails `isinstance(pack, DomainPack)`. The call sites still use `getattr`, so a pack that never meets that check still evaluates every effective policy. The decision path was not changed.

- Entitlement filtering already fails closed, and the gap note that describes an empty `zones` list as visible in every zone is stale. A missing or empty zone list is not visible in any zone. A caller with no zone does not match a listed zone. A classification or ceiling the filter cannot evaluate does not return the item. A zone the item lists, at or below the ceiling, is still returned, including the ceiling `retrieve` already grants when none is passed. The decision path is unchanged.

- Evidence payload references are foreign keys, enforced on the SQLite connection `make_engine` opens. `approval_id`, `policy_id`, `successor_id`, `run_id`, and `continuation_hash` are columns on `evidence_events`. Each `checks[].policy_id` is a row in `evidence_checks`, and each `items[].id` / `returned_ids` entry is a row in `evidence_items`. A dangling id is rejected. `runs.continuation_hash` references `continuations`. Content hashes stay in the payload: erasure deletes the bytes and the chain keeps the hash. `approvals.decision_id` and `entity_edges.from_entity_id` / `to_entity_id` already enforced; they are unchanged.

- `index_item` and `reindex` maintain `knowledge_vec` when given a `SqliteVecIndex`. Replacing an embedding deletes that item's previous vec row before the new one is inserted. `search` only reads. A hit is the candidate whose id was stored on the row, so two items that share embedding bytes stay distinct, and the vec `rowid` is not `item.id`. The score is `1 - distance`. A KNN with no rows, or only neighbours outside the candidate set, returns `[]`. `retrieve` still ranks that empty vector result lexically.

- The purpose check fails closed when the purpose list is missing or empty. A configured list still allows a listed purpose and denies an unlisted one. `kognita serve` takes a repeatable `--purposes` allowlist for the AI gateway, separate from `--purpose`. The MCP root config takes a `purposes` list, separate from `actor.purpose`. With neither list set, those processes deny the call.

- Degraded mode, while the evidence store is down, no longer lets a classification header keep a call below C2. The header is a floor. The classifier runs on the JSON values that would be forwarded after parsing, so client-identifying content outside the extracted prompt, including the OpenAI `user` field, is refused and the provider is not called. A unicode escape of that content cannot stay below C2.

- `HUMAN_APPROVAL` no longer retrieves or returns data from `ask`. A held tool call or retrieval runs only after the approval is actually granted; a denied approval does not execute.

## [0.2.0] - 2026-09-04

### Added

- **Decision engine core**: `decide()` function that determines whether an AI request is permitted before any data is retrieved
- `Envelope` dataclass for structured access requests (principal, purpose, tool, subject, etc.)
- Policy-based access control with multi-regime support (HK SFC, DIFC DFSA, etc.)
- Evidence recording: every decision is logged with its basis (which policy/regime allowed or denied it)
- `EvidenceWriter` and `EvidenceReader` for decision auditability
- Two-signature approvals (ADR 0006): separation of duties for high-risk actions
- Proposal-then-apply pattern (ADR 0007): propose changes, verify, then execute atomically
- Identity and authority model (ADR 0005) with role-based access control
- Tool arguments channel (ADR 0004): structured, hashable arguments for reproducibility
- Governance module with rule sets, regimes, and policy evaluation
- Retrieval integration: controlled access to knowledge graphs (optional `[graph]` extra)
- SoR (System of Record) mirror architecture for safe separation of concerns
- Import layering contracts via `import-linter` to prevent architectural drift
- CLI with `kognita` command and subcommands
- Comprehensive test suite (75+ tests) with governance conformance validation

### Changed

- Refactored from PDF→graph library to decision engine for AI governance
- Core now depends only on pydantic, sqlmodel, numpy, python-dotenv
- Graph, embeddings, and LLM features moved to optional extras: `[graph]`, `[vec]`, `[openai]`, etc.

## [0.1.0] - 2026-04-19

### Added

- Initial release of Kognita as a PDF→knowledge graph library
- Graphiti-based entity and relationship extraction
- KuzuDB embedded graph persistence
- Multi-provider LLM support (Anthropic, OpenAI, Groq, Gemini, Ollama)
- Streamlit demo application

[Unreleased]: https://github.com/mze3e/kognita/compare/v0.10.0...HEAD
[0.10.0]: https://github.com/mze3e/kognita/compare/v0.9.0...v0.10.0
[0.9.0]: https://github.com/mze3e/kognita/compare/v0.8.0...v0.9.0
[0.8.0]: https://github.com/mze3e/kognita/compare/v0.7.0...v0.8.0
[0.7.0]: https://github.com/mze3e/kognita/compare/v0.6.1...v0.7.0
[0.6.1]: https://github.com/mze3e/kognita/compare/v0.6.0...v0.6.1
[0.6.0]: https://github.com/mze3e/kognita/compare/v0.5.2...v0.6.0
[0.5.2]: https://github.com/mze3e/kognita/compare/v0.5.1...v0.5.2
[0.5.1]: https://github.com/mze3e/kognita/compare/v0.5.0...v0.5.1
[0.5.0]: https://github.com/mze3e/kognita/compare/v0.4.1...v0.5.0
[0.4.0]: https://github.com/mze3e/kognita/compare/v0.3.0...v0.4.0
[0.3.0]: https://github.com/mze3e/kognita/compare/v0.2.0...v0.3.0
[0.2.0]: https://github.com/mze3e/kognita/compare/v0.1.0...v0.2.0
[0.1.0]: https://github.com/mze3e/kognita/releases/tag/v0.1.0
