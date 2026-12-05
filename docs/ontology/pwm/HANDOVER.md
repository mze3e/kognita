# PWM 0.10 handover after #173 and site publication

Updated 5 December 2026. This replaces the handover written on 19 November 2026 in the Claude session on `claude/dreamy-bohr-5shfkg`.

## Done

- **PWM CI:** Kognita [#173](https://github.com/mze3e/kognita/pull/173) merged on 22 November 2026 at main tip `ec77dc0`. The PWM job in `.github/workflows/ci.yml` pins ROBOT 1.9.11 with a SHA256 check, FIBO commit `33a92cd34285d532c158da97bb42add089f135d3`, and DPV 2.3 commit `cbcd21567808812677eeb3bb0f05b2ff2c2211a5`. It runs `tools/check.py` and `python3 tools/reason_check.py pwm.ttl` (OWL 2 DL profile and HermiT: consistency, no inferred equivalent named classes, no unsatisfiable named classes). It regenerates the register export with `tools/register_roundtrip.py context` and `make`, failing on a diff. It also makes and checks a fresh evidence export with `tools/roundtrip.py`, restoring the committed sample, and runs `python3 -m pytest -q tests`. CI on main at `ec77dc0` succeeded.
- **PWM 0.10 publication:** Site #92 published the [live page](https://ahmedmuzammil.com/ontology/pwm) on 22 November 2026. The [version IRI](https://ahmedmuzammil.com/ontology/pwm/0.10) and [shapes](https://ahmedmuzammil.com/ontology/pwm/0.10/pwm-shapes.ttl) resolve. Site #93 made the homepage and Building read Draft 0.10 from `PWM_DRAFT_VERSION` and fixed the OMG Commons module RDF and FCA FG21/1 British-path external links.
- **Kognita 0.9.0 release:** Tag `v0.9.0`, the GitHub release dated 19 November 2026, PyPI package `kognita` 0.9.0, and npm package `@kognita/verify` 0.9.0 are published. The former claim that PR 172 was not tagged or published is obsolete.
- **Full suites:** CI on main at `ec77dc0` succeeded after the 0.9.0 bump. The main test job runs `uv run pytest -v` with the dev, vec, signing and postgres extras and a built TypeScript verifier. Separate jobs cover Postgres isolation and verify-ts fixtures. The PWM job runs its full test suite as noted above.

## Open

- **Citation verification:** 24 of 47 references remain cited at instrument level, marked with a dagger in `SPEC.md`. Verify official texts and record paragraph locators. Priorities remain MiFID II and the Delegated Regulation, PRIIPs, FCA COBS and FG21/1, the EU AI Act, FATF, MAS Fair Dealing and AIRG, HK professional investor rules, and OECD CRS. Module 13 and `src/93-airg-citations.ttl` citations remain instrument-level.
- **FIBO alignment:** Alignment of module 13 operations terms for orders, executions, allocations, corporate actions, income and lending was not attempted. Verify matching FIBO Release IRIs before adding alignments.
- **Distribution strategy:** PWM 0.10 has only the string `pwm:distributionStrategyReference` on `ProductApproval`. `ROADMAP.md` still asks for a ready-made model beyond a reference.
- **Jurisdiction profiles:** `profiles/jurisdictions/` carries investor categories only. Disclosure triggers and cross-border rules were deliberately left out; a compliance reviewer should say what belongs there.
- **AIRG mapping:** `AIRG_MAP.md` is only as complete as the MAS table in `docs/control-frameworks.md`, and its citations are instrument-level.
- **Live register for the inventory profile:** `tools/register_roundtrip.py` covers use cases, agents and approved sources, and CI regenerates that export. It cannot record inventory fields Kognita does not store, including documentation and approved components. #173 explicitly did not claim the AI inventory profile for a live Kognita register.
- **PWM 0.8 publication:** PWM 0.10 names `https://ahmedmuzammil.com/ontology/pwm/0.8` as `owl:priorVersion`, but `/ontology/pwm/0.8/` is unpublished. Versions 0.1 through 0.5 and 0.10 are published. Keep this open until a separate site PR merges.
- **1.0-rc reviews:** Practitioner, ontology-engineer and second-implementation reviews remain open; see `ROADMAP.md`.

## Breaking changes to communicate

Kognita 0.9.0 renamed identifiers and values to US English (see the `[0.9.0]` and Changed entries in `/CHANGELOG.md`). Existing deployments must re-register delegations and tool lists that use the verb `analyse`, refresh attestations whose digests cover `memory_behaviour`, and update policy overlays that name `booking_centre`. PWM 0.10 removed the 0.8 deprecated aliases and changed `nextReviewDate`, `retentionUntil` and `freshnessThreshold` (replaced by `freshnessThresholdSeconds`).

## Working notes

- The two tests in `tests/test_gateway_overhead.py` can fail in a constrained cloud sandbox. They are not skipped in GitHub CI, and the passing main run at `ec77dc0` includes them. A local sandbox may also skip tests needing Postgres 16, the TypeScript verifier or optional extras; CI covers those paths.
- `tools/gen_module12.py` and `tools/gen_module13.py` generate parts of the ontology, shapes, examples and negative fixtures. Edit the generators, then run the sequence in the README rather than editing generated blocks.
- The shape-count assertions in `docs/ontology/pwm/tests/test_review_regressions.py` are literals; update them when shapes or fixtures change. The build prints the numbers.
