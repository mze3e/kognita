"""Build the Private Wealth Management Ontology artifacts.

    python3 tools/build.py [--site PATH]

1. Concatenates src/*.ttl into pwm.ttl.
2. Writes pwm.owl, a deterministic RDF/XML serialization of pwm.ttl.
3. Copies src/shapes/pwm-shapes.ttl and regenerates code-list shapes.
4. Writes SPEC.md, the human-readable specification.
5. With --site, writes the TypeScript data module the website page renders.

Run from the ontology folder (docs/ontology/pwm).
"""
import argparse
import json
import re
from pathlib import Path

from rdflib import BNode, Graph, Literal, Namespace, URIRef
from rdflib.collection import Collection
from rdflib.namespace import DCTERMS, OWL, RDF, RDFS, SKOS

VERSION = "0.10"
PWM = "https://ahmedmuzammil.com/ontology/pwm#"
SH = Namespace("http://www.w3.org/ns/shacl#")
P = lambda x: URIRef(PWM + x)
SITE = "https://ahmedmuzammil.com/ontology/pwm"

SOURCES = [
    ("https://spec.edmcouncil.org/fibo/ontology/", "FIBO"),
    ("https://www.omg.org/spec/Commons/", "OMG Commons"),
    ("http://www.w3.org/ns/prov#", "PROV-O"),
    ("https://w3id.org/dpv/ai#", "DPV-AI"),
    ("https://w3id.org/dpv#", "DPV"),
    ("http://purl.org/dc/terms/", "DCMI"),
    ("http://www.w3.org/2001/XMLSchema#", "XSD"),
    ("http://www.w3.org/2004/02/skos/core#", "SKOS"),
]
MARK_ORDER = ["ONT", "ISO", "REG", "KOG", "AM", "NEW"]

STATUS = (
    "Draft for comment. Version 0.10 completes the catch-up with Kognita 0.8 and finishes the business scope and the supervisory-readiness artifacts "
    "the roadmap set for 0.9 and 0.10: costs and charges, product governance, client circumstances, operations and lifecycle, performance provenance, "
    "an AI inventory profile, reconstruction queries, a Kognita mapping table, a JSON-LD round trip, jurisdiction profiles and a code-list profile. "
    "Citations are not all verified yet: see the dagger count below. Terms, code lists and rules may change "
    "before 1.0, and every change is recorded in the change log. It is not legal advice: the "
    "regulatory citations show where a term comes from, not how a rule applies to a given firm."
)
SCOPE_IN = [
    "Parties, roles and the client relationship, including trusts, foundations and other legal arrangements",
    "Due diligence, risk rating, source of wealth and funds, screening and tax residency",
    "Investor classification, risk profile, knowledge and experience, sustainability preferences, suitability and appropriateness",
    "Mandates, investment restrictions and fees",
    "Accounts, portfolios, holdings and valuations",
    "The product shelf, product risk, target market, cross-border rules, offering documents and the house view",
    "The client journey: origination, recommendation, final decision and client communication",
    "AI governance: the use-case inventory, risk materiality, accountability, agents, tools, delegated authority and autonomy",
    "Trust and resilience: signed and anchored evidence, key management, the model-provider register, failover, the dependency map, drills, retention by record class and incident reports",
    "Runtime assurance: agent manifests, external-agent assertions, deployment attestations, update approvals, component approvals, production outcomes and supervisory conformance reports",
    "Business operations: costs and charges, product governance, client circumstances, orders, executions and allocations with best-execution evidence, corporate actions and income, CRS and FATCA reporting records, lending facilities and performance figures as provenance",
    "Information governance, facts and claims, policy decisions and hash-chained evidence",
]
SCOPE_OUT = [
    "Calculation of costs, performance, tax or limits: PWM records the figure and its provenance, never the method",
    "Any institution's thresholds, scales, product shelf or internal names: these belong in an extension",
]
PRINCIPLES = [
    ("Reuse before inventing",
     "Business terms specialize or map to FIBO first (Release before Provisional), then OMG Commons, W3C PROV-O and DPV. A term is defined here only when none fits, and it is marked NEW."),
    ("Declare, don't import",
     "External terms are declared with their label, source and FIBO maturity instead of importing whole ontologies, so the file loads on its own. Specialization uses rdfs:subClassOf; looser alignment uses SKOS exact, close and related matches."),
    ("Every term cites its grounds",
     "Each class, property and code list carries at least one citation with a locator: an article, paragraph, roadmap item or slide. The reference register records how each source was checked."),
    ("Logic in OWL, codes in SKOS, rules in SHACL",
     "The ontology uses light OWL axioms that an extension can build on. Every datatype is in the OWL 2 datatype map: 0.10 migrated nextReviewDate and retentionUntil to xsd:dateTime and replaced freshnessThreshold (xsd:duration) with freshnessThresholdSeconds. Code lists are SKOS concept schemes. Data rules are SHACL shapes kept in a separate file."),
    ("Context speed and classification",
     "Each class states how fast its facts change and the data classification it carries by default. Fast facts, such as positions and prices, are looked up live and are never cached or embedded for AI."),
    ("Accountability stays with people",
     "Accountability roles are played by named people. A shape rejects any record that names an AI agent in one."),
    ("US English",
     "PWM-defined names, labels and prose use US English spelling, for example authorized, behavior, center and specialize. Names reused from OMG Commons or FIBO keep the spelling of their source. Kognita uses US spelling in its identifiers and values too, so PWM notations equal the Kognita values. A renamed term stays declared as a deprecated alias for one version."),
    ("Shared properties omit a domain",
     "A property that several classes use, such as classification, approvedBy or citesSource, declares no rdfs:domain, so using it never infers a class. SHACL says where each class requires it. Its range is stated, as a class, a union or prov:Entity for any record."),
    ("Generic core, firm extension",
     "No institution's data, thresholds or names appear here. A firm adds them in its own ontology that imports PWM."),
]
CHANGELOG = [('0.10', '2026-11-19', 'Built the roadmap releases 0.9 (business scope) and 0.10 (supervisory readiness and binding to Kognita) as one release. New module 13: costs and charges (CostDisclosure, CostItem, InducementDisclosure), product governance (ProductApproval, TargetMarketReview, negative target market), client circumstances (ComplaintOutcome, SuitabilityReview, structured vulnerability drivers), operations (Order, Execution, Allocation, BestExecutionRecord, CorporateAction, IncomeReceipt, TaxReportingRecord for CRS and FATCA, LendingFacility with LombardFacility as one kind) and PerformanceFigure, which records provenance and never computes. Module 12 additions: EvaluationGate with an activation check, the eight hostile-agent drill scenarios as codes, inventory attributes hasDocumentation and hasComponent. Artifacts: an AI inventory profile (MAS AIRG 4.7 and footnote 25), the ten reconstruction questions as SPARQL queries plus an inventory report and a superseded-source query, a mapping table from all 114 Kognita vocabulary values and 25 policy-pack policies to PWM IRIs, a JSON-LD context and a round trip that reads a signed Kognita evidence export as PWM RDF and checks the chain and the shapes, five jurisdiction profiles (SG, HK, CH, EU, UK) as data, a worked code-list profile, and an AIRG paragraph map that maps every paragraph row in the MAS table of the control frameworks to PWM terms or to boundary. Datatype migration: nextReviewDate and retentionUntil are xsd:dateTime and freshnessThreshold is replaced by freshnessThresholdSeconds, so every datatype is in the OWL 2 datatype map; a review time is now an instant, and a date-only value from earlier versions reads as the end of that day. The 0.8 deprecated aliases are removed. Not done at release: verification of the 24 instrument-level citations (each is marked in SPEC), FIBO alignment for the new operations terms, the OWL DL profile and HermiT runs (need ROBOT), and a JSON-LD context for register exports (evidence exports only). On 22 November 2026, kognita #173 pinned ROBOT 1.9.11 in the PWM CI job and ran the OWL 2 DL profile, HermiT, tools/check.py, a fresh evidence-export check, and a deterministic register-export round trip (use cases, agents and approved sources, with context/pwm-register.jsonld). Still open after that: citation verification, FIBO alignment of the operations terms, and the AI inventory profile for a live Kognita register (Kognita does not yet store documentation and approved components). On 6 December 2026, the PWM build started writing a deterministic RDF/XML serialization (`pwm.owl`) from `pwm.ttl`, checked for graph isomorphism. SHACL shapes stay in Turtle only.'), ('0.8', '2026-11-18', 'Brought PWM level with Kognita software 0.8, built as one release that covers milestones 0.6 to 0.8: milestone 0.7 trust and resilience (signing keys, rotation and revocation, anchors, recovery bundles, external reviews, the model-provider register, failover, model-change detection, the dependency map, concentration measures, failure drills, retention by record class, incident reports), milestone 0.8 runtime assurance (assurance policy, agent manifest, external-agent assertions, deployment attestations, update approvals, approved components and advisories, technology transfer classification, production outcomes, supervisory conformance reports) and the milestone 0.6 records the 0.5 review found missing (verifier independence, evaluation evidence, fairness reports, reasoning traces, claim envelope fields, memory governance, learning exports and exclusions, sensitive attribute inferences). New module 12. Every Kognita vocabulary enum now has a PWM code list whose notations equal the enum values, checked by tests/test_kognita_vocabulary.py: 15 missing evidence event types and the ActorType, ApprovalStatus, EgressDecision and CheckResult lists added, and every one of the 320 concepts has a notation. Renamed to US English with deprecated aliases kept for one version: AuthorisedSignatory, BehaviourAnomaly, BehaviourBaseline, BookingCentre, bookingCentreCode, CommContextualisedInsight, InternationalOrganisationPEP, UnusualAgentBehaviour and VerbAnalyse; PossibleProviderCapability renamed PossibleBankCapability to match Kognita. Ranges added to ten properties that had none. Reasoning axioms added: disjoint mandate types and disjoint agent, model, use case, system and provider, AI agent disjoint from person, and 14 functional properties. Every class and property now has example data or a documented exception, enforced by tests/test_example_coverage.py. Kognita itself moved to US spelling for its identifiers, values and modules, so the verb, drill, reason-code and attribute notations changed with it (analyze, license, unauthorized-network, C1-LABELED, booking_center). Source pinned to Kognita 0.9.0.'), ('0.5', '2026-11-04', 'Merged the 0.4 live authority observations and evidence-chain build check. Corrected delegation rank direction, typed review expiry, resolved held approvals before allowed actions, explicit field scope and PROV prefixes; refined constraint messages. Aligned to roadmap milestone 0.5: workload identity, explicit scoped and expiring human authority, autonomy evidence and step-down, blast-radius caps, content trust, instruction assurance, anomaly records, narrowing delegation chains, capability grants, fleets, sandbox output, reversibility, adversarial tests, enforcement attestations and stopping in-flight calls. Existing governance terms are reused. Configuration/grants are SlowContext; execution evidence and sandbox decision output are MediumContext. AuthorityLiveStatus uses FastContext for delegation revocation and kill-switch state; firm limits and promotion gates require dated approval by a risk committee, data governance committee or chief risk officer. Authority checks bind completed approval to the governing policy, use case and run, compare call classification by rank, cover every tool verb and require live entitlement scope coverage. Review fixes reject duplicate credential references on distinct workload identities, apply maximum autonomy as fallback for irreversible approval, and clarify that grant checks apply only when a call relies on a grant. Review of 4 Nov 2026: removed the duplicate liveStatusSubject, liveStatusValue and observedAt fields, keeping the canonical statusOf, revoked or engaged, asOf and observedBy; a delegation\'s permitted data class is now a checked ceiling (DelegationCeilingShape); an agent\'s effective autonomy cannot exceed its maximum (AgentAutonomyShape).'), ('0.4', '2026-11-03', 'Context review: durable execution evidence, snapshots and checkpoints use MediumContext; DelegatedAuthority and KillSwitch use SlowContext; FastContext is reserved for live financial state. Aligned to roadmap milestone 0.4: structured ingestion provenance, versioned declarative policy and scenarios, policy packs, recorder replay, RM edit hashes, review queues and coverage, scoped breaker incidents, affected-client results and outcome classifications. Existing lifecycle and register terms are reused; removed graph item 2 adds nothing.'), ('0.3', '2026-11-03', "Aligned to roadmap milestone 0.3: run budgets, durable approval continuation, gateway model and MCP calls, classifier evidence, pinned checks and retention, reconstruction coverage, failure mode and authenticated client identity bindings. Review fixes: ProxyCall uses the pre-drafting PolicyDecisionModelAllow for its portfolio read, preserving the evidence chain. retentionDuration uses xsd:nonNegativeInteger in whole days; legacy date and duration ranges remain unchanged with an explicit datatype-map limitation and migration open item. RetentionPolicy uses SlowContext/C1; AuthenticatedClientConfiguration and SystemTrigger use SlowContext/C2. Governed calls require a held decision in the same run with an ApprovalRequest at a checkpoint in the call's run resolved as ApprovalApproved; pending, denied, missing-request and cross-run cases, including decisions naming two runs with approval only in the other run, violate GovernedCallShape (KOG roadmap 0.3 item 2; MAS AIRG 5.9)."), ('0.2', '2026-11-03', 'Reverified FIBO grounding and maturity; added EU sustainability preferences, code list, two written rules and fixtures; versioned shapes IRI; clarified software release 0.7.0 provenance and repaired the control framework link.'), ('0.1', '2026-11-02', 'First public draft: 10 modules, reference register, SHACL shapes, example data and negative tests.')]

EXTENSION_TTL = """@prefix owl:  <http://www.w3.org/2002/07/owl#> .
@prefix rdfs: <http://www.w3.org/2000/01/rdf-schema#> .
@prefix skos: <http://www.w3.org/2004/02/skos/core#> .
@prefix sh:   <http://www.w3.org/ns/shacl#> .
@prefix pwm:  <https://ahmedmuzammil.com/ontology/pwm#> .
@prefix pwmsh: <https://ahmedmuzammil.com/ontology/pwm/shapes#> .
@prefix firm: <https://example.org/firm/ontology#> .

<https://example.org/firm/ontology> a owl:Ontology ;
    owl:imports <https://ahmedmuzammil.com/ontology/pwm/{VERSION}> .

# The firm's own risk scale, in place of the illustrative one
firm:RiskScale a skos:ConceptScheme ; skos:prefLabel "Firm risk scale"@en .
firm:R1 a skos:Concept ; skos:inScheme firm:RiskScale ; skos:notation "R1" ;
    skos:prefLabel "capital preservation"@en .

# Additional bindings do not remove the defaults; see the separate shapes below
pwm:riskProfileLevel pwm:valuesFrom firm:RiskScale .
pwm:productRiskLevel pwm:valuesFrom firm:RiskScale .
pwm:targetRiskProfile pwm:valuesFrom firm:RiskScale .

# A firm product type specializing a PWM class
firm:StructuredNote a owl:Class ;
    rdfs:subClassOf pwm:Product ;
    rdfs:label "structured note"@en ."""


EXTENSION_SHAPES_TTL = """@prefix sh: <http://www.w3.org/ns/shacl#> .
@prefix pwm: <https://ahmedmuzammil.com/ontology/pwm#> .
@prefix pwmsh: <https://ahmedmuzammil.com/ontology/pwm/shapes#> .
@prefix firm: <https://example.org/firm/ontology#> .
pwmsh:CodeList_riskProfileLevel sh:deactivated true .
pwmsh:CodeList_productRiskLevel sh:deactivated true .
pwmsh:CodeList_targetRiskProfile sh:deactivated true .
firm:RiskCodes a sh:NodeShape ;
    sh:targetSubjectsOf pwm:riskProfileLevel, pwm:productRiskLevel, pwm:targetRiskProfile ;
    sh:property [ sh:path pwm:riskProfileLevel ; sh:in ( firm:R1 ) ],
                [ sh:path pwm:productRiskLevel ; sh:in ( firm:R1 ) ],
                [ sh:path pwm:targetRiskProfile ; sh:in ( firm:R1 ) ] ."""


EXTENSION_TTL = EXTENSION_TTL.replace("{VERSION}", VERSION)

def lit(g, s, p):
    vals = list(g.objects(s, p))
    for v in vals:
        if isinstance(v, Literal) and v.language == "en":
            return str(v)
    return str(vals[0]) if vals else None


def lits(g, s, p):
    return sorted(str(v) for v in g.objects(s, p))


def local(iri):
    s = str(iri)
    return re.split(r"[#/]", s)[-1]


def humanise(name):
    return re.sub(r"(?<=[a-z0-9])(?=[A-Z])", " ", name).lower()


# Prefixes needed to qname predicates in pwm.owl. Resource IRIs stay absolute.
OWL_PREFIXES = {
    "http://www.w3.org/1999/02/22-rdf-syntax-ns#": "rdf",
    "http://www.w3.org/2000/01/rdf-schema#": "rdfs",
    "http://www.w3.org/2002/07/owl#": "owl",
    "http://purl.org/dc/terms/": "dcterms",
    "http://purl.org/vocab/vann/": "vann",
    "http://www.w3.org/2004/02/skos/core#": "skos",
    "https://ahmedmuzammil.com/ontology/pwm#": "pwm",
}


def _owl_term_key(term, mapping=None):
    if isinstance(term, URIRef):
        return ("0", str(term))
    if isinstance(term, BNode):
        return ("1", (mapping or {}).get(term, str(term)))
    lang = term.language or ""
    datatype = str(term.datatype) if term.datatype else ""
    return ("2", str(term), lang, datatype)


def _owl_po_key(po, mapping=None):
    p, o = po
    return (str(p), _owl_term_key(o, mapping))


def _owl_xml_escape(text):
    return text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;").replace('"', "&quot;")


def _owl_ncname(local):
    if not local or any(c in local for c in "/#:"):
        return False
    if not (local[0].isalpha() or local[0] == "_"):
        return False
    return all(c.isalnum() or c in "_.-" for c in local)


def _owl_struct_sig(graph, node, memo, visiting):
    if not isinstance(node, BNode):
        return ("T", _owl_term_key(node))
    if node in memo:
        return memo[node]
    if node in visiting:
        return ("C",)
    visiting.add(node)
    kids = tuple(sorted(
        (str(p), _owl_struct_sig(graph, o, memo, visiting))
        for p, o in graph.predicate_objects(node)
    ))
    visiting.remove(node)
    sig = ("B", kids)
    memo[node] = sig
    return sig


def _owl_bnode_ids(graph):
    mapping = {}
    n = 0

    def visit(node):
        nonlocal n
        if not isinstance(node, BNode) or node in mapping:
            return
        n += 1
        mapping[node] = f"b{n}"
        for _, o in sorted(graph.predicate_objects(node), key=lambda po: _owl_po_key(po, mapping)):
            visit(o)

    for s in sorted((s for s in set(graph.subjects()) if isinstance(s, URIRef)), key=str):
        for _, o in sorted(graph.predicate_objects(s), key=lambda po: _owl_po_key(po, mapping)):
            visit(o)

    all_bnodes = {term for triple in graph for term in triple if isinstance(term, BNode)}
    leftover = all_bnodes - mapping.keys()
    memo = {}
    while leftover:
        start = min(leftover, key=lambda b: _owl_struct_sig(graph, b, memo, set()))
        visit(start)
        leftover = all_bnodes - mapping.keys()
    return mapping


def _owl_split_ns(uri):
    if "#" in uri:
        base, local = uri.rsplit("#", 1)
        return base + "#", local
    if "/" in uri:
        base, local = uri.rsplit("/", 1)
        return base + "/", local
    return "", uri


def _owl_prefixes(graph):
    bound = {str(ns): prefix for prefix, ns in graph.namespaces() if prefix and prefix not in ("xml", "xmlns")}
    needed = set()
    for p in set(graph.predicates()):
        ns, local = _owl_split_ns(str(p))
        if ns and _owl_ncname(local):
            needed.add(ns)
    prefixes = []
    used_prefix = set()
    for ns in sorted(needed):
        prefix = OWL_PREFIXES.get(ns) or bound.get(ns)
        if not prefix or prefix in used_prefix:
            i = 1
            while f"ns{i}" in used_prefix:
                i += 1
            prefix = f"ns{i}"
        prefixes.append((prefix, ns))
        used_prefix.add(prefix)
    prefixes.sort(key=lambda pn: (pn[0], pn[1]))
    return prefixes


def _owl_qname(uri, prefixes):
    best = None
    for prefix, ns in prefixes:
        if uri.startswith(ns):
            local = uri[len(ns):]
            if _owl_ncname(local) and (best is None or len(ns) > len(best[0])):
                best = (ns, f"{prefix}:{local}")
    if best is None:
        raise ValueError(f"no prefix for {uri}")
    return best[1]


def write_owl(graph, path):
    """Write a deterministic RDF/XML serialization of graph to path."""
    comment = (
        f"  Private Wealth Management Ontology (PWM), version {VERSION} (draft).\n"
        "  License: MIT (https://opensource.org/licenses/MIT). Versions published"
        " before 6 Dec 2026 were released under CC BY-SA 4.0.\n"
        "  Generated from pwm.ttl by tools/build.py. Do not edit; edit src/ and rebuild."
    )
    if "--" in comment:
        raise ValueError("XML comments cannot contain --")
    mapping = _owl_bnode_ids(graph)
    prefixes = _owl_prefixes(graph)
    for p in set(graph.predicates()):
        _owl_qname(str(p), prefixes)
    parts = ['<?xml version="1.0" encoding="utf-8"?>\n', f"<!--\n{comment}\n-->\n", "<rdf:RDF\n"]
    for prefix, ns in prefixes:
        parts.append(f'   xmlns:{prefix}="{_owl_xml_escape(ns)}"\n')
    parts.append(">\n")
    for s in sorted(set(graph.subjects()), key=lambda term: _owl_term_key(term, mapping)):
        if isinstance(s, BNode):
            parts.append(f'  <rdf:Description rdf:nodeID="{mapping[s]}">\n')
        else:
            parts.append(f'  <rdf:Description rdf:about="{_owl_xml_escape(str(s))}">\n')
        for p, o in sorted(graph.predicate_objects(s), key=lambda po: _owl_po_key(po, mapping)):
            pq = _owl_qname(str(p), prefixes)
            if isinstance(o, URIRef):
                parts.append(f'    <{pq} rdf:resource="{_owl_xml_escape(str(o))}"/>\n')
            elif isinstance(o, BNode):
                parts.append(f'    <{pq} rdf:nodeID="{mapping[o]}"/>\n')
            else:
                if o.language:
                    attrs = f' xml:lang="{_owl_xml_escape(o.language)}"'
                elif o.datatype:
                    attrs = f' rdf:datatype="{_owl_xml_escape(str(o.datatype))}"'
                else:
                    attrs = ""
                parts.append(f"    <{pq}{attrs}>{_owl_xml_escape(str(o))}</{pq}>\n")
        parts.append("  </rdf:Description>\n")
    parts.append("</rdf:RDF>\n")
    path.write_text("".join(parts), encoding="utf-8")




def build(base: Path, site_path):
    src = sorted((base / "src").glob("*.ttl"))
    text = "".join(f.read_text(encoding="utf-8") for f in src)
    (base / "pwm.ttl").write_text(text, encoding="utf-8")
    order = {}
    for m in re.finditer(r"^pwm(?:ref)?:([A-Za-z0-9_-]+)\s+a\s", text, flags=re.M):
        order.setdefault(m.group(1), m.start())

    g = Graph().parse(base / "pwm.ttl")
    write_owl(g, base / "pwm.owl")
    (base / "pwm-shapes.ttl").write_text((base / "src/shapes/pwm-shapes.ttl").read_text(encoding="utf-8"), encoding="utf-8")
    write_code_list_shapes(g, base / "pwm-shapes.ttl")
    sg = Graph().parse(base / "pwm-shapes.ttl")
    ont = URIRef(SITE)

    def is_pwm(x):
        return isinstance(x, URIRef) and str(x).startswith(PWM)

    def pid(x):
        return str(x)[len(PWM):]

    def label(x):
        return lit(g, x, RDFS.label) or lit(g, x, SKOS.prefLabel) or humanise(local(x))

    def link(x):
        if is_pwm(x):
            return {"id": pid(x), "label": label(x)}
        iri = str(x)
        source = next((n for ns, n in SOURCES if iri.startswith(ns)), "")
        out = {"iri": iri, "label": label(x) if (x, RDFS.label, None) in g else (
            "SKOS concept" if x == SKOS.Concept else local(x) if source == "XSD" else humanise(local(x))), "source": source}
        mat = lit(g, x, P("fiboMaturity"))
        if mat:
            out["maturity"] = mat
        return out

    def citations(x):
        out = []
        for c in g.objects(x, P("citation")):
            r = g.value(c, P("cites"))
            out.append({"ref": pid(r)[4:], "locator": lit(g, c, P("locator")) or ""})
        refmark = lambda c: MARK_ORDER.index(refs[c["ref"]]["mark"])
        return sorted(out, key=lambda c: (refmark(c), c["ref"], c["locator"]))

    # References
    refs = {}
    for r in g.subjects(RDF.type, P("Reference")):
        st = g.value(r, P("sourceType"))
        refs[pid(r)[4:]] = {
            "id": pid(r)[4:],
            "short": lit(g, r, DCTERMS.alternative),
            "title": lit(g, r, DCTERMS.title),
            "publisher": lit(g, r, DCTERMS.publisher) or lit(g, r, DCTERMS.creator),
            "date": lit(g, r, DCTERMS.date),
            "url": (lits(g, r, RDFS.seeAlso) or [None])[0],
            "mark": lit(g, st, SKOS.notation),
            "jurisdiction": lit(g, r, P("jurisdiction")),
            "status": lit(g, r, P("verificationStatus")),
            "note": lit(g, r, SKOS.note),
        }
    ref_list = sorted(refs.values(), key=lambda r: (MARK_ORDER.index(r["mark"]), order.get("ref-" + r["id"], 0)))

    marks = []
    for st in g.subjects(RDF.type, P("SourceType")):
        marks.append({"mark": lit(g, st, SKOS.notation), "label": label(st), "definition": lit(g, st, SKOS.definition)})
    marks.sort(key=lambda m: MARK_ORDER.index(m["mark"]))
    speeds = [{"id": pid(s), "label": label(s), "definition": lit(g, s, SKOS.definition)}
              for s in sorted(g.subjects(RDF.type, P("ContextSpeed")), key=lambda s: order.get(pid(s), 0))]

    def restriction(b):
        prop = g.value(b, OWL.onProperty)
        for kind, word in ((OWL.someValuesFrom, "some"), (OWL.allValuesFrom, "only"), (OWL.hasValue, "value")):
            v = g.value(b, kind)
            if v is not None:
                comp = g.value(v, OWL.complementOf) if isinstance(v, BNode) else None
                filler = {**link(comp), "label": "anything except " + label(comp)} if comp is not None else link(v)
                return {"property": link(prop), "quantifier": word, "filler": filler}
        return None

    domain_of, used_by = {}, {}
    for p_, d in g.subject_objects(RDFS.domain):
        if is_pwm(p_) and is_pwm(d):
            domain_of.setdefault(pid(d), []).append(pid(p_))
    for p_, sch in g.subject_objects(P("valuesFrom")):
        used_by.setdefault(pid(sch), []).append(pid(p_))

    def term(x, kind):
        t = {"id": pid(x), "kind": kind, "label": label(x),
             "altLabels": lits(g, x, SKOS.altLabel),
             "definition": lit(g, x, SKOS.definition) or "",
             "citations": citations(x)}
        for key, p_ in (("scopeNote", SKOS.scopeNote), ("example", SKOS.example), ("editorialNote", SKOS.editorialNote)):
            v = lit(g, x, p_)
            if v:
                t[key] = v
        supers, restr = [], []
        for o in g.objects(x, RDFS.subClassOf if kind == "class" else RDFS.subPropertyOf):
            if isinstance(o, BNode):
                r = restriction(o)
                if r:
                    restr.append(r)
            else:
                supers.append(link(o))
        t["supers"] = sorted(supers, key=lambda l: l["label"])
        if restr:
            t["restrictions"] = restr
        matches = []
        for rel, p_ in (("exact match", SKOS.exactMatch), ("close match", SKOS.closeMatch), ("related match", SKOS.relatedMatch)):
            for o in g.objects(x, p_):
                matches.append({"relation": rel, "target": link(o)})
        t["matches"] = matches
        if kind != "class":
            def expand(o):
                union = g.value(o, OWL.unionOf) if isinstance(o, BNode) else None
                return list(Collection(g, union)) if union is not None else [o]
            t["domain"] = [link(m) for m in sorted({m for o in g.objects(x, RDFS.domain) for m in expand(o)}, key=str)]
            t["range"] = [link(m) for m in sorted({m for o in g.objects(x, RDFS.range) for m in expand(o)}, key=str)]
            vf = g.value(x, P("valuesFrom"))
            if vf is not None:
                t["valuesFrom"] = link(vf)
        else:
            sp = g.value(x, P("contextSpeed"))
            if sp is not None:
                t["contextSpeed"] = label(sp)
            dc = g.value(x, P("defaultClassification"))
            if dc is not None:
                t["classification"] = pid(dc)
            if pid(x) in domain_of:
                t["properties"] = sorted(domain_of[pid(x)], key=lambda i: order.get(i, 0))
        return t

    def scheme(x):
        t = term(x, "code list")
        t["definition"] = lit(g, x, SKOS.definition) or t.pop("scopeNote", "")
        t["usedBy"] = sorted(used_by.get(pid(x), []))
        cs = []
        for c in sorted(g.subjects(SKOS.inScheme, x), key=lambda c: order.get(pid(c), 0)):
            cd = {"id": pid(c), "label": label(c), "definition": lit(g, c, SKOS.definition) or ""}
            for key, p_ in (("notation", SKOS.notation), ("scopeNote", SKOS.scopeNote)):
                v = lit(g, c, p_)
                if v:
                    cd[key] = v
            alt = lits(g, c, SKOS.altLabel)
            if alt:
                cd["altLabels"] = alt
            b = g.value(c, SKOS.broader)
            if b is not None:
                cd["broader"] = pid(b)
            m = [{"relation": "close match", "target": link(o)} for o in g.objects(c, SKOS.closeMatch)]
            if m:
                cd["matches"] = m
            cit = citations(c)
            if cit:
                cd["citations"] = cit
            cs.append(cd)
        # Parents before their children.
        tops = [c for c in cs if "broader" not in c]
        ordered = []
        for c in tops:
            ordered.append(c)
            ordered += [k for k in cs if k.get("broader") == c["id"]]
        t["concepts"] = ordered + [c for c in cs if c not in ordered]
        return t

    modules = []
    for m in sorted(g.subjects(RDF.type, P("Module")), key=lambda m: int(g.value(m, P("moduleOrder")))):
        members = [s for s in g.subjects(P("inModule"), m) if is_pwm(s)]
        bykind = lambda t: sorted((s for s in members if (s, RDF.type, t) in g), key=lambda s: order.get(pid(s), 0))
        modules.append({
            "id": pid(m), "label": label(m), "definition": lit(g, m, SKOS.definition),
            "classes": [term(s, "class") for s in bykind(OWL.Class)],
            "objectProperties": [term(s, "object property") for s in bykind(OWL.ObjectProperty)],
            "datatypeProperties": [term(s, "datatype property") for s in bykind(OWL.DatatypeProperty)],
            "codeLists": [scheme(s) for s in bykind(SKOS.ConceptScheme)],
        })

    meta_terms = []
    for cls in ("Module", "Reference", "Citation", "SourceType", "ContextSpeed"):
        meta_terms.append({"id": cls, "kind": "class", "label": label(P(cls)), "definition": lit(g, P(cls), SKOS.definition)})
    for a in sorted((s for s in g.subjects(RDF.type, OWL.AnnotationProperty) if is_pwm(s)), key=lambda s: order.get(pid(s), 0)):
        meta_terms.append({"id": pid(a), "kind": "annotation property", "label": label(a), "definition": lit(g, a, SKOS.definition)})

    # SHACL rules
    def describe(ps):
        path = sg.value(ps, SH.path)
        bits = []
        mn, mx = sg.value(ps, SH.minCount), sg.value(ps, SH.maxCount)
        if mn is not None and mx is not None and int(mn) == int(mx) == 1:
            bits.append("exactly one")
        else:
            if mn is not None:
                bits.append(f"at least {mn}")
            if mx is not None:
                bits.append(f"at most {mx}")
        for p_, word in ((SH.datatype, "of type"), (SH["class"], "an instance of"), (SH.pattern, "matching")):
            v = sg.value(ps, p_)
            if v is not None:
                bits.append(f"{word} {local(v) if p_ != SH.pattern else v}")
        inn = sg.value(ps, SH["in"])
        if inn is not None:
            bits.append("one of " + ", ".join(label(v) for v in Collection(sg, inn)))
        return f"{label(path) if path is not None else 'value'}: " + ", ".join(bits or ["checked"])

    rules = []
    for s in sg.subjects(RDF.type, SH.NodeShape):
        targets = [link(t) for t in sg.objects(s, SH.targetClass)]
        targets += [{**link(t), "subjectsOf": True} for t in sg.objects(s, SH.targetSubjectsOf)]
        if not targets:
            continue
        checks = []
        for ps in sg.objects(s, SH.property):
            msg = sg.value(ps, SH.message)
            checks.append(str(msg) if msg else describe(ps))
        node_msg = sg.value(s, SH.message)
        if node_msg:
            checks.append(str(node_msg))
        for c in sg.objects(s, SH.sparql):
            checks.append(str(sg.value(c, SH.message)))
        rules.append({
            "id": local(s), "label": str(sg.value(s, RDFS.label)), "targets": targets,
            "sources": sorted(local(r)[4:] for r in sg.objects(s, DCTERMS.source)),
            "checks": checks, "comment": lit(sg, s, RDFS.comment),
        })
    generated = [r for r in rules if r["id"].startswith("CodeList_")]
    rules = [r for r in rules if not r["id"].startswith("CodeList_")]
    if generated:
        rules.append({
            "id": "CodeListShapes", "label": "Code lists", "targets": [], "sources": ["W3C-SKOS"],
            "checks": [f"Each of the {len(generated)} coded properties takes its values only from the code list it is bound to with "
                       "pwm:valuesFrom. The shapes, named pwmsh:CodeList_ followed by the property name, are generated from the bindings. "
                       "List replacement requires firm shapes and review of handwritten constraints and code-dependent rules; see https://github.com/mze3e/kognita/blob/main/docs/ontology/pwm/README.md."],
            "comment": None,
        })
    shape_order = {m.group(1): m.start() for m in re.finditer(r"^pwmsh:(\w+) a sh:NodeShape", (base / "pwm-shapes.ttl").read_text(encoding="utf-8"), re.M)}
    rules.sort(key=lambda r: shape_order.get(r["id"], 10**9))

    allterms = [t for m in modules for k in ("classes", "objectProperties", "datatypeProperties", "codeLists") for t in m[k]]
    counts = {
        "classes": sum(len(m["classes"]) for m in modules),
        "objectProperties": sum(len(m["objectProperties"]) for m in modules),
        "datatypeProperties": sum(len(m["datatypeProperties"]) for m in modules),
        "codeLists": sum(len(m["codeLists"]) for m in modules),
        "concepts": sum(len(t["concepts"]) for m in modules for t in m["codeLists"]),
        "references": len(refs),
        "citations": sum(1 for _ in g.subject_objects(P("citation"))),
        "rules": len(rules) - (1 if generated else 0),
        "codeListRules": len(generated),
        "externalTerms": sum(1 for s in g.subjects(RDFS.isDefinedBy, None) if not is_pwm(s) and (s, RDF.type, None) in g),
    }
    fibo_terms = {t["iri"]: t for x in allterms for t in [*x.get("supers", []), *(m["target"] for m in x.get("matches", []))]
                  if t.get("source") == "FIBO"}
    meta = {
        "title": lit(g, ont, DCTERMS.title), "short": lit(g, ont, DCTERMS.alternative),
        "version": str(g.value(ont, OWL.versionInfo)), "ontologyIri": SITE, "versionIri": str(g.value(ont, OWL.versionIRI)),
        "namespace": PWM, "shapesIri": f"{SITE}/shapes", "created": lit(g, ont, DCTERMS.created), "modified": lit(g, ont, DCTERMS.modified),
        "creator": lit(g, ont, DCTERMS.creator), "license": str(g.value(ont, DCTERMS.license)), "description": lit(g, ont, DCTERMS.description),
        "status": STATUS, "fiboAligned": len(fibo_terms),
    }
    data = {"meta": meta, "counts": counts, "principles": [{"title": a, "body": b} for a, b in PRINCIPLES],
            "scopeIn": SCOPE_IN, "scopeOut": SCOPE_OUT, "marks": marks, "speeds": speeds, "modules": modules,
            "metaTerms": meta_terms, "rules": rules, "references": ref_list, "extensionExample": EXTENSION_TTL,
            "changelog": [{"version": v, "date": d, "note": n} for v, d, n in CHANGELOG]}

    from io import StringIO
    with StringIO() as spec:
        spec.write(spec_md(data, refs))
        gap_path = base / "GAP_ANALYSIS.md"
        if gap_path.exists():
            spec.write("\n" + gap_path.read_text(encoding="utf-8").replace("# PWM 0.10 gap analysis", "## Gap analysis for 0.10", 1).replace("# PWM 0.8 gap analysis", "## Gap analysis for 0.8", 1).replace("# PWM 0.5 gap analysis", "## Gap analysis for 0.5", 1).replace("# PWM 0.4 gap analysis", "## Gap analysis for 0.4", 1).replace("## PWM 0.5 gap analysis", "## Gap analysis for 0.5", 1) + "\n")
        spec.write(f"\n## Verification for {VERSION}\n\n")
        spec.write("New 0.8 records specialize prov:Entity except ProductionOutcome, which specializes InteractionOutcome. They are records about evidence, keys, registers, drills and assurance, not prov:Activity. The 31 Kognita event types are all present in EvidenceEventTypeScheme; MODEL_REFUSAL stays as the one PWM-only value. Code-list notations equal Kognita enum values exactly, checked by tests/test_kognita_vocabulary.py. No new FIBO, OMG or DPV matches are asserted. Ten renamed terms stay declared as deprecated aliases for one version.\n\n")
        spec.write("New 0.5 records specialize prov:Entity except HumanEntitlement and CapabilityGrant (OMG Commons Authorization), AdversarialTestCase (PolicyTestCase, itself a prov:Entity), and ApprovingAuthorityRole (OMG Commons PartyRole) with RiskCommittee, DataGovernanceCommittee and ChiefRiskOfficer subclasses. AuthorityRevocation, FleetHalt and ActionStop are records about interventions, not prov:Activity. AIAgent retains prov:SoftwareAgent and OMG SoftwareAgent. Existing Run, governed calls and Replay retain their activity parents. No new external matches are asserted. All new datatype-property ranges use OWL 2 datatype-map datatypes.\n\n")
        node_count = len(set(sg.subjects(RDF.type, SH.NodeShape)))
        spec.write(f"There are {node_count} node shapes: {counts['rules']} written targeted shapes, {counts['codeListRules']} generated targeted shapes and one untargeted helper.\n\n")
        positive = base / "examples/pwm-example.ttl"
        negative = base / "examples/pwm-example-invalid.ttl"
        if positive.exists() and negative.exists():
            pg, ng = Graph().parse(positive), Graph().parse(negative)
            import importlib.util
            validator_spec = importlib.util.spec_from_file_location("pwm_validate", Path(__file__).with_name("validate.py"))
            validator = importlib.util.module_from_spec(validator_spec)
            validator_spec.loader.exec_module(validator)
            problems = validator.chain_problems(pg, g)
            if problems:
                raise ValueError("Broken example evidence chain: " + "; ".join(problems))
            conforms, _, messages = validator.run(base, ["examples/pwm-example.ttl"])
            if not conforms:
                raise ValueError("Positive example does not conform: " + "; ".join(messages))
            run = validator.run
            _, found, _ = run(base, ["examples/pwm-example.ttl", "examples/pwm-example-invalid.ttl"])
            if found != validator.EXPECTED:
                raise ValueError("Validation counts differ from the registered negative fixtures")
            focus = {URIRef("https://example.org/pwm-example#" + k[0]) for k in found}
            typed = set(ng.subjects(RDF.type, None))
            spec.write(f"The positive example contains {len(set(pg.subjects(RDF.type, None)))} typed records. The negative fixture contains {len(set(ng.subjects(RDF.type, None)))} typed records. There are {len(typed & focus)} typed violating records, {len(typed - focus)} typed supporting records and {len(focus - typed)} untyped violating subjects, yielding {sum(found.values())} expected violations across {len(focus)} focus nodes. tools/validate.py checks the exact expected violation multiset; the regression tests require negative coverage of every written shape.\n\n")
        readme = base / "README.md"
        if readme.exists() and positive.exists() and negative.exists():
            summary = (f"The positive example contains {len(set(pg.subjects(RDF.type, None)))} typed records. "
                       f"The negative fixture contains {len(typed)} typed records: {len(typed & focus)} violating records "
                       f"and {len(typed - focus)} supporting records, plus {len(focus - typed)} untyped violating subjects, "
                       f"raising {sum(found.values())} expected violations across {len(focus)} focus nodes.")
            totals = (f"Version {VERSION} contains {counts['classes']} domain classes, "
                      f"{counts['objectProperties'] + counts['datatypeProperties']} properties "
                      f"({counts['objectProperties']} object, {counts['datatypeProperties']} datatype), "
                      f"{counts['codeLists']} code lists with {counts['concepts']} codes, {counts['rules']} written rules "
                      f"and {counts['codeListRules']} generated rules. There are {counts['rules'] + counts['codeListRules'] + 1} "
                      f"node shapes, including one untargeted helper, and {counts['rules'] + counts['codeListRules']} targeted shapes.")
            text = readme.read_text(encoding="utf-8")
            text = re.sub(r"Version \d+\.\d+ contains .*? targeted shapes\.", totals, text)
            text = re.sub(r"The positive example contains .*? focus nodes\.", summary, text)
            text = re.sub(r"It covers all \d+ written shapes", f"It covers all {counts['rules']} written shapes", text)
            readme.write_text(text, encoding="utf-8")
        spec.write(f"The shapes version IRI is `https://ahmedmuzammil.com/ontology/pwm/{VERSION}/pwm-shapes.ttl`; the unversioned shapes IRI remains the latest pointer. Publication is separate from this build.\n\n")
        spec.write(f"All {counts['rules']} written rules have negative fixtures. Two generated code-list rules are exercised there; all {counts['codeListRules']} generated rules are tested by regression tests. The positive example conforms and its evidence chain is unbroken. All ten reconstruction questions have recorded answers. Every datatype is in the OWL 2 datatype map: 0.10 migrated nextReviewDate and retentionUntil to xsd:dateTime and replaced freshnessThreshold (xsd:duration) with freshnessThresholdSeconds. ROBOT verifies HermiT consistency, also against the merged positive example. No DL profile conformance is claimed for example data using xsd:date and xsd:duration outside the OWL 2 DL datatype map. SHACL checks recorded structure; it does not retrieve payloads, recompute hashes or execute runtime controls. Review expiry is evaluated at a policy decision's recorded generatedAtTime, requiring exactly one timestamp on every decision; historical decisions are judged at their decision time. A review time is an instant; a decision after it must be DENY. A value without an offset is read as UTC. A decision on an expired use case must be DENY.\n\n")
        spec.write("New 0.4 PROV specializations: IngestedDocument, DeclarativePolicy, PolicyChange, PolicyTestCase, PolicyPack, FlightRecorderSession, RMReviewEdit, ReviewQueue, ReviewQueueEntry, ReviewCoverageReport, AffectedClientQuery, AffectedClientResult and InteractionOutcome specialize prov:Entity. Replay specializes prov:Activity. DocumentElement specializes existing DocumentSection (OMG Commons Document); CircuitBreaker specializes KillSwitch; CircuitBreakerTrip specializes AIIncident (prov:Entity). No PROV activity parent is asserted for recorder manifests, edits or trips.\n\n")
        spec.write("PWM version N aligns to roadmap milestone N. Version 0.5 models milestone 0.5, not the software release number. The inherited 0.3 PROV specializations remain as follows. New specialized records and fields are marked NEW, with item-level KOG grounds. Run, RunResumption, GovernedCall and its subclasses ModelCall, ToolCall and MCPProxiedCall, and ErasureEvent specialize prov:Activity. RunBudget, RunCheckpoint, ApprovalRequest, ApprovalResolution, BudgetExceededDenial (through PolicyDecision), AuthenticatedClientConfiguration, ClassifierOutput, EnvelopeAttribute, PolicyCheck, RetrievedItem, RetentionEntry, RetentionPolicy, ReconstructionReport, QuestionCoverage and ReconstructionFinding specialize prov:Entity. SystemTrigger specializes prov:Agent. No new FIBO, OMG or DPV alignment is asserted for these specialized gateway fields. Existing modelVersion, providedBy, contentHash, decision outcomes, classifications, event types and evidence links are reused.\n\n")
        spec.write("Kognita references mean software release **0.7.0**, commit `9303769`, not roadmap milestone 0.7. "
                   "Item locators retain the roadmap section numbers at that commit.\n\n")
        spec.write("EUR-Lex CELEX 32021R1253 (EN/ALL text and relationship table) confirms that 2021/1253 Art. 1(1) "
                   "adds Art. 2(7)(a)-(c) to 2017/565; Art. 1(6) amends Art. 54(2)(a), (5), (9), (10), (12) and (13). "
                   "The EU rule requires a preference record when jurisdictionCode is EU. Firms must mark applicability; "
                   "this is a structural check, not product matching or the complete legal suitability test. "
                   "No preference is an explicit recording code, not a fourth statutory category. "
                   "New sustainability terms cite that regulation; they do not claim MAS, roadmap or talk grounds for EU law.\n\n")
        spec.write("No verifiable close match was found for `inInstrument` or `hasUnderlyingInstrument` with their broad PWM semantics, "
                   "so both remain NEW. FIBO `hasOwnedAsset` describes an ownership situation rather than a holding or position, "
                   "and `hasUnderlier` describes a derivative rather than any shelf product. "
                   "No FIBO `CashAccount` was found; PWM CashAccount specializes verified Release `DepositAccount`. "
                   "`hasHolding` maps closely to verified OMG Commons Collections/hasMember (20250801); "
                   "`securedBy` maps closely to FIBO isCollateralizedBy. No equivalence is asserted for these narrower properties.\n\n")
        spec.write("All FIBO term IRIs below were checked against the actual master RDF/XML source, "
                   "which resolved to commit `33a92cd34285d532c158da97bb42add089f135d3` on 3 November 2026. "
                   "Maturity comes from the defining ontology's hasMaturityLevel. "
                   "Source links are pinned to that verified master commit.\n\n| FIBO IRI | Maturity | Verification source |\n|---|---|---|\n")
        for term in sorted(g.subjects(P("fiboMaturity"), None)):
            relative = str(term).split("/ontology/", 1)[1].rsplit("/", 1)[0] + ".rdf"
            spec.write(f"| {term} | {g.value(term, P('fiboMaturity'))} | [RDF source](https://raw.githubusercontent.com/edmcouncil/fibo/33a92cd34285d532c158da97bb42add089f135d3/{relative}) |\n")
        spec_text = spec.getvalue()
    if site_path:
        Path(site_path).write_text(site_ts(data), encoding="utf-8")
    (base / "SPEC.md").write_text(spec_text.rstrip() + "\n", encoding="utf-8")
    changelog = ["# PWM change log", "",
                 "Generated from `tools/build.py`; edit the CHANGELOG list there. The repository change log at `/CHANGELOG.md` summarizes ontology releases under an Ontology (PWM) heading.", "",
                 "Before 1.0 a release can rename or remove terms. A renamed term stays declared with `owl:deprecated true` and `dcterms:isReplacedBy` for one version; the aliases are in `src/91-deprecated.ttl`.", "",
                 "| Version | Date | Change |", "|---|---|---|"]
    changelog += [f"| {v} | {d} | {n.replace('|', chr(92) + '|')} |" for v, d, n in CHANGELOG]
    (base / "CHANGELOG.md").write_text("\n".join(changelog) + "\n", encoding="utf-8")
    return data


BEGIN = "# BEGIN GENERATED CODE-LIST SHAPES"
END = "# END GENERATED CODE-LIST SHAPES"


def write_code_list_shapes(g, shapes_path):
    """One shape per coded property: values must come from its bound code list.

    The concept IRIs are written into the shape, so the check works without the
    ontology's concept data in the data graph.
    """
    lines = []
    for prop in sorted(g.subjects(P("valuesFrom"), None)):
        sch = g.value(prop, P("valuesFrom"))
        concepts = sorted(g.subjects(SKOS.inScheme, sch))
        name = str(prop)[len(PWM):]
        sname = str(sch)[len(PWM):]
        members = " ".join(f"pwm:{str(c)[len(PWM):]}" for c in concepts)
        lines += [
            f"pwmsh:CodeList_{name} a sh:NodeShape ;",
            f"    rdfs:label {Literal('Code list: ' + lit(g, prop, RDFS.label), lang='en').n3()} ;",
            f"    sh:targetSubjectsOf pwm:{name} ;",
            f"    dcterms:source pwmref:W3C-SKOS ;",
            f"    sh:property [ sh:path pwm:{name} ; sh:in ( {members} ) ;",
            f"        sh:message {Literal(f'Use a code from {lit(g, sch, SKOS.prefLabel)} (pwm:{sname}). See https://github.com/mze3e/kognita/blob/main/docs/ontology/pwm/README.md for replacement requirements.').n3()} ] .",
            "",
        ]
    text = shapes_path.read_text(encoding="utf-8")
    head, rest = text.split(BEGIN, 1)
    tail = rest.split(END, 1)[1]
    block = BEGIN + " (tools/build.py writes this block from pwm:valuesFrom; do not edit)\n\n" + "\n".join(lines) + END
    shapes_path.write_text(head + block + tail, encoding="utf-8")


# --- Markdown -----------------------------------------------------------------------------

def md_link(l):
    if "id" in l:
        return f"[{l['label']}](#{l['id']})"
    extra = l.get("source", "")
    if l.get("maturity"):
        extra += f", {l['maturity']}"
    return f"[{l['label']}]({l['iri']}) ({extra})" if extra else f"[{l['label']}]({l['iri']})"


def md_cites(cits, refs):
    dagger = lambda c: "\u2020" if refs[c['ref']].get("status") == "instrument-level" else ""
    return "; ".join(f"**{refs[c['ref']]['mark']}** [{refs[c['ref']]['short']}](#ref-{c['ref']}){dagger(c)} {c['locator']}".strip() for c in cits)


def cell(s):
    return (s or "").replace("|", "\\|").replace("\n", " ")


def spec_md(d, refs):
    m, c = d["meta"], d["counts"]
    out = [f"# {m['title']} ({m['short']}) {m['version'].split()[0]}", "",
           "> Generated from the Turtle sources by `tools/build.py`. Do not edit by hand.", "",
           "| | |", "|---|---|",
           f"| Version | {m['version']}, {m['modified']} |",
           f"| Ontology IRI | {m['ontologyIri']} |",
           f"| Version IRI | {m['versionIri']} |",
           f"| Ontology (RDF/XML) | `pwm.owl`, the same graph as `pwm.ttl` |",
           f"| Namespace | `pwm:` {m['namespace']} |",
           f"| Shapes | {m['shapesIri']} (`pwm-shapes.ttl`), latest pointer |",
           f"| Shapes version IRI | {SITE}/{VERSION}/pwm-shapes.ttl |",
           f"| License | [MIT]({m['license']}). Versions published before 6 Dec 2026 were released under CC BY-SA 4.0. |",
           f"| Author | {m['creator']} |",
           f"| Web page | {m['ontologyIri']} |", "",
           "## Abstract", "", m["description"], "",
           "## Status", "", m["status"], "",
           f"Size: {c['classes']} classes, {c['objectProperties']} object properties, {c['datatypeProperties']} datatype properties, "
           f"{c['codeLists']} code lists with {c['concepts']} codes, {c['rules']} data rules plus {c['codeListRules']} generated code-list rules, {c['references']} references and "
           f"{c['citations']} citations. {m['fiboAligned']} FIBO terms are specialized or mapped. "
           f"{sum(1 for r in refs.values() if r.get('status') == 'instrument-level')} of {len(refs)} references are still cited at instrument level (marked \u2020 on each citation); the rest are verified.", "",
           "## Scope", "", "In scope:", ""] + [f"- {s}" for s in d["scopeIn"]] + ["", f"Not in {VERSION}:", ""] + \
          [f"- {s}" for s in d["scopeOut"]] + ["", "## Design principles", ""] + \
          [f"{i}. **{p['title']}.** {p['body']}" for i, p in enumerate(d["principles"], 1)] + \
          ["", "## How references are marked", "",
           "Every term lists its citations. Each citation carries a mark for the kind of source, the source, and a locator inside it.", "",
           "| Mark | Source type | Meaning |", "|---|---|---|"] + \
          [f"| **{k['mark']}** | {k['label']} | {cell(k['definition'])} |" for k in d["marks"]] + \
          ["", "Each reference in the register has a verification status. **verified**: checked against the source file, official text or regulator page while drafting this version. **instrument-level**: cited from the published instrument; article and paragraph numbers are to be re-checked before formal use.", "",
           "FIBO terms show their maturity, Release or Provisional, as read from the FIBO file that defines them.", "",
           "## Context", "", "Classes carry a context speed:", ""] + [f"- **{s['label']}**: {s['definition']}" for s in d["speeds"]] + \
          ["", "DelegatedAuthority and KillSwitch definitions are cached policy/config in SlowContext. Live revocation and kill-switch state must be read from AuthorityLiveStatus (FastContext) at decision time, never from cache. Use the latest asOf observation at or before the decision time; conflicting observations fail closed. Runtime must obtain fresh observations; SHACL validates the recorded state only (KOG roadmap 0.4 item 14; 0.3 item 2; MAS AIRG 5.9).", "", "## Modules", "", "| # | Module | Covers | Classes | Properties | Code lists |", "|---|---|---|---|---|---|"]
    for i, mod in enumerate(d["modules"]):
        out.append(f"| {i} | [{mod['label']}](#{mod['id']}) | {cell(mod['definition'])} | {len(mod['classes'])} | "
                   f"{len(mod['objectProperties']) + len(mod['datatypeProperties'])} | {len(mod['codeLists'])} |")
    for i, mod in enumerate(d["modules"]):
        out += ["", f'<a id="{mod["id"]}"></a>', "", f"## Module {i}: {mod['label']}", "", mod["definition"]]
        if mod["classes"]:
            out += ["", "### Classes"]
        for t in mod["classes"]:
            out += ["", f'<a id="{t["id"]}"></a>', f"#### {t['label']} (`pwm:{t['id']}`)", "", t["definition"]]
            if t.get("scopeNote"):
                out += ["", f"*Note:* {t['scopeNote']}"]
            lines = []
            if t["supers"]:
                lines.append("**Specializes:** " + ", ".join(md_link(l) for l in t["supers"]))
            for r in t.get("restrictions", []):
                lines.append(f"**Restriction:** {md_link(r['property'])} {r['quantifier']} {md_link(r['filler'])}")
            for mt in t["matches"]:
                lines.append(f"**{mt['relation'].capitalize()}:** {md_link(mt['target'])}")
            if t["altLabels"]:
                lines.append("**Also called:** " + ", ".join(t["altLabels"]))
            ctx = [x for x in (t.get("contextSpeed") and f"{t['contextSpeed']} context", t.get("classification") and f"default classification {t['classification']}") if x]
            if ctx:
                lines.append("**Handling:** " + ", ".join(ctx))
            if t.get("properties"):
                lines.append("**Properties:** " + ", ".join(f"[`{p}`](#{p})" for p in t["properties"]))
            lines.append("**References:** " + md_cites(t["citations"], refs))
            out += [""] + [f"- {l}" for l in lines]
        props = mod["objectProperties"] + mod["datatypeProperties"]
        if props:
            out += ["", "### Properties", "", "| Property | Domain → range | Definition | References |", "|---|---|---|---|"]
            for t in props:
                dom = ", ".join(md_link(l) for l in t["domain"]) or "any"
                rng = md_link(t["valuesFrom"]) if t.get("valuesFrom") else (", ".join(md_link(l) for l in t["range"]) or "any")
                extra = (" Sub-property of " + ", ".join(md_link(l) for l in t["supers"]) + ".") if t["supers"] else ""
                extra += "".join(f" {mt['relation'].capitalize()}: {md_link(mt['target'])}." for mt in t["matches"])
                note = f" *{t['scopeNote']}*" if t.get("scopeNote") else ""
                out.append(f'| <a id="{t["id"]}"></a>`pwm:{t["id"]}` {t["label"]} | {cell(dom)} → {cell(rng)} | '
                           f"{cell(t['definition'] + note + extra)} | {cell(md_cites(t['citations'], refs))} |")
        if mod["codeLists"]:
            out += ["", "### Code lists"]
        for t in mod["codeLists"]:
            out += ["", f'<a id="{t["id"]}"></a>', f"#### {t['label']} (`pwm:{t['id']}`)", "", t["definition"]]
            if t["usedBy"]:
                out += ["", "Used by: " + ", ".join(f"[`{p}`](#{p})" for p in t["usedBy"])]
            out += ["", "References: " + md_cites(t["citations"], refs), "", "| Code | Concept | Definition |", "|---|---|---|"]
            for k in t["concepts"]:
                indent = "↳ " if "broader" in k else ""
                extra = "".join(f" {mt['relation'].capitalize()}: {md_link(mt['target'])}." for mt in k.get("matches", []))
                alt = f" Also: {', '.join(k['altLabels'])}." if k.get("altLabels") else ""
                out.append(f'| {k.get("notation", "")} | <a id="{k["id"]}"></a>{indent}{k["label"]} (`pwm:{k["id"]}`) | {cell(k["definition"] + alt + extra)} |')
    out += ["", '<a id="rules"></a>', "", "## Data rules (SHACL)", "",
            "`pwm-shapes.ttl` holds the rules below. Validate data together with `pwm.ttl` and RDFS inference:", "",
            "```sh", "pyshacl -s pwm-shapes.ttl -e pwm.ttl -i rdfs your-data.ttl", "```", "",
            "A firm can switch a rule off in its own shapes graph with `sh:deactivated true`, and add its own thresholds there."]
    for r in d["rules"]:
        tg = ", ".join(("subjects of " if t.get("subjectsOf") else "") + md_link(t) for t in r["targets"]) or "every coded property"
        out += ["", f'<a id="{r["id"]}"></a>', f"### {r['label']}", "", f"Applies to {tg}. Sources: " +
                ", ".join(f"[{refs[s]['short']}](#ref-{s})" for s in r["sources"]) + ".", ""] + [f"- {x}" for x in r["checks"]]
        if r.get("comment"):
            out += ["", f"*{r['comment']}*"]
    out += ["", "## Extending PWM for an institution", "",
            "Keep institution detail in a separate ontology that imports PWM by its version IRI, which resolves to the Turtle file. Specialize PWM classes, add the firm's code lists, and bind coded properties to them with `pwm:valuesFrom`. Keep confidential content out of public repositories.", "",
            "Save as `firm.ttl`:", "", "```turtle", d["extensionExample"], "```", "",
            "Save separately as `firm-shapes.ttl`:", "", "```turtle", EXTENSION_SHAPES_TTL, "```", "",
            "Load both shapes graphs together:", "", "```python",
            "from rdflib import Graph", "from pyshacl import validate",
            "shapes = Graph().parse('pwm-shapes.ttl').parse('firm-shapes.ttl')",
            "ontology = Graph().parse('pwm.ttl').parse('firm.ttl')",
            "conforms, report, text = validate(Graph().parse('your-data.ttl'),",
            "    shacl_graph=shapes, ont_graph=ontology, inference='rdfs')",
            "print(text)", "```", "",
            "Other code lists may require changes to handwritten constraints and code-dependent rules too; see https://github.com/mze3e/kognita/blob/main/docs/ontology/pwm/README.md.", "",
            '<a id="references"></a>', "", "## Reference register", "",
            "| Ref | Mark | Title | Publisher | Date | Jurisdiction | Status | Note |", "|---|---|---|---|---|---|---|---|"]
    for r in d["references"]:
        title = f"[{cell(r['title'])}]({r['url']})" if r["url"] else cell(r["title"])
        out.append(f'| <a id="ref-{r["id"]}"></a>{r["short"]} | {r["mark"]} | {title} | {cell(r["publisher"])} | {r["date"] or ""} | '
                   f'{r["jurisdiction"] or ""} | {r["status"]} | {cell(r["note"])} |')
    out += ["", "## Annotation vocabulary", "", "| Term | Kind | Definition |", "|---|---|---|"]
    out += [f'| <a id="{t["id"]}"></a>`pwm:{t["id"]}` | {t["kind"]} | {cell(t["definition"])} |' for t in d["metaTerms"]]
    out += ["", "## Change log", "", "| Version | Date | Change |", "|---|---|---|"]
    out += [f"| {x['version']} | {x['date']} | {x['note']} |" for x in d["changelog"]]
    return "\n".join(out) + "\n"


def site_ts(d):
    body = json.dumps(d, ensure_ascii=False, indent=1)
    return (
        "// Generated by docs/ontology/pwm/tools/build.py in github.com/mze3e/kognita.\n"
        "// Do not edit by hand: change the Turtle sources there and rebuild.\n\n"
        "export type PwmLink = { id?: string; iri?: string; label: string; source?: string; maturity?: string; subjectsOf?: boolean };\n"
        "export type PwmCitation = { ref: string; locator: string };\n"
        "export type PwmMatch = { relation: string; target: PwmLink };\n"
        "export type PwmConcept = { id: string; label: string; definition: string; notation?: string; scopeNote?: string; altLabels?: string[]; broader?: string; matches?: PwmMatch[]; citations?: PwmCitation[] };\n"
        "export type PwmTerm = { id: string; kind: string; label: string; altLabels: string[]; definition: string; scopeNote?: string; example?: string; editorialNote?: string; citations: PwmCitation[]; supers: PwmLink[]; restrictions?: { property: PwmLink; quantifier: string; filler: PwmLink }[]; matches: PwmMatch[]; domain?: PwmLink[]; range?: PwmLink[]; valuesFrom?: PwmLink; contextSpeed?: string; classification?: string; properties?: string[]; usedBy?: string[]; concepts?: PwmConcept[] };\n"
        "export type PwmModule = { id: string; label: string; definition: string; classes: PwmTerm[]; objectProperties: PwmTerm[]; datatypeProperties: PwmTerm[]; codeLists: PwmTerm[] };\n"
        "export type PwmReference = { id: string; short: string; title: string; publisher: string | null; date: string | null; url: string | null; mark: string; jurisdiction: string | null; status: string; note: string | null };\n"
        "export type PwmRule = { id: string; label: string; targets: PwmLink[]; sources: string[]; checks: string[]; comment: string | null };\n"
        "export type PwmOntology = {\n"
        "  meta: { title: string; short: string; version: string; ontologyIri: string; versionIri: string; namespace: string; shapesIri: string; created: string; modified: string; creator: string; license: string; description: string; status: string; fiboAligned: number };\n"
        "  counts: { classes: number; objectProperties: number; datatypeProperties: number; codeLists: number; concepts: number; references: number; citations: number; rules: number; codeListRules: number; externalTerms: number };\n"
        "  principles: { title: string; body: string }[];\n"
        "  scopeIn: string[];\n  scopeOut: string[];\n"
        "  marks: { mark: string; label: string; definition: string }[];\n"
        "  speeds: { id: string; label: string; definition: string }[];\n"
        "  modules: PwmModule[];\n"
        "  metaTerms: { id: string; kind: string; label: string; definition: string }[];\n"
        "  rules: PwmRule[];\n  references: PwmReference[];\n  extensionExample: string;\n"
        "  changelog: { version: string; date: string; note: string }[];\n};\n\n"
        f"export const pwmOntology: PwmOntology = {body};\n"
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--site", help="write the website data module to this path")
    ap.add_argument("--base", default=".")
    a = ap.parse_args()
    data = build(Path(a.base), a.site)
    print("built pwm.ttl, pwm.owl, SPEC.md" + (f", {a.site}" if a.site else ""), json.dumps(data["counts"]))
