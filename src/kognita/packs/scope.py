"""Offline, additive checks for a trusted host's domain control snapshot.

An authenticated host supplies the complete active set and its own domain
registration. The request cannot select rules, supply facts or name a trigger
to narrow the candidate set. Installation is separate from activation.
"""
from dataclasses import dataclass, replace
from types import MappingProxyType

from kognita.canonical import canonical_hash
from kognita.credentials import verify
from kognita.envelope import Check, RuleContext
from kognita.models import Policy
from kognita.packs.catalog import PackError
from kognita.rules import attribute_allowlist, attribute_denylist, principal_equality, requires_flag
from kognita.vocabulary import CheckResult

_PRIMITIVES = {
    "ATTRIBUTE_ALLOWLIST": ("allow", attribute_allowlist),
    "ATTRIBUTE_DENYLIST": ("deny", attribute_denylist),
    "PRINCIPAL_EQUALITY": ("equals", principal_equality),
    "REQUIRES_FLAG": ("flags", requires_flag),
}
_TYPES = {"boolean": bool, "string": str, "integer": int}


def _fact_names(rule):
    key, _ = _PRIMITIVES[rule.rule_type]
    reads = rule.rule.get(key)
    if key == "equals":
        if not isinstance(reads, str):
            raise PackError("Expected one principal fact")
        return (reads,)
    return reads


@dataclass(frozen=True)
class Domain:
    """Reviewed domain and typed facts for one resolved pack."""
    name: str
    pack: object
    facts: dict

    def __post_init__(self):
        if not isinstance(self.name, str) or not self.name.strip() or self.name != self.name.strip():
            raise PackError("Invalid domain")
        if self.pack.clients or self.pack.products or self.pack.rule_overlays:
            raise PackError("Domain packs cannot supply facts or evaluators")
        if not self.facts or any(not isinstance(k, str) or not k.isidentifier() or
                                 k.startswith("_") or v not in _TYPES for k, v in self.facts.items()):
            raise PackError("Invalid domain fact declaration")
        object.__setattr__(self, "facts", MappingProxyType(dict(self.facts)))
        if not self.pack.policies.rules:
            raise PackError("No controls")
        for rule in self.pack.policies.rules:
            if rule.rule_type not in _PRIMITIVES or rule.applies_to:
                raise PackError("Unsupported domain rule")
            key, _ = _PRIMITIVES[rule.rule_type]
            reads = _fact_names(rule)
            if not reads or any(f not in self.facts or
                                (key == "equals" and self.facts[f] != "string") or
                                (key == "flags" and self.facts[f] != "boolean") for f in reads):
                raise PackError("Undeclared or mistyped domain fact")


@dataclass(frozen=True)
class _Bound:
    agent: str | None
    rules: tuple
    client_facing: bool
    unknown: bool = False

    def checks(self, envelope, at):
        def problem(label, result=CheckResult.FAIL):
            return Check(check=label, regime="INTERNAL", citation=label, result=result)
        if self.agent != envelope.agent_name:
            return [problem("DOMAIN-IDENTITY")]
        checks = []
        for policy, values, missing, digest in self.rules:
            if not policy.is_effective(at):
                continue
            _, evaluate = _PRIMITIVES[policy.rule_type]
            # Null placeholders preclude fallback to same-named envelope fields.
            context = RuleContext(envelope, attributes=dict(values), as_of=at)
            for check in evaluate(policy, context):
                result = check.result
                if missing and result != CheckResult.FAIL:
                    result = CheckResult.ESCALATE
                checks.append(replace(check, result=result, policy_hash=digest,
                                      check="DOMAIN:" + policy.rule["id"]))
        if self.client_facing and not checks:
            checks = [problem("DOMAIN-NO-ACTIVE-CONTROL")]
        if self.unknown:
            # A misspelled domain would otherwise select fewer controls in silence.
            checks.append(problem("DOMAIN-UNKNOWN"))
        return checks


def bind_domains(snapshot, session, active, *, client_domains, agent_name=None,
                 credential=None, registrations=None, trigger_domains=(), facts, client_facing=True):
    """Bind one fresh decision to host-only facts and a verified workload."""
    if agent_name is not None:
        if agent_name not in snapshot.agents or not verify(session, agent_name, credential):
            raise PackError("Invalid domain workload")
        sources = [client_domains, (registrations or {}).get(agent_name)]
    else:
        sources = [client_domains, *(trigger_domains or (None,))]
    return replace(snapshot, _domains=_bind(active, sources, facts, client_facing, agent_name))


def _bind(active, sources, facts, client_facing, agent_name):
    """Select the union of declared domains; any missing declaration selects all."""
    import copy
    for source in sources:
        if source is not None and (not isinstance(source, (list, tuple, set, frozenset))
                or any(not isinstance(s, str) or not s.strip() or s.strip() != s for s in source)):
            raise PackError("Invalid domain registration")
    selected = set().union(*sources) if all(sources) else None
    active = tuple(active)
    known = {domain.name for domain in active}
    unknown = any(not set(source) <= known for source in sources if source)
    seen = set()
    rules = []
    for domain in active:
        for rule in domain.pack.policies.rules:
            if rule.id in seen:
                raise PackError("Duplicate domain rule")
            seen.add(rule.id)
            if selected is not None and domain.name not in selected:
                continue
            values = {}
            for fact in _fact_names(rule):
                value = facts.get(fact)
                valid = type(value) is _TYPES[domain.facts[fact]]
                if isinstance(value, str) and not value.strip():
                    valid = False
                values[fact] = value if valid else None
            policy = Policy(regime=rule.regime, rule_type=rule.rule_type, citation=rule.citation,
                            rule={**copy.deepcopy(rule.rule), "id": rule.id},
                            effective_from=rule.effective_from, effective_to=rule.effective_to)
            digest = canonical_hash([domain.name, domain.pack.name, domain.pack.version,
                                     dict(domain.facts), policy.model_dump(mode="json"), values])
            rules.append((policy, tuple(values.items()), None in values.values(), digest))
    return _Bound(agent_name, tuple(rules), client_facing, unknown)


def read_domain(root, *, expect):
    """Parse an immutable copy of a data-only pack under an expected hash."""
    from pathlib import Path
    from tempfile import TemporaryDirectory
    import tomllib
    from kognita.packs.catalog import content_hash, read_pack_files, _load_directory
    files = read_pack_files(Path(root))
    if content_hash(files) != expect:
        raise PackError("Control pack digest mismatch")
    meta = tomllib.loads(files["pack.toml"].decode("utf-8"))
    if any(key in meta for key in ("clients", "products", "stamp_time")):
        raise PackError("Domain packs cannot supply facts")
    if not isinstance(meta.get("facts"), dict):
        raise PackError("Domain fact declarations required")
    with TemporaryDirectory() as directory:
        for relative, data in files.items():
            path = Path(directory) / relative
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(data)
        pack = _load_directory(Path(directory), origin="domain", clock=None, rule_overlays=())
        return Domain(meta.get("ontology"), replace(pack, root=Path(root)), meta["facts"])
