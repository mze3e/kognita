"""Apply the managed domain set to every decision made on one engine.

The host enrolls once per process, before it serves. From then on each policy
snapshot carries the signed active set, so the gateway, the MCP proxy, tools,
retrieval and approval resume apply it without calling ``bind_domains``.

The request cannot select a domain. A workload narrows the set only through its
host registration, and only while its credential is live. Any failure to read
the set or to resolve the client refuses the decision.
"""
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field, replace
from types import MappingProxyType
from typing import Any

from sqlmodel import select

from kognita.credentials import _digest
from kognita.envelope import Check
from kognita.governance import _DOMAIN_INGRESS
from kognita.models import _WorkloadCredential
from kognita.packs.activation import active_domains
from kognita.packs.catalog import PackError
from kognita.packs.scope import _bind
from kognita.vocabulary import CheckResult


@dataclass(frozen=True)
class ClientScope:
    """What the host knows about one client. ``domains=None`` selects every control."""
    domains: tuple[str, ...] | None = None
    facts: Mapping[str, Any] = field(default_factory=dict)
    client_facing: bool = True


@dataclass(frozen=True)
class DomainIngress:
    """Host-owned enrollment.

    ``resolve(clients, envelope)`` returns a :class:`ClientScope`. ``clients``
    holds the client of the live delegation and any client the call names. It is
    empty when neither names one. Arguments inside
    ``envelope`` come from the caller and must not be used as facts.
    """
    roots: Mapping[str, Any]
    resolve: Callable[..., ClientScope]
    registrations: Mapping[str, tuple[str, ...]] = field(default_factory=dict)
    triggers: Mapping[str, tuple[str, ...]] = field(default_factory=dict)

    def __post_init__(self):
        if not callable(self.resolve):
            raise PackError("A host client resolver is required")
        for name in ("roots", "registrations", "triggers"):
            object.__setattr__(self, name, MappingProxyType(dict(getattr(self, name))))

    def __call__(self, session, agents, authority):
        try:
            active = active_domains(session, self.roots)
        except Exception:
            active = None
        live = {}
        for name, digest in session.exec(select(_WorkloadCredential.agent_name, _WorkloadCredential.digest).where(
                _WorkloadCredential.agent_name.in_(list(agents)), _WorkloadCredential.revoked == False)):  # noqa: E712
            live.setdefault(name, set()).add(digest)
        clients = {row[0]: row[3].get("client") for row in authority if row[1] == "delegation"}
        return _Ingress(self, active, live, clients)


@dataclass(frozen=True)
class _Ingress:
    host: DomainIngress
    active: tuple | None
    live: Mapping[str, set]
    delegated: Mapping[str, str | None]
    held: str | None = None

    def resumed(self, digest):
        return replace(self, held=digest)

    def checks(self, envelope, at):
        if self.active is None:
            return [_refused("DOMAIN-UNAVAILABLE")]
        if not self.active:
            return []  # Every control was withdrawn, or none was ever activated.
        agent = envelope.agent_name
        if agent is not None:
            secret = envelope.context.get("_agent_credential")
            digest = _digest(secret) if isinstance(secret, str) and secret else self.held
            if digest not in self.live.get(agent, ()):
                return [_refused("DOMAIN-IDENTITY")]
        try:
            effective = envelope.context.get("_effective_subjects") or {}
            clients = {*(effective.get("client") or ()), self.delegated.get(envelope.delegation_id)} - {None}
            scope = self.host.resolve(tuple(sorted(clients)), envelope)
            if not isinstance(scope, ClientScope):
                raise PackError("Invalid client scope")
            # A request names its own trigger, so every registered trigger contributes.
            others = ([self.host.registrations.get(agent)] if agent is not None
                      else list(self.host.triggers.values()) or [None])
            return _bind(self.active, [scope.domains, *others], scope.facts,
                         scope.client_facing, agent).checks(envelope, at)
        except Exception:
            return [_refused("DOMAIN-UNAVAILABLE")]


def _refused(label):
    return Check(check=label, regime="INTERNAL", citation=label, result=CheckResult.FAIL)


def enroll(engine, ingress: DomainIngress) -> None:
    """Enroll one engine for the life of the process. A second enrollment is refused."""
    if not isinstance(ingress, DomainIngress):
        raise PackError("Invalid domain ingress")
    if _DOMAIN_INGRESS.setdefault(engine.dialect, ingress) is not ingress:
        raise PackError("Domain ingress is already enrolled")


__all__ = ["ClientScope", "DomainIngress", "enroll"]
