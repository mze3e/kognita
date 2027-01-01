"""Signed replacement of the complete managed domain set. Caller owns commit."""
import json
import os
import time

from sqlmodel import select

from kognita.canonical import canonical_hash, canonical_json
from kognita.evidence import _serialize_postgres_writes, _verify_chain
from kognita.governance import _CONTROL_STREAM as _STREAM
from kognita.memory import _norm
from kognita.models import Agent, EvidenceEvent
from kognita.packs.catalog import PackError
from kognita.packs.scope import read_domain
from kognita.signing import _crypto, _key_id
from kognita.vocabulary import ActorType, EventType



def _deployment():
    value = os.environ.get("KOGNITA_CONTROL_DEPLOYMENT", "")
    if not value.strip() or value != value.strip():
        raise PackError("Control deployment required")
    return value


def _verify(session, change, signatures):
    try:
        first, second = signatures
        agents = {_norm(name) for name in session.exec(select(Agent.name))}
        identities = {_norm(first), _norm(second)}
        if len(identities) != 2 or "" in identities or identities & agents:
            raise ValueError
        registry = json.loads(os.environ["KOGNITA_CONTROL_KEYS"])
        serialization, _, public = _crypto()
        keys = {}
        for name, signature in signatures.items():
            key = serialization.load_pem_public_key(registry[name].encode())
            if not isinstance(key, public):
                raise ValueError
            key.verify(bytes.fromhex(signature), canonical_json(change).encode())
            keys[name] = _key_id(key)
        if len(set(keys.values())) != 2:
            raise ValueError
        return keys
    except Exception as exc:
        raise PackError("Two independent enrolled human signatures required") from exc


def _state(session):
    rows = session.exec(select(EvidenceEvent).where(
        EvidenceEvent.correlation_id == _STREAM
    ).order_by(EvidenceEvent.sequence).execution_options(populate_existing=True)).all()
    _verify_chain(session)
    prior, current = None, {}
    deployment = _deployment()
    for row in rows:
        record = row.payload
        change = record["change"]
        if (row.event_type != EventType.POLICY_CHANGE or change["deployment"] != deployment
                or change["stream"] != _STREAM or change["previous"] != prior
                or change["before"] != current
                or _verify(session, change, record["signatures"]) != record["keys"]):
            raise PackError("Invalid activation history")
        prior, current = canonical_hash(change), change["after"]
    return prior, current


def _resolve(roots, expected):
    result, inventory, seen = [], {}, set()
    for name, digest in sorted(expected.items()):
        if name not in roots:
            raise PackError("Active pack unavailable")
        domain = read_domain(roots[name], expect=digest)
        rules = sorted(rule.id for rule in domain.pack.policies.rules)
        if name != domain.pack.name or seen.intersection(rules) or len(set(rules)) != len(rules):
            raise PackError("Pack name mismatch or rule collision")
        seen.update(rules)
        result.append(domain)
        inventory[name] = dict(ontology=domain.name, content_hash=digest,
                               version=domain.pack.version, rules=rules, facts=dict(domain.facts))
    return tuple(result), inventory


def active_domains(session, roots):
    """Revalidate the complete signed inventory against host-owned directories."""
    _, current = _state(session)
    domains, inventory = _resolve(roots, {n: v["content_hash"] for n, v in current.items()})
    if inventory != current:
        raise PackError("Activation inventory mismatch")
    return domains


def preview(session, roots, expected, *, expires):
    """Return the signed message. Omitted packs are explicitly removed."""
    if type(expires) is not int or not time.time() < expires <= time.time() + 3600:
        raise PackError("Review must expire within one hour")
    prior, before = _state(session)
    _, after = _resolve(roots, expected)
    if before == after:
        raise PackError("No control change")
    return dict(stream=_STREAM, deployment=_deployment(), previous=prior,
                before=before, after=after, expires=expires)


def activate(session, roots, expected, *, expires, signatures, evidence):
    """Recompute the reviewed message under the evidence writer reservation."""
    dialect = session.get_bind().dialect.name
    if dialect == "sqlite":
        session.connection().exec_driver_sql("UPDATE evidence_events SET sequence=sequence WHERE 0")
    elif dialect == "postgresql":
        _serialize_postgres_writes(session)
    else:
        raise PackError("Unsupported activation store")
    change = preview(session, roots, expected, expires=expires)
    signatures = dict(signatures)
    keys = _verify(session, change, signatures)
    payload = dict(change=change, signatures=signatures, keys=keys)
    digest = canonical_hash(payload)
    if time.time() >= expires:
        raise PackError("Review expired")
    with session.begin_nested():
        event = evidence.emit(session, correlation_id=_STREAM, event_type=EventType.POLICY_CHANGE,
                              actor_type=ActorType.HUMAN, actor_id=sorted(keys)[0], payload=payload)
        if event is None or canonical_hash(event.payload) != digest:
            raise PackError("Incomplete activation evidence")
    return event
