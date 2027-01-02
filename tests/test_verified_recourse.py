from datetime import timedelta

import pytest
from sqlmodel import select

from kognita.assurance.recourse import Disposition, Handoff, Review, handoff, resolve
from kognita.assurance.reports import conformance_report
from kognita.assurance.trust import sign_record
from kognita.canonical import canonical_hash
from kognita.models import EvidenceEvent, Interaction, InteractionLink, utcnow
from kognita.signing import EvidenceSigner, _generate
from kognita.tools import Run
from kognita.vocabulary import EventType
from test_gateway_run_controls import PATH, _body, _setup


def _linked(session, evidence):
    gateway, _, headers = _setup(session, evidence)
    assert gateway.handle("POST", PATH, headers, _body("hello"), session=session, run=Run()).status == 200
    decision = session.exec(select(EvidenceEvent).where(
        EvidenceEvent.event_type == EventType.POLICY_DECISION)).first()
    session.add(Interaction(id="journey", client_id="123"))
    session.flush()
    session.add(InteractionLink(interaction_id="journey", correlation_id=decision.correlation_id))
    session.flush()
    return decision


def _case(decision):
    return Handoff(client_digest=canonical_hash('123'), complaint='a'*64, interaction_id='journey',
                   decision_sequence=decision.sequence, output='b'*64, model='c'*64, approver='d'*64,
                   reviewer='reviewer', system='cases')


def test_linked_case(session, evidence, monkeypatch):
    import json
    decision = _linked(session, evidence)
    human, hp = _generate()
    machine, mp = _generate()
    name = 'dossier-agent'
    auth = dict(actor_id="Head of Research Ops", evidence=evidence)
    case = _case(decision)
    def enroll(system):
        monkeypatch.setenv("KOGNITA_RECOURSE_KEYS", json.dumps({name: {
            "reviewers": {"reviewer": hp.decode()}, "systems": {"cases": system.decode()}}}))
    monkeypatch.delenv("KOGNITA_RECOURSE_KEYS", raising=False)
    with pytest.raises(ValueError, match='enrollment'):
        handoff(session, name, case, **auth)
    enroll(hp)
    with pytest.raises(ValueError, match='enrollment'):
        handoff(session, name, case, **auth)
    enroll(mp)
    for role in ('HEAD OF RESEARCH OPS', 'dossier-agent', 'ｒeviewer', 'alice'):
        with pytest.raises(ValueError, match='independent'):
            handoff(session, name, case.model_copy(update={'system': role}), **auth)
    journey = session.get(Interaction, 'journey')
    journey.client_id = '456'
    session.flush()
    with pytest.raises(ValueError, match='unlinked client'):
        handoff(session, name, case.model_copy(update={'client_digest': canonical_hash('456')}), **auth)
    journey.client_id = '123'
    session.flush()
    with pytest.raises(ValueError):
        handoff(session, name, case.model_copy(update={'reviewer': 'DOSSIER-AGENT'}), **auth)
    with pytest.raises(ValueError):
        handoff(session, name, case.model_copy(update={'interaction_id': 'missing'}), **auth)
    row = handoff(session, name, case, **auth)
    def status():
        return conformance_report(session, name, 'RBI-RAAI')['grievances'][0]['status']
    assert status() == 'unknown'
    at = utcnow()
    fields = dict(client_digest=case.client_digest, issued_at=at, expires_at=at + timedelta(hours=1),
                  complaintOf=case.complaint, complaintResolution='corrected', reviewedAt=at)
    review = sign_record(Review(issuer='reviewer', handoff_hash=row.event_hash,
                         reason='e'*64, correction='f'*64, **fields), EvidenceSigner(human))
    result = Disposition(issuer='cases', review_hash=canonical_hash(review), **fields)
    enroll(_generate()[1])
    with pytest.raises(ValueError, match='changed enrollment'):
        resolve(session, name, review, sign_record(result, EvidenceSigner(machine)), **auth)
    enroll(mp)
    for change in ({'client_digest': canonical_hash('456')}, {'expires_at': at + timedelta(days=36500)},
                   {'redress_minor': 10}, {'complaintOf': '1'*64},
                   {'review_hash': '2'*64}, {'complaintResolution': 'overridden'}):
        with pytest.raises(ValueError):
            resolve(session, name, review, sign_record(result.model_copy(update=change),
                    EvidenceSigner(machine)), **auth)
    with pytest.raises(ValueError):
        resolve(session, name, review, sign_record(result, EvidenceSigner(human)), **auth)
    assert status() == 'unknown'
    resolve(session, name, review, sign_record(result, EvidenceSigner(machine)), **auth)
    assert status() == 'verified'
    assert 'grievances' not in conformance_report(session, name, 'ESMA')
    with pytest.raises(ValueError, match="already resolved"):
        resolve(session, name, review, sign_record(result, EvidenceSigner(machine)), **auth)
    with pytest.raises(ValueError, match="already registered"):
        handoff(session, name, case, **auth)


@pytest.fixture
def filed(session, evidence, monkeypatch):
    """One registered complaint with both institutional keys enrolled."""
    import json
    from types import SimpleNamespace
    decision = _linked(session, evidence)
    (human, hp), (machine, mp) = _generate(), _generate()
    monkeypatch.setenv("KOGNITA_RECOURSE_KEYS", json.dumps({"dossier-agent": {
        "reviewers": {"reviewer": hp.decode()}, "systems": {"cases": mp.decode()}}}))
    case = _case(decision)
    auth = dict(actor_id="Head of Research Ops", evidence=evidence)
    row = handoff(session, "dossier-agent", case, **auth)
    at = utcnow()

    def close(review=None, result=None, digest=row.event_hash, **who):
        times = dict(issued_at=at, expires_at=at + timedelta(days=30), reviewedAt=at)
        common = dict(client_digest=case.client_digest, complaintOf=case.complaint,
                      complaintResolution='corrected', **times)
        signed = sign_record(Review(**{**dict(issuer='reviewer', handoff_hash=digest, reason='e'*64,
                                              correction='f'*64), **common, **(review or {})}), EvidenceSigner(human))
        answer = sign_record(Disposition(**{**dict(issuer='cases', review_hash=canonical_hash(signed)),
                                            **common, **(result or {})}), EvidenceSigner(machine))
        return resolve(session, "dossier-agent", signed, answer, **{**auth, **who})
    return SimpleNamespace(decision=decision, case=case, row=row, at=at, close=close, auth=auth)


def test_review_must_match_the_complaint(filed):
    for change in ({'client_digest': '9'*64}, {'complaintOf': '9'*64}):
        with pytest.raises(ValueError, match='matching disposition'):
            filed.close(review=change)
    filed.close()


def test_events_must_follow_the_handoff_in_order(filed):
    second = timedelta(seconds=1)
    early, at = filed.row.recorded_at.astimezone(filed.at.tzinfo) - second, filed.at
    for review, result in (
        ({'reviewedAt': early}, {'reviewedAt': early}),           # reviewed before the handoff
        ({'issued_at': at - second}, None),                        # signed before it was reviewed
        (None, {'issued_at': at - second}),                        # confirmed before it was signed
        (None, {'reviewedAt': at - timedelta(microseconds=1)}),    # different review times
        ({'expires_at': at + timedelta(days=30, seconds=1)}, None),
    ):
        with pytest.raises(ValueError, match='matching disposition'):
            filed.close(review, result)
    filed.close()


def test_redress_needs_a_currency(filed):
    with pytest.raises(ValueError, match='matching disposition'):
        filed.close(result={'redress_minor': 1})
    filed.close(result={'redress_minor': 1, 'currency': 'SGD'})


def test_resolution_needs_a_known_handoff_and_its_owner(session, filed):
    from kognita.registry import get
    with pytest.raises(ValueError, match='unknown handoff'):
        filed.close(digest='9'*64)
    with pytest.raises(ValueError, match='missing handoff'):
        resolve(session, "dossier-agent", {}, {}, **filed.auth)
    get(session, "dossier-agent").owner_exec = "successor"
    session.flush()
    with pytest.raises(ValueError, match='changed owner'):
        filed.close(actor_id="successor")


def test_decision_link_is_required(session, filed):
    link = session.exec(select(InteractionLink).where(InteractionLink.interaction_id == 'journey')).one()
    link.correlation_id = 'elsewhere'
    session.flush()
    with pytest.raises(ValueError, match='unlinked decision'):
        filed.close()
    link.correlation_id = filed.decision.correlation_id
    session.flush()
    other = filed.case.model_copy(update={'complaint': '8'*64})
    for change in ({'decision_sequence': 10**6}, {'client_digest': '9'*64}, {'interaction_id': 'missing'}):
        with pytest.raises(ValueError, match='unlinked decision'):
            handoff(session, "dossier-agent", other.model_copy(update=change), **filed.auth)
    journey = session.get(Interaction, 'journey')
    journey.client_id = ' '
    session.flush()
    with pytest.raises(ValueError, match='unlinked decision'):
        handoff(session, "dossier-agent", other.model_copy(update={'client_digest': canonical_hash(' ')}), **filed.auth)


def test_roles_are_distinct_people(session, filed):
    other = filed.case.model_copy(update={'complaint': '8'*64})
    for change in ({'reviewer': 'cases'}, {'system': 'Reviewer'}, {'system': ' '}, {'reviewer': 'alice'}):
        with pytest.raises(ValueError, match='independent reviewer and case system'):
            handoff(session, "dossier-agent", other.model_copy(update=change), **filed.auth)


def test_another_agents_decision_cannot_be_used(session, evidence, filed, monkeypatch):
    import json
    import os
    from fixtures.agents import register
    register(session, name="other-agent", owner_exec="Head of Research Ops")
    keys = json.loads(os.environ["KOGNITA_RECOURSE_KEYS"])
    monkeypatch.setenv("KOGNITA_RECOURSE_KEYS", json.dumps({"other-agent": keys["dossier-agent"]}))
    with pytest.raises(ValueError, match='unlinked decision'):
        handoff(session, "other-agent", filed.case, **filed.auth)
