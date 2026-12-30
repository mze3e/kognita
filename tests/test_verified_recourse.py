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


def test_linked_case(session, evidence, monkeypatch):
    import json
    gateway, _, headers = _setup(session, evidence)
    assert gateway.handle("POST", PATH, headers, _body("hello"), session=session, run=Run()).status == 200
    decision = session.exec(select(EvidenceEvent).where(
        EvidenceEvent.event_type == EventType.POLICY_DECISION)).first()
    session.add(Interaction(id="journey", client_id="123"))
    session.flush()
    session.add(InteractionLink(interaction_id="journey", correlation_id=decision.correlation_id))
    session.flush()
    human, hp = _generate()
    machine, mp = _generate()
    name = 'dossier-agent'
    auth = dict(actor_id="Head of Research Ops", evidence=evidence)
    case = Handoff(client_digest=canonical_hash('123'), complaint='a'*64, interaction_id='journey', decision_sequence=decision.sequence,
                   output='b'*64, model='c'*64, approver='d'*64, reviewer='reviewer',
                   system='cases')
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
