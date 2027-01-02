import json
import time

import pytest

from fixtures.agents import register
from kognita.canonical import canonical_json
from kognita.packs.activation import activate, active_domains, preview
from kognita.packs.catalog import PackError, content_hash, read_pack_files
from kognita.signing import _crypto
from test_packs import _pack_dir


@pytest.fixture
def review(tmp_path, monkeypatch, session, evidence):
    pytest.importorskip("cryptography")
    serialization, private, _ = _crypto()
    keys = {n: private.generate() for n in ("alice", "bob", "ａlice", "bot")}
    keys["alias"] = keys["alice"]
    monkeypatch.setenv("KOGNITA_CONTROL_DEPLOYMENT", "clinic")
    monkeypatch.setenv("KOGNITA_CONTROL_KEYS", json.dumps({
        n: k.public_key().public_bytes(serialization.Encoding.PEM,
            serialization.PublicFormat.SubjectPublicKeyInfo).decode() for n, k in keys.items()}))
    roots = {}
    expected = {}
    for name in ("clinic", "other"):
        _pack_dir(tmp_path, name, {"location": "YY"})
        roots[name] = tmp_path / "user" / name
        meta = roots[name] / "pack.toml"
        meta.write_text(meta.read_text() + 'ontology = "clinical"\n[facts]\nactor_location = "string"\n')
        expected[name] = content_hash(read_pack_files(roots[name]))
    expires = int(time.time()) + 600

    def sign(target, people=("alice", "bob")):
        message = canonical_json(preview(session, roots, target, expires=expires)).encode()
        return {name: keys[name].sign(message).hex() for name in people}

    def apply(target, signatures):
        return activate(session, roots, target, expires=expires, signatures=signatures, evidence=evidence)
    return roots, expected, sign, apply


def test_complete_set_replay_and_drift(session, review):
    roots, hashes, sign, apply = review
    target = {"clinic": hashes["clinic"]}
    with pytest.raises(PackError, match="collision"):
        sign(hashes)
    signed = sign(target)
    with pytest.raises(PackError, match="signatures"):
        apply({"other": hashes["other"]}, signed)
    apply(target, signed)
    session.commit()
    assert [d.name for d in active_domains(session, roots)] == ["clinical"]
    with pytest.raises(PackError, match="unavailable"):
        active_domains(session, {})
    apply({}, sign({}))
    session.rollback()
    assert active_domains(session, roots)
    apply({}, sign({}))
    session.commit()
    assert active_domains(session, roots) == ()
    with pytest.raises(PackError, match="signatures"):
        apply(target, signed)
    fresh = sign(target)
    (roots["clinic"] / "policy/location.yaml").write_text("changed")
    with pytest.raises(PackError, match="digest"):
        apply(target, fresh)


def test_independence_and_binding(session, review, monkeypatch):
    roots, hashes, sign, apply = review
    target = {"clinic": hashes["clinic"]}
    register(session, name="bot", owner_exec="owner")
    for names in (["alice"], ["alice", "alias"], ["alice", "ａlice"], ["alice", "bot"]):
        with pytest.raises(PackError, match="signatures"):
            apply(target, sign(target, names))
    signatures = sign(target)
    monkeypatch.setenv("KOGNITA_CONTROL_DEPLOYMENT", "other")
    with pytest.raises(PackError, match="signatures"):
        apply(target, signatures)
    with pytest.raises(PackError, match="expire"):
        preview(session, roots, target, expires=1)
    assert not active_domains(session, roots)


def test_replacement_requires_new_review_and_rechecks_active_digest(session, review):
    roots, hashes, sign, apply = review
    original = {"clinic": hashes["clinic"]}
    signed = sign(original)
    apply(original, signed)
    session.commit()
    path = roots["clinic"] / "policy/location.yaml"
    path.write_text(path.read_text().replace("YY", "ZZ"))
    with pytest.raises(PackError, match="digest"):
        active_domains(session, roots)
    updated = {"clinic": content_hash(read_pack_files(roots["clinic"]))}
    with pytest.raises(PackError, match="signatures"):
        apply(updated, signed)
    row = apply(updated, sign(updated))
    assert row.payload["change"]["before"]["clinic"]["content_hash"] == original["clinic"]
    assert row.payload["change"]["after"]["clinic"]["content_hash"] == updated["clinic"]
    assert active_domains(session, roots)
