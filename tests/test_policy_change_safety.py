"""A refused change alters nothing, one instant has one hash, and a 503 says why."""
import hashlib
import logging
from datetime import datetime, timedelta, timezone

import pytest

from kognita import cli
from kognita.db import create_all, make_engine, session_scope
from kognita.evidence import EvidenceWriter
from kognita.models import Policy, as_utc, policy_content_hash
from kognita.policy import policies_from_session
from kognita.vocabulary import ActorType, EventType

RULE = """id: region
regime: INTERNAL
rule_type: ATTRIBUTE_ALLOWLIST
citation: house rule
effective_from: 2026-01-01T00:00:00+08:00
rule:
  allow:
    region: [{allowed}]
"""
SCENARIOS = """rule: region
scenarios:
  - name: "Singapore is allowed"
    given:
      principal: alice
      purpose: ACCESS
      tool: read_record
      attributes:
        region: SG
    when:
      tool: read_record
    then:
      decision: ALLOW
      cites: region
"""


@pytest.fixture()
def policy(tmp_path):
    directory = tmp_path / "policy"
    directory.mkdir()
    (directory / "region.yaml").write_text(RULE.format(allowed="SG"))
    (directory / "region.scenarios.yaml").write_text(SCENARIOS)
    db = tmp_path / "k.db"
    assert cli.main(["policy", "load", str(directory), "--db", str(db)]) == 0
    change = tmp_path / "change.md"
    change.write_text("## MODIFIED\n" + RULE.format(allowed="SG, HK"))
    return directory, str(db), change


def tree(directory):
    return {str(p.relative_to(directory)): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted(directory.rglob("*")) if p.is_file()}


def allowed(db):
    engine = make_engine(db)
    with session_scope(engine) as session:
        return policies_from_session(session).rules[0].rule["allow"]["region"]


def apply(policy):
    directory, db, change = policy
    return cli.main(["policy", "load", str(change), "--policy", str(directory), "--db", db])


def test_a_change_the_store_refuses_leaves_the_files_and_can_be_retried(policy, monkeypatch, capsys):
    directory, db, _ = policy
    before = tree(directory)
    real = EvidenceWriter.emit

    def refuse(self, *args, **kwargs):
        raise ValueError("T1: unsigned write would break a signed chain")

    monkeypatch.setattr(EvidenceWriter, "emit", refuse)
    assert apply(policy) != 0
    assert "could not be recorded" in capsys.readouterr().err
    assert tree(directory) == before
    assert not (directory / "archive").exists()
    assert allowed(db) == ["SG"]
    monkeypatch.setattr(EvidenceWriter, "emit", real)
    assert apply(policy) == 0
    assert allowed(db) == ["SG", "HK"]
    assert [p.name for p in (directory / "archive").iterdir()][0].endswith("-change.md")


def test_a_directory_that_cannot_be_written_leaves_the_store_and_the_files(policy, monkeypatch):
    from kognita import policy as language
    directory, db, _ = policy
    before = tree(directory)

    def full(*args, **kwargs):
        raise OSError("no space left on device")

    monkeypatch.setattr(language, "archive_change", full)
    with pytest.raises(OSError, match="no space"):
        apply(policy)
    assert tree(directory) == before
    assert allowed(db) == ["SG"]


def test_a_failed_commit_puts_the_files_back(policy, monkeypatch):
    from sqlmodel import Session
    directory, db, _ = policy
    before = tree(directory)

    def fail(self):
        raise RuntimeError("commit failed")

    monkeypatch.setattr(Session, "commit", fail)
    with pytest.raises(RuntimeError, match="commit failed"):
        apply(policy)
    monkeypatch.undo()
    assert tree(directory) == before
    assert not (directory / "archive").exists()
    assert allowed(db) == ["SG"]


def test_a_file_edited_during_the_load_is_not_overwritten(policy, monkeypatch, capsys):
    directory, db, _ = policy
    real = cli.compile_rules

    def edit(*args, **kwargs):
        (directory / "region.yaml").write_text(RULE.format(allowed="JP"))
        return real(*args, **kwargs)

    monkeypatch.setattr(cli, "compile_rules", edit)
    assert apply(policy) != 0
    assert "changed during the load" in capsys.readouterr().err
    assert (directory / "region.yaml").read_text() == RULE.format(allowed="JP")
    assert allowed(db) == ["SG"]
    assert not (directory / "archive").exists()


@pytest.mark.parametrize("at", ["before", "after"])
def test_an_edit_near_a_failed_load_is_kept(policy, monkeypatch, at):
    """Someone edits a file, and adds one, before the read ends or after this load wrote."""
    directory, db, change = policy
    mine = RULE.format(allowed="JP")

    def edit():
        (directory / "region.yaml").write_text(mine)
        (directory / "notes.yaml").write_text("rules: []")

    if at == "before":
        real = cli.read_change
        monkeypatch.setattr(cli, "read_change", lambda path: edit() or real(path))
        assert apply(policy) != 0
    else:
        from sqlmodel import Session

        def fail(self):
            edit()
            raise RuntimeError("commit failed")
        monkeypatch.setattr(Session, "commit", fail)
        with pytest.raises(RuntimeError, match="commit failed"):
            apply(policy)
        monkeypatch.undo()
    assert (directory / "region.yaml").read_text() == mine
    assert (directory / "notes.yaml").exists()
    assert not (directory / "archive").exists()
    assert allowed(db) == ["SG"]


def test_a_single_policy_file_with_any_name_is_put_back(policy, monkeypatch):
    from sqlmodel import Session
    directory, db, change = policy
    single = directory / "current.policy"
    (directory / "region.yaml").rename(single)
    single.chmod(0o640)
    before = tree(directory)

    def fail(self):
        raise RuntimeError("commit failed")

    with monkeypatch.context() as broken:
        broken.setattr(Session, "commit", fail)
        with pytest.raises(RuntimeError, match="commit failed"):
            apply((single, db, change))
    assert tree(directory) == before
    assert apply((single, db, change)) == 0
    assert "HK" in single.read_text() and single.stat().st_mode & 0o777 == 0o640
    assert not [p for p in directory.iterdir() if p.name.endswith(".tmp")]


def test_an_output_error_after_the_commit_keeps_the_new_files(policy, monkeypatch):
    directory, db, _ = policy
    monkeypatch.setattr(cli, "rule_owners", lambda *a, **k: {"region": "some-pack"})

    def closed(*args, **kwargs):
        raise BrokenPipeError("stdout")

    monkeypatch.setattr("builtins.print", closed)
    with pytest.raises(BrokenPipeError):
        apply(policy)
    monkeypatch.undo()
    assert allowed(db) == ["SG", "HK"]
    assert "HK" in (directory / "region.yaml").read_text()
    assert (directory / "archive").is_dir()


@pytest.mark.parametrize("limit, window, inside", [
    ("per_hour", timedelta(hours=1), False), ("per_minute", timedelta(minutes=1), False),
    ("max_daily_actions", timedelta(hours=1), True),
])
def test_a_rolling_window_that_opens_at_midnight_excludes_that_instant(limit, window, inside):
    from types import SimpleNamespace
    from kognita._limits import _checks
    from kognita.envelope import Envelope
    midnight = datetime(2026, 3, 2, tzinfo=timezone.utc)
    radius = {"execution_authority": "execute", limit: 1}
    snapshot = SimpleNamespace(agents={"a": SimpleNamespace(name="a", tool_allowlist={}, blast_radius=radius)},
                               _usage={"a": ((midnight, (), 0, "earlier", False),)})
    checks = _checks(Envelope(principal="p", purpose="x", tool="t", agent_name="a"), snapshot, midnight + window)
    name = {"per_hour": "S4-PER-HOUR", "per_minute": "S4-PER-MINUTE", "max_daily_actions": "S4-DAILY-ACTIONS"}[limit]
    assert [c.result.value for c in checks if c.check == name] == (["fail"] if inside else ["pass"])


def test_one_instant_has_one_hash_before_and_after_it_is_stored(tmp_path):
    singapore = timezone(timedelta(hours=8))
    start = datetime(2026, 1, 1, tzinfo=singapore)
    assert as_utc(start).isoformat() == "2025-12-31T16:00:00+00:00"
    row = Policy(regime="INTERNAL", rule_type="ATTRIBUTE_ALLOWLIST", citation="house rule",
                 rule={"allow": {"region": ["SG"]}}, effective_from=start)
    unsaved = policy_content_hash(row)
    engine = make_engine(str(tmp_path / "k.db"))
    create_all(engine)
    with session_scope(engine) as session:
        session.add(row)
        session.commit()
        session.expire_all()
        assert policy_content_hash(session.get(Policy, row.id)) == unsaved


def test_a_day_limit_starts_at_utc_midnight_for_any_time_zone(tmp_path):
    from kognita._limits import _usage_start
    at = datetime(2026, 3, 2, 3, 0, tzinfo=timezone(timedelta(hours=8)))  # 1 March 19:00 UTC
    assert _usage_start(at) == datetime(2026, 3, 1, tzinfo=timezone.utc)
    assert _usage_start(at) == _usage_start(at.astimezone(timezone.utc))


class _Invalid(ValueError):
    """Stands for a validation error, which quotes its input."""


@pytest.mark.parametrize("cause, said", [
    (_Invalid("T1: client S1234567D"), "_Invalid"),
    (ValueError("T1: unsigned write would break a signed chain"), "T1: unsigned write would break a signed chain"),
    (ValueError("could not parse 'client S1234567D'"), "ValueError"),
])
def test_a_503_tells_the_operator_why_and_never_the_caller(tmp_path, caplog, cause, said):
    from kognita.exceptions import evidence_failure
    from kognita.gateway import Gateway, ClientConfiguration
    engine = make_engine(str(tmp_path / "k.db"))
    create_all(engine)

    class Down(EvidenceWriter):
        def emit(self, *args, **kwargs):
            raise cause

    calls = []
    gateway = Gateway(engine=engine, evidence=Down(engine), upstream="http://127.0.0.1:9",
                        client=ClientConfiguration(principal="alice", purpose="COLLABORATION"),
                        transport=lambda *a: calls.append(a) or (200, {}, b"{}"))
    with caplog.at_level(logging.ERROR, logger="kognita"):
        response = gateway.handle("POST", "/v1/chat/completions", {},
                                  b'{"model":"m","messages":[{"role":"user","content":"hello"}]}')
    assert response.status == 503 and calls == []
    assert said not in response.body.decode()
    assert evidence_failure(cause) == said
    assert any(said in record.getMessage() for record in caplog.records)
    assert "S1234567D" not in caplog.text
