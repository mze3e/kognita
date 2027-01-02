"""Opt-in latency characterization using only the local managed clinic fixture."""
from statistics import median
from time import perf_counter_ns

from kognita.envelope import Envelope
from kognita.governance import decide, load_snapshot
from kognita.packs.ingress import enroll
from kognita.vocabulary import CheckResult, EventType
from test_domain_activation import review  # noqa: F401
from test_domain_ingress import managed  # noqa: F401


def test_managed_history(engine, session, evidence, managed):
    enroll(engine, managed.ingress())
    request = Envelope("alice", "P", "read")
    previous = 0
    for total in (0, 100, 1000):
        for i in range(previous, total):
            evidence.emit(session, correlation_id=f"history-{i}", event_type=EventType.TOOL_CALL,
                          actor_id="synthetic", payload={"tool": "fixture"})
        session.commit()
        previous = total
        samples = []
        for i in range(22):
            start = perf_counter_ns()
            result = decide(request, load_snapshot(session), purposes=["P"])
            elapsed = (perf_counter_ns() - start) / 1e6
            assert any(c.check == "DOMAIN:location" and c.result == CheckResult.PASS
                       for c in result.checks)
            if i >= 2:
                samples.append(elapsed)
        print(f"added_events={total} n=20 median_ms={median(samples):.3f} "
              f"p95_ms={sorted(samples)[18]:.3f}")
