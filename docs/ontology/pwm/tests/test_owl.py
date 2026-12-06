"""pwm.owl is a deterministic RDF/XML serialization of pwm.ttl."""
from pathlib import Path

from rdflib import Graph

BASE = Path(__file__).resolve().parents[1]


def test_pwm_owl_is_graph_isomorphic_to_pwm_ttl():
    ttl = Graph().parse(BASE / "pwm.ttl", format="turtle")
    owl = Graph().parse(BASE / "pwm.owl", format="xml")
    assert len(ttl) == len(owl)
    assert ttl.isomorphic(owl)


def test_pwm_owl_is_written_deterministically_by_the_build(tmp_path):
    import importlib.util

    spec = importlib.util.spec_from_file_location("pwm_build", BASE / "tools" / "build.py")
    builder = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(builder)
    first = tmp_path / "a.owl"
    second = tmp_path / "b.owl"
    graph = Graph().parse(BASE / "pwm.ttl", format="turtle")
    builder.write_owl(graph, first)
    builder.write_owl(graph, second)
    assert first.read_bytes() == second.read_bytes()
    assert first.read_bytes() == (BASE / "pwm.owl").read_bytes()
