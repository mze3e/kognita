"""Decide whether an authenticated tool host's reply may reach the agent.

The host's label is a floor. The ceiling comes from the approved deployment
and the run, never from the caller or the host.
"""
from __future__ import annotations

import re
import unicodedata

from kognita.classify import most_sensitive
from kognita.envelope import Check
from kognita.vocabulary import CheckResult, Classification, at_or_below

_UNREADABLE = re.compile("[\x00-\x08\x0b\x0e-\x1f\x7f-\x9f\ufffd]")
_FIELDS = {"content", "structuredContent", "isError", "_meta"}


def _strings(value, depth=0):
    if depth > 32:
        raise ValueError("nested too deeply")
    if isinstance(value, dict):
        for key, item in value.items():
            yield str(key)
            yield from _strings(item, depth + 1)
    elif isinstance(value, list):
        for item in value:
            yield from _strings(item, depth + 1)
    elif value is not None and not isinstance(value, bool):
        yield str(value)


def _readable(result) -> str:
    """Every string of a text reply, or ValueError for anything else."""
    if set(result) - _FIELDS or not isinstance(result.get("content"), list):
        raise ValueError("unsupported reply")
    for item in result["content"]:
        if (not isinstance(item, dict) or set(item) != {"type", "text"}
                or item["type"] != "text" or not isinstance(item["text"], str)):
            raise ValueError("unsupported content")
    text = "\n".join(_strings({key: value for key, value in result.items() if key != "_meta"}))
    if _UNREADABLE.search(text):
        raise ValueError("binary content")
    return text


def _declared(result) -> Classification | None:
    meta = result.get("_meta")
    host = meta.get("kognita") if isinstance(meta, dict) else None
    if not isinstance(host, dict) or "classification" not in host:
        return None
    return Classification(host["classification"])


def _delivery_checks(result, classifier, *, client_data, run_ceiling) -> list[Check]:
    """Failing checks for a reply that must be withheld. No content is cited."""
    try:
        text = _readable(result)
        declared = _declared(result)
    except (ValueError, TypeError):
        return [_failed("S5-UNSUPPORTED-CONTENT")]
    plain = "".join(c for c in unicodedata.normalize("NFKC", text) if unicodedata.category(c) != "Cf")
    label = most_sensitive([classifier.classify(text, hint=declared),
                            classifier.classify(plain, hint=declared)])
    if not at_or_below(label, Classification.C2 if client_data else Classification.C1):
        return [_failed("S5-RESPONSE-CEILING")]
    if run_ceiling is not None and not at_or_below(label, run_ceiling):
        return [_failed("classification_ceiling")]
    return []


def _failed(citation: str) -> Check:
    return Check(check=citation if citation.startswith("S5") else "BUDGET",
                 regime="INTERNAL", result=CheckResult.FAIL, citation=citation)
