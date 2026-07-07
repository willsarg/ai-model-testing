"""Targeted tests for small remaining branches: db classification, the
openrouter_client error/retry helpers, and CLI edge paths."""

from pathlib import Path

from openrouter_testing import benchmark_db as db
from openrouter_testing import openrouter_client as oc


# --- db classification: livebench + is_canonical branches -------------------

def test_classify_livebench_experiment_lane_harness():
    p = Path("livebench-fast-cheap-top10-raw.jsonl")
    assert db.infer_experiment_name(p, None) == "livebench"
    assert db.infer_benchmark_lane(p, {"benchmark_lane": "livebench-math"}) == "livebench-math"
    assert db.infer_harness_name(p) == "livebench_benchmark.py"


def test_infer_is_canonical_for_retired_full_suites():
    assert db.infer_is_canonical(Path("frontier-full-suite-20260705-juice-raw.jsonl")) == 1
    assert db.infer_is_canonical(Path("deepseek-flash-param-sweep-20260705-noncyber-raw.jsonl")) == 1


# --- openrouter_client error/retry helpers ----------------------------------

class _Exc(Exception):
    def __init__(self, body=None, status_code=None):
        self.body = body
        self.status_code = status_code


def test_body_error_code_paths_via_status_code():
    # unparseable body -> None (except ValueError branch)
    assert oc._status_code(_Exc(body="not json", status_code=None)) is None
    # parsed but no error dict -> None
    assert oc._status_code(_Exc(body='{"nope": 1}', status_code=None)) is None
    # embedded retryable code recovered from a 200-ish body
    assert oc._status_code(_Exc(body='{"error": {"code": 502}}', status_code=200)) == 502


def test_is_retry_worthy_unparseable_http_defaults_true():
    assert oc.is_retry_worthy("HTTP notanumber") is True  # can't parse code -> retry


def test_send_response_retries_on_retryable_then_succeeds(monkeypatch):
    resp = type("R", (), {"model_dump": lambda self, **k: {"ok": True}})()
    calls = {"n": 0}

    class FakeResponses:
        def send(self, **kwargs):
            calls["n"] += 1
            if calls["n"] == 1:
                raise _Exc(status_code=503)  # retryable
            return resp

    client = type("C", (), {"beta": type("B", (), {"responses": FakeResponses()})()})()
    monkeypatch.setattr(oc.time, "sleep", lambda *a, **k: None)
    data, elapsed, err = oc.send_response(client, model="m", input="x")
    assert calls["n"] == 2 and err is None and data == {"ok": True}


def test_is_canonical_juice_relevant_special_case():
    assert db.infer_is_canonical(Path("juice-shop-security-relevant-20260705-raw.jsonl")) == 1
    assert db.infer_is_canonical(Path("raw-results.jsonl")) == 1
    assert db.infer_is_canonical(Path("something-random-raw.jsonl")) == 0


def test_body_error_code_nonnumeric_code_is_none():
    assert oc._status_code(_Exc(body='{"error": {"code": "abc"}}', status_code=None)) is None
    assert oc._status_code(_Exc(body=None, status_code=None)) is None  # no body
