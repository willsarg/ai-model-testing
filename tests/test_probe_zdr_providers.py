"""Offline unit tests for probe_zdr_providers.py's classification and
resume logic. No network calls."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

MODULE_PATH = Path(
    "/Users/will/Documents/Github/local/openrouter_testing/benchmarks/2026-07-05/"
    "probe_zdr_providers.py"
)


@pytest.fixture()
def mod():
    spec = importlib.util.spec_from_file_location("probe_zdr_providers", MODULE_PATH)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def test_classify_none_error_is_ok(mod):
    assert mod.classify(None) == "ok"


def test_classify_404_is_blocked(mod):
    assert mod.classify("HTTP 404") == "blocked"


def test_classify_429_is_rate_limited(mod):
    assert mod.classify("HTTP 429") == "rate_limited"


def test_classify_other_http_status_is_error(mod):
    assert mod.classify("HTTP 500") == "error"
    assert mod.classify("HTTP 400") == "error"


def test_classify_transport_error_is_error(mod):
    assert mod.classify("TimeoutError('timed out')") == "error"


def test_classify_malformed_http_status_is_error(mod):
    assert mod.classify("HTTP") == "error"


def test_probe_endpoint_retries_once_on_rate_limit_and_recovers(mod, monkeypatch):
    calls = []

    def fake_probe_once(client, model, endpoint):
        calls.append((model, endpoint))
        if len(calls) == 1:
            return "rate_limited", "HTTP 429", 0.0, endpoint.split("/")[0]
        return "ok", None, 0.0001, endpoint.split("/")[0]

    monkeypatch.setattr(mod, "probe_once", fake_probe_once)
    monkeypatch.setattr(mod.time, "sleep", lambda s: None)

    result = mod.probe_endpoint(None, "m", "prov/tag", retry_delay=1)

    assert len(calls) == 2
    assert result["status"] == "ok"
    assert result["status_code"] is None
    assert result["cost"] == 0.0001


def test_probe_endpoint_stays_rate_limited_if_retry_also_fails(mod, monkeypatch):
    monkeypatch.setattr(mod, "probe_once", lambda client, model, endpoint: ("rate_limited", "HTTP 429", 0.0, "prov"))
    monkeypatch.setattr(mod.time, "sleep", lambda s: None)

    result = mod.probe_endpoint(None, "m", "prov/tag", retry_delay=1)

    assert result["status"] == "rate_limited"


def test_probe_endpoint_does_not_retry_a_clean_block(mod, monkeypatch):
    calls = []

    def fake_probe_once(client, model, endpoint):
        calls.append(1)
        return "blocked", "HTTP 404", 0.0, "prov"

    monkeypatch.setattr(mod, "probe_once", fake_probe_once)
    monkeypatch.setattr(mod.time, "sleep", lambda s: (_ for _ in ()).throw(AssertionError("should not sleep/retry a clean block")))

    result = mod.probe_endpoint(None, "m", "prov/tag", retry_delay=1)

    assert len(calls) == 1
    assert result["status"] == "blocked"


def test_probe_endpoint_does_not_retry_when_retry_delay_is_zero(mod, monkeypatch):
    calls = []

    def fake_probe_once(client, model, endpoint):
        calls.append(1)
        return "rate_limited", "HTTP 429", 0.0, "prov"

    monkeypatch.setattr(mod, "probe_once", fake_probe_once)

    result = mod.probe_endpoint(None, "m", "prov/tag", retry_delay=0)

    assert len(calls) == 1
    assert result["status"] == "rate_limited"


def test_already_probed_filters_out_all_by_default(mod, monkeypatch):
    class FakeCursor:
        def fetchall(self):
            return [("m1", "e1", "ok"), ("m2", "e2", "rate_limited"), ("m3", "e3", "blocked")]

    class FakeCon:
        def execute(self, *a, **k):
            return FakeCursor()

    done = mod.already_probed(FakeCon(), recheck_rate_limited=False)
    assert set(done) == {("m1", "e1"), ("m2", "e2"), ("m3", "e3")}


def test_already_probed_excludes_rate_limited_when_rechecking(mod):
    class FakeCursor:
        def fetchall(self):
            return [("m1", "e1", "ok"), ("m2", "e2", "rate_limited"), ("m3", "e3", "blocked")]

    class FakeCon:
        def execute(self, *a, **k):
            return FakeCursor()

    done = mod.already_probed(FakeCon(), recheck_rate_limited=True)
    assert set(done) == {("m1", "e1"), ("m3", "e3")}
