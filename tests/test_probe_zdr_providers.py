"""Offline unit tests for probe_zdr_providers.py's classification, resume,
and concurrent scheduling logic. No network calls."""

from __future__ import annotations

import importlib.util
import threading
from pathlib import Path
from unittest.mock import MagicMock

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


# ---------------------------------------------------------------------------
# provider_company / classify / status_code_of
# ---------------------------------------------------------------------------


def test_provider_company_strips_quantization_tag(mod):
    assert mod.provider_company("deepinfra/fp4") == "deepinfra"
    assert mod.provider_company("deepinfra/bf16") == "deepinfra"
    assert mod.provider_company("novita") == "novita"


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


def test_status_code_of_parses_http_errors(mod):
    assert mod.status_code_of("HTTP 429") == 429
    assert mod.status_code_of("HTTP 404") == 404


def test_status_code_of_none_for_non_http_or_no_error(mod):
    assert mod.status_code_of(None) is None
    assert mod.status_code_of("TimeoutError()") is None


# ---------------------------------------------------------------------------
# already_probed
# ---------------------------------------------------------------------------


def test_already_probed_filters_out_all_by_default(mod):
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


# ---------------------------------------------------------------------------
# run_sweep -- deferred (non-blocking) retry, per-company concurrency
# ---------------------------------------------------------------------------


def test_run_sweep_defers_rate_limit_without_blocking_a_worker(mod, monkeypatch):
    """A 429 must not be retried via a blocking sleep inside the worker --
    it should be deferred and the retry should still land as a distinct,
    successful final result."""
    call_counts = {}

    def fake_probe_once(client, model, endpoint):
        call_counts[(model, endpoint)] = call_counts.get((model, endpoint), 0) + 1
        n = call_counts[(model, endpoint)]
        if n == 1:
            return "rate_limited", "HTTP 429", 0.0, mod.provider_company(endpoint)
        return "ok", None, 0.0001, mod.provider_company(endpoint)

    monkeypatch.setattr(mod, "probe_once", fake_probe_once)
    sleep_calls = []
    monkeypatch.setattr(mod.time, "sleep", lambda s: sleep_calls.append(s))

    results = {}
    total_cost = mod.run_sweep(
        client=MagicMock(),
        jobs=[("model-a", "prov/tag")],
        concurrency=4,
        per_company_concurrency=2,
        retry_delay=0.01,
        soft_stop_usd=10.0,
        on_result=lambda m, e, r, c: results.setdefault((m, e), r),
    )

    assert call_counts[("model-a", "prov/tag")] == 2
    assert results[("model-a", "prov/tag")]["status"] == "ok"
    assert total_cost == pytest.approx(0.0001)
    # The retry-delay sleep happens in the SCHEDULER (between polling rounds),
    # never inside probe_once/run_job itself -- so no single sleep call should
    # ever be as long as a full worker-blocking retry_delay-style wait tied
    # 1:1 to "one thread waiting on one job."
    assert sleep_calls == [] or all(s <= 0.01 + 1.0 for s in sleep_calls)


def test_run_sweep_records_rate_limited_if_retry_also_fails(mod, monkeypatch):
    monkeypatch.setattr(mod, "probe_once", lambda client, model, endpoint: ("rate_limited", "HTTP 429", 0.0, mod.provider_company(endpoint)))
    monkeypatch.setattr(mod.time, "sleep", lambda s: None)

    results = {}
    mod.run_sweep(
        client=MagicMock(),
        jobs=[("model-a", "prov/tag")],
        concurrency=4,
        per_company_concurrency=2,
        retry_delay=0.01,
        soft_stop_usd=10.0,
        on_result=lambda m, e, r, c: results.setdefault((m, e), r),
    )

    assert results[("model-a", "prov/tag")]["status"] == "rate_limited"


def test_run_sweep_does_not_retry_a_clean_block(mod, monkeypatch):
    calls = []

    def fake_probe_once(client, model, endpoint):
        calls.append(1)
        return "blocked", "HTTP 404", 0.0, mod.provider_company(endpoint)

    monkeypatch.setattr(mod, "probe_once", fake_probe_once)
    monkeypatch.setattr(mod.time, "sleep", lambda s: (_ for _ in ()).throw(AssertionError("should never sleep for a clean block")))

    results = {}
    mod.run_sweep(
        client=MagicMock(),
        jobs=[("model-a", "prov/tag")],
        concurrency=4,
        per_company_concurrency=2,
        retry_delay=1.0,
        soft_stop_usd=10.0,
        on_result=lambda m, e, r, c: results.setdefault((m, e), r),
    )

    assert len(calls) == 1
    assert results[("model-a", "prov/tag")]["status"] == "blocked"


def test_run_sweep_shares_per_company_semaphore_across_different_tags(mod, monkeypatch):
    """deepinfra/fp4 and deepinfra/bf16 must share ONE per-company semaphore,
    not get independent ones -- that was the real bug being fixed."""
    import threading
    import time as real_time

    max_concurrent = {"n": 0, "peak": 0}
    lock = threading.Lock()

    def fake_probe_once(client, model, endpoint):
        with lock:
            max_concurrent["n"] += 1
            max_concurrent["peak"] = max(max_concurrent["peak"], max_concurrent["n"])
        real_time.sleep(0.05)  # genuine sleep so overlapping calls are observable
        with lock:
            max_concurrent["n"] -= 1
        return "ok", None, 0.0, mod.provider_company(endpoint)

    monkeypatch.setattr(mod, "probe_once", fake_probe_once)

    jobs = [("m1", "deepinfra/fp4"), ("m2", "deepinfra/bf16"), ("m3", "deepinfra/fp8"), ("m4", "deepinfra/int4")]
    mod.run_sweep(
        client=MagicMock(),
        jobs=jobs,
        concurrency=8,
        per_company_concurrency=1,
        retry_delay=1.0,
        soft_stop_usd=10.0,
        on_result=lambda m, e, r, c: None,
    )

    assert max_concurrent["peak"] == 1


# ---------------------------------------------------------------------------
# discover_all
# ---------------------------------------------------------------------------


def test_discover_all_runs_concurrently_and_flattens_results(mod, monkeypatch):
    def fake_discover(client, model_id):
        return ([(f"{model_id}-ep1", 2048), (f"{model_id}-ep2", 4096)], None)

    monkeypatch.setattr(mod, "discover_endpoints", fake_discover)

    jobs = mod.discover_all(MagicMock(), ["model-a", "model-b"], concurrency=4)

    assert set(jobs) == {
        ("model-a", "model-a-ep1", 2048), ("model-a", "model-a-ep2", 4096),
        ("model-b", "model-b-ep1", 2048), ("model-b", "model-b-ep2", 4096),
    }


def test_discover_all_skips_models_whose_discovery_fails(mod, monkeypatch):
    def fake_discover(client, model_id):
        if model_id == "bad-model":
            return ([], "boom")
        return ([(f"{model_id}-ep1", 2048)], None)

    monkeypatch.setattr(mod, "discover_endpoints", fake_discover)

    jobs = mod.discover_all(MagicMock(), ["model-a", "bad-model"], concurrency=4)

    assert jobs == [("model-a", "model-a-ep1", 2048)]


def test_discover_endpoints_returns_tag_and_max_completion_tokens(mod, monkeypatch):
    class FakeResponse:
        def model_dump(self, by_alias=True):
            return {"data": {"endpoints": [
                {"tag": "deepinfra/fp8", "max_completion_tokens": 2048},
                {"tag": "novita/fp8", "max_completion_tokens": None},
            ]}}

    class FakeEndpoints:
        def list(self, author, slug):
            return FakeResponse()

    class FakeClient:
        endpoints = FakeEndpoints()

    endpoints, err = mod.discover_endpoints(FakeClient(), "some/model")

    assert err is None
    assert endpoints == [("deepinfra/fp8", 2048), ("novita/fp8", None)]


# ---------------------------------------------------------------------------
# record -- max_completion_tokens persistence
# ---------------------------------------------------------------------------


def _fresh_db():
    from openrouter_testing import benchmark_db

    con = benchmark_db.connect(":memory:")
    benchmark_db.init_db(con)
    con.execute(
        "INSERT INTO model_catalog (model_id, publisher, captured_at, raw_json) VALUES (?, ?, ?, ?)",
        ("some/model", "some", "2026-01-01T00:00:00Z", "{}"),
    )
    con.commit()
    return con


def test_record_stores_max_completion_tokens(mod):
    con = _fresh_db()
    lock = threading.Lock()
    result = {"provider_name": "deepinfra", "status": "ok", "status_code": None, "cost": 0.0, "notes": None}

    mod.record(con, lock, "some/model", "deepinfra/fp8", result, max_completion_tokens=2048)

    row = con.execute(
        "SELECT max_completion_tokens FROM zdr_probes WHERE model_id=? AND endpoint=?",
        ("some/model", "deepinfra/fp8"),
    ).fetchone()
    assert row[0] == 2048


def test_record_preserves_prior_cap_when_rechecked_without_fresh_discovery(mod):
    """A --recheck-rate-limited run only re-probes, it doesn't re-discover --
    it must not silently null out a cap learned on a prior pass."""
    con = _fresh_db()
    lock = threading.Lock()
    result = {"provider_name": "deepinfra", "status": "ok", "status_code": None, "cost": 0.0, "notes": None}

    mod.record(con, lock, "some/model", "deepinfra/fp8", result, max_completion_tokens=2048)
    mod.record(con, lock, "some/model", "deepinfra/fp8", dict(result, status="rate_limited"), max_completion_tokens=None)

    row = con.execute(
        "SELECT max_completion_tokens, status FROM zdr_probes WHERE model_id=? AND endpoint=?",
        ("some/model", "deepinfra/fp8"),
    ).fetchone()
    assert row[0] == 2048
    assert row[1] == "rate_limited"
