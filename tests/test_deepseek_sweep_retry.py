"""Tests for the auto-retry logic in the DeepSeek Flash parameter sweep.

That module lives in a directory whose name is not a valid Python identifier
(digits/hyphens), so it is loaded directly from its absolute path via
importlib, same pattern as tests/test_check_score.py. Module import must not
touch the network -- it only defines functions/classes/constants; main() is
never called.
"""

import importlib.util
import json
import sys
from pathlib import Path

import pytest

MODULE_PATH = Path(
    "/Users/will/Documents/Github/local/openrouter_testing/src/openrouter_testing/benchmarks/deepseek_flash_parameter_sweep.py"
)


@pytest.fixture(scope="module")
def mod():
    spec = importlib.util.spec_from_file_location("deepseek_flash_parameter_sweep_202607", MODULE_PATH)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_module_loads_without_network(mod):
    assert hasattr(mod, "is_retry_worthy")


# ---------------------------------------------------------------------------
# is_retry_worthy
# ---------------------------------------------------------------------------


def test_no_error_is_not_retry_worthy(mod):
    assert mod.is_retry_worthy(None) is False
    assert mod.is_retry_worthy("") is False


def test_http_429_is_retry_worthy(mod):
    assert mod.is_retry_worthy("HTTP 429") is True


def test_http_5xx_is_retry_worthy(mod):
    for code in (500, 502, 503, 504, 599):
        assert mod.is_retry_worthy(f"HTTP {code}") is True


def test_http_4xx_other_than_429_is_not_retry_worthy(mod):
    for code in (400, 401, 403, 404, 422):
        assert mod.is_retry_worthy(f"HTTP {code}") is False


def test_anomalous_2xx_is_retry_worthy_via_shared_client_function(mod):
    # is_retry_worthy is now imported from openrouter_client (single source of
    # truth), so the HTTP 200 fix -- a malformed 2xx body is transient -- is
    # visible through the harness module's re-exported name too.
    assert mod.is_retry_worthy("HTTP 200") is True
    assert mod.is_retry_worthy("HTTP 301") is True


def test_malformed_http_status_defaults_to_retry_worthy(mod):
    # Can't parse a code out of it -- default to retrying rather than silently
    # dropping a possibly-transient failure.
    assert mod.is_retry_worthy("HTTP") is True


def test_non_http_transport_error_is_retry_worthy(mod):
    assert mod.is_retry_worthy("TimeoutError('timed out')") is True
    assert mod.is_retry_worthy("ConnectionResetError()") is True


# ---------------------------------------------------------------------------
# is_row_done -- decides whether a resumed run treats a row as "no further
# work needed" (True) or re-attempts it (False). This is what makes resume
# retry previously-failed-with-429 jobs instead of skipping them forever.
# ---------------------------------------------------------------------------


def test_successful_row_is_done(mod):
    assert mod.is_row_done({"status_error": None, "score": 1.0}) is True


def test_row_with_no_status_error_key_is_done(mod):
    assert mod.is_row_done({"score": 1.0}) is True


def test_retry_worthy_failure_is_not_done(mod):
    assert mod.is_row_done({"status_error": "HTTP 429"}) is False
    assert mod.is_row_done({"status_error": "HTTP 503"}) is False


def test_non_retryable_failure_is_done(mod):
    # A 404/400/etc will fail identically forever -- resume should not retry it.
    assert mod.is_row_done({"status_error": "HTTP 404"}) is True
    assert mod.is_row_done({"status_error": "HTTP 400"}) is True


def test_length_row_is_not_done(mod):
    assert mod.is_row_done({"status_error": None, "finish_reason": "length", "output_text": ""}) is False


def test_empty_output_row_is_not_done(mod):
    assert mod.is_row_done({"status_error": None, "finish_reason": "stop", "output_text": ""}) is False


def test_model_call_error_row_is_not_done(mod):
    assert mod.is_row_done({"status_error": None, "model_call_errors": 1}) is False


def test_retryable_response_error_row_is_not_done(mod):
    row = {"status_error": None, "response_error": {"code": 429, "message": "Provider returned error"}}
    assert mod.is_row_done(row) is False
    assert mod.row_retry_worthy(row) is True


# ---------------------------------------------------------------------------
# Cross-invocation resume: a SECOND, separate run against the same output
# files should re-attempt only jobs that previously failed with a
# retry-worthy error, and skip both successes and non-retryable failures.
# This is an end-to-end check of main() itself (stubbed run_job, no network),
# not just the is_row_done/is_retry_worthy units, since the resume filtering,
# the in-place row replacement, and the final dedup-rewrite all have to work
# together correctly.
# ---------------------------------------------------------------------------


def _load_fresh_module(tmp_path, call_counts, monkeypatch):
    """A fresh module load simulates a fresh process invocation."""
    spec = importlib.util.spec_from_file_location("deepseek_flash_parameter_sweep_resume_test", MODULE_PATH)
    ds = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ds)

    ds.BASE = tmp_path
    ds.make_client = lambda *a, **k: object()
    ds.get_credit_balance = lambda client: 100.0
    ds.load_endpoints = lambda client: [
        ds.Endpoint(tag="fakeprov", provider_name="Fake", quantization="fp8",
                    supported_parameters=(), price_prompt=0, price_completion=0)
    ]
    ds.juice.ensure_local_base_url = lambda url: url
    # scoring/time are SHARED package/stdlib modules (ds.scoring is the real
    # scoring module now, not an isolated importlib copy), so override them via
    # monkeypatch to auto-restore -- a bare assignment would leak into other tests.
    monkeypatch.setattr(ds.time, "sleep", lambda *a, **k: None)
    monkeypatch.setattr(ds.scoring, "TASKS", [
        ds.scoring.Task("json_schema", "format", "p", 10, ()),
        ds.scoring.Task("bug_diagnosis", "debugging", "p", 10, ()),
        ds.scoring.Task("patch_generation", "coding", "p", 10, ()),
    ])

    def fake_run_job(client, base_url, job, juice_max_tokens, semaphores):
        _lane, endpoint, preset_name, _params, task = job
        key = task.task_id
        call_counts[key] = call_counts.get(key, 0) + 1
        n = call_counts[key]
        base = {"benchmark_lane": "deepseek-flash-param-noncyber", "model_group": "deepseek-flash",
                "requested_model": "deepseek/deepseek-v4-flash", "endpoint": endpoint.tag,
                "parameter_preset": preset_name, "task_id": key}
        if key == "patch_generation":
            return {**base, "score": 1.0, "status_error": None, "cost": 0.0001, "finish_reason": "stop"}
        if key == "bug_diagnosis":
            return {**base, "score": 0, "status_error": "HTTP 404", "cost": 0, "finish_reason": None}
        # json_schema: fails both attempts (initial + same-run retry) on
        # invocation 1, then succeeds on invocation 2's resumed attempt.
        if n <= 2:
            return {**base, "score": 0, "status_error": "HTTP 429", "cost": 0, "finish_reason": None}
        return {**base, "score": 1.0, "status_error": None, "cost": 0.0001, "finish_reason": "stop"}

    ds.run_job = fake_run_job
    return ds


def test_resume_retries_only_retry_worthy_failures_across_invocations(tmp_path, monkeypatch):
    call_counts = {}
    argv = ["ds", "--skip-juice", "--max-presets", "1", "--endpoint", "fakeprov",
            "--sqlite-db", "", "--out-prefix", "resume-test"]

    ds1 = _load_fresh_module(tmp_path, call_counts, monkeypatch)
    monkeypatch.setattr(sys, "argv", argv)
    ds1.main()

    raw = tmp_path / "resume-test-noncyber-raw.jsonl"
    rows = [json.loads(line) for line in raw.read_text().splitlines()]
    assert call_counts == {"json_schema": 2, "bug_diagnosis": 1, "patch_generation": 1}
    assert len(rows) == 3

    # Second, separate invocation against the same on-disk files.
    ds2 = _load_fresh_module(tmp_path, call_counts, monkeypatch)
    monkeypatch.setattr(sys, "argv", argv)
    ds2.main()

    rows = [json.loads(line) for line in raw.read_text().splitlines()]
    by_id = {row["task_id"]: row for row in rows}

    assert len(rows) == 3, "file must stay deduped, not accumulate duplicate rows"
    assert call_counts["json_schema"] == 3, "retry-worthy failure must be re-attempted on the next invocation"
    assert call_counts["bug_diagnosis"] == 1, "non-retryable failure must NOT be re-attempted"
    assert call_counts["patch_generation"] == 1, "success must NOT be re-attempted"
    assert by_id["json_schema"]["status_error"] is None and by_id["json_schema"]["score"] == 1.0
    assert by_id["bug_diagnosis"]["status_error"] == "HTTP 404"
    assert by_id["patch_generation"]["status_error"] is None
