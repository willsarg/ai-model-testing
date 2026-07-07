"""Regression tests for the resumable non-cyber matrix runner."""

from __future__ import annotations

import importlib.util
from pathlib import Path


MODULE_PATH = Path(
    "/Users/will/Documents/Github/local/openrouter_testing/src/openrouter_testing/benchmarks/"
    "noncyber_security_top10_benchmark.py"
)


def load_module():
    spec = importlib.util.spec_from_file_location("noncyber_security_top10_benchmark", MODULE_PATH)
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


def test_stop_row_with_output_is_done():
    mod = load_module()

    assert mod.is_row_done({"status_error": None, "output_text": "ok", "finish_reason": "stop"})


def test_length_row_is_not_done():
    mod = load_module()

    assert not mod.is_row_done({"status_error": None, "output_text": "partial", "finish_reason": "length"})


def test_retryable_error_is_not_done():
    mod = load_module()

    assert not mod.is_row_done({"status_error": "HTTP 429", "finish_reason": None})


def test_nonretryable_error_is_done():
    mod = load_module()

    assert mod.is_row_done({"status_error": "HTTP 404", "finish_reason": None})


# ---------------------------------------------------------------------------
# build_interleaved_jobs -- real bug found live: route-major job ordering
# combined with a per-exact-tag semaphore meant routes sharing a provider/
# quantization tag serialized *and* filled the whole concurrency budget with
# blocked futures, so routes on completely different endpoints never got
# submitted until the earlier ones finished. A whole 5-model batch looked
# like it was running one model at a time even though 2 of the 5 routes were
# on different endpoints the entire time.
# ---------------------------------------------------------------------------


class FakeTask:
    def __init__(self, task_id):
        self.task_id = task_id


def test_build_interleaved_jobs_round_robins_across_routes():
    mod = load_module()
    routes = [("a", "model-a", "deepinfra/fp8"), ("b", "model-b", "deepinfra/fp8")]
    tasks = [FakeTask("t1"), FakeTask("t2"), FakeTask("t3")]

    jobs = mod.build_interleaved_jobs(routes, tasks, completed=set())

    # One task from each route in turn, NOT all of route "a" before route "b".
    route_sequence = [job[0] for job in jobs]
    assert route_sequence == ["a", "b", "a", "b", "a", "b"]


def test_build_interleaved_jobs_handles_uneven_route_lengths():
    mod = load_module()
    routes = [("a", "model-a", "ep1"), ("b", "model-b", "ep2")]
    tasks = [FakeTask("t1"), FakeTask("t2")]
    # route "a" has both tasks already completed, "b" has none done.
    completed = {("a", "model-a", "ep1", "t1"), ("a", "model-a", "ep1", "t2")}

    jobs = mod.build_interleaved_jobs(routes, tasks, completed)

    assert [job[0] for job in jobs] == ["b", "b"]


def test_build_interleaved_jobs_skips_completed_tasks_per_route():
    mod = load_module()
    routes = [("a", "model-a", "ep1")]
    tasks = [FakeTask("t1"), FakeTask("t2")]
    completed = {("a", "model-a", "ep1", "t1")}

    jobs = mod.build_interleaved_jobs(routes, tasks, completed)

    assert len(jobs) == 1
    assert jobs[0][3].task_id == "t2"


def test_run_job_semaphore_is_keyed_by_provider_company_not_exact_tag():
    """deepinfra/fp4 and deepinfra/bf16 must share ONE semaphore -- that was
    the real bug: keying by the exact tag let two different quantizations of
    the same provider run fully in parallel, defeating "respectful
    concurrency to one provider" whenever routes happened to use different
    quant tags on it."""
    mod = load_module()
    semaphores = {"deepinfra": __import__("threading").Semaphore(1)}

    calls = []

    class FakeClient:
        pass

    real_call_route = mod.provider_bench.call_route

    def fake_call_route(client, model_group, model, endpoint, task, rep, max_tokens):
        calls.append(endpoint)
        return {"finish_reason": "stop"}

    mod.provider_bench.call_route = fake_call_route
    try:
        job_a = ("g", "model-a", "deepinfra/fp4", FakeTask("t1"))
        job_b = ("g", "model-b", "deepinfra/bf16", FakeTask("t1"))
        mod.run_job(FakeClient(), job_a, 1000, semaphores)
        mod.run_job(FakeClient(), job_b, 1000, semaphores)
        assert calls == ["deepinfra/fp4", "deepinfra/bf16"]
        # Both used the *same* semaphore instance (there's only one key,
        # "deepinfra") -- if run_job tried to key by the exact tag instead,
        # this would raise a KeyError for one of the two endpoints.
    finally:
        mod.provider_bench.call_route = real_call_route


# ---------------------------------------------------------------------------
# effective_max_tokens / load_endpoint_caps / run_job clamping -- real bug
# found live: qwen/qwen-2.5-7b-instruct via together/fp8 (real completion cap
# 2048) rejected every single call requesting max_tokens=6000 with "No
# endpoints found" -- indistinguishable at a glance from a ZDR block, but a
# deterministic mismatch between our blanket max_tokens default and this
# endpoint's real limit, not a flaky provider.
# ---------------------------------------------------------------------------


def test_effective_max_tokens_clamps_to_known_cap():
    mod = load_module()
    route_caps = {("some/model", "together/fp8"): 2048}

    assert mod.effective_max_tokens(6000, route_caps, "some/model", "together/fp8") == 2048


def test_effective_max_tokens_uses_default_when_cap_unknown():
    mod = load_module()

    assert mod.effective_max_tokens(6000, {}, "some/model", "together/fp8") == 6000


def test_effective_max_tokens_does_not_raise_default_above_requested():
    """A generous endpoint cap must never *increase* the request beyond what
    was actually asked for."""
    mod = load_module()
    route_caps = {("some/model", "phala"): 32768}

    assert mod.effective_max_tokens(1800, route_caps, "some/model", "phala") == 1800


def test_run_job_uses_clamped_max_tokens(monkeypatch):
    mod = load_module()
    captured = {}

    def fake_call_route(client, model_group, model, endpoint, task, rep, max_tokens):
        captured["max_tokens"] = max_tokens
        return {"finish_reason": "stop"}

    monkeypatch.setattr(mod.provider_bench, "call_route", fake_call_route)
    semaphores = {"together": __import__("threading").Semaphore(1)}
    route_caps = {("qwen/qwen-2.5-7b-instruct", "together/fp8"): 2048}
    job = ("g", "qwen/qwen-2.5-7b-instruct", "together/fp8", FakeTask("t1"))

    mod.run_job(object(), job, 6000, semaphores, route_caps)

    assert captured["max_tokens"] == 2048


def test_load_endpoint_caps_reads_from_zdr_probes(tmp_path):
    mod = load_module()
    from openrouter_testing import benchmark_db

    db_path = tmp_path / "test.sqlite"
    con = benchmark_db.connect(str(db_path))
    benchmark_db.init_db(con)
    con.execute(
        "INSERT INTO model_catalog (model_id, publisher, captured_at, raw_json) VALUES (?, ?, ?, ?)",
        ("qwen/qwen-2.5-7b-instruct", "qwen", "2026-01-01T00:00:00Z", "{}"),
    )
    con.execute(
        "INSERT INTO zdr_probes (model_id, endpoint, status, max_completion_tokens, checked_at) VALUES (?, ?, ?, ?, ?)",
        ("qwen/qwen-2.5-7b-instruct", "together/fp8", "ok", 2048, "2026-01-01T00:00:00Z"),
    )
    con.commit()
    con.close()

    routes = [("g", "qwen/qwen-2.5-7b-instruct", "together/fp8"), ("g2", "some/other-model", "novita/fp8")]
    caps = mod.load_endpoint_caps(str(db_path), routes)

    assert caps == {("qwen/qwen-2.5-7b-instruct", "together/fp8"): 2048}


def test_load_endpoint_caps_empty_for_no_sqlite_db():
    mod = load_module()

    assert mod.load_endpoint_caps("", [("g", "m", "e")]) == {}


# ---------------------------------------------------------------------------
# main() job-timeout integration -- real bug found live: one hung deepinfra
# call blocked its provider's semaphore forever, and once enough queued jobs
# funneled through it, the ENTIRE concurrency budget filled with futures that
# would never complete, freezing unrelated providers too. This proves the
# fix end-to-end: main() must return promptly even when one job never
# finishes, must record it as a timeout error (not silently drop it), and
# must still let a job on the same "stuck" endpoint proceed as a fresh
# submission rather than queuing forever.
# ---------------------------------------------------------------------------


def test_main_gives_up_on_a_stuck_job_and_keeps_going(tmp_path, monkeypatch):
    import importlib.util
    import json
    import sys
    import threading
    import time

    spec = importlib.util.spec_from_file_location("noncyber_security_top10_benchmark_timeout_test", MODULE_PATH)
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)

    mod.BASE = tmp_path
    mod.make_client = lambda *a, **k: object()
    mod.load_endpoint_caps = lambda sqlite_db, routes: {}
    mod.import_sqlite = lambda *a, **k: None

    stuck_release = threading.Event()

    def fake_run_job(client, job, max_tokens, semaphores, route_caps=None):
        model_group, model, endpoint, task = job
        if task.task_id == "stuck_task":
            # Never set within the test -- simulates a real hang. Kept short
            # (not, say, 30s) so the leaked background thread -- which keeps
            # running until this wait's own timeout elapses, since a
            # ThreadPoolExecutor worker can't be forcibly killed -- doesn't
            # add real wall-clock time to the test suite's own exit (Python's
            # atexit machinery waits for it even though this test's own
            # assertions finish fast).
            stuck_release.wait(timeout=2)
            return {"finish_reason": "stop", "output_text": "should never get here in time"}
        return {
            "model_group": model_group, "requested_model": model, "endpoint": endpoint,
            "task_id": task.task_id, "finish_reason": "stop", "output_text": "ok", "score": 1.0,
            "status_error": None,
        }

    mod.run_job = fake_run_job

    class FakeTask:
        def __init__(self, task_id):
            self.task_id = task_id

    mod.TASKS = [FakeTask("stuck_task"), FakeTask("fast_task")]

    argv = [
        "ds", "--out-prefix", "timeout-test", "--sqlite-db", "",
        "--concurrency", "4", "--job-timeout-seconds", "0.3",
        "--route", "stuck:some/model:prov/tag",
    ]
    monkeypatch.setattr(sys, "argv", argv)

    start = time.monotonic()
    mod.main()
    elapsed = time.monotonic() - start

    # The whole point of the fix: main() returns quickly even though the
    # "stuck" job never finishes, instead of blocking for the full 30s wait
    # (or forever, in the real bug) inside ThreadPoolExecutor's default
    # shutdown(wait=True).
    assert elapsed < 10.0

    raw = tmp_path / "timeout-test-raw.jsonl"
    rows = [json.loads(line) for line in raw.read_text().splitlines()]
    by_task = {row["task_id"]: row for row in rows}

    assert by_task["fast_task"]["status_error"] is None
    assert by_task["fast_task"]["score"] == 1.0
    assert by_task["stuck_task"]["status_error"] == "job_timeout_after_0s"
