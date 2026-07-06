"""Regression tests for the resumable non-cyber matrix runner."""

from __future__ import annotations

import importlib.util
from pathlib import Path


MODULE_PATH = Path(
    "/Users/will/Documents/Github/local/openrouter_testing/benchmarks/2026-07-05/"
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
