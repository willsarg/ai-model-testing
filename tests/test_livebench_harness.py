"""Offline tests for the LiveBench harness.

These never hit the network: scoring is local, so we build minimal question
dicts inline and score them directly. If LiveBench isn't installed (it's an
optional external clone), the whole module skips rather than failing the suite.
"""

import importlib.util
import sys
from pathlib import Path

import pytest

pytest.importorskip("livebench", reason="LiveBench not installed (optional external clone)")

HARNESS = Path("/Users/will/Documents/Github/local/openrouter_testing/src/openrouter_testing/benchmarks/livebench_benchmark.py")


def _load():
    spec = importlib.util.spec_from_file_location("livebench_harness_test", HARNESS)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


lb = _load()


def _q(task, category, ground_truth, release="2024-11-25"):
    return {
        "question_id": f"qid-{task}",
        "task": task,
        "category": category,
        "turns": ["solve this and answer in \\boxed{}"],
        "ground_truth": ground_truth,
        "livebench_release_date": release,
    }


# --- the Docker/coding path is unreachable ------------------------------------

def test_coding_scorers_are_never_imported():
    assert not any("process_results.coding" in name for name in sys.modules)
    assert not any(name == "docker" or name.startswith("docker.") for name in sys.modules)


def test_coding_task_is_refused_by_scorer_not_scored():
    # a coding-category question must NOT be scored (no sandbox), returns an error
    q = {"question_id": "c1", "task": "code_generation", "category": "coding",
         "turns": ["write code"], "livebench_release_date": "2025-01-01"}
    score, category, err = lb.score_livebench(q, "def f(): pass")
    assert score == 0.0
    assert err and "coding disabled" in err


def test_coding_category_rejected_before_any_network():
    # load path refuses coding up front (never calls get_hf_dataset)
    with pytest.raises(SystemExit):
        lb.load_livebench_questions(["coding"], set(), None)


def test_main_disabled_category_guard():
    assert lb.DISABLED_CATEGORIES == {"coding"}


def test_amps_timeout_is_wired_to_killable_subprocess():
    # AMPS_Hard's sympy equivalence check must run through the spawn-safe,
    # KILLABLE subprocess timeout. A thread-based timeout can't stop a hung
    # sympy.simplify, so it leaks a daemon thread that spins a core and starves
    # the GIL (observed: a 0.9s SQLite import stretched to 17 minutes). Guard the
    # wiring so nobody reintroduces the thread version.
    import livebench.process_results.math.AMPS_Hard.utils as amps
    from openrouter_testing.harness.mp_timeout import run_with_timeout
    assert amps.run_with_timeout is run_with_timeout


# --- scoring reuses LiveBench's own functions faithfully ----------------------

def test_web_of_lies_perfect_and_wrong():
    q = _q("web_of_lies_v2", "reasoning", "no, yes, yes")
    good, cat, err = lb.score_livebench(q, "reasoning... \\boxed{no, yes, yes}")
    bad, _, _ = lb.score_livebench(q, "\\boxed{yes, yes, yes}")
    assert good == 1.0 and cat == "reasoning" and err is None
    assert bad == 0.0


def test_score_is_float_and_thinktags_stripped():
    q = _q("web_of_lies_v2", "reasoning", "no, yes, yes")
    # answer buried after a <think> block that itself contains a wrong answer
    ans = "<think>maybe \\boxed{yes, yes, yes}</think> final: \\boxed{no, yes, yes}"
    score, _, _ = lb.score_livebench(q, ans)
    assert isinstance(score, float) and score == 1.0


def test_unknown_task_returns_error_not_crash():
    q = _q("some_future_task", "reasoning", "x")
    score, _, err = lb.score_livebench(q, "whatever")
    assert score == 0.0 and err is not None


# --- resume / streaming plumbing (matches the other harnesses) ----------------

def test_is_row_done_retry_aware():
    assert lb.is_row_done({"score": 1.0}) is True
    assert lb.is_row_done({"score": 0.0}) is True          # a real 0 is done
    assert lb.is_row_done({"status_error": "HTTP 404"}) is True   # permanent -> done
    assert lb.is_row_done({"status_error": "HTTP 429"}) is False  # transient -> retry
    assert lb.is_row_done({}) is False                     # never ran -> not done


def test_build_jobs_skips_completed():
    routes = [("g", "m", "novita/fp8")]
    questions = [_q("web_of_lies_v2", "reasoning", "a"), _q("spatial", "reasoning", "b")]
    # mark the first job done
    completed = {("g", "m", "novita/fp8", "qid-web_of_lies_v2")}
    bench = lb.LiveBenchBenchmark(
        client=None, routes=routes, questions=questions,
        existing_rows=[], completed=completed, out_prefix="livebench-test",
        max_tokens=64, soft_stop=0.0, concurrency=1, per_endpoint=1,
        job_timeout=1.0, sqlite_db="",
    )
    jobs = bench.build_jobs()
    keys = {bench.job_key(j) for j in jobs}
    assert ("g", "m", "novita/fp8", "qid-spatial") in keys
    assert ("g", "m", "novita/fp8", "qid-web_of_lies_v2") not in keys


def test_build_jobs_interleaves_routes():
    # jobs must round-robin across routes, not drain one route first -- with a
    # per-endpoint semaphore, route-major ordering starves every other endpoint.
    routes = [("g", "m1", "prov-a"), ("g", "m2", "prov-b"), ("g", "m3", "prov-c")]
    questions = [_q("web_of_lies_v2", "reasoning", "a"), _q("spatial", "reasoning", "b")]
    bench = lb.LiveBenchBenchmark(
        client=None, routes=routes, questions=questions,
        existing_rows=[], completed=set(), out_prefix="livebench-test",
        max_tokens=64, soft_stop=0.0, concurrency=1, per_endpoint=1,
        job_timeout=1.0, sqlite_db="",
    )
    endpoints = [job[0][2] for job in bench.build_jobs()]
    # first three jobs hit three distinct endpoints (one full round), not the
    # same endpoint three times.
    assert endpoints[:3] == ["prov-a", "prov-b", "prov-c"]
    assert len(endpoints) == 6


def test_stamp_row_sets_per_category_lane():
    routes = [("g", "m", "novita/fp8")]
    bench = lb.LiveBenchBenchmark(
        client=None, routes=routes, questions=[], existing_rows=[], completed=set(),
        out_prefix="livebench-test", max_tokens=64, soft_stop=0.0, concurrency=1,
        per_endpoint=1, job_timeout=1.0, sqlite_db="",
    )
    row = {"category": "reasoning"}
    bench.stamp_row(row, None)
    assert row["benchmark_lane"] == "livebench-reasoning"
