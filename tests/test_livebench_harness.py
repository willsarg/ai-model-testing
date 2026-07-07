"""Offline tests for the LiveBench harness.

These never hit the network: scoring is local, so we build minimal question
dicts inline and score them directly. If LiveBench isn't installed (it's an
optional external clone), the whole module skips rather than failing the suite.
"""

import sys

import pytest

pytest.importorskip("livebench", reason="LiveBench not installed (optional external clone)")

# Normal package import (not importlib-by-path): the harness is a real module now,
# and importing it canonically is what lets --cov actually measure it.
from openrouter_testing.benchmarks import livebench_benchmark as lb  # noqa: E402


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


# --- score_livebench dispatch: exercise every task-type branch ---------------

import pytest as _pytest  # noqa: E402
from types import SimpleNamespace  # noqa: E402
from unittest.mock import MagicMock  # noqa: E402


@_pytest.mark.parametrize("task,category", [
    ("amc_2023", "math"), ("aime_2024", "math"), ("imo_2023", "math"),
    ("cta", "data_analysis"), ("tablereformat", "data_analysis"),
    ("tablejoin", "data_analysis"), ("consecutive_events", "data_analysis"),
    ("integrals_with_game", "math"),
    ("web_of_lies_v3", "reasoning"), ("house_traversal", "reasoning"),
    ("zebra_puzzle", "reasoning"), ("spatial", "reasoning"),
    ("theory_of_mind", "reasoning"), ("logic_with_navigation", "reasoning"),
    ("sudoku", "reasoning"), ("typos", "language"), ("connections", "language"),
    ("plot_unscrambling", "language"), ("some_unknown_task", "language"),
])
def test_score_livebench_dispatches_every_task_type_without_crashing(task, category):
    score, cat, err = lb.score_livebench(_q(task, category, "1, 2, 3"), "answer \\boxed{1, 2, 3}")
    assert isinstance(score, float)


def test_score_livebench_math_contest_via_subtask_split():
    q = _q("comp_amc_2023", "math", "5")
    score, cat, err = lb.score_livebench(q, "\\boxed{5}")
    assert cat == "math"


# --- _openrouter_latex_equiv (AMPS tie-breaker, send_chat mocked) ------------

def test_openrouter_latex_equiv_parses_yes(monkeypatch):
    data = {"choices": [{"message": {"content": "Yes, equivalent"}}]}
    monkeypatch.setattr(lb, "send_chat", MagicMock(return_value=(data, 1.0, None)))
    monkeypatch.setattr(lb, "_tiebreak_client", object())
    assert lb._openrouter_latex_equiv("x", "x") is True


def test_openrouter_latex_equiv_raises_on_error(monkeypatch):
    monkeypatch.setattr(lb, "send_chat", MagicMock(return_value=({}, 1.0, "HTTP 500")))
    monkeypatch.setattr(lb, "_tiebreak_client", object())
    with _pytest.raises(RuntimeError):
        lb._openrouter_latex_equiv("x", "y")


# --- call_model / run_task / run_job (send_chat mocked) ----------------------

def _chat(text, **usage):
    u = {"prompt_tokens": 5, "completion_tokens": 9, "cost": 0.001}
    u.update(usage)
    return {"id": "g1", "model": "m", "provider": "Novita",
            "choices": [{"finish_reason": "stop", "message": {"content": text}}], "usage": u}


def test_call_model_captures_metrics(monkeypatch):
    monkeypatch.setattr(lb, "send_chat", MagicMock(return_value=(_chat("hi"), 3.0, None)))
    call = lb.call_model(object(), "m", "novita/fp8", "prompt", 4096, reasoning_effort="low")
    assert call["completion_tokens"] == 9 and call["status_error"] is None
    assert call["throughput_tps"] == 3.0  # 9/3


def test_run_task_and_run_job_build_a_scored_row(monkeypatch):
    monkeypatch.setattr(lb, "send_chat", MagicMock(return_value=(_chat("\\boxed{no, yes, yes}"), 2.0, None)))
    route = ("g", "m", "novita/fp8")
    q = _q("web_of_lies_v2", "reasoning", "no, yes, yes")
    row = lb.run_task(object(), route, q, 4096)
    assert row["score"] == 1.0 and row["endpoint"] == "novita/fp8"
    import threading
    sems = {"novita": threading.Semaphore(1)}
    row2 = lb.run_job(object(), (route, q), 4096, sems)
    assert row2["task_id"] == q["question_id"]


def test_run_task_records_model_error(monkeypatch):
    monkeypatch.setattr(lb, "send_chat", MagicMock(return_value=({}, 1.0, "HTTP 429")))
    row = lb.run_task(object(), ("g", "m", "novita/fp8"), _q("spatial", "reasoning", "x"), 4096)
    assert row["status_error"] == "HTTP 429" and row["score"] == 0.0


# --- load_livebench_questions (HF mocked) ------------------------------------

def test_load_livebench_questions_filters(monkeypatch):
    import livebench.common
    items = [
        {"question_id": "a", "task": "web_of_lies_v2", "category": "reasoning",
         "livebench_release_date": "2024-11-25", "livebench_removal_date": None},
        {"question_id": "b", "task": "spatial", "category": "reasoning",
         "livebench_release_date": "2024-11-25", "livebench_removal_date": "2025-01-01"},  # retired
    ]
    monkeypatch.setattr(livebench.common, "get_hf_dataset", lambda category: list(items))
    qs = lb.load_livebench_questions(["reasoning"], set(), None)
    assert [q["question_id"] for q in qs] == ["a"]  # retired one filtered out


def test_load_livebench_questions_rejects_coding():
    with _pytest.raises(SystemExit):
        lb.load_livebench_questions(["coding"], set(), None)


# --- aggregate + benchmark plumbing -----------------------------------------

def _bench(tmp_path, monkeypatch, completed=None):
    monkeypatch.setattr(lb, "BASE", tmp_path)
    routes = [("g", "m", "novita/fp8")]
    qs = [_q("web_of_lies_v2", "reasoning", "a"), _q("spatial", "reasoning", "b")]
    return lb.LiveBenchBenchmark(
        client=object(), routes=routes, questions=qs, existing_rows=[],
        completed=completed or set(), out_prefix="livebench-test", max_tokens=64,
        soft_stop=1.0, concurrency=1, per_endpoint=1, job_timeout=5.0, sqlite_db="",
    )


def test_aggregate_and_benchmark_outputs(tmp_path, monkeypatch):
    monkeypatch.setattr(lb, "send_chat", MagicMock(return_value=(_chat("\\boxed{a}"), 2.0, None)))
    monkeypatch.setattr(lb, "import_sqlite", lambda *a, **k: None)
    bench = _bench(tmp_path, monkeypatch)
    assert bench.load_existing() == []
    job = bench.build_jobs()[0]
    row = bench.run_one(job)
    bench.on_row(row)
    bench.on_progress(job, row, 0.0, 0.0)
    err = bench.error_row(job, "job_timeout_after_5s")
    assert err["status_error"] == "job_timeout_after_5s"
    assert bench.row_cost({"total_cost": "0.5"}) == 0.5
    assert isinstance(bench.runner_config(), lb.RunnerConfig)
    summary = lb.aggregate([row])
    assert summary and summary[0]["questions"] == 1
    bench.write_outputs([row], 0.0)
    assert (tmp_path / "livebench-test-raw.jsonl").exists()


def test_parse_args_defaults(monkeypatch):
    monkeypatch.setattr(sys, "argv", ["lb", "--route", "g:m:novita/fp8"])
    args = lb.parse_args()
    assert args.max_tokens == 4096


# --- remaining branch coverage ----------------------------------------------

def test_score_amps_hard_branch_is_reached():
    # exercises the amps_hard dispatch line (sympy runs in a subprocess);
    # OPENAI_API_KEY is unset so the LLM tie-break path raises and is caught.
    score, cat, err = lb.score_livebench(_q("amps_hard", "math", "\\frac{1}{2}"), "\\boxed{1}")
    assert isinstance(score, float) and cat == "math"


def test_score_instruction_following_branch(monkeypatch):
    # ifbench_process_results is lazy-imported (its syllapy chain is fragile), so
    # inject a fake utils module to make the branch importable and exercise it.
    import sys as _sys
    import types as _types
    fake = _types.ModuleType("livebench.process_results.instruction_following.utils")
    fake.ifbench_process_results = lambda question, answer, debug: 0.5
    monkeypatch.setitem(_sys.modules,
                        "livebench.process_results.instruction_following.utils", fake)
    q = {"question_id": "if1", "task": "paraphrase", "category": "instruction_following",
         "turns": ["do it"], "livebench_release_date": "2024-11-25"}
    score, cat, err = lb.score_livebench(q, "answer")
    assert score == 0.5 and cat == "instruction_following"


def test_openrouter_latex_equiv_constructs_client_when_none(monkeypatch):
    monkeypatch.setattr(lb, "_tiebreak_client", None)
    monkeypatch.setattr(lb, "make_client", lambda *a, **k: object())
    data = {"choices": [{"message": {"content": "no"}}]}
    monkeypatch.setattr(lb, "send_chat", MagicMock(return_value=(data, 1.0, None)))
    assert lb._openrouter_latex_equiv("x", "y") is False


def test_load_questions_release_filter_and_max_per_task(monkeypatch):
    import livebench.common
    items = [
        {"question_id": "a", "task": "spatial", "category": "reasoning",
         "livebench_release_date": "2024-11-25", "livebench_removal_date": None},
        {"question_id": "b", "task": "spatial", "category": "reasoning",
         "livebench_release_date": "2024-11-25", "livebench_removal_date": None},
        {"question_id": "c", "task": "spatial", "category": "reasoning",
         "livebench_release_date": "2099-01-01", "livebench_removal_date": None},
    ]
    monkeypatch.setattr(livebench.common, "get_hf_dataset", lambda category: list(items))
    qs = lb.load_livebench_questions(["reasoning"], {"2024-11-25"}, 1)
    assert [q["question_id"] for q in qs] == ["a"]  # release-filtered to 2 then capped to 1/task


def test_parse_route_invalid_raises():
    with _pytest.raises(_pytest.importorskip("argparse").ArgumentTypeError):
        lb.parse_route("no-colons")


def test_module_row_key_and_benchmark_row_key(tmp_path, monkeypatch):
    row = {"model_group": "g", "requested_model": "m", "endpoint": "e", "task_id": "t"}
    assert lb.row_key(row) == ("g", "m", "e", "t")
    bench = _bench(tmp_path, monkeypatch)
    assert bench.row_key(row) == ("g", "m", "e", "t")


def test_write_summary_tsv_empty_is_noop(tmp_path):
    path = tmp_path / "empty.tsv"
    lb.write_summary_tsv(path, [])
    assert not path.exists()
