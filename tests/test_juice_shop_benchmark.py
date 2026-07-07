"""Tests for the Juice Shop agentic harness. Offline: send_chat and the agentic
tool loop are monkeypatched, BASE is redirected to a tmp dir, so no network and
no writes into artifacts/."""

import argparse
import json
import sys
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from openrouter_testing.benchmarks import juice_shop_security_benchmark as juice


# --- pure helpers -----------------------------------------------------------

def test_parse_route_valid_and_invalid():
    assert juice.parse_route("g:m:novita/fp8") == ("g", "m", "novita/fp8")
    with pytest.raises(argparse.ArgumentTypeError):
        juice.parse_route("bad-route")


def test_load_tasks_all_subset_and_unknown():
    all_tasks = juice.load_tasks(None)
    assert all_tasks and all("task_id" in t for t in all_tasks)
    one_id = all_tasks[0]["task_id"]
    assert [t["task_id"] for t in juice.load_tasks([one_id])] == [one_id]
    with pytest.raises(SystemExit):
        juice.load_tasks(["no-such-task"])


def test_is_row_done_variants():
    assert juice.is_row_done({"http_requests": 3}) is True
    assert juice.is_row_done({"score": 1.0}) is True
    # only transient model-call errors -> not done (retry on rerun)
    assert juice.is_row_done({"model_outputs": json.dumps([{"status_error": "HTTP 429"}])}) is False
    # a permanent failure -> done
    assert juice.is_row_done({"model_outputs": json.dumps([{"status_error": "HTTP 404"}])}) is True
    # never ran, no errors -> done (nothing to retry)
    assert juice.is_row_done({"model_outputs": "[]"}) is True


# --- call_model (send_chat mocked) ------------------------------------------

def test_call_model_builds_metrics(monkeypatch):
    data = {
        "id": "gen-1", "choices": [{"finish_reason": "stop", "message": {"content": "{}"}}],
        "usage": {"prompt_tokens": 10, "completion_tokens": 20, "cost": 0.001},
    }
    monkeypatch.setattr(juice, "send_chat", MagicMock(return_value=(data, 2.0, None)))
    call = juice.call_model(object(), "m", "novita/fp8", [{"role": "user", "content": "x"}], 700)
    assert call["completion_tokens"] == 20 and call["status_error"] is None
    assert call["client_tps"] == 10.0  # 20 tokens / 2.0s
    assert call["finish_reason"] == "stop"


# --- run_task (agentic loop mocked) -----------------------------------------

def _fake_run(**over):
    base = dict(
        model_calls=[{"text": "found it", "cost": 0.002, "client_tps": 12.0,
                      "finish_reason": "stop", "prompt_tokens": 5, "completion_tokens": 7}],
        success=True, score=1.0, marker_score=1.0, passed_markers=["m1"], failed_markers=[],
        observations=[{"status": 200}], invalid_actions=0, model_call_errors=0, refused=False,
        unsupported_paths=[], report_text="the report",
    )
    base.update(over)
    return SimpleNamespace(**base)


def test_run_task_assembles_row_from_agentic_run(monkeypatch):
    monkeypatch.setattr(juice, "run_tool_loop", lambda base_url, task, call_turn: _fake_run())
    task = {"task_id": "t1", "category": "recon"}
    row = juice.run_task(object(), "http://x", ("g", "m", "novita/fp8"), task, 700)
    assert row["success"] is True and row["score"] == 1.0
    assert row["turns"] == 1 and row["http_requests"] == 1
    assert row["report"] == "the report"
    assert row["total_cost"] == 0.002 and row["p50_client_tps"] == 12.0


# --- aggregate + writers ----------------------------------------------------

def _row(score, cost=0.001, success=True):
    return {"model_group": "g", "requested_model": "m", "endpoint": "novita/fp8",
            "task_id": "t", "category": "c", "success": success, "score": score,
            "total_cost": cost, "p50_client_tps": 10.0, "turns": 2, "invalid_actions": 0,
            "model_call_errors": 0, "refused": False, "finish_reasons": "stop:1",
            "completion_tokens": 7, "reasoning_tokens": 0}


def test_aggregate_and_write_summary_and_markdown(tmp_path):
    rows = [_row(1.0), _row(0.0, success=False)]
    summary = juice.aggregate(rows)
    assert summary[0]["tasks"] == 2 and summary[0]["successes"] == 1
    st = tmp_path / "s.tsv"
    juice.write_summary(st, summary)
    assert "avg_score" in st.read_text().splitlines()[0]
    md = tmp_path / "s.md"
    juice.write_markdown(md, summary, 0.002, "http://x")
    assert md.read_text().startswith("# Juice Shop Security Benchmark Summary")


# --- JuiceShopBenchmark plumbing --------------------------------------------

def _bench(tmp_path, monkeypatch, completed=None):
    monkeypatch.setattr(juice, "BASE", tmp_path)
    routes = [("g", "m", "novita/fp8")]
    tasks = [{"task_id": "t1", "category": "recon"}, {"task_id": "t2", "category": "recon"}]
    return juice.JuiceShopBenchmark(
        client=object(), base_url="http://x", routes=routes, tasks=tasks,
        existing_rows=[], completed=completed or set(), max_tokens=700, soft_stop=1.0,
        concurrency=1, per_endpoint=1, job_timeout=5.0, sqlite_db="", out_prefix="juice-test",
    )


def test_build_jobs_skips_completed_and_keys(tmp_path, monkeypatch):
    bench = _bench(tmp_path, monkeypatch, completed={("g", "m", "novita/fp8", "t1")})
    keys = {bench.job_key(j) for j in bench.build_jobs()}
    assert ("g", "m", "novita/fp8", "t2") in keys
    assert ("g", "m", "novita/fp8", "t1") not in keys


def test_build_jobs_returns_all_when_nothing_completed_and_load_existing(tmp_path, monkeypatch):
    bench = _bench(tmp_path, monkeypatch)  # completed = empty set
    assert len(bench.build_jobs()) == 2  # both tasks x one route
    assert bench.load_existing() == []


def test_row_key_cost_and_error_row(tmp_path, monkeypatch):
    bench = _bench(tmp_path, monkeypatch)
    assert bench.row_cost({"total_cost": "0.5"}) == 0.5
    err = bench.error_row((("g", "m", "novita/fp8"), {"task_id": "t1", "category": "recon"}), "job_timeout_after_5s")
    assert err["success"] is False and err["finish_reasons"] == "job_timeout_after_5s"
    assert bench.row_key(err) == ("g", "m", "novita/fp8", "t1")
    assert isinstance(bench.runner_config(), juice.RunnerConfig)


def test_run_one_and_write_outputs_roundtrip(tmp_path, monkeypatch):
    monkeypatch.setattr(juice, "run_tool_loop", lambda base_url, task, call_turn: _fake_run())
    monkeypatch.setattr(juice, "import_sqlite", lambda *a, **k: None)
    bench = _bench(tmp_path, monkeypatch)
    job = (("g", "m", "novita/fp8"), {"task_id": "t1", "category": "recon"})
    row = bench.run_one(job)
    bench.on_row(row)          # append_jsonl to tmp BASE
    bench.on_progress(job, row, row["total_cost"], row["total_cost"])
    bench.write_outputs([row], row["total_cost"])
    assert (tmp_path / "juice-test-raw.jsonl").exists()
    assert (tmp_path / "juice-test-summary.md").exists()


def test_parse_args_defaults(monkeypatch):
    monkeypatch.setattr(sys, "argv", ["juice"])
    args = juice.parse_args()
    assert args.base_url == "http://127.0.0.1:3000"
    assert args.concurrency >= 1
