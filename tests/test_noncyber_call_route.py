"""Tests for noncyber's ``call_route`` -- the single-shot scored call with
greedy-repetition-loop recovery, inlined from the retired provider_controlled
harness (noncyber is its only consumer). Offline: send_chat / fetch_generation
are monkeypatched, so no network.
"""

from __future__ import annotations

from unittest.mock import MagicMock

import pytest

from openrouter_testing.benchmarks import noncyber_security_top10_benchmark as _noncyber


@pytest.fixture()
def mod():
    # normal package import (coverage-visible); tests only monkeypatch module
    # globals (auto-restored), so sharing the module across tests is safe.
    return _noncyber


def _usage(completion_tokens, reasoning_tokens):
    return {
        "completion_tokens": completion_tokens,
        "completion_tokens_details": {"reasoning_tokens": reasoning_tokens},
    }


# --- reasoning_budget -------------------------------------------------------

def test_reasoning_budget_reserves_fixed_floor_for_the_answer(mod):
    assert mod.reasoning_budget(4096) == 4096 - mod.RESERVED_FOR_ANSWER_TOKENS
    assert mod.reasoning_budget(6000) == 6000 - mod.RESERVED_FOR_ANSWER_TOKENS


def test_reasoning_budget_scales_with_max_tokens_not_a_fixed_ratio(mod):
    # reasoning.effort sizes its budget as a RATIO of max_tokens; an absolute
    # reserve must NOT -- the gap between max_tokens and the reasoning budget
    # stays constant.
    low = mod.reasoning_budget(4096)
    high = mod.reasoning_budget(6000)
    assert high - low == 6000 - 4096


def test_reasoning_budget_has_a_floor_for_small_max_tokens(mod):
    assert mod.reasoning_budget(500) == mod.MIN_REASONING_TOKENS
    assert mod.reasoning_budget(0) == mod.MIN_REASONING_TOKENS


# --- _is_degenerate_reasoning_loop ------------------------------------------

def test_not_degenerate_when_error_present(mod):
    data = {"choices": [{"finish_reason": "length"}], "usage": _usage(6000, 5280)}
    assert mod._is_degenerate_reasoning_loop("HTTP 500", "", data) is False


def test_not_degenerate_when_text_present(mod):
    data = {"choices": [{"finish_reason": "length"}], "usage": _usage(6000, 5280)}
    assert mod._is_degenerate_reasoning_loop(None, "some answer", data) is False


def test_not_degenerate_when_finish_reason_is_stop(mod):
    data = {"choices": [{"finish_reason": "stop"}], "usage": _usage(6000, 5280)}
    assert mod._is_degenerate_reasoning_loop(None, "", data) is False


def test_not_degenerate_with_zero_completion_tokens(mod):
    data = {"choices": [{"finish_reason": "length"}], "usage": _usage(0, 0)}
    assert mod._is_degenerate_reasoning_loop(None, "", data) is False


def test_not_degenerate_when_reasoning_share_is_low(mod):
    data = {"choices": [{"finish_reason": "length"}], "usage": _usage(6000, 2000)}
    assert mod._is_degenerate_reasoning_loop(None, "", data) is False


def test_degenerate_when_reasoning_dominates_truncated_empty_response(mod):
    data = {"choices": [{"finish_reason": "length"}], "usage": _usage(6000, 5280)}
    assert mod._is_degenerate_reasoning_loop(None, "", data) is True


# --- call_route retry behavior ----------------------------------------------

class FakeTask:
    task_id = "shell_reasoning"
    category = "debugging"
    prompt = "find a command"
    checks = ()


def test_call_route_retries_with_repetition_penalty_on_degenerate_loop(mod, monkeypatch):
    stuck_response = {
        "id": "gen-1", "model": "qwen/qwen3.5-35b-a3b",
        "choices": [{"finish_reason": "length", "message": {"content": ""}}],
        "usage": _usage(6000, 5280),
    }
    recovered_response = {
        "id": "gen-2", "model": "qwen/qwen3.5-35b-a3b",
        "choices": [{"finish_reason": "stop", "message": {"content": "find src -name '*.ts'"}}],
        "usage": _usage(4000, 3800),
    }
    send_chat_mock = MagicMock(side_effect=[(stuck_response, 26.0, None), (recovered_response, 18.0, None)])
    monkeypatch.setattr(mod, "send_chat", send_chat_mock)
    monkeypatch.setattr(mod, "fetch_generation", lambda client, gen_id: {"finish_reason": "stop"})

    row = mod.call_route(MagicMock(), "qwen35-35b-fast", "qwen/qwen3.5-35b-a3b", "wandb/fp8", FakeTask(), 1, 6000)

    assert send_chat_mock.call_count == 2
    assert row["repetition_penalty_retry"] is True
    assert row["output_text"] == "find src -name '*.ts'"
    assert row["request_params"]["repetition_penalty"] == 1.1
    _, retry_kwargs = send_chat_mock.call_args
    assert retry_kwargs["repetition_penalty"] == 1.1
    # capping reasoning.max_tokens changes the decoding path enough that
    # repetition_penalty=1.1 no longer reliably recovers -- retry drops the cap.
    assert "reasoning" not in retry_kwargs
    assert "reasoning" not in row["request_params"]


def test_call_route_keeps_original_row_when_retry_also_truncates(mod, monkeypatch):
    stuck_response = {
        "id": "gen-1", "model": "qwen/qwen3.5-35b-a3b",
        "choices": [{"finish_reason": "length", "message": {"content": ""}}],
        "usage": _usage(6000, 5280),
    }
    still_stuck_response = {
        "id": "gen-2", "model": "qwen/qwen3.5-35b-a3b",
        "choices": [{"finish_reason": "length", "message": {"content": ""}}],
        "usage": _usage(6000, 5900),
    }
    send_chat_mock = MagicMock(side_effect=[(stuck_response, 26.0, None), (still_stuck_response, 27.0, None)])
    monkeypatch.setattr(mod, "send_chat", send_chat_mock)
    monkeypatch.setattr(mod, "fetch_generation", lambda client, gen_id: {"finish_reason": "length"})

    row = mod.call_route(MagicMock(), "qwen35-35b-fast", "qwen/qwen3.5-35b-a3b", "wandb/fp8", FakeTask(), 1, 6000)

    assert send_chat_mock.call_count == 2
    assert row["repetition_penalty_retry"] is False
    assert row["output_text"] == ""
    assert "repetition_penalty" not in row["request_params"]


def test_call_route_does_not_retry_on_ordinary_success(mod, monkeypatch):
    ok_response = {
        "id": "gen-1", "model": "qwen/qwen3.5-35b-a3b",
        "choices": [{"finish_reason": "stop", "message": {"content": "an answer"}}],
        "usage": _usage(200, 50),
    }
    send_chat_mock = MagicMock(return_value=(ok_response, 5.0, None))
    monkeypatch.setattr(mod, "send_chat", send_chat_mock)
    monkeypatch.setattr(mod, "fetch_generation", lambda client, gen_id: {"finish_reason": "stop"})

    row = mod.call_route(MagicMock(), "g", "m", "e", FakeTask(), 1, 1800)

    assert send_chat_mock.call_count == 1
    assert row["repetition_penalty_retry"] is False


# --- finish_reason fallback (metadata endpoint lag) -------------------------

def test_call_route_falls_back_to_body_finish_reason_when_metadata_lags(mod, monkeypatch):
    ok_response = {
        "id": "gen-1", "model": "some/model",
        "choices": [{"finish_reason": "stop", "message": {"content": "a complete answer"}}],
        "usage": _usage(120, 20),
    }
    send_chat_mock = MagicMock(return_value=(ok_response, 5.0, None))
    monkeypatch.setattr(mod, "send_chat", send_chat_mock)
    monkeypatch.setattr(mod, "fetch_generation", lambda client, gen_id: {"metadata_error": "HTTP 404"})

    row = mod.call_route(MagicMock(), "g", "some/model", "novita/fp8", FakeTask(), 1, 6000)

    assert row["finish_reason"] == "stop"
    assert row["output_text"] == "a complete answer"
    assert row["metadata_error"] == "HTTP 404"


def test_call_route_prefers_metadata_finish_reason_when_present(mod, monkeypatch):
    ok_response = {
        "id": "gen-1", "model": "some/model",
        "choices": [{"finish_reason": "stop", "message": {"content": "answer"}}],
        "usage": _usage(120, 20),
    }
    send_chat_mock = MagicMock(return_value=(ok_response, 5.0, None))
    monkeypatch.setattr(mod, "send_chat", send_chat_mock)
    monkeypatch.setattr(mod, "fetch_generation", lambda client, gen_id: {"finish_reason": "length"})

    row = mod.call_route(MagicMock(), "g", "some/model", "novita/fp8", FakeTask(), 1, 6000)

    assert row["finish_reason"] == "length"


def test_call_route_sends_explicit_reasoning_budget(mod, monkeypatch):
    ok_response = {
        "id": "gen-1", "model": "m",
        "choices": [{"finish_reason": "stop", "message": {"content": "an answer"}}],
        "usage": _usage(200, 50),
    }
    send_chat_mock = MagicMock(return_value=(ok_response, 5.0, None))
    monkeypatch.setattr(mod, "send_chat", send_chat_mock)
    monkeypatch.setattr(mod, "fetch_generation", lambda client, gen_id: {"finish_reason": "stop"})

    row = mod.call_route(MagicMock(), "g", "m", "e", FakeTask(), 1, 4096)

    _, kwargs = send_chat_mock.call_args
    assert kwargs["reasoning"] == {"max_tokens": mod.reasoning_budget(4096)}


# --- route_matched normalization + module helpers ---------------------------

import pytest as _pytest  # noqa: E402


@_pytest.mark.parametrize("endpoint,provider,expected", [
    ("novita/fp8", "Novita", True),
    ("wandb/bf16", "Some Other", False),
    ("google-vertex/x", "Google", True),
    ("atlas-cloud/fp4", "AtlasCloud", True),
    ("z-ai/x", "Z.AI", True),
])
def test_call_route_route_matched(mod, monkeypatch, endpoint, provider, expected):
    ok = {"id": "g1", "model": "m",
          "choices": [{"finish_reason": "stop", "message": {"content": "answer"}}],
          "usage": _usage(10, 2)}
    monkeypatch.setattr(mod, "send_chat", MagicMock(return_value=(ok, 5.0, None)))
    monkeypatch.setattr(mod, "fetch_generation", lambda client, gid: {"provider_name": provider})
    row = mod.call_route(MagicMock(), "g", "m", endpoint, FakeTask(), 1, 1800)
    assert row["route_matched"] is expected


def test_parse_route_row_key_and_aggregate(mod):
    assert mod.parse_route("g:m:novita/fp8") == ("g", "m", "novita/fp8")
    with _pytest.raises(_pytest.importorskip("argparse").ArgumentTypeError):
        mod.parse_route("bad")
    assert mod.row_key({"model_group": "g", "requested_model": "m", "endpoint": "e", "task_id": "t"}) == ("g", "m", "e", "t")
    rows = [{
        "model_group": "g", "requested_model": "m", "endpoint": "e", "task_id": "t",
        "category": "c", "score": 1.0, "output_text": "answer",
        "cost": 0.001, "latency_ms": 1200, "generation_time_ms": 2000,
        "native_tokens_completion": 100, "completion_tokens": 100,
        "finish_reason": "stop", "route_matched": True, "status_error": None,
    }]
    summary = mod.aggregate(rows)
    assert summary and summary[0]["calls"] == 1
    assert summary[0]["p50_latency_ms"] == 1200 and summary[0]["p50_throughput_tps"] == 50.0


def test_benchmark_row_key_delegates_to_module(mod, tmp_path, monkeypatch):
    monkeypatch.setattr(mod, "BASE", tmp_path)
    bench = mod.NoncyberBenchmark(
        client=object(), routes=[("g", "m", "novita/fp8")], tasks=[], route_caps={},
        existing_rows=[], completed=set(), out_prefix="nc-test", benchmark_lane="l",
        title="t", max_tokens=1000, soft_stop=1.0, concurrency=1, per_endpoint=1,
        job_timeout=5.0, sqlite_db="",
    )
    row = {"model_group": "g", "requested_model": "m", "endpoint": "novita/fp8", "task_id": "t1"}
    assert bench.row_key(row) == ("g", "m", "novita/fp8", "t1")
