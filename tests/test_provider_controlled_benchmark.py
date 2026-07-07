"""Regression tests for provider_controlled_benchmark.py's call_route,
particularly its automatic recovery from a degenerate greedy-decoding
repetition loop (observed live with qwen/qwen3.5-35b-a3b: a model burns its
entire token budget on reasoning and never emits a visible answer, regardless
of how large the budget is, because it has fallen into a verbatim repeating
loop rather than genuinely long -- if verbose -- reasoning).

That module lives in a directory whose name is not a valid Python identifier
(digits/hyphens), so it is loaded directly from its absolute path via
importlib, same pattern as tests/test_noncyber_runner_resume.py. Module import
must not touch the network.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path
from unittest.mock import MagicMock

import pytest

MODULE_PATH = Path(
    "/Users/will/Documents/Github/local/openrouter_testing/src/openrouter_testing/benchmarks/"
    "provider_controlled_benchmark.py"
)


@pytest.fixture()
def mod():
    spec = importlib.util.spec_from_file_location("provider_controlled_benchmark", MODULE_PATH)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def _usage(completion_tokens, reasoning_tokens):
    return {
        "completion_tokens": completion_tokens,
        "completion_tokens_details": {"reasoning_tokens": reasoning_tokens},
    }


# ---------------------------------------------------------------------------
# reasoning_budget
# ---------------------------------------------------------------------------


def test_reasoning_budget_reserves_fixed_floor_for_the_answer(mod):
    assert mod.reasoning_budget(4096) == 4096 - mod.RESERVED_FOR_ANSWER_TOKENS
    assert mod.reasoning_budget(6000) == 6000 - mod.RESERVED_FOR_ANSWER_TOKENS


def test_reasoning_budget_scales_with_max_tokens_not_a_fixed_ratio(mod):
    # The bug this replaces: reasoning.effort sizes its budget as a RATIO of
    # max_tokens, so raising max_tokens alone raises the reasoning budget
    # proportionally too. An absolute reserve must NOT do that -- the gap
    # between max_tokens and the reasoning budget should stay constant.
    low = mod.reasoning_budget(4096)
    high = mod.reasoning_budget(6000)
    assert high - low == 6000 - 4096


def test_reasoning_budget_has_a_floor_for_small_max_tokens(mod):
    assert mod.reasoning_budget(500) == mod.MIN_REASONING_TOKENS
    assert mod.reasoning_budget(0) == mod.MIN_REASONING_TOKENS


# ---------------------------------------------------------------------------
# _is_degenerate_reasoning_loop
# ---------------------------------------------------------------------------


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
    # Truncated, but reasoning was a modest share of the budget -- just needed
    # a bit more room, not a repetition loop.
    data = {"choices": [{"finish_reason": "length"}], "usage": _usage(6000, 2000)}
    assert mod._is_degenerate_reasoning_loop(None, "", data) is False


def test_degenerate_when_reasoning_dominates_truncated_empty_response(mod):
    data = {"choices": [{"finish_reason": "length"}], "usage": _usage(6000, 5280)}
    assert mod._is_degenerate_reasoning_loop(None, "", data) is True


# ---------------------------------------------------------------------------
# call_route retry behavior
# ---------------------------------------------------------------------------


class FakeTask:
    task_id = "shell_reasoning"
    category = "debugging"
    prompt = "find a command"
    checks = ()


def test_call_route_retries_with_repetition_penalty_on_degenerate_loop(mod, monkeypatch):
    stuck_response = {
        "id": "gen-1",
        "model": "qwen/qwen3.5-35b-a3b",
        "choices": [{"finish_reason": "length", "message": {"content": ""}}],
        "usage": _usage(6000, 5280),
    }
    recovered_response = {
        "id": "gen-2",
        "model": "qwen/qwen3.5-35b-a3b",
        "choices": [{"finish_reason": "stop", "message": {"content": "find src -name '*.ts'"}}],
        "usage": _usage(4000, 3800),
    }

    send_chat_mock = MagicMock(side_effect=[
        (stuck_response, 26.0, None),
        (recovered_response, 18.0, None),
    ])
    monkeypatch.setattr(mod, "send_chat", send_chat_mock)
    monkeypatch.setattr(mod, "fetch_generation", lambda client, gen_id: {"finish_reason": "stop"})

    row = mod.call_route(MagicMock(), "qwen35-35b-fast", "qwen/qwen3.5-35b-a3b", "wandb/fp8", FakeTask(), 1, 6000)

    assert send_chat_mock.call_count == 2
    assert row["repetition_penalty_retry"] is True
    assert row["output_text"] == "find src -name '*.ts'"
    assert row["request_params"]["repetition_penalty"] == 1.1
    _, retry_kwargs = send_chat_mock.call_args
    assert retry_kwargs["repetition_penalty"] == 1.1
    # Live-verified: capping reasoning.max_tokens changes the decoding path
    # enough that repetition_penalty=1.1 no longer reliably recovers combined
    # with it. The retry must drop the reasoning cap, not inherit it.
    assert "reasoning" not in retry_kwargs
    assert "reasoning" not in row["request_params"]


def test_call_route_keeps_original_row_when_retry_also_truncates(mod, monkeypatch):
    stuck_response = {
        "id": "gen-1",
        "model": "qwen/qwen3.5-35b-a3b",
        "choices": [{"finish_reason": "length", "message": {"content": ""}}],
        "usage": _usage(6000, 5280),
    }
    still_stuck_response = {
        "id": "gen-2",
        "model": "qwen/qwen3.5-35b-a3b",
        "choices": [{"finish_reason": "length", "message": {"content": ""}}],
        "usage": _usage(6000, 5900),
    }

    send_chat_mock = MagicMock(side_effect=[
        (stuck_response, 26.0, None),
        (still_stuck_response, 27.0, None),
    ])
    monkeypatch.setattr(mod, "send_chat", send_chat_mock)
    monkeypatch.setattr(mod, "fetch_generation", lambda client, gen_id: {"finish_reason": "length"})

    row = mod.call_route(MagicMock(), "qwen35-35b-fast", "qwen/qwen3.5-35b-a3b", "wandb/fp8", FakeTask(), 1, 6000)

    assert send_chat_mock.call_count == 2
    assert row["repetition_penalty_retry"] is False
    assert row["output_text"] == ""
    assert "repetition_penalty" not in row["request_params"]


def test_call_route_does_not_retry_on_ordinary_success(mod, monkeypatch):
    ok_response = {
        "id": "gen-1",
        "model": "qwen/qwen3.5-35b-a3b",
        "choices": [{"finish_reason": "stop", "message": {"content": "an answer"}}],
        "usage": _usage(200, 50),
    }
    send_chat_mock = MagicMock(return_value=(ok_response, 5.0, None))
    monkeypatch.setattr(mod, "send_chat", send_chat_mock)
    monkeypatch.setattr(mod, "fetch_generation", lambda client, gen_id: {"finish_reason": "stop"})

    row = mod.call_route(MagicMock(), "g", "m", "e", FakeTask(), 1, 1800)

    assert send_chat_mock.call_count == 1
    assert row["repetition_penalty_retry"] is False


# ---------------------------------------------------------------------------
# finish_reason fallback -- real bug: when the eventually-consistent
# /generation metadata endpoint lags (fetch_generation returns a
# metadata_error, no finish_reason), a call that genuinely returned a complete
# "stop" answer was recorded with finish_reason=None. That excluded a good
# answer from stop-only quality aggregates AND made is_row_done() treat the
# success as not-done, so a resume re-ran (and re-paid for) an already-good
# call. The chat-completion body's own finish_reason must be the fallback.
# ---------------------------------------------------------------------------


def test_call_route_falls_back_to_body_finish_reason_when_metadata_lags(mod, monkeypatch):
    ok_response = {
        "id": "gen-1",
        "model": "some/model",
        "choices": [{"finish_reason": "stop", "message": {"content": "a complete answer"}}],
        "usage": _usage(120, 20),
    }
    send_chat_mock = MagicMock(return_value=(ok_response, 5.0, None))
    monkeypatch.setattr(mod, "send_chat", send_chat_mock)
    # Simulate the metadata endpoint never propagating for this generation.
    monkeypatch.setattr(mod, "fetch_generation", lambda client, gen_id: {"metadata_error": "HTTP 404"})

    row = mod.call_route(MagicMock(), "g", "some/model", "novita/fp8", FakeTask(), 1, 6000)

    # The body said "stop"; metadata gave nothing -> the row must record "stop",
    # not None, so downstream aggregation and resume treat it as the success it is.
    assert row["finish_reason"] == "stop"
    assert row["output_text"] == "a complete answer"
    assert row["metadata_error"] == "HTTP 404"


def test_call_route_prefers_metadata_finish_reason_when_present(mod, monkeypatch):
    # When metadata IS available it wins (it's the authoritative provider-side
    # value); the body is only a fallback.
    ok_response = {
        "id": "gen-1",
        "model": "some/model",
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
        "id": "gen-1",
        "model": "m",
        "choices": [{"finish_reason": "stop", "message": {"content": "an answer"}}],
        "usage": _usage(200, 50),
    }
    send_chat_mock = MagicMock(return_value=(ok_response, 5.0, None))
    monkeypatch.setattr(mod, "send_chat", send_chat_mock)
    monkeypatch.setattr(mod, "fetch_generation", lambda client, gen_id: {"finish_reason": "stop"})

    row = mod.call_route(MagicMock(), "g", "m", "e", FakeTask(), 1, 4096)

    _, kwargs = send_chat_mock.call_args
    assert kwargs["reasoning"] == {"max_tokens": mod.reasoning_budget(4096)}
    assert row["request_params"]["reasoning"] == {"max_tokens": mod.reasoning_budget(4096)}
