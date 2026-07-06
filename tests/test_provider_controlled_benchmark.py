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
    "/Users/will/Documents/Github/local/openrouter_testing/benchmarks/2026-07-05/"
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
