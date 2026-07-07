"""Unit tests for the shared per-call metrics assembler (harness/model_call.py).

Pins the exact field set, the finish_reason fallback, the throughput derivation,
and the key ORDER (harnesses build their TSV columns from row key order, and the
extra-fields insertion point preserves a harness's historical columns).
"""

from __future__ import annotations

from openrouter_testing.harness.model_call import meta_native_fields, summarize_chat_call


META_NATIVE_KEYS = [
    "native_finish_reason", "latency_ms", "generation_time_ms",
    "native_tokens_prompt", "native_tokens_completion", "native_tokens_cached",
    "native_tokens_reasoning", "total_cost_meta", "metadata_error",
]


def test_meta_native_fields_shape_and_mapping():
    meta = {"native_finish_reason": "stop", "latency": 300, "generation_time": 1500,
            "native_tokens_prompt": 40, "native_tokens_completion": 90,
            "native_tokens_cached": 3, "native_tokens_reasoning": 8,
            "total_cost": 0.0019, "metadata_error": None}
    fields = meta_native_fields(meta)
    assert list(fields.keys()) == META_NATIVE_KEYS
    # note the two renames: latency->latency_ms, generation_time->generation_time_ms,
    # total_cost->total_cost_meta
    assert fields["latency_ms"] == 300
    assert fields["generation_time_ms"] == 1500
    assert fields["total_cost_meta"] == 0.0019


def test_meta_native_fields_all_absent_defaults_to_none():
    fields = meta_native_fields({})
    assert set(fields.keys()) == set(META_NATIVE_KEYS)
    assert all(v is None for v in fields.values())


def test_summarize_embeds_meta_native_block_contiguously():
    # the 9 native fields must appear as one contiguous run between finish_reason
    # and provider_name -- proving the helper spliced in without reordering.
    row = summarize_chat_call(_data(), 4.0, None, _meta(), route_matched=True)
    keys = list(row.keys())
    start = keys.index("finish_reason")
    assert keys[start + 1: start + 10] == META_NATIVE_KEYS
    assert keys[start + 10] == "provider_name"


def _data(finish="stop", content="hi", completion=100, reasoning=10, cached=5, cost=0.002):
    return {
        "id": "gen-1",
        "model": "some/model",
        "error": None,
        "choices": [{"finish_reason": finish, "message": {"content": content}}],
        "usage": {
            "prompt_tokens": 40,
            "completion_tokens": completion,
            "cost": cost,
            "prompt_tokens_details": {"cached_tokens": cached},
            "completion_tokens_details": {"reasoning_tokens": reasoning},
        },
    }


def _meta(**over):
    base = {
        "provider_name": "DeepInfra",
        "finish_reason": "stop",
        "native_finish_reason": "stop",
        "latency": 320,
        "generation_time": 2000,
        "native_tokens_prompt": 42,
        "native_tokens_completion": 101,
        "native_tokens_cached": 5,
        "native_tokens_reasoning": 10,
        "total_cost": 0.0021,
        "metadata_error": None,
    }
    base.update(over)
    return base


DEEPSEEK_SHAPED_KEYS = [
    "text", "data", "generation_id", "status_error", "response_error",
    "client_elapsed_sec", "prompt_tokens", "completion_tokens", "cached_tokens",
    "reasoning_tokens", "cost", "finish_reason", "native_finish_reason",
    "latency_ms", "generation_time_ms", "native_tokens_prompt",
    "native_tokens_completion", "native_tokens_cached", "native_tokens_reasoning",
    "total_cost_meta", "metadata_error", "provider_name", "route_matched",
    "throughput_tps",
]


def test_full_field_set_and_order_without_extra():
    row = summarize_chat_call(_data(), 4.0, None, _meta(), route_matched=True)
    assert list(row.keys()) == DEEPSEEK_SHAPED_KEYS
    assert row["text"] == "hi"
    assert row["prompt_tokens"] == 40
    assert row["completion_tokens"] == 100
    assert row["cached_tokens"] == 5
    assert row["reasoning_tokens"] == 10
    assert row["cost"] == 0.002
    assert row["native_tokens_completion"] == 101
    assert row["total_cost_meta"] == 0.0021
    assert row["provider_name"] == "DeepInfra"
    assert row["route_matched"] is True


def test_extra_fields_land_right_after_data():
    row = summarize_chat_call(
        _data(), 4.0, None, _meta(), route_matched=False,
        extra={"request_params": {"x": 1}, "provider_preferences": {"order": ["e"]}},
    )
    keys = list(row.keys())
    assert keys[:4] == ["text", "data", "request_params", "provider_preferences"]
    # and the tail order is preserved
    assert keys[-3:] == ["provider_name", "route_matched", "throughput_tps"]


def test_finish_reason_prefers_meta_then_falls_back_to_body():
    # metadata present -> authoritative
    row = summarize_chat_call(_data(finish="stop"), 4.0, None, _meta(finish_reason="length"), True)
    assert row["finish_reason"] == "length"
    # metadata lagged (no finish_reason) -> body's finish_reason
    lagged = _meta(finish_reason=None, metadata_error="HTTP 404")
    row2 = summarize_chat_call(_data(finish="stop"), 4.0, None, lagged, True)
    assert row2["finish_reason"] == "stop"
    assert row2["metadata_error"] == "HTTP 404"


def test_throughput_prefers_generation_time_then_client_elapsed():
    # generation_time present: 100 tok / (2000ms/1000) = 50 tok/s
    row = summarize_chat_call(_data(completion=100), 4.0, None, _meta(generation_time=2000), True)
    assert abs(row["throughput_tps"] - 50.0) < 1e-9
    # no generation_time: fall back to client elapsed 100/4 = 25 tok/s
    row2 = summarize_chat_call(_data(completion=100), 4.0, None, _meta(generation_time=None), True)
    assert abs(row2["throughput_tps"] - 25.0) < 1e-9
    # no tokens: zero, no ZeroDivision
    row3 = summarize_chat_call(_data(completion=0), 0.0, None, _meta(generation_time=None), True)
    assert row3["throughput_tps"] == 0


# --- shared speed_summary: one definition every harness's summary uses ---------

from openrouter_testing.harness.model_call import speed_summary


def test_speed_summary_resolves_field_name_variants():
    # each harness stores tps / tokens / reasoning / wall-clock under different
    # keys; the shared helper must resolve them all to the same four columns
    livebench = {"throughput_tps": 90, "completion_tokens": 4096, "reasoning_tokens": 3800, "client_elapsed_sec": 40}
    juice = {"p50_client_tps": 45, "completion_tokens": 700}
    noncyber = {"p50_throughput_tps": 60, "native_tokens_completion": 1200,
                "native_tokens_reasoning": 200, "latency_ms": 800}
    assert speed_summary([livebench])["median_tps"] == 90
    assert speed_summary([juice])["median_tps"] == 45
    assert speed_summary([noncyber])["median_tps"] == 60
    # native_* preferred, ms -> sec conversion
    n = speed_summary([noncyber])
    assert n["median_tokens_per_answer"] == 1200 and n["median_reasoning_tokens"] == 200
    assert n["median_sec_per_question"] == 0.8


def test_speed_summary_columns_and_empty():
    cols = {"median_tps", "median_tokens_per_answer", "median_reasoning_tokens", "median_sec_per_question"}
    assert set(speed_summary([{"throughput_tps": 10, "completion_tokens": 5}]).keys()) == cols
    # empty / missing -> zeros, never raises
    assert speed_summary([]) == {k: 0 for k in cols}
    assert speed_summary([{}]) == {k: 0 for k in cols}


def test_speed_summary_takes_median_not_mean():
    rows = [{"throughput_tps": t} for t in (10, 20, 90)]
    assert speed_summary(rows)["median_tps"] == 20
