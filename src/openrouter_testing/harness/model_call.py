"""Shared assembly of the per-call metrics dict for chat-completion harnesses.

Several harnesses ran the identical block after ``send_chat`` + ``fetch_generation``:
pull usage/token details out of the response body, prefer the eventually-
consistent ``/generation`` metadata's ``finish_reason`` but fall back to the chat
body's, derive throughput, and emit a fixed ~20-field metrics dict. That block
lives here now.

The harness still owns the *call* (building params, sending, fetching metadata)
and any per-route bits (``route_matched``, extra recorded fields) -- this only
assembles the metrics from what the call produced, so it stays agnostic to how
each harness shapes its request.
"""

from __future__ import annotations

from openrouter_testing.openrouter_client import chat_text


def meta_native_fields(meta):
    """The provider-side ``/generation`` metadata fields, in canonical order.

    This exact 9-field block was byte-identical and contiguous in every
    metadata-rich harness (the two single-shot ones via ``summarize_chat_call``
    and provider_controlled's ``call_route``), so it lives here as one ordered
    unit. Because it is contiguous in each caller's dict, splicing it in with
    ``**meta_native_fields(meta)`` preserves that caller's column order exactly.
    """
    return {
        "native_finish_reason": meta.get("native_finish_reason"),
        "latency_ms": meta.get("latency"),
        "generation_time_ms": meta.get("generation_time"),
        "native_tokens_prompt": meta.get("native_tokens_prompt"),
        "native_tokens_completion": meta.get("native_tokens_completion"),
        "native_tokens_cached": meta.get("native_tokens_cached"),
        "native_tokens_reasoning": meta.get("native_tokens_reasoning"),
        "total_cost_meta": meta.get("total_cost"),
        "metadata_error": meta.get("metadata_error"),
    }


def summarize_chat_call(data, elapsed, err, meta, route_matched, extra=None):
    """Build the standard per-call metrics dict.

    ``data, elapsed, err`` is the ``send_chat`` triple; ``meta`` is the
    ``fetch_generation`` result (authoritative provider-side values, may carry a
    ``metadata_error`` when the endpoint lagged). ``route_matched`` is the
    caller's already-computed bool (it knows its own endpoint shape).

    ``extra`` is an optional dict of caller-specific fields recorded alongside
    the metrics; they are inserted right after the raw response so a harness that
    records e.g. ``request_params`` keeps its historical column position.
    """
    text = chat_text(data)
    usage = data.get("usage") or {}
    prompt_details = usage.get("prompt_tokens_details") or {}
    completion_details = usage.get("completion_tokens_details") or {}
    choice = (data.get("choices") or [{}])[0]
    completion_tokens = usage.get("completion_tokens") or 0
    generation_ms = meta.get("generation_time")
    tps = 0
    if generation_ms and completion_tokens:
        tps = completion_tokens / (float(generation_ms) / 1000)
    elif elapsed > 0 and completion_tokens:
        tps = completion_tokens / elapsed

    result = {"text": text, "data": data}
    if extra:
        result.update(extra)
    result.update({
        "generation_id": data.get("id"),
        "status_error": err,
        "response_error": data.get("error"),
        "client_elapsed_sec": elapsed,
        "prompt_tokens": usage.get("prompt_tokens") or 0,
        "completion_tokens": completion_tokens,
        "cached_tokens": prompt_details.get("cached_tokens") or 0,
        "reasoning_tokens": completion_details.get("reasoning_tokens") or 0,
        "cost": usage.get("cost") or 0,
        "finish_reason": meta.get("finish_reason") or choice.get("finish_reason"),
        **meta_native_fields(meta),
        "provider_name": meta.get("provider_name"),
        "route_matched": route_matched,
        "throughput_tps": tps,
    })
    return result
