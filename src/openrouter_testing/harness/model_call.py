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

import statistics

from openrouter_testing.openrouter_client import chat_text


def speed_summary(rows):
    """Standard speed/volume metrics for a group of result rows, as one shared
    definition so every harness summary reports the same four columns.

    Tolerant of the field-name variants that grew across harnesses -- throughput
    is stored as ``throughput_tps`` / ``p50_client_tps`` / ``p50_throughput_tps``
    / ``client_tps``; completion volume as ``native_tokens_completion`` /
    ``completion_tokens``; reasoning as ``native_tokens_reasoning`` /
    ``reasoning_tokens``; wall-clock as ``client_elapsed_sec`` /
    ``generation_time_ms`` / ``latency_ms`` -- so a caller just splices in
    ``**speed_summary(items)`` regardless of which harness produced the rows.

    Add a metric here once and every harness's summary gains it. Returns median
    tps (throughput), tokens-per-answer (tpa), reasoning tokens, and wall-clock
    seconds per question.
    """
    def med(values):
        values = [v for v in values if v]
        return round(statistics.median(values), 2) if values else 0

    def tps(row):
        return float(row.get("throughput_tps") or row.get("p50_client_tps")
                     or row.get("p50_throughput_tps") or row.get("client_tps") or 0)

    def tpa(row):
        return int(row.get("native_tokens_completion") or row.get("completion_tokens") or 0)

    def reasoning(row):
        return int(row.get("native_tokens_reasoning") or row.get("reasoning_tokens") or 0)

    def seconds(row):
        if row.get("client_elapsed_sec"):
            return float(row["client_elapsed_sec"])
        if row.get("generation_time_ms") not in (None, ""):
            return float(row["generation_time_ms"]) / 1000
        if row.get("latency_ms") not in (None, ""):
            return float(row["latency_ms"]) / 1000
        return 0

    return {
        "median_tps": med([tps(r) for r in rows]),
        "median_tokens_per_answer": med([tpa(r) for r in rows]),
        "median_reasoning_tokens": med([reasoning(r) for r in rows]),
        "median_sec_per_question": med([seconds(r) for r in rows]),
    }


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
