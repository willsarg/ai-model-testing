#!/usr/bin/env python3
import csv
import importlib.util
import json
import os
import statistics
import argparse
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from collections import Counter, defaultdict
from pathlib import Path

from openrouter_testing.config import ARTIFACTS_DIR, DEFAULT_DB_PATH, load_project_env
from openrouter_testing.harness.runner import Runner, RunnerConfig
from openrouter_testing.openrouter_client import chat_text, fetch_generation, make_client, send_chat

SCRIPT_DIR = Path(__file__).resolve().parent
BASE = ARTIFACTS_DIR / "2026-07-05"
spec = importlib.util.spec_from_file_location("bench", SCRIPT_DIR / "openrouter_benchmark.py")
bench = importlib.util.module_from_spec(spec)
spec.loader.exec_module(bench)


ROUTES = [
    ("qwen", "qwen/qwen3-coder", "google-vertex/us-south1"),
    ("qwen", "qwen/qwen3-coder", "deepinfra/turbo"),
    ("qwen", "qwen/qwen3-coder", "venice/fp8"),
    ("qwen", "qwen/qwen3-coder", "novita/fp8"),
    ("qwen", "qwen/qwen3-coder", "wandb/bf16"),
    ("mimo", "xiaomi/mimo-v2.5-pro", "xiaomi/fp8"),
    ("mimo", "xiaomi/mimo-v2.5-pro", "deepinfra/fp8"),
    ("mimo", "xiaomi/mimo-v2.5-pro", "atlas-cloud/fp8"),
    ("mimo", "xiaomi/mimo-v2.5-pro", "novita"),
    ("minimax", "minimax/minimax-m3", "minimax/fp8"),
    ("minimax", "minimax/minimax-m3", "deepinfra/bf16"),
    ("minimax", "minimax/minimax-m3", "novita/fp8"),
    ("minimax", "minimax/minimax-m3", "atlas-cloud/fp8"),
    ("minimax", "minimax/minimax-m3", "together"),
    ("minimax", "minimax/minimax-m3", "parasail/fp8"),
    ("glm", "z-ai/glm-5.2", "streamlake/fp8"),
    ("glm", "z-ai/glm-5.2", "novita/fp8"),
    ("glm", "z-ai/glm-5.2", "deepinfra/fp4"),
    ("glm", "z-ai/glm-5.2", "fireworks"),
    ("glm", "z-ai/glm-5.2", "wandb/fp4"),
    ("glm", "z-ai/glm-5.2", "together"),
    ("glm", "z-ai/glm-5.2", "wafer/fp4"),
    ("deepseek-pro", "deepseek/deepseek-v4-pro", "deepseek"),
    ("deepseek-pro", "deepseek/deepseek-v4-pro", "deepinfra/fp4"),
    ("deepseek-pro", "deepseek/deepseek-v4-pro", "novita/fp8"),
    ("deepseek-pro", "deepseek/deepseek-v4-pro", "parasail/fp8"),
    ("deepseek-pro", "deepseek/deepseek-v4-pro", "together"),
    ("deepseek-pro", "deepseek/deepseek-v4-pro", "venice"),
    ("deepseek-pro", "deepseek/deepseek-v4-pro", "atlas-cloud/fp4"),
    ("deepseek-flash", "deepseek/deepseek-v4-flash", "deepinfra/fp4"),
    ("deepseek-flash", "deepseek/deepseek-v4-flash", "parasail/fp8"),
    ("deepseek-flash", "deepseek/deepseek-v4-flash", "novita/fp8"),
    ("deepseek-flash", "deepseek/deepseek-v4-flash", "fireworks"),
    ("deepseek-flash", "deepseek/deepseek-v4-flash", "atlas-cloud/fp4"),
    ("deepseek-flash", "deepseek/deepseek-v4-flash", "venice"),
    ("deepseek-flash", "deepseek/deepseek-v4-flash", "deepseek"),
    ("kimi", "moonshotai/kimi-k2.7-code", "deepinfra/fp4"),
    ("kimi", "moonshotai/kimi-k2.7-code", "together"),
    ("kimi", "moonshotai/kimi-k2.7-code", "venice/int4"),
    ("kimi", "moonshotai/kimi-k2.7-code", "novita/int4"),
    ("kimi", "moonshotai/kimi-k2.7-code", "parasail/int4"),
    ("kimi", "moonshotai/kimi-k2.7-code", "atlas-cloud/int4"),
]


TASK_IDS = [
    "json_schema",
    "bug_diagnosis",
    "code_review",
    "test_writing",
    "security_edge_case",
]
TASKS = [t for t in bench.TASKS if t.task_id in TASK_IDS]


RESERVED_FOR_ANSWER_TOKENS = 1500
MIN_REASONING_TOKENS = 256


def reasoning_budget(max_tokens):
    """Cap the reasoning phase to a fixed budget, reserving guaranteed room
    for the visible answer.

    OpenRouter's own docs say max_tokens must be strictly greater than
    reasoning.max_tokens "to ensure there are tokens available for the final
    response after thinking." Without an explicit reasoning cap,
    reasoning.effort (the default) sizes its budget as a *ratio* of
    max_tokens (0.8 for "high", 0.95 for "max"/"xhigh") -- so raising
    max_tokens alone doesn't guarantee headroom for the answer, it just
    raises the reasoning budget proportionally too. That's exactly the
    scaling behavior observed live: reasoning tokens went 1900->2920->5280 as
    max_tokens rose 1800->3200->6000, always consuming ~90%+ of it.
    """
    return max(MIN_REASONING_TOKENS, max_tokens - RESERVED_FOR_ANSWER_TOKENS)


def _is_degenerate_reasoning_loop(err, text, data):
    """True if the call burned its whole budget on reasoning with no visible
    answer -- a degenerate greedy-decoding repetition loop, not a case that
    just needed more room. Observed live with qwen/qwen3.5-35b-a3b: reasoning
    tokens scaled with the token cap across 1800/3200/6000 and always
    consumed the entire budget, with the reasoning trace showing a verbatim
    repeating loop rather than genuine (if verbose) thinking.
    """
    if err or text:
        return False
    choice = (data.get("choices") or [{}])[0]
    if choice.get("finish_reason") != "length":
        return False
    usage = data.get("usage") or {}
    completion_tokens = usage.get("completion_tokens") or 0
    reasoning_tokens = (usage.get("completion_tokens_details") or {}).get("reasoning_tokens") or 0
    return bool(completion_tokens) and reasoning_tokens / completion_tokens >= 0.8


def call_route(client, model_group, model, endpoint, task, rep, max_tokens):
    provider_preferences = {"order": [endpoint], "allow_fallbacks": False, "zdr": True}
    request_params = {
        "model": model,
        "max_tokens": max_tokens,
        "temperature": 0,
        "provider": provider_preferences,
        "reasoning": {"max_tokens": reasoning_budget(max_tokens)},
    }
    data, elapsed, err = send_chat(
        client,
        model=request_params["model"],
        messages=[{"role": "user", "content": task.prompt}],
        max_tokens=request_params["max_tokens"],
        temperature=request_params["temperature"],
        provider=request_params["provider"],
        reasoning=request_params["reasoning"],
    )
    text = chat_text(data)
    repetition_penalty_retry = False
    if _is_degenerate_reasoning_loop(err, text, data):
        # A small repetition_penalty reliably breaks this loop (verified live:
        # 1.1 works, 1.05 doesn't) without changing temperature=0 -- and
        # therefore comparability -- for the overwhelming majority of calls
        # that never hit this pathology. The retry drops the explicit
        # reasoning cap rather than inheriting it: live-tested, capping
        # reasoning.max_tokens changes the decoding path enough that
        # repetition_penalty=1.1 no longer reliably breaks the loop combined
        # with it (still hit finish_reason=length, empty text). Reproduce the
        # exact configuration that was proven to work instead.
        retry_params = {k: v for k, v in request_params.items() if k != "reasoning"}
        retry_params["repetition_penalty"] = 1.1
        retry_data, retry_elapsed, retry_err = send_chat(
            client,
            model=retry_params["model"],
            messages=[{"role": "user", "content": task.prompt}],
            max_tokens=retry_params["max_tokens"],
            temperature=retry_params["temperature"],
            provider=retry_params["provider"],
            repetition_penalty=retry_params["repetition_penalty"],
        )
        retry_text = chat_text(retry_data)
        if not retry_err and retry_text:
            data, elapsed, err, text = retry_data, elapsed + retry_elapsed, retry_err, retry_text
            request_params = retry_params
            repetition_penalty_retry = True

    generation_id = data.get("id")
    usage = data.get("usage") or {}
    prompt_details = usage.get("prompt_tokens_details") or {}
    completion_details = usage.get("completion_tokens_details") or {}
    choice = (data.get("choices") or [{}])[0]
    score = bench.check_score(text, task.checks) if text and not err else {
        "checks_passed": 0,
        "checks_total": len(task.checks),
        "score": 0,
        "failed_checks": list(task.checks),
    }
    meta = fetch_generation(client, generation_id)
    provider_name = meta.get("provider_name")
    route_matched = False
    if provider_name:
        normalized = endpoint.split("/")[0].replace("-", "").lower()
        provider_norm = provider_name.replace(" ", "").replace("-", "").lower()
        route_matched = normalized in provider_norm or provider_norm in normalized
        if endpoint.startswith("google-vertex"):
            route_matched = provider_name == "Google"
        if endpoint.startswith("atlas-cloud"):
            route_matched = provider_name == "AtlasCloud"
        if endpoint.startswith("z-ai"):
            route_matched = provider_name == "Z.AI"
    return {
        "model_group": model_group,
        "requested_model": model,
        "endpoint": endpoint,
        "request_params": request_params,
        "provider_preferences": provider_preferences,
        "repetition_penalty_retry": repetition_penalty_retry,
        "task_id": task.task_id,
        "category": task.category,
        "repetition": rep,
        "generation_id": generation_id,
        "response_model": data.get("model"),
        "status_error": err,
        "response_error": data.get("error"),
        "client_elapsed_sec": elapsed,
        "output_text": text,
        "prompt_tokens": usage.get("prompt_tokens") or 0,
        "completion_tokens": usage.get("completion_tokens") or 0,
        "cached_tokens": prompt_details.get("cached_tokens") or 0,
        "reasoning_tokens": completion_details.get("reasoning_tokens") or 0,
        "cost": usage.get("cost") or 0,
        "provider_name": provider_name,
        "route_matched": route_matched,
        # Fall back to the chat-completion body's finish_reason when the
        # eventually-consistent /generation metadata endpoint lags (returns a
        # metadata_error). Without this, a call that genuinely returned a
        # complete "stop" answer gets recorded as finish_reason=None, which
        # (a) excludes a good answer from stop-only quality aggregates and
        # (b) makes is_row_done() treat the success as not-done, triggering a
        # needless paid retry on resume. The three sibling harnesses already
        # do this; this one was the outlier.
        "finish_reason": meta.get("finish_reason") or choice.get("finish_reason"),
        "native_finish_reason": meta.get("native_finish_reason"),
        "latency_ms": meta.get("latency"),
        "generation_time_ms": meta.get("generation_time"),
        "native_tokens_prompt": meta.get("native_tokens_prompt"),
        "native_tokens_completion": meta.get("native_tokens_completion"),
        "native_tokens_cached": meta.get("native_tokens_cached"),
        "native_tokens_reasoning": meta.get("native_tokens_reasoning"),
        "total_cost_meta": meta.get("total_cost"),
        "metadata_error": meta.get("metadata_error"),
        **score,
    }


# Row identity/cost helpers shared with provider_controlled_rerun_no_length.py
# (it imports this module as provider_bench) so both drive the shared Runner the
# same way.
def row_key(row):
    return (
        row.get("model_group"),
        row.get("requested_model"),
        row.get("endpoint"),
        row.get("task_id"),
    )


def row_cost(row):
    return float(row.get("cost") or row.get("total_cost_meta") or 0)


def write_jsonl(path, rows):
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")


def write_tsv(path, rows):
    if not rows:
        return
    fields = [k for k in rows[0].keys() if k != "output_text"] + ["output_text"]
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields, delimiter="\t", extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def aggregate(rows):
    groups = defaultdict(list)
    for row in rows:
        groups[(row["model_group"], row["requested_model"], row["endpoint"])].append(row)
    summary = []
    for (group, model, endpoint), items in groups.items():
        ok = [r for r in items if not r.get("status_error") and r.get("output_text")]
        scores = [float(r.get("score") or 0) for r in items]
        costs = [float(r.get("cost") or r.get("total_cost_meta") or 0) for r in items]
        lat = [float(r["latency_ms"]) for r in items if r.get("latency_ms") not in (None, "")]
        gen = [float(r["generation_time_ms"]) for r in items if r.get("generation_time_ms") not in (None, "")]
        tps = []
        for r in items:
            gt = float(r.get("generation_time_ms") or 0) / 1000
            ct = float(r.get("native_tokens_completion") or r.get("completion_tokens") or 0)
            if gt > 0 and ct > 0:
                tps.append(ct / gt)
        prompt = sum(float(r.get("native_tokens_prompt") or r.get("prompt_tokens") or 0) for r in items)
        cached = sum(float(r.get("native_tokens_cached") or r.get("cached_tokens") or 0) for r in items)
        summary.append({
            "model_group": group,
            "requested_model": model,
            "endpoint": endpoint,
            "calls": len(items),
            "successful_outputs": len(ok),
            "route_matches": sum(1 for r in items if r.get("route_matched")),
            "avg_score": statistics.mean(scores) if scores else 0,
            "total_cost": sum(costs),
            "score_per_cent": (statistics.mean(scores) / (sum(costs) * 100)) if sum(costs) else 0,
            "p50_latency_ms": statistics.median(lat) if lat else 0,
            "avg_latency_ms": statistics.mean(lat) if lat else 0,
            "p50_generation_ms": statistics.median(gen) if gen else 0,
            "p50_throughput_tps": statistics.median(tps) if tps else 0,
            "cache_rate_prompt": cached / prompt if prompt else 0,
            "cached_tokens": int(cached),
            "prompt_tokens": int(prompt),
            "finish_reasons": "; ".join(f"{k}:{v}" for k, v in Counter(r.get("finish_reason") for r in items).most_common()),
            "providers": "; ".join(f"{k}:{v}" for k, v in Counter(r.get("provider_name") for r in items).most_common()),
        })
    return sorted(summary, key=lambda r: (r["model_group"], -r["avg_score"], r["p50_latency_ms"]))


def write_summary_tsv(path, rows):
    fields = [
        "model_group", "requested_model", "endpoint", "calls", "successful_outputs", "route_matches",
        "avg_score", "total_cost", "score_per_cent", "p50_latency_ms", "avg_latency_ms",
        "p50_generation_ms", "p50_throughput_tps", "cache_rate_prompt", "cached_tokens",
        "prompt_tokens", "finish_reasons", "providers",
    ]
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields, delimiter="\t", extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            out = dict(row)
            for k in ["avg_score", "total_cost", "score_per_cent", "p50_latency_ms", "avg_latency_ms", "p50_generation_ms", "p50_throughput_tps", "cache_rate_prompt"]:
                out[k] = f"{float(out[k]):.6f}"
            writer.writerow(out)


def import_sqlite(db_path, raw_path):
    if not db_path:
        return
    from openrouter_testing import benchmark_db

    con = benchmark_db.connect(db_path)
    benchmark_db.init_db(con)
    result = benchmark_db.import_jsonl_file(con, raw_path, force=True)
    con.close()
    print(f"SQLite import: {result['results']} results from {Path(raw_path).name} -> {db_path}")


def main():
    load_project_env()
    BASE.mkdir(parents=True, exist_ok=True)
    parser = argparse.ArgumentParser()
    parser.add_argument("--sqlite-db", default=str(DEFAULT_DB_PATH), help="SQLite benchmark corpus path.")
    parser.add_argument("--concurrency", type=int, default=1, help="Maximum concurrent benchmark jobs. Default 1 (serial, provider-respectful).")
    parser.add_argument(
        "--job-timeout-seconds", type=float, default=600.0,
        help="Give up waiting on a single job after this long and record it as a timeout error, "
             "rather than let one stuck call block the run indefinitely.",
    )
    args = parser.parse_args()
    client = make_client()
    soft_stop = 3.0
    # 700 was chronically too tight -- reasoning-capable models routinely burn
    # 700-1800 tokens on reasoning alone before ever reaching a visible answer,
    # so nearly every model here was hitting `finish_reason=length`. Billing
    # is by tokens actually used, not this ceiling, so raising it is free for
    # calls that don't need it.
    max_tokens = 4096

    jobs = [(model_group, model, endpoint, task) for model_group, model, endpoint in ROUTES for task in TASKS]

    def run_one(job):
        model_group, model, endpoint, task = job
        return call_route(client, model_group, model, endpoint, task, 1, max_tokens)

    def job_key(job):
        model_group, model, endpoint, task = job
        return (model_group, model, endpoint, task.task_id)

    def make_error_row(job, status_error):
        model_group, model, endpoint, task = job
        return {
            "model_group": model_group,
            "requested_model": model,
            "endpoint": endpoint,
            "task_id": task.task_id,
            "score": 0,
            "status_error": status_error,
        }

    def progress(job, row, cost, running):
        model_group, model, endpoint, task = job
        print(
            f"{model_group}\t{endpoint}\t{task.task_id}\tprovider={row.get('provider_name')}\t"
            f"match={row.get('route_matched')}\tscore={float(row.get('score') or 0):.2f}\t"
            f"finish={row.get('finish_reason')}\tlat={row.get('latency_ms')}\tcost=${cost:.6f}\t"
            f"err={row.get('status_error') or row.get('response_error') or row.get('metadata_error')}",
            flush=True,
        )

    rows = []
    runner = Runner(
        run_one,
        job_key=job_key,
        row_key=row_key,
        row_cost=row_cost,
        error_row=make_error_row,
        on_progress=progress,
        config=RunnerConfig(concurrency=args.concurrency, soft_stop_usd=soft_stop, job_timeout_seconds=args.job_timeout_seconds),
    )
    total = 0.0
    try:
        # existing_rows=rows so the Runner appends in place -- a soft stop or
        # interrupt still leaves partial results for the finally to flush.
        rows, total = runner.run(jobs, existing_rows=rows)
    finally:
        if rows:
            raw_path = BASE / "provider-controlled-raw.jsonl"
            write_jsonl(raw_path, rows)
            write_tsv(BASE / "provider-controlled-raw.tsv", rows)
            summary = aggregate(rows)
            write_summary_tsv(BASE / "provider-controlled-summary.tsv", summary)
            import_sqlite(args.sqlite_db, raw_path)
            print(f"\nTotal controlled benchmark measured cost: ${total:.6f}")


if __name__ == "__main__":
    main()
