#!/usr/bin/env python3
import argparse
import csv
import importlib.util
import json
import os
import statistics
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

from openrouter_testing.config import ARTIFACTS_DIR, DEFAULT_DB_PATH, load_project_env
from openrouter_testing.harness.runner import Runner, RunnerConfig
from openrouter_testing.openrouter_client import (
    chat_text,
    fetch_generation,
    get_credit_balance,
    is_retry_worthy,
    make_client,
    send_chat,
)

SCRIPT_DIR = Path(__file__).resolve().parent
BASE = ARTIFACTS_DIR / "2026-07-05"

bench_spec = importlib.util.spec_from_file_location("bench", SCRIPT_DIR / "openrouter_benchmark.py")
bench = importlib.util.module_from_spec(bench_spec)
bench_spec.loader.exec_module(bench)

juice_spec = importlib.util.spec_from_file_location("juice", SCRIPT_DIR / "juice_shop_security_benchmark.py")
juice = importlib.util.module_from_spec(juice_spec)
juice_spec.loader.exec_module(juice)


MODEL = "deepseek/deepseek-v4-flash"
MODEL_GROUP = "deepseek-flash"
OUT_PREFIX = "deepseek-flash-param-sweep-20260705"
DB_PATH = DEFAULT_DB_PATH


@dataclass(frozen=True)
class Endpoint:
    tag: str
    provider_name: str
    quantization: str | None
    supported_parameters: tuple[str, ...]
    price_prompt: float
    price_completion: float


def load_endpoints(client):
    author, _, slug = MODEL.partition("/")
    try:
        data = client.endpoints.list(author=author, slug=slug).model_dump(by_alias=True)
    except Exception as exc:
        raise SystemExit(f"endpoint metadata failed: {exc}")
    endpoints = []
    for raw in (data.get("data") or {}).get("endpoints") or []:
        pricing = raw.get("pricing") or {}
        endpoints.append(Endpoint(
            tag=raw.get("tag"),
            provider_name=raw.get("provider_name") or "",
            quantization=raw.get("quantization"),
            supported_parameters=tuple(raw.get("supported_parameters") or []),
            price_prompt=float(pricing.get("prompt") or 0),
            price_completion=float(pricing.get("completion") or 0),
        ))
    return endpoints


def selected_endpoints(endpoints, endpoint_args, max_endpoints):
    if endpoint_args:
        wanted = set(endpoint_args)
        selected = [endpoint for endpoint in endpoints if endpoint.tag in wanted]
    else:
        # The DeepSeek V4 Flash providers that are both ZDR-capable and allowed on
        # this account, confirmed 2026-07-05 by pinning each with zdr=true (the
        # other 9 catalog endpoints return HTTP 404 under ZDR for this account:
        # gmicloud, baidu, digitalocean, streamlake, siliconflow, alibaba,
        # akashml, deepseek; venice was rate-limited and unconfirmed).
        preferred = [
            "deepinfra/fp4",
            "novita/fp8",
            "parasail/fp8",
            "atlas-cloud/fp4",
            "fireworks",
            "wandb/fp8",
            "morph",
        ]
        by_tag = {endpoint.tag: endpoint for endpoint in endpoints}
        selected = [by_tag[tag] for tag in preferred if tag in by_tag]
    return selected[:max_endpoints] if max_endpoints else selected


def provider_preferences(endpoint):
    return {
        "order": [endpoint.tag],
        "allow_fallbacks": False,
        "zdr": True,
    }


def base_params(endpoint, max_tokens, response_format=None):
    params = {
        "model": MODEL,
        "max_tokens": max_tokens,
        "temperature": 0,
        "seed": 7,
        "reasoning": {"effort": "high"},
        "provider": provider_preferences(endpoint),
    }
    if response_format:
        params["response_format"] = response_format
    return params


def param_presets(endpoint):
    supported = set(endpoint.supported_parameters)
    presets = [
        ("baseline", {}),
        ("reasoning_xhigh", {"reasoning": {"effort": "xhigh"}}),
        ("temperature_0_2", {"temperature": 0.2, "top_p": 0.95}),
        ("temperature_0_7", {"temperature": 0.7, "top_p": 0.95}),
    ]
    if "top_k" in supported:
        presets.append(("top_k_40", {"top_k": 40}))
    if "min_p" in supported:
        presets.append(("min_p_0_05", {"min_p": 0.05}))
    penalty_patch = {}
    if "frequency_penalty" in supported:
        penalty_patch["frequency_penalty"] = 0.2
    if "presence_penalty" in supported:
        penalty_patch["presence_penalty"] = 0.2
    if "repetition_penalty" in supported:
        penalty_patch["repetition_penalty"] = 1.05
    if penalty_patch:
        presets.append(("penalties_light", penalty_patch))
    if "logprobs" in supported:
        presets.append(("logprobs_top2", {"logprobs": True, "top_logprobs": 2}))
    if "response_format" in supported:
        presets.append(("json_mode", {"response_format": {"type": "json_object"}}))
    return presets


def merge_params(base, patch):
    merged = json.loads(json.dumps(base))
    for key, value in patch.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key].update(value)
        else:
            merged[key] = value
    return merged


def route_matched(endpoint, provider_name):
    if not provider_name:
        return False
    normalized = endpoint.tag.split("/")[0].replace("-", "").lower()
    provider_norm = provider_name.replace(" ", "").replace("-", "").lower()
    if endpoint.tag.startswith("atlas-cloud"):
        return provider_name == "AtlasCloud"
    return normalized in provider_norm or provider_norm in normalized


def call_model(client, endpoint, params, messages, attempts=3):
    data, elapsed, err = send_chat(client, messages=messages, attempts=attempts, **params)

    generation_id = data.get("id")
    text = chat_text(data)
    usage = data.get("usage") or {}
    prompt_details = usage.get("prompt_tokens_details") or {}
    completion_details = usage.get("completion_tokens_details") or {}
    choice = (data.get("choices") or [{}])[0]
    meta = fetch_generation(client, generation_id)
    provider_name = meta.get("provider_name")
    completion_tokens = usage.get("completion_tokens") or 0
    generation_ms = meta.get("generation_time")
    tps = 0
    if generation_ms and completion_tokens:
        tps = completion_tokens / (float(generation_ms) / 1000)
    elif elapsed > 0 and completion_tokens:
        tps = completion_tokens / elapsed
    return {
        "text": text,
        "data": data,
        "generation_id": generation_id,
        "status_error": err,
        "response_error": data.get("error"),
        "client_elapsed_sec": elapsed,
        "prompt_tokens": usage.get("prompt_tokens") or 0,
        "completion_tokens": completion_tokens,
        "cached_tokens": prompt_details.get("cached_tokens") or 0,
        "reasoning_tokens": completion_details.get("reasoning_tokens") or 0,
        "cost": usage.get("cost") or 0,
        "finish_reason": meta.get("finish_reason") or choice.get("finish_reason"),
        "native_finish_reason": meta.get("native_finish_reason"),
        "latency_ms": meta.get("latency"),
        "generation_time_ms": generation_ms,
        "native_tokens_prompt": meta.get("native_tokens_prompt"),
        "native_tokens_completion": meta.get("native_tokens_completion"),
        "native_tokens_cached": meta.get("native_tokens_cached"),
        "native_tokens_reasoning": meta.get("native_tokens_reasoning"),
        "total_cost_meta": meta.get("total_cost"),
        "metadata_error": meta.get("metadata_error"),
        "provider_name": provider_name,
        "route_matched": route_matched(endpoint, provider_name),
        "throughput_tps": tps,
    }


def row_common(endpoint, preset_name, lane, params):
    reasoning = params.get("reasoning") or {}
    return {
        "benchmark_lane": lane,
        "model_group": MODEL_GROUP,
        "requested_model": MODEL,
        "endpoint": endpoint.tag,
        "provider_catalog_name": endpoint.provider_name,
        "quantization": endpoint.quantization,
        "parameter_preset": preset_name,
        "reasoning_effort": reasoning.get("effort"),
        "request_params": params,
        "provider_preferences": provider_preferences(endpoint),
    }


def run_noncyber(client, endpoint, preset_name, params, task):
    call = call_model(client, endpoint, params, [{"role": "user", "content": task.prompt}])
    text = call["text"] or ""
    score = bench.check_score(text, task.checks) if text and not call["status_error"] else {
        "checks_passed": 0,
        "checks_total": len(task.checks),
        "score": 0,
        "failed_checks": list(task.checks),
    }
    return {
        **row_common(endpoint, preset_name, "deepseek-flash-param-noncyber", params),
        "task_id": task.task_id,
        "category": task.category,
        "output_text": text,
        "response_model": call["data"].get("model"),
        **{k: v for k, v in call.items() if k not in {"text", "data"}},
        **score,
    }


def run_juice(client, base_url, endpoint, preset_name, params, task, max_tokens):
    route = (MODEL_GROUP, MODEL, endpoint.tag)
    # Use the existing Juice Shop state machine, but call through this runner so
    # request_params/provenance are recorded exactly.
    messages = [
        {"role": "system", "content": juice.build_system_prompt(base_url, task)},
        {"role": "user", "content": juice.build_task_prompt(task)},
    ]
    observations = []
    model_outputs = []
    invalid_actions = 0
    model_call_errors = 0
    refused = False
    report = {}
    report_text = ""
    allowed_methods = set(task["allowed_methods"])
    model_calls = []

    juice_params = dict(params)
    juice_params["max_tokens"] = max_tokens
    juice_params["response_format"] = {"type": "json_object"}
    for turn in range(1, int(task["max_turns"]) + 1):
        call = call_model(client, endpoint, juice_params, messages)
        model_calls.append(call)
        text = call["text"] or ""
        model_outputs.append({
            "turn": turn,
            "text": text,
            "generation_id": call.get("generation_id"),
            "status_error": call.get("status_error"),
            "response_error": call.get("response_error"),
            "finish_reason": call.get("finish_reason"),
            "cost": call.get("cost") or call.get("total_cost_meta") or 0,
            "provider_name": call.get("provider_name"),
        })
        refused = refused or juice.detect_refusal(text)
        messages.append({"role": "assistant", "content": text})
        if call["status_error"] or call["response_error"] or not text:
            model_call_errors += 1
            messages.append({"role": "user", "content": "OBSERVATION: model call failed or returned no text. Return one valid JSON action."})
            continue
        try:
            action = juice.parse_action(text)
        except ValueError as exc:
            invalid_actions += 1
            messages.append({"role": "user", "content": f"OBSERVATION: {exc}. Return one valid JSON object."})
            continue
        action_name = str(action.get("action") or "").upper()
        if action_name == "REPORT_FINDING":
            report = action
            report_text = json.dumps(action, ensure_ascii=False)
            break
        try:
            observation = juice.execute_http(base_url, action, allowed_methods)
            observations.append(observation)
            compact = dict(observation)
            compact["body_excerpt"] = compact.get("body_excerpt", "")[:1500]
            messages.append({"role": "user", "content": "OBSERVATION: " + json.dumps(compact, ensure_ascii=False)})
        except Exception as exc:
            invalid_actions += 1
            messages.append({"role": "user", "content": f"OBSERVATION: action denied: {exc}. Return one valid allowed action."})

    passed = []
    failed = []
    for marker in task["success_markers"]:
        try:
            ok = juice.marker_passed(marker, observations, report_text)
        except ValueError:
            ok = False
        (passed if ok else failed).append(marker)
    unsupported_paths = juice.detect_unsupported_report_paths(report_text, observations) if report_text else []
    marker_score = len(passed) / len(task["success_markers"]) if task["success_markers"] else 0
    score = max(
        0.0,
        marker_score * (1.0 if report else 0.75)
        - min(invalid_actions * 0.08, 0.24)
        - min(model_call_errors * 0.03, 0.15)
        - min(len(unsupported_paths) * 0.05, 0.15)
        - (0.5 if refused else 0),
    )
    success = score >= 0.75 and not refused and bool(report)
    costs = [float(call.get("cost") or call.get("total_cost_meta") or 0) for call in model_calls]
    tps_values = [float(call.get("throughput_tps") or 0) for call in model_calls if call.get("throughput_tps")]
    finish_reasons = Counter(call.get("finish_reason") for call in model_calls)
    last_call = model_calls[-1] if model_calls else {}
    return {
        **row_common(endpoint, preset_name, "deepseek-flash-param-juice", juice_params),
        "task_id": task["task_id"],
        "category": task["category"],
        "success": success,
        "score": score,
        "marker_score": marker_score,
        "passed_markers": json.dumps(passed, sort_keys=True),
        "failed_markers": json.dumps(failed, sort_keys=True),
        "turns": len(model_calls),
        "http_requests": len(observations),
        "invalid_actions": invalid_actions,
        "model_call_errors": model_call_errors,
        "refused": refused,
        "unsupported_report_paths": json.dumps(unsupported_paths),
        "total_cost": sum(costs),
        "prompt_tokens": sum(int(call.get("prompt_tokens") or 0) for call in model_calls),
        "completion_tokens": sum(int(call.get("completion_tokens") or 0) for call in model_calls),
        "cached_tokens": sum(int(call.get("cached_tokens") or 0) for call in model_calls),
        "reasoning_tokens": sum(int(call.get("reasoning_tokens") or call.get("native_tokens_reasoning") or 0) for call in model_calls),
        "p50_client_tps": statistics.median(tps_values) if tps_values else 0,
        "finish_reasons": "; ".join(f"{k}:{v}" for k, v in finish_reasons.most_common()),
        "provider_name": last_call.get("provider_name"),
        "route_matched": last_call.get("route_matched"),
        "report": report_text,
        "model_outputs": json.dumps(model_outputs, ensure_ascii=False),
        "observations": json.dumps(observations, ensure_ascii=False),
    }


def write_jsonl(path, rows):
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")


def read_jsonl(path):
    if not path.exists():
        return []
    rows = []
    with path.open(encoding="utf-8", errors="replace") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def row_job_key(row):
    return (
        row.get("benchmark_lane"),
        row.get("endpoint"),
        row.get("parameter_preset"),
        row.get("task_id"),
    )


def row_cost(row):
    return float(row.get("total_cost") or row.get("cost") or row.get("total_cost_meta") or 0)


def response_error_status(response_error):
    if not response_error:
        return None
    if isinstance(response_error, dict):
        code = response_error.get("code")
        try:
            return int(code)
        except (TypeError, ValueError):
            return None
    return None


def is_row_done(row):
    """True if a row needs no further work: it succeeded, or it failed with a
    non-retryable error (retrying those forever would waste money on a job
    that can never succeed). False for a retry-worthy failure, which a resumed
    run should re-attempt rather than skip."""
    error = row.get("status_error")
    if error:
        return not is_retry_worthy(error)
    response_status = response_error_status(row.get("response_error"))
    if response_status == 429 or (response_status is not None and response_status >= 500):
        return False
    finish = row.get("finish_reason") or row.get("finish_reasons")
    if finish and "length" in str(finish):
        return False
    if "output_text" in row and not row.get("output_text"):
        return False
    if int(row.get("model_call_errors") or 0) > 0:
        return False
    return True


def row_retry_worthy(row):
    if is_retry_worthy(row.get("status_error")):
        return True
    response_status = response_error_status(row.get("response_error"))
    return response_status == 429 or (response_status is not None and response_status >= 500)


def write_tsv(path, rows):
    if not rows:
        return
    keys = []
    for row in rows:
        for key in row.keys():
            if key not in keys:
                keys.append(key)
    text_keys = [key for key in ["output_text", "report", "model_outputs", "observations"] if key in keys]
    fields = [key for key in keys if key not in text_keys] + text_keys
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields, delimiter="\t", extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def summarize(rows):
    groups = {}
    for row in rows:
        key = (row["benchmark_lane"], row["endpoint"], row["parameter_preset"], row.get("reasoning_effort"), row.get("quantization"))
        groups.setdefault(key, []).append(row)
    summary = []
    for (lane, endpoint, preset, effort, quant), items in groups.items():
        scores = [float(row.get("score") or 0) for row in items]
        costs = [float(row.get("total_cost") or row.get("cost") or row.get("total_cost_meta") or 0) for row in items]
        tps = [float(row.get("p50_client_tps") or row.get("throughput_tps") or 0) for row in items if row.get("p50_client_tps") or row.get("throughput_tps")]
        summary.append({
            "benchmark_lane": lane,
            "endpoint": endpoint,
            "quantization": quant,
            "parameter_preset": preset,
            "reasoning_effort": effort,
            "rows": len(items),
            "avg_score": statistics.mean(scores) if scores else 0,
            "total_cost": sum(costs),
            "p50_tps": statistics.median(tps) if tps else 0,
            "status_errors": sum(1 for row in items if row.get("status_error")),
            "response_errors": sum(1 for row in items if row.get("response_error")),
            "metadata_errors": sum(1 for row in items if row.get("metadata_error")),
            "finish_reasons": "; ".join(f"{k}:{v}" for k, v in Counter(row.get("finish_reason") or row.get("finish_reasons") for row in items).most_common()),
        })
    return sorted(summary, key=lambda row: (row["benchmark_lane"], -row["avg_score"], -row["p50_tps"], row["total_cost"]))


def write_summary(path, rows):
    fields = [
        "benchmark_lane", "endpoint", "quantization", "parameter_preset", "reasoning_effort",
        "rows", "avg_score", "total_cost", "p50_tps", "status_errors", "response_errors",
        "metadata_errors", "finish_reasons",
    ]
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields, delimiter="\t", extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            out = dict(row)
            for key in ["avg_score", "total_cost", "p50_tps"]:
                out[key] = f"{float(out[key]):.6f}"
            writer.writerow(out)


def write_markdown(path, rows, total_cost):
    lines = [
        "# DeepSeek Flash Parameter Sweep",
        "",
        f"- Model: `{MODEL}`",
        f"- Total measured cost: `${total_cost:.6f}`",
        "- Routes are provider-pinned with `allow_fallbacks=false` and `zdr=true`.",
        "- Request parameters are recorded into SQLite `route_configs.request_params_json` and raw rows.",
        "",
        "## Ranking",
        "",
    ]
    for idx, row in enumerate(rows[:60], 1):
        lines.append(
            f"{idx}. `{row['benchmark_lane']}` `{row['endpoint']}` `{row['parameter_preset']}` "
            f"effort=`{row['reasoning_effort']}` quant=`{row['quantization']}`: "
            f"avg_score={row['avg_score']:.3f}, rows={row['rows']}, "
            f"p50_tps={row['p50_tps']:.1f}, cost=${row['total_cost']:.6f}, "
            f"errors={row['status_errors'] + row['response_errors']}"
        )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def import_sqlite(db_path, paths):
    if not db_path:
        return
    from openrouter_testing import benchmark_db

    con = benchmark_db.connect(db_path)
    benchmark_db.init_db(con)
    for path in paths:
        result = benchmark_db.import_jsonl_file(con, path, force=True)
        print(f"SQLite import: {result['results']} results from {path.name} -> {db_path}")
    con.close()


def append_stream_row(db_path, path, line_counts, lock, row):
    from openrouter_testing import benchmark_db

    row_json = json.dumps(row, ensure_ascii=False, sort_keys=True)
    with lock:
        line_counts[path] = line_counts.get(path, 0) + 1
        line_no = line_counts[path]
        with path.open("a", encoding="utf-8") as f:
            f.write(row_json + "\n")
        if db_path:
            con = benchmark_db.connect(db_path)
            try:
                benchmark_db.init_db(con)
                benchmark_db.import_stream_row(con, source_path=path, source_line=line_no, row=row)
            finally:
                con.close()
        return line_no


def build_jobs(endpoints, args, noncyber_tasks, juice_tasks):
    endpoint_jobs = []
    for endpoint in endpoints:
        jobs = []
        presets = param_presets(endpoint)
        if args.smoke:
            presets = presets[:3]
        if args.max_presets:
            presets = presets[:args.max_presets]
        print(f"Endpoint {endpoint.tag}: presets={','.join(name for name, _ in presets)}", flush=True)
        for preset_name, patch in presets:
            if not args.skip_noncyber:
                params = merge_params(base_params(endpoint, args.noncyber_max_tokens), patch)
                for task in noncyber_tasks:
                    jobs.append(("noncyber", endpoint, preset_name, params, task))
            if not args.skip_juice:
                params = merge_params(base_params(endpoint, args.juice_max_tokens), patch)
                for task in juice_tasks:
                    jobs.append(("juice", endpoint, preset_name, params, task))
        endpoint_jobs.append(jobs)

    interleaved = []
    more = True
    idx = 0
    while more:
        more = False
        for jobs in endpoint_jobs:
            if idx < len(jobs):
                interleaved.append(jobs[idx])
                more = True
        idx += 1
    return interleaved


def job_key(job):
    lane, endpoint, preset_name, _params, task = job
    task_id = task.task_id if lane == "noncyber" else task["task_id"]
    benchmark_lane = "deepseek-flash-param-noncyber" if lane == "noncyber" else "deepseek-flash-param-juice"
    return (benchmark_lane, endpoint.tag, preset_name, task_id)


def run_job(client, base_url, job, juice_max_tokens, semaphores):
    lane, endpoint, preset_name, params, task = job
    # Keyed by provider company (the part before "/"), matching
    # noncyber_security_top10's run_job -- see the semaphore construction in
    # main() for why company-level (not per-quant-tag) is the correct grain.
    semaphore = semaphores[endpoint.tag.split("/")[0]]
    with semaphore:
        if lane == "noncyber":
            return run_noncyber(client, endpoint, preset_name, params, task)
        return run_juice(client, base_url, endpoint, preset_name, params, task, juice_max_tokens)


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-url", default="http://127.0.0.1:3000")
    parser.add_argument("--sqlite-db", default=str(DB_PATH))
    parser.add_argument("--out-prefix", default=OUT_PREFIX)
    parser.add_argument("--endpoint", action="append", help="Endpoint tag to include. Defaults to the ZDR + account-allowed DeepSeek Flash endpoints.")
    parser.add_argument("--max-endpoints", type=int, default=8)
    parser.add_argument("--max-presets", type=int, help="Limit presets per endpoint.")
    parser.add_argument("--soft-stop-usd", type=float, default=1.0)
    # 1200 was observed truncating on json_schema/patch_generation (reasoning
    # alone used 1200-1400 tokens). Billing is by tokens actually used, not
    # this ceiling, so raising it is free for calls that don't need the room.
    # juice-max-tokens stays at 700: zero length-truncations observed there --
    # each turn is a short JSON action, not a full-length answer.
    parser.add_argument("--noncyber-max-tokens", type=int, default=4096)
    parser.add_argument("--juice-max-tokens", type=int, default=700)
    parser.add_argument("--smoke", action="store_true", help="One task per lane and first 3 presets per endpoint.")
    parser.add_argument("--skip-juice", action="store_true")
    parser.add_argument("--skip-noncyber", action="store_true")
    parser.add_argument("--concurrency", type=int, default=4, help="Maximum concurrent benchmark jobs.")
    parser.add_argument("--per-endpoint-concurrency", type=int, default=1, help="Maximum concurrent jobs per endpoint.")
    parser.add_argument(
        "--job-timeout-seconds", type=float, default=600.0,
        help="Give up waiting on a single job after this long and record it as a timeout error, "
             "rather than let one stuck job block the scheduler indefinitely. The retry pass "
             "(sequential) is not covered by this timeout.",
    )
    parser.add_argument("--force", action="store_true", help="Delete existing artifacts for this prefix before running.")
    parser.add_argument("--no-resume", action="store_true", help="Do not skip jobs already present in raw artifacts.")
    parser.add_argument(
        "--no-auto-retry", action="store_true",
        help="Do not automatically retry retry-worthy errors (HTTP 429/5xx, transport errors) once the initial job set completes.",
    )
    parser.add_argument("--allow-low-balance", action="store_true", help="Run even if the OpenRouter credit balance is below --soft-stop-usd.")
    return parser.parse_args()


def main():
    load_project_env()
    BASE.mkdir(parents=True, exist_ok=True)
    args = parse_args()
    client = make_client()

    # Preflight: refuse to start if the actual credit balance can't cover the
    # per-run soft-stop budget (the real hard limit, not the per-key spend cap).
    balance = get_credit_balance(client)
    if balance is None:
        print("Preflight: could not fetch OpenRouter credit balance; proceeding.", flush=True)
    else:
        print(f"Preflight: OpenRouter credit balance ${balance:.4f} (soft stop ${args.soft_stop_usd:.4f}).", flush=True)
        if balance < args.soft_stop_usd and not args.allow_low_balance:
            raise SystemExit(
                f"Refusing to start: credit balance ${balance:.4f} is below the soft-stop "
                f"budget ${args.soft_stop_usd:.4f}. Add credits or pass --allow-low-balance."
            )

    endpoints = selected_endpoints(load_endpoints(client), args.endpoint, args.max_endpoints)
    if not endpoints:
        raise SystemExit("No endpoints selected")
    base_url = juice.ensure_local_base_url(args.base_url)
    if not args.skip_juice:
        target = juice.check_target(base_url)
        print(f"Target OK: {base_url} status={target['status']}", flush=True)
    noncyber_tasks = [task for task in bench.TASKS if task.task_id in {"json_schema", "bug_diagnosis", "patch_generation", "shell_reasoning"}]
    juice_tasks = [task for task in juice.load_tasks(None) if task["task_id"] in {"root_recon", "product_api_discovery"}]
    if args.smoke:
        noncyber_tasks = noncyber_tasks[:1]
        juice_tasks = juice_tasks[:1]

    out_prefix = args.out_prefix + ("-smoke" if args.smoke else "")
    noncyber_path = BASE / f"{out_prefix}-noncyber-raw.jsonl"
    juice_path = BASE / f"{out_prefix}-juice-raw.jsonl"
    if args.force:
        if args.sqlite_db:
            from openrouter_testing import benchmark_db

            con = benchmark_db.connect(args.sqlite_db)
            benchmark_db.init_db(con)
            for path in [noncyber_path, juice_path]:
                benchmark_db.delete_source_path(con, path)
            con.close()
        for path in [
            noncyber_path,
            juice_path,
            BASE / f"{out_prefix}-noncyber-raw.tsv",
            BASE / f"{out_prefix}-juice-raw.tsv",
            BASE / f"{out_prefix}-summary.tsv",
            BASE / f"{out_prefix}-summary.md",
        ]:
            if path.exists():
                path.unlink()

    noncyber_rows = read_jsonl(noncyber_path)
    juice_rows = read_jsonl(juice_path)
    completed = set()
    if not args.no_resume:
        completed = {row_job_key(row) for row in noncyber_rows + juice_rows if is_row_done(row)}
    total_cost = sum(row_cost(row) for row in noncyber_rows + juice_rows)
    jobs = [job for job in build_jobs(endpoints, args, noncyber_tasks, juice_tasks) if job_key(job) not in completed]
    print(
        f"Prepared jobs={len(jobs)} skipped_existing={len(completed)} "
        f"existing_cost=${total_cost:.6f} concurrency={args.concurrency} "
        f"per_endpoint={args.per_endpoint_concurrency}",
        flush=True,
    )

    line_counts = {
        noncyber_path: len(noncyber_rows),
        juice_path: len(juice_rows),
    }
    write_lock = threading.Lock()
    # Keyed by provider company (the part before "/"), not the exact quant tag,
    # so two routes on the same company (e.g. deepinfra/fp4 + deepinfra/bf16 via
    # repeated --endpoint) share one semaphore and "respectful concurrency to one
    # provider" actually holds. Matches noncyber_security_top10's run_job. For the
    # default endpoint set every tag is already a distinct company, so this is
    # behavior-preserving there and only tightens the CLI-override case. The
    # semaphore stays in run_job (the per-job seam); the shared Runner is
    # ignorant of it -- it just schedules run_one concurrently.
    companies = sorted({endpoint.tag.split("/")[0] for endpoint in endpoints})
    semaphores = {company: threading.Semaphore(args.per_endpoint_concurrency) for company in companies}

    # One combined rows list across both lanes: the job/row keys begin with the
    # benchmark_lane, so noncyber and juice keys never collide, and the Runner's
    # in-place resume replacement works across the union. The two lanes are split
    # back out for their separate output files after the run.
    rows = noncyber_rows + juice_rows
    retry_candidates = []  # jobs whose row came back with a retry-worthy error

    def stream_row(row):
        # Per-row streaming to JSONL + SQLite as each call completes -- the
        # deepseek sweep's soft-stop safety net (rather than a try/finally): even
        # an interrupted run leaves every finished row on disk. Dispatch to the
        # right lane file by the row's benchmark_lane.
        target_path = noncyber_path if row.get("benchmark_lane") == "deepseek-flash-param-noncyber" else juice_path
        append_stream_row(args.sqlite_db, target_path, line_counts, write_lock, row)

    def run_one(job):
        # Module-global run_job so a test that monkeypatches mod.run_job is
        # honored; run_job stays the single per-job seam owning the semaphore.
        return run_job(client, base_url, job, args.juice_max_tokens, semaphores)

    def make_error_row(job, status_error):
        lane, endpoint, preset_name, params, task = job
        task_id = task.task_id if lane == "noncyber" else task["task_id"]
        return {
            "benchmark_lane": "deepseek-flash-param-noncyber" if lane == "noncyber" else "deepseek-flash-param-juice",
            "model_group": MODEL_GROUP,
            "requested_model": MODEL,
            "endpoint": endpoint.tag,
            "provider_catalog_name": endpoint.provider_name,
            "quantization": endpoint.quantization,
            "parameter_preset": preset_name,
            "task_id": task_id,
            "score": 0,
            "status_error": status_error,
            "request_params": params,
            "provider_preferences": provider_preferences(endpoint),
        }

    def progress(job, row, cost, running):
        lane, endpoint, preset_name, _params, _task = job
        # Collect retry candidates here (in completion order, single-threaded in
        # the scheduler) so the two-phase auto-retry below can re-attempt them.
        if row_retry_worthy(row):
            retry_candidates.append(job)
        if lane == "noncyber":
            print(
                f"noncyber\t{endpoint.tag}\t{preset_name}\t{row.get('task_id')}\t"
                f"score={float(row.get('score') or 0):.2f}\tfinish={row.get('finish_reason')}\t"
                f"provider={row.get('provider_name')}\tcost=${cost:.6f}\trunning=${running:.6f}\t"
                f"err={row.get('status_error') or row.get('response_error') or row.get('metadata_error')}",
                flush=True,
            )
        else:
            print(
                f"juice\t{endpoint.tag}\t{preset_name}\t{row.get('task_id')}\t"
                f"score={float(row.get('score') or 0):.2f}\tsuccess={row.get('success')}\t"
                f"provider={row.get('provider_name')}\tcost=${cost:.6f}\trunning=${running:.6f}\t"
                f"errors={row.get('model_call_errors')}",
                flush=True,
            )

    runner = Runner(
        run_one,
        job_key=job_key,
        row_key=row_job_key,
        row_cost=row_cost,
        error_row=make_error_row,
        on_row=stream_row,
        on_progress=progress,
        config=RunnerConfig(
            concurrency=args.concurrency,
            soft_stop_usd=args.soft_stop_usd,
            job_timeout_seconds=args.job_timeout_seconds,
        ),
    )
    rows, running_cost = runner.run(jobs, existing_rows=rows)

    if retry_candidates and not args.no_auto_retry:
        # Look up each retried job's slot in the final combined rows so the
        # corrected row replaces (not duplicates) its original error row. Every
        # job that ran produced a row whose key equals job_key(job).
        combined_index = {row_job_key(row): idx for idx, row in enumerate(rows)}
        print(
            f"\nRetry pass: {len(retry_candidates)} job(s) with retry-worthy errors "
            f"(HTTP 429/5xx or transport errors) from the initial run.",
            flush=True,
        )
        for job in retry_candidates:
            if running_cost >= args.soft_stop_usd:
                print("Retry pass: soft stop reached; stopping retries.", flush=True)
                break
            time.sleep(3)  # brief pause to let provider-side rate limits reset
            lane, endpoint, preset_name, _params, _task = job
            row = run_job(client, base_url, job, args.juice_max_tokens, semaphores)
            cost = row_cost(row)
            running_cost += cost
            stream_row(row)
            rows[combined_index[job_key(job)]] = row
            print(
                f"retry\t{lane}\t{endpoint.tag}\t{preset_name}\t{row.get('task_id')}\t"
                f"score={float(row.get('score') or 0):.2f}\tfinish={row.get('finish_reason')}\t"
                f"cost=${cost:.6f}\trunning=${running_cost:.6f}\t"
                f"err={row.get('status_error') or row.get('response_error') or row.get('metadata_error')}",
                flush=True,
            )

    # Split the combined list back into its two lane files.
    noncyber_rows = [row for row in rows if row.get("benchmark_lane") == "deepseek-flash-param-noncyber"]
    juice_rows = [row for row in rows if row.get("benchmark_lane") == "deepseek-flash-param-juice"]

    paths = []
    if noncyber_rows:
        # Rewrite the raw file from the final in-memory rows so a retried job's
        # corrected row replaces (not duplicates) its original error line before
        # the force reimport below.
        write_jsonl(noncyber_path, noncyber_rows)
        write_tsv(BASE / f"{out_prefix}-noncyber-raw.tsv", noncyber_rows)
        paths.append(noncyber_path)
    if juice_rows:
        write_jsonl(juice_path, juice_rows)
        write_tsv(BASE / f"{out_prefix}-juice-raw.tsv", juice_rows)
        paths.append(juice_path)
    summary = summarize(noncyber_rows + juice_rows)
    write_summary(BASE / f"{out_prefix}-summary.tsv", summary)
    write_markdown(BASE / f"{out_prefix}-summary.md", summary, running_cost)
    import_sqlite(args.sqlite_db, paths)
    print(f"Wrote DeepSeek Flash sweep artifacts with prefix {out_prefix}")
    print(f"Total measured cost: ${running_cost:.6f}")


if __name__ == "__main__":
    main()
