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


def request_json(url, key, body=None, timeout=90):
    headers = {
        "Authorization": f"Bearer {key}",
        "Content-Type": "application/json",
        "HTTP-Referer": "https://codex.local",
        "X-OpenRouter-Title": "Codex Provider Controlled Benchmark",
    }
    data = None if body is None else json.dumps(body).encode("utf-8")
    method = "GET" if body is None else "POST"
    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    start = time.perf_counter()
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            elapsed = time.perf_counter() - start
            return json.loads(resp.read().decode()), elapsed, dict(resp.headers), None
    except urllib.error.HTTPError as exc:
        elapsed = time.perf_counter() - start
        raw = exc.read().decode("utf-8", errors="replace")
        try:
            payload = json.loads(raw)
        except json.JSONDecodeError:
            payload = {"raw": raw}
        return payload, elapsed, dict(exc.headers), f"HTTP {exc.code}"
    except Exception as exc:
        elapsed = time.perf_counter() - start
        return {}, elapsed, {}, repr(exc)


def chat_text(data):
    try:
        return data["choices"][0]["message"].get("content") or ""
    except Exception:
        return ""


def get_generation(key, generation_id, attempts=5):
    if not generation_id:
        return {}
    url = "https://openrouter.ai/api/v1/generation?" + urllib.parse.urlencode({"id": generation_id})
    for idx in range(attempts):
        data, _, _, err = request_json(url, key, None, timeout=30)
        if not err and data.get("data"):
            return data["data"]
        time.sleep(2 + idx)
    return {"metadata_error": err or "not_found"}


def call_route(api_key, model_group, model, endpoint, task, rep, max_tokens):
    body = {
        "model": model,
        "messages": [{"role": "user", "content": task.prompt}],
        "max_tokens": max_tokens,
        "temperature": 0,
        "provider": {
            "order": [endpoint],
            "allow_fallbacks": False,
            "zdr": True,
        },
    }
    data, elapsed, headers, err = request_json(
        "https://openrouter.ai/api/v1/chat/completions",
        api_key,
        body,
        timeout=120,
    )
    generation_id = headers.get("X-Generation-Id") or data.get("id")
    text = chat_text(data)
    usage = data.get("usage") or {}
    prompt_details = usage.get("prompt_tokens_details") or {}
    completion_details = usage.get("completion_tokens_details") or {}
    score = bench.check_score(text, task.checks) if text and not err else {
        "checks_passed": 0,
        "checks_total": len(task.checks),
        "score": 0,
        "failed_checks": list(task.checks),
    }
    meta = get_generation(api_key, generation_id)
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
        "finish_reason": meta.get("finish_reason"),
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
    print(f"SQLite import: {result['results']} results from {Path(raw_path).name} -> {db_path}")


def main():
    load_project_env()
    BASE.mkdir(parents=True, exist_ok=True)
    parser = argparse.ArgumentParser()
    parser.add_argument("--sqlite-db", default=str(DEFAULT_DB_PATH), help="SQLite benchmark corpus path.")
    args = parser.parse_args()
    api_key = os.environ.get("OPENROUTER_API_KEY")
    if not api_key:
        raise SystemExit("OPENROUTER_API_KEY is missing")
    rows = []
    total = 0.0
    soft_stop = 3.0
    max_tokens = 700
    for model_group, model, endpoint in ROUTES:
        for task in TASKS:
            if total >= soft_stop:
                raise SystemExit(f"Soft stop reached: ${total:.4f}")
            row = call_route(api_key, model_group, model, endpoint, task, 1, max_tokens)
            rows.append(row)
            cost = float(row.get("cost") or row.get("total_cost_meta") or 0)
            total += cost
            print(
                f"{model_group}\t{endpoint}\t{task.task_id}\tprovider={row.get('provider_name')}\t"
                f"match={row.get('route_matched')}\tscore={float(row.get('score') or 0):.2f}\t"
                f"finish={row.get('finish_reason')}\tlat={row.get('latency_ms')}\tcost=${cost:.6f}\t"
                f"err={row.get('status_error') or row.get('response_error') or row.get('metadata_error')}",
                flush=True,
            )
    raw_path = BASE / "provider-controlled-raw.jsonl"
    write_jsonl(raw_path, rows)
    write_tsv(BASE / "provider-controlled-raw.tsv", rows)
    summary = aggregate(rows)
    write_summary_tsv(BASE / "provider-controlled-summary.tsv", summary)
    import_sqlite(args.sqlite_db, raw_path)
    print(f"\nTotal controlled benchmark measured cost: ${total:.6f}")


if __name__ == "__main__":
    main()
