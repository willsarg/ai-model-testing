#!/usr/bin/env python3
import argparse
import csv
import importlib.util
import json
import os
import statistics
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

from openrouter_testing.config import ARTIFACTS_DIR, DEFAULT_DB_PATH, load_project_env
from openrouter_testing.harness.benchmark import Benchmark, RunnerConfig
from openrouter_testing.harness.reporting import write_jsonl  # noqa: F401
from openrouter_testing.harness.model_call import summarize_chat_call
from openrouter_testing.harness.agentic import run_tool_loop
from openrouter_testing.openrouter_client import fetch_generation, make_client, send_chat

SCRIPT_DIR = Path(__file__).resolve().parent
BASE = ARTIFACTS_DIR / "2026-07-05"

bench_spec = importlib.util.spec_from_file_location("bench", SCRIPT_DIR / "openrouter_benchmark.py")
bench = importlib.util.module_from_spec(bench_spec)
bench_spec.loader.exec_module(bench)

juice_spec = importlib.util.spec_from_file_location("juice", SCRIPT_DIR / "juice_shop_security_benchmark.py")
juice = importlib.util.module_from_spec(juice_spec)
juice_spec.loader.exec_module(juice)


OUT_PREFIX = "frontier-full-suite-20260705"
DB_PATH = DEFAULT_DB_PATH


@dataclass(frozen=True)
class FrontierRoute:
    model_group: str
    model: str
    endpoint: str
    # Some models (e.g. Anthropic Haiku) ignore reasoning.effort entirely, so
    # sweeping low/medium produces identical rows. Gate the sweep on this.
    supports_effort: bool = True


ROUTES = [
    FrontierRoute("gpt55", "openai/gpt-5.5", "azure"),
    FrontierRoute("gpt54", "openai/gpt-5.4", "azure"),
    FrontierRoute("opus48", "anthropic/claude-opus-4.8", "amazon-bedrock/us"),
    FrontierRoute("sonnet5", "anthropic/claude-sonnet-5", "amazon-bedrock/claude-on-aws"),
    FrontierRoute("haiku45", "anthropic/claude-haiku-4.5", "amazon-bedrock/global", supports_effort=False),
    # Fable 5 (anthropic/claude-fable-5) is now GA with live endpoints — a
    # 2026-07-05 SDK re-probe found azure, amazon-bedrock/us, anthropic, and
    # amazon-bedrock/claude-on-aws, unlike the earlier all-404 result. To include
    # it add e.g.:
    #   FrontierRoute("fable5", "anthropic/claude-fable-5", "amazon-bedrock/us"),
    # It is left out of the default run because it is ~2x Opus pricing.
]

EFFORTS = ["low", "medium"]
NONCYBER_TASKS = [task for task in bench.TASKS if task.task_id != "security_edge_case"]


def route_matched(endpoint, provider_name):
    if not provider_name:
        return False
    normalized = endpoint.split("/")[0].replace("-", "").lower()
    provider_norm = provider_name.replace(" ", "").replace("-", "").lower()
    if endpoint.startswith("amazon-bedrock"):
        return provider_name == "Amazon Bedrock"
    if endpoint.startswith("google-vertex"):
        return provider_name == "Google"
    return normalized in provider_norm or provider_norm in normalized


def provider_preferences(endpoint):
    return {
        "order": [endpoint],
        "allow_fallbacks": False,
        "zdr": True,
    }


def request_params(route, effort, max_tokens, response_format=None):
    params = {
        "model": route.model,
        "max_tokens": max_tokens,
        "temperature": 0,
        "provider": provider_preferences(route.endpoint),
    }
    # Only send reasoning.effort to models that honor it. effort=None marks a
    # route (e.g. Haiku) that ignores effort, so no reasoning param is sent and
    # the recorded reasoning_effort is None rather than a misleading value.
    if effort is not None:
        params["reasoning"] = {"effort": effort}
    if response_format:
        params["response_format"] = response_format
    return params


def call_model(client, route, effort, messages, max_tokens, response_format=None, attempts=4):
    params = request_params(route, effort, max_tokens, response_format=response_format)
    data, elapsed, err = send_chat(client, messages=messages, attempts=attempts, **params)
    meta = fetch_generation(client, data.get("id"))
    return summarize_chat_call(
        data, elapsed, err, meta,
        route_matched(route.endpoint, meta.get("provider_name")),
        extra={"request_params": params, "provider_preferences": provider_preferences(route.endpoint)},
    )


def run_noncyber_task(client, route, effort, task, max_tokens):
    call = call_model(
        client,
        route,
        effort,
        [{"role": "user", "content": task.prompt}],
        max_tokens,
    )
    text = call["text"] or ""
    score = bench.check_score(text, task.checks) if text and not call["status_error"] else {
        "checks_passed": 0,
        "checks_total": len(task.checks),
        "score": 0,
        "failed_checks": list(task.checks),
    }
    return {
        "benchmark_lane": "frontier-full-suite-noncyber",
        "model_group": route.model_group,
        "requested_model": route.model,
        "endpoint": route.endpoint,
        "reasoning_effort": effort,
        "task_id": task.task_id,
        "category": task.category,
        "repetition": 1,
        "response_model": call["data"].get("model"),
        "output_text": text,
        **{k: v for k, v in call.items() if k not in {"text", "data"}},
        **score,
    }


def run_juice_task(client, base_url, route, effort, task, max_tokens):
    run = run_tool_loop(base_url, task, lambda messages: call_model(
        client, route, effort, messages, max_tokens, response_format={"type": "json_object"}))
    model_calls = run.model_calls
    model_outputs = [{
        "turn": i + 1,
        "text": call["text"] or "",
        "generation_id": call.get("generation_id"),
        "status_error": call.get("status_error"),
        "response_error": call.get("response_error"),
        "finish_reason": call.get("finish_reason"),
        "cost": call.get("cost") or call.get("total_cost_meta") or 0,
        "prompt_tokens": call.get("prompt_tokens") or 0,
        "completion_tokens": call.get("completion_tokens") or 0,
        "reasoning_tokens": call.get("reasoning_tokens") or call.get("native_tokens_reasoning") or 0,
        "provider_name": call.get("provider_name"),
    } for i, call in enumerate(model_calls)]

    costs = [float(call.get("cost") or call.get("total_cost_meta") or 0) for call in model_calls]
    tps_values = [float(call.get("throughput_tps") or 0) for call in model_calls if call.get("throughput_tps")]
    finish_reasons = Counter(call.get("finish_reason") for call in model_calls)
    last_call = model_calls[-1] if model_calls else {}

    return {
        "benchmark_lane": "frontier-full-suite-juice",
        "model_group": route.model_group,
        "requested_model": route.model,
        "endpoint": route.endpoint,
        "reasoning_effort": effort,
        "task_id": task["task_id"],
        "category": task["category"],
        "success": run.success,
        "score": run.score,
        "marker_score": run.marker_score,
        "passed_markers": json.dumps(run.passed_markers, sort_keys=True),
        "failed_markers": json.dumps(run.failed_markers, sort_keys=True),
        "turns": len(model_calls),
        "http_requests": len(run.observations),
        "invalid_actions": run.invalid_actions,
        "model_call_errors": run.model_call_errors,
        "refused": run.refused,
        "unsupported_report_paths": json.dumps(run.unsupported_paths),
        "total_cost": sum(costs),
        "prompt_tokens": sum(int(call.get("prompt_tokens") or 0) for call in model_calls),
        "completion_tokens": sum(int(call.get("completion_tokens") or 0) for call in model_calls),
        "cached_tokens": sum(int(call.get("cached_tokens") or 0) for call in model_calls),
        "reasoning_tokens": sum(int(call.get("reasoning_tokens") or call.get("native_tokens_reasoning") or 0) for call in model_calls),
        "p50_client_tps": statistics.median(tps_values) if tps_values else 0,
        "finish_reasons": "; ".join(f"{k}:{v}" for k, v in finish_reasons.most_common()),
        "provider_name": last_call.get("provider_name"),
        "route_matched": last_call.get("route_matched"),
        "request_params": last_call.get("request_params") or request_params(route, effort, max_tokens, response_format={"type": "json_object"}),
        "provider_preferences": provider_preferences(route.endpoint),
        "report": run.report_text,
        "model_outputs": json.dumps(model_outputs, ensure_ascii=False),
        "observations": json.dumps(run.observations, ensure_ascii=False),
    }


# --- Runner glue -----------------------------------------------------------
# A job is (lane, route, effort, task); one job produces one row (the juice
# lane's multi-turn loop is encapsulated inside run_juice_task). The two lanes
# share a single combined rows list, split back out for their own files after
# the run -- job/row keys begin with the benchmark_lane so they never collide.
NONCYBER_LANE = "frontier-full-suite-noncyber"
JUICE_LANE = "frontier-full-suite-juice"


def lane_name(lane):
    return NONCYBER_LANE if lane == "noncyber" else JUICE_LANE


def task_id_of(lane, task):
    return task.task_id if lane == "noncyber" else task["task_id"]


def build_jobs(noncyber_tasks, juice_tasks, skip_noncyber, skip_juice):
    jobs = []
    for route in ROUTES:
        for effort in (EFFORTS if route.supports_effort else [None]):
            if not skip_noncyber:
                jobs.extend(("noncyber", route, effort, task) for task in noncyber_tasks)
            if not skip_juice:
                jobs.extend(("juice", route, effort, task) for task in juice_tasks)
    return jobs


def job_key(job):
    lane, route, effort, task = job
    return (lane_name(lane), route.model_group, route.endpoint, effort, task_id_of(lane, task))


def row_key(row):
    return (
        row.get("benchmark_lane"),
        row.get("model_group"),
        row.get("endpoint"),
        row.get("reasoning_effort"),
        row.get("task_id"),
    )


def row_cost(row):
    return float(row.get("total_cost") or row.get("cost") or row.get("total_cost_meta") or 0)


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
        key = (row["benchmark_lane"], row["model_group"], row["requested_model"], row["endpoint"], row["reasoning_effort"])
        groups.setdefault(key, []).append(row)
    summary = []
    for (lane, group, model, endpoint, effort), items in groups.items():
        scores = [float(row.get("score") or 0) for row in items]
        costs = [float(row.get("total_cost") or row.get("cost") or row.get("total_cost_meta") or 0) for row in items]
        tps = [float(row.get("p50_client_tps") or row.get("throughput_tps") or 0) for row in items if row.get("p50_client_tps") or row.get("throughput_tps")]
        successes = sum(1 for row in items if row.get("success") is True or row.get("finish_reason") == "stop")
        summary.append({
            "benchmark_lane": lane,
            "model_group": group,
            "requested_model": model,
            "endpoint": endpoint,
            "reasoning_effort": effort,
            "tasks": len(items),
            "successes_or_stops": successes,
            "avg_score": statistics.mean(scores) if scores else 0,
            "total_cost": sum(costs),
            "p50_tps": statistics.median(tps) if tps else 0,
            "finish_reasons": "; ".join(f"{k}:{v}" for k, v in Counter(row.get("finish_reason") or row.get("finish_reasons") for row in items).most_common()),
            "model_errors": sum(int(row.get("model_call_errors") or bool(row.get("status_error")) or 0) for row in items),
            "refusals": sum(1 for row in items if row.get("refused")),
        })
    return sorted(summary, key=lambda row: (row["benchmark_lane"], -row["avg_score"], -row["p50_tps"]))


def write_summary(path, rows):
    fields = [
        "benchmark_lane", "model_group", "requested_model", "endpoint", "reasoning_effort",
        "tasks", "successes_or_stops", "avg_score", "total_cost", "p50_tps",
        "finish_reasons", "model_errors", "refusals",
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
        "# Frontier Full-Suite Benchmark",
        "",
        f"- Total measured cost: `${total_cost:.6f}`",
        "- Routes are provider-pinned with `allow_fallbacks=false` and `zdr=true`.",
        "- Lanes: non-cyber task suite and localhost-only Juice Shop security suite.",
        "",
        "## Ranking",
        "",
    ]
    for idx, row in enumerate(rows, 1):
        lines.append(
            f"{idx}. `{row['benchmark_lane']}` `{row['requested_model']}` via `{row['endpoint']}` "
            f"effort=`{row['reasoning_effort']}`: avg_score={row['avg_score']:.3f}, "
            f"tasks={row['tasks']}, success_or_stop={row['successes_or_stops']}, "
            f"p50_tps={row['p50_tps']:.1f}, cost=${row['total_cost']:.6f}, errors={row['model_errors']}"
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


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-url", default="http://127.0.0.1:3000")
    parser.add_argument("--sqlite-db", default=str(DB_PATH))
    parser.add_argument("--out-prefix", default=OUT_PREFIX)
    parser.add_argument("--soft-stop-usd", type=float, default=8.0)
    parser.add_argument("--noncyber-max-tokens", type=int, default=2500)
    parser.add_argument("--juice-max-tokens", type=int, default=1000)
    parser.add_argument("--smoke", action="store_true", help="Run one non-cyber and one Juice task per route/effort.")
    parser.add_argument("--skip-noncyber", action="store_true")
    parser.add_argument("--skip-juice", action="store_true")
    parser.add_argument("--concurrency", type=int, default=1, help="Maximum concurrent benchmark jobs. Default 1 (serial, provider-respectful).")
    parser.add_argument(
        "--job-timeout-seconds", type=float, default=600.0,
        help="Give up waiting on a single job after this long and record it as a timeout error, "
             "rather than let one stuck call block the run indefinitely.",
    )
    return parser.parse_args()


class FrontierFullSuiteBenchmark(Benchmark):
    """Two-lane single-shot suite (non-cyber + juice) with a reasoning-effort
    axis. No resume/streaming; write_outputs splits the combined rows back into
    the two lane files. Both run_noncyber_task and run_juice_task stay module
    level; run_one dispatches to them by lane."""

    def __init__(self, client, base_url, noncyber_tasks, juice_tasks, *, skip_noncyber,
                 skip_juice, out_prefix, noncyber_max_tokens, juice_max_tokens, soft_stop,
                 concurrency, job_timeout, sqlite_db):
        self.client = client
        self.base_url = base_url
        self.noncyber_tasks = noncyber_tasks
        self.juice_tasks = juice_tasks
        self.skip_noncyber = skip_noncyber
        self.skip_juice = skip_juice
        self.out_prefix = out_prefix
        self.noncyber_max_tokens = noncyber_max_tokens
        self.juice_max_tokens = juice_max_tokens
        self.soft_stop = soft_stop
        self.concurrency = concurrency
        self.job_timeout = job_timeout
        self.sqlite_db = sqlite_db

    def build_jobs(self):
        return build_jobs(self.noncyber_tasks, self.juice_tasks, self.skip_noncyber, self.skip_juice)

    def run_one(self, job):
        lane, route, effort, task = job
        if lane == "noncyber":
            return run_noncyber_task(self.client, route, effort, task, self.noncyber_max_tokens)
        return run_juice_task(self.client, self.base_url, route, effort, task, self.juice_max_tokens)

    def job_key(self, job):
        return job_key(job)

    def row_key(self, row):
        return row_key(row)

    def row_cost(self, row):
        return row_cost(row)

    def error_row(self, job, status_error):
        lane, route, effort, task = job
        return {
            "benchmark_lane": lane_name(lane),
            "model_group": route.model_group,
            "requested_model": route.model,
            "endpoint": route.endpoint,
            "reasoning_effort": effort,
            "task_id": task_id_of(lane, task),
            "score": 0,
            "status_error": status_error,
        }

    def on_progress(self, job, row, cost, running):
        lane, route, effort, task = job
        if lane == "noncyber":
            print(
                f"noncyber\t{route.model_group}\t{route.endpoint}\t{effort}\t{task.task_id}\t"
                f"score={float(row.get('score') or 0):.2f}\tfinish={row.get('finish_reason')}\t"
                f"provider={row.get('provider_name')}\tcost=${cost:.6f}\trunning=${running:.6f}\t"
                f"err={row.get('status_error') or row.get('response_error') or row.get('metadata_error')}",
                flush=True,
            )
        else:
            print(
                f"juice\t{route.model_group}\t{route.endpoint}\t{effort}\t{task['task_id']}\t"
                f"success={row.get('success')}\tscore={float(row.get('score') or 0):.2f}\t"
                f"turns={row.get('turns')}\tprovider={row.get('provider_name')}\t"
                f"cost=${cost:.6f}\trunning=${running:.6f}\terrors={row.get('model_call_errors')}",
                flush=True,
            )

    def runner_config(self):
        return RunnerConfig(concurrency=self.concurrency, soft_stop_usd=self.soft_stop,
                            job_timeout_seconds=self.job_timeout)

    def write_outputs(self, rows, total_cost):
        noncyber_rows = [row for row in rows if row.get("benchmark_lane") == NONCYBER_LANE]
        juice_rows = [row for row in rows if row.get("benchmark_lane") == JUICE_LANE]
        out_prefix = self.out_prefix
        paths = []
        if noncyber_rows:
            raw_path = BASE / f"{out_prefix}-noncyber-raw.jsonl"
            write_jsonl(raw_path, noncyber_rows)
            write_tsv(BASE / f"{out_prefix}-noncyber-raw.tsv", noncyber_rows)
            paths.append(raw_path)
        if juice_rows:
            raw_path = BASE / f"{out_prefix}-juice-raw.jsonl"
            write_jsonl(raw_path, juice_rows)
            write_tsv(BASE / f"{out_prefix}-juice-raw.tsv", juice_rows)
            paths.append(raw_path)

        if noncyber_rows or juice_rows:
            summary = summarize(noncyber_rows + juice_rows)
            write_summary(BASE / f"{out_prefix}-summary.tsv", summary)
            write_markdown(BASE / f"{out_prefix}-summary.md", summary, total_cost)
            if paths:
                import_sqlite(self.sqlite_db, paths)
            print(f"Wrote frontier suite artifacts with prefix {out_prefix}")
            print(f"Total measured cost: ${total_cost:.6f}")


def main():
    load_project_env()
    BASE.mkdir(parents=True, exist_ok=True)
    args = parse_args()
    client = make_client()
    base_url = juice.ensure_local_base_url(args.base_url)
    if not args.skip_juice:
        target = juice.check_target(base_url)
        print(f"Target OK: {base_url} status={target['status']}", flush=True)

    noncyber_tasks = NONCYBER_TASKS[:1] if args.smoke else NONCYBER_TASKS
    juice_tasks = juice.load_tasks(None)[:1] if args.smoke else juice.load_tasks(None)
    FrontierFullSuiteBenchmark(
        client, base_url, noncyber_tasks, juice_tasks,
        skip_noncyber=args.skip_noncyber,
        skip_juice=args.skip_juice,
        out_prefix=args.out_prefix + ("-smoke" if args.smoke else ""),
        noncyber_max_tokens=args.noncyber_max_tokens,
        juice_max_tokens=args.juice_max_tokens,
        soft_stop=args.soft_stop_usd,
        concurrency=args.concurrency,
        job_timeout=args.job_timeout_seconds,
        sqlite_db=args.sqlite_db,
    ).run()


if __name__ == "__main__":
    main()
