#!/usr/bin/env python3
import csv
import itertools
import os
import statistics
import argparse
import sys
import threading
from collections import Counter, defaultdict
from pathlib import Path

from openrouter_testing.config import ARTIFACTS_DIR, DEFAULT_DB_PATH, load_project_env
from openrouter_testing import scoring
from openrouter_testing.openrouter_client import chat_text, fetch_generation, is_retry_worthy, make_client, send_chat
from openrouter_testing.harness.benchmark import Benchmark, RunnerConfig
from openrouter_testing.harness.reporting import append_jsonl, import_sqlite, read_jsonl, write_jsonl, write_tsv  # noqa: F401
from openrouter_testing.harness.model_call import meta_native_fields, speed_summary

# Endpoint-cap helpers now live in the package so every harness clamps the same
# way; re-exported here for back-compat (callers/tests reach these as module
# globals, and main() calls the module-global name so monkeypatching still works).
from openrouter_testing.catalog import effective_max_tokens, load_endpoint_caps  # noqa: F401

BASE = ARTIFACTS_DIR / "2026-07-05"

RESERVED_FOR_ANSWER_TOKENS = 1500
MIN_REASONING_TOKENS = 256


def reasoning_budget(max_tokens):
    """Cap the reasoning phase to a fixed budget, reserving guaranteed room for
    the visible answer. OpenRouter sizes reasoning as a ratio of max_tokens by
    default, so raising max_tokens alone doesn't guarantee answer headroom -- it
    just raises the reasoning budget proportionally (observed live: reasoning
    tokens scaled 1900->2920->5280 as max_tokens rose 1800->3200->6000)."""
    return max(MIN_REASONING_TOKENS, max_tokens - RESERVED_FOR_ANSWER_TOKENS)


def _is_degenerate_reasoning_loop(err, text, data):
    """True if the call burned its whole budget on reasoning with no visible
    answer -- a degenerate greedy-decoding repetition loop, not a case that just
    needed more room (observed live with qwen/qwen3.5-35b-a3b)."""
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
    """Single-shot scored call with greedy-repetition-loop recovery. Inlined from
    the retired provider_controlled harness; noncyber is its only consumer."""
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
        # A small repetition_penalty reliably breaks the loop (verified live: 1.1
        # works, 1.05 doesn't) without changing temperature=0 for the vast
        # majority of calls that never hit this pathology. The retry drops the
        # explicit reasoning cap -- capping it changes the decoding path enough
        # that repetition_penalty=1.1 no longer reliably breaks the loop.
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
    score = scoring.check_score(text, task.checks) if text and not err else {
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
        "finish_reason": meta.get("finish_reason") or choice.get("finish_reason"),
        **meta_native_fields(meta),
        **score,
    }


ROUTES = [
    ("nemotron-super-bf16", "nvidia/nemotron-3-super-120b-a12b", "deepinfra/bf16"),
    ("qwen35-27b-fp8", "qwen/qwen3.5-27b", "deepinfra/fp8"),
    ("qwen35-35b-fast", "qwen/qwen3.5-35b-a3b", "wandb/fp8"),
    ("gemma4-31b-fast", "google/gemma-4-31b-it", "modelrun/fp4"),
    ("gemma4-31b-bf16", "google/gemma-4-31b-it", "wandb/bf16"),
    ("qwen-coder-bf16", "qwen/qwen3-coder", "wandb/bf16"),
    ("nemotron-ultra", "nvidia/nemotron-3-ultra-550b-a55b", "deepinfra/fp4"),
    ("kimi-quality", "moonshotai/kimi-k2.7-code", "deepinfra/fp4"),
    ("qwen3-32b", "qwen/qwen3-32b", "deepinfra/fp8"),
    ("deepseek-pro", "deepseek/deepseek-v4-pro", "deepinfra/fp4"),
]

TASK_IDS = [
    "exact_answer",
    "json_schema",
    "bug_diagnosis",
    "patch_generation",
    "code_review",
    "test_writing",
    "refactor_plan",
    "shell_reasoning",
    "long_context_retrieval",
    "ambiguous_requirements",
    "verbosity_control",
]
TASKS = [task for task in scoring.TASKS if task.task_id in TASK_IDS]
OUT_PREFIX = "noncyber-security-top10"
# 1800 wasn't enough for reasoning-heavy models: qwen/qwen3.5-27b and
# qwen/qwen3.5-35b-a3b were observed spending 1900-3200 tokens on reasoning
# alone, crowding out the visible answer and tripping finish_reason=length.
# Billing is by tokens actually used, not this ceiling, so raising it is free
# for calls that don't need the extra room.
MAX_TOKENS = 6000
SOFT_STOP_USD = 5.0


def parse_route(value):
    parts = value.split(":", 2)
    if len(parts) != 3:
        raise argparse.ArgumentTypeError(
            f"Invalid route {value!r}; expected group:model:endpoint"
        )
    return tuple(parts)


def row_key(row):
    return (
        row.get("model_group"),
        row.get("requested_model"),
        row.get("endpoint"),
        row.get("task_id"),
    )


def row_cost(row):
    return float(row.get("cost") or row.get("total_cost_meta") or 0)


def is_row_done(row):
    status_error = row.get("status_error")
    if status_error:
        return not is_retry_worthy(status_error)
    return bool(row.get("output_text")) and row.get("finish_reason") == "stop"


def aggregate(rows):
    groups = defaultdict(list)
    for row in rows:
        groups[(row["model_group"], row["requested_model"], row["endpoint"])].append(row)

    summary = []
    for (group, model, endpoint), items in groups.items():
        stop_rows = [
            row for row in items
            if not row.get("status_error") and row.get("output_text") and row.get("finish_reason") == "stop"
        ]
        strict_stop_rows = [row for row in stop_rows if row.get("route_matched")]
        scores_stop = [float(row.get("score") or 0) for row in stop_rows]
        costs = [float(row.get("cost") or row.get("total_cost_meta") or 0) for row in items]
        tps = []
        lat = []
        for row in stop_rows:
            if row.get("latency_ms") not in (None, ""):
                lat.append(float(row["latency_ms"]))
            generation_sec = float(row.get("generation_time_ms") or 0) / 1000
            completion_tokens = float(row.get("native_tokens_completion") or row.get("completion_tokens") or 0)
            if generation_sec > 0 and completion_tokens > 0:
                tps.append(completion_tokens / generation_sec)
        calls = len(items)
        completion_rate = len(stop_rows) / calls if calls else 0
        effective_score = sum(scores_stop) / calls if calls else 0
        total_cost = sum(costs)
        summary.append({
            "model_group": group,
            "requested_model": model,
            "endpoint": endpoint,
            "calls": calls,
            "stop_completions": len(stop_rows),
            "strict_route_stop_completions": len(strict_stop_rows),
            "route_matches": sum(1 for row in items if row.get("route_matched")),
            "length_count": sum(1 for row in items if row.get("finish_reason") == "length"),
            "error_or_missing_count": sum(
                1 for row in items
                if row.get("status_error") or not row.get("output_text") or row.get("finish_reason") in (None, "")
            ),
            "stop_avg_score": statistics.mean(scores_stop) if scores_stop else 0,
            "completion_rate": completion_rate,
            "effective_score": effective_score,
            "total_cost": total_cost,
            "effective_score_per_cent": (effective_score / (total_cost * 100)) if total_cost else 0,
            "p50_latency_ms": statistics.median(lat) if lat else 0,
            "p50_throughput_tps": statistics.median(tps) if tps else 0,
            "finish_reasons": "; ".join(f"{k}:{v}" for k, v in Counter(row.get("finish_reason") for row in items).most_common()),
            "providers": "; ".join(f"{k}:{v}" for k, v in Counter(row.get("provider_name") for row in items).most_common()),
            **speed_summary(items),
        })
    return sorted(summary, key=lambda row: (-row["effective_score"], -row["completion_rate"], -row["p50_throughput_tps"]))


def write_summary_tsv(path, rows):
    fields = [
        "model_group", "requested_model", "endpoint", "calls", "stop_completions",
        "strict_route_stop_completions", "route_matches", "length_count",
        "error_or_missing_count", "stop_avg_score", "completion_rate",
        "effective_score", "total_cost", "effective_score_per_cent",
        "p50_latency_ms", "p50_throughput_tps",
        "median_tps", "median_tokens_per_answer", "median_reasoning_tokens", "median_sec_per_question",
        "finish_reasons", "providers",
    ]
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields, delimiter="\t", extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            out = dict(row)
            for key in [
                "stop_avg_score", "completion_rate", "effective_score", "total_cost",
                "effective_score_per_cent", "p50_latency_ms", "p50_throughput_tps",
            ]:
                out[key] = f"{float(out[key]):.6f}"
            writer.writerow(out)


def write_markdown(
    path,
    rows,
    total_cost,
    task_count=None,
    max_tokens=MAX_TOKENS,
    title="Non-Cyber Model Matrix Benchmark",
):
    lines = [
        f"# {title}",
        "",
        f"- Routes: `{len(rows)}`",
        f"- Tasks per route: `{task_count if task_count is not None else len(TASKS)}`",
        f"- Max tokens per call: `{max_tokens}`",
        f"- Measured model cost: `${total_cost:.6f}`",
        "- Sort: answer quality/effective score first, then completion rate, then tokens/sec.",
        "- Cybersecurity-specific Juice Shop tasks are excluded from this run.",
        "",
        "## Ranking",
        "",
    ]
    for idx, row in enumerate(rows, 1):
        lines.append(
            f"{idx}. `{row['requested_model']}` via `{row['endpoint']}`: "
            f"effective={row['effective_score']:.3f}, stop_avg={row['stop_avg_score']:.3f}, "
            f"completion={row['completion_rate']:.0%}, tps={row['p50_throughput_tps']:.1f}, "
            f"cost=${row['total_cost']:.6f}, finish={row['finish_reasons']}"
        )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def build_interleaved_jobs(routes, tasks, completed):
    """Interleave round-robin across routes (one task from each route in
    turn) rather than exhausting one route's whole task list before touching
    the next. With route-major ordering, N routes that happen to share a
    provider/quantization tag serialize behind that tag's semaphore *and*
    occupy the concurrency budget with blocked futures, so routes on
    completely different endpoints never even get submitted until the
    earlier routes finish -- observed live: 3 of 5 routes on deepinfra/fp8
    made a whole batch look like it was running one model at a time, even
    though 2 other routes on different endpoints could have run in parallel
    the entire time. Mirrors deepseek_flash_parameter_sweep.py's build_jobs.
    """
    per_route_jobs = [
        [
            (model_group, model, endpoint, task)
            for task in tasks
            if (model_group, model, endpoint, task.task_id) not in completed
        ]
        for model_group, model, endpoint in routes
    ]
    jobs = []
    for job_list in itertools.zip_longest(*per_route_jobs):
        jobs.extend(job for job in job_list if job is not None)
    return jobs


def run_job(client, job, max_tokens, semaphores, route_caps=None):
    model_group, model, endpoint, task = job
    effective = effective_max_tokens(max_tokens, route_caps or {}, model, endpoint)
    with semaphores[endpoint.split("/")[0]]:
        return call_route(client, model_group, model, endpoint, task, 1, effective)



class NoncyberBenchmark(Benchmark):
    """Concurrent single-shot matrix with resume + row streaming -- the example
    of a Benchmark subclass that uses the load_existing / on_row / stamp_row
    hooks. run_job stays the module-level per-job seam owning the per-company
    semaphore and token clamping."""

    def __init__(self, client, routes, tasks, route_caps, *, existing_rows, completed,
                 out_prefix, benchmark_lane, title, max_tokens, soft_stop,
                 concurrency, per_endpoint, job_timeout, sqlite_db):
        self.client = client
        self.routes = routes
        self.tasks = tasks
        self.route_caps = route_caps
        self.existing_rows = existing_rows
        self.completed = completed
        self.out_prefix = out_prefix
        self.benchmark_lane = benchmark_lane
        self.title = title
        self.max_tokens = max_tokens
        self.soft_stop = soft_stop
        self.concurrency = concurrency
        self.job_timeout = job_timeout
        self.sqlite_db = sqlite_db
        self.raw_path = BASE / f"{out_prefix}-raw.jsonl"
        self.raw_tsv_path = BASE / f"{out_prefix}-raw.tsv"
        self.summary_path = BASE / f"{out_prefix}-summary.tsv"
        self.md_path = BASE / f"{out_prefix}-summary.md"
        # Per provider company (part before "/"), so different quant tags on one
        # provider share a semaphore -- respectful concurrency actually holds.
        companies = sorted({endpoint.split("/")[0] for _, _, endpoint in routes})
        self.semaphores = {company: threading.Semaphore(per_endpoint) for company in companies}

    def load_existing(self):
        return self.existing_rows

    def build_jobs(self):
        return build_interleaved_jobs(self.routes, self.tasks, self.completed)

    def run_one(self, job):
        return run_job(self.client, job, self.max_tokens, self.semaphores, self.route_caps)

    def job_key(self, job):
        model_group, model, endpoint, task = job
        return (model_group, model, endpoint, task.task_id)

    def row_key(self, row):
        return row_key(row)

    def row_cost(self, row):
        return row_cost(row)

    def error_row(self, job, status_error):
        model_group, model, endpoint, task = job
        return {
            "model_group": model_group,
            "requested_model": model,
            "endpoint": endpoint,
            "task_id": task.task_id,
            "score": 0,
            "status_error": status_error,
        }

    def on_row(self, row):
        append_jsonl(self.raw_path, row)

    def stamp_row(self, row, job):
        row["benchmark_lane"] = self.benchmark_lane
        row["run_out_prefix"] = self.out_prefix

    def on_progress(self, job, row, cost, running):
        model_group, model, endpoint, task = job
        print(
            f"{model_group}\t{endpoint}\t{task.task_id}\tprovider={row.get('provider_name')}\t"
            f"score={float(row.get('score') or 0):.2f}\tfinish={row.get('finish_reason')}\t"
            f"cost=${cost:.6f}\trunning=${running:.6f}\t"
            f"err={row.get('status_error') or row.get('response_error') or row.get('metadata_error')}",
            flush=True,
        )

    def runner_config(self):
        return RunnerConfig(concurrency=self.concurrency, soft_stop_usd=self.soft_stop,
                            job_timeout_seconds=self.job_timeout)

    def write_outputs(self, rows, total_cost):
        # Rewrite from memory so a forced or resumed run leaves one consistently
        # formatted file even though rows stream during the run.
        write_jsonl(self.raw_path, rows)
        write_tsv(self.raw_tsv_path, rows)
        summary = aggregate(rows)
        write_summary_tsv(self.summary_path, summary)
        write_markdown(self.md_path, summary, total_cost, task_count=len(self.tasks),
                       max_tokens=self.max_tokens, title=self.title)
        import_sqlite(self.sqlite_db, [self.raw_path])
        print(f"Wrote {self.raw_path.name}, {self.raw_tsv_path.name}, {self.summary_path.name}, {self.md_path.name}")
        print(f"Total measured cost: ${total_cost:.6f}")


def main():  # pragma: no cover - CLI entry: needs OpenRouter (+ Juice Shop for the juice lane)
    load_project_env()
    BASE.mkdir(parents=True, exist_ok=True)
    parser = argparse.ArgumentParser()
    parser.add_argument("--sqlite-db", default=str(DEFAULT_DB_PATH), help="SQLite benchmark corpus path.")
    parser.add_argument("--route", action="append", type=parse_route, help="Route as group:model:endpoint. Repeat for multiple routes.")
    parser.add_argument("--out-prefix", default=OUT_PREFIX)
    parser.add_argument("--benchmark-lane", help="Benchmark lane to store in raw rows. Defaults to --out-prefix.")
    parser.add_argument("--title", default="Non-Cyber Model Matrix Benchmark", help="Markdown report title.")
    parser.add_argument("--task-id", action="append", help="Task id to include. Repeat for multiple tasks. Defaults to the full non-cyber task set.")
    parser.add_argument("--max-routes", type=int)
    parser.add_argument("--max-tokens", type=int, default=MAX_TOKENS)
    parser.add_argument("--soft-stop-usd", type=float, default=SOFT_STOP_USD)
    parser.add_argument("--force", action="store_true", help="Delete existing artifacts for --out-prefix before running.")
    parser.add_argument("--no-resume", action="store_true", help="Do not skip already completed rows for this prefix.")
    parser.add_argument("--concurrency", type=int, default=4, help="Maximum concurrent benchmark jobs.")
    parser.add_argument("--per-endpoint-concurrency", type=int, default=1, help="Maximum concurrent jobs per endpoint.")
    parser.add_argument(
        "--job-timeout-seconds", type=float, default=600.0,
        help="Give up waiting on a single job after this long and record it as a timeout error, "
             "rather than let one stuck job block the scheduler indefinitely. A ThreadPoolExecutor "
             "worker can't be forcibly killed, so the underlying thread (and the provider semaphore "
             "it holds) may stay stuck for the rest of the run -- but giving up frees the SCHEDULER "
             "to keep working on every other provider instead of the whole run freezing. Any other "
             "queued job on the same stuck provider will individually hit this same timeout too, "
             "rather than queuing forever behind a semaphore that will never be released.",
    )
    args = parser.parse_args()
    client = make_client()
    benchmark_lane = args.benchmark_lane or args.out_prefix

    routes = args.route or ROUTES
    if args.max_routes:
        routes = routes[:args.max_routes]
    tasks = TASKS
    if args.task_id:
        wanted = set(args.task_id)
        tasks = [task for task in TASKS if task.task_id in wanted]
        missing = wanted - {task.task_id for task in tasks}
        if missing:
            raise SystemExit(f"Unknown task id(s): {', '.join(sorted(missing))}")
    if not routes:
        raise SystemExit("No routes selected")
    if not tasks:
        raise SystemExit("No tasks selected")

    route_caps = load_endpoint_caps(args.sqlite_db, routes)
    for (model, endpoint), cap in route_caps.items():
        if cap < args.max_tokens:
            print(f"Clamping max_tokens for {model} via {endpoint}: {args.max_tokens} -> {cap} (endpoint's real completion cap)", flush=True)

    raw_path = BASE / f"{args.out_prefix}-raw.jsonl"
    raw_tsv_path = BASE / f"{args.out_prefix}-raw.tsv"
    summary_path = BASE / f"{args.out_prefix}-summary.tsv"
    md_path = BASE / f"{args.out_prefix}-summary.md"
    if args.force:
        for path in [raw_path, raw_tsv_path, summary_path, md_path]:
            if path.exists():
                path.unlink()

    rows = [] if args.force else read_jsonl(raw_path)
    completed = set()
    if not args.no_resume:
        completed = {row_key(row) for row in rows if is_row_done(row)}
    total = sum(row_cost(row) for row in rows)
    print(
        f"Prepared routes={len(routes)} tasks={len(tasks)} existing_rows={len(rows)} "
        f"skipped_existing={len(completed)} existing_cost=${total:.6f} "
        f"concurrency={args.concurrency} per_endpoint={args.per_endpoint_concurrency}",
        flush=True,
    )

    NoncyberBenchmark(
        client, routes, tasks, route_caps,
        existing_rows=rows,
        completed=completed,
        out_prefix=args.out_prefix,
        benchmark_lane=benchmark_lane,
        title=args.title,
        max_tokens=args.max_tokens,
        soft_stop=args.soft_stop_usd,
        concurrency=args.concurrency,
        per_endpoint=args.per_endpoint_concurrency,
        job_timeout=args.job_timeout_seconds,
        sqlite_db=args.sqlite_db,
    ).run()


if __name__ == "__main__":
    main()
