#!/usr/bin/env python3
import concurrent.futures
import csv
import importlib.util
import itertools
import json
import os
import statistics
import argparse
import sys
import threading
import time
from collections import Counter, defaultdict
from pathlib import Path

from openrouter_testing.config import ARTIFACTS_DIR, DEFAULT_DB_PATH, load_project_env
from openrouter_testing.openrouter_client import make_client

SCRIPT_DIR = Path(__file__).resolve().parent
BASE = ARTIFACTS_DIR / "2026-07-05"
spec = importlib.util.spec_from_file_location("provider_bench", SCRIPT_DIR / "provider_controlled_benchmark.py")
provider_bench = importlib.util.module_from_spec(spec)
spec.loader.exec_module(provider_bench)

bench = provider_bench.bench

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
TASKS = [task for task in bench.TASKS if task.task_id in TASK_IDS]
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


def read_jsonl(path):
    if not path.exists():
        return []
    rows = []
    with path.open(encoding="utf-8", errors="replace") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def append_jsonl(path, row):
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")


def row_key(row):
    return (
        row.get("model_group"),
        row.get("requested_model"),
        row.get("endpoint"),
        row.get("task_id"),
    )


def row_cost(row):
    return float(row.get("cost") or row.get("total_cost_meta") or 0)


def is_retry_worthy(status_error):
    if not status_error:
        return False
    if status_error.startswith("HTTP "):
        try:
            code = int(status_error.split()[1])
        except (IndexError, ValueError):
            return True
        return code == 429 or code >= 500
    return True


def is_row_done(row):
    status_error = row.get("status_error")
    if status_error:
        return not is_retry_worthy(status_error)
    return bool(row.get("output_text")) and row.get("finish_reason") == "stop"


def write_jsonl(path, rows):
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")


def write_tsv(path, rows):
    if not rows:
        return
    fields = [key for key in rows[0].keys() if key != "output_text"] + ["output_text"]
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields, delimiter="\t", extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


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
        })
    return sorted(summary, key=lambda row: (-row["effective_score"], -row["completion_rate"], -row["p50_throughput_tps"]))


def write_summary_tsv(path, rows):
    fields = [
        "model_group", "requested_model", "endpoint", "calls", "stop_completions",
        "strict_route_stop_completions", "route_matches", "length_count",
        "error_or_missing_count", "stop_avg_score", "completion_rate",
        "effective_score", "total_cost", "effective_score_per_cent",
        "p50_latency_ms", "p50_throughput_tps", "finish_reasons", "providers",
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


def load_endpoint_caps(sqlite_db, routes):
    """Look up each route's actual max_completion_tokens (recorded during ZDR
    discovery) so we never request more than an endpoint can give.

    A request pinned to one endpoint (allow_fallbacks=False) with max_tokens
    above that endpoint's real completion cap gets rejected outright --
    "No endpoints found", indistinguishable at a glance from a ZDR block, but
    a completely different and avoidable problem. Observed live:
    qwen/qwen-2.5-7b-instruct via together/fp8 (cap 2048) rejected a
    max_tokens=6000 request every single time, not transiently.
    """
    if not sqlite_db:
        return {}
    from openrouter_testing import benchmark_db

    con = benchmark_db.connect(sqlite_db)
    caps = {}
    try:
        for _group, model, endpoint in routes:
            row = con.execute(
                "SELECT max_completion_tokens FROM zdr_probes WHERE model_id=? AND endpoint=?",
                (model, endpoint),
            ).fetchone()
            if row and row[0]:
                caps[(model, endpoint)] = row[0]
    finally:
        con.close()
    return caps


def effective_max_tokens(default_max_tokens, route_caps, model, endpoint):
    cap = route_caps.get((model, endpoint))
    if cap:
        return min(default_max_tokens, cap)
    return default_max_tokens


def run_job(client, job, max_tokens, semaphores, route_caps=None):
    model_group, model, endpoint, task = job
    effective = effective_max_tokens(max_tokens, route_caps or {}, model, endpoint)
    with semaphores[endpoint.split("/")[0]]:
        return provider_bench.call_route(client, model_group, model, endpoint, task, 1, effective)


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
    row_index = {row_key(row): idx for idx, row in enumerate(rows)}
    completed = set()
    if not args.no_resume:
        completed = {row_key(row) for row in rows if is_row_done(row)}
    total = sum(row_cost(row) for row in rows)
    jobs = build_interleaved_jobs(routes, tasks, completed)
    print(
        f"Prepared routes={len(routes)} tasks={len(tasks)} existing_rows={len(rows)} "
        f"skipped_existing={len(completed)} existing_cost=${total:.6f} "
        f"concurrency={args.concurrency} per_endpoint={args.per_endpoint_concurrency}",
        flush=True,
    )

    write_lock = threading.Lock()
    # Keyed by provider company (the part before "/"), not the exact
    # quantization tag: deepinfra/fp4 and deepinfra/bf16 must share one
    # semaphore, or "respectful concurrency to one provider" doesn't actually
    # hold when different routes happen to use different quant tags on it.
    companies = sorted({endpoint.split("/")[0] for _, _, endpoint in routes})
    semaphores = {company: threading.Semaphore(args.per_endpoint_concurrency) for company in companies}
    next_job = 0
    futures = {}
    submitted_at = {}
    # A ThreadPoolExecutor worker running a genuinely stuck call can't be
    # forcibly killed -- future.cancel() is a no-op once a future has started
    # running. Observed live: a single hung deepinfra call held that
    # provider's semaphore forever, and once enough deepinfra jobs queued up
    # behind it, they consumed the ENTIRE concurrency budget with futures
    # that would never complete, freezing unrelated providers (together,
    # nextbit, wandb) too -- concurrent.futures.wait() with no timeout will
    # happily wait forever for that. Polling with a short timeout lets us
    # notice and give up on any individual job past --job-timeout-seconds
    # without ever blocking indefinitely on one. The poll interval must never
    # exceed the timeout itself, or a timed-out job wouldn't be noticed until
    # the NEXT poll boundary -- negligible slack for the 600s default, but a
    # real correctness gap for any --job-timeout-seconds smaller than 5s.
    poll_interval_seconds = min(5.0, max(args.job_timeout_seconds, 0.1))

    def submit_more(executor):
        nonlocal next_job
        while next_job < len(jobs) and len(futures) < args.concurrency and total < args.soft_stop_usd:
            job = jobs[next_job]
            next_job += 1
            future = executor.submit(run_job, client, job, args.max_tokens, semaphores, route_caps)
            futures[future] = job
            submitted_at[future] = time.monotonic()

    # Not using `with ThreadPoolExecutor(...) as executor` deliberately: its
    # __exit__ calls shutdown(wait=True), which blocks until EVERY submitted
    # future finishes -- including ones we've already given up on above. That
    # would silently undo the whole point of --job-timeout-seconds right at
    # the finish line. shutdown(wait=False) below lets this function return
    # (and the finally block flush results) without waiting on a thread that
    # may never finish; Python's own interpreter-exit machinery may still
    # briefly wait on it at process teardown, but that's after all of our own
    # data-writing logic has already run.
    executor = concurrent.futures.ThreadPoolExecutor(max_workers=args.concurrency)
    try:
        submit_more(executor)
        while futures:
            done, _ = concurrent.futures.wait(futures, timeout=poll_interval_seconds, return_when=concurrent.futures.FIRST_COMPLETED)
            now = time.monotonic()
            timed_out = [
                f for f in futures
                if f not in done and now - submitted_at.get(f, now) > args.job_timeout_seconds
            ]
            for future in done | set(timed_out):
                job = futures.pop(future)
                submitted_at.pop(future, None)
                model_group, model, endpoint, task = job
                key = (model_group, model, endpoint, task.task_id)
                if future in done:
                    try:
                        row = future.result()
                    except Exception as exc:
                        row = {
                            "model_group": model_group,
                            "requested_model": model,
                            "endpoint": endpoint,
                            "task_id": task.task_id,
                            "score": 0,
                            "status_error": repr(exc),
                        }
                else:
                    row = {
                        "model_group": model_group,
                        "requested_model": model,
                        "endpoint": endpoint,
                        "task_id": task.task_id,
                        "score": 0,
                        "status_error": f"job_timeout_after_{args.job_timeout_seconds:.0f}s",
                    }
                row["benchmark_lane"] = benchmark_lane
                row["run_out_prefix"] = args.out_prefix
                cost = row_cost(row)
                with write_lock:
                    if key in row_index:
                        total -= row_cost(rows[row_index[key]])
                        rows[row_index[key]] = row
                    else:
                        row_index[key] = len(rows)
                        rows.append(row)
                    append_jsonl(raw_path, row)
                    total += cost
                print(
                    f"{model_group}\t{endpoint}\t{task.task_id}\tprovider={row.get('provider_name')}\t"
                    f"score={float(row.get('score') or 0):.2f}\tfinish={row.get('finish_reason')}\t"
                    f"cost=${cost:.6f}\trunning=${total:.6f}\t"
                    f"err={row.get('status_error') or row.get('response_error') or row.get('metadata_error')}",
                    flush=True,
                )
            submit_more(executor)
            if total >= args.soft_stop_usd and not futures:
                print(f"Soft stop reached: ${total:.6f}", flush=True)
                break
    except KeyboardInterrupt:
        print("Interrupted; finalizing streamed rows before exit.", flush=True)
    finally:
        executor.shutdown(wait=False)
        if rows:
            # Rewrite from memory so a forced run or resumed run leaves one
            # consistently formatted file even though rows stream during calls.
            write_jsonl(raw_path, rows)
            write_tsv(raw_tsv_path, rows)
            summary = aggregate(rows)
            write_summary_tsv(summary_path, summary)
            write_markdown(
                md_path,
                summary,
                total,
                task_count=len(tasks),
                max_tokens=args.max_tokens,
                title=args.title,
            )
            import_sqlite(args.sqlite_db, raw_path)
            print(f"Wrote {raw_path.name}, {raw_tsv_path.name}, {summary_path.name}, {md_path.name}")
            print(f"Total measured cost: ${total:.6f}")


if __name__ == "__main__":
    main()
