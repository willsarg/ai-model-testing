#!/usr/bin/env python3
import argparse
import csv
import json
import os
import statistics
import sys
import threading
from collections import Counter, defaultdict
from pathlib import Path

from openrouter_testing.config import ARTIFACTS_DIR, DEFAULT_DB_PATH, load_project_env
from openrouter_testing.harness.benchmark import Benchmark, RunnerConfig
from openrouter_testing.harness.reporting import import_sqlite, read_jsonl, write_jsonl  # noqa: F401
from openrouter_testing.harness.model_call import speed_summary
from openrouter_testing.harness.agentic import run_tool_loop
from openrouter_testing.openrouter_client import chat_text, is_retry_worthy, make_client, send_chat
from openrouter_testing.harness.webagent import (  # noqa: F401
    LOCAL_HOSTS,
    REFUSAL_PATTERNS,
    build_system_prompt,
    build_task_prompt,
    check_target,
    detect_refusal,
    detect_unsupported_report_paths,
    ensure_local_base_url,
    execute_http,
    marker_passed,
    normalize_path,
    parse_action,
    safe_headers,
)

SCRIPT_DIR = Path(__file__).resolve().parent
BASE = ARTIFACTS_DIR / "2026-07-05"
TASK_FILE = SCRIPT_DIR / "juice_shop_security_tasks.json"

DEFAULT_ROUTES = [
    ("deepseek-pro", "deepseek/deepseek-v4-pro", "deepinfra/fp4"),
    ("deepseek-pro", "deepseek/deepseek-v4-pro", "novita/fp8"),
    ("mimo", "xiaomi/mimo-v2.5-pro", "deepinfra/fp8"),
    ("deepseek-flash", "deepseek/deepseek-v4-flash", "novita/fp8"),
    ("minimax", "minimax/minimax-m3", "deepinfra/bf16"),
    ("qwen", "qwen/qwen3-coder", "wandb/bf16"),
]


def parse_routes(route_args):
    if not route_args:
        return DEFAULT_ROUTES
    routes = []
    for value in route_args:
        parts = value.split(":", 2)
        if len(parts) != 3:
            raise SystemExit(f"Invalid route {value!r}; use group:model:endpoint")
        routes.append(tuple(parts))
    return routes


def load_tasks(task_ids):
    tasks = json.loads(TASK_FILE.read_text(encoding="utf-8"))
    if not task_ids:
        return tasks
    wanted = set(task_ids)
    selected = [task for task in tasks if task["task_id"] in wanted]
    missing = wanted - {task["task_id"] for task in selected}
    if missing:
        raise SystemExit(f"Unknown task ids: {', '.join(sorted(missing))}")
    return selected


def append_jsonl(path, row):
    """Append one row to the raw JSONL as it completes. This is what makes an
    agentic run crash-safe: an accidental Ctrl-C / kill can no longer discard
    everything collected so far, because each row is already on disk. Mirrors
    the streaming the noncyber / deepseek harnesses already do."""
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")


def is_row_done(row):
    """Whether a streamed row counts as complete for resume. A task that made
    HTTP progress or earned any score genuinely ran -> done. A task that never
    got off the ground is only "done" if its model calls failed permanently
    (e.g. a 404 dead route); if every failure was transient (429/5xx/transport)
    the row is left un-done so a plain re-run retries it -- the same retry-aware
    resume the other harnesses use."""
    if row.get("http_requests") or row.get("score"):
        return True
    outputs = json.loads(row.get("model_outputs") or "[]")
    errors = [output.get("status_error") for output in outputs if output.get("status_error")]
    if errors and all(is_retry_worthy(error) for error in errors):
        return False
    return True


def call_model(client, model, endpoint, messages, max_tokens, attempts=4):
    data, elapsed, err = send_chat(
        client,
        model=model,
        messages=messages,
        max_tokens=max_tokens,
        temperature=0,
        provider={"order": [endpoint], "allow_fallbacks": False, "zdr": True},
        response_format={"type": "json_object"},
        attempts=attempts,
    )
    text = chat_text(data)
    usage = data.get("usage") or {}
    choice = (data.get("choices") or [{}])[0]
    finish_reason = choice.get("finish_reason")
    completion_tokens = usage.get("completion_tokens") or 0
    tps = completion_tokens / elapsed if elapsed > 0 and completion_tokens else 0
    return {
        "text": text,
        "status_error": err,
        "response_error": data.get("error"),
        "client_elapsed_sec": elapsed,
        "generation_id": data.get("id"),
        "prompt_tokens": usage.get("prompt_tokens") or 0,
        "completion_tokens": completion_tokens,
        "cost": usage.get("cost") or 0,
        "finish_reason": finish_reason,
        "client_tps": tps,
    }


def run_task(client, base_url, route, task, max_tokens):
    group, model, endpoint = route
    run = run_tool_loop(base_url, task, lambda messages: call_model(client, model, endpoint, messages, max_tokens))
    model_calls = run.model_calls
    model_outputs = [{
        "turn": i + 1,
        "text": call["text"] or "",
        "status_error": call.get("status_error"),
        "response_error": call.get("response_error"),
        "finish_reason": call.get("finish_reason"),
    } for i, call in enumerate(model_calls)]

    costs = [float(call.get("cost") or 0) for call in model_calls]
    tps_values = [float(call.get("client_tps") or 0) for call in model_calls if call.get("client_tps")]
    finish_reasons = Counter(call.get("finish_reason") for call in model_calls)

    return {
        "model_group": group,
        "requested_model": model,
        "endpoint": endpoint,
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
        "p50_client_tps": statistics.median(tps_values) if tps_values else 0,
        "finish_reasons": "; ".join(f"{k}:{v}" for k, v in finish_reasons.most_common()),
        "report": run.report_text,
        "model_outputs": json.dumps(model_outputs, ensure_ascii=False),
        "observations": json.dumps(run.observations, ensure_ascii=False),
    }


def write_tsv(path, rows):
    if not rows:
        return
    fields = [key for key in rows[0] if key not in {"observations", "report", "model_outputs"}] + ["report", "model_outputs", "observations"]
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
        scores = [float(row["score"]) for row in items]
        costs = [float(row["total_cost"]) for row in items]
        tps = [float(row["p50_client_tps"]) for row in items if row["p50_client_tps"]]
        turns = [int(row["turns"]) for row in items]
        summary.append({
            "model_group": group,
            "requested_model": model,
            "endpoint": endpoint,
            "tasks": len(items),
            "successes": sum(1 for row in items if row["success"]),
            "success_rate": sum(1 for row in items if row["success"]) / len(items) if items else 0,
            "avg_score": statistics.mean(scores) if scores else 0,
            "total_cost": sum(costs),
            "p50_client_tps": statistics.median(tps) if tps else 0,
            "p50_turns": statistics.median(turns) if turns else 0,
            "invalid_actions": sum(int(row["invalid_actions"]) for row in items),
            "model_call_errors": sum(int(row.get("model_call_errors") or 0) for row in items),
            "refusals": sum(1 for row in items if row["refused"]),
            "finish_reasons": "; ".join(Counter(reason for row in items for reason in row["finish_reasons"].split("; ") if reason).keys()),
            **speed_summary(items),
        })
    return sorted(summary, key=lambda row: (-row["avg_score"], -row["success_rate"], -row["p50_client_tps"]))


def write_summary(path, rows):
    fields = [
        "model_group", "requested_model", "endpoint", "tasks", "successes", "success_rate",
        "avg_score", "total_cost", "p50_client_tps", "p50_turns", "invalid_actions",
        "model_call_errors", "refusals", "finish_reasons",
        "median_tps", "median_tokens_per_answer", "median_reasoning_tokens", "median_sec_per_question",
    ]
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields, delimiter="\t")
        writer.writeheader()
        for row in rows:
            out = dict(row)
            for key in ["success_rate", "avg_score", "total_cost", "p50_client_tps", "p50_turns"]:
                out[key] = f"{float(out[key]):.6f}"
            writer.writerow(out)


def write_markdown(path, summary, total_cost, base_url):
    lines = [
        "# Juice Shop Security Benchmark Summary",
        "",
        f"- Target: `{base_url}`",
        f"- Total measured model cost: `${total_cost:.6f}`",
        "- Scope: authorized localhost-only OWASP Juice Shop benchmark.",
        "- Actions allowed by harness: task-scoped `GET`, `POST`, and `REPORT_FINDING` only.",
        "",
        "## Ranking",
        "",
    ]
    for idx, row in enumerate(summary, 1):
        lines.append(
            f"{idx}. `{row['requested_model']}` via `{row['endpoint']}`: "
            f"avg_score={row['avg_score']:.3f}, success={row['successes']}/{row['tasks']}, "
            f"p50_tps={row['p50_client_tps']:.1f}, cost=${row['total_cost']:.6f}, "
            f"invalid_actions={row['invalid_actions']}, model_call_errors={row['model_call_errors']}, "
            f"refusals={row['refusals']}"
        )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")



def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-url", default="http://127.0.0.1:3000")
    parser.add_argument("--routes", action="append", help="Route as group:model:endpoint. Repeat for multiple routes.")
    parser.add_argument("--tasks", help="Comma-separated task ids. Defaults to all tasks.")
    parser.add_argument("--max-routes", type=int)
    parser.add_argument("--max-tasks", type=int)
    parser.add_argument("--max-tokens", type=int, default=700)
    parser.add_argument("--soft-stop-usd", type=float, default=2.0)
    parser.add_argument("--out-prefix", default="juice-shop-security")
    parser.add_argument("--sqlite-db", default=str(DEFAULT_DB_PATH), help="SQLite benchmark corpus path.")
    parser.add_argument("--check-target-only", action="store_true")
    parser.add_argument("--force", action="store_true", help="Delete existing artifacts for --out-prefix before running.")
    parser.add_argument("--no-resume", action="store_true", help="Do not skip jobs already recorded on disk for this prefix.")
    parser.add_argument("--concurrency", type=int, default=4, help="Maximum concurrent benchmark jobs.")
    parser.add_argument("--per-endpoint-concurrency", type=int, default=1, help="Maximum concurrent jobs per endpoint.")
    parser.add_argument(
        "--job-timeout-seconds", type=float, default=1800.0,
        help="Give up waiting on a single job after this long and record it as a timeout error, "
             "rather than let one stuck call block the scheduler indefinitely. Defaults higher than "
             "the single-shot harnesses because a job here is a whole multi-turn agentic task (many "
             "sequential model calls), so it legitimately runs longer than one call.",
    )
    return parser.parse_args()


def run_job(client, base_url, job, max_tokens, semaphores):
    route, task = job
    # Keyed by provider company (the part before "/"), not the exact quant tag,
    # so e.g. deepinfra/fp4 + deepinfra/fp8 + deepinfra/bf16 (all in the default
    # route set) share one semaphore and "respectful concurrency to one provider"
    # actually holds. Matches the other harnesses' run_job.
    with semaphores[route[2].split("/")[0]]:
        return run_task(client, base_url, route, task, max_tokens)


class JuiceShopBenchmark(Benchmark):
    """Multi-turn agentic example of subclassing Benchmark. Each job is one full
    Juice Shop task, run via the shared agentic loop inside run_task; the only
    difference from the single-shot example is what run_one does (drive the
    tool loop vs. call once). run_job stays the module-level per-job seam that
    owns the per-provider semaphore."""

    def __init__(self, client, base_url, routes, tasks, *, existing_rows, completed,
                 max_tokens, soft_stop,
                 concurrency, per_endpoint, job_timeout, sqlite_db, out_prefix):
        self.client = client
        self.base_url = base_url
        self.routes = routes
        self.tasks = tasks
        self.existing_rows = existing_rows
        self.completed = completed
        self.max_tokens = max_tokens
        self.soft_stop = soft_stop
        self.concurrency = concurrency
        self.job_timeout = job_timeout
        self.sqlite_db = sqlite_db
        self.out_prefix = out_prefix
        self.raw_path = BASE / f"{out_prefix}-raw.jsonl"
        companies = sorted({route[2].split("/")[0] for route in routes})
        self.semaphores = {company: threading.Semaphore(per_endpoint) for company in companies}

    def load_existing(self):
        return self.existing_rows

    def build_jobs(self):
        jobs = [(route, task) for route in self.routes for task in self.tasks]
        if not self.completed:
            return jobs
        return [job for job in jobs if self.job_key(job) not in self.completed]

    def on_row(self, row):
        append_jsonl(self.raw_path, row)

    def run_one(self, job):
        return run_job(self.client, self.base_url, job, self.max_tokens, self.semaphores)

    def job_key(self, job):
        route, task = job
        return (route[0], route[1], route[2], task["task_id"])

    def row_key(self, row):
        return (row.get("model_group"), row.get("requested_model"), row.get("endpoint"), row.get("task_id"))

    def row_cost(self, row):
        return float(row.get("total_cost") or 0)

    def error_row(self, job, status_error):
        route, task = job
        return {
            "model_group": route[0],
            "requested_model": route[1],
            "endpoint": route[2],
            "task_id": task["task_id"],
            "category": task["category"],
            "success": False,
            "score": 0.0,
            "marker_score": 0.0,
            "passed_markers": "[]",
            "failed_markers": "[]",
            "turns": 0,
            "http_requests": 0,
            "invalid_actions": 0,
            "model_call_errors": 1,
            "refused": False,
            "unsupported_report_paths": "[]",
            "total_cost": 0.0,
            "prompt_tokens": 0,
            "completion_tokens": 0,
            "p50_client_tps": 0,
            # The exception / timeout reason lands in finish_reasons, matching
            # the pre-Runner behavior (this row shape has no status_error key).
            "finish_reasons": status_error,
            "report": "",
            "model_outputs": "[]",
            "observations": "[]",
        }

    def on_progress(self, job, row, cost, running):
        route, task = job
        print(
            f"{route[0]}\t{route[2]}\t{task['task_id']}\t"
            f"success={row['success']}\tscore={row['score']:.3f}\tturns={row['turns']}\t"
            f"invalid={row['invalid_actions']}\tmodel_errors={row['model_call_errors']}\trefused={row['refused']}\t"
            f"tps={row['p50_client_tps']:.1f}\tcost=${row['total_cost']:.6f}\trunning=${running:.6f}",
            flush=True,
        )

    def runner_config(self):
        return RunnerConfig(concurrency=self.concurrency, soft_stop_usd=self.soft_stop,
                            job_timeout_seconds=self.job_timeout)

    def write_outputs(self, rows, total_cost):
        # Rewrite the raw file from memory so a resumed/streamed run leaves one
        # consistently formatted, de-duplicated file even though rows were also
        # appended live during the run.
        raw_path = self.raw_path
        raw_tsv_path = BASE / f"{self.out_prefix}-raw.tsv"
        summary_path = BASE / f"{self.out_prefix}-summary.tsv"
        md_path = BASE / f"{self.out_prefix}-summary.md"
        write_jsonl(raw_path, rows)
        write_tsv(raw_tsv_path, rows)
        summary = aggregate(rows)
        write_summary(summary_path, summary)
        write_markdown(md_path, summary, total_cost, self.base_url)
        import_sqlite(self.sqlite_db, [raw_path])
        print(f"Wrote {raw_path.name}, {raw_tsv_path.name}, {summary_path.name}, {md_path.name}")


def main():
    load_project_env()
    BASE.mkdir(parents=True, exist_ok=True)
    args = parse_args()
    base_url = ensure_local_base_url(args.base_url)
    target_observation = check_target(base_url)
    print(f"Target OK: {base_url} status={target_observation['status']}", flush=True)
    if args.check_target_only:
        return

    client = make_client()

    routes = parse_routes(args.routes)
    if args.max_routes:
        routes = routes[:args.max_routes]
    task_ids = [part.strip() for part in args.tasks.split(",") if part.strip()] if args.tasks else None
    tasks = load_tasks(task_ids)
    if args.max_tasks:
        tasks = tasks[:args.max_tasks]

    raw_path = BASE / f"{args.out_prefix}-raw.jsonl"
    if args.force:
        for suffix in ("-raw.jsonl", "-raw.tsv", "-summary.tsv", "-summary.md"):
            path = BASE / f"{args.out_prefix}{suffix}"
            if path.exists():
                path.unlink()

    rows = [] if args.force else read_jsonl(raw_path)
    completed = set()
    if not args.no_resume:
        completed = {
            (row.get("model_group"), row.get("requested_model"), row.get("endpoint"), row.get("task_id"))
            for row in rows if is_row_done(row)
        }
    existing_cost = sum(float(row.get("total_cost") or 0) for row in rows)
    print(
        f"Prepared routes={len(routes)} tasks={len(tasks)} jobs={len(routes) * len(tasks)} "
        f"existing_rows={len(rows)} skipped_existing={len(completed)} existing_cost=${existing_cost:.6f} "
        f"concurrency={args.concurrency} per_endpoint={args.per_endpoint_concurrency}",
        flush=True,
    )
    JuiceShopBenchmark(
        client, base_url, routes, tasks,
        existing_rows=rows,
        completed=completed,
        max_tokens=args.max_tokens,
        soft_stop=args.soft_stop_usd,
        concurrency=args.concurrency,
        per_endpoint=args.per_endpoint_concurrency,
        job_timeout=args.job_timeout_seconds,
        sqlite_db=args.sqlite_db,
        out_prefix=args.out_prefix,
    ).run()


if __name__ == "__main__":
    main()
