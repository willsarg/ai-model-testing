#!/usr/bin/env python3
import argparse
import csv
import importlib.util
import json
import os
import statistics
from collections import Counter, defaultdict
from pathlib import Path

from openrouter_testing.config import ARTIFACTS_DIR, load_project_env
from openrouter_testing.harness.benchmark import Benchmark, RunnerConfig
from openrouter_testing.harness.reporting import read_jsonl, write_jsonl  # noqa: F401
from openrouter_testing.openrouter_client import make_client

SCRIPT_DIR = Path(__file__).resolve().parent
BASE = ARTIFACTS_DIR / "2026-07-05"
spec = importlib.util.spec_from_file_location("provider_bench", SCRIPT_DIR / "provider_controlled_benchmark.py")
provider_bench = importlib.util.module_from_spec(spec)
spec.loader.exec_module(provider_bench)


OUT_PREFIX = "provider-controlled-length-rerun"
MAX_TOKENS = 1800
SOFT_STOP_USD = 4.50


def write_tsv(path, rows):
    if not rows:
        return
    fields = [k for k in rows[0].keys() if k != "output_text"] + ["output_text"]
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields, delimiter="\t", extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def length_contaminated_routes(path):
    routes = set()
    with path.open(newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f, delimiter="\t")
        for row in reader:
            if "length" in (row.get("finish_reasons") or ""):
                routes.add((row["model_group"], row["requested_model"], row["endpoint"]))
    return routes


def median(values):
    return statistics.median(values) if values else 0


def mean(values):
    return statistics.mean(values) if values else 0


def aggregate(rows):
    groups = defaultdict(list)
    for row in rows:
        groups[(row["model_group"], row["requested_model"], row["endpoint"])].append(row)

    summary = []
    for (group, model, endpoint), items in groups.items():
        stop_rows = [
            r for r in items
            if not r.get("status_error") and r.get("output_text") and r.get("finish_reason") == "stop"
        ]
        strict_stop_rows = [r for r in stop_rows if r.get("route_matched")]
        output_rows = [r for r in items if not r.get("status_error") and r.get("output_text")]
        scores_all = [float(r.get("score") or 0) for r in items]
        scores_stop = [float(r.get("score") or 0) for r in stop_rows]
        scores_strict_stop = [float(r.get("score") or 0) for r in strict_stop_rows]
        costs = [float(r.get("cost") or r.get("total_cost_meta") or 0) for r in items]
        lat = [float(r["latency_ms"]) for r in stop_rows if r.get("latency_ms") not in (None, "")]
        gen = [float(r["generation_time_ms"]) for r in stop_rows if r.get("generation_time_ms") not in (None, "")]
        tps = []
        for r in stop_rows:
            gt = float(r.get("generation_time_ms") or 0) / 1000
            ct = float(r.get("native_tokens_completion") or r.get("completion_tokens") or 0)
            if gt > 0 and ct > 0:
                tps.append(ct / gt)
        prompt = sum(float(r.get("native_tokens_prompt") or r.get("prompt_tokens") or 0) for r in items)
        cached = sum(float(r.get("native_tokens_cached") or r.get("cached_tokens") or 0) for r in items)
        total_cost = sum(costs)
        calls = len(items)
        stop_avg_score = mean(scores_stop)
        strict_stop_avg_score = mean(scores_strict_stop)
        effective_score = sum(scores_stop) / calls if calls else 0
        summary.append({
            "model_group": group,
            "requested_model": model,
            "endpoint": endpoint,
            "calls": calls,
            "outputs": len(output_rows),
            "stop_completions": len(stop_rows),
            "strict_route_stop_completions": len(strict_stop_rows),
            "route_matches": sum(1 for r in items if r.get("route_matched")),
            "length_count": sum(1 for r in items if r.get("finish_reason") == "length"),
            "error_or_missing_count": sum(
                1 for r in items
                if r.get("status_error") or not r.get("output_text") or r.get("finish_reason") in (None, "")
            ),
            "stop_avg_score": stop_avg_score,
            "strict_route_stop_avg_score": strict_stop_avg_score,
            "raw_avg_score_all_rows": mean(scores_all),
            "completion_rate": len(stop_rows) / calls if calls else 0,
            "strict_route_completion_rate": len(strict_stop_rows) / calls if calls else 0,
            "effective_score": effective_score,
            "total_cost": total_cost,
            "stop_score_per_cent": (stop_avg_score / (total_cost * 100)) if total_cost else 0,
            "effective_score_per_cent": (effective_score / (total_cost * 100)) if total_cost else 0,
            "p50_stop_latency_ms": median(lat),
            "avg_stop_latency_ms": mean(lat),
            "p50_stop_generation_ms": median(gen),
            "p50_stop_throughput_tps": median(tps),
            "cache_rate_prompt": cached / prompt if prompt else 0,
            "cached_tokens": int(cached),
            "prompt_tokens": int(prompt),
            "finish_reasons": "; ".join(f"{k}:{v}" for k, v in Counter(r.get("finish_reason") for r in items).most_common()),
            "providers": "; ".join(f"{k}:{v}" for k, v in Counter(r.get("provider_name") for r in items).most_common()),
        })
    return sorted(summary, key=lambda r: (r["model_group"], -r["effective_score"], -r["completion_rate"], r["p50_stop_latency_ms"]))


def write_summary_tsv(path, rows):
    fields = [
        "model_group", "requested_model", "endpoint", "calls", "outputs", "stop_completions",
        "strict_route_stop_completions", "route_matches", "length_count", "error_or_missing_count",
        "stop_avg_score", "strict_route_stop_avg_score", "raw_avg_score_all_rows",
        "completion_rate", "strict_route_completion_rate", "effective_score", "total_cost",
        "stop_score_per_cent", "effective_score_per_cent", "p50_stop_latency_ms",
        "avg_stop_latency_ms", "p50_stop_generation_ms", "p50_stop_throughput_tps",
        "cache_rate_prompt", "cached_tokens", "prompt_tokens", "finish_reasons", "providers",
    ]
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields, delimiter="\t", extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            out = dict(row)
            for key in [
                "stop_avg_score", "strict_route_stop_avg_score", "raw_avg_score_all_rows",
                "completion_rate", "strict_route_completion_rate", "effective_score",
                "total_cost", "stop_score_per_cent", "effective_score_per_cent",
                "p50_stop_latency_ms", "avg_stop_latency_ms", "p50_stop_generation_ms",
                "p50_stop_throughput_tps", "cache_rate_prompt",
            ]:
                out[key] = f"{float(out[key]):.6f}"
            writer.writerow(out)


def write_markdown(path, rows, total_cost, title="Provider-Controlled Rerun, Length-Aware", note_lines=None):
    groups = defaultdict(list)
    for row in rows:
        groups[row["model_group"]].append(row)

    lines = [
        f"# {title}",
        "",
        f"- Max tokens per call: `{MAX_TOKENS}`",
        f"- Measured cost: `${total_cost:.6f}`",
        "- Quality ranking uses only natural `stop` completions.",
        "- `length` is reported as incomplete and excluded from `stop_avg_score`.",
        "- `effective_score` is conservative: sum of stop-row scores divided by all attempted calls.",
    ]
    if note_lines:
        lines.extend(note_lines)
    lines.extend(["", "## Best Route By Model Group", ""])
    for group in sorted(groups):
        ranked = sorted(groups[group], key=lambda r: (-r["effective_score"], -r["completion_rate"], -r["stop_avg_score"], r["p50_stop_latency_ms"]))
        best = ranked[0]
        lines.append(
            f"- `{group}`: `{best['endpoint']}` effective={best['effective_score']:.3f}, "
            f"stop_avg={best['stop_avg_score']:.3f}, completion={best['completion_rate']:.0%}, "
            f"length={best['length_count']}, cost=${best['total_cost']:.6f}, "
            f"p50_stop_latency={best['p50_stop_latency_ms']:.0f}ms"
        )

    lines.extend(["", "## Overall Top Routes", ""])
    ranked_all = sorted(rows, key=lambda r: (-r["effective_score"], -r["completion_rate"], -r["stop_avg_score"], r["p50_stop_latency_ms"]))
    for row in ranked_all[:15]:
        lines.append(
            f"- `{row['model_group']}` / `{row['endpoint']}`: effective={row['effective_score']:.3f}, "
            f"stop_avg={row['stop_avg_score']:.3f}, completion={row['completion_rate']:.0%}, "
            f"length={row['length_count']}, route_matches={row['route_matches']}/{row['calls']}, "
            f"cost=${row['total_cost']:.6f}, p50_stop_latency={row['p50_stop_latency_ms']:.0f}ms"
        )

    lines.extend(["", "## Routes Still Hitting Length", ""])
    length_rows = [r for r in rows if r["length_count"]]
    if not length_rows:
        lines.append("- None.")
    else:
        for row in sorted(length_rows, key=lambda r: (-r["length_count"], r["model_group"], r["endpoint"])):
            lines.append(
                f"- `{row['model_group']}` / `{row['endpoint']}`: length={row['length_count']}/{row['calls']}, "
                f"finish={row['finish_reasons']}"
            )

    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--mode",
        choices=("length-only", "all"),
        default="length-only",
        help="Rerun all routes or only routes that had length finishes in provider-controlled-summary.tsv.",
    )
    parser.add_argument("--concurrency", type=int, default=1, help="Maximum concurrent benchmark jobs. Default 1 (serial, provider-respectful).")
    parser.add_argument(
        "--job-timeout-seconds", type=float, default=600.0,
        help="Give up waiting on a single job after this long and record it as a timeout error, "
             "rather than let one stuck call block the run indefinitely.",
    )
    return parser.parse_args()


def selected_routes(mode):
    if mode == "all":
        return provider_bench.ROUTES
    contaminated = length_contaminated_routes(BASE / "provider-controlled-summary.tsv")
    return [route for route in provider_bench.ROUTES if route in contaminated]


class RerunBenchmark(Benchmark):
    """Single-shot serial rerun of length-contaminated routes. There is no
    resume: load_existing is used only to hand main() the same row list the
    Runner fills, so the post-run merge (and its interrupt handling) sees the
    partial rows. write_outputs writes the primary rerun artifacts (no SQLite);
    main() does the optional merge with the original run afterward."""

    def __init__(self, client, routes, *, existing_rows, concurrency, job_timeout):
        self.client = client
        self.routes = routes
        self.existing_rows = existing_rows
        self.concurrency = concurrency
        self.job_timeout = job_timeout

    def load_existing(self):
        return self.existing_rows

    def build_jobs(self):
        return [(model_group, model, endpoint, task)
                for model_group, model, endpoint in self.routes for task in provider_bench.TASKS]

    def run_one(self, job):
        model_group, model, endpoint, task = job
        return provider_bench.call_route(self.client, model_group, model, endpoint, task, 1, MAX_TOKENS)

    def job_key(self, job):
        model_group, model, endpoint, task = job
        return (model_group, model, endpoint, task.task_id)

    def row_key(self, row):
        return provider_bench.row_key(row)

    def row_cost(self, row):
        return provider_bench.row_cost(row)

    def error_row(self, job, status_error):
        model_group, model, endpoint, task = job
        return {
            "model_group": model_group,
            "requested_model": model,
            "endpoint": endpoint,
            "task_id": task.task_id,
            "score": 0,
            "status_error": status_error,
            "rerun_max_tokens": MAX_TOKENS,
        }

    def stamp_row(self, row, job):
        row["rerun_max_tokens"] = MAX_TOKENS

    def on_progress(self, job, row, cost, running):
        model_group, model, endpoint, task = job
        print(
            f"{model_group}\t{endpoint}\t{task.task_id}\tprovider={row.get('provider_name')}\t"
            f"match={row.get('route_matched')}\tscore={float(row.get('score') or 0):.2f}\t"
            f"finish={row.get('finish_reason')}\tlat={row.get('latency_ms')}\tcost=${cost:.6f}\t"
            f"running=${running:.6f}\terr={row.get('status_error') or row.get('response_error') or row.get('metadata_error')}",
            flush=True,
        )

    def runner_config(self):
        return RunnerConfig(concurrency=self.concurrency, soft_stop_usd=SOFT_STOP_USD,
                            job_timeout_seconds=self.job_timeout)

    def write_outputs(self, rows, total_cost):
        raw_path = BASE / f"{OUT_PREFIX}-raw.jsonl"
        raw_tsv_path = BASE / f"{OUT_PREFIX}-raw.tsv"
        summary_path = BASE / f"{OUT_PREFIX}-summary.tsv"
        md_path = BASE / f"{OUT_PREFIX}-summary.md"
        write_jsonl(raw_path, rows)
        write_tsv(raw_tsv_path, rows)
        summary = aggregate(rows)
        write_summary_tsv(summary_path, summary)
        write_markdown(md_path, summary, total_cost, title="Provider-Controlled Length-Route Rerun")
        print(f"\nTotal length-aware rerun measured cost: ${total_cost:.6f}")
        print(f"Wrote {raw_path.name}, {raw_tsv_path.name}, {summary_path.name}, {md_path.name}")


def main():
    load_project_env()
    BASE.mkdir(parents=True, exist_ok=True)
    args = parse_args()
    client = make_client()

    routes = selected_routes(args.mode)
    print(f"Selected {len(routes)} routes in {args.mode} mode; {len(provider_bench.TASKS)} tasks each.", flush=True)

    shared_rows = []
    bench = RerunBenchmark(
        client, routes,
        existing_rows=shared_rows,
        concurrency=args.concurrency,
        job_timeout=args.job_timeout_seconds,
    )
    try:
        # RerunBenchmark.run() writes the primary artifacts in a finally, so a
        # soft stop or interrupt still flushes them; catching SystemExit /
        # KeyboardInterrupt here (AGENTS.md) lets the merge below still run on
        # the partial rows -- shared with the benchmark via existing_rows.
        bench.run()
    except (KeyboardInterrupt, SystemExit):
        print("\nStopped (soft stop or interrupt); writing partial rerun artifacts.", flush=True)
    rows = shared_rows
    total = sum(provider_bench.row_cost(row) for row in rows)

    if args.mode == "length-only" and rows:
        original_rows = read_jsonl(BASE / "provider-controlled-raw.jsonl")
        rerun_route_keys = {(r["model_group"], r["requested_model"], r["endpoint"]) for r in rows}
        merged = [
            r for r in original_rows
            if (r["model_group"], r["requested_model"], r["endpoint"]) not in rerun_route_keys
        ] + rows
        merged_cost = sum(float(r.get("cost") or r.get("total_cost_meta") or 0) for r in merged)
        merged_summary = aggregate(merged)
        merged_raw = BASE / "provider-controlled-merged-length-aware-raw.jsonl"
        merged_summary_path = BASE / "provider-controlled-merged-length-aware-summary.tsv"
        merged_md = BASE / "provider-controlled-merged-length-aware-summary.md"
        write_jsonl(merged_raw, merged)
        write_summary_tsv(merged_summary_path, merged_summary)
        write_markdown(
            merged_md,
            merged_summary,
            merged_cost,
            title="Provider-Controlled Merged Length-Aware Summary",
            note_lines=[
                f"- Rerun routes: `{len(rerun_route_keys)}`",
                f"- Additional measured rerun cost: `${total:.6f}`",
            ],
        )
        print(f"Wrote {merged_raw.name}, {merged_summary_path.name}, {merged_md.name}")


if __name__ == "__main__":
    main()
