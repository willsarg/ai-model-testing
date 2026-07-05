#!/usr/bin/env python3
import importlib.util
import json
import os
import sys
from pathlib import Path

from openrouter_testing.config import ARTIFACTS_DIR, load_project_env

SCRIPT_DIR = Path(__file__).resolve().parent
BASE = ARTIFACTS_DIR / "2026-07-05"
spec = importlib.util.spec_from_file_location("bench", SCRIPT_DIR / "openrouter_benchmark.py")
bench = importlib.util.module_from_spec(spec)
spec.loader.exec_module(bench)


def main():
    load_project_env()
    BASE.mkdir(parents=True, exist_ok=True)
    key = os.environ.get("OPENROUTER_API_KEY")
    if not key:
        raise SystemExit("OPENROUTER_API_KEY is not set")

    rows = []
    total_cost = 0.0
    soft_stop = 4.0

    for task in bench.TASKS:
        adjusted = bench.Task(
            task.task_id,
            task.category,
            task.prompt,
            min(1200, max(256, task.max_output_tokens * 4)),
            task.checks,
        )
        for profile, model in bench.MODELS:
            if total_cost >= soft_stop:
                raise SystemExit(f"Soft stop reached: ${total_cost:.4f}")
            row = bench.call_model(key, profile, model, adjusted, 1, cache_header=False)
            rows.append(row)
            total_cost += row["cost"]
            print(
                f"{profile}\t{task.task_id}\tscore={row['score']:.2f}\tstatus={row['status']}\t"
                f"out={row['output_tokens']}\tcost=${row['cost']:.6f}\telapsed={row['elapsed_sec']:.2f}s",
                flush=True,
            )

    raw_path = BASE / "raw-results-deep.jsonl"
    bench.write_jsonl(raw_path, rows)
    summary = bench.aggregate(rows)
    bench.write_tsv(
        BASE / "summary-deep.tsv",
        summary,
        [
            "profile",
            "calls",
            "failures",
            "total_cost",
            "avg_score",
            "score_per_cent",
            "avg_latency_sec",
            "p50_latency_sec",
            "avg_output_tokens_per_sec",
            "total_input_tokens",
            "total_output_tokens",
        ],
    )
    cache_rows = []
    endpoint_rows = []
    if (BASE / "endpoint-cache-pricing.tsv").exists():
        # Keep deep report focused; endpoint pricing is already in the first report.
        endpoint_rows = []
    bench.write_report(BASE / "recommendation-deep.md", summary, cache_rows, endpoint_rows, total_cost, 5.0)
    print(f"\nWrote {raw_path}")
    print(f"Total measured cost: ${total_cost:.6f}")


if __name__ == "__main__":
    main()
