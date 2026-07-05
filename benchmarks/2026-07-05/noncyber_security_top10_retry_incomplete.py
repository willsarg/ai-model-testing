#!/usr/bin/env python3
import csv
import importlib.util
import json
import os
import time
import argparse
import sys
from pathlib import Path

from openrouter_testing.config import ARTIFACTS_DIR, DEFAULT_DB_PATH, load_project_env
from openrouter_testing.openrouter_client import make_client

SCRIPT_DIR = Path(__file__).resolve().parent
BASE = ARTIFACTS_DIR / "2026-07-05"
spec = importlib.util.spec_from_file_location(
    "noncyber_top10",
    SCRIPT_DIR / "noncyber_security_top10_benchmark.py",
)
noncyber_top10 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(noncyber_top10)

provider_bench = noncyber_top10.provider_bench
TASK_BY_ID = {task.task_id: task for task in noncyber_top10.TASKS}
OUT_PREFIX = "noncyber-security-top10-corrected"
FIRST_PASS = BASE / "noncyber-security-top10-raw.jsonl"
RETRY_RAW = BASE / "noncyber-security-top10-retry-raw.jsonl"
MAX_TOKENS = 4096
MAX_RETRIES = 3
RETRY_BACKOFF_SEC = 12
SOFT_STOP_USD = 5.0


def read_jsonl(path):
    rows = []
    with path.open(encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def is_complete(row):
    return (
        not row.get("status_error")
        and row.get("output_text")
        and row.get("finish_reason") == "stop"
    )


def should_retry(row):
    return not is_complete(row)


def row_key(row):
    return (
        row["model_group"],
        row["requested_model"],
        row["endpoint"],
        row["task_id"],
    )


def load_retry_rows():
    if not RETRY_RAW.exists():
        return []
    return read_jsonl(RETRY_RAW)


def append_jsonl(path, row):
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")


def call_with_retries(client, original):
    task = TASK_BY_ID[original["task_id"]]
    last = None
    for attempt in range(1, MAX_RETRIES + 1):
        row = provider_bench.call_route(
            client,
            original["model_group"],
            original["requested_model"],
            original["endpoint"],
            task,
            attempt,
            MAX_TOKENS,
        )
        row["benchmark_lane"] = "noncyber-security-top10-retry"
        row["retry_for_generation_id"] = original.get("generation_id")
        row["retry_max_tokens"] = MAX_TOKENS
        row["retry_attempt"] = attempt
        last = row
        append_jsonl(RETRY_RAW, row)
        if is_complete(row):
            return row
        if attempt < MAX_RETRIES:
            time.sleep(RETRY_BACKOFF_SEC * attempt)
    return last


def select_rows(first_pass, retry_rows):
    best_retry = {}
    for row in retry_rows:
        key = row_key(row)
        previous = best_retry.get(key)
        if previous is None:
            best_retry[key] = row
            continue
        if is_complete(row) and not is_complete(previous):
            best_retry[key] = row
        elif is_complete(row) == is_complete(previous):
            prev_score = float(previous.get("score") or 0)
            row_score = float(row.get("score") or 0)
            if row_score > prev_score:
                best_retry[key] = row

    selected = []
    for row in first_pass:
        retry = best_retry.get(row_key(row))
        if retry and (is_complete(retry) or not is_complete(row)):
            selected.append(retry)
        else:
            selected.append(row)
    return selected


def write_tsv(path, rows):
    if not rows:
        return
    fields = [key for key in rows[0].keys() if key != "output_text"] + ["output_text"]
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields, delimiter="\t", extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def import_sqlite(db_path, paths):
    if not db_path:
        return
    from openrouter_testing import benchmark_db

    con = benchmark_db.connect(db_path)
    benchmark_db.init_db(con)
    for path in paths:
        if path.exists():
            result = benchmark_db.import_jsonl_file(con, path, force=True)
            print(f"SQLite import: {result['results']} results from {path.name} -> {db_path}")
    con.close()


def main():
    load_project_env()
    BASE.mkdir(parents=True, exist_ok=True)
    parser = argparse.ArgumentParser()
    parser.add_argument("--sqlite-db", default=str(DEFAULT_DB_PATH), help="SQLite benchmark corpus path.")
    args = parser.parse_args()
    client = make_client()
    if not FIRST_PASS.exists():
        raise SystemExit(f"Missing first-pass file: {FIRST_PASS}")

    first_pass = read_jsonl(FIRST_PASS)
    retry_rows = load_retry_rows()
    completed_retry_keys = {row_key(row) for row in retry_rows if is_complete(row)}
    attempted_retry_keys = {row_key(row) for row in retry_rows}

    to_retry = [
        row for row in first_pass
        if should_retry(row)
        and row_key(row) not in completed_retry_keys
        and row_key(row) not in attempted_retry_keys
    ]
    print(f"First-pass rows: {len(first_pass)}")
    print(f"Existing retry rows: {len(retry_rows)}")
    print(f"Incomplete route/task rows needing retry: {len(to_retry)}")

    retry_spend = 0.0
    for row in to_retry:
        if retry_spend >= SOFT_STOP_USD:
            print(f"Soft stop reached: ${retry_spend:.4f}; stopping retries and finalizing.", flush=True)
            break
        key = row_key(row)
        if key in attempted_retry_keys and is_complete(row):
            continue
        result = call_with_retries(client, row)
        retry_rows.append(result)
        attempted_retry_keys.add(key)
        cost = float(result.get("cost") or result.get("total_cost_meta") or 0)
        retry_spend += cost
        print(
            f"{result['model_group']}\t{result['endpoint']}\t{result['task_id']}\t"
            f"score={float(result.get('score') or 0):.2f}\tfinish={result.get('finish_reason')}\t"
            f"err={result.get('status_error') or result.get('response_error') or result.get('metadata_error')}\t"
            f"cost=${cost:.6f}",
            flush=True,
        )

    retry_rows = load_retry_rows()
    selected = select_rows(first_pass, retry_rows)
    first_pass_cost = sum(float(row.get("cost") or row.get("total_cost_meta") or 0) for row in first_pass)
    retry_cost = sum(float(row.get("cost") or row.get("total_cost_meta") or 0) for row in retry_rows)
    total_cost = sum(float(row.get("cost") or row.get("total_cost_meta") or 0) for row in selected)
    summary = noncyber_top10.aggregate(selected)

    raw_path = BASE / f"{OUT_PREFIX}-raw.jsonl"
    raw_tsv_path = BASE / f"{OUT_PREFIX}-raw.tsv"
    summary_path = BASE / f"{OUT_PREFIX}-summary.tsv"
    md_path = BASE / f"{OUT_PREFIX}-summary.md"
    noncyber_top10.write_jsonl(raw_path, selected)
    write_tsv(raw_tsv_path, selected)
    noncyber_top10.write_summary_tsv(summary_path, summary)
    noncyber_top10.write_markdown(md_path, summary, total_cost)
    md = md_path.read_text(encoding="utf-8")
    md = md.replace(
        "- Max tokens per call: `1800`",
        "- Max tokens per call: first pass `1800`; incomplete-row retries `4096`",
    )
    md = md.replace(
        f"- Measured model cost: `${total_cost:.6f}`",
        f"- Corrected selected-row cost: `${total_cost:.6f}`\n"
        f"- Actual observed spend: `${first_pass_cost + retry_cost:.6f}` "
        f"(`${first_pass_cost:.6f}` first pass + `${retry_cost:.6f}` retry rows)",
    )
    md = md.replace(
        "- Cybersecurity-specific Juice Shop tasks are excluded from this run.",
        "- Cybersecurity-specific Juice Shop tasks are excluded from this run.\n"
        "- Summary uses one selected row per route/task, preferring clean retry rows for first-pass `length`/HTTP failures.",
    )
    md_path.write_text(md, encoding="utf-8")
    import_sqlite(args.sqlite_db, [RETRY_RAW, raw_path])
    print(f"Wrote {raw_path.name}, {raw_tsv_path.name}, {summary_path.name}, {md_path.name}")
    print(f"Selected-row measured cost: ${total_cost:.6f}")


if __name__ == "__main__":
    main()
