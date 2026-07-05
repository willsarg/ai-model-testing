#!/usr/bin/env python3
import argparse
from pathlib import Path

from openrouter_testing import benchmark_db
from openrouter_testing.config import ARTIFACTS_DIR


def find_raw_files(paths):
    files = []
    for value in paths:
        path = Path(value).expanduser().resolve()
        if path.is_file():
            if path.name.endswith("raw.jsonl") or path.name == "raw-results.jsonl":
                files.append(path)
            continue
        files.extend(sorted(path.glob("*raw.jsonl")))
        raw_results = path / "raw-results.jsonl"
        if raw_results.exists():
            files.append(raw_results)
    return sorted(dict.fromkeys(files))


def print_counts(con):
    tables = [
        "experiments",
        "runs",
        "route_configs",
        "tasks",
        "raw_rows",
        "results",
        "model_calls",
        "endpoint_snapshots",
        "imports",
    ]
    print("\nDatabase counts:")
    for table in tables:
        count = con.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0]
        print(f"  {table}: {count}")
    print("\nCanonical results by lane:")
    for row in con.execute(
        """
        SELECT benchmark_lane, COUNT(*) AS count, ROUND(SUM(COALESCE(total_cost, 0)), 6) AS cost
        FROM results
        WHERE is_canonical = 1
        GROUP BY benchmark_lane
        ORDER BY benchmark_lane
        """
    ):
        print(f"  {row['benchmark_lane']}: {row['count']} rows, ${row['cost']:.6f}")


def main():
    parser = argparse.ArgumentParser(description="Import OpenRouter benchmark raw JSONL artifacts into SQLite.")
    parser.add_argument(
        "--db",
        default=str(benchmark_db.DEFAULT_DB_PATH),
        help=f"SQLite database path. Default: {benchmark_db.DEFAULT_DB_PATH}",
    )
    parser.add_argument(
        "paths",
        nargs="*",
        default=[str(ARTIFACTS_DIR / "2026-07-05")],
        help="Files or directories to scan for *raw.jsonl artifacts.",
    )
    parser.add_argument("--force", action="store_true", help="Re-import changed files. Existing unchanged files are skipped.")
    args = parser.parse_args()

    files = find_raw_files(args.paths)
    con = benchmark_db.connect(args.db)
    benchmark_db.init_db(con)
    print(f"Database: {Path(args.db).expanduser().resolve()}")
    print(f"Raw JSONL files found: {len(files)}")
    total_rows = 0
    total_results = 0
    skipped = 0
    for path in files:
        result = benchmark_db.import_jsonl_file(con, path, force=args.force)
        if result["skipped"]:
            skipped += 1
            print(f"SKIP {path.name}")
            continue
        total_rows += int(result["rows"])
        total_results += int(result["results"])
        print(f"IMPORT {path.name}: rows={result['rows']} results={result['results']}")
    print(f"\nImported rows this run: {total_rows}")
    print(f"Imported results this run: {total_results}")
    print(f"Skipped unchanged files: {skipped}")
    print_counts(con)


if __name__ == "__main__":
    main()
