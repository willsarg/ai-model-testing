#!/usr/bin/env python3
"""Flag rows where a SCORER crashed but the row still carries a numeric score --
the exact signature that let two silent scoring bugs (the AMPS_Hard key guard and
the missing `lxml` dependency) deflate whole LiveBench lanes undetected for weeks.

The invariant: a scorer eval_error must imply score IS NULL (the harness enforces
this at write time as of the tie-breaker fix). A row that violates it was scored
before the fix, or by a code path that still conflates "scorer failed" with "model
answered 0". Either way it is corrupt data masquerading as a real zero.

`metadata_error` is overloaded: it legitimately holds generation-metadata *fetch*
failures (`HTTP 4xx/5xx` from the eventually-consistent /generation endpoint), which
coexist with a perfectly valid score. Those are benign, so they are excluded here by
matching only NON-`HTTP` errors -- scorer crashes surface as Python exception reprs
(`ImportError:`, `RuntimeError:`, ...) or harness messages ("unsupported task ...").

Exit status is 1 when any suspect row is found, so this can gate an import in CI/pre-commit.
Read-only; never mutates the corpus.
"""
import argparse
import sqlite3
import sys

from ai_model_testing.config import DEFAULT_DB_PATH


def find_suspect_rows(con):
    """Rows with a scorer-crash error text but a non-NULL score."""
    return con.execute(
        """
        SELECT benchmark_lane, requested_model, count(*) AS n,
               min(substr(metadata_error, 1, 45)) AS sample_error
        FROM results
        WHERE score IS NOT NULL
          AND metadata_error IS NOT NULL
          AND metadata_error NOT LIKE 'HTTP %'
        GROUP BY benchmark_lane, requested_model, substr(metadata_error, 1, 45)
        ORDER BY n DESC
        """
    ).fetchall()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sqlite-db", default=str(DEFAULT_DB_PATH))
    args = parser.parse_args()

    con = sqlite3.connect(args.sqlite_db)
    con.row_factory = sqlite3.Row
    suspects = find_suspect_rows(con)
    con.close()

    if not suspects:
        print("corpus health OK: no scorer-crash rows carrying a numeric score.")
        return 0

    total = sum(r["n"] for r in suspects)
    print(f"CORRUPT: {total} row(s) have a scorer eval-error but a numeric score "
          f"(should be NULL). These deflate avg(score):\n")
    print(f"{'lane':28}{'model':34}{'rows':>6}  error")
    for r in suspects:
        print(f"{r['benchmark_lane']:28}{r['requested_model']:34}{r['n']:>6}  {r['sample_error']}")
    print("\nFix: install the missing scorer dependency (or repair the scorer), then "
          "re-score the affected rows from their stored answers and set score per the "
          "adjudicated result (NULL if it cannot be scored).")
    return 1


if __name__ == "__main__":
    sys.exit(main())
