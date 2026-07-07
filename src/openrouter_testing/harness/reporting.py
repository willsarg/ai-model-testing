"""Shared JSONL row I/O for the benchmark harnesses.

Every harness had its own byte-identical ``write_jsonl`` and a near-identical
``read_jsonl``; those live here now so there is exactly one definition. The
read is the superset of the variants that existed: it guards a missing file
(returns ``[]`` rather than raising, which the resuming harnesses relied on)
and decodes leniently (``errors="replace"``), both strictly safer than the
stricter copies for every caller.
"""

from __future__ import annotations

import csv
import json
import os
import warnings
from pathlib import Path

# Long free-text columns pushed to the end of a TSV so the leading columns stay
# scannable. The union of every harness's trailing set; each harness only has a
# subset present, and absent names are filtered out, so one default reproduces
# every harness's column order.
DEFAULT_TRAILING_COLUMNS = ("output_text", "report", "model_outputs", "observations")


class MalformedJsonlWarning(UserWarning):
    """A JSONL line could not be parsed and was skipped (see ``read_jsonl``)."""


def write_jsonl(path, rows):
    """Write ``rows`` as one JSON object per line (sorted keys, UTF-8), ATOMICALLY.

    The final ``write_outputs`` rewrite targets the same file that rows were
    streamed into during the run, so a naive truncate-in-place would, if the
    process were killed mid-rewrite, leave the source-of-truth file corrupted
    (old appends gone, new file partial). Writing a sibling ``.tmp`` and
    ``os.replace``-ing it means the destination is only ever the fully-old or
    fully-new file -- never a torn hybrid. ``os.replace`` is atomic on the same
    filesystem, which the sibling temp guarantees.
    """
    path = Path(path)
    tmp = path.with_name(path.name + ".tmp")
    with tmp.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
    os.replace(tmp, path)


def append_jsonl(path, row):
    """Append one row to a JSONL file (sorted keys, UTF-8). The per-row streaming
    primitive: a harness calls this as each result completes, so an interrupted
    run keeps everything already collected. The write-side counterpart to
    ``write_jsonl``; every streaming harness had a byte-identical copy."""
    with Path(path).open("a", encoding="utf-8") as f:
        f.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")


def write_tsv(path, rows, trailing_columns=DEFAULT_TRAILING_COLUMNS):
    """Write ``rows`` as a TSV, with long free-text columns moved to the end.

    Columns are the UNION of every row's keys (not just ``rows[0]``): an error
    row has fewer keys than a success row, so keying off the first row alone
    silently dropped columns whenever an error sorted first -- a latent bug in
    most of the per-harness copies this replaces. ``trailing_columns`` present in
    the data are appended last in the given order; absent ones are ignored, so
    the shared default reproduces each harness's original column order."""
    if not rows:
        return
    keys = []
    for row in rows:
        for key in row:
            if key not in keys:
                keys.append(key)
    trailing = [key for key in trailing_columns if key in keys]
    fields = [key for key in keys if key not in trailing] + trailing
    with Path(path).open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields, delimiter="\t", extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def read_jsonl(path):
    """Read a JSONL file into a list of dicts. Missing file -> ``[]``; blank
    lines are skipped; invalid bytes are replaced rather than raising.

    A single malformed line is skipped (with a warning) rather than raising, so
    a run killed mid-append -- which can leave a partial trailing line -- can
    still be resumed from every intact row before it. Without this, one torn
    line would defeat the whole resume path, which is exactly the crash-recovery
    guarantee the streaming write is there to provide.
    """
    path = Path(path)
    if not path.exists():
        return []
    rows = []
    with path.open(encoding="utf-8", errors="replace") as f:
        for lineno, line in enumerate(f, 1):
            if not line.strip():
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError as exc:
                warnings.warn(
                    f"skipping malformed JSONL line {lineno} in {path.name}: {exc}",
                    MalformedJsonlWarning,
                    stacklevel=2,
                )
    return rows


def import_sqlite(db_path, paths):
    """Force-reimport each raw JSONL in ``paths`` into the SQLite corpus.

    ``db_path`` falsy -> no-op (the harnesses accept an empty --sqlite-db to skip
    persistence). Every harness had its own copy of this; single-file callers now
    pass a one-element list. benchmark_db is imported lazily so importing this
    module never pulls in the DB layer.
    """
    if not db_path:
        return
    from openrouter_testing import benchmark_db

    con = benchmark_db.connect(db_path)
    benchmark_db.init_db(con)
    for path in paths:
        result = benchmark_db.import_jsonl_file(con, path, force=True)
        print(f"SQLite import: {result['results']} results from {Path(path).name} -> {db_path}")
    con.close()
