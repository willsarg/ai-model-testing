"""Shared JSONL row I/O for the benchmark harnesses.

Every harness had its own byte-identical ``write_jsonl`` and a near-identical
``read_jsonl``; those live here now so there is exactly one definition. The
read is the superset of the variants that existed: it guards a missing file
(returns ``[]`` rather than raising, which the resuming harnesses relied on)
and decodes leniently (``errors="replace"``), both strictly safer than the
stricter copies for every caller.
"""

from __future__ import annotations

import json
from pathlib import Path


def write_jsonl(path, rows):
    """Write ``rows`` as one JSON object per line (sorted keys, UTF-8)."""
    with Path(path).open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")


def read_jsonl(path):
    """Read a JSONL file into a list of dicts. Missing file -> ``[]``; blank
    lines are skipped; invalid bytes are replaced rather than raising."""
    path = Path(path)
    if not path.exists():
        return []
    rows = []
    with path.open(encoding="utf-8", errors="replace") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    return rows
