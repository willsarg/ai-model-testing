"""Filename/row -> lane, experiment, harness, canonical classification."""

from __future__ import annotations

import hashlib
import json
import sqlite3
import warnings
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

from openrouter_testing.db.schema import KNOWN_ARTIFACT_PREFIXES, _warn_unclassified  # noqa: F401


def infer_experiment_name(path: Path, row: dict[str, Any] | None = None) -> str:
    name = path.name
    if name.startswith("juice-shop-security"):
        return "juice-shop-security"
    if name.startswith("noncyber-model-matrix"):
        return "noncyber-model-matrix"
    if name.startswith("noncyber-security-top10"):
        return "noncyber-security-top10"
    if name.startswith("provider-controlled"):
        return "provider-controlled"
    if name.startswith("livebench"):
        return "livebench"
    if name == "raw-results.jsonl":
        return "initial-openrouter-benchmark"
    lane = (row or {}).get("benchmark_lane")
    if lane:
        return str(lane)
    _warn_unclassified("experiment name", path)
    return path.stem.replace("-raw", "")


def infer_benchmark_lane(path: Path, row: dict[str, Any]) -> str:
    name = path.name
    if name.startswith("noncyber-security-top10-corrected"):
        return "noncyber-security-top10"
    if name.startswith("noncyber-security-top10-retry"):
        return "noncyber-security-top10-retry"
    if name.startswith("noncyber-security-top10"):
        return "noncyber-security-top10"
    if name.startswith("noncyber-model-matrix"):
        return str(row.get("benchmark_lane") or "noncyber-model-matrix")
    if name.startswith("juice-"):
        # every juice-* out-prefix is a juice_shop_security_benchmark run
        return "juice-shop-security"
    if name.startswith("provider-controlled"):
        return "provider-controlled"
    if name.startswith("livebench"):
        # per-row lane (livebench-reasoning, livebench-math, ...) stamped by the harness
        return str(row.get("benchmark_lane") or "livebench")
    if row.get("benchmark_lane"):
        return str(row["benchmark_lane"])
    _warn_unclassified("benchmark lane", path)
    return path.stem.replace("-raw", "")


def infer_harness_name(path: Path) -> str:
    name = path.name
    if name.startswith("juice-"):
        return "juice_shop_security_benchmark.py"
    if name.startswith("provider-controlled"):
        return "provider_controlled_benchmark.py"
    if name.startswith("noncyber-model-matrix"):
        return "noncyber_security_top10_benchmark.py"
    if name.startswith("noncyber-security-top10"):
        return "noncyber_security_top10_benchmark.py"
    if name.startswith("livebench"):
        return "livebench_benchmark.py"
    return "unknown"


def infer_is_canonical(path: Path) -> int:
    name = path.name
    if name.startswith("frontier-full-suite") and "-smoke-" not in name:
        return 1
    if name.startswith("deepseek-flash-param-sweep") and "-smoke-" not in name:
        return 1
    if "corrected-raw" in name or "merged-length-aware-raw" in name:
        return 1
    if name == "juice-shop-security-relevant-20260705-raw.jsonl":
        return 1
    if name == "raw-results.jsonl":
        return 1
    return 0

