"""Offline unit tests for check_corpus_health.py's suspect-row detector. No
network, no real DB -- an in-memory SQLite is populated per test."""

from __future__ import annotations

import importlib.util
import sqlite3
from pathlib import Path

import pytest

_REPO = Path(__file__).resolve().parents[1]
MODULE_PATH = _REPO / "tools" / "check_corpus_health.py"


@pytest.fixture()
def mod():
    spec = importlib.util.spec_from_file_location("check_corpus_health", MODULE_PATH)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


@pytest.fixture()
def con():
    c = sqlite3.connect(":memory:")
    c.row_factory = sqlite3.Row
    c.execute("CREATE TABLE results (benchmark_lane TEXT, requested_model TEXT, score REAL, metadata_error TEXT)")
    return c


def _add(con, lane, model, score, err):
    con.execute("INSERT INTO results VALUES (?,?,?,?)", (lane, model, score, err))


def test_flags_scorer_crash_with_numeric_score(con, mod):
    # the exact signatures both real bugs left: a scorer exception + a numeric 0
    _add(con, "livebench-math", "m1", 0.0, "RuntimeError: OPENAI_API_KEY not set")
    _add(con, "livebench-data_analysis", "m2", 0.0, "ImportError: `Import lxml` failed.")
    suspects = mod.find_suspect_rows(con)
    assert sum(r["n"] for r in suspects) == 2


def test_ignores_benign_generation_metadata_http_error(con, mod):
    # metadata_error legitimately holds /generation fetch failures alongside a real score
    _add(con, "livebench-math", "m1", 1.0, "HTTP 404")
    assert mod.find_suspect_rows(con) == []


def test_ignores_fixed_rows_scored_null(con, mod):
    # after the harness fix a scorer crash records score=NULL -- not a violation
    _add(con, "livebench-math", "m1", None, "RuntimeError: OPENAI_API_KEY not set")
    assert mod.find_suspect_rows(con) == []


def test_ignores_clean_rows(con, mod):
    _add(con, "livebench-math", "m1", 1.0, None)
    _add(con, "livebench-math", "m1", 0.0, None)
    assert mod.find_suspect_rows(con) == []
