"""Tests for the importer's live streaming path -- import_stream_row (what the
harnesses use to land each completed row in SQLite before the run finishes, so a
kill can't lose data) and delete_source_path. Offline: SQLite only."""

from openrouter_testing import benchmark_db
from openrouter_testing.db import importer


def _db(tmp_path):
    con = benchmark_db.connect(str(tmp_path / "stream.sqlite"))
    benchmark_db.init_db(con)
    return con


def _row(task_id, score=1.0):
    return {
        "model_group": "g", "requested_model": "m", "endpoint": "novita/fp8",
        "task_id": task_id, "category": "recon", "score": score,
        "benchmark_lane": "juice-shop-security", "total_cost": 0.001,
    }


def _count(con, table):
    return con.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0]


def test_import_stream_row_persists_one_result(tmp_path):
    con = _db(tmp_path)
    src = tmp_path / "juice-shop-security-stream-raw.jsonl"
    rid = importer.import_stream_row(con, source_path=src, source_line=1, row=_row("t1"))
    assert isinstance(rid, int)
    assert _count(con, "results") == 1
    assert _count(con, "imports") == 1
    assert con.execute("SELECT benchmark_lane FROM results").fetchone()[0] == "juice-shop-security"


def test_import_stream_row_accumulates_across_appends(tmp_path):
    con = _db(tmp_path)
    src = tmp_path / "juice-shop-security-stream-raw.jsonl"
    importer.import_stream_row(con, source_path=src, source_line=1, row=_row("t1"))
    importer.import_stream_row(con, source_path=src, source_line=2, row=_row("t2"))
    assert _count(con, "results") == 2
    # a single import bookkeeping row for the source, rows_imported tracking the max line
    assert _count(con, "imports") == 1
    assert con.execute("SELECT rows_imported FROM imports").fetchone()[0] == 2


def test_delete_source_path_removes_everything_for_that_source(tmp_path):
    con = _db(tmp_path)
    src = tmp_path / "juice-shop-security-stream-raw.jsonl"
    importer.import_stream_row(con, source_path=src, source_line=1, row=_row("t1"))
    importer.import_stream_row(con, source_path=src, source_line=2, row=_row("t2"))

    importer.delete_source_path(con, src)

    for table in ("results", "raw_rows", "runs", "imports"):
        assert _count(con, table) == 0, f"{table} not cleared"
