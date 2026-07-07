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


import json as _json  # noqa: E402


def test_stream_row_generation_id_and_model_outputs_make_model_calls(tmp_path):
    con = _db(tmp_path)
    src = tmp_path / "juice-shop-security-mc-raw.jsonl"
    importer.import_stream_row(con, source_path=src, source_line=1,
                              row={**_row("t1"), "generation_id": "gen-1",
                                   "provider_name": "Novita", "prompt_tokens": 5,
                                   "completion_tokens": 7, "latency_ms": 100})
    importer.import_stream_row(con, source_path=src, source_line=2,
                              row={**_row("t2"),
                                   "model_outputs": _json.dumps([{"turn": 1, "finish_reason": "stop"}])})
    assert _count(con, "model_calls") == 2


def test_import_jsonl_file_reimport_and_force_replace(tmp_path):
    con = _db(tmp_path)
    src = tmp_path / "juice-shop-security-file-raw.jsonl"
    src.write_text("\n".join(_json.dumps(_row(f"t{i}")) for i in range(2)) + "\n")
    importer.import_jsonl_file(con, src)
    assert _count(con, "results") == 2
    assert importer.import_jsonl_file(con, src)["skipped"]        # sha match -> skip
    importer.import_jsonl_file(con, src, force=True)              # delete-then-reinsert branch
    assert _count(con, "results") == 2                           # replaced, not doubled


def test_import_files_wraps_import_jsonl_file(tmp_path):
    con = _db(tmp_path)
    src = tmp_path / "juice-shop-security-files-raw.jsonl"
    src.write_text(_json.dumps(_row("t1")) + "\n")
    results = importer.import_files(con, [src])
    assert len(results) == 1 and _count(con, "results") == 1


def test_stream_row_route_normalization_and_tps_branches(tmp_path):
    con = _db(tmp_path)
    src = tmp_path / "juice-shop-security-rich-raw.jsonl"
    importer.import_stream_row(con, source_path=src, source_line=1, row={
        **_row("t1"), "request_params": {"reasoning": "high", "response_format": "json_object"},
        "p50_client_tps": 42.0, "generation_id": "g1"})                     # explicit tps + non-dict normalization
    importer.import_stream_row(con, source_path=src, source_line=2, row={
        **_row("t2"), "native_tokens_completion": 100, "generation_time_ms": 2000,
        "generation_id": "g2"})                                             # tps via generation_time
    importer.import_stream_row(con, source_path=src, source_line=3, row={
        **_row("t3"), "native_tokens_completion": 100, "client_elapsed_sec": 4.0,
        "generation_id": "g3"})                                             # tps via elapsed
    assert _count(con, "results") == 3


def test_stream_row_malformed_and_nondict_model_outputs(tmp_path):
    con = _db(tmp_path)
    src = tmp_path / "juice-shop-security-bad-raw.jsonl"
    importer.import_stream_row(con, source_path=src, source_line=1,
                              row={**_row("t1"), "model_outputs": "{not json"})
    importer.import_stream_row(con, source_path=src, source_line=2,
                              row={**_row("t2"), "model_outputs": _json.dumps([1, "x", {"turn": 1}])})
    assert _count(con, "results") == 2


def test_stream_same_line_twice_returns_existing_result(tmp_path):
    con = _db(tmp_path)
    src = tmp_path / "juice-shop-security-dup-raw.jsonl"
    importer.import_stream_row(con, source_path=src, source_line=1, row=_row("t1"))
    importer.import_stream_row(con, source_path=src, source_line=1, row=_row("t1"))
    assert _count(con, "results") == 1


def test_route_and_task_guards_and_blank_line(tmp_path):
    con = _db(tmp_path)
    # a row with no model -> route_config None (line 78); no task_id -> task None (161)
    src = tmp_path / "juice-shop-security-guard-raw.jsonl"
    importer.import_stream_row(con, source_path=src, source_line=1,
                              row={"benchmark_lane": "juice-shop-security", "score": 1.0})
    assert _count(con, "results") == 1
    # import_jsonl_file skips blank lines (line 450)
    f = tmp_path / "juice-shop-security-blank-raw.jsonl"
    f.write_text(_json.dumps(_row("t1")) + "\n\n" + _json.dumps(_row("t2")) + "\n")
    importer.import_jsonl_file(con, f)
    assert _count(con, "results") == 3
