"""Pins the shared JSONL I/O in the package and that harnesses re-export it.

reporting.write_jsonl / read_jsonl are the single home for row I/O. If a harness
re-adds a local copy, the identity check fails -- catching the drift the
relocation prevents (same pattern as test_scoring_module / test_catalog_module).
"""

import importlib.util
from pathlib import Path

import pytest

from openrouter_testing.harness import reporting

BM = Path("/Users/will/Documents/Github/local/openrouter_testing/benchmarks/2026-07-05")


def _load(name):
    spec = importlib.util.spec_from_file_location(f"{name}_reporting_test", BM / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_write_then_read_roundtrips(tmp_path):
    rows = [{"b": 2, "a": 1}, {"task_id": "x", "score": 1.0}]
    path = tmp_path / "out.jsonl"
    reporting.write_jsonl(path, rows)
    # sorted keys on disk, values preserved
    assert path.read_text().splitlines()[0] == '{"a": 1, "b": 2}'
    assert reporting.read_jsonl(path) == rows


def test_read_missing_file_returns_empty(tmp_path):
    assert reporting.read_jsonl(tmp_path / "nope.jsonl") == []


def test_read_skips_blank_lines(tmp_path):
    path = tmp_path / "gaps.jsonl"
    path.write_text('{"a": 1}\n\n  \n{"a": 2}\n')
    assert reporting.read_jsonl(path) == [{"a": 1}, {"a": 2}]


def test_write_is_atomic_no_tmp_left_behind(tmp_path):
    # write_jsonl must land the file via a temp + os.replace, leaving no .tmp
    path = tmp_path / "atomic.jsonl"
    reporting.write_jsonl(path, [{"a": 1}])
    assert path.exists()
    assert not (tmp_path / "atomic.jsonl.tmp").exists()
    # rewriting in place (the write_outputs pattern) still yields a clean file
    reporting.write_jsonl(path, [{"a": 2}, {"a": 3}])
    assert reporting.read_jsonl(path) == [{"a": 2}, {"a": 3}]
    assert not (tmp_path / "atomic.jsonl.tmp").exists()


def test_read_tolerates_torn_trailing_line(tmp_path):
    # a kill mid-append can leave a partial final line; resume must still read
    # every intact row before it rather than crashing on JSONDecodeError
    path = tmp_path / "torn.jsonl"
    path.write_text('{"a": 1}\n{"a": 2}\n{"a": 3, "partial"')  # torn last line
    with pytest.warns(reporting.MalformedJsonlWarning):
        rows = reporting.read_jsonl(path)
    assert rows == [{"a": 1}, {"a": 2}]


def test_read_tolerates_malformed_interior_line(tmp_path):
    path = tmp_path / "mid.jsonl"
    path.write_text('{"a": 1}\nnot json at all\n{"a": 3}\n')
    with pytest.warns(reporting.MalformedJsonlWarning):
        rows = reporting.read_jsonl(path)
    assert rows == [{"a": 1}, {"a": 3}]


@pytest.mark.parametrize("name", [
    "noncyber_security_top10_benchmark",
    "deepseek_flash_parameter_sweep",
    "provider_controlled_benchmark",
    "provider_controlled_rerun_no_length",
    "frontier_full_suite_benchmark",
    "juice_shop_security_benchmark",
])
def test_harness_reexports_write_jsonl(name):
    module = _load(name)
    assert module.write_jsonl is reporting.write_jsonl


@pytest.mark.parametrize("name", [
    "noncyber_security_top10_benchmark",
    "deepseek_flash_parameter_sweep",
    "provider_controlled_rerun_no_length",
])
def test_harness_reexports_read_jsonl(name):
    module = _load(name)
    assert module.read_jsonl is reporting.read_jsonl


@pytest.mark.parametrize("name", [
    "noncyber_security_top10_benchmark",
    "deepseek_flash_parameter_sweep",
    "frontier_full_suite_benchmark",
    "juice_shop_security_benchmark",
    "provider_controlled_benchmark",
])
def test_harness_reexports_import_sqlite(name):
    module = _load(name)
    assert module.import_sqlite is reporting.import_sqlite


def test_import_sqlite_empty_db_is_noop(tmp_path):
    # falsy db_path -> no persistence, no crash (harnesses accept empty --sqlite-db)
    raw = tmp_path / "noncyber-security-top10-raw.jsonl"
    reporting.write_jsonl(raw, [{"a": 1}])
    reporting.import_sqlite("", [raw])  # must not raise or create anything


def test_import_sqlite_imports_rows(tmp_path):
    import sqlite3
    raw = tmp_path / "noncyber-security-top10-raw.jsonl"
    reporting.write_jsonl(raw, [{"model_group": "g", "requested_model": "m", "endpoint": "e",
                                 "task_id": "t", "benchmark_lane": "noncyber-security-top10",
                                 "score": 1.0, "output_text": "x", "finish_reason": "stop", "cost": 0.001}])
    db = tmp_path / "corpus.sqlite"
    reporting.import_sqlite(str(db), [raw])
    assert db.exists()
    assert sqlite3.connect(db).execute("select count(*) from results").fetchone()[0] == 1


# --- shared append_jsonl + write_tsv (consolidated from per-harness copies) ----

def test_append_jsonl_streams_and_roundtrips(tmp_path):
    path = tmp_path / "stream.jsonl"
    reporting.append_jsonl(path, {"b": 2, "a": 1})
    reporting.append_jsonl(path, {"task_id": "x"})
    # sorted keys on each appended line; both rows readable
    assert path.read_text().splitlines()[0] == '{"a": 1, "b": 2}'
    assert reporting.read_jsonl(path) == [{"a": 1, "b": 2}, {"task_id": "x"}]


def test_write_tsv_uses_union_of_keys_not_first_row(tmp_path):
    # the latent bug the consolidation fixes: an error row (fewer keys) first must
    # NOT drop the extra columns of a later success row
    rows = [
        {"task_id": "t1", "status_error": "HTTP 429"},          # error row, fewer keys
        {"task_id": "t2", "score": 1.0, "provider_name": "novita", "output_text": "hi"},
    ]
    path = tmp_path / "mixed.tsv"
    reporting.write_tsv(path, rows)
    header = path.read_text().splitlines()[0].split("\t")
    assert {"task_id", "status_error", "score", "provider_name", "output_text"} <= set(header)


def test_write_tsv_moves_trailing_columns_to_end(tmp_path):
    rows = [{"output_text": "long", "task_id": "t", "report": "r", "score": 1}]
    path = tmp_path / "order.tsv"
    reporting.write_tsv(path, rows)
    header = path.read_text().splitlines()[0].split("\t")
    # long free-text columns pushed last, in DEFAULT_TRAILING_COLUMNS order
    assert header[-2:] == ["output_text", "report"]
    assert header[0] in ("task_id", "score")


def test_write_tsv_empty_is_noop(tmp_path):
    path = tmp_path / "empty.tsv"
    reporting.write_tsv(path, [])
    assert not path.exists()


@pytest.mark.parametrize("name", [
    "noncyber_security_top10_benchmark",
    "deepseek_flash_parameter_sweep",
    "provider_controlled_benchmark",
    "provider_controlled_rerun_no_length",
    "frontier_full_suite_benchmark",
    "juice_shop_security_benchmark",
])
def test_harness_reexports_write_tsv(name):
    # locks the consolidation: a harness must use the shared write_tsv, not a local copy
    module = _load(name)
    assert module.write_tsv is reporting.write_tsv


@pytest.mark.parametrize("name", [
    "noncyber_security_top10_benchmark",
    "juice_shop_security_benchmark",
])
def test_harness_reexports_append_jsonl(name):
    module = _load(name)
    assert module.append_jsonl is reporting.append_jsonl
