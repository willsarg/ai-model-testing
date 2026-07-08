"""Tests for the amt-import-results CLI (was 0% covered; it's a packaged entry
point). Offline: SQLite only, no network."""

import json
import sqlite3
import sys

from ai_model_testing.cli import import_results as cli


def test_find_raw_files_globs_dir_for_raw_jsonl(tmp_path):
    (tmp_path / "a-raw.jsonl").write_text("{}\n")
    (tmp_path / "b-raw.jsonl").write_text("{}\n")
    (tmp_path / "notes.txt").write_text("ignore me")
    found = cli.find_raw_files([str(tmp_path)])
    assert [p.name for p in found] == ["a-raw.jsonl", "b-raw.jsonl"]


def test_find_raw_files_accepts_explicit_file_and_dedupes(tmp_path):
    f = tmp_path / "x-raw.jsonl"
    f.write_text("{}\n")
    # same file named twice + via its dir -> deduped to one
    found = cli.find_raw_files([str(f), str(f), str(tmp_path)])
    assert found == [f.resolve()]


def test_find_raw_files_skips_non_raw_named_files(tmp_path):
    f = tmp_path / "results.jsonl"  # not "*raw.jsonl"
    f.write_text("{}\n")
    assert cli.find_raw_files([str(f)]) == []


def test_main_imports_a_fixture_into_a_fresh_db(tmp_path, monkeypatch, capsys):
    raw = tmp_path / "juice-shop-security-clitest-raw.jsonl"
    row = {
        "model_group": "g", "requested_model": "m", "endpoint": "novita/fp8",
        "task_id": "t1", "category": "recon", "score": 1.0,
        "benchmark_lane": "juice-shop-security",
    }
    raw.write_text(json.dumps(row) + "\n")
    db = tmp_path / "cli.sqlite"

    monkeypatch.setattr(sys, "argv", ["amt-import-results", "--db", str(db), str(raw)])
    cli.main()

    con = sqlite3.connect(db)
    assert con.execute("SELECT COUNT(*) FROM results").fetchone()[0] == 1
    assert con.execute("SELECT benchmark_lane FROM results").fetchone()[0] == "juice-shop-security"
    out = capsys.readouterr().out
    assert "Raw JSONL files found: 1" in out


def test_find_raw_files_includes_raw_results_in_dir(tmp_path):
    (tmp_path / "raw-results.jsonl").write_text("{}\n")
    found = cli.find_raw_files([str(tmp_path)])
    assert (tmp_path / "raw-results.jsonl").resolve() in found


def test_main_prints_canonical_and_skips_on_reimport(tmp_path, monkeypatch, capsys):
    raw = tmp_path / "raw-results.jsonl"  # classifies as canonical
    raw.write_text(json.dumps({
        "model_group": "g", "requested_model": "m", "endpoint": "e", "task_id": "t1",
        "score": 1.0, "total_cost": 0.01, "benchmark_lane": "initial",
    }) + "\n")
    db = tmp_path / "c.sqlite"
    argv = ["amt-import-results", "--db", str(db), str(raw)]

    monkeypatch.setattr(sys, "argv", argv)
    cli.main()
    out1 = capsys.readouterr().out
    assert "Canonical results by lane" in out1 and "rows, $" in out1  # line 50 cost print

    monkeypatch.setattr(sys, "argv", argv)
    cli.main()  # re-import identical file -> skipped
    out2 = capsys.readouterr().out
    assert "SKIP" in out2 and "Skipped unchanged files: 1" in out2
