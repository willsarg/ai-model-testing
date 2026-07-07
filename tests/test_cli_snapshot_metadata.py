"""Tests for the or-snapshot-metadata CLI (was 0%). Network (request_json) is
monkeypatched, so no real OpenRouter call -- and the autouse offline guard would
catch it if one slipped through."""

import sqlite3

from openrouter_testing import benchmark_db
from openrouter_testing.cli import snapshot_metadata as cli


def _fresh_db(tmp_path):
    con = benchmark_db.connect(str(tmp_path / "snap.sqlite"))
    benchmark_db.init_db(con)
    return con


def test_models_from_db_returns_distinct_nonempty_models(tmp_path):
    con = _fresh_db(tmp_path)
    con.execute("PRAGMA foreign_keys=OFF")  # fixture rows only need requested_model
    models = ["b/model", "a/model", "a/model", None, ""]  # dupes + empties to exercise DISTINCT/filter
    con.executemany(
        "INSERT INTO results(run_id, raw_row_id, is_canonical, requested_model, benchmark_lane) "
        "VALUES(1, ?, 0, ?, 'l')",
        [(i, m) for i, m in enumerate(models)],
    )
    con.commit()
    assert cli.models_from_db(con) == ["a/model", "b/model"]


def test_snapshot_models_inserts_model_and_endpoint_rows(tmp_path, monkeypatch):
    con = _fresh_db(tmp_path)

    def fake_request_json(url, api_key):
        if url.endswith("/endpoints"):
            return {"data": {"endpoints": [{"tag": "novita/fp8", "context_length": 1}]}}
        return {"data": [{"id": "vendor/model", "name": "Model"}]}

    monkeypatch.setattr(cli, "request_json", fake_request_json)

    inserted = cli.snapshot_models(con, ["vendor/model"], api_key="k")

    # one model-level snapshot + one endpoint-level snapshot
    assert inserted == 2
    rows = [tuple(r) for r in con.execute("SELECT model, endpoint FROM endpoint_snapshots").fetchall()]
    assert ("vendor/model", None) in rows
    assert ("vendor/model", "novita/fp8") in rows


def test_snapshot_models_handles_endpoint_http_error(tmp_path, monkeypatch):
    import urllib.error
    con = _fresh_db(tmp_path)

    def fake_request_json(url, api_key):
        if url.endswith("/endpoints"):
            raise urllib.error.HTTPError(url, 404, "not found", {}, None)
        return {"data": [{"id": "vendor/model"}]}

    monkeypatch.setattr(cli, "request_json", fake_request_json)
    # model-level snapshot still inserted; endpoint fetch 404 is caught and skipped
    inserted = cli.snapshot_models(con, ["vendor/model"], api_key="k")
    assert inserted == 1
