"""Offline tests for build_model_memory.py's row-building and upsert. The HF
config fetch is monkeypatched -- no network."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

from ai_model_testing import benchmark_db

_REPO = Path(__file__).resolve().parents[1]
MODULE_PATH = _REPO / "tools" / "build_model_memory.py"

LLAMA3_8B = {"num_hidden_layers": 32, "num_attention_heads": 32,
             "num_key_value_heads": 8, "hidden_size": 4096}


@pytest.fixture()
def mod():
    spec = importlib.util.spec_from_file_location("build_model_memory", MODULE_PATH)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


@pytest.fixture()
def seeded(tmp_db):
    con = benchmark_db.connect(tmp_db)
    benchmark_db.init_db(con)
    # model_catalog rows: one with HF id + params, one without HF id, one with a bad id
    for mid, hf, params, ctx in [
        ("meta-llama/llama-3-8b", "meta-llama/Meta-Llama-3-8B", 8.0, 8192),
        ("secret/proprietary", "", 70.0, 128000),
        ("broken/model", "broken/nonexistent", 12.0, 32000),
    ]:
        con.execute(
            "INSERT INTO model_catalog (model_id, publisher, context_length, total_params_b, "
            "hugging_face_id, captured_at, raw_json) VALUES (?,?,?,?,?,?,?)",
            (mid, mid.split("/")[0], ctx, params, hf, "t", "{}"),
        )
    con.commit()
    return con


def test_hf_file_request_attaches_bearer_and_builds_url(mod):
    req = mod._hf_file_request("org/M", "config.json", "hf_secret")
    assert req.get_header("Authorization") == "Bearer hf_secret"
    assert req.full_url == "https://huggingface.co/org/M/resolve/main/config.json"


def test_hf_file_request_omits_auth_without_token(mod):
    assert mod._hf_file_request("org/M", "config.json", None).get_header("Authorization") is None


def test_work_uses_curated_hf_id_override_when_catalog_has_none(mod, seeded, monkeypatch):
    # a model OpenRouter carries with no hf id, but which we've mapped by hand
    seeded.execute(
        "INSERT INTO model_catalog (model_id, publisher, context_length, total_params_b, "
        "hugging_face_id, captured_at, raw_json) VALUES (?,?,?,?,?,?,?)",
        ("inclusionai/ling-2.6-flash", "inclusionai", 8192, None, "", "t", "{}"),
    )
    seeded.commit()
    monkeypatch.setitem(mod._HF_ID_OVERRIDES, "inclusionai/ling-2.6-flash", "inclusionAI/Ling-2.6-flash")

    fetched = {}

    def fake_fetch(hf, **k):
        fetched["hf_id"] = hf
        return LLAMA3_8B, None

    monkeypatch.setattr(mod, "fetch_config", fake_fetch)
    monkeypatch.setattr(mod, "fetch_safetensors_total_size", lambda hf, **k: None)

    rows = mod.select_catalog(seeded, ["inclusionai/ling-2.6-flash"], None, None)
    mod.build_all(seeded, rows, concurrency=1)

    assert fetched["hf_id"] == "inclusionAI/Ling-2.6-flash"  # override used, not the empty catalog id
    src = seeded.execute("SELECT source FROM model_memory WHERE model_id='inclusionai/ling-2.6-flash'").fetchone()[0]
    assert src == "hf-config"


def test_work_backfills_params_from_safetensors_when_name_lacks_them(mod, seeded, monkeypatch):
    # a catalog model with a config but NO parsed params gets its count recovered
    seeded.execute(
        "INSERT INTO model_catalog (model_id, publisher, context_length, total_params_b, "
        "hugging_face_id, captured_at, raw_json) VALUES (?,?,?,?,?,?,?)",
        ("deepseek/flash", "deepseek", 8192, None, "deepseek-ai/Flash", "t", "{}"),
    )
    seeded.commit()

    monkeypatch.setattr(mod, "fetch_config", lambda hf, **k: (LLAMA3_8B, None))
    # 32e9 bytes at bf16 (2) -> 16.0B params
    monkeypatch.setattr(mod, "fetch_safetensors_total_size", lambda hf, **k: 32_000_000_000)

    rows = mod.select_catalog(seeded, ["deepseek/flash"], None, None)
    mod.build_all(seeded, rows, concurrency=1)

    r = seeded.execute(
        "SELECT total_params_b, weights_gib_fp16, total_gib_full_ctx, notes "
        "FROM model_memory WHERE model_id='deepseek/flash'").fetchone()
    assert abs(r[0] - 16.0) < 1e-6            # params backfilled
    assert r[1] is not None and r[2] is not None  # weights + total now computed
    assert r[3] == "params from safetensors index"


def test_build_row_hf_config_computes_full_footprint(mod):
    row = mod.build_row(("m", "org/M", 8.0, None, 8192), LLAMA3_8B, None)
    assert row["source"] == "hf-config"
    assert row["kv_bytes_per_token"] == 131072
    assert abs(row["total_gib_full_ctx"] - (row["weights_gib_fp16"] + 1.0)) < 1e-9


def test_build_row_no_hf_id_is_weights_only(mod):
    row = mod.build_row(("m", "", 70.0, None, 128000), None, None)
    assert row["source"] == "no-hf-id"
    assert row["weights_gib_fp16"] is not None
    assert row["kv_bytes_per_token"] is None


def test_build_row_fetch_failure_flagged(mod):
    row = mod.build_row(("m", "org/M", 12.0, None, 32000), None, "HTTP 404")
    assert row["source"] == "fetch-failed"
    assert row["notes"] == "HTTP 404"
    assert row["kv_bytes_per_token"] is None


def test_build_row_incomplete_config_distinct_from_fetch_failure(mod):
    # config fetched fine but lacks architecture fields
    row = mod.build_row(("m", "org/M", 8.0, None, 8192), {"model_type": "mystery"}, None)
    assert row["source"] == "incomplete-config"
    assert row["weights_gib_fp16"] is not None


def test_build_all_upserts_and_is_idempotent(mod, seeded, monkeypatch):
    def fake_fetch(hf_id, timeout=20):
        if hf_id == "meta-llama/Meta-Llama-3-8B":
            return LLAMA3_8B, None
        return None, "HTTP 404"

    monkeypatch.setattr(mod, "fetch_config", fake_fetch)
    rows = mod.select_catalog(seeded, None, None, None)
    mod.build_all(seeded, rows, concurrency=2)

    got = dict(seeded.execute("SELECT model_id, source FROM model_memory").fetchall())
    assert got["meta-llama/llama-3-8b"] == "hf-config"
    assert got["secret/proprietary"] == "no-hf-id"
    assert got["broken/model"] == "fetch-failed"

    # idempotent: a second pass replaces, does not duplicate
    mod.build_all(seeded, rows, concurrency=2)
    assert seeded.execute("SELECT count(*) FROM model_memory").fetchone()[0] == 3

    llama = seeded.execute(
        "SELECT kv_bytes_per_token FROM model_memory WHERE model_id='meta-llama/llama-3-8b'"
    ).fetchone()[0]
    assert llama == 131072
