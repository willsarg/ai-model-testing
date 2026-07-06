"""Offline unit tests for rank_providers.py's tiering logic. No network,
no real DB -- an in-memory SQLite is populated per test."""

from __future__ import annotations

import importlib.util
import sqlite3
from pathlib import Path

import pytest

MODULE_PATH = Path(
    "/Users/will/Documents/Github/local/openrouter_testing/benchmarks/2026-07-05/"
    "rank_providers.py"
)


@pytest.fixture()
def mod():
    spec = importlib.util.spec_from_file_location("rank_providers", MODULE_PATH)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


# ---------------------------------------------------------------------------
# tier_of
# ---------------------------------------------------------------------------


def test_tier_0_proven_reliable_at_volume(mod):
    assert mod.tier_of(total=30, err_rate=0.02, ok_frac=1.0) == 0
    assert mod.tier_of(total=100, err_rate=0.0, ok_frac=1.0) == 0


def test_tier_1_reliable_but_low_volume(mod):
    assert mod.tier_of(total=5, err_rate=0.05, ok_frac=1.0) == 1
    # Also reachable with high volume but a slightly worse error rate than tier 0.
    assert mod.tier_of(total=50, err_rate=0.05, ok_frac=1.0) == 1


def test_tier_2_usable_with_real_issues(mod):
    assert mod.tier_of(total=10, err_rate=0.15, ok_frac=1.0) == 2


def test_tier_3_flaky_or_unproven(mod):
    assert mod.tier_of(total=10, err_rate=0.5, ok_frac=1.0) == 3
    assert mod.tier_of(total=0, err_rate=None, ok_frac=None) == 3


def test_tier_4_confirmed_blocked_overrides_everything(mod):
    # Even with great call performance, a provider confirmed 0% ok in ZDR
    # probes is a dead end -- don't route there regardless of stats.
    assert mod.tier_of(total=1000, err_rate=0.0, ok_frac=0.0) == 4


def test_tier_4_only_when_probes_exist_and_all_failed(mod):
    # No probes at all (ok_frac=None) must NOT be misread as "confirmed
    # blocked" -- that's tier 3 (unproven), a materially different signal.
    assert mod.tier_of(total=0, err_rate=None, ok_frac=None) != 4


# ---------------------------------------------------------------------------
# build_ranking -- integration over a real (in-memory) SQLite connection
# ---------------------------------------------------------------------------


def _seed_db():
    con = sqlite3.connect(":memory:")
    con.execute("CREATE TABLE results (endpoint TEXT, status_error TEXT, throughput_tps REAL, generation_time_ms REAL)")
    con.execute("CREATE TABLE zdr_probes (model_id TEXT, endpoint TEXT, status TEXT, max_completion_tokens INTEGER)")
    rows = [
        ("good/fp8", None, 100.0, 1000.0),
        ("good/fp8", None, 110.0, 900.0),
        ("good/bf16", None, 105.0, 950.0),  # different tag, SAME company as "good"
        ("bad/fp8", "HTTP 429", None, None),
        ("bad/fp8", "HTTP 429", None, None),
    ]
    con.executemany("INSERT INTO results (endpoint, status_error, throughput_tps, generation_time_ms) VALUES (?, ?, ?, ?)", rows)
    con.executemany(
        "INSERT INTO zdr_probes (endpoint, status) VALUES (?, ?)",
        [("good/fp8", "ok"), ("good/bf16", "ok"), ("bad/fp8", "blocked"), ("bad/fp8", "blocked")],
    )
    con.commit()
    return con


def test_build_ranking_aggregates_by_provider_company_not_exact_tag(mod):
    con = _seed_db()

    rows = mod.build_ranking(con)
    by_provider = {r["provider"]: r for r in rows}

    # good/fp8 and good/bf16 must be combined under one "good" provider entry.
    assert by_provider["good"]["calls"] == 3
    assert by_provider["good"]["err_rate"] == 0.0

    assert by_provider["bad"]["calls"] == 2
    assert by_provider["bad"]["err_rate"] == 1.0
    assert by_provider["bad"]["tier"] == 4  # confirmed blocked via zdr_probes


def test_build_ranking_sorts_best_tier_first(mod):
    con = _seed_db()

    rows = mod.build_ranking(con)

    assert rows[0]["provider"] == "good"
    assert rows[-1]["provider"] == "bad"


# ---------------------------------------------------------------------------
# rank_endpoints_for_model -- picks which endpoint to route a NEW benchmark
# route through: prefer the best-tier provider instead of whichever endpoint
# ZDR discovery happened to list first.
# ---------------------------------------------------------------------------


def _seed_db_with_model_endpoints():
    con = _seed_db()
    # Give "good" enough real call volume to actually earn tier 0 (>=30
    # calls, <=2% errors), so it's a meaningfully better choice than
    # "shaky" (no prior call/probe data at all -- unproven, tier 3).
    con.executemany(
        "INSERT INTO results (endpoint, status_error, throughput_tps, generation_time_ms) VALUES (?, ?, ?, ?)",
        [("good/fp8", None, 100.0, 1000.0)] * 30,
    )
    # "some/model" has ZDR-ok endpoints on both companies, inserted in an
    # order that would put "shaky" first if we weren't sorting by tier.
    con.execute(
        "INSERT INTO zdr_probes (model_id, endpoint, status, max_completion_tokens) VALUES (?, ?, ?, ?)",
        ("some/model", "shaky/fp8", "ok", 2048),
    )
    con.execute(
        "INSERT INTO zdr_probes (model_id, endpoint, status, max_completion_tokens) VALUES (?, ?, ?, ?)",
        ("some/model", "good/bf16", "ok", 8192),
    )
    con.commit()
    return con


def test_rank_endpoints_for_model_prefers_better_tier(mod):
    con = _seed_db_with_model_endpoints()

    endpoints = mod.rank_endpoints_for_model(con, "some/model")

    assert endpoints[0]["endpoint"] == "good/bf16"
    assert endpoints[0]["tier"] < endpoints[-1]["tier"]


def test_rank_endpoints_for_model_excludes_non_ok_status(mod):
    con = _seed_db()
    con.execute(
        "INSERT INTO zdr_probes (model_id, endpoint, status) VALUES (?, ?, ?)",
        ("some/model", "good/fp8", "blocked"),
    )
    con.commit()

    endpoints = mod.rank_endpoints_for_model(con, "some/model")

    assert endpoints == []


def test_rank_endpoints_for_model_unknown_provider_defaults_to_tier_3(mod):
    con = _seed_db()
    con.execute(
        "INSERT INTO zdr_probes (model_id, endpoint, status) VALUES (?, ?, ?)",
        ("some/model", "mystery-co/fp8", "ok"),
    )
    con.commit()

    endpoints = mod.rank_endpoints_for_model(con, "some/model")

    assert endpoints[0]["tier"] == 3
