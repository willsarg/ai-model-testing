"""Regression tests pinning current behavior of the pure/deterministic
helpers in ai_model_testing.benchmark_db.

These tests capture CURRENT behavior only (including any quirks) so a
refactor cannot silently change semantics. pyproject.toml sets
pythonpath = ["src"], so this imports as a normal package module.
"""

from pathlib import Path

import pytest

from ai_model_testing import benchmark_db as db


# ---------------------------------------------------------------------------
# as_float
# ---------------------------------------------------------------------------


def test_as_float_none_and_empty_string_return_none():
    assert db.as_float(None) is None
    assert db.as_float("") is None


def test_as_float_parses_numeric_strings_and_numbers():
    assert db.as_float("3.5") == 3.5
    assert db.as_float(3) == 3.0
    assert db.as_float(3.25) == 3.25


def test_as_float_bool_is_treated_as_number():
    # bool is a subclass of int, so float(True) == 1.0 currently.
    assert db.as_float(True) == 1.0
    assert db.as_float(False) == 0.0


def test_as_float_unparseable_returns_none():
    assert db.as_float("abc") is None
    assert db.as_float("not-a-number") is None


# ---------------------------------------------------------------------------
# as_int
# ---------------------------------------------------------------------------


def test_as_int_none_and_empty_string_return_none():
    assert db.as_int(None) is None
    assert db.as_int("") is None


def test_as_int_truncates_via_float_conversion():
    # implementation does int(float(value)) so "3.9" -> 3, not rounded.
    assert db.as_int("3.9") == 3
    assert db.as_int(3.9) == 3
    assert db.as_int("3") == 3
    assert db.as_int(5) == 5


def test_as_int_unparseable_returns_none():
    assert db.as_int("abc") is None


# ---------------------------------------------------------------------------
# as_bool
# ---------------------------------------------------------------------------


def test_as_bool_none_returns_none():
    assert db.as_bool(None) is None


def test_as_bool_actual_bools():
    assert db.as_bool(True) == 1
    assert db.as_bool(False) == 0


def test_as_bool_numeric_truthiness():
    assert db.as_bool(1) == 1
    assert db.as_bool(0) == 0
    assert db.as_bool(0.0) == 0
    assert db.as_bool(2.5) == 1


def test_as_bool_string_true_variants_case_insensitive():
    assert db.as_bool("true") == 1
    assert db.as_bool("True") == 1
    assert db.as_bool("1") == 1
    assert db.as_bool("yes") == 1
    assert db.as_bool("YES") == 1


def test_as_bool_string_false_variants_case_insensitive():
    assert db.as_bool("false") == 0
    assert db.as_bool("False") == 0
    assert db.as_bool("0") == 0
    assert db.as_bool("no") == 0
    assert db.as_bool("NO") == 0


def test_as_bool_unparseable_string_returns_none():
    assert db.as_bool("maybe") is None
    assert db.as_bool("") is None


def test_as_bool_unsupported_type_returns_none():
    # lists/dicts fall through every isinstance branch -> None.
    assert db.as_bool([1, 2]) is None
    assert db.as_bool({"a": 1}) is None


# ---------------------------------------------------------------------------
# json_dumps
# ---------------------------------------------------------------------------


def test_json_dumps_none_passthrough():
    assert db.json_dumps(None) is None


def test_json_dumps_is_sorted_and_compact():
    assert db.json_dumps({"b": 1, "a": 2}) == '{"a":2,"b":1}'


def test_json_dumps_list_preserves_order_and_is_compact():
    assert db.json_dumps([3, 1, 2]) == "[3,1,2]"


def test_json_dumps_nested_structures_are_deterministic():
    value = {"z": [1, 2], "a": {"y": 1, "x": 2}}
    assert db.json_dumps(value) == '{"a":{"x":2,"y":1},"z":[1,2]}'


# ---------------------------------------------------------------------------
# sha256_text
# ---------------------------------------------------------------------------


def test_sha256_text_known_hash():
    assert db.sha256_text("hello") == (
        "2cf24dba5fb0a30e26e83b2ac5b9e29e1b161e5c1fa7425e73043362938b9824"
    )


def test_sha256_text_is_stable_and_deterministic():
    assert db.sha256_text("hello") == db.sha256_text("hello")
    assert len(db.sha256_text("hello")) == 64
    assert db.sha256_text("hello") != db.sha256_text("world")


# ---------------------------------------------------------------------------
# route_fingerprint
# ---------------------------------------------------------------------------


def test_route_fingerprint_is_deterministic_for_same_dict():
    payload = {"model": "foo", "temperature": 0.5}
    assert db.route_fingerprint(payload) == db.route_fingerprint(dict(payload))


def test_route_fingerprint_is_order_independent():
    # Backed by json_dumps(sort_keys=True), so key order in the input
    # dict does not affect the fingerprint.
    assert db.route_fingerprint({"a": 1, "b": 2}) == db.route_fingerprint({"b": 2, "a": 1})


def test_route_fingerprint_differs_for_different_payloads():
    assert db.route_fingerprint({"a": 1}) != db.route_fingerprint({"a": 2})


def test_route_fingerprint_known_value():
    assert db.route_fingerprint({"a": 1, "b": 2}) == (
        "43258cff783fe7036d8a43033f830adfc60ec037382473548ac742b888292777"
    )


# ---------------------------------------------------------------------------
# Filename classifiers: infer_experiment_name / infer_benchmark_lane /
# infer_harness_name / infer_is_canonical
#
# Pinned against real artifact filenames from
# artifacts/2026-07-05/. These classifiers only inspect path.name/.stem
# (plus an optional row dict), so plain pathlib.Path("<name>") is enough.
# ---------------------------------------------------------------------------


def test_infer_experiment_name_juice_shop_security():
    p = Path("juice-shop-security-deepseek-pro-smoke-raw.jsonl")
    assert db.infer_experiment_name(p, None) == "juice-shop-security"


def test_infer_experiment_name_noncyber_corrected():
    p = Path("noncyber-security-top10-corrected-raw.jsonl")
    assert db.infer_experiment_name(p, None) == "noncyber-security-top10"


def test_infer_experiment_name_noncyber_retry():
    p = Path("noncyber-security-top10-retry-raw.jsonl")
    assert db.infer_experiment_name(p, None) == "noncyber-security-top10"


def test_infer_experiment_name_noncyber_model_matrix():
    p = Path("noncyber-model-matrix-rank12-deepseek-flash-raw.jsonl")
    assert db.infer_experiment_name(p, None) == "noncyber-model-matrix"


def test_infer_experiment_name_provider_controlled():
    p = Path("provider-controlled-raw.jsonl")
    assert db.infer_experiment_name(p, None) == "provider-controlled"


def test_infer_experiment_name_raw_results_special_case():
    p = Path("raw-results.jsonl")
    assert db.infer_experiment_name(p, None) == "initial-openrouter-benchmark"


def test_infer_experiment_name_falls_back_to_stem_minus_raw_suffix():
    p = Path("frontier-full-suite-20260705-juice-raw.jsonl")
    assert db.infer_experiment_name(p, None) == "frontier-full-suite-20260705-juice"

    p2 = Path("deepseek-flash-param-sweep-20260705-smoke-noncyber-raw.jsonl")
    assert db.infer_experiment_name(p2, None) == "deepseek-flash-param-sweep-20260705-smoke-noncyber"


def test_infer_experiment_name_uses_row_benchmark_lane_when_no_prefix_match():
    p = Path("some-unrelated-file-raw.jsonl")
    assert db.infer_experiment_name(p, {"benchmark_lane": "custom-lane"}) == "custom-lane"


def test_infer_benchmark_lane_juice_shop_security():
    p = Path("juice-shop-security-deepseek-pro-smoke-raw.jsonl")
    assert db.infer_benchmark_lane(p, {}) == "juice-shop-security"


def test_infer_benchmark_lane_custom_juice_prefix_maps_to_juice_lane():
    # any juice-* out-prefix is a juice_shop_security_benchmark run, so it
    # lands in the juice-shop-security lane -- not a stem-guessed lane.
    p = Path("juice-fast-cheap-top10-raw.jsonl")
    assert db.infer_benchmark_lane(p, {}) == "juice-shop-security"


def test_infer_benchmark_lane_noncyber_corrected_maps_to_base_lane():
    p = Path("noncyber-security-top10-corrected-raw.jsonl")
    assert db.infer_benchmark_lane(p, {}) == "noncyber-security-top10"


def test_infer_benchmark_lane_noncyber_retry_has_distinct_lane():
    p = Path("noncyber-security-top10-retry-raw.jsonl")
    assert db.infer_benchmark_lane(p, {}) == "noncyber-security-top10-retry"


def test_infer_benchmark_lane_noncyber_model_matrix_uses_row_lane():
    p = Path("noncyber-model-matrix-rank12-deepseek-flash-raw.jsonl")
    assert db.infer_benchmark_lane(p, {"benchmark_lane": "noncyber-model-matrix-rank12"}) == (
        "noncyber-model-matrix-rank12"
    )


def test_infer_benchmark_lane_provider_controlled():
    p = Path("provider-controlled-raw.jsonl")
    assert db.infer_benchmark_lane(p, {}) == "provider-controlled"


def test_infer_benchmark_lane_raw_results_falls_back_to_stem():
    # No name-prefix rule matches "raw-results.jsonl" for lane inference
    # (unlike infer_experiment_name, which special-cases it), and
    # stem.replace("-raw", "") is a no-op here since "-raw" is not a
    # substring of "raw-results" -- so the lane is literally "raw-results".
    p = Path("raw-results.jsonl")
    assert db.infer_benchmark_lane(p, {}) == "raw-results"


def test_infer_benchmark_lane_falls_back_to_stem_minus_raw_suffix():
    p = Path("frontier-full-suite-20260705-juice-raw.jsonl")
    assert db.infer_benchmark_lane(p, {}) == "frontier-full-suite-20260705-juice"


def test_infer_benchmark_lane_uses_row_benchmark_lane_when_no_prefix_match():
    p = Path("some-unrelated-file-raw.jsonl")
    assert db.infer_benchmark_lane(p, {"benchmark_lane": "custom-lane"}) == "custom-lane"


def test_infer_harness_name_juice_shop_security():
    p = Path("juice-shop-security-deepseek-pro-smoke-raw.jsonl")
    assert db.infer_harness_name(p) == "juice_shop_security_benchmark.py"


def test_infer_harness_name_custom_juice_prefix():
    p = Path("juice-fast-cheap-top10-raw.jsonl")
    assert db.infer_harness_name(p) == "juice_shop_security_benchmark.py"


def test_infer_harness_name_provider_controlled():
    p = Path("provider-controlled-raw.jsonl")
    assert db.infer_harness_name(p) == "provider_controlled_benchmark.py"


def test_infer_harness_name_noncyber_corrected_and_retry_both_match():
    assert db.infer_harness_name(Path("noncyber-security-top10-corrected-raw.jsonl")) == (
        "noncyber_security_top10_benchmark.py"
    )
    assert db.infer_harness_name(Path("noncyber-security-top10-retry-raw.jsonl")) == (
        "noncyber_security_top10_benchmark.py"
    )


def test_infer_harness_name_noncyber_model_matrix():
    assert db.infer_harness_name(Path("noncyber-model-matrix-rank12-raw.jsonl")) == (
        "noncyber_security_top10_benchmark.py"
    )


def test_infer_harness_name_unknown_for_unrelated_files():
    assert db.infer_harness_name(Path("frontier-full-suite-20260705-juice-raw.jsonl")) == "unknown"
    assert db.infer_harness_name(
        Path("deepseek-flash-param-sweep-20260705-smoke-noncyber-raw.jsonl")
    ) == "unknown"
    assert db.infer_harness_name(Path("raw-results.jsonl")) == "unknown"


def test_infer_is_canonical_true_for_corrected_noncyber():
    p = Path("noncyber-security-top10-corrected-raw.jsonl")
    assert db.infer_is_canonical(p) == 1


def test_infer_is_canonical_false_for_retry_noncyber():
    p = Path("noncyber-security-top10-retry-raw.jsonl")
    assert db.infer_is_canonical(p) == 0


def test_infer_is_canonical_false_for_plain_juice_shop_and_provider_controlled():
    assert db.infer_is_canonical(Path("juice-shop-security-deepseek-pro-smoke-raw.jsonl")) == 0
    assert db.infer_is_canonical(Path("provider-controlled-raw.jsonl")) == 0


def test_infer_is_canonical_true_for_frontier_full_suite_non_smoke():
    p = Path("frontier-full-suite-20260705-juice-raw.jsonl")
    assert db.infer_is_canonical(p) == 1


def test_infer_is_canonical_false_for_smoke_variant_even_if_prefix_matches():
    # "-smoke-" appears in the name, which explicitly excludes it from
    # both the frontier-full-suite and deepseek-flash-param-sweep
    # canonical rules.
    p = Path("deepseek-flash-param-sweep-20260705-smoke-noncyber-raw.jsonl")
    assert db.infer_is_canonical(p) == 0


def test_infer_is_canonical_true_for_raw_results():
    p = Path("raw-results.jsonl")
    assert db.infer_is_canonical(p) == 1


# ---------------------------------------------------------------------------
# Fail-loud classification: unrecognized artifacts warn instead of silently
# falling back to the stem heuristic; known families do not warn.
# ---------------------------------------------------------------------------


def test_infer_benchmark_lane_warns_on_unrecognized_file():
    p = Path("totally-unknown-benchmark-raw.jsonl")
    with pytest.warns(db.UnclassifiedArtifactWarning):
        assert db.infer_benchmark_lane(p, {}) == "totally-unknown-benchmark"


def test_infer_experiment_name_warns_on_unrecognized_file():
    p = Path("totally-unknown-benchmark-raw.jsonl")
    with pytest.warns(db.UnclassifiedArtifactWarning):
        assert db.infer_experiment_name(p, None) == "totally-unknown-benchmark"


def test_known_families_do_not_warn(recwarn):
    # frontier/deepseek reach the stem heuristic but are known families, so
    # they must NOT emit UnclassifiedArtifactWarning.
    db.infer_benchmark_lane(Path("frontier-full-suite-20260705-juice-raw.jsonl"), {})
    db.infer_experiment_name(Path("deepseek-flash-param-sweep-20260705-smoke-noncyber-raw.jsonl"), None)
    assert not [w for w in recwarn.list if issubclass(w.category, db.UnclassifiedArtifactWarning)]


def test_custom_juice_prefix_experiment_is_distinct_and_does_not_warn(recwarn):
    # A custom juice-* out-prefix keeps its own experiment name (distinct
    # study), but is a known family so the stem fallback must not warn.
    p = Path("juice-fast-cheap-top10-raw.jsonl")
    assert db.infer_experiment_name(p, None) == "juice-fast-cheap-top10"
    assert not [w for w in recwarn.list if issubclass(w.category, db.UnclassifiedArtifactWarning)]


def test_init_db_creates_model_memory_table(tmp_db):
    con = db.connect(tmp_db)
    db.init_db(con)
    cols = {row[1] for row in con.execute("PRAGMA table_info(model_memory)").fetchall()}
    assert {"model_id", "source", "weights_gib_fp16", "kv_bytes_per_token",
            "total_gib_full_ctx", "captured_at"} <= cols
    con.close()
