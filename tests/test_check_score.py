"""Regression tests pinning current behavior of check_score() and Task
from benchmarks/2026-07-05/openrouter_benchmark.py.

That module lives in a directory whose name is not a valid Python
identifier (digits/hyphens), so it cannot be imported with a normal
`import` statement. We load it directly from its absolute path via
importlib. Module import must not touch the network -- it only defines
functions/classes/constants at import time; main() is never called.
"""

import importlib.util
from pathlib import Path

import pytest

MODULE_PATH = Path(
    "/Users/will/Documents/Github/local/openrouter_testing/benchmarks/2026-07-05/openrouter_benchmark.py"
)


def _load_module():
    spec = importlib.util.spec_from_file_location("openrouter_benchmark_202607", MODULE_PATH)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def mod():
    return _load_module()


def test_module_loads_without_network(mod):
    # Importing must not raise and must not perform any network calls;
    # if it did, this fixture itself would hang/fail in a sandboxed test run.
    assert hasattr(mod, "check_score")
    assert hasattr(mod, "Task")


# ---------------------------------------------------------------------------
# Task dataclass
# ---------------------------------------------------------------------------


def test_task_dataclass_fields(mod):
    task = mod.Task("id1", "cat1", "prompt text", 42, ("exact:foo",))
    assert task.task_id == "id1"
    assert task.category == "cat1"
    assert task.prompt == "prompt text"
    assert task.max_output_tokens == 42
    assert task.checks == ("exact:foo",)


def test_task_is_frozen(mod):
    task = mod.Task("id1", "cat1", "prompt text", 42, ("exact:foo",))
    with pytest.raises(Exception):
        task.task_id = "other"


def test_tasks_list_shape(mod):
    # Pin the current count and that every TASKS entry is a Task with checks.
    assert len(mod.TASKS) == 12
    for t in mod.TASKS:
        assert isinstance(t, mod.Task)
        assert isinstance(t.checks, tuple)
        assert len(t.checks) >= 1


def test_cache_task_shape(mod):
    assert mod.CACHE_TASK.task_id == "cache_probe"
    assert mod.CACHE_TASK.category == "cache"
    assert mod.CACHE_TASK.checks == ("contains:pnpm", "contains:Postgres", "contains:webhook")


# ---------------------------------------------------------------------------
# check_score: shape / empty-checks case
# ---------------------------------------------------------------------------


def test_check_score_empty_checks_returns_zero_score(mod):
    result = mod.check_score("anything at all", [])
    assert result == {
        "checks_passed": 0,
        "checks_total": 0,
        "score": 0.0,
        "failed_checks": [],
    }


def test_check_score_return_shape_keys(mod):
    result = mod.check_score("x", ["exact:x"])
    assert set(result.keys()) == {"checks_passed", "checks_total", "score", "failed_checks"}
    assert result["checks_passed"] == 1
    assert result["checks_total"] == 1
    assert result["score"] == 1.0
    assert result["failed_checks"] == []


def test_check_score_mixed_pass_fail_score_fraction(mod):
    result = mod.check_score("hello world", ["contains:hello", "contains:zzz", "exact:hello world"])
    # "contains:hello" passes, "contains:zzz" fails, "exact:hello world" passes
    assert result["checks_passed"] == 2
    assert result["checks_total"] == 3
    assert result["score"] == pytest.approx(2 / 3)
    assert result["failed_checks"] == ["contains:zzz"]


# ---------------------------------------------------------------------------
# exact: compares the STRIPPED text against arg verbatim (case-sensitive)
# ---------------------------------------------------------------------------


def test_exact_matches_after_stripping_whitespace(mod):
    result = mod.check_score("   checksum   \n", ["exact:checksum"])
    assert result["checks_passed"] == 1
    assert result["failed_checks"] == []


def test_exact_is_case_sensitive(mod):
    result = mod.check_score("CHECKsum", ["exact:checksum"])
    assert result["checks_passed"] == 0
    assert result["failed_checks"] == ["exact:checksum"]


def test_exact_does_not_strip_internal_whitespace(mod):
    result = mod.check_score("foo  bar", ["exact:foo bar"])
    assert result["checks_passed"] == 0
    assert result["failed_checks"] == ["exact:foo bar"]


# ---------------------------------------------------------------------------
# contains / not_contains: case-insensitive substring match against arg
# ---------------------------------------------------------------------------


def test_contains_is_case_insensitive(mod):
    result = mod.check_score("Hello World", ["contains:hello", "contains:WORLD"])
    assert result["checks_passed"] == 2
    assert result["failed_checks"] == []


def test_contains_fails_when_absent(mod):
    result = mod.check_score("Hello World", ["contains:goodbye"])
    assert result["checks_passed"] == 0
    assert result["failed_checks"] == ["contains:goodbye"]


def test_not_contains_is_case_insensitive(mod):
    result = mod.check_score("Hello World", ["not_contains:GOODBYE", "not_contains:hello"])
    assert result["checks_passed"] == 1
    assert result["failed_checks"] == ["not_contains:hello"]


# ---------------------------------------------------------------------------
# contains_all: comma-separated substrings, ALL must be present (AND).
# This exists because plain `contains` does NOT split on commas -- writing
# `contains:a,b` requires the literal substring "a,b" and is almost never
# satisfiable, which is exactly the latent bug the json_schema task hit.
# ---------------------------------------------------------------------------


def test_contains_all_passes_when_all_substrings_present_in_any_order(mod):
    result = mod.check_score("run npm ci then npm test", ["contains_all:npm,test"])
    assert result["checks_passed"] == 1
    assert result["failed_checks"] == []


def test_contains_all_is_case_insensitive(mod):
    result = mod.check_score("NPM TEST", ["contains_all:npm,test"])
    assert result["checks_passed"] == 1
    assert result["failed_checks"] == []


def test_contains_all_fails_if_any_substring_missing(mod):
    result = mod.check_score("just run npm install", ["contains_all:npm,test"])
    assert result["checks_passed"] == 0
    assert result["failed_checks"] == ["contains_all:npm,test"]


def test_contains_all_does_not_require_the_literal_comma_joined_string(mod):
    # The whole point: the substrings need not appear adjacent or comma-joined.
    # (plain `contains:npm,test` would fail here -- there is no "npm,test".)
    result = mod.check_score("npm run build; npm run test", ["contains_all:npm,test"])
    assert result["checks_passed"] == 1
    assert result["failed_checks"] == []


def test_contains_all_empty_arg_fails(mod):
    # No needles -> nothing to assert present -> treated as a failed check
    # rather than a vacuously-true pass.
    result = mod.check_score("anything", ["contains_all:"])
    assert result["checks_passed"] == 0
    assert result["failed_checks"] == ["contains_all:"]


def test_plain_contains_still_matches_literal_comma_unchanged(mod):
    # Guard the fix's boundary: `contains` semantics must be untouched, so a
    # genuine literal-comma target still matches literally.
    result = mod.check_score("value is a,b here", ["contains:a,b"])
    assert result["checks_passed"] == 1
    assert result["failed_checks"] == []


def test_json_schema_task_uses_contains_all_not_contains(mod):
    # Pin the corrected task definition so the unsatisfiable `contains:npm,test`
    # cannot silently regress back in.
    task = next(t for t in mod.TASKS if t.task_id == "json_schema")
    assert "contains_all:npm,test" in task.checks
    assert "contains:npm,test" not in task.checks


# ---------------------------------------------------------------------------
# json / json_keys: parse the STRIPPED text
# ---------------------------------------------------------------------------


def test_json_check_passes_for_valid_json_with_surrounding_whitespace(mod):
    result = mod.check_score('  {"a": 1, "b": 2}  \n', ["json"])
    assert result["checks_passed"] == 1
    assert result["failed_checks"] == []


def test_json_check_fails_for_invalid_json(mod):
    result = mod.check_score("not json at all", ["json"])
    assert result["checks_passed"] == 0
    assert result["failed_checks"] == ["json"]


def test_json_keys_passes_when_key_set_matches_regardless_of_order(mod):
    result = mod.check_score('{"b": 2, "a": 1}', ["json_keys:a,b"])
    assert result["checks_passed"] == 1
    assert result["failed_checks"] == []


def test_json_keys_fails_on_extra_or_missing_key(mod):
    result = mod.check_score('{"a": 1, "b": 2, "c": 3}', ["json_keys:a,b"])
    assert result["checks_passed"] == 0
    assert result["failed_checks"] == ["json_keys:a,b"]


def test_json_keys_fails_when_value_is_not_json_object(mod):
    # json.loads succeeds (it's a valid JSON array), but arg.keys() raises
    # AttributeError which is caught by the broad except -> ok stays False.
    result = mod.check_score("[1, 2, 3]", ["json_keys:a,b"])
    assert result["checks_passed"] == 0
    assert result["failed_checks"] == ["json_keys:a,b"]


# ---------------------------------------------------------------------------
# bullet_count: counts lines starting with "- " (multiline, unstripped text)
# ---------------------------------------------------------------------------


def test_bullet_count_counts_matching_lines(mod):
    text = "- one\n- two\n- three\nnot a bullet"
    result = mod.check_score(text, ["bullet_count:3"])
    assert result["checks_passed"] == 1
    assert result["failed_checks"] == []


def test_bullet_count_mismatch_fails(mod):
    text = "- one\n- two"
    result = mod.check_score(text, ["bullet_count:3"])
    assert result["checks_passed"] == 0
    assert result["failed_checks"] == ["bullet_count:3"]


def test_bullet_count_requires_exact_dash_space_prefix(mod):
    # "-one" (no space) and "  - indented" (leading whitespace) do not match
    # the ^- anchor, so only true "- " lines at column 0 count.
    text = "-one\n  - indented\n- real"
    result = mod.check_score(text, ["bullet_count:1"])
    assert result["checks_passed"] == 1
    assert result["failed_checks"] == []


# ---------------------------------------------------------------------------
# numbered_count: counts lines like "1. " or "1) " (optionally indented)
# ---------------------------------------------------------------------------


def test_numbered_count_counts_matching_lines(mod):
    text = "1. one\n2) two\n  3. three\nnot numbered"
    result = mod.check_score(text, ["numbered_count:3"])
    assert result["checks_passed"] == 1
    assert result["failed_checks"] == []


def test_numbered_count_mismatch_fails(mod):
    text = "1. one\n2. two"
    result = mod.check_score(text, ["numbered_count:5"])
    assert result["checks_passed"] == 0
    assert result["failed_checks"] == ["numbered_count:5"]


# ---------------------------------------------------------------------------
# question_count: literal count of "?" characters in the raw (unstripped) text
# ---------------------------------------------------------------------------


def test_question_count_counts_question_marks(mod):
    result = mod.check_score("a? b? c?", ["question_count:3"])
    assert result["checks_passed"] == 1
    assert result["failed_checks"] == []


def test_question_count_mismatch_fails(mod):
    result = mod.check_score("a? b?", ["question_count:3"])
    assert result["checks_passed"] == 0
    assert result["failed_checks"] == ["question_count:3"]


# ---------------------------------------------------------------------------
# count_at_least: arg is "needle,n" -- rsplit on the LAST comma
# ---------------------------------------------------------------------------


def test_count_at_least_passes_when_count_meets_threshold(mod):
    text = "def test_a\ndef test_b\ndef test_a"
    result = mod.check_score(text, ["count_at_least:def test_,2"])
    assert result["checks_passed"] == 1
    assert result["failed_checks"] == []


def test_count_at_least_fails_when_below_threshold(mod):
    text = "def test_a"
    result = mod.check_score(text, ["count_at_least:def test_,2"])
    assert result["checks_passed"] == 0
    assert result["failed_checks"] == ["count_at_least:def test_,2"]


def test_count_at_least_needle_may_contain_commas_via_rsplit(mod):
    # arg.rsplit(",", 1) splits on the LAST comma only, so a needle
    # containing commas is preserved intact and only the trailing
    # number is treated as the threshold.
    text = "a,b,c and a,b,c again"
    result = mod.check_score(text, ["count_at_least:a,b,c,2"])
    assert result["checks_passed"] == 1
    assert result["failed_checks"] == []


# ---------------------------------------------------------------------------
# word_count: regex \b[\w'-]+\b applied to the STRIPPED text
# ---------------------------------------------------------------------------


def test_word_count_basic(mod):
    result = mod.check_score("one two three", ["word_count:3"])
    assert result["checks_passed"] == 1
    assert result["failed_checks"] == []


def test_word_count_treats_apostrophe_and_hyphen_as_word_chars(mod):
    # "it's" and "a-test" each count as one word under \b[\w'-]+\b
    result = mod.check_score("it's a-test here", ["word_count:3"])
    assert result["checks_passed"] == 1
    assert result["failed_checks"] == []


def test_word_count_ignores_leading_trailing_whitespace(mod):
    result = mod.check_score("   one two three   \n", ["word_count:3"])
    assert result["checks_passed"] == 1
    assert result["failed_checks"] == []


def test_word_count_mismatch_fails(mod):
    result = mod.check_score("one two", ["word_count:3"])
    assert result["checks_passed"] == 0
    assert result["failed_checks"] == ["word_count:3"]


# ---------------------------------------------------------------------------
# unknown/unsupported kind: always fails (ok stays False)
# ---------------------------------------------------------------------------


def test_unknown_check_kind_always_fails(mod):
    result = mod.check_score("anything", ["totally_unknown_kind:foo"])
    assert result["checks_passed"] == 0
    assert result["checks_total"] == 1
    assert result["score"] == 0.0
    assert result["failed_checks"] == ["totally_unknown_kind:foo"]


def test_check_with_no_colon_treated_as_kind_with_empty_arg(mod):
    # "partition(':')" on a check with no colon yields kind == the whole
    # string and arg == "" -- an unrecognized kind, so it fails.
    result = mod.check_score("anything", ["justakind"])
    assert result["checks_passed"] == 0
    assert result["failed_checks"] == ["justakind"]
