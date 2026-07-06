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
