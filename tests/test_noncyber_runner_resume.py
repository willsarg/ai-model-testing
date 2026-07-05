"""Regression tests for the resumable non-cyber matrix runner."""

from __future__ import annotations

import importlib.util
from pathlib import Path


MODULE_PATH = Path(
    "/Users/will/Documents/Github/local/openrouter_testing/benchmarks/2026-07-05/"
    "noncyber_security_top10_benchmark.py"
)


def load_module():
    spec = importlib.util.spec_from_file_location("noncyber_security_top10_benchmark", MODULE_PATH)
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


def test_stop_row_with_output_is_done():
    mod = load_module()

    assert mod.is_row_done({"status_error": None, "output_text": "ok", "finish_reason": "stop"})


def test_length_row_is_not_done():
    mod = load_module()

    assert not mod.is_row_done({"status_error": None, "output_text": "partial", "finish_reason": "length"})


def test_retryable_error_is_not_done():
    mod = load_module()

    assert not mod.is_row_done({"status_error": "HTTP 429", "finish_reason": None})


def test_nonretryable_error_is_done():
    mod = load_module()

    assert mod.is_row_done({"status_error": "HTTP 404", "finish_reason": None})
