"""Tests for the auto-retry logic in the DeepSeek Flash parameter sweep.

That module lives in a directory whose name is not a valid Python identifier
(digits/hyphens), so it is loaded directly from its absolute path via
importlib, same pattern as tests/test_check_score.py. Module import must not
touch the network -- it only defines functions/classes/constants; main() is
never called.
"""

import importlib.util
from pathlib import Path

import pytest

MODULE_PATH = Path(
    "/Users/will/Documents/Github/local/openrouter_testing/benchmarks/2026-07-05/deepseek_flash_parameter_sweep.py"
)


@pytest.fixture(scope="module")
def mod():
    spec = importlib.util.spec_from_file_location("deepseek_flash_parameter_sweep_202607", MODULE_PATH)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_module_loads_without_network(mod):
    assert hasattr(mod, "is_retry_worthy")


# ---------------------------------------------------------------------------
# is_retry_worthy
# ---------------------------------------------------------------------------


def test_no_error_is_not_retry_worthy(mod):
    assert mod.is_retry_worthy(None) is False
    assert mod.is_retry_worthy("") is False


def test_http_429_is_retry_worthy(mod):
    assert mod.is_retry_worthy("HTTP 429") is True


def test_http_5xx_is_retry_worthy(mod):
    for code in (500, 502, 503, 504, 599):
        assert mod.is_retry_worthy(f"HTTP {code}") is True


def test_http_4xx_other_than_429_is_not_retry_worthy(mod):
    for code in (400, 401, 403, 404, 422):
        assert mod.is_retry_worthy(f"HTTP {code}") is False


def test_malformed_http_status_defaults_to_retry_worthy(mod):
    # Can't parse a code out of it -- default to retrying rather than silently
    # dropping a possibly-transient failure.
    assert mod.is_retry_worthy("HTTP") is True


def test_non_http_transport_error_is_retry_worthy(mod):
    assert mod.is_retry_worthy("TimeoutError('timed out')") is True
    assert mod.is_retry_worthy("ConnectionResetError()") is True
