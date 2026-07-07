"""Pins endpoint-cap logic in the package and that noncyber re-exports it.

catalog.py is the single home for per-endpoint capability data (starting with
the completion-token cap). If a harness re-adds a local copy of these helpers,
the identity check fails -- catching the drift that the relocation prevents.
"""

import importlib.util
from pathlib import Path

import pytest

from openrouter_testing import catalog

NONCYBER_PATH = Path(
    "/Users/will/Documents/Github/local/openrouter_testing/src/openrouter_testing/benchmarks/noncyber_security_top10_benchmark.py"
)


@pytest.fixture(scope="module")
def noncyber():
    spec = importlib.util.spec_from_file_location("noncyber_catalog_test", NONCYBER_PATH)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_effective_max_tokens_clamps_to_cap():
    caps = {("some/model", "together/fp8"): 2048}
    assert catalog.effective_max_tokens(6000, caps, "some/model", "together/fp8") == 2048


def test_effective_max_tokens_default_when_no_cap():
    assert catalog.effective_max_tokens(6000, {}, "m", "e") == 6000


def test_effective_max_tokens_never_raises_above_requested():
    # a cap higher than the request must not inflate the request
    caps = {("m", "e"): 100000}
    assert catalog.effective_max_tokens(1800, caps, "m", "e") == 1800


def test_load_endpoint_caps_empty_without_db():
    assert catalog.load_endpoint_caps("", [("g", "m", "e")]) == {}


def test_noncyber_reexports_are_the_same_objects(noncyber):
    assert noncyber.effective_max_tokens is catalog.effective_max_tokens
    assert noncyber.load_endpoint_caps is catalog.load_endpoint_caps
