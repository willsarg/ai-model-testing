"""Pins that scoring lives in the package and the harness merely re-exports it.

The whole point of relocating Task/TASKS/CACHE_TASK/check_score into
``openrouter_testing.scoring`` is that there is exactly ONE definition. If a
future edit re-adds a local copy inside openrouter_benchmark.py, these identity
checks fail -- catching the drift that previously let the finish_reason /
contains_all bugs live in one harness and not its siblings.
"""

import importlib.util
from pathlib import Path

import pytest

from openrouter_testing import scoring

HARNESS_PATH = Path(
    "/Users/will/Documents/Github/local/openrouter_testing/benchmarks/2026-07-05/openrouter_benchmark.py"
)


@pytest.fixture(scope="module")
def bench():
    spec = importlib.util.spec_from_file_location("openrouter_benchmark_scoring_test", HARNESS_PATH)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_package_exposes_scoring_symbols():
    assert scoring.Task is not None
    assert len(scoring.TASKS) == 12
    assert scoring.CACHE_TASK.task_id == "cache_probe"
    assert callable(scoring.check_score)


def test_harness_reexports_are_the_same_objects(bench):
    # not just equal -- the SAME object, i.e. a re-export, not a second copy.
    assert bench.Task is scoring.Task
    assert bench.TASKS is scoring.TASKS
    assert bench.CACHE_TASK is scoring.CACHE_TASK
    assert bench.check_score is scoring.check_score
