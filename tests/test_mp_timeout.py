"""Tests for the spawn-safe, killable subprocess timeout.

Uses only picklable stdlib callables (spawn requires the target's func/args be
picklable), so the child never needs to import the test module.
"""

import multiprocessing
import time

import pytest

from openrouter_testing.harness.mp_timeout import run_with_timeout


def test_returns_result():
    assert run_with_timeout(abs, args=(-42,)) == 42


def test_reraises_exception_from_func():
    with pytest.raises(ValueError):
        run_with_timeout(int, args=("not-a-number",))


def test_kills_overrunning_call_instead_of_waiting():
    # time.sleep(30) with a 0.5s budget: must raise ~immediately (the subprocess
    # is terminated), NOT block for the full 30s the way a thread-based version
    # would while the uninterruptible call runs to completion.
    start = time.monotonic()
    with pytest.raises(TimeoutError):
        run_with_timeout(time.sleep, args=(30,), timeout=0.5)
    elapsed = time.monotonic() - start
    assert elapsed < 10, f"took {elapsed:.1f}s -- it waited for the call instead of killing it"


def test_no_subprocess_leaks_after_timeout():
    # The whole point vs the thread version: an overrun leaves NOTHING running.
    run_with_timeout(time.sleep, args=(30,), timeout=0.5) if False else None
    with pytest.raises(TimeoutError):
        run_with_timeout(time.sleep, args=(30,), timeout=0.5)
    # the terminated child is reaped in run_with_timeout's finally
    assert multiprocessing.active_children() == []
