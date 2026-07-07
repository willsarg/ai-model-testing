"""Spawn-safe, killable timeout for uninterruptible CPU-bound calls (sympy).

Some work has no cancellation point: ``sympy.simplify`` on a pathological
expression spins in pure-Python/C loops that can't be interrupted from Python.
Running it in a *thread* means a timeout can't stop it — the thread leaks and
keeps spinning a core, holding the GIL between yields and starving every other
thread (observed: a 0.9s SQLite import stretched to 17 minutes behind a leaked
sympy thread). A *subprocess* can be killed.

We use the ``spawn`` start method (macOS default; ``fork`` after threads can
deadlock, and scoring runs inside worker threads) with a MODULE-LEVEL worker so
the target is picklable under spawn — a local-closure worker is what broke the
upstream ``multiprocessing`` version here in the first place. ``func`` and
``args`` must be picklable, which the sole caller satisfies (``is_equiv`` passes
``sympy.simplify`` and a sympy expression).
"""

from __future__ import annotations

import multiprocessing
from queue import Empty
from typing import Any, Callable


def _worker(queue, func: Callable, args: tuple) -> None:
    """Runs in the child process; reports ``(True, result)`` or ``(False, exc)``."""
    try:
        queue.put((True, func(*args)))
    except Exception as exc:  # noqa: BLE001 - surfaced to the parent below
        queue.put((False, exc))


def run_with_timeout(func: Callable, args: tuple = (), timeout: float = 8) -> Any:
    """Run ``func(*args)`` in a spawned subprocess, killing it if it overruns.

    Returns the result, re-raises any exception ``func`` raised, or raises
    ``TimeoutError`` if it overran ``timeout`` seconds — in which case the
    subprocess is terminated, so no work leaks past the deadline.
    """
    ctx = multiprocessing.get_context("spawn")
    queue = ctx.Queue()
    proc = ctx.Process(target=_worker, args=(queue, func, args), daemon=True)
    proc.start()
    try:
        proc.join(timeout)
        if proc.is_alive():
            proc.terminate()
            proc.join()
            raise TimeoutError("Operation timed out")
        try:
            ok, value = queue.get(timeout=5)
        except Empty:  # pragma: no cover - child crash without a result
            # child exited without a result (crash/segfault) -> timeout-class
            # failure rather than blocking forever on an empty queue.
            raise TimeoutError("subprocess produced no result")
        if ok:
            return value
        raise value
    finally:
        queue.close()
        if proc.is_alive():  # pragma: no cover - already joined above in normal paths
            proc.kill()
            proc.join()
