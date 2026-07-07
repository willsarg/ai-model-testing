"""The one concurrent job scheduler for the benchmark suite.

Extracted verbatim (behavior-for-behavior) from the non-cyber matrix harness's
``main()`` loop, which was the only harness that had the fully-hardened version:
per-provider concurrency, a per-job timeout that a stuck provider can't defeat,
row streaming as calls complete, in-place replacement of resumed rows, and a
soft-stop budget cap. The deepseek sweep, for instance, had the streaming and
soft-stop but NOT the job timeout -- exactly the kind of drift this consolidation
removes: every harness now shares this one loop instead of each re-deriving it.

The Runner owns *orchestration only*. It is deliberately ignorant of:
- how a job is executed (``run_one(job) -> row`` is injected; the caller keeps
  its own per-provider semaphore / token clamping / API call inside there),
- how a job or row is identified, costed, or turned into an error row,
- where rows are streamed or printed (``on_row`` / ``on_progress`` callbacks).

That keeps the scheduler generic across single-shot and agentic benchmarks while
the varying parts stay with the benchmark that owns them.
"""

from __future__ import annotations

import concurrent.futures
import threading
import time
from dataclasses import dataclass
from typing import Any, Callable, Optional


@dataclass
class RunnerConfig:
    concurrency: int = 4
    soft_stop_usd: float = 5.0
    job_timeout_seconds: float = 600.0


class Runner:
    def __init__(
        self,
        run_one: Callable[[Any], dict],
        *,
        job_key: Callable[[Any], tuple],
        row_key: Callable[[dict], tuple],
        row_cost: Callable[[dict], float],
        error_row: Callable[[Any, str], dict],
        on_row: Optional[Callable[[dict], None]] = None,
        on_progress: Optional[Callable[[Any, dict, float, float], None]] = None,
        stamp_row: Optional[Callable[[dict, Any], None]] = None,
        config: Optional[RunnerConfig] = None,
    ):
        # run_one is looked up through this attribute on every call, so a test
        # (or a harness) that swaps it after construction is honored -- mirrors
        # how the harnesses monkeypatch their module-global run_job.
        self.run_one = run_one
        self.job_key = job_key
        self.row_key = row_key
        self.row_cost = row_cost
        self.error_row = error_row
        self.on_row = on_row
        self.on_progress = on_progress
        self.stamp_row = stamp_row
        self.config = config or RunnerConfig()

    def run(self, jobs, existing_rows=None):
        """Execute ``jobs`` concurrently, streaming each result. ``existing_rows``
        are prior rows to replace-in-place when a job's key matches (resume);
        they also seed the running cost total. Returns ``(rows, total_cost)``.

        ``jobs`` must already be filtered to what needs running -- resume
        *filtering* (which jobs to skip) stays with the caller because it is
        coupled to how the caller builds and orders its job list; the Runner
        only handles resume *replacement* of the rows it is given.

        ``existing_rows`` is mutated IN PLACE (appended to / replaced within) and
        also returned, so a caller that keeps a reference can still flush the
        rows collected so far in a ``finally`` even if this ever raised -- the
        soft-stop-safety guarantee the harnesses depend on.
        """
        cfg = self.config
        rows = existing_rows if existing_rows is not None else []
        row_index = {self.row_key(row): idx for idx, row in enumerate(rows)}
        total = sum(self.row_cost(row) for row in rows)

        write_lock = threading.Lock()
        next_job = 0
        futures: dict = {}
        submitted_at: dict = {}
        # The poll interval must never exceed the timeout itself, or a timed-out
        # job wouldn't be noticed until the NEXT poll boundary -- negligible for
        # the 600s default, a real gap for any timeout smaller than 5s.
        poll_interval_seconds = min(5.0, max(cfg.job_timeout_seconds, 0.1))

        # Each job runs on its OWN daemon thread backed by a standalone Future --
        # deliberately NOT a ThreadPoolExecutor. A pool's worker threads are
        # non-daemon and get join()ed at interpreter exit by BOTH
        # concurrent.futures' atexit handler and the interpreter's own
        # threading._shutdown(), so a single worker wedged in a hung provider
        # call blocks the whole PROCESS from exiting -- after run() has already
        # returned and the caller has flushed its outputs. shutdown(wait=False)
        # does NOT prevent that join (verified: a process waits the full runtime
        # of a shutdown(wait=False)'d worker). This is precisely the "run
        # finished writing, then sat alive at 0% CPU until manually killed" hang.
        # Daemon threads are the right primitive for work we already treat as
        # abandonable via job_timeout: the runtime drops them at exit instead of
        # waiting. Safe because a timed-out job's result is discarded anyway (its
        # row is recorded as a timeout) and workers never touch disk -- every row
        # write happens on this main thread under write_lock.
        def submit_one(job):
            fut: concurrent.futures.Future = concurrent.futures.Future()

            def work():
                if not fut.set_running_or_notify_cancel():  # pragma: no cover - never cancelled here
                    return
                try:
                    fut.set_result(self.run_one(job))
                except BaseException as exc:  # noqa: BLE001 - surfaced via .result()
                    fut.set_exception(exc)

            threading.Thread(target=work, name="benchmark-worker", daemon=True).start()
            return fut

        def submit_more():
            nonlocal next_job
            while next_job < len(jobs) and len(futures) < cfg.concurrency and total < cfg.soft_stop_usd:
                job = jobs[next_job]
                next_job += 1
                future = submit_one(job)
                futures[future] = job
                submitted_at[future] = time.monotonic()

        try:
            submit_more()
            while futures:
                done, _ = concurrent.futures.wait(
                    futures, timeout=poll_interval_seconds, return_when=concurrent.futures.FIRST_COMPLETED
                )
                now = time.monotonic()
                # A daemon worker running a genuinely stuck call can't be forcibly
                # killed; future.cancel() is a no-op once it has started. Giving
                # up on the FUTURE (not the thread) frees the scheduler to keep
                # working -- and because each job gets a fresh thread, an
                # abandoned one never holds a worker slot the way a pooled thread
                # would, so effective concurrency holds even as calls wedge.
                timed_out = [
                    f for f in futures
                    if f not in done and now - submitted_at.get(f, now) > cfg.job_timeout_seconds
                ]
                for future in done | set(timed_out):
                    job = futures.pop(future)
                    submitted_at.pop(future, None)
                    if future in done:
                        try:
                            row = future.result()
                        except Exception as exc:
                            row = self.error_row(job, repr(exc))
                    else:
                        row = self.error_row(job, f"job_timeout_after_{cfg.job_timeout_seconds:.0f}s")
                    if self.stamp_row is not None:
                        self.stamp_row(row, job)
                    key = self.job_key(job)
                    cost = self.row_cost(row)
                    with write_lock:
                        if key in row_index:
                            total -= self.row_cost(rows[row_index[key]])
                            rows[row_index[key]] = row
                        else:
                            row_index[key] = len(rows)
                            rows.append(row)
                        if self.on_row is not None:
                            self.on_row(row)
                        total += cost
                    if self.on_progress is not None:
                        self.on_progress(job, row, cost, total)
                submit_more()
                if total >= cfg.soft_stop_usd and not futures:
                    break
        except KeyboardInterrupt:  # pragma: no cover - interactive Ctrl-C only
            # Fall through so already-streamed rows are still returned to the
            # caller for its final flush. There is no executor to shut down --
            # the daemon workers are abandoned and reaped by the interpreter at
            # exit, so a wedged call can never hold the process open.
            pass
        return rows, total
