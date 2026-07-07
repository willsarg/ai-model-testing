"""Unit tests for the shared concurrent scheduler (harness/runner.py).

These exercise the extracted loop in isolation with a fake run_one, proving the
same behaviors the noncyber main() integration test proves end-to-end: streaming,
in-place resume replacement (no double-counted cost), soft-stop, per-job timeout
(a stuck job never blocks the whole run), and exception -> error row.
"""

from __future__ import annotations

import threading
import time

from openrouter_testing.harness.runner import Runner, RunnerConfig


# job shape: (group, model, endpoint, task_id) -- the shared single-shot shape.
def job_key(job):
    return job


def row_key(row):
    return (row["group"], row["model"], row["endpoint"], row["task_id"])


def row_cost(row):
    return float(row.get("cost") or 0)


def error_row(job, status_error):
    g, m, e, t = job
    return {"group": g, "model": m, "endpoint": e, "task_id": t, "score": 0, "status_error": status_error}


def make_runner(run_one, on_row=None, config=None, stamp_row=None, on_progress=None):
    return Runner(
        run_one,
        job_key=job_key,
        row_key=row_key,
        row_cost=row_cost,
        error_row=error_row,
        on_row=on_row,
        on_progress=on_progress,
        stamp_row=stamp_row,
        config=config,
    )


def ok_row(job, cost=0.001):
    g, m, e, t = job
    return {"group": g, "model": m, "endpoint": e, "task_id": t, "score": 1.0,
            "status_error": None, "finish_reason": "stop", "cost": cost}


def test_all_jobs_run_and_stream():
    jobs = [("g", "m", "e", f"t{i}") for i in range(3)]
    streamed = []
    runner = make_runner(lambda job: ok_row(job), on_row=streamed.append)
    rows, total = runner.run(jobs)

    assert len(rows) == 3
    assert len(streamed) == 3
    assert {r["task_id"] for r in rows} == {"t0", "t1", "t2"}
    assert abs(total - 0.003) < 1e-9


def test_exception_becomes_error_row():
    jobs = [("g", "m", "e", "boom")]

    def run_one(job):
        raise RuntimeError("kaboom")

    rows, total = make_runner(run_one).run(jobs)
    assert len(rows) == 1
    assert rows[0]["status_error"] == "RuntimeError('kaboom')"
    assert rows[0]["score"] == 0
    assert total == 0


def test_resume_replaces_in_place_without_double_counting_cost():
    job = ("g", "m", "e", "t1")
    # An existing row for the same key with an old cost; the rerun succeeds with
    # a new cost. Row must be replaced (not appended), total must reflect only
    # the new cost, not old+new.
    existing = [{"group": "g", "model": "m", "endpoint": "e", "task_id": "t1",
                 "score": 0, "status_error": "HTTP 429", "cost": 0.05}]
    runner = make_runner(lambda j: ok_row(j, cost=0.002))
    rows, total = runner.run([job], existing_rows=existing)

    assert len(rows) == 1, "must replace the existing row, not append a duplicate"
    assert rows[0]["status_error"] is None
    assert abs(total - 0.002) < 1e-9, "old 0.05 cost must be subtracted, not retained"


def test_soft_stop_halts_submission():
    # Each job costs 2.0; soft stop at 5.0 -> after 3 jobs (total 6.0 >= 5.0)
    # no further jobs are submitted.
    jobs = [("g", "m", "e", f"t{i}") for i in range(20)]
    ran = []

    def run_one(job):
        ran.append(job)
        return ok_row(job, cost=2.0)

    cfg = RunnerConfig(concurrency=1, soft_stop_usd=5.0)
    rows, total = make_runner(run_one, config=cfg).run(jobs)

    assert len(ran) == 3, "should stop submitting once the soft-stop budget is crossed"
    assert total >= 5.0


def test_stamp_row_applied_to_every_row():
    jobs = [("g", "m", "e", "ok"), ("g", "m", "e", "bad")]

    def run_one(job):
        if job[3] == "bad":
            raise ValueError("x")
        return ok_row(job)

    def stamp(row, job):
        row["lane"] = "test-lane"

    rows, _ = make_runner(run_one, stamp_row=stamp).run(jobs)
    assert all(r["lane"] == "test-lane" for r in rows), "stamp must hit success AND error rows"


def test_stuck_job_times_out_without_blocking_the_run():
    """A job that never returns must not freeze the whole run: the scheduler
    gives up on it after job_timeout_seconds, records a timeout error row, and
    still completes the other job. Mirrors the noncyber main() timeout test."""
    release = threading.Event()

    def run_one(job):
        if job[3] == "stuck":
            # never released within the test; short cap so the abandoned worker
            # thread doesn't add real wall-clock to the test suite's teardown.
            release.wait(timeout=2)
            return ok_row(job)
        return ok_row(job)

    jobs = [("g", "m", "e", "stuck"), ("g", "m", "e", "fast")]
    cfg = RunnerConfig(concurrency=4, job_timeout_seconds=0.3)

    start = time.monotonic()
    rows, _ = make_runner(run_one, config=cfg).run(jobs)
    elapsed = time.monotonic() - start

    assert elapsed < 5.0, "must not block on the stuck job"
    by_task = {r["task_id"]: r for r in rows}
    assert by_task["fast"]["status_error"] is None
    assert by_task["stuck"]["status_error"] == "job_timeout_after_0s"


def test_wedged_worker_is_a_daemon_so_it_cannot_block_interpreter_exit():
    """The real-world hang this fixes: run() returns and the caller flushes, but
    a worker still stuck in a hung provider call keeps the PROCESS alive because
    non-daemon threads are join()ed at interpreter exit. Workers must be daemon
    threads (and never pooled), so a wedged call is abandoned at exit, not
    waited on. Asserts the fix at the mechanism level -- deterministically,
    without spawning a subprocess to time interpreter shutdown."""
    release = threading.Event()
    workers = []

    def run_one(job):
        workers.append(threading.current_thread())
        release.wait(30)  # genuinely wedged for the duration of the assertions
        return ok_row(job)

    cfg = RunnerConfig(concurrency=2, job_timeout_seconds=0.2)
    try:
        rows, _ = make_runner(run_one, config=cfg).run(
            [("g", "m", "e", "t0"), ("g", "m", "e", "t1")]
        )
        # run() returned despite both jobs being wedged past the timeout
        assert all("job_timeout" in r["status_error"] for r in rows)
        # the still-wedged workers are daemon threads -> neither the
        # concurrent.futures atexit handler nor threading._shutdown() will join
        # them, so the process can exit even while they are stuck.
        assert workers, "run_one should have started on worker threads"
        assert all(w.is_alive() for w in workers), "workers must be genuinely wedged"
        assert all(w.daemon for w in workers), "wedged workers must be daemon threads"
    finally:
        release.set()
        for w in workers:
            w.join(5)


def test_run_one_is_looked_up_live_so_it_can_be_swapped():
    jobs = [("g", "m", "e", "t1")]
    runner = make_runner(lambda j: ok_row(j, cost=0.001))
    # swap after construction -- the Runner must honor the new callable.
    runner.run_one = lambda j: {**error_row(j, "swapped"), "cost": 0}
    rows, _ = runner.run(jobs)
    assert rows[0]["status_error"] == "swapped"
