"""Tests for the Benchmark base orchestration (harness/benchmark.py).

A toy subclass proves run() wires the Runner from the override methods, streams
via the hooks, and flushes collected rows in a finally even when a soft stop or
an interrupt cuts the run short.
"""

from __future__ import annotations

from openrouter_testing.harness.benchmark import Benchmark, RunnerConfig


class ToyBenchmark(Benchmark):
    def __init__(self, jobs, *, cost=0.001, soft_stop=100.0, existing=None, run_one=None):
        self._jobs = jobs
        self._cost = cost
        self._soft_stop = soft_stop
        self._existing = existing or []
        self._run_one = run_one
        self.streamed = []
        self.progress = []
        self.written = None  # (rows, total_cost) captured by write_outputs

    def build_jobs(self):
        return self._jobs

    def run_one(self, job):
        if self._run_one is not None:
            return self._run_one(job)
        return {"id": job, "cost": self._cost, "status_error": None}

    def job_key(self, job):
        return job

    def row_key(self, row):
        return row["id"]

    def row_cost(self, row):
        return float(row.get("cost") or 0)

    def error_row(self, job, status_error):
        return {"id": job, "cost": 0.0, "status_error": status_error}

    def write_outputs(self, rows, total_cost):
        self.written = (list(rows), total_cost)

    def runner_config(self):
        return RunnerConfig(concurrency=1, soft_stop_usd=self._soft_stop, job_timeout_seconds=600.0)

    def on_row(self, row):
        self.streamed.append(row["id"])

    def on_progress(self, job, row, cost, running):
        self.progress.append((job, running))

    def stamp_row(self, row, job):
        row["stamped"] = True


def test_run_executes_all_jobs_and_flushes():
    bench = ToyBenchmark(["a", "b", "c"])
    rows = bench.run()
    assert {r["id"] for r in rows} == {"a", "b", "c"}
    assert bench.streamed == ["a", "b", "c"]           # on_row hook fired per row
    assert all(r["stamped"] for r in rows)             # stamp_row fired on every row
    assert bench.written is not None
    written_rows, total = bench.written
    assert len(written_rows) == 3
    assert abs(total - 0.003) < 1e-9                   # total recomputed from rows


def test_error_row_used_when_run_one_raises():
    def boom(job):
        raise RuntimeError("nope")
    bench = ToyBenchmark(["x"], run_one=boom)
    rows = bench.run()
    assert rows[0]["status_error"] == "RuntimeError('nope')"


def test_soft_stop_still_flushes_partial(monkeypatch):
    # each job costs 2.0, soft stop 5.0 -> stops after crossing, but write_outputs
    # must still have been called with the partial rows.
    bench = ToyBenchmark([f"j{i}" for i in range(20)], cost=2.0, soft_stop=5.0)
    rows = bench.run()
    assert bench.written is not None
    assert len(rows) == len(bench.written[0]) >= 3


def test_after_run_hook_runs_before_write_outputs():
    # after_run may mutate rows in place (e.g. a retry pass); write_outputs must
    # see the mutation, and after_run runs before the flush.
    order = []

    class WithAfter(ToyBenchmark):
        def after_run(self, rows):
            order.append("after_run")
            rows.append({"id": "extra", "cost": 0.01, "stamped": True})

        def write_outputs(self, rows, total_cost):
            order.append("write_outputs")
            super().write_outputs(rows, total_cost)

    bench = WithAfter(["a"])
    rows = bench.run()
    assert order == ["after_run", "write_outputs"]
    assert {r["id"] for r in rows} == {"a", "extra"}
    assert any(r["id"] == "extra" for r in bench.written[0])


def test_load_existing_rows_are_resumed_in_place():
    # an existing row for "a" with an old cost is replaced, not duplicated.
    class Resuming(ToyBenchmark):
        def load_existing(self):
            return [{"id": "a", "cost": 0.05, "status_error": "HTTP 429", "stamped": True}]
    bench = Resuming(["a"])
    rows = bench.run()
    assert len(rows) == 1
    assert rows[0]["status_error"] is None            # replaced with the fresh result
    assert abs(bench.written[1] - 0.001) < 1e-9       # old 0.05 not double counted
