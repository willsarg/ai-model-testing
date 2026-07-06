"""The base benchmark class: the one place the Runner is wired and outputs are
flushed, so a new benchmark is written by subclassing and overriding, not by
re-deriving the orchestration.

Everything a benchmark actually varies -- its jobs, how one job is executed, how
a row is identified/costed, and where results are written -- is an override
point here. Everything shared -- constructing the Runner with those callbacks,
running it, and flushing collected rows even on a soft stop or interrupt -- lives
in ``run()``.

There is deliberately no separate SingleShot/Agentic subclass: the only thing
that differs between a single-shot benchmark and a multi-turn agentic one is what
``run_one`` does (call the model once and score it, vs. drive
``harness.agentic.run_tool_loop``). Both are just an override of the same method,
so a rename would be ceremony, not structure. See the two patterns in
``run_one``'s docstring.
"""

from __future__ import annotations

from abc import ABC, abstractmethod

from openrouter_testing.harness.runner import Runner, RunnerConfig


class Benchmark(ABC):
    """Subclass this and implement the abstract methods. ``main()`` then reduces
    to ``MyBenchmark(args).run()``.

    The lifecycle ``run()`` drives:
      1. seed prior rows via ``load_existing`` (resume; default none),
      2. build the job list via ``build_jobs``,
      3. run them through the shared Runner, wiring ``run_one`` /
         ``job_key`` / ``row_key`` / ``row_cost`` / ``error_row`` and the
         optional ``on_row`` / ``on_progress`` / ``stamp_row`` hooks,
      4. in a ``finally``, flush whatever rows were collected via
         ``write_outputs`` -- so a soft stop or Ctrl-C still persists partial
         results (the Runner mutates the row list in place and catches
         KeyboardInterrupt, so this sees the progress so far).
    """

    # --- required overrides ---------------------------------------------------

    @abstractmethod
    def build_jobs(self):
        """Return the list of jobs to run (already filtered for resume)."""

    @abstractmethod
    def run_one(self, job):
        """Execute one job and return its result row.

        Single-shot pattern: call the model once, score the text, build the row.
        Agentic pattern: ``run = run_tool_loop(base_url, task, call_turn)`` then
        build the row from ``run``. Either way this is the ONE method that makes
        a benchmark single-shot or multi-turn; there is no other distinction.
        Any per-provider semaphore / token clamping lives in here (the Runner is
        ignorant of it), which is also why this stays the monkeypatch seam.
        """

    @abstractmethod
    def job_key(self, job):
        """A hashable identity for a job, used to replace a resumed row."""

    @abstractmethod
    def row_key(self, row):
        """The same identity derived from a result row."""

    @abstractmethod
    def row_cost(self, row):
        """The USD cost recorded on a row (drives the soft-stop total)."""

    @abstractmethod
    def error_row(self, job, status_error):
        """Build a minimal result row for a job that raised or timed out."""

    @abstractmethod
    def write_outputs(self, rows, total_cost):
        """Persist the collected rows (JSONL/TSV/SQLite/markdown, as the
        benchmark sees fit). Called in a ``finally`` with the rows so far."""

    @abstractmethod
    def runner_config(self):
        """Return the RunnerConfig (concurrency, soft-stop, job timeout)."""

    # --- optional hooks (safe no-op defaults) ---------------------------------

    def load_existing(self):
        """Prior rows to resume from; the Runner replaces matching keys in
        place. Default: a fresh run with no prior rows."""
        return []

    def on_row(self, row):
        """Called under the Runner's lock as each row is finalized -- override
        to stream to disk. Default: no-op (write only at the end)."""

    def on_progress(self, job, row, cost, running):
        """Called after each row for progress reporting. Default: no-op."""

    def stamp_row(self, row, job):
        """Called to stamp every row (success and error) before it is stored --
        e.g. a benchmark_lane tag. Default: no-op."""

    def after_run(self, rows):
        """Called after the Runner finishes but before ``write_outputs`` flushes
        (both inside the same guard, so an interrupt still flushes). Override to
        do extra work on the collected rows first -- e.g. a second-pass retry of
        transient failures, mutating ``rows`` in place. Default: no-op."""

    # --- orchestration --------------------------------------------------------

    def run(self):
        rows = self.load_existing()
        runner = Runner(
            self.run_one,
            job_key=self.job_key,
            row_key=self.row_key,
            row_cost=self.row_cost,
            error_row=self.error_row,
            on_row=self.on_row,
            on_progress=self.on_progress,
            stamp_row=self.stamp_row,
            config=self.runner_config(),
        )
        try:
            rows, _total = runner.run(self.build_jobs(), existing_rows=rows)
            self.after_run(rows)
        finally:
            if rows:
                # Recompute the total from the flushed rows so it is correct
                # regardless of where the run stopped.
                self.write_outputs(rows, sum(self.row_cost(row) for row in rows))
        return rows


__all__ = ["Benchmark", "RunnerConfig"]
