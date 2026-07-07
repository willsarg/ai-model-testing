#!/usr/bin/env python3
"""LiveBench harness — objective, contamination-resistant tasks scored by
LiveBench's *own* ``process_results`` functions, run through OpenRouter with the
same provider-pinned routing, row streaming, and resume as the other harnesses.

Coding is DELIBERATELY unsupported. LiveBench's coding + agentic-coding
evaluation needs Docker and pulls up to ~150 GB of images. This harness never
imports ``livebench.process_results.coding`` (so that dependency graph and the
Docker path are unreachable, not merely unused), and requesting the ``coding``
category is a hard error. Every other category (reasoning / math / data_analysis
/ language / instruction_following) scores locally with no execution sandbox.

The scoring dispatch below is a faithful port of LiveBench's own
``gen_ground_truth_judgment.play_a_match_gt`` minus the coding branch, so a score
here matches what LiveBench itself would assign.

Attribution
-----------
Portions of this file (the ``score_livebench`` dispatch and the LaTeX-equivalence
tie-breaker prompt) are adapted from LiveBench (https://github.com/livebench/livebench),
Copyright the LiveBench authors, licensed under the Apache License, Version 2.0.
Changes were made: the dispatch is reimplemented against this repo's row format,
the coding branch is removed, and the AMPS_Hard tie-breaker is rerouted through
OpenRouter. See ``THIRD_PARTY_NOTICES.md`` at the repo root. SPDX: Apache-2.0.
"""
import argparse
import csv
import json
import re
import statistics
import threading
from collections import defaultdict
from pathlib import Path

from openrouter_testing.config import ARTIFACTS_DIR, DEFAULT_DB_PATH, load_project_env
from openrouter_testing.harness.benchmark import Benchmark, RunnerConfig
from openrouter_testing.harness.reporting import import_sqlite, read_jsonl, write_jsonl  # noqa: F401
from openrouter_testing.openrouter_client import chat_text, is_retry_worthy, make_client, send_chat

# LiveBench scorers -- NON-CODING ONLY. Importing coding.utils would pull in the
# agentic code runner / Docker client; leaving it out keeps that path unreachable.
from livebench.process_results.data_analysis.cta.utils import cta_process_results
from livebench.process_results.data_analysis.tablereformat.utils import table_process_results
from livebench.process_results.data_analysis.tablejoin.utils import joinmap_process_results
from livebench.process_results.data_analysis.consecutive_events.utils import consecutive_events_process_results
from livebench.process_results.math.math_competitions.utils import mathcontest_process_results, aime_process_results
from livebench.process_results.math.olympiad.utils import proof_rearrangement_process_results
from livebench.process_results.math.AMPS_Hard.utils import amps_hard_process_results
import livebench.process_results.math.AMPS_Hard.utils as _amps_utils
from livebench.process_results.math.integrals_with_game.utils import integrals_with_game_process_results
from livebench.process_results.reasoning.web_of_lies_v2.utils import web_of_lies_process_results
from livebench.process_results.reasoning.web_of_lies_v3.utils import web_of_lies_v3_process_results
from livebench.process_results.reasoning.house_traversal.utils import house_traversal_process_results
from livebench.process_results.reasoning.zebra_puzzle.utils import get_zebra_puzzle_evaluator
from livebench.process_results.reasoning.spatial.utils import spatial_process_results
from livebench.process_results.reasoning.theory_of_mind.utils import theory_of_mind_process_results
from livebench.process_results.reasoning.logic_with_navigation.utils import logic_with_navigation_process_results
from livebench.process_results.reasoning.sudoku.utils import sudoku_process_results
from livebench.process_results.writing.typos.utils import typos_process_results
from livebench.process_results.writing.connections.utils import get_connections_puzzle_evaluator
from livebench.process_results.writing.plot_unscrambling.utils import plot_unscrambling_process_results
# instruction_following is imported lazily inside score_livebench: its scorer pulls
# a fragile chain (syllapy -> pkg_resources) that must not gate the other categories.

BASE = ARTIFACTS_DIR / "2026-07-05"
LANE_PREFIX = "livebench"
# Categories that require Docker / a code-execution sandbox. Unsupported here.
DISABLED_CATEGORIES = {"coding"}
THINK_TAG = re.compile(r"<think>.*?</think>", re.DOTALL)

# LiveBench's AMPS_Hard math scorer falls back to an LLM (a direct OpenAI call)
# to judge LaTeX equivalence when its sympy check is inconclusive. That is the
# ONLY code path in the categories we score that would reach a service other
# than OpenRouter + HuggingFace. We monkeypatch that fallback to route through
# openrouter_client instead, so math scoring makes no call outside OpenRouter
# (and honors the repo rule that every OpenRouter call goes through that client).
AMPS_TIEBREAK_MODEL = "openai/gpt-5-mini"
_tiebreak_client = None


def _openrouter_latex_equiv(x1, x2):
    """OpenRouter-routed replacement for AMPS_Hard's ``is_equiv_llm``. Mirrors
    LiveBench's own prompt and "starts with yes" parse. A failed call raises so a
    broken tie-breaker is recorded as an eval_error rather than a silent wrong
    answer -- matching the upstream author's stated intent."""
    global _tiebreak_client
    if _tiebreak_client is None:
        _tiebreak_client = make_client()
    prompt = (
        "Are these latex expressions equivalent or negatives of each other. "
        f'Reply yes or no: \n "{x1}" and "{x2}"'
    )
    data, _elapsed, err = send_chat(
        _tiebreak_client, model=AMPS_TIEBREAK_MODEL,
        messages=[{"role": "user", "content": prompt}],
        temperature=0, max_tokens=1024,
    )
    if err:
        raise RuntimeError(f"OpenRouter LaTeX tie-breaker failed: {err}")
    return strip_think(chat_text(data)).strip().lower().startswith("yes")


# Installed at import so any AMPS_Hard scoring uses the OpenRouter-routed version.
_amps_utils.is_equiv_llm = _openrouter_latex_equiv


def _threaded_run_with_timeout(func, args=(), timeout=8):
    """Thread-based replacement for AMPS_Hard's ``run_with_timeout``. The upstream
    version launches a ``multiprocessing.Process`` whose target is a local closure,
    which can't be pickled under macOS's default 'spawn' start method -- so its
    sympy equivalence check raised on every call and silently deflated AMPS_Hard
    scores. A thread can't be hard-killed, so a genuinely hung sympy call leaks an
    abandoned daemon thread (the same pragmatic tradeoff the Runner makes for a
    stuck job), but the common case now returns correctly. Forking instead would
    risk a fork-after-threads deadlock, since scoring runs inside worker threads."""
    import queue as _queue
    result_q = _queue.Queue()

    def worker():
        try:
            result_q.put((True, func(*args)))
        except Exception as exc:  # noqa: BLE001 - surfaced to the caller below
            result_q.put((False, exc))

    thread = threading.Thread(target=worker, daemon=True)
    thread.start()
    thread.join(timeout)
    if thread.is_alive():
        raise TimeoutError("Operation timed out")
    ok, value = result_q.get()
    if ok:
        return value
    raise value


_amps_utils.run_with_timeout = _threaded_run_with_timeout


def strip_think(text):
    """Match LiveBench's answer prep: drop <think>...</think> before scoring."""
    return THINK_TAG.sub("", text or "")


def score_livebench(question, llm_answer, debug=False):
    """Faithful port of LiveBench's ``play_a_match_gt`` scoring dispatch, minus
    the coding branch. Returns ``(score, category, eval_error)``. A coding task
    (or any unknown task) returns an ``eval_error`` rather than scoring, and no
    coding scorer is ever imported or called."""
    task = question["task"]
    task_or_subtask = question.get("subtask") or question["task"]
    question_text = question["turns"][0]
    ground_truth = question.get("ground_truth")
    llm_answer = strip_think(llm_answer)
    splits = task_or_subtask.split("_")
    score = 0
    category = None
    try:
        if question.get("category") == "instruction_following":
            from livebench.process_results.instruction_following.utils import ifbench_process_results
            score = ifbench_process_results(question, llm_answer, debug)
            category = "instruction_following"
        elif len(splits) > 0 and (splits[0] in ["amc", "smc", "aime", "imo", "usamo"]
                                  or (len(splits) > 1 and splits[1] == "amc")):
            category = "math"
            if splits[0] in ["amc", "smc"] or (len(splits) > 1 and splits[1] == "amc"):
                score = mathcontest_process_results(ground_truth, llm_answer, question_text, debug)
            elif splits[0] == "aime":
                score = aime_process_results(ground_truth, llm_answer, debug)
            elif splits[0] in ["imo", "usamo"]:
                score = proof_rearrangement_process_results(ground_truth, llm_answer, edit_distance=True, debug=debug)
        elif task_or_subtask == "cta":
            score = cta_process_results(ground_truth, llm_answer, debug); category = "data_analysis"
        elif task_or_subtask == "tablereformat":
            version = "v2" if question["livebench_release_date"] >= "2025-04-25" else "v1"
            score = table_process_results(question_text, ground_truth, llm_answer, version, debug); category = "data_analysis"
        elif task_or_subtask == "tablejoin":
            score = joinmap_process_results(question_text, ground_truth, llm_answer, debug); category = "data_analysis"
        elif task_or_subtask == "consecutive_events":
            score = consecutive_events_process_results(ground_truth, llm_answer, debug); category = "data_analysis"
        elif "amps_hard" in task_or_subtask or "amps_hard" in task:
            score = amps_hard_process_results(ground_truth, llm_answer, debug); category = "math"
        elif task_or_subtask == "integrals_with_game":
            score = integrals_with_game_process_results(ground_truth, llm_answer, debug); category = "math"
        elif task_or_subtask == "web_of_lies_v2":
            score = web_of_lies_process_results(ground_truth, llm_answer, debug); category = "reasoning"
        elif task_or_subtask == "web_of_lies_v3":
            score = web_of_lies_v3_process_results(ground_truth, llm_answer, debug); category = "reasoning"
        elif task_or_subtask == "house_traversal":
            score = house_traversal_process_results(ground_truth, llm_answer, debug); category = "reasoning"
        elif "zebra_puzzle" in task_or_subtask:
            score = get_zebra_puzzle_evaluator(question["livebench_release_date"])(ground_truth, llm_answer, debug); category = "reasoning"
        elif task_or_subtask == "spatial":
            score = spatial_process_results(ground_truth, llm_answer, debug); category = "reasoning"
        elif task_or_subtask == "theory_of_mind":
            score = theory_of_mind_process_results(ground_truth, llm_answer, debug); category = "reasoning"
        elif task_or_subtask == "logic_with_navigation":
            score = logic_with_navigation_process_results(ground_truth, llm_answer, debug); category = "reasoning"
        elif task_or_subtask == "sudoku":
            score = sudoku_process_results(ground_truth, llm_answer, debug); category = "reasoning"
        elif task_or_subtask == "typos":
            score = typos_process_results(ground_truth, llm_answer, debug); category = "language"
        elif task_or_subtask == "connections":
            score = get_connections_puzzle_evaluator(question["livebench_release_date"])(ground_truth, llm_answer, debug); category = "language"
        elif task_or_subtask == "plot_unscrambling":
            score = plot_unscrambling_process_results(ground_truth, llm_answer, debug); category = "language"
        else:
            # Coding tasks and anything unknown land here -- deliberately unscored.
            return 0.0, question.get("category", task), f"unsupported task (coding disabled): {task_or_subtask}"
    except Exception as exc:  # noqa: BLE001 - scoring failures recorded, not raised
        return 0.0, category or question.get("category", task), f"{type(exc).__name__}: {exc}"
    return float(score), category, None


def _release_str(value):
    # HF stores livebench_release_date as a datetime; LiveBench scorers compare
    # it as a "YYYY-MM-DD" string, so normalize on load.
    return str(value)[:10] if value is not None else ""


def load_livebench_questions(categories, releases, max_per_task):
    from livebench.common import get_hf_dataset
    questions = []
    for category in categories:
        if category in DISABLED_CATEGORIES:
            raise SystemExit(f"Category '{category}' is disabled (needs Docker / ~150GB images).")
        rows = [dict(item) for item in get_hf_dataset(category)]
        for question in rows:
            question["livebench_release_date"] = _release_str(question.get("livebench_release_date"))
        # active questions only: a set livebench_removal_date means retired
        rows = [q for q in rows if not str(q.get("livebench_removal_date") or "").strip()]
        if releases:
            rows = [q for q in rows if q["livebench_release_date"] in releases]
        if max_per_task:
            by_task = defaultdict(list)
            for q in rows:
                by_task[q["task"]].append(q)
            rows = [q for task in by_task for q in by_task[task][:max_per_task]]
        questions.extend(rows)
    return questions


def parse_route(value):
    parts = value.split(":", 2)
    if len(parts) != 3:
        raise argparse.ArgumentTypeError(f"Invalid route {value!r}; expected group:model:endpoint")
    return tuple(parts)


def append_jsonl(path, row):
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")


def row_key(row):
    return (row.get("model_group"), row.get("requested_model"), row.get("endpoint"), row.get("task_id"))


def row_cost(row):
    return float(row.get("total_cost") or 0)


def is_row_done(row):
    """Retry-aware resume: a scored row (any status but a transient failure) is
    done; a row that failed only on a transient error (429/5xx/transport) is left
    un-done so a plain re-run retries it -- matches the other harnesses."""
    err = row.get("status_error")
    if err:
        return not is_retry_worthy(err)
    return "score" in row


def call_model(client, model, endpoint, prompt, max_tokens, reasoning_effort=None, attempts=4):
    extra = {}
    if reasoning_effort:
        # Reasoning models (e.g. deepseek-v4-flash) default to verbose traces that
        # blow past max_tokens and dominate wall-clock; capping effort cuts token
        # volume at the source -- faster calls AND less truncation.
        extra["reasoning"] = {"effort": reasoning_effort}
    data, elapsed, err = send_chat(
        client,
        model=model,
        messages=[{"role": "user", "content": prompt}],
        max_tokens=max_tokens,
        temperature=0,
        provider={"order": [endpoint], "allow_fallbacks": False, "zdr": True},
        attempts=attempts,
        **extra,
    )
    usage = data.get("usage") or {}
    choice = (data.get("choices") or [{}])[0]
    completion_tokens = usage.get("completion_tokens") or 0
    # novita (and OpenRouter generally) return the reasoning-token split inline,
    # so we capture it here without the slower generation-metadata fetch. For a
    # verbose reasoning model most of completion_tokens is reasoning, not answer.
    completion_details = usage.get("completion_tokens_details") or {}
    prompt_details = usage.get("prompt_tokens_details") or {}
    tps = completion_tokens / elapsed if elapsed > 0 and completion_tokens else 0
    return {
        "text": chat_text(data),
        "status_error": err,
        "response_error": data.get("error"),
        "generation_id": data.get("id"),
        "response_model": data.get("model"),
        "provider_name": data.get("provider"),
        "finish_reason": choice.get("finish_reason"),
        "prompt_tokens": usage.get("prompt_tokens") or 0,
        "completion_tokens": completion_tokens,
        "reasoning_tokens": completion_details.get("reasoning_tokens") or 0,
        "cached_tokens": prompt_details.get("cached_tokens") or 0,
        "total_cost": float(usage.get("cost") or 0),
        "client_elapsed_sec": elapsed,
        "throughput_tps": tps,
    }


def run_task(client, route, question, max_tokens, reasoning_effort=None):
    group, model, endpoint = route
    call = call_model(client, model, endpoint, question["turns"][0], max_tokens, reasoning_effort)
    if call["status_error"]:
        score, category, eval_error = 0.0, question.get("category"), None
    else:
        score, category, eval_error = score_livebench(question, call["text"])
    return {
        "model_group": group,
        "requested_model": model,
        "endpoint": endpoint,
        "task_id": question["question_id"],
        "category": category or question.get("category"),
        "livebench_task": question["task"],
        "livebench_release": question.get("livebench_release_date"),
        "level": question.get("level"),
        "score": score,
        "success": bool(score >= 1.0),
        "finish_reason": call["finish_reason"],
        "status_error": call["status_error"],
        "response_error": call["response_error"],
        "metadata_error": eval_error,
        "provider_name": call["provider_name"],
        "response_model": call["response_model"],
        "generation_id": call["generation_id"],
        "total_cost": call["total_cost"],
        "prompt_tokens": call["prompt_tokens"],
        "completion_tokens": call["completion_tokens"],
        "reasoning_tokens": call["reasoning_tokens"],
        "cached_tokens": call["cached_tokens"],
        "client_elapsed_sec": call["client_elapsed_sec"],
        "throughput_tps": call["throughput_tps"],
        "ground_truth": question.get("ground_truth"),
        "output_text": call["text"],
    }


def run_job(client, job, max_tokens, semaphores, reasoning_effort=None):
    route, question = job
    with semaphores[route[2].split("/")[0]]:
        return run_task(client, route, question, max_tokens, reasoning_effort)


def _median(values):
    values = [v for v in values if v]
    return round(statistics.median(values), 2) if values else 0


def aggregate(rows):
    groups = defaultdict(list)
    for row in rows:
        groups[(row["model_group"], row["requested_model"], row["endpoint"], row.get("category"))].append(row)
    summary = []
    for (group, model, endpoint, category), items in sorted(groups.items()):
        scores = [float(r.get("score") or 0) for r in items]
        summary.append({
            "model_group": group, "requested_model": model, "endpoint": endpoint,
            "category": category, "questions": len(items),
            "avg_score": round(statistics.mean(scores), 4) if scores else 0,
            # speed/volume: tps (throughput) and tpa (tokens per answer), plus the
            # reasoning-token split and wall-clock per question -- so the summary
            # answers "how fast per task", not just "how accurate".
            "median_tps": _median([float(r.get("throughput_tps") or 0) for r in items]),
            "median_tokens_per_answer": _median([int(r.get("completion_tokens") or 0) for r in items]),
            "median_reasoning_tokens": _median([int(r.get("reasoning_tokens") or 0) for r in items]),
            "median_sec_per_question": _median([float(r.get("client_elapsed_sec") or 0) for r in items]),
            "cost": round(sum(float(r.get("total_cost") or 0) for r in items), 6),
        })
    return summary


def write_tsv(path, rows):
    if not rows:
        return
    fields = [k for k in rows[0].keys() if k != "output_text"] + ["output_text"]
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields, delimiter="\t", extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def write_summary_tsv(path, summary):
    if not summary:
        return
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(summary[0].keys()), delimiter="\t")
        writer.writeheader()
        writer.writerows(summary)


class LiveBenchBenchmark(Benchmark):
    """Single-shot concurrent LiveBench runner with streaming + resume. Same
    Benchmark shape as the noncyber harness; the only LiveBench-specific parts
    are question loading and scoring via LiveBench's own process_results."""

    def __init__(self, client, routes, questions, *, existing_rows, completed,
                 out_prefix, max_tokens, reasoning_effort=None, soft_stop, concurrency,
                 per_endpoint, job_timeout, sqlite_db):
        self.client = client
        self.routes = routes
        self.questions = questions
        self.existing_rows = existing_rows
        self.completed = completed
        self.out_prefix = out_prefix
        self.max_tokens = max_tokens
        self.reasoning_effort = reasoning_effort
        self.soft_stop = soft_stop
        self.concurrency = concurrency
        self.job_timeout = job_timeout
        self.sqlite_db = sqlite_db
        self.raw_path = BASE / f"{out_prefix}-raw.jsonl"
        companies = sorted({endpoint.split("/")[0] for _, _, endpoint in routes})
        self.semaphores = {company: threading.Semaphore(per_endpoint) for company in companies}

    def load_existing(self):
        return self.existing_rows

    def build_jobs(self):
        jobs = [(route, question) for route in self.routes for question in self.questions]
        if not self.completed:
            return jobs
        return [job for job in jobs if self.job_key(job) not in self.completed]

    def run_one(self, job):
        return run_job(self.client, job, self.max_tokens, self.semaphores, self.reasoning_effort)

    def job_key(self, job):
        route, question = job
        return (route[0], route[1], route[2], question["question_id"])

    def row_key(self, row):
        return row_key(row)

    def row_cost(self, row):
        return row_cost(row)

    def error_row(self, job, status_error):
        route, question = job
        return {
            "model_group": route[0], "requested_model": route[1], "endpoint": route[2],
            "task_id": question["question_id"], "category": question.get("category"),
            "livebench_task": question["task"], "score": 0.0, "success": False,
            "status_error": status_error, "total_cost": 0.0, "output_text": "",
        }

    def on_row(self, row):
        append_jsonl(self.raw_path, row)

    def stamp_row(self, row, job):
        row["benchmark_lane"] = f"{LANE_PREFIX}-{row.get('category') or 'unknown'}"

    def on_progress(self, job, row, cost, running):
        route, question = job
        print(
            f"{route[0]}\t{route[2]}\t{row.get('livebench_task')}\t{question['question_id'][:10]}\t"
            f"score={float(row.get('score') or 0):.2f}\tfinish={row.get('finish_reason')}\t"
            f"cost=${cost:.6f}\trunning=${running:.6f}\t"
            f"err={row.get('status_error') or row.get('metadata_error') or ''}",
            flush=True,
        )

    def runner_config(self):
        return RunnerConfig(concurrency=self.concurrency, soft_stop_usd=self.soft_stop,
                            job_timeout_seconds=self.job_timeout)

    def write_outputs(self, rows, total_cost):
        raw_path = self.raw_path
        write_jsonl(raw_path, rows)
        write_tsv(BASE / f"{self.out_prefix}-raw.tsv", rows)
        write_summary_tsv(BASE / f"{self.out_prefix}-summary.tsv", aggregate(rows))
        import_sqlite(self.sqlite_db, [raw_path])
        print(f"Wrote {raw_path.name} and summary. Total measured cost: ${total_cost:.6f}")


def parse_args():
    parser = argparse.ArgumentParser(description="LiveBench via OpenRouter (coding disabled).")
    parser.add_argument("--route", action="append", type=parse_route,
                        help="Route as group:model:endpoint. Repeat for multiple routes.")
    parser.add_argument("--category", action="append",
                        help="LiveBench category (reasoning/math/data_analysis/language/instruction_following). "
                             "Repeat. Defaults to reasoning. 'coding' is not supported.")
    parser.add_argument("--release", action="append", help="Only include questions from this livebench_release_date. Repeat.")
    parser.add_argument("--max-per-task", type=int, help="Cap questions per LiveBench task (for smokes).")
    parser.add_argument("--max-tokens", type=int, default=4096)
    parser.add_argument("--reasoning-effort", default=None,
                        help="Reasoning effort for the model call (e.g. low/medium/high/minimal). "
                             "Unset = model default. Lower effort cuts token volume -> faster runs and "
                             "less truncation on verbose reasoning models.")
    parser.add_argument("--amps-tiebreak-model", default=AMPS_TIEBREAK_MODEL,
                        help="OpenRouter model for AMPS_Hard's LaTeX-equivalence tie-breaker (math only). "
                             "Routes through openrouter_client, not a direct OpenAI call.")
    parser.add_argument("--soft-stop-usd", type=float, default=2.0)
    parser.add_argument("--out-prefix", default="livebench")
    parser.add_argument("--sqlite-db", default=str(DEFAULT_DB_PATH), help="SQLite benchmark corpus path.")
    parser.add_argument("--concurrency", type=int, default=4)
    parser.add_argument("--per-endpoint-concurrency", type=int, default=1)
    parser.add_argument("--job-timeout-seconds", type=float, default=600.0)
    parser.add_argument("--force", action="store_true", help="Delete existing artifacts for --out-prefix before running.")
    parser.add_argument("--no-resume", action="store_true", help="Do not skip jobs already recorded on disk.")
    return parser.parse_args()


def main():
    global AMPS_TIEBREAK_MODEL
    load_project_env()
    BASE.mkdir(parents=True, exist_ok=True)
    args = parse_args()
    AMPS_TIEBREAK_MODEL = args.amps_tiebreak_model
    if not args.out_prefix.startswith(LANE_PREFIX):
        raise SystemExit(f"--out-prefix must start with '{LANE_PREFIX}' so SQLite lane classification works.")
    routes = args.route
    if not routes:
        raise SystemExit("No routes selected; pass --route group:model:endpoint")
    categories = args.category or ["reasoning"]
    disabled = set(categories) & DISABLED_CATEGORIES
    if disabled:
        raise SystemExit(f"Categories {sorted(disabled)} are disabled (need Docker / ~150GB images).")

    client = make_client()
    questions = load_livebench_questions(categories, set(args.release or []), args.max_per_task)
    if not questions:
        raise SystemExit("No questions loaded for the selected categories/releases.")

    raw_path = BASE / f"{args.out_prefix}-raw.jsonl"
    if args.force:
        for suffix in ("-raw.jsonl", "-raw.tsv", "-summary.tsv"):
            path = BASE / f"{args.out_prefix}{suffix}"
            if path.exists():
                path.unlink()

    rows = [] if args.force else read_jsonl(raw_path)
    completed = set()
    if not args.no_resume:
        completed = {row_key(row) for row in rows if is_row_done(row)}
    existing_cost = sum(row_cost(row) for row in rows)
    print(
        f"Prepared routes={len(routes)} questions={len(questions)} categories={categories} "
        f"jobs={len(routes) * len(questions)} existing_rows={len(rows)} skipped_existing={len(completed)} "
        f"existing_cost=${existing_cost:.6f} concurrency={args.concurrency}",
        flush=True,
    )
    LiveBenchBenchmark(
        client, routes, questions,
        existing_rows=rows, completed=completed,
        out_prefix=args.out_prefix, max_tokens=args.max_tokens,
        reasoning_effort=args.reasoning_effort,
        soft_stop=args.soft_stop_usd, concurrency=args.concurrency,
        per_endpoint=args.per_endpoint_concurrency, job_timeout=args.job_timeout_seconds,
        sqlite_db=args.sqlite_db,
    ).run()


if __name__ == "__main__":
    main()
