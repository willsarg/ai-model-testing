"""JSONL -> SQLite import machinery (raw rows, results, model calls)."""

from __future__ import annotations

import hashlib
import json
import sqlite3
import warnings
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

from openrouter_testing.db.schema import *  # noqa: F401,F403
from openrouter_testing.db.classify import *  # noqa: F401,F403


def get_or_create_experiment(con: sqlite3.Connection, name: str, description: str | None = None) -> int:
    con.execute(
        "INSERT OR IGNORE INTO experiments(name, description) VALUES(?, ?)",
        (name, description),
    )
    return int(con.execute("SELECT experiment_id FROM experiments WHERE name = ?", (name,)).fetchone()[0])


def get_or_create_run(
    con: sqlite3.Connection,
    experiment_id: int,
    *,
    benchmark_lane: str,
    source_path: Path,
    source_sha: str,
    config: dict[str, Any] | None = None,
    notes: str | None = None,
) -> int:
    row = con.execute(
        "SELECT run_id FROM runs WHERE source_path = ? AND source_sha256 = ?",
        (str(source_path), source_sha),
    ).fetchone()
    if row:
        return int(row[0])
    cur = con.execute(
        """
        INSERT INTO runs(
            experiment_id, benchmark_lane, started_at, source_prefix, harness_name,
            harness_version, target_url, config_json, notes, source_path, source_sha256
        ) VALUES(?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            experiment_id,
            benchmark_lane,
            utc_now(),
            source_path.name.replace("-raw.jsonl", ""),
            infer_harness_name(source_path),
            None,
            (config or {}).get("target_url"),
            json_dumps(config or {}),
            notes,
            str(source_path),
            source_sha,
        ),
    )
    return int(cur.lastrowid)


def route_fingerprint(payload: dict[str, Any]) -> str:
    return sha256_text(json_dumps(payload) or "{}")


def get_or_create_route_config(
    con: sqlite3.Connection,
    row: dict[str, Any],
    *,
    request_params: dict[str, Any] | None = None,
    provider_preferences: dict[str, Any] | None = None,
) -> int | None:
    model = row.get("requested_model") or row.get("model")
    if not model:
        return None
    endpoint = row.get("endpoint")
    request_params = request_params or row.get("request_params") or {}
    provider_preferences = provider_preferences or row.get("provider_preferences") or {}
    reasoning = request_params.get("reasoning") or {}
    if not isinstance(reasoning, dict):
        reasoning = {"raw": reasoning}
    response_format = request_params.get("response_format") or {}
    if not isinstance(response_format, dict):
        response_format = {"raw": response_format}
    payload = {
        "model_group": row.get("model_group"),
        "model": model,
        "endpoint": endpoint,
        "allow_fallbacks": provider_preferences.get("allow_fallbacks"),
        "zdr": provider_preferences.get("zdr"),
        "reasoning_effort": row.get("reasoning_effort") or reasoning.get("effort"),
        "reasoning_max_tokens": row.get("reasoning_max_tokens") or reasoning.get("max_tokens"),
        "include_reasoning": request_params.get("include_reasoning"),
        "verbosity": request_params.get("verbosity"),
        "temperature": request_params.get("temperature"),
        "top_p": request_params.get("top_p"),
        "top_k": request_params.get("top_k"),
        "seed": request_params.get("seed"),
        "max_tokens": row.get("retry_max_tokens") or row.get("rerun_max_tokens") or request_params.get("max_tokens"),
        "max_completion_tokens": request_params.get("max_completion_tokens"),
        "response_format": response_format,
        "tools_mode": "native" if request_params.get("tools") else "json_text",
        "api_surface": request_params.get("api_surface") or "chat_completions",
        "provider_preferences": provider_preferences,
        "request_params": request_params,
    }
    fingerprint = route_fingerprint(payload)
    param_fingerprint = route_fingerprint(
        {
            "request_params": request_params,
            "provider_preferences": provider_preferences,
        }
    )
    con.execute(
        """
        INSERT OR IGNORE INTO route_configs(
            fingerprint, model_group, model, endpoint, provider_order_json,
            allow_fallbacks, zdr, reasoning_effort, reasoning_max_tokens,
            include_reasoning, verbosity, temperature, top_p, top_k, seed,
            max_tokens, max_completion_tokens, response_format_type,
            response_format_json, tools_mode, api_surface, request_params_json,
            provider_preferences_json, param_fingerprint
        ) VALUES(?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            fingerprint,
            row.get("model_group"),
            model,
            endpoint,
            json_dumps(provider_preferences.get("order")),
            as_bool(provider_preferences.get("allow_fallbacks")),
            as_bool(provider_preferences.get("zdr")),
            payload["reasoning_effort"],
            as_int(payload["reasoning_max_tokens"]),
            as_bool(payload["include_reasoning"]),
            payload["verbosity"],
            as_float(payload["temperature"]),
            as_float(payload["top_p"]),
            as_float(payload["top_k"]),
            as_int(payload["seed"]),
            as_int(payload["max_tokens"]),
            as_int(payload["max_completion_tokens"]),
            response_format.get("type"),
            json_dumps(response_format),
            payload["tools_mode"],
            payload["api_surface"],
            json_dumps(request_params),
            json_dumps(provider_preferences),
            param_fingerprint,
        ),
    )
    return int(con.execute("SELECT route_config_id FROM route_configs WHERE fingerprint = ?", (fingerprint,)).fetchone()[0])


def get_or_create_task(con: sqlite3.Connection, row: dict[str, Any], lane: str) -> int | None:
    task_id = row.get("task_id")
    if not task_id:
        return None
    task_json = {
        "task_id": task_id,
        "category": row.get("category"),
        "checks_total": row.get("checks_total"),
        "failed_checks": row.get("failed_checks"),
        "passed_markers": row.get("passed_markers"),
        "failed_markers": row.get("failed_markers"),
    }
    prompt_hash = row.get("prompt_hash")
    con.execute(
        """
        INSERT OR IGNORE INTO tasks(task_id, category, lane, prompt_hash, task_json)
        VALUES(?, ?, ?, ?, ?)
        """,
        (task_id, row.get("category"), lane or "", prompt_hash or "", json_dumps(task_json)),
    )
    task = con.execute(
        """
        SELECT task_pk FROM tasks
        WHERE task_id = ? AND COALESCE(lane, '') = COALESCE(?, '')
          AND COALESCE(prompt_hash, '') = COALESCE(?, '')
        """,
        (task_id, lane or "", prompt_hash or ""),
    ).fetchone()
    return int(task[0])


def insert_raw_row(
    con: sqlite3.Connection,
    *,
    source_path: Path,
    source_line: int,
    source_sha: str,
    row: dict[str, Any],
) -> int:
    row_json = json_dumps(row) or "{}"
    con.execute(
        """
        INSERT OR IGNORE INTO raw_rows(
            source_path, source_line, source_sha256, row_sha256, row_json, imported_at
        ) VALUES(?, ?, ?, ?, ?, ?)
        """,
        (str(source_path), source_line, source_sha, sha256_text(row_json), row_json, utc_now()),
    )
    return int(
        con.execute(
            "SELECT raw_row_id FROM raw_rows WHERE source_path = ? AND source_line = ?",
            (str(source_path), source_line),
        ).fetchone()[0]
    )


def result_cost(row: dict[str, Any]) -> float | None:
    return as_float(row.get("total_cost") if row.get("total_cost") not in (None, "") else row.get("cost") or row.get("total_cost_meta"))


def result_cached_tokens(row: dict[str, Any]) -> int | None:
    return as_int(row.get("native_tokens_cached") if row.get("native_tokens_cached") not in (None, "") else row.get("cached_tokens"))


def result_reasoning_tokens(row: dict[str, Any]) -> int | None:
    return as_int(row.get("native_tokens_reasoning") if row.get("native_tokens_reasoning") not in (None, "") else row.get("reasoning_tokens"))


def result_tps(row: dict[str, Any]) -> float | None:
    explicit = as_float(row.get("p50_client_tps"))
    if explicit:
        return explicit
    generation_sec = as_float(row.get("generation_time_ms"))
    completion = as_float(row.get("native_tokens_completion") or row.get("completion_tokens"))
    if generation_sec and generation_sec > 0 and completion:
        return completion / (generation_sec / 1000)
    elapsed = as_float(row.get("client_elapsed_sec"))
    if elapsed and elapsed > 0 and completion:
        return completion / elapsed
    return None


def insert_result(
    con: sqlite3.Connection,
    *,
    run_id: int,
    route_config_id: int | None,
    task_pk: int | None,
    raw_row_id: int,
    source_path: Path,
    row: dict[str, Any],
    is_canonical: int,
    benchmark_lane: str,
) -> int:
    cur = con.execute(
        """
        INSERT OR IGNORE INTO results(
            run_id, route_config_id, task_pk, raw_row_id, benchmark_lane,
            task_id, category, model_group, requested_model, response_model,
            endpoint, provider_name, route_matched, score, success,
            checks_passed, checks_total, marker_score, finish_reason,
            finish_reasons, native_finish_reason, status_error, response_error,
            metadata_error, model_call_errors, invalid_actions, refused,
            unsupported_report_paths_json, total_cost, prompt_tokens,
            completion_tokens, cached_tokens, reasoning_tokens,
            native_tokens_prompt, native_tokens_completion, native_tokens_cached,
            native_tokens_reasoning, latency_ms, generation_time_ms,
            throughput_tps, client_elapsed_sec, turns, http_requests,
            repetition, generation_id, retry_for_generation_id, rerun_max_tokens,
            retry_max_tokens, retry_attempt, is_canonical, selected_from_source,
            output_text, report, response_json, openrouter_metadata_json
        ) VALUES(
            ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?,
            ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?,
            ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?
        )
        """,
        (
            run_id,
            route_config_id,
            task_pk,
            raw_row_id,
            benchmark_lane,
            row.get("task_id"),
            row.get("category"),
            row.get("model_group"),
            row.get("requested_model"),
            row.get("response_model"),
            row.get("endpoint"),
            row.get("provider_name"),
            as_bool(row.get("route_matched")),
            as_float(row.get("score")),
            as_bool(row.get("success")),
            as_int(row.get("checks_passed")),
            as_int(row.get("checks_total")),
            as_float(row.get("marker_score")),
            row.get("finish_reason"),
            row.get("finish_reasons"),
            row.get("native_finish_reason"),
            row.get("status_error"),
            json_dumps(row.get("response_error")) if isinstance(row.get("response_error"), (dict, list)) else row.get("response_error"),
            row.get("metadata_error"),
            as_int(row.get("model_call_errors")),
            as_int(row.get("invalid_actions")),
            as_bool(row.get("refused")),
            row.get("unsupported_report_paths"),
            result_cost(row),
            as_int(row.get("prompt_tokens")),
            as_int(row.get("completion_tokens")),
            result_cached_tokens(row),
            result_reasoning_tokens(row),
            as_int(row.get("native_tokens_prompt")),
            as_int(row.get("native_tokens_completion")),
            as_int(row.get("native_tokens_cached")),
            as_int(row.get("native_tokens_reasoning")),
            as_float(row.get("latency_ms")),
            as_float(row.get("generation_time_ms")),
            result_tps(row),
            as_float(row.get("client_elapsed_sec")),
            as_int(row.get("turns")),
            as_int(row.get("http_requests")),
            as_int(row.get("repetition")),
            row.get("generation_id"),
            row.get("retry_for_generation_id"),
            as_int(row.get("rerun_max_tokens")),
            as_int(row.get("retry_max_tokens")),
            as_int(row.get("retry_attempt")),
            is_canonical,
            source_path.name,
            row.get("output_text"),
            row.get("report"),
            json_dumps({"model_outputs": row.get("model_outputs"), "observations": row.get("observations")}),
            json_dumps({k: row.get(k) for k in [
                "generation_id",
                "provider_name",
                "finish_reason",
                "native_finish_reason",
                "latency_ms",
                "generation_time_ms",
                "total_cost_meta",
            ] if k in row}),
        ),
    )
    if cur.rowcount and cur.lastrowid:
        return int(cur.lastrowid)
    return int(con.execute("SELECT result_id FROM results WHERE raw_row_id = ?", (raw_row_id,)).fetchone()[0])


def insert_model_calls_from_row(con: sqlite3.Connection, result_id: int, row: dict[str, Any]) -> int:
    raw_outputs = row.get("model_outputs")
    if not raw_outputs:
        if row.get("generation_id"):
            con.execute(
                """
                INSERT OR IGNORE INTO model_calls(
                    result_id, turn_index, generation_id, finish_reason, cost,
                    prompt_tokens, completion_tokens, cached_tokens, reasoning_tokens,
                    latency_ms, provider_name, raw_json
                ) VALUES(?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    result_id,
                    1,
                    row.get("generation_id"),
                    row.get("finish_reason"),
                    result_cost(row),
                    as_int(row.get("prompt_tokens")),
                    as_int(row.get("completion_tokens")),
                    result_cached_tokens(row),
                    result_reasoning_tokens(row),
                    as_float(row.get("latency_ms")),
                    row.get("provider_name"),
                    json_dumps(row),
                ),
            )
            return 1
        return 0
    try:
        outputs = json.loads(raw_outputs) if isinstance(raw_outputs, str) else raw_outputs
    except json.JSONDecodeError:
        outputs = []
    count = 0
    for output in outputs or []:
        if not isinstance(output, dict):
            continue
        con.execute(
            """
            INSERT INTO model_calls(
                result_id, turn_index, finish_reason, raw_json, response_json
            ) VALUES(?, ?, ?, ?, ?)
            """,
            (
                result_id,
                as_int(output.get("turn")),
                output.get("finish_reason"),
                json_dumps(output),
                json_dumps(output),
            ),
        )
        count += 1
    return count


def import_jsonl_file(
    con: sqlite3.Connection,
    path: str | Path,
    *,
    import_mode: str = "artifact",
    canonical: int | None = None,
    force: bool = False,
) -> dict[str, int | str]:
    path = Path(path).expanduser().resolve()
    source_sha = sha256_file(path)
    existing = con.execute("SELECT import_id, source_sha256 FROM imports WHERE source_path = ?", (str(path),)).fetchone()
    if existing and existing["source_sha256"] == source_sha and not force:
        return {
            "source_path": str(path),
            "skipped": 1,
            "rows": 0,
            "results": 0,
            "raw_rows": 0,
        }
    if existing:
        con.execute(
            """
            DELETE FROM model_calls
            WHERE result_id IN (
                SELECT result_id FROM results
                WHERE raw_row_id IN (SELECT raw_row_id FROM raw_rows WHERE source_path = ?)
            )
            """,
            (str(path),),
        )
        con.execute(
            """
            DELETE FROM results
            WHERE raw_row_id IN (SELECT raw_row_id FROM raw_rows WHERE source_path = ?)
            """,
            (str(path),),
        )
        con.execute("DELETE FROM raw_rows WHERE source_path = ?", (str(path),))
        con.execute("DELETE FROM runs WHERE source_path = ?", (str(path),))
        con.execute("DELETE FROM imports WHERE source_path = ?", (str(path),))

    rows_imported = 0
    results_imported = 0
    raw_rows_imported = 0
    first_row = None
    with path.open(encoding="utf-8", errors="replace") as f:
        parsed_rows: list[tuple[int, dict[str, Any]]] = []
        for source_line, line in enumerate(f, 1):
            if not line.strip():
                continue
            row = json.loads(line)
            if first_row is None:
                first_row = row
            parsed_rows.append((source_line, row))

    experiment_name = infer_experiment_name(path, first_row)
    benchmark_lane = infer_benchmark_lane(path, first_row or {})
    experiment_id = get_or_create_experiment(con, experiment_name)
    run_id = get_or_create_run(
        con,
        experiment_id,
        benchmark_lane=benchmark_lane,
        source_path=path,
        source_sha=source_sha,
        config={"import_mode": import_mode},
    )
    is_canonical = infer_is_canonical(path) if canonical is None else canonical

    for source_line, row in parsed_rows:
        lane = infer_benchmark_lane(path, row)
        raw_row_id = insert_raw_row(
            con,
            source_path=path,
            source_line=source_line,
            source_sha=source_sha,
            row=row,
        )
        raw_rows_imported += 1
        route_config_id = get_or_create_route_config(con, row)
        task_pk = get_or_create_task(con, row, lane)
        result_id = insert_result(
            con,
            run_id=run_id,
            route_config_id=route_config_id,
            task_pk=task_pk,
            raw_row_id=raw_row_id,
            source_path=path,
            row=row,
            is_canonical=is_canonical,
            benchmark_lane=lane,
        )
        insert_model_calls_from_row(con, result_id, row)
        rows_imported += 1
        results_imported += 1

    con.execute(
        """
        INSERT INTO imports(source_path, source_sha256, imported_at, rows_imported, results_imported, import_mode)
        VALUES(?, ?, ?, ?, ?, ?)
        ON CONFLICT(source_path) DO UPDATE SET
            source_sha256=excluded.source_sha256,
            imported_at=excluded.imported_at,
            rows_imported=excluded.rows_imported,
            results_imported=excluded.results_imported,
            import_mode=excluded.import_mode
        """,
        (str(path), source_sha, utc_now(), rows_imported, results_imported, import_mode),
    )
    con.commit()
    return {
        "source_path": str(path),
        "skipped": 0,
        "rows": rows_imported,
        "results": results_imported,
        "raw_rows": raw_rows_imported,
    }


def insert_endpoint_snapshot(
    con: sqlite3.Connection,
    *,
    captured_at: str,
    model: str,
    endpoint: str | None,
    raw: dict[str, Any],
) -> int:
    cur = con.execute(
        """
        INSERT INTO endpoint_snapshots(
            captured_at, model, endpoint, provider_name, quantization,
            pricing_json, supported_parameters_json, reasoning_json,
            context_length, max_completion_tokens, status, uptime_last_30m, raw_json
        ) VALUES(?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            captured_at,
            model,
            endpoint,
            raw.get("provider_name") or raw.get("name"),
            raw.get("quantization"),
            json_dumps(raw.get("pricing")),
            json_dumps(raw.get("supported_parameters")),
            json_dumps(raw.get("reasoning")),
            as_int(raw.get("context_length")),
            as_int(raw.get("max_completion_tokens") or (raw.get("top_provider") or {}).get("max_completion_tokens")),
            as_int(raw.get("status")),
            as_float(raw.get("uptime_last_30m")),
            json_dumps(raw) or "{}",
        ),
    )
    return int(cur.lastrowid)


def import_files(con: sqlite3.Connection, paths: Iterable[Path]) -> list[dict[str, int | str]]:
    results = []
    for path in paths:
        results.append(import_jsonl_file(con, path))
    return results


def delete_source_path(con: sqlite3.Connection, source_path: str | Path) -> None:
    path = str(Path(source_path).expanduser().resolve())
    con.execute(
        """
        DELETE FROM model_calls
        WHERE result_id IN (
            SELECT result_id FROM results
            WHERE raw_row_id IN (SELECT raw_row_id FROM raw_rows WHERE source_path = ?)
        )
        """,
        (path,),
    )
    con.execute(
        """
        DELETE FROM results
        WHERE raw_row_id IN (SELECT raw_row_id FROM raw_rows WHERE source_path = ?)
        """,
        (path,),
    )
    con.execute("DELETE FROM raw_rows WHERE source_path = ?", (path,))
    con.execute("DELETE FROM runs WHERE source_path = ?", (path,))
    con.execute("DELETE FROM imports WHERE source_path = ?", (path,))
    con.commit()


def import_stream_row(
    con: sqlite3.Connection,
    *,
    source_path: str | Path,
    source_line: int,
    row: dict[str, Any],
    import_mode: str = "stream",
    canonical: int | None = None,
) -> int:
    """Persist a single appended artifact row.

    Streaming runs use a stable synthetic source hash so every completed row can
    land in SQLite immediately before the final artifact checksum is known.
    Later full-file imports can be forced if an exact file hash is required.
    """
    path = Path(source_path).expanduser().resolve()
    source_sha = f"stream:{path.name}"
    experiment_name = infer_experiment_name(path, row)
    benchmark_lane = infer_benchmark_lane(path, row)
    experiment_id = get_or_create_experiment(con, experiment_name)
    run_id = get_or_create_run(
        con,
        experiment_id,
        benchmark_lane=benchmark_lane,
        source_path=path,
        source_sha=source_sha,
        config={"import_mode": import_mode},
    )
    is_canonical = infer_is_canonical(path) if canonical is None else canonical
    raw_row_id = insert_raw_row(
        con,
        source_path=path,
        source_line=source_line,
        source_sha=source_sha,
        row=row,
    )
    route_config_id = get_or_create_route_config(con, row)
    task_pk = get_or_create_task(con, row, benchmark_lane)
    result_id = insert_result(
        con,
        run_id=run_id,
        route_config_id=route_config_id,
        task_pk=task_pk,
        raw_row_id=raw_row_id,
        source_path=path,
        row=row,
        is_canonical=is_canonical,
        benchmark_lane=benchmark_lane,
    )
    insert_model_calls_from_row(con, result_id, row)
    con.execute(
        """
        INSERT INTO imports(source_path, source_sha256, imported_at, rows_imported, results_imported, import_mode)
        VALUES(?, ?, ?, 1, 1, ?)
        ON CONFLICT(source_path) DO UPDATE SET
            source_sha256=excluded.source_sha256,
            imported_at=excluded.imported_at,
            rows_imported=MAX(imports.rows_imported, ?),
            results_imported=MAX(imports.results_imported, ?),
            import_mode=excluded.import_mode
        """,
        (str(path), source_sha, utc_now(), import_mode, source_line, source_line),
    )
    con.commit()
    return result_id
