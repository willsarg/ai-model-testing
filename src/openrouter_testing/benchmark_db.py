#!/usr/bin/env python3
"""SQLite storage for OpenRouter benchmark artifacts.

The database is intentionally conservative: common analysis fields are
normalized, but every imported row is also kept as raw JSON so benchmark and
OpenRouter schema drift does not destroy information.
"""

from __future__ import annotations

import hashlib
import json
import sqlite3
import warnings
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable


SCHEMA_VERSION = 3
PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DB_PATH = PROJECT_ROOT / "data" / "model-results.sqlite"


class UnclassifiedArtifactWarning(UserWarning):
    """Emitted when an artifact filename matches no known benchmark family and
    classification has to fall back to a filename-stem heuristic. This makes an
    otherwise-silent guess visible (e.g. after a file is renamed)."""


# Filename prefixes for the benchmark families this repo produces. A file whose
# name starts with none of these has no explicit classification rule, so lane /
# experiment inference falls back to a stem heuristic and warns.
KNOWN_ARTIFACT_PREFIXES = (
    "juice-shop-security",
    "noncyber-model-matrix",
    "noncyber-security-top10",
    "provider-controlled",
    "frontier-full-suite",
    "deepseek-flash-param",
    "livebench",
    "raw-results",
)


def _warn_unclassified(kind: str, path: Path) -> None:
    if not path.name.startswith(KNOWN_ARTIFACT_PREFIXES):
        warnings.warn(
            f"No explicit {kind} rule for artifact {path.name!r}; "
            f"falling back to a filename-stem guess.",
            UnclassifiedArtifactWarning,
            stacklevel=2,
        )


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def json_dumps(value: Any) -> str | None:
    if value is None:
        return None
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def sha256_text(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def as_float(value: Any) -> float | None:
    if value in (None, ""):
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def as_int(value: Any) -> int | None:
    if value in (None, ""):
        return None
    try:
        return int(float(value))
    except (TypeError, ValueError):
        return None


def as_bool(value: Any) -> int | None:
    if value is None:
        return None
    if isinstance(value, bool):
        return 1 if value else 0
    if isinstance(value, (int, float)):
        return 1 if value else 0
    if isinstance(value, str):
        if value.lower() in {"true", "1", "yes"}:
            return 1
        if value.lower() in {"false", "0", "no"}:
            return 0
    return None


def connect(db_path: str | Path = DEFAULT_DB_PATH) -> sqlite3.Connection:
    db_path = Path(db_path).expanduser()
    db_path.parent.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(str(db_path))
    con.row_factory = sqlite3.Row
    con.execute("PRAGMA foreign_keys = ON")
    con.execute("PRAGMA journal_mode = WAL")
    return con


def init_db(con: sqlite3.Connection) -> None:
    con.executescript(
        """
        CREATE TABLE IF NOT EXISTS schema_info (
            key TEXT PRIMARY KEY,
            value TEXT NOT NULL
        );

        CREATE TABLE IF NOT EXISTS experiments (
            experiment_id INTEGER PRIMARY KEY,
            name TEXT NOT NULL UNIQUE,
            description TEXT,
            created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
        );

        CREATE TABLE IF NOT EXISTS runs (
            run_id INTEGER PRIMARY KEY,
            experiment_id INTEGER NOT NULL REFERENCES experiments(experiment_id),
            benchmark_lane TEXT,
            started_at TEXT NOT NULL,
            source_prefix TEXT,
            harness_name TEXT,
            harness_version TEXT,
            target_url TEXT,
            config_json TEXT,
            notes TEXT,
            source_path TEXT,
            source_sha256 TEXT
        );

        CREATE TABLE IF NOT EXISTS route_configs (
            route_config_id INTEGER PRIMARY KEY,
            fingerprint TEXT NOT NULL UNIQUE,
            model_group TEXT,
            model TEXT NOT NULL,
            endpoint TEXT,
            provider_order_json TEXT,
            allow_fallbacks INTEGER,
            zdr INTEGER,
            reasoning_effort TEXT,
            reasoning_max_tokens INTEGER,
            include_reasoning INTEGER,
            verbosity TEXT,
            temperature REAL,
            top_p REAL,
            top_k REAL,
            seed INTEGER,
            max_tokens INTEGER,
            max_completion_tokens INTEGER,
            response_format_type TEXT,
            response_format_json TEXT,
            tools_mode TEXT,
            api_surface TEXT,
            request_params_json TEXT,
            provider_preferences_json TEXT,
            param_fingerprint TEXT
        );

        CREATE TABLE IF NOT EXISTS tasks (
            task_pk INTEGER PRIMARY KEY,
            task_id TEXT NOT NULL,
            category TEXT,
            lane TEXT NOT NULL DEFAULT '',
            prompt_hash TEXT NOT NULL DEFAULT '',
            task_json TEXT,
            UNIQUE(task_id, lane, prompt_hash)
        );

        CREATE TABLE IF NOT EXISTS raw_rows (
            raw_row_id INTEGER PRIMARY KEY,
            source_path TEXT NOT NULL,
            source_line INTEGER NOT NULL,
            source_sha256 TEXT NOT NULL,
            row_sha256 TEXT NOT NULL,
            row_json TEXT NOT NULL CHECK(json_valid(row_json)),
            imported_at TEXT NOT NULL,
            UNIQUE(source_path, source_line)
        );

        CREATE TABLE IF NOT EXISTS results (
            result_id INTEGER PRIMARY KEY,
            run_id INTEGER NOT NULL REFERENCES runs(run_id),
            route_config_id INTEGER REFERENCES route_configs(route_config_id),
            task_pk INTEGER REFERENCES tasks(task_pk),
            raw_row_id INTEGER NOT NULL REFERENCES raw_rows(raw_row_id),
            benchmark_lane TEXT,
            task_id TEXT,
            category TEXT,
            model_group TEXT,
            requested_model TEXT,
            response_model TEXT,
            endpoint TEXT,
            provider_name TEXT,
            route_matched INTEGER,
            score REAL,
            success INTEGER,
            checks_passed INTEGER,
            checks_total INTEGER,
            marker_score REAL,
            finish_reason TEXT,
            finish_reasons TEXT,
            native_finish_reason TEXT,
            status_error TEXT,
            response_error TEXT,
            metadata_error TEXT,
            model_call_errors INTEGER,
            invalid_actions INTEGER,
            refused INTEGER,
            unsupported_report_paths_json TEXT,
            total_cost REAL,
            prompt_tokens INTEGER,
            completion_tokens INTEGER,
            cached_tokens INTEGER,
            reasoning_tokens INTEGER,
            native_tokens_prompt INTEGER,
            native_tokens_completion INTEGER,
            native_tokens_cached INTEGER,
            native_tokens_reasoning INTEGER,
            latency_ms REAL,
            generation_time_ms REAL,
            throughput_tps REAL,
            client_elapsed_sec REAL,
            turns INTEGER,
            http_requests INTEGER,
            repetition INTEGER,
            generation_id TEXT,
            retry_for_generation_id TEXT,
            rerun_max_tokens INTEGER,
            retry_max_tokens INTEGER,
            retry_attempt INTEGER,
            is_canonical INTEGER NOT NULL DEFAULT 0,
            selected_from_source TEXT,
            output_text TEXT,
            report TEXT,
            request_json TEXT,
            response_json TEXT,
            error_metadata_json TEXT,
            openrouter_metadata_json TEXT,
            UNIQUE(raw_row_id)
        );

        CREATE TABLE IF NOT EXISTS model_calls (
            model_call_id INTEGER PRIMARY KEY,
            result_id INTEGER NOT NULL REFERENCES results(result_id) ON DELETE CASCADE,
            turn_index INTEGER,
            generation_id TEXT,
            finish_reason TEXT,
            cost REAL,
            prompt_tokens INTEGER,
            completion_tokens INTEGER,
            cached_tokens INTEGER,
            reasoning_tokens INTEGER,
            latency_ms REAL,
            provider_name TEXT,
            request_json TEXT,
            response_json TEXT,
            raw_json TEXT
        );

        CREATE TABLE IF NOT EXISTS endpoint_snapshots (
            endpoint_snapshot_id INTEGER PRIMARY KEY,
            captured_at TEXT NOT NULL,
            model TEXT NOT NULL,
            endpoint TEXT,
            provider_name TEXT,
            quantization TEXT,
            pricing_json TEXT,
            supported_parameters_json TEXT,
            reasoning_json TEXT,
            context_length INTEGER,
            max_completion_tokens INTEGER,
            status INTEGER,
            uptime_last_30m REAL,
            raw_json TEXT NOT NULL CHECK(json_valid(raw_json))
        );

        CREATE TABLE IF NOT EXISTS imports (
            import_id INTEGER PRIMARY KEY,
            source_path TEXT NOT NULL UNIQUE,
            source_sha256 TEXT NOT NULL,
            imported_at TEXT NOT NULL,
            rows_imported INTEGER NOT NULL,
            results_imported INTEGER NOT NULL,
            import_mode TEXT NOT NULL
        );

        CREATE TABLE IF NOT EXISTS model_catalog (
            model_id TEXT PRIMARY KEY,
            publisher TEXT NOT NULL,
            name TEXT,
            context_length INTEGER,
            prompt_per_m REAL,
            completion_per_m REAL,
            is_moe INTEGER,
            total_params_b REAL,
            active_params_b REAL,
            supports_reasoning INTEGER,
            modality TEXT,
            hugging_face_id TEXT,
            description TEXT,
            captured_at TEXT NOT NULL,
            raw_json TEXT NOT NULL CHECK(json_valid(raw_json))
        );

        CREATE TABLE IF NOT EXISTS zdr_probes (
            probe_id INTEGER PRIMARY KEY,
            model_id TEXT NOT NULL REFERENCES model_catalog(model_id),
            endpoint TEXT NOT NULL,
            provider_name TEXT,
            status TEXT NOT NULL,
            status_code INTEGER,
            max_completion_tokens INTEGER,
            cost REAL,
            checked_at TEXT NOT NULL,
            notes TEXT,
            UNIQUE(model_id, endpoint)
        );

        CREATE INDEX IF NOT EXISTS idx_results_lane_score ON results(benchmark_lane, score DESC);
        CREATE INDEX IF NOT EXISTS idx_results_model_task ON results(requested_model, endpoint, task_id);
        CREATE INDEX IF NOT EXISTS idx_results_cost ON results(total_cost);
        CREATE INDEX IF NOT EXISTS idx_results_success ON results(benchmark_lane, success);
        CREATE INDEX IF NOT EXISTS idx_results_finish ON results(finish_reason);
        CREATE INDEX IF NOT EXISTS idx_results_canonical ON results(is_canonical, benchmark_lane, score DESC);
        CREATE INDEX IF NOT EXISTS idx_results_generation ON results(generation_id);
        CREATE INDEX IF NOT EXISTS idx_routes_model_endpoint ON route_configs(model, endpoint);
        CREATE INDEX IF NOT EXISTS idx_routes_reasoning ON route_configs(reasoning_effort, reasoning_max_tokens);
        CREATE INDEX IF NOT EXISTS idx_calls_generation ON model_calls(generation_id);
        CREATE UNIQUE INDEX IF NOT EXISTS idx_raw_source ON raw_rows(source_path, source_line);
        CREATE INDEX IF NOT EXISTS idx_endpoint_model ON endpoint_snapshots(model, endpoint, captured_at);
        CREATE INDEX IF NOT EXISTS idx_catalog_publisher ON model_catalog(publisher);
        CREATE INDEX IF NOT EXISTS idx_catalog_moe ON model_catalog(is_moe);
        CREATE INDEX IF NOT EXISTS idx_zdr_probes_model ON zdr_probes(model_id, status);
        CREATE INDEX IF NOT EXISTS idx_zdr_probes_status ON zdr_probes(status);
        """
    )
    # Column added after zdr_probes already existed in deployed databases;
    # CREATE TABLE IF NOT EXISTS above won't retrofit it onto an old table.
    existing_cols = {row[1] for row in con.execute("PRAGMA table_info(zdr_probes)").fetchall()}
    if "max_completion_tokens" not in existing_cols:
        con.execute("ALTER TABLE zdr_probes ADD COLUMN max_completion_tokens INTEGER")
    con.execute(
        "INSERT OR REPLACE INTO schema_info(key, value) VALUES(?, ?)",
        ("schema_version", str(SCHEMA_VERSION)),
    )
    con.commit()


def infer_experiment_name(path: Path, row: dict[str, Any] | None = None) -> str:
    name = path.name
    if name.startswith("juice-shop-security"):
        return "juice-shop-security"
    if name.startswith("noncyber-model-matrix"):
        return "noncyber-model-matrix"
    if name.startswith("noncyber-security-top10"):
        return "noncyber-security-top10"
    if name.startswith("provider-controlled"):
        return "provider-controlled"
    if name.startswith("livebench"):
        return "livebench"
    if name == "raw-results.jsonl":
        return "initial-openrouter-benchmark"
    lane = (row or {}).get("benchmark_lane")
    if lane:
        return str(lane)
    _warn_unclassified("experiment name", path)
    return path.stem.replace("-raw", "")


def infer_benchmark_lane(path: Path, row: dict[str, Any]) -> str:
    name = path.name
    if name.startswith("noncyber-security-top10-corrected"):
        return "noncyber-security-top10"
    if name.startswith("noncyber-security-top10-retry"):
        return "noncyber-security-top10-retry"
    if name.startswith("noncyber-security-top10"):
        return "noncyber-security-top10"
    if name.startswith("noncyber-model-matrix"):
        return str(row.get("benchmark_lane") or "noncyber-model-matrix")
    if name.startswith("juice-shop-security"):
        return "juice-shop-security"
    if name.startswith("provider-controlled"):
        return "provider-controlled"
    if name.startswith("livebench"):
        # per-row lane (livebench-reasoning, livebench-math, ...) stamped by the harness
        return str(row.get("benchmark_lane") or "livebench")
    if row.get("benchmark_lane"):
        return str(row["benchmark_lane"])
    _warn_unclassified("benchmark lane", path)
    return path.stem.replace("-raw", "")


def infer_harness_name(path: Path) -> str:
    name = path.name
    if name.startswith("juice-shop-security"):
        return "juice_shop_security_benchmark.py"
    if name.startswith("provider-controlled"):
        return "provider_controlled_benchmark.py"
    if name.startswith("noncyber-model-matrix"):
        return "noncyber_security_top10_benchmark.py"
    if name.startswith("noncyber-security-top10"):
        return "noncyber_security_top10_benchmark.py"
    if name.startswith("livebench"):
        return "livebench_benchmark.py"
    return "unknown"


def infer_is_canonical(path: Path) -> int:
    name = path.name
    if name.startswith("frontier-full-suite") and "-smoke-" not in name:
        return 1
    if name.startswith("deepseek-flash-param-sweep") and "-smoke-" not in name:
        return 1
    if "corrected-raw" in name or "merged-length-aware-raw" in name:
        return 1
    if name == "juice-shop-security-relevant-20260705-raw.jsonl":
        return 1
    if name == "raw-results.jsonl":
        return 1
    return 0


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
