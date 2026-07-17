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
PROJECT_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_DB_PATH = PROJECT_ROOT / "data" / "model-results.sqlite"


class UnclassifiedArtifactWarning(UserWarning):
    """Emitted when an artifact filename matches no known benchmark family and
    classification has to fall back to a filename-stem heuristic. This makes an
    otherwise-silent guess visible (e.g. after a file is renamed)."""


# Filename prefixes for the benchmark families this repo produces. A file whose
# name starts with none of these has no explicit classification rule, so lane /
# experiment inference falls back to a stem heuristic and warns.
KNOWN_ARTIFACT_PREFIXES = (
    "juice-",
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

        CREATE TABLE IF NOT EXISTS model_memory (
            model_id TEXT PRIMARY KEY REFERENCES model_catalog(model_id),
            source TEXT NOT NULL,
            total_params_b REAL,
            active_params_b REAL,
            num_layers INTEGER,
            num_kv_heads INTEGER,
            head_dim INTEGER,
            hidden_size INTEGER,
            num_attention_heads INTEGER,
            context_length INTEGER,
            weights_gib_fp16 REAL,
            weights_gib_fp8 REAL,
            weights_gib_fp4 REAL,
            kv_bytes_per_token REAL,
            kv_gib_full_ctx REAL,
            total_gib_full_ctx REAL,
            captured_at TEXT NOT NULL,
            notes TEXT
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
        CREATE INDEX IF NOT EXISTS idx_model_memory_total ON model_memory(total_gib_full_ctx);
        """
    )
    # Column added after zdr_probes already existed in deployed databases;
    # CREATE TABLE IF NOT EXISTS above won't retrofit it onto an old table.
    existing_cols = {row[1] for row in con.execute("PRAGMA table_info(zdr_probes)").fetchall()}
    if "max_completion_tokens" not in existing_cols:
        con.execute("ALTER TABLE zdr_probes ADD COLUMN max_completion_tokens INTEGER")  # pragma: no cover - migration of a pre-existing older db
    con.execute(
        "INSERT OR REPLACE INTO schema_info(key, value) VALUES(?, ?)",
        ("schema_version", str(SCHEMA_VERSION)),
    )
    con.commit()

