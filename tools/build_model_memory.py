#!/usr/bin/env python3
"""Populate the ``model_memory`` table: for every model in ``model_catalog``,
compute the RAM to load the weights (per quantization) and the KV cache for the
full advertised context window.

The KV math needs per-model architecture (layers, KV heads, head dim) that
OpenRouter does not provide, so we fetch each model's ``config.json`` from
HuggingFace (public, no auth for open models) using its ``hugging_face_id``. Models
with no HF id, or whose config fetch fails, are recorded with a ``source`` flag and
weights-only figures -- never a guessed KV number. Pure math lives in
``ai_model_testing.model_memory``; this file only does I/O.

Free apart from the HF fetches (no inference). Idempotent upsert keyed by model_id.
"""
import argparse
import concurrent.futures
import json
import urllib.error
import urllib.request
from datetime import datetime, timezone

from ai_model_testing.config import DEFAULT_DB_PATH, load_project_env
from ai_model_testing.model_memory import compute_memory, params_b_from_safetensors

_HF_FILE_URL = "https://huggingface.co/{hf_id}/resolve/main/{filename}"

# Curated hugging_face_id overrides: genuinely open-weight models that OpenRouter's
# catalog carries WITHOUT an hf id, hand-verified by fetching config.json (layer
# count noted). Community quants/GGUF/merges were rejected -- only official-org
# repos, so param counts stay authoritative. Lives here, not in model_catalog,
# because a catalog rebuild from OpenRouter would wipe a manual edit; the memory
# tool layers this on top of the catalog lookup. Everything NOT here that lacks an
# hf id (Qwen-Max/Plus, Mistral-Medium, aion/morph/mancer, glm-*-turbo, ...) is a
# proprietary API model with no weights -- correctly left as no-hf-id.
_HF_ID_OVERRIDES = {
    "aion-labs/aion-rp-llama-3.1-8b": "aion-labs/Aion-RP-Llama-3.1-8B",   # 32
    "arcee-ai/virtuoso-large": "arcee-ai/Virtuoso-Large",                 # 80
    "deepcogito/cogito-v2.1-671b": "deepcogito/cogito-671b-v2.1",         # 61
    "inclusionai/ling-2.6-1t": "inclusionAI/Ling-2.6-1T",                 # 80
    "inclusionai/ling-2.6-flash": "inclusionAI/Ling-2.6-flash",           # 32
    "inclusionai/ring-2.6-1t": "inclusionAI/Ring-2.6-1T",                 # 80
    "mistralai/mistral-large": "mistralai/Mistral-Large-Instruct-2411",   # 88
    "mistralai/mistral-large-2407": "mistralai/Mistral-Large-Instruct-2407",  # gated (403 until licensed)
}


def _hf_token():  # pragma: no cover - thin wrapper over huggingface_hub
    """The token huggingface_hub would use: HF_TOKEN env var, then the
    `huggingface-cli login` cache (~/.cache/huggingface/token). Lets gated
    Meta/Google configs be fetched for repos the account is licensed for."""
    try:
        from huggingface_hub import get_token
        return get_token()
    except Exception:
        return None


def _hf_file_request(hf_id, filename, token):
    """Build the HTTPS request for a repo file, attaching bearer auth when available."""
    headers = {"Authorization": f"Bearer {token}"} if token else {}
    return urllib.request.Request(_HF_FILE_URL.format(hf_id=hf_id, filename=filename), headers=headers)


def fetch_config(hf_id, timeout=20, token=None):
    """Return (config_dict, error_str). error_str is None on success. A token
    (explicit, else auto-discovered) unlocks gated repos the account can access."""
    if token is None:
        token = _hf_token()
    try:
        req = _hf_file_request(hf_id, "config.json", token)
        with urllib.request.urlopen(req, timeout=timeout) as resp:  # noqa: S310 - fixed HTTPS host
            return json.loads(resp.read().decode("utf-8")), None
    except urllib.error.HTTPError as exc:
        return None, f"HTTP {exc.code}"
    except Exception as exc:  # noqa: BLE001
        return None, repr(exc)


def fetch_safetensors_total_size(hf_id, timeout=20, token=None):
    """Total weight bytes from ``model.safetensors.index.json`` (metadata.total_size),
    or None if the model has no shard index (e.g. single-file repos) or the fetch
    fails. Used to recover a parameter count when the model name doesn't encode one."""
    if token is None:
        token = _hf_token()
    try:
        req = _hf_file_request(hf_id, "model.safetensors.index.json", token)
        with urllib.request.urlopen(req, timeout=timeout) as resp:  # noqa: S310 - fixed HTTPS host
            index = json.loads(resp.read().decode("utf-8"))
        return (index.get("metadata") or {}).get("total_size")
    except Exception:  # noqa: BLE001 - absence is expected (single-file repos, gated)
        return None


def build_row(catalog_row, config, error, param_note=None):
    """Assemble a model_memory row dict from a catalog row and a fetched config.

    catalog_row: (model_id, hugging_face_id, total_params_b, active_params_b, context_length)
    param_note: set when total_params_b was recovered from the safetensors index
    rather than the model name, for provenance.
    """
    model_id, hf_id, total_b, active_b, ctx = catalog_row
    if not hf_id:
        source = "no-hf-id"
        config = {}
    elif error:
        source = "fetch-failed"
        config = {}
    else:
        source = "hf-config"

    mem = compute_memory(total_params_b=total_b, active_params_b=active_b,
                         context_length=ctx, config=config or {})
    # A config that fetched but lacked the architecture fields is worth flagging
    # distinctly from a hard fetch failure.
    if source == "hf-config" and mem["kv_bytes_per_token"] is None:
        source = "incomplete-config"

    return {
        "model_id": model_id, "source": source, "notes": error or param_note,
        "captured_at": datetime.now(timezone.utc).isoformat(), **mem,
    }


def upsert(con, row):
    con.execute(
        """
        INSERT INTO model_memory (
            model_id, source, total_params_b, active_params_b, num_layers, num_kv_heads,
            head_dim, hidden_size, num_attention_heads, context_length,
            weights_gib_fp16, weights_gib_fp8, weights_gib_fp4,
            kv_bytes_per_token, kv_gib_full_ctx, total_gib_full_ctx, captured_at, notes
        ) VALUES (
            :model_id, :source, :total_params_b, :active_params_b, :num_layers, :num_kv_heads,
            :head_dim, :hidden_size, :num_attention_heads, :context_length,
            :weights_gib_fp16, :weights_gib_fp8, :weights_gib_fp4,
            :kv_bytes_per_token, :kv_gib_full_ctx, :total_gib_full_ctx, :captured_at, :notes
        )
        ON CONFLICT(model_id) DO UPDATE SET
            source=excluded.source, total_params_b=excluded.total_params_b,
            active_params_b=excluded.active_params_b, num_layers=excluded.num_layers,
            num_kv_heads=excluded.num_kv_heads, head_dim=excluded.head_dim,
            hidden_size=excluded.hidden_size, num_attention_heads=excluded.num_attention_heads,
            context_length=excluded.context_length, weights_gib_fp16=excluded.weights_gib_fp16,
            weights_gib_fp8=excluded.weights_gib_fp8, weights_gib_fp4=excluded.weights_gib_fp4,
            kv_bytes_per_token=excluded.kv_bytes_per_token, kv_gib_full_ctx=excluded.kv_gib_full_ctx,
            total_gib_full_ctx=excluded.total_gib_full_ctx, captured_at=excluded.captured_at,
            notes=excluded.notes
        """,
        row,
    )


def select_catalog(con, models, publishers, max_models):
    query = "SELECT model_id, hugging_face_id, total_params_b, active_params_b, context_length FROM model_catalog"
    clauses, params = [], []
    if models:
        clauses.append(f"model_id IN ({','.join('?' for _ in models)})")
        params += models
    if publishers:
        clauses.append(f"publisher IN ({','.join('?' for _ in publishers)})")
        params += publishers
    if clauses:
        query += " WHERE " + " AND ".join(clauses)
    query += " ORDER BY model_id"
    rows = [tuple(r) for r in con.execute(query, params).fetchall()]
    return rows[:max_models] if max_models else rows


def build_all(con, catalog_rows, concurrency):
    """Fetch configs concurrently, then upsert serially (SQLite single-writer)."""
    def work(row):
        model_id, hf_id, total_b, active_b, ctx = row
        hf_id = _HF_ID_OVERRIDES.get(model_id) or hf_id  # curated id where OpenRouter has none
        config, error = fetch_config(hf_id) if hf_id else (None, None)
        param_note = None
        # Backfill a missing parameter count from the safetensors index (its byte
        # size / storage-dtype bytes), so name-less models (deepseek-v4-flash, hy3,
        # the Kimi family, ...) still get weights and a full-footprint total.
        if total_b is None and config and not error:
            total_size = fetch_safetensors_total_size(hf_id)
            if total_size:
                total_b = params_b_from_safetensors(total_size, config)
                param_note = "params from safetensors index"
        return build_row((model_id, hf_id, total_b, active_b, ctx), config, error, param_note)

    with concurrent.futures.ThreadPoolExecutor(max_workers=concurrency) as pool:
        built = list(pool.map(work, catalog_rows))
    for row in built:
        upsert(con, row)
    con.commit()
    return built


def main():  # pragma: no cover - CLI wiring, exercised via build_all/build_row tests
    load_project_env()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sqlite-db", default=str(DEFAULT_DB_PATH))
    parser.add_argument("--model", action="append", help="Only these model ids. Repeat.")
    parser.add_argument("--publisher", action="append", help="Only these publishers. Repeat.")
    parser.add_argument("--max-models", type=int)
    parser.add_argument("--concurrency", type=int, default=12)
    args = parser.parse_args()

    from ai_model_testing import benchmark_db
    con = benchmark_db.connect(args.sqlite_db)
    benchmark_db.init_db(con)
    catalog_rows = select_catalog(con, args.model, args.publisher, args.max_models)
    print(f"Computing memory for {len(catalog_rows)} models (concurrency={args.concurrency})...", flush=True)
    built = build_all(con, catalog_rows, args.concurrency)
    con.close()

    from collections import Counter
    dist = Counter(r["source"] for r in built)
    print(f"Wrote {len(built)} model_memory rows. Source: {dict(dist)}")


if __name__ == "__main__":  # pragma: no cover
    main()
