#!/usr/bin/env python3
"""Build a queryable catalog of open-weight model properties (publisher,
MoE-vs-dense, parameter counts, reasoning capability, modality) in SQLite, so
later analysis can slice results by model family/architecture -- e.g. "does
this failure mode only affect MoE models" -- without re-deriving it from
model IDs by hand each time.

Pure metadata: uses client.models.list(), which is free (no inference cost).
"""
import argparse
import json
import re
from datetime import datetime, timezone

from openrouter_testing.config import DEFAULT_DB_PATH, load_project_env
from openrouter_testing.openrouter_client import make_client

# Same open-weight publisher filter used throughout this session's model-gap
# analysis. Excludes proprietary API-only vendors (anthropic, openai,
# google/gemini-*, x-ai, amazon, cohere, minimax, perplexity, etc.).
OPEN_WEIGHT_PREFIXES = (
    "ai21/", "aion-labs/", "allenai/", "anthracite-org/", "arcee-ai/", "baidu/",
    "cognitivecomputations/", "deepcogito/", "deepseek/", "google/gemma",
    "gryphe/", "ibm-granite/", "inclusionai/", "liquid/", "mancer/",
    "meta-llama/", "microsoft/", "mistralai/", "moonshotai/", "morph/",
    "nousresearch/", "nvidia/", "qwen/", "sao10k/", "thedrummer/", "tencent/",
    "undi95/", "xiaomi/", "z-ai/",
)

MOE_NAME_RE = re.compile(r"(\d+(?:\.\d+)?)b-?a(\d+(?:\.\d+)?)b\b", re.IGNORECASE)
MOE_TEXT_RE = re.compile(r"mixture[- ]of[- ]experts|\bmoe\b", re.IGNORECASE)
PARAM_COUNT_RE = re.compile(r"(\d+(?:\.\d+)?)b\b", re.IGNORECASE)


def parse_moe(model_id, name, description):
    """Return (is_moe, total_params_b, active_params_b)."""
    text = f"{model_id} {name}"
    match = MOE_NAME_RE.search(text)
    if match:
        return True, float(match.group(1)), float(match.group(2))
    if MOE_TEXT_RE.search(description or ""):
        return True, None, None
    return False, None, None


def parse_total_params(model_id, name):
    """Largest bare `NNb` figure in id/name, for dense models (or MoE models
    where the name-pattern match already gave us total_params_b instead)."""
    matches = PARAM_COUNT_RE.findall(f"{model_id} {name}")
    return max(float(x) for x in matches) if matches else None


def build_row(model):
    model_id = model["id"]
    publisher = model_id.split("/")[0]
    name = model.get("name") or ""
    description = model.get("description") or ""
    is_moe, total_b, active_b = parse_moe(model_id, name, description)
    if total_b is None:
        total_b = parse_total_params(model_id, name)
    pricing = model.get("pricing") or {}
    reasoning = model.get("reasoning") or {}
    architecture = model.get("architecture") or {}
    return {
        "model_id": model_id,
        "publisher": publisher,
        "name": name,
        "context_length": model.get("context_length"),
        "prompt_per_m": float(pricing["prompt"]) * 1_000_000 if pricing.get("prompt") not in (None, "") else None,
        "completion_per_m": float(pricing["completion"]) * 1_000_000 if pricing.get("completion") not in (None, "") else None,
        "is_moe": int(bool(is_moe)),
        "total_params_b": total_b,
        "active_params_b": active_b,
        "supports_reasoning": int(bool(reasoning.get("default_enabled") or reasoning.get("mandatory") or "reasoning" in (model.get("supported_parameters") or []))),
        "modality": architecture.get("modality"),
        "hugging_face_id": model.get("hugging_face_id"),
        "description": description,
        "captured_at": datetime.now(timezone.utc).isoformat(),
        "raw_json": json.dumps(model, ensure_ascii=False, sort_keys=True),
    }


def upsert(con, row):
    con.execute(
        """
        INSERT INTO model_catalog (
            model_id, publisher, name, context_length, prompt_per_m, completion_per_m,
            is_moe, total_params_b, active_params_b, supports_reasoning, modality,
            hugging_face_id, description, captured_at, raw_json
        ) VALUES (
            :model_id, :publisher, :name, :context_length, :prompt_per_m, :completion_per_m,
            :is_moe, :total_params_b, :active_params_b, :supports_reasoning, :modality,
            :hugging_face_id, :description, :captured_at, :raw_json
        )
        ON CONFLICT(model_id) DO UPDATE SET
            publisher=excluded.publisher, name=excluded.name, context_length=excluded.context_length,
            prompt_per_m=excluded.prompt_per_m, completion_per_m=excluded.completion_per_m,
            is_moe=excluded.is_moe, total_params_b=excluded.total_params_b,
            active_params_b=excluded.active_params_b, supports_reasoning=excluded.supports_reasoning,
            modality=excluded.modality, hugging_face_id=excluded.hugging_face_id,
            description=excluded.description, captured_at=excluded.captured_at, raw_json=excluded.raw_json
        """,
        row,
    )


def main():
    load_project_env()
    parser = argparse.ArgumentParser()
    parser.add_argument("--sqlite-db", default=str(DEFAULT_DB_PATH))
    parser.add_argument("--all-models", action="store_true", help="Include proprietary models too, not just open-weight.")
    args = parser.parse_args()

    from openrouter_testing import benchmark_db

    client = make_client()
    models = client.models.list().model_dump(by_alias=True)
    data = models.get("data") or models

    con = benchmark_db.connect(args.sqlite_db)
    benchmark_db.init_db(con)
    count = 0
    for model in data:
        if not args.all_models and not model["id"].startswith(OPEN_WEIGHT_PREFIXES):
            continue
        upsert(con, build_row(model))
        count += 1
    con.commit()
    con.close()
    print(f"Wrote {count} model_catalog rows to {args.sqlite_db}")


if __name__ == "__main__":
    main()
