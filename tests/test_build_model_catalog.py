"""Offline unit tests for build_model_catalog.py's MoE/parameter-count
parsing. No network calls."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

MODULE_PATH = Path(
    "/Users/will/Documents/Github/local/openrouter_testing/benchmarks/2026-07-05/"
    "build_model_catalog.py"
)


@pytest.fixture()
def mod():
    spec = importlib.util.spec_from_file_location("build_model_catalog", MODULE_PATH)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def test_parse_moe_from_name_pattern(mod):
    is_moe, total, active = mod.parse_moe("qwen/qwen3-30b-a3b", "Qwen: Qwen3 30B A3B", "")
    assert is_moe is True
    assert total == 30.0
    assert active == 3.0


def test_parse_moe_from_name_pattern_decimal(mod):
    is_moe, total, active = mod.parse_moe("google/gemma-4-26b-a4b-it", "Gemma 4 26B A4B", "")
    assert is_moe is True
    assert total == 26.0
    assert active == 4.0


def test_parse_moe_from_description_text(mod):
    is_moe, total, active = mod.parse_moe(
        "deepcogito/cogito-v2.1-671b", "Cogito v2.1 671B",
        "A model with a mixture-of-experts (MoE) architecture based on DeepSeek-V3.",
    )
    assert is_moe is True
    assert total is None
    assert active is None


def test_parse_moe_false_for_dense_model(mod):
    is_moe, total, active = mod.parse_moe("meta-llama/llama-3.1-8b-instruct", "Llama 3.1 8B Instruct", "A dense transformer model.")
    assert is_moe is False
    assert total is None
    assert active is None


def test_parse_total_params_picks_largest_bare_b_figure(mod):
    assert mod.parse_total_params("meta-llama/llama-3.1-70b-instruct", "Llama 3.1 70B Instruct") == 70.0


def test_parse_total_params_none_when_no_size_in_name(mod):
    assert mod.parse_total_params("qwen/qwen-plus", "Qwen Plus") is None


def test_build_row_shape(mod):
    model = {
        "id": "qwen/qwen3-30b-a3b",
        "name": "Qwen: Qwen3 30B A3B",
        "description": "A mixture-of-experts model.",
        "context_length": 131072,
        "pricing": {"prompt": "0.00000012", "completion": "0.0000005"},
        "reasoning": {"default_enabled": True, "mandatory": False},
        "architecture": {"modality": "text->text"},
        "hugging_face_id": "Qwen/Qwen3-30B-A3B",
        "supported_parameters": ["reasoning", "max_tokens"],
    }
    row = mod.build_row(model)
    assert row["model_id"] == "qwen/qwen3-30b-a3b"
    assert row["publisher"] == "qwen"
    assert row["is_moe"] == 1
    assert row["total_params_b"] == 30.0
    assert row["active_params_b"] == 3.0
    assert row["supports_reasoning"] == 1
    assert row["modality"] == "text->text"
    assert abs(row["prompt_per_m"] - 0.12) < 1e-9
    assert abs(row["completion_per_m"] - 0.5) < 1e-9


def test_build_row_handles_missing_pricing(mod):
    model = {"id": "some/model", "name": "Some Model", "pricing": {}}
    row = mod.build_row(model)
    assert row["prompt_per_m"] is None
    assert row["completion_per_m"] is None
