"""Pure memory-footprint math for a model: weights RAM (per quantization) and
KV-cache RAM (per token, and at full context). No I/O -- the HF config fetch and
DB upsert live in ``tools/build_model_memory.py``; this module only computes.

Units are GiB (bytes / 1024**3). Derived weights are theoretical minimums
(params * bytes/param); real footprint runs ~10-20% higher (quant scales, activation
buffers, runtime overhead). We store the clean figure; analysis applies its own
overhead factor. KV cache is fp16. MoE weights use TOTAL params -- every expert
must be resident to serve, active params only bound compute.

**Attention-architecture assumption:** the KV formula models standard MHA/GQA
(kv_bytes = 2 * layers * kv_heads * head_dim * 2). It does NOT correctly model
Multi-head Latent Attention (DeepSeek MLA, which caches a compressed latent, so a
config's num_key_value_heads=1 / large head_dim over-states its real KV) or
state-space/Mamba layers (constant state, no per-token KV growth). Such models are
identifiable in the stored primitives (e.g. num_kv_heads=1 signals MLA) and their KV
figures should be treated as upper-bound approximations, not exact.
"""
from __future__ import annotations

from typing import Any

BYTES_PER_PARAM = {"fp16": 2.0, "fp8": 1.0, "fp4": 0.5}
_GIB = 1024 ** 3
_KV_DTYPE_BYTES = 2  # fp16 KV cache

# Where the LM architecture lives in a config: top level for text models, nested
# for multimodal (VL) models that wrap a language backbone.
_NESTED_ARCH_KEYS = ("text_config", "llm_config", "language_config")


_DTYPE_BYTES = {
    "bfloat16": 2.0, "float16": 2.0, "half": 2.0,
    "float32": 4.0, "float": 4.0,
    "float8_e4m3fn": 1.0, "float8_e5m2": 1.0, "float8": 1.0,
}


def storage_bytes_per_param(config: dict[str, Any]) -> float:
    """Bytes per stored weight, for turning a safetensors total byte size into a
    parameter count. A quantization_config wins over torch_dtype: DeepSeek ships
    fp8 weights (1 byte) while declaring a bfloat16 compute dtype, so trusting
    torch_dtype would halve the count. Falls back to bf16 when nothing is declared."""
    quant = config.get("quantization_config") or {}
    method = str(quant.get("quant_method") or "").lower()
    if "fp8" in method or "float8" in method:
        return 1.0
    bits = quant.get("bits") or quant.get("w_bit")
    if bits:
        return float(bits) / 8.0
    dtype = str(config.get("torch_dtype") or config.get("dtype") or "").lower()
    return _DTYPE_BYTES.get(dtype, 2.0)


def params_b_from_safetensors(total_size_bytes: int | None, config: dict[str, Any]) -> float | None:
    """Total parameters (billions) = weight bytes / bytes-per-param / 1e9.
    ``total_size_bytes`` is safetensors' metadata.total_size (all weight tensors)."""
    if not total_size_bytes:
        return None
    return total_size_bytes / storage_bytes_per_param(config) / 1e9


def weights_gib(total_params_b: float | None, quant: str) -> float | None:
    if total_params_b is None:
        return None
    return total_params_b * 1e9 * BYTES_PER_PARAM[quant] / _GIB


def _resolve_arch(config: dict[str, Any]) -> dict[str, Any]:
    """Return the sub-dict holding the language-model architecture. VL models nest
    it under text_config/llm_config; text models keep it at the top level."""
    if config.get("num_hidden_layers"):
        return config
    for key in _NESTED_ARCH_KEYS:
        sub = config.get(key)
        if isinstance(sub, dict) and sub.get("num_hidden_layers"):
            return sub
    return config


def head_dim_of(config: dict[str, Any]) -> int | None:
    """Explicit head_dim wins; otherwise hidden_size / num_attention_heads."""
    arch = _resolve_arch(config)
    explicit = arch.get("head_dim")
    if explicit:
        return int(explicit)
    hidden, heads = arch.get("hidden_size"), arch.get("num_attention_heads")
    if hidden and heads:
        return int(hidden) // int(heads)
    return None


def kv_heads_of(config: dict[str, Any]) -> int | None:
    """GQA num_key_value_heads if present, else num_attention_heads (MHA)."""
    arch = _resolve_arch(config)
    return arch.get("num_key_value_heads") or arch.get("num_attention_heads")


def kv_bytes_per_token(num_layers: int | None, num_kv_heads: int | None,
                       head_dim: int | None) -> int | None:
    """K and V, across all layers, for one token, at fp16."""
    if not (num_layers and num_kv_heads and head_dim):
        return None
    return 2 * int(num_layers) * int(num_kv_heads) * int(head_dim) * _KV_DTYPE_BYTES


def compute_memory(*, total_params_b: float | None, active_params_b: float | None,
                   context_length: int | None, config: dict[str, Any]) -> dict[str, Any]:
    """Assemble every stored field from params, context, and the HF config dict.
    Missing pieces yield ``None`` rather than a guess -- weights still compute when
    only params are known; KV fields stay null when the architecture is absent."""
    arch = _resolve_arch(config)
    num_layers = arch.get("num_hidden_layers")
    num_attn_heads = arch.get("num_attention_heads")
    hidden = arch.get("hidden_size")
    kv_heads = kv_heads_of(config)
    head_dim = head_dim_of(config)

    kvbpt = kv_bytes_per_token(num_layers, kv_heads, head_dim)
    kv_gib_full = kvbpt * context_length / _GIB if (kvbpt and context_length) else None
    w16 = weights_gib(total_params_b, "fp16")
    total = w16 + kv_gib_full if (w16 is not None and kv_gib_full is not None) else None

    return {
        "total_params_b": total_params_b,
        "active_params_b": active_params_b,
        "num_layers": num_layers,
        "num_kv_heads": kv_heads,
        "head_dim": head_dim,
        "hidden_size": hidden,
        "num_attention_heads": num_attn_heads,
        "context_length": context_length,
        "weights_gib_fp16": w16,
        "weights_gib_fp8": weights_gib(total_params_b, "fp8"),
        "weights_gib_fp4": weights_gib(total_params_b, "fp4"),
        "kv_bytes_per_token": kvbpt,
        "kv_gib_full_ctx": kv_gib_full,
        "total_gib_full_ctx": total,
    }
