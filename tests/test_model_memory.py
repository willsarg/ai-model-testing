"""Unit tests for the pure memory-footprint math. Offline; no HF, no DB.

Reference numbers are hand-derived from the Llama-3-8B architecture
(num_hidden_layers=32, num_key_value_heads=8, hidden_size=4096,
num_attention_heads=32 -> head_dim 128):

    kv_bytes_per_token = 2(K&V) * 32 layers * 8 kv_heads * 128 head_dim * 2(fp16)
                       = 131072 bytes/token  (128 KiB/token)
    at 8192 ctx        = 131072 * 8192 / 1024**3 = exactly 1.0 GiB
    weights fp16       = 8e9 * 2 / 1024**3 = 14.901 GiB
"""

from ai_model_testing import model_memory as mm

LLAMA3_8B = {
    "num_hidden_layers": 32,
    "num_attention_heads": 32,
    "num_key_value_heads": 8,
    "hidden_size": 4096,
}


def test_weights_gib_scales_with_quant():
    assert mm.weights_gib(8.0, "fp16") == 8e9 * 2 / 1024 ** 3
    assert mm.weights_gib(8.0, "fp8") == 8e9 * 1 / 1024 ** 3
    assert mm.weights_gib(8.0, "fp4") == 8e9 * 0.5 / 1024 ** 3
    assert mm.weights_gib(None, "fp16") is None


def test_head_dim_explicit_wins_over_derived():
    assert mm.head_dim_of({"head_dim": 96, "hidden_size": 4096, "num_attention_heads": 32}) == 96


def test_head_dim_derived_from_hidden_over_heads():
    assert mm.head_dim_of(LLAMA3_8B) == 128


def test_head_dim_none_when_underspecified():
    assert mm.head_dim_of({"hidden_size": 4096}) is None


def test_kv_heads_gqa_then_mha_fallback():
    assert mm.kv_heads_of(LLAMA3_8B) == 8            # GQA
    assert mm.kv_heads_of({"num_attention_heads": 32}) == 32  # MHA: no kv-head field


def test_kv_bytes_per_token_reference():
    assert mm.kv_bytes_per_token(32, 8, 128) == 131072
    assert mm.kv_bytes_per_token(0, 8, 128) is None  # missing primitive -> None


def test_compute_memory_full_reference():
    out = mm.compute_memory(total_params_b=8.0, active_params_b=None,
                            context_length=8192, config=LLAMA3_8B)
    assert out["num_layers"] == 32
    assert out["num_kv_heads"] == 8
    assert out["head_dim"] == 128
    assert out["kv_bytes_per_token"] == 131072
    assert abs(out["kv_gib_full_ctx"] - 1.0) < 1e-9        # 128 KiB * 8192 = 1 GiB
    assert abs(out["weights_gib_fp16"] - 8e9 * 2 / 1024 ** 3) < 1e-9
    assert abs(out["total_gib_full_ctx"] - (out["weights_gib_fp16"] + 1.0)) < 1e-9


def test_compute_memory_resolves_nested_multimodal_config():
    # VL models nest the LM architecture under text_config
    vl = {"vision_config": {"num_hidden_layers": 24},
          "text_config": LLAMA3_8B}
    out = mm.compute_memory(total_params_b=8.0, active_params_b=None,
                            context_length=8192, config=vl)
    assert out["num_layers"] == 32 and out["kv_bytes_per_token"] == 131072


def test_storage_bytes_per_param_from_dtype_and_quant():
    assert mm.storage_bytes_per_param({"torch_dtype": "bfloat16"}) == 2.0
    assert mm.storage_bytes_per_param({"torch_dtype": "float32"}) == 4.0
    # fp8-quantized weights (DeepSeek): quant_method wins over the bf16 compute dtype
    assert mm.storage_bytes_per_param(
        {"torch_dtype": "bfloat16", "quantization_config": {"quant_method": "fp8"}}) == 1.0
    # 4-bit (awq/gptq) via bit count
    assert mm.storage_bytes_per_param({"quantization_config": {"bits": 4}}) == 0.5
    # no dtype declared (e.g. Hy3): default to bf16
    assert mm.storage_bytes_per_param({}) == 2.0


def test_params_b_from_safetensors_reference():
    # phi-4: 29319014400 bytes / 2 (bf16) / 1e9 = 14.66B (it is a 14B model)
    assert abs(mm.params_b_from_safetensors(29319014400, {"torch_dtype": "bfloat16"}) - 14.6595) < 1e-3
    # deepseek fp8: 159609485896 / 1 / 1e9 -- bf16 would halve it
    assert abs(mm.params_b_from_safetensors(
        159609485896, {"torch_dtype": "bfloat16", "quantization_config": {"quant_method": "fp8"}}) - 159.61) < 1e-2
    assert mm.params_b_from_safetensors(None, {}) is None


def test_compute_memory_partial_when_arch_missing():
    # no architecture -> KV fields null, weights still computed
    out = mm.compute_memory(total_params_b=8.0, active_params_b=None,
                            context_length=8192, config={})
    assert out["kv_bytes_per_token"] is None
    assert out["kv_gib_full_ctx"] is None
    assert out["total_gib_full_ctx"] is None
    assert out["weights_gib_fp16"] is not None
