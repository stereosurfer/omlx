# SPDX-License-Identifier: Apache-2.0
"""Arena unit and Metal numerical parity tests for A1/A2/A3 wild Metal 4 NAX kernels."""
from __future__ import annotations

import os
from types import SimpleNamespace

import mlx.core as mx
import mlx.nn as nn
import pytest

from omlx.patches import batched_decode_qmm as bdq
from omlx.patches import qwen35_moe_routed_decode as routed
from omlx.patches import qwen35_verify_qmm as vq


def test_unified_m5_nax_gates_default_on_and_opt_out(monkeypatch):
    monkeypatch.delenv("OMLX_QWEN4_M5_NAX_UNIFIED", raising=False)
    monkeypatch.delenv("OMLX_QWEN4_SPARSE_QSA_MIN_CTX", raising=False)

    assert routed._arena_moe_dedup_max_rows() == 32

    from omlx.patches import m5_short_gather_qmv as short_qmv
    from omlx.patches import mlx_vlm_qwen4_exp_compat as compat
    from omlx.patches import qwen35_gdn_prework as gdn
    from omlx.patches import qwen35_gdn_verify_fused as gdn_vf
    from omlx.patches import row_exact_qmv as rxq

    compat.apply_mlx_vlm_qwen4_exp_compat_patch()
    from mlx_vlm.models.qwen4_exp import hc_fused, qsa_nax
    from mlx_vlm.models.qwen4_exp.language import Qwen4ExpAttention

    assert vq._m5_nax_unified_enabled() is True
    assert hc_fused.nax_verify_enabled() is True
    assert rxq._arena_b1_vocab_tiles_enabled() is True
    assert gdn._arena_b2_gdn_tiles_enabled() is True
    assert hc_fused._arena_b3_hc_tiles_enabled() is True
    assert gdn_vf._m5_nax_unified_enabled() is True
    assert qsa_nax._sparse_qsa_nax_enabled() is True
    assert qsa_nax._sparse_qsa_min_ctx() == 16384
    assert qsa_nax._effective_queries_per_group() == 4
    if short_qmv._on_m5_family():
        assert short_qmv._enabled() is True
    assert not hasattr(Qwen4ExpAttention, "_nax_dense_verify_eligible")
    assert not hasattr(Qwen4ExpAttention, "_nax_dense_verify")

    # Single unified kill switch turns all M5 NAX additions off cleanly
    monkeypatch.setenv("OMLX_QWEN4_M5_NAX_UNIFIED", "0")
    assert routed._arena_moe_dedup_max_rows() == 0
    assert vq._m5_nax_unified_enabled() is False
    assert hc_fused.nax_verify_enabled() is False
    assert rxq._arena_b1_vocab_tiles_enabled() is False
    assert gdn._arena_b2_gdn_tiles_enabled() is False
    assert hc_fused._arena_b3_hc_tiles_enabled() is False
    assert gdn_vf._m5_nax_unified_enabled() is False
    assert qsa_nax._sparse_qsa_nax_enabled() is False
    assert qsa_nax._effective_queries_per_group() == 1
    assert short_qmv._enabled() is False


def test_group_c_and_d1_structural_guards():
    from omlx.patches import mlx_vlm_qwen4_exp_compat as compat

    compat.apply_mlx_vlm_qwen4_exp_compat_patch()
    from mlx_vlm.models.qwen4_exp import qsa_nax

    attn = qsa_nax._ATTN_SOURCE
    assert attn.count("if (tq_raw >= lq)") == 1
    loop_idx = attn.index("for (int step = 0; step < nsteps; ++step)")
    ret_idx = attn.index("if (tq_raw >= lq)")
    assert ret_idx > loop_idx
    between = attn[loop_idx:ret_idx]
    assert between.count("{") == between.count("}")
    assert not hasattr(vq, "_stock_qmv_nax")


def test_unified_routes_and_verify_hygiene(monkeypatch):
    monkeypatch.setattr(vq, "is_nax_available", lambda: True)
    monkeypatch.delenv("OMLX_QWEN4_M5_NAX_UNIFIED", raising=False)
    bf16 = mx.bfloat16
    K, N = 2048, 8192

    assert vq._verify_route(6, K, N, 8, 64, bf16) in (None, "vk")
    # v0.8.8 (#6083) routes 6..16 rows matching stock_qmv_nax to None on NAX GPUs.
    for m in (7, 8, 9, 16):
        assert vq._verify_route(m, K, N, 8, 64, bf16) is None, m
    assert vq._verify_route(8, K, 248320, 6, 64, bf16) is None
    assert vq._verify_route(10, K, N, 4, 64, bf16) is None
    assert vq.skinny_eligible(24, K, N, 8, 128, bf16) is True
    assert bdq._route(8, K, N, 8, 64, bf16) is None


@pytest.mark.skipif(not mx.metal.is_available(), reason="requires Metal")
def test_a2_hc_nax_verify_matches_fused_on_real_qwen4_shapes():
    from omlx.custom_kernels.nax import is_nax_available

    if not is_nax_available():
        pytest.skip("requires NAX (Apple M5+)")

    from omlx.patches import mlx_vlm_qwen4_exp_compat as compat

    compat.apply_mlx_vlm_qwen4_exp_compat_patch()
    from mlx_vlm.models.qwen4_exp import hc_fused, hc_nax_verify
    from mlx_vlm.models.qwen4_exp.language import Qwen4ExpGatedResidual

    mx.random.seed(42)
    cfg = SimpleNamespace(
        hc_count=4,
        hidden_size=2048,
        hc_lowrank=256,
        rms_norm_eps=1e-6,
    )
    mod = Qwen4ExpGatedResidual(cfg)
    mod.set_dtype(mx.bfloat16)
    mod.input_mix_weight_down = mod.input_mix_weight_down.to_quantized(64, 8)
    mod.input_mix_weight_up = mod.input_mix_weight_up.to_quantized(64, 8)
    mod.block_inject_weight = mod.block_inject_weight.to_quantized(64, 8)
    mx.eval(mod.parameters())

    for rows in (4, 8, 16, 32):
        x = mx.random.normal((1, rows, 4 * 2048)).astype(mx.bfloat16) * 0.25
        branch = mx.random.normal((1, rows, 2048)).astype(mx.bfloat16) * 0.25
        gate = mx.random.normal((1, rows, 4)).astype(mx.bfloat16) * 0.25
        mx.eval(x, branch, gate)

        ref = hc_fused.fused_forward(mod, x, write=(branch, gate))
        assert ref is not None
        out = hc_nax_verify.forward(mod, x, write=(branch, gate))
        assert out is not None
        mx.eval(*ref, *out)
        for r_t, o_t in zip(ref, out, strict=True):
            assert r_t.shape == o_t.shape and r_t.dtype == o_t.dtype
            diff = mx.max(mx.abs(r_t.astype(mx.float32) - o_t.astype(mx.float32))).item()
            assert diff < 0.05, f"M={rows} diff={diff}"


@pytest.mark.skipif(not mx.metal.is_available(), reason="requires Metal")
def test_a1_moe_dedup_nax_verify_matches_verify_window_on_real_qwen4_shapes():
    from omlx.custom_kernels.nax import is_nax_available

    if not is_nax_available():
        pytest.skip("requires NAX (Apple M5+)")

    from mlx_vlm.models.qwen3_5_moe.language import Qwen3_5MoeSparseMoeBlock

    from omlx.patches import qwen35_moe_router as router
    from omlx.patches.qwen35_moe_dedup_nax import moe_dedup_nax_verify
    from omlx.patches.qwen35_moe_gate_up import apply_qwen35_moe_gate_up_fusion

    assert router.apply_qwen35_moe_router_patch()
    mx.random.seed(123)
    args = SimpleNamespace(
        hidden_size=2048,
        moe_intermediate_size=512,
        shared_expert_intermediate_size=512,
        num_experts=256,
        num_experts_per_tok=8,
        norm_topk_prob=True,
    )
    block = Qwen3_5MoeSparseMoeBlock(args)
    block.set_dtype(mx.bfloat16)
    sm = block.switch_mlp
    for name in ("gate_proj", "up_proj", "down_proj"):
        layer = getattr(sm, name).to_quantized(64, 4)
        scale = layer.input_dims**-0.5
        parts = []
        for _ in range(0, 256, 32):
            w = mx.random.uniform(-scale, scale, (32, layer.output_dims, layer.input_dims)).astype(
                mx.bfloat16
            )
            parts.append(mx.quantize(w, 64, 4))
            mx.eval(parts[-1])
        layer.weight, layer.scales, layer.biases = tuple(
            mx.concatenate(p) for p in zip(*parts, strict=True)
        )
        setattr(sm, name, layer)
    for name in ("gate_proj", "up_proj", "down_proj"):
        setattr(
            block.shared_expert,
            name,
            nn.QuantizedLinear.from_linear(getattr(block.shared_expert, name), 128, 8),
        )
    block.shared_expert_gate = nn.QuantizedLinear.from_linear(block.shared_expert_gate, 64, 8)
    block.eval()

    class _FakeQwen4Model:
        pass

    _FakeQwen4Model.__module__ = "mlx_vlm.models.qwen4_exp.qwen4_exp"
    model = _FakeQwen4Model()
    model.named_modules = lambda: [("mlp.switch_mlp", sm)]
    assert apply_qwen35_moe_gate_up_fusion(model) == 1
    mx.eval(block.parameters())

    for rows in (8, 16, 32):
        # Repeat a few tokens to exercise expert deduplication naturally
        base_x = mx.random.normal((1, 4, 2048)).astype(mx.bfloat16) * 0.2
        x = mx.tile(base_x, (1, rows // 4, 1))
        mx.eval(x)
        ref = routed.routed_verify_window(block, x).reshape(x.shape)
        out = moe_dedup_nax_verify(block, x)
        assert out is not None
        mx.eval(ref, out)
        assert ref.shape == out.shape and ref.dtype == out.dtype
        rel = (
            mx.sqrt(mx.mean((ref.astype(mx.float32) - out.astype(mx.float32)) ** 2))
            / (mx.sqrt(mx.mean(ref.astype(mx.float32) ** 2)) + 1e-6)
        ).item()
        assert rel < 0.03, f"M={rows} rel_rmse={rel}"


def test_single_row_nax_threshold_covers_context_copy_m16(monkeypatch):
    from omlx.patches.mlx_lm_mtp import batch_generator as bg

    stub_m4 = SimpleNamespace(ndim=2, shape=(1, 4))
    stub_m5 = SimpleNamespace(ndim=2, shape=(1, 5))
    stub_m6 = SimpleNamespace(ndim=2, shape=(1, 6))
    stub_m16 = SimpleNamespace(ndim=2, shape=(1, 16))

    # Default (unset): even M=16 wide context-copy windows stay row_exact=True
    monkeypatch.delenv("OMLX_QWEN4_SINGLE_ROW_NAX_VERIFY", raising=False)
    for stub in (stub_m4, stub_m5, stub_m6, stub_m16):
        assert bg._bypass_single_row_exact(stub) is False

    # OMLX_QWEN4_SINGLE_ROW_NAX_VERIFY=1 -> threshold 6: block=4 stays row_exact,
    # while context_copy wide windows (M=16) cleanly unseal NAX kernels.
    monkeypatch.setenv("OMLX_QWEN4_SINGLE_ROW_NAX_VERIFY", "1")
    assert bg._bypass_single_row_exact(stub_m4) is False
    assert bg._bypass_single_row_exact(stub_m5) is False
    assert bg._bypass_single_row_exact(stub_m6) is True
    assert bg._bypass_single_row_exact(stub_m16) is True


def test_rescue_gates_batched_only_and_long_only(monkeypatch):
    from omlx.patches import mlx_vlm_qwen4_exp_compat as compat
    from omlx.patches import qwen35_gdn_verify_fused as gdn_vf

    compat.apply_mlx_vlm_qwen4_exp_compat_patch()
    from mlx_vlm.models.qwen4_exp import qsa_nax

    monkeypatch.delenv("OMLX_QWEN4_M5_NAX_UNIFIED", raising=False)
    monkeypatch.setenv("OMLX_QWEN4_SPARSE_QSA_MIN_CTX", "8192")
    assert gdn_vf._m5_nax_unified_enabled() is True
    assert qsa_nax._sparse_qsa_nax_enabled() is True
    assert qsa_nax._sparse_qsa_min_ctx() == 8192

    monkeypatch.setattr(gdn_vf, "get_apple_gpu_generation", lambda: 17)
    monkeypatch.setattr(gdn_vf, "gpu_cores", lambda: 40)
    layer_hv16 = SimpleNamespace(num_v_heads=16)
    assert gdn_vf.mega_eligible(layer_hv16, batch=1, length=8) is False
    assert gdn_vf.mega_eligible(layer_hv16, batch=2, length=8) is False
    assert gdn_vf.mega_eligible(layer_hv16, batch=4, length=8) is True
    assert gdn_vf.mega_eligible(layer_hv16, batch=4, length=17) is False

