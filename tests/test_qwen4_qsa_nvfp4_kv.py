# SPDX-License-Identifier: Apache-2.0
"""Tests for Qwen4 QSA Native NVFP4 QAT KV cache and Compact FP8 Indexer."""

from __future__ import annotations

import logging
import math
from types import SimpleNamespace

import mlx.core as mx
import numpy as np
import pytest

from omlx.cache.paged_ssd_cache import (
    _cache_compat_signature,
    _canonicalize_layer_cache_types,
    _qsa_format_version_for_layers,
)
from omlx.cache.type_handlers import (
    Qwen4BatchQSANVFP4KVCacheHandler,
    Qwen4QSAFP8IndexKVCacheHandler,
    Qwen4QSAInt8FP8KVCacheHandler,
    Qwen4QSANVFP4BF16KVCacheHandler,
    Qwen4QSANVFP4KVCacheHandler,
)
from omlx.cache.type_registry import CacheType, CacheTypeRegistry
from omlx.memory_monitor import (
    collect_kv_layer_specs,
    estimate_qwen4_exp_kv_bytes_per_token,
)
from omlx.model_settings import ModelSettings
from omlx.patches.mlx_vlm_qwen4_exp_compat import (
    apply_mlx_vlm_qwen4_exp_compat_patch,
    configure_qwen4_exp_runtime,
)

apply_mlx_vlm_qwen4_exp_compat_patch()

from mlx_vlm.models.qwen4_exp import language as q4_language
from mlx_vlm.models.qwen4_exp import qsa_fast, qsa_nax
from mlx_vlm.models.qwen4_exp.config import TextConfig
from mlx_vlm.models.qwen4_exp.language import (
    BatchQSAFP8IndexKVCache,
    BatchQSAInt8FP8KVCache,
    BatchQSANVFP4BF16KVCache,
    BatchQSANVFP4KVCache,
    QSAFP8IndexKVCache,
    QSAInt8FP8KVCache,
    QSAKVCache,
    QSANVFP4BF16KVCache,
    QSANVFP4KVCache,
    QSAQuantizedKVCache,
    Qwen4ExpAttention,
    configure_qsa_kv_runtime,
    get_qsa_kv_runtime,
    get_qsa_nvfp4_min_ctx,
)


def _vllm_ref_nvfp4_qat(x_np: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Pure-NumPy exact port of vLLM's ``_store_qat_row`` (QAT NVFP4 g16)."""
    orig_shape = x_np.shape
    D = orig_shape[-1]
    rows = x_np.astype(np.float32).reshape(-1, D // 16, 16)
    amax = np.max(np.abs(rows), axis=-1)  # [N, G]

    # Scale: clamp(amax / 6, 2^-9, 448.0), rounded-to-nearest-even in E4M3FN.
    raw_scale = np.clip(amax / 6.0, 2.0**-9, 448.0)

    def _f32_to_e4m3_pos(val: float) -> int:
        if not np.isfinite(val):
            return 0x7F
        if val < 0.015625:
            m = int(np.rint(val * 512.0))
            return max(1, min(8, m))
        bits = np.frombuffer(np.float32(val).tobytes(), dtype=np.uint32)[0]
        exp = int((bits >> 23) & 0xFF) - 127
        mant = int(bits & 0x7FFFFF)
        e4 = exp + 7
        m3 = mant >> 20
        rem = mant & 0xFFFFF
        if rem > 0x80000 or (rem == 0x80000 and (m3 & 1)):
            m3 += 1
            if m3 == 8:
                m3 = 0
                e4 += 1
        code = (e4 << 3) | m3
        return min(code, 0x7E)

    def _e4m3_to_f32(code: int) -> float:
        if code == 0x7F:
            return float("nan")
        exp = (code >> 3) & 0xF
        mant = code & 0x7
        if exp == 0:
            return mant * (2.0**-9)
        return (1.0 + mant / 8.0) * (2.0 ** (exp - 7))

    flat_scale = raw_scale.reshape(-1)
    s_bytes = np.array([_f32_to_e4m3_pos(float(v)) for v in flat_scale], dtype=np.uint8)
    s_f32 = np.array([_e4m3_to_f32(int(c)) for c in s_bytes], dtype=np.float32)
    s_bytes = s_bytes.reshape(rows.shape[0], rows.shape[1])
    s_f32 = s_f32.reshape(rows.shape[0], rows.shape[1], 1)

    scaled = rows / s_f32
    sign = (scaled < 0).astype(np.uint32) << 3
    a = np.abs(scaled)
    # Round-to-nearest-even onto E2M1 magnitudes [0, 0.5, 1, 1.5, 2, 3, 4, 6].
    code = np.zeros_like(sign)
    code = np.where(a > 0.25, 1, code)
    code = np.where(a >= 0.75, 2, code)
    code = np.where(a > 1.25, 3, code)
    code = np.where(a >= 1.75, 4, code)
    code = np.where(a > 2.5, 5, code)
    code = np.where(a >= 3.5, 6, code)
    code = np.where(a > 5.0, 7, code)
    nib = (sign | code).reshape(rows.shape[0], D // 8, 8)
    shifts = (np.arange(8, dtype=np.uint32) * 4)[None, None, :]
    packed = np.bitwise_or.reduce(nib << shifts, axis=-1)
    return (
        packed.reshape(*orig_shape[:-1], D // 8),
        s_bytes.reshape(*orig_shape[:-1], D // 16),
    )


def test_quantize_nvfp4_qat_bit_exact_vs_vllm():
    rng = np.random.default_rng(42)
    normal = rng.standard_normal((1, 2, 16, 256)).astype(np.float32) * 1.7
    tiny = rng.standard_normal((1, 2, 8, 256)).astype(np.float32) * 1e-4
    outlier = rng.standard_normal((1, 2, 8, 256)).astype(np.float32) * 500.0
    zeros = np.zeros((1, 2, 4, 256), dtype=np.float32)
    # Exact E2M1 midpoint ties (0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0) with scale=1.0 (amax=6.0)
    ties = np.zeros((1, 2, 2, 256), dtype=np.float32)
    tie_vals = [6.0, 0.25, -0.25, 0.75, -0.75, 1.25, -1.25, 1.75, -1.75, 2.5, -2.5, 3.5, -3.5, 5.0, -5.0, 0.0]
    for g in range(16):
        ties[:, :, :, g * 16 : (g + 1) * 16] = tie_vals

    x_np = np.concatenate([normal, tiny, outlier, zeros, ties], axis=2)
    x_bf16 = mx.array(x_np).astype(mx.bfloat16)
    x_bf16_f32 = np.array(x_bf16.astype(mx.float32))

    got_w, got_s = qsa_nax.quantize_nvfp4_qat(x_bf16)
    mx.eval(got_w, got_s)
    ref_w, ref_s = _vllm_ref_nvfp4_qat(x_bf16_f32)

    assert np.array_equal(np.array(got_w), ref_w)
    assert np.array_equal(np.array(got_s), ref_s)

    # Round-trip via mx.dequantize(..., mode="nvfp4") must be finite and accurate.
    deq = mx.dequantize(got_w, got_s, group_size=16, bits=4, mode="nvfp4")
    mx.eval(deq)
    assert bool(mx.all(mx.isfinite(deq)).item())


@pytest.mark.skipif(not qsa_nax.nax_available(), reason="M5 NAX required")
@pytest.mark.parametrize("gqa", [8, 12])
@pytest.mark.parametrize("lq,tail_len", [(1, 0), (4, 3), (32, 2)])
def test_sparse_gqa_attention_nvfp4_nax_parity(gqa, lq, tail_len):
    mx.random.seed(100 + gqa + lq)
    kv_heads = 2
    q_heads = kv_heads * gqa
    head_dim = 256
    key_tokens = 2560
    blocks_total = key_tokens // 4
    n_sel = 512

    q = mx.random.normal((1, q_heads, lq, head_dim), dtype=mx.bfloat16) * 0.4
    k = mx.random.normal((1, kv_heads, key_tokens, head_dim), dtype=mx.bfloat16) * 0.4
    v = mx.random.normal((1, kv_heads, key_tokens, head_dim), dtype=mx.bfloat16) * 0.4

    kw, ks = qsa_nax.quantize_nvfp4_qat(k)
    vw, vs = qsa_nax.quantize_nvfp4_qat(v)
    k_deq = mx.dequantize(kw, ks, group_size=16, bits=4, mode="nvfp4").astype(mx.bfloat16)
    v_deq = mx.dequantize(vw, vs, group_size=16, bits=4, mode="nvfp4").astype(mx.bfloat16)

    rng = np.random.default_rng(7 + lq)
    sel_np = np.stack(
        [np.sort(rng.choice(blocks_total - 2, size=n_sel, replace=False)) for _ in range(lq)]
    ).astype(np.int32)
    sel = mx.array(sel_np)
    counts = mx.full((lq,), n_sel, dtype=mx.int32)
    tail_starts = mx.full((lq,), key_tokens - 4, dtype=mx.int32)
    tail_lens = mx.full((lq,), tail_len, dtype=mx.int32)
    scale = 1.0 / math.sqrt(head_dim)

    got = qsa_nax.sparse_gqa_attention_nvfp4(
        q, (kw, ks), (vw, vs), sel, q_offset=key_tokens - lq, scale=scale
    )
    ref = qsa_nax.sparse_gqa_attention(
        q, k_deq, v_deq, sel, q_offset=key_tokens - lq, scale=scale, splits=1
    )
    mx.eval(got, ref)
    max_diff = float(mx.max(mx.abs(got.astype(mx.float32) - ref.astype(mx.float32))).item())
    assert max_diff == 0.0, f"NAX NVFP4 vs BF16-deq max_diff={max_diff}"


@pytest.mark.parametrize("gqa", [8, 12])
@pytest.mark.parametrize("tail_len", [0, 3])
def test_sparse_gqa_decode_nvfp4_parity(gqa, tail_len):
    mx.random.seed(200 + gqa + tail_len)
    kv_heads = 2
    q_heads = kv_heads * gqa
    head_dim = 256
    key_tokens = 4096
    n_sel = 512

    q = mx.random.normal((1, q_heads, 1, head_dim), dtype=mx.bfloat16) * 0.4
    k = mx.random.normal((1, kv_heads, key_tokens, head_dim), dtype=mx.bfloat16) * 0.4
    v = mx.random.normal((1, kv_heads, key_tokens, head_dim), dtype=mx.bfloat16) * 0.4
    kw, ks = qsa_nax.quantize_nvfp4_qat(k)
    vw, vs = qsa_nax.quantize_nvfp4_qat(v)
    k_deq = mx.dequantize(kw, ks, group_size=16, bits=4, mode="nvfp4").astype(mx.bfloat16)
    v_deq = mx.dequantize(vw, vs, group_size=16, bits=4, mode="nvfp4").astype(mx.bfloat16)

    rng = np.random.default_rng(19 + gqa)
    sel_blocks = np.sort(rng.choice(key_tokens // 4 - 1, size=n_sel, replace=False)).astype(
        np.int32
    )
    toks = np.concatenate([sel_blocks[:, None] * 4 + np.arange(4)]).reshape(-1)
    if tail_len:
        toks = np.concatenate([toks, np.arange(key_tokens - 4, key_tokens - 4 + tail_len)])
    token_indices = mx.array(toks, dtype=mx.int32)
    scale = 1.0 / math.sqrt(head_dim)

    got = qsa_nax.sparse_gqa_decode_nvfp4(
        q, (kw, ks), (vw, vs), token_indices, scale=scale
    )
    gathered_k = k_deq[:, :, token_indices, :]
    gathered_v = v_deq[:, :, token_indices, :]
    ref = mx.fast.scaled_dot_product_attention(q, gathered_k, gathered_v, scale=scale)
    mx.eval(got, ref)
    max_diff = float(mx.max(mx.abs(got.astype(mx.float32) - ref.astype(mx.float32))).item())
    assert max_diff < 2e-3, f"Fused NVFP4 decode max_diff={max_diff}"


def test_gather_dequant_nvfp4_kv_rows_parity():
    mx.random.seed(301)
    k = mx.random.normal((2, 2, 128, 256), dtype=mx.bfloat16)
    kw, ks = qsa_nax.quantize_nvfp4_qat(k)
    k_deq = mx.dequantize(kw, ks, group_size=16, bits=4, mode="nvfp4").astype(mx.bfloat16)
    idx = mx.array(
        [[0, 5, 17, 63, 127, 42], [12, 1, 99, 100, 3, 7]], dtype=mx.int32
    )
    got = qsa_fast._gather_dequant_nvfp4_kv_rows((kw, ks), idx, out_dtype=mx.bfloat16)
    ref = mx.take_along_axis(k_deq, idx[:, None, :, None], axis=2)
    mx.eval(got, ref)
    assert float(mx.max(mx.abs(got.astype(mx.float32) - ref.astype(mx.float32))).item()) == 0.0


def test_fp8_indexer_head_scores_and_over_128k():
    mx.random.seed(401)
    # 1. Standard batch & multi-row parity vs FP32 reference.
    q = mx.random.normal((2, 3, 4, 128), dtype=mx.bfloat16) * 0.5
    k_bf16 = mx.random.normal((2, 2048, 128), dtype=mx.bfloat16) * 0.5
    k_fp8 = mx.to_fp8(k_bf16)
    k_ref = mx.from_fp8(k_fp8, mx.float32)
    got = qsa_fast._fp8_indexer_head_scores(q, k_fp8, head_dim=128)
    ref = mx.einsum("blhd,bpd->blhp", q.astype(mx.float32), k_ref)
    mx.eval(got, ref)
    max_diff = float(mx.max(mx.abs(got - ref)).item())
    assert max_diff < 1e-4, f"FP8 head scores max_diff={max_diff}"

    # 2. >128K token context (P = 36,000 blocks = 144,000 tokens): zero FP32 [B,P,D] buffer.
    q_long = mx.random.normal((1, 1, 4, 128), dtype=mx.bfloat16) * 0.5
    k_long_fp8 = mx.to_fp8(mx.random.normal((1, 36000, 128), dtype=mx.bfloat16) * 0.5)
    got_long = qsa_fast._fp8_indexer_head_scores(q_long, k_long_fp8, head_dim=128)
    mx.eval(got_long)
    assert got_long.shape == (1, 1, 4, 36000)
    assert bool(mx.all(mx.isfinite(got_long)).item())


@pytest.mark.skipif(not qsa_nax.nax_available(), reason="M5 NAX required")
def test_indexer_nax_fp8_parity():
    from omlx.patches.glm_moe_dsa.indexer_nax import indexer_scores_nax

    mx.random.seed(402)
    q = mx.random.normal((64, 4, 128), dtype=mx.bfloat16) * 0.5
    k_bf16 = mx.random.normal((1024, 128), dtype=mx.bfloat16) * 0.5
    k_fp8 = mx.to_fp8(k_bf16)
    k_deq = mx.from_fp8(k_fp8, mx.bfloat16)
    weights = mx.full((64, 4), 1.0 / math.sqrt(128.0), dtype=mx.bfloat16)

    got = indexer_scores_nax(q, k_fp8, weights, before=4096 - 64, pool_len=1024, ratio=4)
    ref = indexer_scores_nax(q, k_deq, weights, before=4096 - 64, pool_len=1024, ratio=4)
    mx.eval(got, ref)
    assert got is not None and ref is not None
    # Compare finite (unmasked) positions.
    finite = mx.isfinite(ref)
    max_diff = float(
        mx.max(
            mx.where(finite, mx.abs(got.astype(mx.float32) - ref.astype(mx.float32)), 0.0)
        ).item()
    )
    assert max_diff == 0.0, f"NAX FP8 indexer max_diff={max_diff}"


def test_decode_block_selection_scores_masks_fp8_parity():
    mx.random.seed(403)
    key_tokens = 4096
    q = mx.random.normal((1, 4, 2, 128), dtype=mx.bfloat16) * 0.5
    k_fp8 = mx.to_fp8(mx.random.normal((1, key_tokens // 4, 128), dtype=mx.bfloat16) * 0.5)
    k_deq = mx.from_fp8(k_fp8, mx.bfloat16)

    got = qsa_fast.decode_block_selection_scores_masks(
        q, k_fp8, head_dim=128, past_len=key_tokens - 2, compress_ratio=4, block_topk=512
    )
    ref = qsa_fast.decode_block_selection_scores_masks(
        q, k_deq, head_dim=128, past_len=key_tokens - 2, compress_ratio=4, block_topk=512
    )
    assert got is not None
    if ref is None:
        head_scores = qsa_fast._portable_indexer_head_scores(
            q.transpose(0, 2, 1, 3), k_deq, 128
        ).transpose(0, 2, 1, 3)
        ref = qsa_fast.decode_block_selection_masks_rows(
            head_scores,
            head_dim=128,
            past_len=key_tokens - 2,
            compress_ratio=4,
            block_topk=512,
        )
    mx.eval(got, ref)
    assert ref is not None
    assert bool(mx.all(got == ref).item())


def _dummy_indexer_ops():
    def norm(x):
        return x * mx.rsqrt(mx.mean(x * x, axis=-1, keepdims=True) + 1e-6)

    def rope(x, pos):
        return x

    return norm, rope


class _DummyTag:
    pass


def test_compact_fp8_nvfp4_cache_nbytes_and_trim_lifecycle():
    mx.random.seed(501)
    norm, rope = _dummy_indexer_ops()
    cache = QSANVFP4KVCache()

    # Prefill 8192 tokens in 2048-token chunks, pooling after each chunk.
    total = 8192
    chunk = 2048
    for start in range(0, total, chunk):
        k = mx.random.normal((1, 2, chunk, 256), dtype=mx.bfloat16)
        v = mx.random.normal((1, 2, chunk, 256), dtype=mx.bfloat16)
        ik = mx.random.normal((1, chunk, 128), dtype=mx.bfloat16)
        pos = mx.arange(start, start + chunk, dtype=mx.int32)[None, :]
        cache.update_and_fetch(k, v)
        cache.update_indexer(ik, pos)
        pooled = cache.pooled_indexer_keys(4, norm, rope, cache_tag="idx")
        mx.eval(pooled)

    assert cache.offset == total
    assert cache.indexer_aligned_with(total)
    assert cache.compressed_index_keys.dtype == mx.uint8
    assert cache.compressed_index_keys.shape == (1, total // 4, 128)
    # Raw tail must have been evicted down to <= 16 tokens (~4 KB)!
    assert cache.index_keys.shape[1] <= 16
    # Theoretical 608 B/tok/layer at 8192 tokens = 4,980,736 bytes (+ tiny tail <= 16 KB).
    expected_kv_idx = total * 608
    assert cache.nbytes <= expected_kv_idx + 64 * 1024, (
        f"cache.nbytes={cache.nbytes} exceeded theoretical {expected_kv_idx} + slack"
    )

    # Append 5 tokens (MTP verify window) and rollback 3 tokens (crossing block boundary).
    k5 = mx.random.normal((1, 2, 5, 256), dtype=mx.bfloat16)
    v5 = mx.random.normal((1, 2, 5, 256), dtype=mx.bfloat16)
    ik5 = mx.random.normal((1, 5, 128), dtype=mx.bfloat16)
    pos5 = mx.arange(total, total + 5, dtype=mx.int32)[None, :]
    cache.update_and_fetch(k5, v5)
    cache.update_indexer(ik5, pos5)
    pooled_before = cache.pooled_indexer_keys(4, norm, rope, cache_tag="idx")
    mx.eval(pooled_before)
    assert cache.offset == total + 5

    cache.trim(3)
    assert cache.offset == total + 2
    assert cache.indexer_aligned_with(total + 2)
    # Append 2 more tokens to complete block total//4 + 1 using preserved raw tail!
    k2 = mx.random.normal((1, 2, 2, 256), dtype=mx.bfloat16)
    v2 = mx.random.normal((1, 2, 2, 256), dtype=mx.bfloat16)
    ik2 = mx.random.normal((1, 2, 128), dtype=mx.bfloat16)
    pos2 = mx.arange(total + 2, total + 4, dtype=mx.int32)[None, :]
    cache.update_and_fetch(k2, v2)
    cache.update_indexer(ik2, pos2)
    pooled_after = cache.pooled_indexer_keys(4, norm, rope, cache_tag="idx")
    mx.eval(pooled_after)
    assert pooled_after.shape == (1, total // 4 + 1, 128)

    # Block-aligned trim past tail window (to 4096 tokens) succeeds.
    cache.trim(cache.offset - 4096)
    assert cache.offset == 4096
    assert cache.indexer_aligned_with(4096)
    assert cache.compressed_index_keys.shape == (1, 1024, 128)

    # Unaligned trim past tail window (to 2001 tokens) fails closed.
    with pytest.raises(ValueError, match="unaligned offset"):
        cache._trim_indexer(2001)


def test_batch_qsa_nvfp4_merge_extend_filter_extract_and_rollback():
    mx.random.seed(502)
    norm, rope = _dummy_indexer_ops()
    idx_tag = _DummyTag()

    def _make_warm(length: int):
        c = QSANVFP4KVCache()
        k = mx.random.normal((1, 2, length, 256), dtype=mx.bfloat16)
        v = mx.random.normal((1, 2, length, 256), dtype=mx.bfloat16)
        ik = mx.random.normal((1, length, 128), dtype=mx.bfloat16)
        pos = mx.arange(length, dtype=mx.int32)[None, :]
        c.update_and_fetch(k, v)
        c.update_indexer(ik, pos)
        c.pooled_indexer_keys(4, norm, rope, cache_tag=idx_tag)
        return c

    c0 = _make_warm(1024)
    c1 = _make_warm(514)
    batch = BatchQSANVFP4KVCache.merge([c0, c1])
    assert isinstance(batch, BatchQSANVFP4KVCache)
    assert batch.size() == 1024
    assert batch.indexer_aligned_with(1024, batch=2)

    # Append 4 tokens (e.g., MTP verify window) + speculative vector rollback via prepare/finalize.
    batch.update_and_fetch(
        mx.random.normal((2, 2, 4, 256), dtype=mx.bfloat16),
        mx.random.normal((2, 2, 4, 256), dtype=mx.bfloat16),
    )
    batch.update_indexer(
        mx.random.normal((2, 4, 128), dtype=mx.bfloat16),
        mx.array([[1024, 1025, 1026, 1027], [514, 515, 516, 517]], dtype=mx.int32),
    )
    pooled = batch.pooled_indexer_rows(
        batch.left_padding.tolist(), 4, norm, rope, cache_tag=idx_tag
    )
    mx.eval(pooled)
    assert pooled.dtype == mx.uint8

    # Vector rollback: row 0 drops 1 token, row 1 drops 3 tokens.
    batch.prepare(lengths=[1027, 515], right_padding=[1, 3])
    batch.finalize()
    assert batch.indexer_aligned_with(batch._idx, batch=2)

    # Extend with another warm singleton converted to batch.
    c2 = _make_warm(768).to_batch([0])
    assert isinstance(c2, BatchQSANVFP4KVCache)
    batch.extend(c2)
    assert batch.left_padding.shape == (3,)
    assert batch.indexer_aligned_with(batch._idx, batch=3)

    # Filter & extract.
    batch.filter([0, 2])
    assert batch.left_padding.shape == (2,)
    assert batch.indexer_aligned_with(batch._idx, batch=2)
    ext = batch.extract(1)
    assert isinstance(ext, QSANVFP4KVCache)
    assert ext.offset == 768
    assert ext.indexer_aligned_with(768)


def test_qwen4_attention_nvfp4_fp8_end_to_end_prefill_and_decode():
    mx.random.seed(601)
    cfg = TextConfig(
        model_type="qwen4_moe",
        hidden_size=512,
        num_hidden_layers=2,
        num_attention_heads=16,
        linear_num_value_heads=4,
        linear_num_key_heads=2,
        linear_key_head_dim=64,
        linear_value_head_dim=64,
        linear_conv_kernel_dim=4,
        num_experts=4,
        num_experts_per_tok=2,
        shared_expert_intermediate_size=256,
        moe_intermediate_size=256,
        rms_norm_eps=1e-6,
        vocab_size=1024,
        num_key_value_heads=2,
        max_position_embeddings=262144,
        head_dim=256,
        indexer_n_heads=4,
        indexer_kv_heads=1,
        indexer_head_dim=128,
        indexer_compress_ratio=4,
        indexer_budget=2048,
        layer_types=["linear_attention", "full_attention"],
        ple_layer_ids=[],
    )
    attn = Qwen4ExpAttention(cfg)
    mx.eval(attn.parameters())

    # Prefill 2560 tokens (> 2048 crossover -> gathered sparse prefill with NVFP4 NAX + FP8 indexer).
    cache = QSANVFP4KVCache()
    x_prefill = mx.random.normal((1, 2560, 512), dtype=mx.bfloat16) * 0.1
    out_prefill = attn(x_prefill, mask="causal", cache=cache)
    mx.eval(out_prefill)
    assert out_prefill.shape == (1, 2560, 512)
    assert bool(mx.all(mx.isfinite(out_prefill)).item())
    assert cache.offset == 2560
    assert cache.compressed_index_keys.dtype == mx.uint8
    assert cache.compressed_index_keys.shape == (1, 640, 128)
    assert cache.index_keys.shape[1] <= 16

    # Decode 4 tokens one by one (gathered NVFP4 fused decode + FP8 indexer decode).
    for _ in range(4):
        x_dec = mx.random.normal((1, 1, 512), dtype=mx.bfloat16) * 0.1
        out_dec = attn(x_dec, mask=None, cache=cache)
        mx.eval(out_dec)
        assert out_dec.shape == (1, 1, 512)
        assert bool(mx.all(mx.isfinite(out_dec)).item())
    assert cache.offset == 2564
    assert cache.compressed_index_keys.shape == (1, 641, 128)

    # Row-exact MTP verify (3 rows) + rollback 2 rows.
    x_ver = mx.random.normal((1, 3, 512), dtype=mx.bfloat16) * 0.1
    out_ver = attn(x_ver, mask="causal", cache=cache, target_verify=True)
    mx.eval(out_ver)
    assert out_ver.shape == (1, 3, 512)
    assert bool(mx.all(mx.isfinite(out_ver)).item())
    cache.trim(2)
    assert cache.offset == 2565
    assert cache.indexer_aligned_with(2565)

    # Batched gathered decode (batch=2) with uneven warm NVFP4+FP8 caches.
    cache2 = QSANVFP4KVCache()
    x_prefill2 = mx.random.normal((1, 2200, 512), dtype=mx.bfloat16) * 0.1
    mx.eval(attn(x_prefill2, mask="causal", cache=cache2))
    batch_cache = BatchQSANVFP4KVCache.merge([cache, cache2])
    x_bdec = mx.random.normal((2, 1, 512), dtype=mx.bfloat16) * 0.1
    out_bdec = attn(x_bdec, mask="left_padded_decode", cache=batch_cache)
    mx.eval(out_bdec)
    assert out_bdec.shape == (2, 1, 512)
    assert bool(mx.all(mx.isfinite(out_bdec)).item())


def test_5tensor_ssd_handler_slice_concat_and_signature_isolation():
    mx.random.seed(701)
    norm, rope = _dummy_indexer_ops()
    idx_tag = _DummyTag()
    cache = QSANVFP4KVCache()
    # 515 tokens = 2 complete 256-token SSD blocks + 3 tail tokens.
    k = mx.random.normal((1, 2, 515, 256), dtype=mx.bfloat16)
    v = mx.random.normal((1, 2, 515, 256), dtype=mx.bfloat16)
    ik = mx.random.normal((1, 515, 128), dtype=mx.bfloat16)
    pos = mx.arange(515, dtype=mx.int32)[None, :]
    cache.update_and_fetch(k, v)
    cache.update_indexer(ik, pos)
    cache.pooled_indexer_keys(4, norm, rope, cache_tag=idx_tag)

    handler = CacheTypeRegistry.get_handler_by_class_name("QSANVFP4KVCache")
    assert isinstance(handler, Qwen4QSANVFP4KVCacheHandler)
    assert handler.supports_block_slicing is True

    extracted = handler.extract_state(cache)
    assert len(extracted["states"]) == 5
    # Aligned to 512 complete tokens (128 FP8 indexer blocks).
    assert handler.get_seq_len(extracted) == 512

    blk0 = handler.slice_state(extracted, 0, 256)
    blk1 = handler.slice_state(extracted, 256, 512)
    assert blk0 is not None and blk1 is not None
    # Exact 256-token block byte size = 256 * 608 = 155,648 bytes!
    blk0_bytes = sum(t.nbytes for t in blk0["states"])
    assert blk0_bytes == 256 * 608

    # Unaligned slice fails closed.
    with pytest.raises(ValueError, match="stride-4 aligned"):
        handler.slice_state(extracted, 0, 255)

    concat = handler.concatenate_states([blk0, blk1])
    restored = handler.reconstruct_cache(concat)
    assert isinstance(restored, QSANVFP4KVCache)
    assert restored.offset == 512
    assert restored.indexer_aligned_with(512)
    assert restored.compressed_index_keys.shape == (1, 128, 128)
    assert bool(
        mx.all(restored.compressed_index_keys == cache.compressed_index_keys[:, :128]).item()
    )
    assert bool(mx.all(restored.keys[0] == cache.keys[0][:, :, :512, :]).item())
    assert bool(mx.all(restored.keys[1] == cache.keys[1][:, :, :512, :]).item())

    # Cross-combo handlers round-trip cleanly.
    for cls, h_cls, n_tensors in (
        (QSANVFP4BF16KVCache, Qwen4QSANVFP4BF16KVCacheHandler, 6),
        (QSAInt8FP8KVCache, Qwen4QSAInt8FP8KVCacheHandler, 7),
        (QSAFP8IndexKVCache, Qwen4QSAFP8IndexKVCacheHandler, 3),
    ):
        c = cls()
        c.update_and_fetch(k[:, :, :256, :], v[:, :, :256, :])
        c.update_indexer(ik[:, :256, :], pos[:, :256])
        if c.is_compact_fp8_indexer:
            c.pooled_indexer_keys(4, norm, rope, cache_tag=idx_tag)
        h = CacheTypeRegistry.get_handler_by_class_name(cls.__name__)
        assert isinstance(h, h_cls)
        ex = h.extract_state(c)
        assert len(ex["states"]) == n_tensors
        sl = h.slice_state(ex, 0, 256)
        rc = h.reconstruct_cache(h.concatenate_states([sl]))
        assert type(rc) is cls and rc.offset == 256

    # Batch NVFP4 handler round-trip.
    b = cache.to_batch([0])
    bh = CacheTypeRegistry.get_handler_by_class_name("BatchQSANVFP4KVCache")
    assert isinstance(bh, Qwen4BatchQSANVFP4KVCacheHandler)
    b_restored = bh.reconstruct_cache(bh.extract_state(b))
    assert isinstance(b_restored, BatchQSANVFP4KVCache)
    assert b_restored.size() == 515

    # Cache compatibility signatures are strictly isolated per QSA layout.
    sig_bf16 = _cache_compat_signature(
        model_name="q4", num_layers=10, block_size=256, layer_cache_types=["QSAKVCache"] * 10
    )
    sig_int8 = _cache_compat_signature(
        model_name="q4",
        num_layers=10,
        block_size=256,
        layer_cache_types=["QSAQuantizedKVCache"] * 10,
    )
    sig_nvfp4 = _cache_compat_signature(
        model_name="q4",
        num_layers=10,
        block_size=256,
        layer_cache_types=["QSANVFP4KVCache"] * 10,
    )
    sig_nvfp4_bf16 = _cache_compat_signature(
        model_name="q4",
        num_layers=10,
        block_size=256,
        layer_cache_types=["QSANVFP4BF16KVCache"] * 10,
    )
    sig_int8_fp8 = _cache_compat_signature(
        model_name="q4",
        num_layers=10,
        block_size=256,
        layer_cache_types=["QSAInt8FP8KVCache"] * 10,
    )
    assert len({sig_bf16, sig_int8, sig_nvfp4, sig_nvfp4_bf16, sig_int8_fp8}) == 5
    assert _qsa_format_version_for_layers(["QSANVFP4KVCache"]) == "qsa_nvfp4_fp8idx_v1"
    assert _canonicalize_layer_cache_types(["BatchQSANVFP4KVCache"]) == ["QSANVFP4KVCache"]


def test_settings_memory_monitor_and_flash_next_warning(caplog):
    # ModelSettings validation & backward-compat.
    s_default = ModelSettings()
    assert s_default.qwen4_qsa_kv_dtype is None
    assert s_default.qwen4_qsa_indexer_kv_dtype == "auto"

    s_nvfp4 = ModelSettings(qwen4_qsa_kv_dtype="nvfp4")
    assert s_nvfp4.qwen4_qsa_kv_dtype == "nvfp4"
    assert s_nvfp4.qwen4_qsa_indexer_kv_dtype == "auto"

    with pytest.raises(ValueError, match="Conflicting"):
        ModelSettings(qwen4_qsa_kv_dtype="nvfp4", qwen4_qsa_kv_bits=8)

    with pytest.raises(ValueError, match="qwen4_qsa_kv_dtype"):
        ModelSettings(qwen4_qsa_kv_dtype="fp4")

    with pytest.raises(ValueError, match="qwen4_qsa_indexer_kv_dtype"):
        ModelSettings(qwen4_qsa_indexer_kv_dtype="int4")

    # Runtime resolution + Flash-Next (qwen4_exp) degradation warning check.
    prev_kv, prev_idx = get_qsa_kv_runtime()
    try:
        configure_qsa_kv_runtime(8)
        assert get_qsa_kv_runtime() == ("int8", "bf16")

        configure_qsa_kv_runtime(None, kv_dtype="nvfp4", indexer_kv_dtype="auto")
        assert get_qsa_kv_runtime() == ("nvfp4", "fp8")

        with caplog.at_level(logging.WARNING):
            caplog.clear()
            configure_qwen4_exp_runtime(
                "/tmp/fake-qwen4-moe",
                qsa_kv_dtype="nvfp4",
                model_type="qwen4_moe",
            )
            assert not any("Flash-Next" in r.message for r in caplog.records)

            caplog.clear()
            configure_qwen4_exp_runtime(
                "/tmp/fake-flash-next",
                qsa_kv_dtype="nvfp4",
                model_type="qwen4_exp",
            )
            assert any(
                "Flash-Next" in r.message and r.levelno == logging.WARNING
                for r in caplog.records
            )
    finally:
        configure_qsa_kv_runtime(
            None, kv_dtype=prev_kv, indexer_kv_dtype=prev_idx
        )

    # memory_monitor exact byte pricing (10 QSA layers).
    cfg = SimpleNamespace(
        model_type="qwen4_moe",
        num_key_value_heads=2,
        head_dim=256,
        indexer_head_dim=128,
        indexer_compress_ratio=4,
    )
    nvfp4_caches = [QSANVFP4KVCache() for _ in range(10)]
    int8_fp8_caches = [QSAInt8FP8KVCache() for _ in range(10)]
    full_count, _, _ = collect_kv_layer_specs(nvfp4_caches)
    assert full_count == 10
    assert estimate_qwen4_exp_kv_bytes_per_token(cfg, nvfp4_caches, 2.0) == 6080.0
    assert estimate_qwen4_exp_kv_bytes_per_token(cfg, int8_fp8_caches, 2.0) == 11200.0


def test_native_steel_sparse_gqa_attention_nvfp4_matches_reference():
    from omlx.custom_kernels.attention import fast as attn_fast

    if not attn_fast.is_native_available() or not attn_fast.has_symbol(
        "sparse_gqa_attention_nvfp4"
    ):
        pytest.skip("native sparse_gqa_attention_nvfp4 kernel unavailable")

    mx.random.seed(123)
    prev_nax = qsa_fast._NAX_QSA_MAIN_NVFP4_DISABLED
    prev_native = qsa_fast._NATIVE_QSA_MAIN_NVFP4_DISABLED
    try:
        qsa_fast._NAX_QSA_MAIN_NVFP4_DISABLED = True
        for num_heads in (16, 24):
            for dtype in (mx.bfloat16, mx.float16):
                q = mx.random.normal((1, num_heads, 64, 256)).astype(dtype)
                k = mx.random.normal((1, 2, 4096, 256)).astype(dtype)
                v = mx.random.normal((1, 2, 4096, 256)).astype(dtype)
                k_nv = qsa_nax.quantize_nvfp4_qat(k)
                v_nv = qsa_nax.quantize_nvfp4_qat(v)
                iq = mx.random.normal((1, 64, 4, 128)).astype(dtype)
                pk = mx.to_fp8(mx.random.normal((1, 1024, 128)).astype(dtype))
                mx.eval(q, k_nv[0], k_nv[1], v_nv[0], v_nv[1], iq, pk)

                qsa_fast._NATIVE_QSA_MAIN_NVFP4_DISABLED = False
                out_native = qsa_fast.contiguous_causal_gathered_qsa(
                    q,
                    k_nv,
                    v_nv,
                    iq,
                    None,
                    None,
                    num_query_heads=num_heads,
                    num_key_value_heads=2,
                    head_dim=256,
                    indexer_head_dim=128,
                    compress_ratio=4,
                    token_budget=2048,
                    index_key_norm=lambda x: x,
                    apply_index_rope=lambda x, p: x,
                    pooled_index_keys=pk,
                )
                qsa_fast._NATIVE_QSA_MAIN_NVFP4_DISABLED = True
                out_ref = qsa_fast.contiguous_causal_gathered_qsa(
                    q,
                    k_nv,
                    v_nv,
                    iq,
                    None,
                    None,
                    num_query_heads=num_heads,
                    num_key_value_heads=2,
                    head_dim=256,
                    indexer_head_dim=128,
                    compress_ratio=4,
                    token_budget=2048,
                    index_key_norm=lambda x: x,
                    apply_index_rope=lambda x, p: x,
                    pooled_index_keys=pk,
                )
                mx.eval(out_native, out_ref)
                assert int(mx.sum(mx.isnan(out_native))) == 0
                diff = mx.abs(
                    out_native.astype(mx.float32) - out_ref.astype(mx.float32)
                )
                tol = 0.02 if dtype == mx.bfloat16 else 0.005
                assert float(mx.max(diff)) < tol
    finally:
        qsa_fast._NAX_QSA_MAIN_NVFP4_DISABLED = prev_nax
        qsa_fast._NATIVE_QSA_MAIN_NVFP4_DISABLED = prev_native


def test_memory_monitor_resident_kv_honors_nvfp4_override():
    from omlx.memory_monitor import (
        MemoryMonitor,
        _make_qwen4_exp_prefill_memory_profile,
    )

    cfg = SimpleNamespace(
        model_type="qwen4_moe",
        num_hidden_layers=40,
        num_attention_heads=16,
        num_key_value_heads=2,
        head_dim=256,
        indexer_n_heads=4,
        indexer_head_dim=128,
        indexer_budget=2048,
        indexer_compress_ratio=4,
        full_attention_interval=4,
    )
    profile = _make_qwen4_exp_prefill_memory_profile(cfg, compute_dtype_size=2.0)
    assert profile is not None
    mon = MemoryMonitor(max_kv_cache_memory=None, eviction_enabled=False)
    mon.set_model_info(
        num_layers=40,
        num_kv_heads=2,
        head_dim=256,
        dtype_size=2.0,
        num_attention_heads=16,
        num_kv_cache_layers=10,
        compute_dtype_size=2.0,
        kv_bytes_per_token=6080.0,
        prefill_memory_profile=profile,
    )
    assert mon.is_qwen4_gathered_prefill_profile()
    assert mon.estimate_resident_kv_bytes(262144) == int(6080.0 * 262144)


def _make_tiny_qsa_attention():
    cfg = TextConfig(
        model_type="qwen4_moe",
        hidden_size=512,
        num_hidden_layers=2,
        num_attention_heads=16,
        linear_num_value_heads=4,
        linear_num_key_heads=2,
        linear_key_head_dim=64,
        linear_value_head_dim=64,
        linear_conv_kernel_dim=4,
        num_experts=4,
        num_experts_per_tok=2,
        shared_expert_intermediate_size=256,
        moe_intermediate_size=256,
        rms_norm_eps=1e-6,
        vocab_size=1024,
        num_key_value_heads=2,
        max_position_embeddings=262144,
        head_dim=256,
        indexer_n_heads=4,
        indexer_kv_heads=1,
        indexer_head_dim=128,
        indexer_compress_ratio=4,
        indexer_budget=2048,
        layer_types=["linear_attention", "full_attention"],
        ple_layer_ids=[],
    )
    attn = Qwen4ExpAttention(cfg)
    mx.eval(attn.parameters())
    return attn


def test_nvfp4_short_context_bf16_residency_threshold_and_promotion(monkeypatch):
    mx.random.seed(901)
    assert get_qsa_nvfp4_min_ctx() == 2048
    monkeypatch.setenv("OMLX_QSA_NVFP4_MIN_CTX", "0")
    assert get_qsa_nvfp4_min_ctx() == 0
    assert QSANVFP4KVCache()._bf16_resident is False
    monkeypatch.delenv("OMLX_QSA_NVFP4_MIN_CTX")
    assert get_qsa_nvfp4_min_ctx() == 2048

    try:
        configure_qsa_kv_runtime(kv_dtype="nvfp4", indexer_kv_dtype="fp8", nvfp4_min_ctx=128)
        assert get_qsa_nvfp4_min_ctx() == 128
    finally:
        configure_qsa_kv_runtime(nvfp4_min_ctx=None)
    assert get_qsa_nvfp4_min_ctx() == 2048

    attn = _make_tiny_qsa_attention()
    bf16_cache = QSAKVCache()
    nvfp4_cache = QSANVFP4KVCache()
    assert nvfp4_cache._bf16_resident is True

    # Below 2048: prefill + decode + target_verify + trim are bit-identical to QSAKVCache.
    x_prefill = mx.random.normal((1, 64, 512), dtype=mx.bfloat16) * 0.1
    x_dec = mx.random.normal((1, 1, 512), dtype=mx.bfloat16) * 0.1
    x_ver = mx.random.normal((1, 4, 512), dtype=mx.bfloat16) * 0.1
    out_bf16 = attn(x_prefill, mask="causal", cache=bf16_cache)
    out_nv = attn(x_prefill, mask="causal", cache=nvfp4_cache)
    mx.eval(out_bf16, out_nv)
    assert nvfp4_cache._bf16_resident is True
    assert isinstance(nvfp4_cache.keys, mx.array)
    assert nvfp4_cache.compressed_index_keys is None
    assert float(mx.max(mx.abs(out_bf16.astype(mx.float32) - out_nv.astype(mx.float32)))) == 0.0

    dec_bf16 = attn(x_dec, mask=None, cache=bf16_cache)
    dec_nv = attn(x_dec, mask=None, cache=nvfp4_cache)
    mx.eval(dec_bf16, dec_nv)
    assert nvfp4_cache._bf16_resident is True
    assert float(mx.max(mx.abs(dec_bf16.astype(mx.float32) - dec_nv.astype(mx.float32)))) == 0.0

    ver_bf16 = attn(x_ver, mask="causal", cache=bf16_cache, target_verify=True)
    ver_nv = attn(x_ver, mask="causal", cache=nvfp4_cache, target_verify=True)
    mx.eval(ver_bf16, ver_nv)
    assert nvfp4_cache._bf16_resident is True
    assert float(mx.max(mx.abs(ver_bf16.astype(mx.float32) - ver_nv.astype(mx.float32)))) == 0.0

    # Rollback below threshold preserves BF16 residency and alignment.
    nvfp4_cache.trim(3)
    bf16_cache.trim(3)
    assert nvfp4_cache.offset == 66
    assert nvfp4_cache._bf16_resident is True
    assert nvfp4_cache.indexer_aligned_with(66)

    # Advance near threshold (2046), still BF16-resident.
    x_mid = mx.random.normal((1, 2046 - 66, 512), dtype=mx.bfloat16) * 0.1
    mx.eval(attn(x_mid, mask="causal", cache=nvfp4_cache))
    assert nvfp4_cache.offset == 2046
    assert nvfp4_cache._bf16_resident is True

    # Cross threshold (2046 + 4 = 2050 >= 2048) via DFlash2-style verify, then rollback 3 -> 2047.
    x_cross = mx.random.normal((1, 4, 512), dtype=mx.bfloat16) * 0.1
    out_cross = attn(x_cross, mask="causal", cache=nvfp4_cache, target_verify=True)
    mx.eval(out_cross)
    assert bool(mx.all(mx.isfinite(out_cross)).item())
    assert nvfp4_cache._bf16_resident is False
    assert isinstance(nvfp4_cache.keys, tuple) and len(nvfp4_cache.keys) == 2
    assert nvfp4_cache.compressed_index_keys is not None
    assert nvfp4_cache.compressed_index_keys.dtype == mx.uint8
    assert nvfp4_cache.indexer_aligned_with(2050)

    nvfp4_cache.trim(3)
    assert nvfp4_cache.offset == 2047
    # One-way promotion latch prevents ping-pong back to BF16 after rollback.
    assert nvfp4_cache._bf16_resident is False
    assert nvfp4_cache.indexer_aligned_with(2047)

    # Next verify across QSA sparse crossover (2047 -> 2055 -> 2052) runs cleanly.
    x_sparse = mx.random.normal((1, 8, 512), dtype=mx.bfloat16) * 0.1
    out_sparse = attn(x_sparse, mask="causal", cache=nvfp4_cache, target_verify=True)
    mx.eval(out_sparse)
    assert bool(mx.all(mx.isfinite(out_sparse)).item())
    assert nvfp4_cache.offset == 2055
    assert nvfp4_cache.indexer_aligned_with(2055)


def test_nvfp4_short_context_batch_mixed_merge_extend_extract_and_rollback():
    mx.random.seed(902)
    attn = _make_tiny_qsa_attention()

    # Two short BF16-resident caches (< 2048) merge into a BF16-resident batch cache.
    c0 = QSANVFP4KVCache()
    c1 = QSANVFP4KVCache()
    mx.eval(attn(mx.random.normal((1, 64, 512), dtype=mx.bfloat16) * 0.1, mask="causal", cache=c0))
    mx.eval(attn(mx.random.normal((1, 128, 512), dtype=mx.bfloat16) * 0.1, mask="causal", cache=c1))
    assert c0._bf16_resident and c1._bf16_resident

    batch_bf16 = BatchQSANVFP4KVCache.merge([c0, c1])
    assert isinstance(batch_bf16, BatchQSANVFP4KVCache)
    assert batch_bf16._bf16_resident is True
    assert isinstance(batch_bf16.kv_cache.keys, mx.array)

    out_dec = attn(
        mx.random.normal((2, 1, 512), dtype=mx.bfloat16) * 0.1,
        mask="left_padded_decode",
        cache=batch_bf16,
    )
    mx.eval(out_dec)
    assert bool(mx.all(mx.isfinite(out_dec)).item())
    assert batch_bf16._bf16_resident is True

    # Ragged rollback on BF16-resident BatchQSANVFP4KVCache.
    batch_bf16.prepare(lengths=[129, 65], right_padding=[1, 2])
    batch_bf16.finalize()
    assert batch_bf16.indexer_aligned_with(batch_bf16._idx, batch=2)
    ext_short = batch_bf16.extract(0)
    assert isinstance(ext_short, QSANVFP4KVCache) and ext_short._bf16_resident is True

    # Mixed merge: BF16-resident short cache + NVFP4-promoted long cache.
    c_long = QSANVFP4KVCache()
    mx.eval(attn(mx.random.normal((1, 2200, 512), dtype=mx.bfloat16) * 0.1, mask="causal", cache=c_long))
    assert c_long._bf16_resident is False

    mixed = BatchQSANVFP4KVCache.merge([ext_short, c_long])
    assert isinstance(mixed, BatchQSANVFP4KVCache)
    assert mixed._bf16_resident is False
    assert isinstance(mixed.kv_cache.keys, tuple)
    out_mixed = attn(
        mx.random.normal((2, 1, 512), dtype=mx.bfloat16) * 0.1,
        mask="left_padded_decode",
        cache=mixed,
    )
    mx.eval(out_mixed)
    assert bool(mx.all(mx.isfinite(out_mixed)).item())

    # Batch extend of BF16-resident batch with promoted singleton batch promotes cleanly.
    c_short2 = QSANVFP4KVCache()
    mx.eval(attn(mx.random.normal((1, 48, 512), dtype=mx.bfloat16) * 0.1, mask="causal", cache=c_short2))
    b_left = c_short2.to_batch([0])
    assert b_left._bf16_resident is True
    b_left.extend(c_long.to_batch([0]))
    assert b_left._bf16_resident is False
    assert b_left.indexer_aligned_with(b_left._idx, batch=2)

    # Batch promotion upon crossing threshold via attention step.
    c_a = QSANVFP4KVCache()
    c_b = QSANVFP4KVCache()
    mx.eval(attn(mx.random.normal((1, 2040, 512), dtype=mx.bfloat16) * 0.1, mask="causal", cache=c_a))
    mx.eval(attn(mx.random.normal((1, 2044, 512), dtype=mx.bfloat16) * 0.1, mask="causal", cache=c_b))
    b_cross = BatchQSANVFP4KVCache.merge([c_a, c_b])
    assert b_cross._bf16_resident is True
    out_bcross = attn(
        mx.random.normal((2, 8, 512), dtype=mx.bfloat16) * 0.1,
        mask=b_cross.make_mask(8),
        cache=b_cross,
        target_verify=True,
    )
    mx.eval(out_bcross)
    assert bool(mx.all(mx.isfinite(out_bcross)).item())
    assert b_cross._bf16_resident is False
    assert b_cross.indexer_aligned_with(b_cross._idx, batch=2)


def test_nvfp4_short_context_ssd_handler_export_roundtrip():
    mx.random.seed(903)
    attn = _make_tiny_qsa_attention()
    cache = QSANVFP4KVCache()
    mx.eval(attn(mx.random.normal((1, 515, 512), dtype=mx.bfloat16) * 0.1, mask="causal", cache=cache))
    assert cache._bf16_resident is True

    # SSD handler exports valid 5-tensor NVFP4 blocks without mutating live BF16 residency.
    handler = CacheTypeRegistry.get_handler_by_class_name("QSANVFP4KVCache")
    extracted = handler.extract_state(cache)
    assert cache._bf16_resident is True
    assert len(extracted["states"]) == 5
    assert handler.get_seq_len(extracted) == 512
    blk0 = handler.slice_state(extracted, 0, 256)
    assert sum(t.nbytes for t in blk0["states"]) == 256 * 608

    restored = handler.reconstruct_cache(extracted)
    assert isinstance(restored, QSANVFP4KVCache)
    assert restored._bf16_resident is False
    assert restored.offset == 512
    assert restored.indexer_aligned_with(512)
    out_cont = attn(
        mx.random.normal((1, 1600, 512), dtype=mx.bfloat16) * 0.1,
        mask="causal",
        cache=restored,
    )
    mx.eval(out_cont)
    assert bool(mx.all(mx.isfinite(out_cont)).item())
    assert restored.offset == 2112
    assert restored.compressed_index_keys.shape == (1, 528, 128)

    # Batch NVFP4 handler roundtrip from BF16-resident batch cache.
    b_cache = cache.to_batch([0])
    assert b_cache._bf16_resident is True
    bh = CacheTypeRegistry.get_handler_by_class_name("BatchQSANVFP4KVCache")
    b_restored = bh.reconstruct_cache(bh.extract_state(b_cache))
    assert isinstance(b_restored, BatchQSANVFP4KVCache)
    assert b_restored._bf16_resident is False
    assert b_restored.size() == 515

    # QSANVFP4BF16KVCache short-context + SSD roundtrip + threshold promotion.
    bf16_idx_cache = QSANVFP4BF16KVCache()
    mx.eval(attn(mx.random.normal((1, 512, 512), dtype=mx.bfloat16) * 0.1, mask="causal", cache=bf16_idx_cache))
    assert bf16_idx_cache._bf16_resident is True
    h6 = CacheTypeRegistry.get_handler_by_class_name("QSANVFP4BF16KVCache")
    ex6 = h6.extract_state(bf16_idx_cache)
    assert len(ex6["states"]) == 6 and bf16_idx_cache._bf16_resident is True
    rc6 = h6.reconstruct_cache(ex6)
    assert isinstance(rc6, QSANVFP4BF16KVCache) and rc6._bf16_resident is False and rc6.offset == 512
    mx.eval(attn(mx.random.normal((1, 1600, 512), dtype=mx.bfloat16) * 0.1, mask="causal", cache=bf16_idx_cache))
    assert bf16_idx_cache._bf16_resident is False and isinstance(bf16_idx_cache.keys, tuple)
