# SPDX-License-Identifier: Apache-2.0
"""Integration tests for QSA NVFP4 + Compact FP8 Indexer on 72L Looped, DFlash2 rollback, and QPG=4."""

from __future__ import annotations

from types import SimpleNamespace

import mlx.core as mx
import pytest
from mlx_lm.models.cache import ArraysCache

from omlx.cache.paged_ssd_cache import (
    _canonicalize_layer_cache_types,
    _qsa_format_version_for_layers,
)
from omlx.cache.type_registry import CacheTypeRegistry
from omlx.memory_monitor import estimate_qwen4_exp_kv_bytes_per_token
from omlx.model_settings import (
    ModelSettings,
    resolve_qwen4_qsa_kv_settings,
    validate_kv_compression_settings,
)
from omlx.patches import mlx_vlm_qwen4_exp_compat as compat
from omlx.scheduler import Scheduler

compat.apply_mlx_vlm_qwen4_exp_compat_patch()

from mlx_vlm.models.qwen4_exp import qsa_nax
from mlx_vlm.models.qwen4_exp.language import (
    LanguageModel,
    QSANVFP4KVCache,
    configure_qsa_kv_runtime,
    get_qsa_kv_runtime,
)


def _dummy_indexer_ops():
    def _norm(x):
        return x

    def _rope(x, positions):
        del positions
        return x

    return _norm, _rope


def test_nvfp4_turboquant_scheme_resolution_and_scheduler_guard(
    mock_model, mock_tokenizer
):
    validate_kv_compression_settings("nvfp4", 4)
    with pytest.raises(ValueError, match="nvfp4 requires"):
        validate_kv_compression_settings("nvfp4", 8)

    settings = ModelSettings(
        turboquant_kv_enabled=True,
        turboquant_kv_scheme="nvfp4",
    )
    assert resolve_qwen4_qsa_kv_settings(settings, "qwen4_exp") == (
        None,
        "nvfp4",
        "auto",
    )

    scheduler = Scheduler(model=mock_model, tokenizer=mock_tokenizer)
    scheduler._turboquant_kv_scheme = "nvfp4"
    scheduler._turboquant_kv_bits = 4.0
    caches = [
        ArraysCache(size=2),
        QSANVFP4KVCache(),
        ArraysCache(size=2),
        QSANVFP4KVCache(),
    ]
    assert not scheduler._turboquant_eligible(caches)
    scheduler.model = SimpleNamespace(make_cache=lambda: caches)
    live_types, _, _ = scheduler._infer_live_layer_cache_types()
    assert live_types == [
        "ArraysCache",
        "QSANVFP4KVCache",
        "ArraysCache",
        "QSANVFP4KVCache",
    ]
    assert _canonicalize_layer_cache_types(["BatchQSANVFP4KVCache"]) == [
        "QSANVFP4KVCache"
    ]
    assert _qsa_format_version_for_layers(live_types) == "qsa_nvfp4_fp8idx_v1"


def test_looped_72l_18_qsa_layers_make_cache_and_empty_slot_safety():
    prev_cfg = get_qsa_kv_runtime()
    try:
        configure_qsa_kv_runtime(kv_dtype="nvfp4", indexer_kv_dtype="fp8")

        # Simulate 72-layer Looped config: 8 prelude (2 QSA) + 16 core (4 QSA) * 3 passes + 16 coda (4 QSA)
        # = 72 layer slots with 18 QSA layers (3 full passes across the core -> 2 + 4*3 + 4 = 18 QSA).
        class _Layer:
            def __init__(self, is_linear: bool):
                self.is_linear = is_linear

            def __contains__(self, item: str) -> bool:
                return False

        def _mk_layers(n):
            # Interval-4 full-attention schedule matching Qwen4-35B.
            return [_Layer(is_linear=((i % 4) != 3)) for i in range(n)]

        dummy = SimpleNamespace(
            layers=_mk_layers(72),
            model=SimpleNamespace(loop=SimpleNamespace(core_start=8, core_end=24, num_passes=3)),
        )
        dummy._qsa_kv_dtype, dummy._qsa_indexer_kv_dtype = get_qsa_kv_runtime()
        dummy._make_qsa_cache = LanguageModel._make_qsa_cache.__get__(dummy)
        caches = LanguageModel.make_cache(dummy)

        qsa_slots = [(i, c) for i, c in enumerate(caches) if isinstance(c, QSANVFP4KVCache)]
        assert len(caches) == 72
        assert len(qsa_slots) == 18

        pass1 = [c for idx, c in qsa_slots if idx < 24]
        pass2 = [c for idx, c in qsa_slots if 24 <= idx < 40]
        pass3 = [c for idx, c in qsa_slots if 40 <= idx < 56]
        assert len(pass2) == 4 and all(c._loop_pass_index == 2 for c in pass2)
        assert len(pass3) == 4 and all(c._loop_pass_index == 3 for c in pass3)
        assert all(getattr(c, "_loop_pass_index", None) is None for c in pass1)

        # Populate pass1 caches to simulate T=1 where pass2/pass3 stay completely empty.
        norm, rope = _dummy_indexer_ops()
        for c in pass1:
            k = mx.random.normal((1, 2, 16, 256), dtype=mx.bfloat16)
            v = mx.random.normal((1, 2, 16, 256), dtype=mx.bfloat16)
            ik = mx.random.normal((1, 16, 128), dtype=mx.bfloat16)
            pos = mx.arange(16, dtype=mx.int32)[None, :]
            c.update_and_fetch(k, v)
            c.update_indexer(ik, pos)
            pooled = c.pooled_indexer_keys(4, norm, rope, cache_tag="idx")
            mx.eval(pooled)

        # Trim + memory accounting + handler serialize must not crash with empty trailing loop slots.
        for _, c in qsa_slots:
            trimmed = c.trim(4)
            handler = CacheTypeRegistry.get_handler_for_object(c)
            ser = handler.serialize_state(c)
            restored = handler.deserialize_state(ser)
            assert type(restored) is QSANVFP4KVCache
            if c in pass1:
                assert trimmed == 4 and restored.offset == 12
            else:
                assert trimmed == 0 and restored.offset == 0

        cfg = SimpleNamespace(
            model_type="qwen4_exp",
            num_key_value_heads=2,
            head_dim=256,
            indexer_head_dim=128,
            num_hidden_layers=72,
            linear_num_value_heads=32,
            linear_key_head_dim=128,
            linear_value_head_dim=128,
            linear_num_key_heads=16,
            linear_conv_kernel_dim=4,
            full_attention_interval=4,
        )
        bpt = estimate_qwen4_exp_kv_bytes_per_token(cfg, caches, 2.0)
        assert bpt == pytest.approx(18 * 608.0, rel=0.05)
    finally:
        configure_qsa_kv_runtime(kv_dtype=prev_cfg[0], indexer_kv_dtype=prev_cfg[1])


@pytest.mark.parametrize("window,accept", [(4, 1), (7, 3), (15, 5)])
def test_compact_fp8_indexer_dflash2_rollback_windows(window, accept):
    norm, rope = _dummy_indexer_ops()
    cache = QSANVFP4KVCache()

    total = 256
    k = mx.random.normal((1, 2, total, 256), dtype=mx.bfloat16)
    v = mx.random.normal((1, 2, total, 256), dtype=mx.bfloat16)
    ik = mx.random.normal((1, total, 128), dtype=mx.bfloat16)
    pos = mx.arange(total, dtype=mx.int32)[None, :]
    cache.update_and_fetch(k, v)
    cache.update_indexer(ik, pos)
    pooled_base = cache.pooled_indexer_keys(4, norm, rope, cache_tag="idx")
    mx.eval(pooled_base)
    assert cache.index_keys.shape[1] <= 16

    # Verify step with DFlash2 / ContextCopy draft window followed by rollback to `accept`.
    kw = mx.random.normal((1, 2, window, 256), dtype=mx.bfloat16)
    vw = mx.random.normal((1, 2, window, 256), dtype=mx.bfloat16)
    ikw = mx.random.normal((1, window, 128), dtype=mx.bfloat16)
    posw = mx.arange(total, total + window, dtype=mx.int32)[None, :]
    cache.update_and_fetch(kw, vw)
    cache.update_indexer(ikw, posw)
    pooled_ver = cache.pooled_indexer_keys(4, norm, rope, cache_tag="idx")
    mx.eval(pooled_ver)
    assert cache.index_keys.shape[1] <= 19

    reject = window - accept
    trimmed = cache.trim(reject)
    assert trimmed == reject
    expected_len = total + accept
    assert cache.offset == expected_len
    assert cache.indexer_aligned_with(expected_len)
    assert cache.index_keys.shape[1] <= 19

    pooled_post = cache.pooled_indexer_keys(4, norm, rope, cache_tag="idx")
    mx.eval(pooled_post)
    assert pooled_post.shape == (1, expected_len // 4, 128)


@pytest.mark.parametrize("gqa", [8, 12])
@pytest.mark.parametrize("lq", [1, 3, 5, 7, 17, 64])
def test_nvfp4_qpg4_vs_qpg1_numerical_parity(monkeypatch, gqa, lq):
    if not qsa_nax.nax_available():
        pytest.skip("Metal 4 NAX unavailable")

    mx.random.seed(42 + gqa * 100 + lq)
    kvh = 2
    kl = 4096
    q_offset = kl - lq
    q = (mx.random.normal((1, gqa * kvh, lq, 256)) * 0.2).astype(mx.bfloat16)
    k_bf16 = (mx.random.normal((1, kvh, kl, 256)) * 0.2).astype(mx.bfloat16)
    v_bf16 = (mx.random.normal((1, kvh, kl, 256)) * 0.2).astype(mx.bfloat16)
    kw, ks = qsa_nax.quantize_nvfp4_qat(k_bf16)
    vw, vs = qsa_nax.quantize_nvfp4_qat(v_bf16)

    sel = mx.broadcast_to(
        mx.arange(512, dtype=mx.int32)[None, None, :], (1, lq, 512)
    )
    mx.eval(q, kw, ks, vw, vs, sel)

    monkeypatch.setenv("OMLX_QSA_NVFP4_QPG", "1")
    out1 = qsa_nax.sparse_gqa_attention_nvfp4(
        q, (kw, ks), (vw, vs), sel, q_offset=q_offset
    )
    monkeypatch.setenv("OMLX_QSA_NVFP4_QPG", "4")
    out4 = qsa_nax.sparse_gqa_attention_nvfp4(
        q, (kw, ks), (vw, vs), sel, q_offset=q_offset
    )
    mx.eval(out1, out4)

    assert mx.all(mx.isfinite(out1)).item()
    assert mx.all(mx.isfinite(out4)).item()
    max_diff = mx.max(mx.abs(out1.astype(mx.float32) - out4.astype(mx.float32))).item()
    assert max_diff <= 1e-2, f"QPG=4 vs QPG=1 max_diff={max_diff} (gqa={gqa}, lq={lq})"
