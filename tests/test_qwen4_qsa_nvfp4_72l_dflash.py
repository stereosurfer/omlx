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

from mlx_vlm.models.qwen4_exp import config as q4_config
from mlx_vlm.models.qwen4_exp import language as q4_language
from mlx_vlm.models.qwen4_exp import qsa_nax
from mlx_vlm.models.qwen4_exp.language import (
    LanguageModel,
    QSANVFP4KVCache,
    QSAQuantizedKVCache,
    Qwen4ExpAttention,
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


def test_row_exact_gathered_verify_bf16_resident_nvfp4_cache(monkeypatch):
    mx.random.seed(729)
    cfg = q4_config.TextConfig(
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

    # Prefill well below the 2048 token_budget so NVFP4 lazy promotion keeps _bf16_resident=True.
    prompt_len = 160
    x_prefill = (mx.random.normal((1, prompt_len, 512)) * 0.1).astype(mx.bfloat16)
    x_ver = (mx.random.normal((1, 4, 512)) * 0.1).astype(mx.bfloat16)

    cache_ver = QSAQuantizedKVCache(mode="nvfp4")
    cache_ref = QSAQuantizedKVCache(mode="nvfp4")
    assert getattr(cache_ver, "_bf16_resident", False) is True
    assert getattr(cache_ref, "_bf16_resident", False) is True

    mx.eval(attn(x_prefill, mask="causal", cache=cache_ver))
    mx.eval(attn(x_prefill, mask="causal", cache=cache_ref))
    assert getattr(cache_ver, "_bf16_resident", False) is True
    assert cache_ver.offset == prompt_len

    # Serial single-token decode reference.
    ref_outs = []
    for i in range(4):
        out_i = attn(x_ver[:, i : i + 1], mask=None, cache=cache_ref)
        mx.eval(out_i)
        ref_outs.append(out_i)
    ref = mx.concatenate(ref_outs, axis=1)

    # Row-exact gathered verify with _row_exact_verify_armed=True must not crash in quantized_matmul.
    monkeypatch.setattr(q4_language, "_row_exact_verify_armed", lambda: True)
    pos_ids = mx.arange(prompt_len, prompt_len + 4, dtype=mx.int32)[None, :]
    out_ver = attn(
        x_ver,
        mask="causal",
        cache=cache_ver,
        position_ids=pos_ids,
        target_verify=True,
    )
    mx.eval(out_ver, ref)

    assert out_ver.shape == ref.shape
    assert bool(mx.all(mx.isfinite(out_ver)).item())
    max_abs = float(mx.max(mx.abs(out_ver.astype(mx.float32) - ref.astype(mx.float32))).item())
    assert max_abs < 1e-2, f"_bf16_resident row-exact verify vs serial decode max_abs={max_abs}"


def test_inflight_store_and_live_prefix_respect_loop_passes_namespace(
    mock_model, mock_tokenizer
):
    import concurrent.futures

    from omlx.request import Request, SamplingParams
    from omlx.scheduler import _InflightStoreInfo

    scheduler = Scheduler(model=mock_model, tokenizer=mock_tokenizer)
    scheduler.config.paged_cache_block_size = 8192
    scheduler._detect_boundary_snapshot_need = lambda: True
    scheduler._get_model_loop_adapter = lambda: SimpleNamespace(num_passes=3)

    fut: concurrent.futures.Future = concurrent.futures.Future()
    scheduler._inflight_store_futures["store-t1"] = fut
    scheduler._inflight_store_info["store-t1"] = _InflightStoreInfo(
        tokens=list(range(284)),
        extra_keys=("loop_passes:1",),
        extra_key_token_start=None,
        extra_key_ranges=None,
    )

    waiter_t1 = Request(
        request_id="wait-t1",
        prompt="t1",
        prompt_token_ids=list(range(291)),
        sampling_params=SamplingParams(loop_passes=1),
    )
    waiter_t3 = Request(
        request_id="wait-t3",
        prompt="t3",
        prompt_token_ids=list(range(291)),
        sampling_params=SamplingParams(loop_passes=3),
    )

    match_t1 = scheduler._find_relevant_inflight_store(waiter_t1)
    assert match_t1 is not None
    assert match_t1[0] == "store-t1"
    assert match_t1[1] is fut
    assert scheduler._find_relevant_inflight_store(waiter_t3) is None

    # Also verify _live_prefix_len respects loop_passes namespace.
    scheduler._prefix_cache_for = lambda _req: object()
    scheduler._abort_keeps_cache = lambda _req: True
    producer_t1 = Request(
        request_id="prod-t1",
        prompt="p1",
        prompt_token_ids=list(range(17000)),
        sampling_params=SamplingParams(loop_passes=1),
    )
    producer_t1.prefix_published_tokens = 0
    producer_t1.cached_tokens = 0
    waiter_long_t1 = Request(
        request_id="wl-t1",
        prompt="w1",
        prompt_token_ids=list(range(17000)),
        sampling_params=SamplingParams(loop_passes=1),
    )
    waiter_long_t3 = Request(
        request_id="wl-t3",
        prompt="w3",
        prompt_token_ids=list(range(17000)),
        sampling_params=SamplingParams(loop_passes=3),
    )
    assert scheduler._live_prefix_len(waiter_long_t1, producer_t1) >= 8192
    assert scheduler._live_prefix_len(waiter_long_t3, producer_t1) == 0


@pytest.mark.parametrize("start_offset", [256, 259])
@pytest.mark.parametrize("window,accept", [(64, 5), (256, 37), (512, 0)])
def test_compact_fp8_indexer_wide_copy_speculative_rollback_singleton_and_batch(
    start_offset, window, accept
):
    norm, rope = _dummy_indexer_ops()
    reject = window - accept
    expected_len = start_offset + accept

    # Singleton QSANVFP4KVCache path.
    cache = QSANVFP4KVCache()
    assert cache.is_compact_fp8_indexer is True
    k0 = mx.random.normal((1, 2, start_offset, 256), dtype=mx.bfloat16)
    v0 = mx.random.normal((1, 2, start_offset, 256), dtype=mx.bfloat16)
    ik0 = mx.random.normal((1, start_offset, 128), dtype=mx.bfloat16)
    pos0 = mx.arange(start_offset, dtype=mx.int32)[None, :]
    cache.update_and_fetch(k0, v0)
    cache.update_indexer(ik0, pos0)
    mx.eval(cache.pooled_indexer_keys(4, norm, rope, cache_tag="idx"))

    pre_offset = cache._index_offset
    assert pre_offset == start_offset
    cache._speculative_compact_floor = pre_offset
    try:
        kw = mx.random.normal((1, 2, window, 256), dtype=mx.bfloat16)
        vw = mx.random.normal((1, 2, window, 256), dtype=mx.bfloat16)
        ikw = mx.random.normal((1, window, 128), dtype=mx.bfloat16)
        posw = mx.arange(start_offset, start_offset + window, dtype=mx.int32)[None, :]
        cache.update_and_fetch(kw, vw)
        cache.update_indexer(ikw, posw)
        mx.eval(cache.pooled_indexer_keys(4, norm, rope, cache_tag="idx"))
    finally:
        cache._speculative_compact_floor = None

    assert cache.trim(reject) == reject
    assert cache.offset == expected_len
    assert cache.indexer_aligned_with(expected_len)

    # Numerical parity against a non-speculative reference cache over the accepted prefix.
    ref_cache = QSANVFP4KVCache()
    ref_cache.update_and_fetch(k0, v0)
    ref_cache.update_indexer(ik0, pos0)
    if accept > 0:
        ref_cache.update_and_fetch(kw[:, :, :accept], vw[:, :, :accept])
        ref_cache.update_indexer(ikw[:, :accept], posw[:, :accept])
    ref_pooled = ref_cache.pooled_indexer_keys(4, norm, rope, cache_tag="idx")
    got_pooled = cache.pooled_indexer_keys(4, norm, rope, cache_tag="idx")
    mx.eval(ref_pooled, got_pooled)
    assert mx.array_equal(got_pooled, ref_pooled).item()

    # Subsequent non-speculative step compacts index_keys back to <= 19.
    k1 = mx.random.normal((1, 2, 1, 256), dtype=mx.bfloat16)
    v1 = mx.random.normal((1, 2, 1, 256), dtype=mx.bfloat16)
    ik1 = mx.random.normal((1, 1, 128), dtype=mx.bfloat16)
    pos1 = mx.array([[expected_len]], dtype=mx.int32)
    cache.update_and_fetch(k1, v1)
    cache.update_indexer(ik1, pos1)
    mx.eval(cache.pooled_indexer_keys(4, norm, rope, cache_tag="idx"))
    assert cache.index_keys.shape[1] <= 19

    # BatchQSAQuantizedKVCache path (via QSANVFP4KVCache.merge([cache_b])).
    cache_b = QSANVFP4KVCache()
    cache_b.update_and_fetch(k0, v0)
    cache_b.update_indexer(ik0, pos0)
    mx.eval(cache_b.pooled_indexer_keys(4, norm, rope, cache_tag="idx"))
    merged = QSANVFP4KVCache.merge([cache_b])
    assert merged.is_compact_fp8_indexer is True
    pre_batch_offset = merged.index_offset
    assert pre_batch_offset == start_offset

    # Seed bank before speculative step.
    mx.eval(merged.pooled_indexer_rows([0], 4, norm, rope, cache_tag="idx"))
    merged._speculative_compact_floor = pre_batch_offset
    try:
        merged.update_and_fetch(kw, vw)
        merged.update_indexer(ikw, posw)
        mx.eval(merged.pooled_indexer_rows([0], 4, norm, rope, cache_tag="idx"))
    finally:
        merged._speculative_compact_floor = None

    assert merged.trim(reject) == reject
    assert merged.offset == expected_len
    assert merged.indexer_aligned_with(expected_len)

    merged.update_and_fetch(k1, v1)
    merged.update_indexer(ik1, pos1)
    mx.eval(merged.pooled_indexer_rows([0], 4, norm, rope, cache_tag="idx"))
    assert merged.index_keys.shape[1] <= 19


def test_reconcile_mtp_to_standard_preserves_loop_passes_and_avoids_empty_qsa_block_mismatch(
    monkeypatch,
):
    import omlx.patches.mlx_lm_mtp.batch_generator as bg
    from omlx.cache.type_handlers import Qwen4QSANVFP4KVCacheHandler

    norm, rope = _dummy_indexer_ops()

    def _mk_cache():
        c1 = QSANVFP4KVCache()
        c2 = QSANVFP4KVCache()
        c2._loop_pass_index = 2
        return [c1, c2]

    old_cache = _mk_cache()
    for c in old_cache:
        c._loop_passes = 1
        c._loop_cd_thinking = True

    fresh_cache = _mk_cache()
    assert all(getattr(c, "_loop_passes", None) is None for c in fresh_cache)
    assert all(getattr(c, "_loop_cd_thinking", None) is None for c in fresh_cache)

    monkeypatch.setattr(bg, "_rebuild_singleton_cache", lambda _model: fresh_cache)

    def _fake_model(tokens, cache=None):
        assert all(getattr(c, "_loop_passes", None) == 1 for c in cache)
        assert all(getattr(c, "_loop_cd_thinking", None) is True for c in cache)
        n = int(tokens.shape[1])
        c0 = cache[0]
        k = mx.random.normal((1, 2, n, 256), dtype=mx.bfloat16)
        v = mx.random.normal((1, 2, n, 256), dtype=mx.bfloat16)
        ik = mx.random.normal((1, n, 128), dtype=mx.bfloat16)
        pos = mx.arange(c0.offset, c0.offset + n, dtype=mx.int32)[None, :]
        c0.update_and_fetch(k, v)
        c0.update_indexer(ik, pos)
        mx.eval(c0.pooled_indexer_keys(4, norm, rope, cache_tag="idx"))
        return mx.zeros((1, n, 32), dtype=mx.float32)

    gen_batch = SimpleNamespace(
        model=_fake_model,
        prompt_cache=old_cache,
        tokens=[[1, 2, 3, 4]],
        prefill_step_size=512,
        logits_processors=None,
        _next_tokens=None,
        _next_logprobs=None,
        _token_context=[None],
    )
    state = SimpleNamespace(
        uid="req-test",
        queue=[(5, mx.zeros((32,), dtype=mx.float32), "draft")],
    )

    ok = bg._reconcile_mtp_to_standard(gen_batch, state)
    assert ok is True
    assert gen_batch.prompt_cache is fresh_cache
    assert all(getattr(c, "_loop_passes", None) == 1 for c in gen_batch.prompt_cache)
    assert all(
        getattr(c, "_loop_cd_thinking", None) is True for c in gen_batch.prompt_cache
    )

    handler = Qwen4QSANVFP4KVCacheHandler()
    pre_inactive = {"states": handler.serialize_state(old_cache[1])}
    post_inactive = {"states": handler.serialize_state(gen_batch.prompt_cache[1])}
    merged_inactive = handler.concatenate_states([pre_inactive, post_inactive])
    assert all(x is None for x in merged_inactive["states"])


def test_batch_compact_fp8_indexer_floor_respects_padding_and_ragged_tail(
    monkeypatch,
):
    norm, rope = _dummy_indexer_ops()
    c_long = QSANVFP4KVCache()
    c_short = QSANVFP4KVCache()
    k_long = mx.random.normal((1, 2, 128, 256), dtype=mx.bfloat16)
    v_long = mx.random.normal((1, 2, 128, 256), dtype=mx.bfloat16)
    ik_long = mx.random.normal((1, 128, 128), dtype=mx.bfloat16)
    pos_long = mx.arange(128, dtype=mx.int32)[None, :]
    c_long.update_and_fetch(k_long, v_long)
    c_long.update_indexer(ik_long, pos_long)
    mx.eval(c_long.pooled_indexer_keys(4, norm, rope, cache_tag="idx"))

    # Shorter row gets left padding = 12 when merged with length-128 row.
    k_short = mx.random.normal((1, 2, 116, 256), dtype=mx.bfloat16)
    v_short = mx.random.normal((1, 2, 116, 256), dtype=mx.bfloat16)
    ik_short = mx.random.normal((1, 116, 128), dtype=mx.bfloat16)
    pos_short = mx.arange(116, dtype=mx.int32)[None, :]
    c_short.update_and_fetch(k_short, v_short)
    c_short.update_indexer(ik_short, pos_short)
    mx.eval(c_short.pooled_indexer_keys(4, norm, rope, cache_tag="idx"))

    merged = QSANVFP4KVCache.merge([c_long, c_short])
    paddings = [0, 12]
    pre_offset = merged.index_offset
    assert pre_offset == 128
    mx.eval(merged.pooled_indexer_rows(paddings, 4, norm, rope, cache_tag="idx"))

    # Simulate an unfinalized ragged tail of 5 tokens on row 1 during pooled compaction.
    # Expected row floors:
    # row 0: 0 + ((128 - 0 - 0) // 4) * 4 = 128
    # row 1: 12 + ((128 - 12 - 5) // 4) * 4 = 12 + 108 = 120
    # (Without subtracting tails[1], row 1 floor would be 128 and evict tokens 120..127.)
    expected_min_keep = 120
    merged._speculative_compact_floor = pre_offset
    try:
        ikw = mx.random.normal((2, 64, 128), dtype=mx.bfloat16)
        posw = mx.broadcast_to(
            mx.arange(pre_offset, pre_offset + 64, dtype=mx.int32)[None, :], (2, 64)
        )
        merged.update_indexer(ikw, posw)
        monkeypatch.setattr(merged, "ragged_tails", lambda: [0, 5])
        mx.eval(merged.pooled_indexer_rows(paddings, 4, norm, rope, cache_tag="idx"))
    finally:
        merged._speculative_compact_floor = None

    assert getattr(merged, "_raw_tail_start", 0) == expected_min_keep


def test_language_model_speculative_floor_reentrant_and_clears_on_exception(
    monkeypatch,
):
    dummy_lm = LanguageModel.__new__(LanguageModel)
    dummy_lm.model = SimpleNamespace(loop=None)
    dummy_lm._discard_ple_snapshots = lambda _caches: None

    aborted = []

    class _Tx:
        def abort(self):
            aborted.append(True)

    monkeypatch.setattr(
        q4_language, "start_speculative_cache", lambda _caches, _w: _Tx()
    )

    c = QSANVFP4KVCache()
    c._index_offset = 200
    seen_floors = []

    def _fake_super(self, inputs, inputs_embeds, mask, cache, **kwargs):
        seen_floors.append(getattr(cache[0], "_speculative_compact_floor", None))
        return SimpleNamespace(hidden_states=[mx.zeros((1, 1, 4))])

    monkeypatch.setattr(q4_language.Qwen3_5LanguageModel, "__call__", _fake_super)

    # 1. Nested call preserves smaller outer floor (100) and restores it on exit.
    c._speculative_compact_floor = 100
    dummy_lm(
        mx.zeros((1, 4), dtype=mx.int32),
        cache=[c],
        return_hidden=True,
        mtp_capture=True,
    )
    assert seen_floors == [100]
    assert c._speculative_compact_floor == 100

    # 2. one_row_step does not touch _speculative_compact_floor.
    c._speculative_compact_floor = None
    seen_floors.clear()
    dummy_lm(
        mx.zeros((1, 1), dtype=mx.int32),
        cache=[c],
        return_hidden=True,
        mtp_capture=True,
    )
    assert seen_floors == [None]
    assert c._speculative_compact_floor is None

    # 3. Exception inside super().__call__ aborts transaction and restores floor.
    def _boom_super(self, inputs, inputs_embeds, mask, cache, **kwargs):
        assert cache[0]._speculative_compact_floor == 200
        raise RuntimeError("boom")

    monkeypatch.setattr(q4_language.Qwen3_5LanguageModel, "__call__", _boom_super)
    with pytest.raises(RuntimeError, match="boom"):
        dummy_lm(
            mx.zeros((1, 4), dtype=mx.int32),
            cache=[c],
            return_hidden=True,
            mtp_capture=True,
        )
    assert aborted == [True]
    assert c._speculative_compact_floor is None


def test_reconcile_mtp_to_standard_batch_list_length_mismatch_and_non_sequence(
    monkeypatch, caplog
):
    import logging

    import omlx.patches.mlx_lm_mtp.batch_generator as bg

    def _fake_model(tokens, cache=None):
        return mx.zeros((1, int(tokens.shape[1]), 32), dtype=mx.float32)

    def _make_gb(old_cache):
        return SimpleNamespace(
            model=_fake_model,
            prompt_cache=old_cache,
            tokens=[[1, 2, 3, 4]],
            prefill_step_size=512,
            logits_processors=None,
            _next_tokens=None,
            _next_logprobs=None,
            _token_context=[None],
        )

    state = SimpleNamespace(
        uid="req-reconcile",
        queue=[(5, mx.zeros((32,), dtype=mx.float32), "draft")],
    )

    # (a) Equal length: list metadata is cloned, mutating old_cache does not affect new_cache.
    old_eq = [QSANVFP4KVCache(), QSANVFP4KVCache()]
    for c in old_eq:
        c._loop_passes = [1]
        c._loop_cd_thinking = [True]
    fresh_eq = [QSANVFP4KVCache(), QSANVFP4KVCache()]
    monkeypatch.setattr(bg, "_rebuild_singleton_cache", lambda _m: fresh_eq)
    gb_eq = _make_gb(old_eq)
    assert bg._reconcile_mtp_to_standard(gb_eq, state) is True
    old_eq[0]._loop_passes.append(99)
    old_eq[0]._loop_cd_thinking.append(False)
    assert fresh_eq[0]._loop_passes == [1]
    assert fresh_eq[0]._loop_cd_thinking == [True]

    # (b) Length mismatch: logs warning and broadcasts carrier metadata to all new caches.
    old_mm = [QSANVFP4KVCache(), QSANVFP4KVCache()]
    old_mm[1]._loop_passes = [1]
    old_mm[1]._loop_cd_thinking = [True]
    fresh_mm = [QSANVFP4KVCache(), QSANVFP4KVCache(), QSANVFP4KVCache()]
    monkeypatch.setattr(bg, "_rebuild_singleton_cache", lambda _m: fresh_mm)
    gb_mm = _make_gb(old_mm)
    with caplog.at_level(logging.WARNING):
        assert bg._reconcile_mtp_to_standard(gb_mm, state) is True
    assert any("length mismatch" in rec.message for rec in caplog.records)
    assert all(c._loop_passes == [1] for c in fresh_mm)
    assert all(c._loop_cd_thinking == [True] for c in fresh_mm)
    old_mm[1]._loop_passes.append(7)
    assert all(c._loop_passes == [1] for c in fresh_mm)

    # (c) Non-sequence prompt_cache: does not raise TypeError and returns True.
    fresh_ns = [QSANVFP4KVCache()]
    monkeypatch.setattr(bg, "_rebuild_singleton_cache", lambda _m: fresh_ns)
    gb_ns = _make_gb(object())
    assert bg._reconcile_mtp_to_standard(gb_ns, state) is True

