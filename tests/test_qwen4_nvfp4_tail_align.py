# SPDX-License-Identifier: Apache-2.0
"""Regression tests for stride-aligned tail snapshots & native NVFP4 cache logging."""

from __future__ import annotations

from types import SimpleNamespace

import mlx.core as mx
import pytest
from mlx_lm.models.cache import ArraysCache, KVCache

from omlx.cache.hybrid_cache import ModelCacheConfig
from omlx.cache.paged_cache import PagedCacheManager
from omlx.cache.prefix_cache import BlockAwarePrefixCache
from omlx.request import Request, SamplingParams
from omlx.scheduler import Scheduler, SchedulerConfig, displaced_prompt_tail_end


def _bare_scheduler(
    *,
    block_size: int = 8192,
    layer_types: list[str] | None = None,
    minimum_prefix: int = 0,
) -> Scheduler:
    sched = Scheduler.__new__(Scheduler)
    sched.config = SchedulerConfig(paged_cache_block_size=block_size)
    sched.model = SimpleNamespace(minimum_prefill_prefix=(lambda _ids: minimum_prefix))
    sched.paged_ssd_cache_manager = (
        SimpleNamespace(_expected_layer_cache_types=layer_types)
        if layer_types is not None
        else None
    )
    sched._cached_slice_stride = None
    sched._turboquant_kv_bits = None
    sched._turboquant_kv_scheme = "turboquant"
    sched._turboquant_skip_last = True
    sched._boundary_cache_snapshots = {}
    return sched


@pytest.mark.parametrize(
    ("layer_types", "expected_stride"),
    [
        (["ArraysCache", "QSANVFP4KVCache"], 4),
        (["ArraysCache", "QSAInt8FP8KVCache"], 4),
        (["ArraysCache", "QSAFP8IndexKVCache"], 4),
        (["ArraysCache", "QSANVFP4BF16KVCache"], 1),
        (["ArraysCache", "QSAQuantizedKVCache"], 1),
        (["ArraysCache", "QSAKVCache"], 1),
        (["KVCache", "KVCache"], 1),
        (None, 1),
    ],
)
def test_cache_slice_stride_detection(layer_types, expected_stride):
    sched = _bare_scheduler(layer_types=layer_types)
    assert sched._cache_slice_stride() == expected_stride
    # Bare Scheduler.__new__ without _cached_slice_stride attr must still be safe.
    bare = Scheduler.__new__(Scheduler)
    bare.model = None
    assert bare._cache_slice_stride() == 1


def test_infer_live_layer_cache_types_nvfp4_returns_three_tuple(monkeypatch):
    sched = _bare_scheduler()
    sched._turboquant_kv_bits = 4.0
    sched._turboquant_kv_scheme = "nvfp4"
    dummy_caches = [ArraysCache(size=2), KVCache()]
    monkeypatch.setattr("omlx.scheduler.make_prompt_cache", lambda _m: dummy_caches)
    monkeypatch.setattr(sched, "_turboquant_eligible", lambda _cl: True)
    inferred = sched._infer_live_layer_cache_types()
    assert isinstance(inferred, tuple) and len(inferred) == 3
    assert inferred[1] is None


def test_native_nvfp4_qsa_layout_distinguishes_supported_from_unsupported():
    assert Scheduler._is_native_nvfp4_qsa_layout(
        "nvfp4", (["ArraysCache", "QSANVFP4KVCache"], None, None)
    )
    assert Scheduler._is_native_nvfp4_qsa_layout(
        "nvfp4", (["ArraysCache", "QSANVFP4BF16KVCache"], None, None)
    )
    assert not Scheduler._is_native_nvfp4_qsa_layout(
        "nvfp4", (["KVCache", "KVCache"], None, None)
    )
    assert not Scheduler._is_native_nvfp4_qsa_layout(
        "affine4", (["ArraysCache", "QSAKVCache"], None, None)
    )


def test_prefill_tail_plan_aligns_stride4_and_preserves_stride1():
    sched4 = _bare_scheduler(
        block_size=8192, layer_types=["ArraysCache", "QSANVFP4KVCache"]
    )
    req_chat = SimpleNamespace(generation_prompt_start=52546)
    # 49152 < 52546 < 52550 -> aligned down to 52544 (stop_at=52544, end_tail=False)
    assert sched4._prefill_tail_plan(req_chat, 49152, 3399, True) == (52544, False)
    # Already past aligned boundary 52544 -> no redundant tail snapshot
    assert sched4._prefill_tail_plan(req_chat, 52544, 7, True) == (None, False)
    # Aligns straight onto full-block grid 49152 -> handled by aligned boundary
    assert sched4._prefill_tail_plan(
        SimpleNamespace(generation_prompt_start=49154), 49152, 10, True
    ) == (None, False)
    # Raw prompt ending at 5002 -> stop at 5000; ending at 5000 -> capture at end
    raw_req = SimpleNamespace(generation_prompt_start=0)
    assert sched4._prefill_tail_plan(raw_req, 0, 5003, True) == (5000, False)
    assert sched4._prefill_tail_plan(raw_req, 0, 5001, True) == (None, True)

    # Non-stride-constrained model preserves exact unaligned marker
    sched1 = _bare_scheduler(block_size=8192, layer_types=["ArraysCache", "KVCache"])
    assert sched1._prefill_tail_plan(req_chat, 49152, 3399, True) == (52546, False)


def test_system_prefix_junction_and_displaced_tail_align_down_to_stride4():
    sched4 = _bare_scheduler(
        block_size=8192, layer_types=["ArraysCache", "QSANVFP4KVCache"]
    )
    req_sys = Request(
        request_id="req-sys",
        prompt="",
        sampling_params=SamplingParams(),
        prompt_token_ids=list(range(1000)),
        system_prefix_ids=list(range(602)),
    )
    req_sys.generation_prompt_start = 995
    sched4._resolve_system_prefix_end(req_sys)
    assert req_sys.system_prefix_end == 600

    # When aligned down lands on block grid, system_prefix_end must be cleared
    req_grid = Request(
        request_id="req-grid",
        prompt="",
        sampling_params=SamplingParams(),
        prompt_token_ids=list(range(9000)),
        system_prefix_ids=list(range(8194)),
    )
    req_grid.generation_prompt_start = 8990
    sched4._resolve_system_prefix_end(req_grid)
    assert not getattr(req_grid, "system_prefix_end", 0)

    req_junc = Request(
        request_id="req-junc",
        prompt="",
        sampling_params=SamplingParams(),
        prompt_token_ids=list(range(2000)),
    )
    req_junc.generation_prompt_start = 1995
    req_junc.cached_tokens = 0
    sched4._last_prefix_cache_lookup = {
        "request_id": "req-junc",
        "common_prefix_tokens": 1026,
    }
    sched4._detect_boundary_snapshot_need = lambda: True
    sched4._resolve_junction_end(req_junc)
    assert req_junc.junction_end == 1024

    # displaced_prompt_tail_end honors slice_stride=4
    req_disp = SimpleNamespace(
        prompt_token_ids=list(range(10000)),
        generation_prompt_start=9502,
        cached_tokens=8192,
        requeued_output_tokens=0,
    )
    assert displaced_prompt_tail_end(
        req_disp, 16384, 8192, {9500}, slice_stride=4
    ) == 9500

    # Defensive guard inside _emit_prefill_tail_snapshot rejects unaligned totals
    called = []
    sched4._on_prefill_boundary_snapshot = lambda *a, **kw: called.append(a)
    sched4._emit_prefill_tail_snapshot(req_sys, [KVCache()], 9502)
    assert called == []


def test_extract_block_tensor_slice_succeeds_for_qsa_nvfp4_at_stride4_tail():
    from omlx.patches.mlx_vlm_qwen4_exp_compat import apply_mlx_vlm_qwen4_exp_compat_patch

    apply_mlx_vlm_qwen4_exp_compat_patch()
    from mlx_vlm.models.qwen4_exp.language import QSANVFP4KVCache

    cache = QSANVFP4KVCache()
    # 128 tokens = 32 stride-4 compressed blocks (block_size=64 -> tail [64, 124) = 60 tok)
    seq_len = 128
    k_w = mx.zeros((1, 2, seq_len, 16), dtype=mx.uint32)
    k_s = mx.zeros((1, 2, seq_len, 8), dtype=mx.uint8)
    v_w = mx.zeros((1, 2, seq_len, 16), dtype=mx.uint32)
    v_s = mx.zeros((1, 2, seq_len, 8), dtype=mx.uint8)
    comp = mx.zeros((1, seq_len // 4, 8), dtype=mx.uint8)
    cache.state = ((k_w, k_s), (v_w, v_s), comp, None, None)

    extracted_layer = {
        "state": (k_w, k_s, v_w, v_s, comp),
        "meta_state": (),
        "class_name": "QSANVFP4KVCache",
        "cache_type": "QSANVFP4KVCache",
    }
    model_cfg = ModelCacheConfig.from_cache_list([cache])
    paged = PagedCacheManager(block_size=64, max_blocks=16, initial_blocks=16)
    prefix = BlockAwarePrefixCache(
        model=SimpleNamespace(), paged_cache_manager=paged, paged_ssd_cache_manager=None
    )
    # Stride-4 aligned tail [64, 124) succeeds cleanly
    sliced = prefix._extract_block_tensor_slice(
        [extracted_layer], 64, 124, model_cfg, is_last_block=True
    )
    assert sliced is not None
    assert len(sliced) == 1
    assert sliced[0][0] == "__nstate__"
    assert sliced[0][1] == "QSANVFP4KVCache"
    assert int(sliced[0][2][0].shape[2]) == 60
    assert int(sliced[0][2][4].shape[1]) == 15

    # Unaligned [64, 126) still raises inside _extract_block_tensor_slice (returns None)
    unaligned = prefix._extract_block_tensor_slice(
        [extracted_layer], 64, 126, model_cfg, is_last_block=True
    )
    assert unaligned is None
