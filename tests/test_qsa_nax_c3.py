# SPDX-License-Identifier: Apache-2.0
"""Metal parity tests for Group C3 NAX Split-K sparse QSA, batched NAX QSA, and block selection."""

from __future__ import annotations

import math

import mlx.core as mx
import numpy as np
import pytest

from omlx.custom_kernels.nax import is_nax_available
from omlx.patches import mlx_vlm_qwen4_exp_compat as compat

compat.apply_mlx_vlm_qwen4_exp_compat_patch()
from mlx_vlm.models.qwen4_exp import qsa_fast, qsa_nax  # noqa: E402


def _make_unique_sorted_blocks(
    rng: np.random.Generator,
    rows: int,
    max_complete: np.ndarray,
    topk: int = 512,
) -> np.ndarray:
    out = np.zeros((rows, topk), dtype=np.int32)
    for r in range(rows):
        n_complete = int(max_complete[r])
        assert n_complete >= topk
        picks = rng.choice(n_complete, size=topk, replace=False)
        picks.sort()
        out[r] = picks
    return out


def _reference_row_attention(
    q_row: mx.array,
    k_seq: mx.array,
    v_seq: mx.array,
    blocks_row: np.ndarray,
    vis_len: int,
    scale: float,
) -> mx.array:
    ratio = 4
    complete = vis_len // ratio
    sel_idx = (blocks_row[:, None] * ratio + np.arange(ratio)[None, :]).reshape(-1)
    tail_idx = np.arange(complete * ratio, vis_len, dtype=np.int32)
    idx = np.concatenate([sel_idx, tail_idx])
    gather = mx.array(idx, dtype=mx.int32)
    sk = k_seq[:, gather, :]
    sv = v_seq[:, gather, :]
    out = mx.fast.scaled_dot_product_attention(
        q_row[None],
        sk[None],
        sv[None],
        scale=scale,
        mask=None,
    )
    return out.transpose(0, 2, 1, 3)[0, 0]


@pytest.mark.skipif(not mx.metal.is_available(), reason="requires Metal")
@pytest.mark.parametrize("lq", [1, 4, 8, 16])
@pytest.mark.parametrize("with_gate", [False, True])
def test_c3_sparse_gqa_attention_splitk_matches_baseline(monkeypatch, lq, with_gate):
    if not is_nax_available():
        pytest.skip("requires NAX (Apple M5+)")

    monkeypatch.delenv("OMLX_QWEN4_M5_NAX_UNIFIED", raising=False)
    rng = np.random.default_rng(300 + lq + int(with_gate))
    mx.random.seed(300 + lq + int(with_gate))

    heads, kv_heads, head_dim = 16, 2, 256
    q_offset = 2400
    kl = q_offset + lq
    q = (mx.random.normal((1, heads, lq, head_dim)) * 0.2).astype(mx.bfloat16)
    k = (mx.random.normal((1, kv_heads, kl, head_dim)) * 0.2).astype(mx.bfloat16)
    v = (mx.random.normal((1, kv_heads, kl, head_dim)) * 0.2).astype(mx.bfloat16)
    max_complete = np.array([(q_offset + r + 1) // 4 for r in range(lq)], dtype=np.int32)
    sel = mx.array(_make_unique_sorted_blocks(rng, lq, max_complete))[None]

    gate_q = (
        (mx.random.normal((1, lq, heads * 512)) * 0.2).astype(mx.bfloat16)
        if with_gate
        else None
    )
    mx.eval(q, k, v, sel)
    if gate_q is not None:
        mx.eval(gate_q)

    base = qsa_nax.sparse_gqa_attention(
        q, k, v, sel, q_offset=q_offset, splits=1, gate_q=gate_q
    )
    got_auto = qsa_nax.sparse_gqa_attention(
        q, k, v, sel, q_offset=q_offset, splits=None, gate_q=gate_q
    )
    got_sp8 = qsa_nax.sparse_gqa_attention(
        q, k, v, sel, q_offset=q_offset, splits=8, gate_q=gate_q
    )
    mx.eval(base, got_auto, got_sp8)

    for label, got in (("auto", got_auto), ("sp8", got_sp8)):
        assert got.shape == base.shape
        assert got.dtype == mx.bfloat16
        diff = np.max(
            np.abs(np.array(got.astype(mx.float32)) - np.array(base.astype(mx.float32)))
        )
        assert diff < 0.03, f"{label} max diff={diff}"


@pytest.mark.skipif(not mx.metal.is_available(), reason="requires Metal")
@pytest.mark.parametrize("batch,lq", [(2, 4), (4, 8)])
@pytest.mark.parametrize("splits", [1, None])
def test_c3_sparse_gqa_attention_batched_matches_sdpa(monkeypatch, batch, lq, splits):
    if not is_nax_available():
        pytest.skip("requires NAX (Apple M5+)")

    monkeypatch.delenv("OMLX_QWEN4_M5_NAX_UNIFIED", raising=False)
    rng = np.random.default_rng(400 + batch * 11 + lq)
    mx.random.seed(400 + batch * 11 + lq)

    heads, kv_heads, head_dim = 16, 2, 256
    kl = 2600
    paddings = [i * 31 for i in range(batch)]
    key_lens = [kl - pad - lq + 1 + r for pad in paddings for r in range(lq)]
    max_complete = np.array([k_len // 4 for k_len in key_lens], dtype=np.int32)
    sel_np = _make_unique_sorted_blocks(rng, batch * lq, max_complete)

    q = (mx.random.normal((batch, heads, lq, head_dim)) * 0.2).astype(mx.bfloat16)
    k = (mx.random.normal((batch, kv_heads, kl, head_dim)) * 0.2).astype(mx.bfloat16)
    v = (mx.random.normal((batch, kv_heads, kl, head_dim)) * 0.2).astype(mx.bfloat16)
    sel = mx.array(sel_np)
    mx.eval(q, k, v, sel)

    scale = head_dim**-0.5
    got = qsa_nax.sparse_gqa_attention_batched(
        q, k, v, sel, paddings, key_lens, scale=scale, splits=splits
    )
    mx.eval(got)

    refs = []
    for b in range(batch):
        pad = paddings[b]
        row_refs = []
        for r in range(lq):
            idx = b * lq + r
            row_refs.append(
                _reference_row_attention(
                    q[b, :, r : r + 1, :],
                    k[b, :, pad:, :],
                    v[b, :, pad:, :],
                    sel_np[idx],
                    key_lens[idx],
                    scale,
                )
            )
        refs.append(mx.stack(row_refs, axis=0))
    ref = mx.stack(refs, axis=0)
    mx.eval(ref)

    diff = np.max(
        np.abs(np.array(got.astype(mx.float32)) - np.array(ref.astype(mx.float32)))
    )
    assert diff < 0.03, f"batched (splits={splits}) max diff={diff}"


@pytest.mark.skipif(not mx.metal.is_available(), reason="requires Metal")
def test_c3_decode_block_selection_scores_blocks_matches_reference():
    if not is_nax_available():
        pytest.skip("requires NAX (Apple M5+)")

    mx.random.seed(505)
    heads, head_dim = 32, 64
    rows = 8
    past_len = 2500
    n_blocks = (past_len + rows) // 4
    iq = (mx.random.normal((1, heads, rows, head_dim)) * 0.2).astype(mx.bfloat16)
    pk = (mx.random.normal((1, n_blocks, head_dim)) * 0.2).astype(mx.bfloat16)
    mx.eval(iq, pk)

    got = qsa_fast.decode_block_selection_scores_blocks(
        iq,
        pk,
        head_dim=head_dim,
        past_len=past_len,
        compress_ratio=4,
        block_topk=512,
    )
    assert got is not None
    mx.eval(got)

    scores = iq.astype(mx.float32) @ mx.expand_dims(pk, axis=1).astype(mx.float32).transpose(
        0, 1, 3, 2
    )
    scores = mx.sum(mx.maximum(scores, 0), axis=1) / math.sqrt(head_dim)
    complete = (past_len + mx.arange(1, rows + 1, dtype=mx.int32)) // 4
    valid = mx.arange(n_blocks, dtype=mx.int32)[None, :] < complete[:, None]
    scores = mx.where(valid[None], scores, -mx.inf)
    ref = mx.sort(
        mx.argpartition(scores, kth=-512, axis=-1)[..., -512:].astype(mx.int32),
        axis=-1,
    )
    mx.eval(ref)

    got_np = np.array(got)[0]
    ref_np = np.array(ref)[0]
    # Strictly ascending within every row & high overlap (>= 99.5% identical, ties allowed at boundary)
    for r in range(rows):
        assert np.all(np.diff(got_np[r]) > 0)
        assert int(got_np[r, -1]) < int((past_len + r + 1) // 4)
        overlap = len(set(got_np[r].tolist()) & set(ref_np[r].tolist()))
        assert overlap >= 509, f"row {r} overlap={overlap}"
