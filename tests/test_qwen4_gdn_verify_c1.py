# SPDX-License-Identifier: Apache-2.0
"""Metal parity tests for Group C1 Qwen4 sigmoid GDN verify_block & stacked QKVZBA."""

from __future__ import annotations

from types import SimpleNamespace

import mlx.core as mx
import numpy as np
import pytest
from mlx_vlm.models.cache import ArraysCache
from mlx_vlm.models.qwen3_5 import language as q35
from mlx_vlm.speculative.cache_state import start_speculative_cache

from omlx.patches import mlx_vlm_qwen4_exp_compat as compat
from omlx.patches import qwen35_gdn_verify_fused as gdn_vf

compat.apply_mlx_vlm_qwen4_exp_compat_patch()
from mlx_vlm.models.qwen4_exp.language import Qwen4ExpRMSNormGated  # noqa: E402


def _make_layer(hk: int = 16, hv: int = 32, dk: int = 128, dv: int = 128):
    norm = Qwen4ExpRMSNormGated(dv, eps=1e-6, activation="sigmoid")
    norm.weight = (mx.ones((dv,)) + mx.random.normal((dv,)) * 0.05).astype(mx.bfloat16)
    return SimpleNamespace(
        num_k_heads=hk,
        num_v_heads=hv,
        head_k_dim=dk,
        head_v_dim=dv,
        conv_dim=2 * hk * dk + hv * dv,
        A_log=(mx.random.normal((hv,)) * 0.25).astype(mx.bfloat16),
        dt_bias=(mx.random.normal((hv,)) * 0.25).astype(mx.bfloat16),
        norm=norm,
    )


def _reference_block(layer, state, q, k, v, a, b, z):
    out, final = q35.gated_delta_update(
        q,
        k,
        v,
        a,
        b,
        layer.A_log,
        layer.dt_bias,
        state=state,
        use_kernel=True,
    )
    normed = layer.norm(out, z.reshape(q.shape[0], q.shape[1], -1, layer.head_v_dim))
    return normed.reshape(q.shape[0], q.shape[1], -1), final


@pytest.mark.skipif(not mx.metal.is_available(), reason="requires Metal")
@pytest.mark.parametrize("batch,length", [(1, 4), (1, 8), (4, 8)])
def test_c1_sigmoid_gdn_verify_block_matches_reference_and_packed_replay(
    monkeypatch, batch, length
):
    gdn_vf.apply_arrays_cache_replay_patch()
    monkeypatch.delenv("OMLX_QWEN4_M5_NAX_UNIFIED", raising=False)

    mx.random.seed(200 + batch * 13 + length)
    hk, hv, dk, dv = 16, 32, 128, 128
    layer = _make_layer(hk, hv, dk, dv)
    state0 = (mx.random.normal((batch, hv, dv, dk)) * 0.1).astype(mx.float32)

    def _run_step(prev_cache, *, use_packed: bool, keep_len: int | None = None):
        q = (mx.random.normal((batch, length, hk, dk)) * 0.2).astype(mx.bfloat16)
        k = (mx.random.normal((batch, length, hk, dk)) * 0.2).astype(mx.bfloat16)
        v = (mx.random.normal((batch, length, hv, dv)) * 0.2).astype(mx.bfloat16)
        a = (mx.random.normal((batch, length, hv)) * 0.2).astype(mx.bfloat16)
        b = (mx.random.normal((batch, length, hv)) * 0.2).astype(mx.bfloat16)
        z = (mx.random.normal((batch, length, hv, dv)) * 0.2).astype(mx.bfloat16)
        c_dim = 2 * hk * dk + hv * dv
        z_flat = z.reshape(batch, length, hv * dv)
        prefix = mx.zeros((batch, length, c_dim), dtype=mx.bfloat16)
        proj_3d = mx.contiguous(mx.concatenate([prefix, z_flat, b, a], axis=-1))
        packed = (proj_3d, c_dim, c_dim + hv * dv, c_dim + hv * dv + hv)

        mx.eval(q, k, v, a, b, z, proj_3d)
        start_speculative_cache([prev_cache], length)
        assert gdn_vf.fused_eligible(layer, q, prev_cache, length)
        out = gdn_vf.verify_block(
            layer,
            prev_cache,
            q,
            k,
            v,
            None if use_packed else a,
            None if use_packed else b,
            None if use_packed else z,
            packed_proj=packed if use_packed else None,
        )
        mx.eval(out)
        return out, q, k, v, a, b, z

    # Step 1: initial verify (no pending replay) comparing unpacked vs packed_proj vs ref.
    cache_unpacked = ArraysCache(4)
    cache_unpacked[1] = state0
    cache_packed = ArraysCache(4)
    cache_packed[1] = state0

    mx.random.seed(777)
    out_u, q, k, v, a, b, z = _run_step(cache_unpacked, use_packed=False)
    ref_out, _ = _reference_block(layer, state0, q, k, v, a, b, z)
    mx.eval(ref_out)

    # Re-run exact same inputs via packed_proj
    start_speculative_cache([cache_packed], length)
    c_dim = 2 * hk * dk + hv * dv
    proj_3d = mx.contiguous(
        mx.concatenate(
            [
                mx.zeros((batch, length, c_dim), dtype=mx.bfloat16),
                z.reshape(batch, length, hv * dv),
                b,
                a,
            ],
            axis=-1,
        )
    )
    out_p = gdn_vf.verify_block(
        layer,
        cache_packed,
        q,
        k,
        v,
        None,
        None,
        None,
        packed_proj=(proj_3d, c_dim, c_dim + hv * dv, c_dim + hv * dv + hv),
    )
    mx.eval(out_p)
    assert mx.array_equal(out_u.view(mx.uint16), out_p.view(mx.uint16)).item()
    diff1 = np.max(np.abs(np.array(out_u.astype(mx.float32)) - np.array(ref_out.astype(mx.float32))))
    assert diff1 < 0.02, f"step1 diff={diff1}"

    # Partially commit (keep = length - 1) and run Step 2 WITH pending replay.
    keep = length - 1
    cache_unpacked.commit_speculation([keep] * batch)
    cache_packed.commit_speculation([keep] * batch)

    mx.eval(cache_unpacked[1], cache_packed[1])
    ref_state = np.array(cache_unpacked[1])
    _, ref_state_check = _reference_block(
        layer, state0, q[:, :keep], k[:, :keep], v[:, :keep], a[:, :keep], b[:, :keep], z[:, :keep]
    )
    mx.eval(ref_state_check)
    assert np.max(np.abs(ref_state - np.array(ref_state_check))) < 1e-4

    # Step 2 with pending replay
    start_speculative_cache([cache_unpacked], length)
    start_speculative_cache([cache_packed], length)
    q2 = (mx.random.normal((batch, length, hk, dk)) * 0.2).astype(mx.bfloat16)
    k2 = (mx.random.normal((batch, length, hk, dk)) * 0.2).astype(mx.bfloat16)
    v2 = (mx.random.normal((batch, length, hv, dv)) * 0.2).astype(mx.bfloat16)
    a2 = (mx.random.normal((batch, length, hv)) * 0.2).astype(mx.bfloat16)
    b2 = (mx.random.normal((batch, length, hv)) * 0.2).astype(mx.bfloat16)
    z2 = (mx.random.normal((batch, length, hv, dv)) * 0.2).astype(mx.bfloat16)
    proj2 = mx.contiguous(
        mx.concatenate(
            [
                mx.zeros((batch, length, c_dim), dtype=mx.bfloat16),
                z2.reshape(batch, length, hv * dv),
                b2,
                a2,
            ],
            axis=-1,
        )
    )
    mx.eval(q2, k2, v2, a2, b2, z2, proj2)
    out2_u = gdn_vf.verify_block(layer, cache_unpacked, q2, k2, v2, a2, b2, z2)
    out2_p = gdn_vf.verify_block(
        layer,
        cache_packed,
        q2,
        k2,
        v2,
        None,
        None,
        None,
        packed_proj=(proj2, c_dim, c_dim + hv * dv, c_dim + hv * dv + hv),
    )
    ref2, _ = _reference_block(layer, ref_state_check, q2, k2, v2, a2, b2, z2)
    mx.eval(out2_u, out2_p, ref2)
    assert mx.array_equal(out2_u.view(mx.uint16), out2_p.view(mx.uint16)).item()
    diff2 = np.max(np.abs(np.array(out2_u.astype(mx.float32)) - np.array(ref2.astype(mx.float32))))
    assert diff2 < 0.02, f"step2 replay diff={diff2}"
