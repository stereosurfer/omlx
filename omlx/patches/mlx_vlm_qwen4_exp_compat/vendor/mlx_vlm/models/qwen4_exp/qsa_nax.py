# SPDX-License-Identifier: Apache-2.0
"""Tensor-unit (NAX) QSA main attention.

Qwen4-Exp QSA lets every query attend its own top-512 four-token key blocks
plus the zero-to-three token causal tail. Each (query, KV head) is a pair of
simdgroups: its 8 or 12 grouped heads are the rows of one 16-row tensor-unit
tile (the rest idle) and the two simdgroups split the head dim (MLX
attention_nax_dsplit organization: each owns 128 of the 256 dims of Q K^T and
of P V, and they add their partial scores through threadgroup memory). The
pair walks the query's ascending selection list 8 blocks (32 keys) per step,
then its tail block, so every step is exactly the query's own keys: no block
unions, no per-row masks (only tail tokens past the query and the slots past
the list are -inf).

A threadgroup holds ``QUERIES_PER_GROUP`` adjacent queries of one KV head.
Their step barriers keep them in lockstep, and adjacent queries select mostly
the same blocks, so the later loads of a shared block hit L1 (the kernel is
bound by these gathered K/V loads). A query whose list is shorter than its
neighbours' runs fully masked steps, which add exact zeros: every output is
bit-identical for any group size.

Throughput: the key loop is latency bound, so the kernel keeps its register
and threadgroup-memory footprint small for occupancy: Q is re-read from
device memory (L1) each step instead of held in registers, S and O live in
persistent tensor-unit cooperative tensors (no per-MMA operand copies),
tensor ops are 16x32x32 (Q K^T over 32 head dims; P V with the fp16 hi and lo
pieces of P packed along K), and O is only rescaled when a row max changed.

Numerics: scores are bf16 x bf16 products accumulated in fp32 and
the online softmax runs in fp32. The tensor unit truncates a float operand to
tf32, so ``P @ V`` takes the fp32 probabilities as two fp16 pieces, hi =
fp16(P) and lo = fp16(P - hi), whose sum is P within 2^-24 absolute (the size
of P's own fp32 rounding); the softmax denominator uses the fp32 P. Only the
fp32 summation grouping differs from the native kernel.
"""

from __future__ import annotations

import functools
import logging
import os

import mlx.core as mx

logger = logging.getLogger(__name__)

# How P (fp32 probabilities) enters the P @ V tensor-unit MMA (see module doc):
#   "half2" (default): fp16 hi + fp16 lo pieces, |error| <= 2^-24 per probability.
#   "bf16x3": three bf16 pieces (8+8+8 mantissa bits), fp32-exact for normal P;
#             slower (three 16x32x16 P V ops per fragment instead of one 16x32x32).
PV_MODE = "half2"
_PV_MODES = {
    "half2": (mx.float16, 2),
    "bf16x3": (mx.bfloat16, 3),
}
# Adjacent queries per threadgroup (4 by default under unified M5 NAX stack; 1 when OMLX_QWEN4_M5_NAX_UNIFIED=0).
QUERIES_PER_GROUP = 1
HEAD_DIM = 256
COMPRESS = 4
TOPK = 512


def _m5_nax_unified_enabled() -> bool:
    """Unified M5 Max Metal 4 NAX stack (default ON; set OMLX_QWEN4_M5_NAX_UNIFIED=0 to disable)."""
    return os.environ.get("OMLX_QWEN4_M5_NAX_UNIFIED", "1").strip().lower() not in (
        "0",
        "false",
        "no",
        "off",
    )


_NAX_SPARSE_QSA_MIN_CTX = 16384


def _effective_queries_per_group() -> int:
    if QUERIES_PER_GROUP != 1:
        return int(QUERIES_PER_GROUP)
    return 4 if _m5_nax_unified_enabled() else 1


def _effective_nvfp4_queries_per_group(lq: int) -> int:
    if lq < 2:
        return 1
    raw = os.environ.get("OMLX_QSA_NVFP4_QPG", "1").strip()
    if raw in ("1", "2", "4"):
        return int(raw)
    return 1


def _sparse_qsa_nax_enabled() -> bool:
    """Long-context sparse Split-K QSA NAX verify & batched NAX QSA (default ON under unified stack)."""
    return _m5_nax_unified_enabled()


def _sparse_qsa_min_ctx() -> int:
    raw = os.environ.get("OMLX_QWEN4_SPARSE_QSA_MIN_CTX", "").strip()
    if raw:
        try:
            return max(0, int(raw))
        except ValueError:
            return _NAX_SPARSE_QSA_MIN_CTX
    return _NAX_SPARSE_QSA_MIN_CTX


@functools.lru_cache(maxsize=None)
def nax_available() -> bool:
    """The kernel is built for the tensor units; other GPUs keep the native kernel."""
    try:
        from omlx.custom_kernels.nax import is_nax_available

        return bool(is_nax_available())
    except Exception:
        return False


_ATTN_HEADER = r"""
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
#define UNROLL _Pragma("clang loop unroll(full)")

// Exact FP4 E2M1 nibble -> half (matches MLX fp_quantized.h and vLLM _e2m1_to_fp16).
inline half qsa_e2m1_to_half(uint nib) {
    half v = as_type<half>(ushort((nib & 7u) << 9)) * 16384.0h;
    return (nib & 8u) ? -v : v;
}

// Exact signed FP8 E4M3FN byte -> half (0/256 mismatches vs mx.from_fp8).
inline half qsa_e4m3_signed_to_half(uchar bits) {
    if ((bits & 0x7Fu) == 0x7Fu) {
        return half(NAN);
    }
    half v = as_type<half>(ushort((bits & 127u) << 7)) * 256.0h;
    return (bits & 128u) ? -v : v;
}

// Positive FP8 E4M3FN NVFP4 block scale -> half (with 0x7F NaN propagation).
inline half qsa_e4m3_pos_to_half(uchar bits) {
    if ((bits & 0x7Fu) == 0x7Fu) {
        return half(NAN);
    }
    return as_type<half>(ushort((bits & 127u) << 7)) * 256.0h;
}

// Folded scale (256 * 16384 = 2^22) for single-multiply E2M1 unpack.
inline float qsa_e4m3_scale_14(uchar bits) {
    if ((bits & 0x7Fu) == 0x7Fu) {
        return NAN;
    }
    return float(as_type<half>(ushort((bits & 127u) << 7))) * 4194304.0f;
}

inline bfloat qsa_nvfp4_unpack_bf16(uint nib, float s_14) {
    const float mag = float(as_type<half>(ushort((nib & 7u) << 9)));
    return bfloat(((nib & 8u) ? -s_14 : s_14) * mag);
}

inline float qsa_nvfp4_mag_raw(uint nib) {
    const float mag = float(as_type<half>(ushort((nib & 7u) << 9)));
    return (nib & 8u) ? -mag : mag;
}

// Round-to-nearest-even positive finite float in [2^-9, 448.0] -> FP8 E4M3FN byte.
inline uchar qsa_f32_to_e4m3_pos(float x) {
    if (x < 0.015625f) {
        uint m = uint(rint(x * 512.0f));
        m = clamp(m, 1u, 8u);
        return uchar(m == 8u ? 0x08u : m);
    }
    uint u = as_type<uint>(x);
    int e_fp8 = int((u >> 23) & 0xFFu) - 120;
    uint mant = u & 0x7FFFFFu;
    uint lsb = (mant >> 20) & 1u;
    uint sticky = mant & 0x7FFFFu;
    uint inc = ((mant & 0x80000u) != 0u && (sticky != 0u || lsb != 0u)) ? 1u : 0u;
    uint code = ((uint(e_fp8) << 3) | (mant >> 20)) + inc;
    return uchar(min(code, 0x7Eu));
}
"""

_NVFP4_PLAIN_HEADER = r"""
using namespace metal;
#define UNROLL _Pragma("clang loop unroll(full)")

inline half qsa_e2m1_to_half(uint nib) {
    half v = as_type<half>(ushort((nib & 7u) << 9)) * 16384.0h;
    return (nib & 8u) ? -v : v;
}

inline half qsa_e4m3_pos_to_half(uchar bits) {
    if ((bits & 0x7Fu) == 0x7Fu) {
        return half(NAN);
    }
    return as_type<half>(ushort((bits & 127u) << 7)) * 256.0h;
}

inline float qsa_e4m3_scale_14(uchar bits) {
    return float(as_type<half>(ushort((bits & 127u) << 7))) * 4194304.0f;
}

inline float qsa_nvfp4_mag_raw(uint nib) {
    const float mag = float(as_type<half>(ushort((nib & 7u) << 9)));
    return (nib & 8u) ? -mag : mag;
}

inline uchar qsa_f32_to_e4m3_pos(float x) {
    if (x < 0.015625f) {
        uint m = uint(rint(x * 512.0f));
        m = clamp(m, 1u, 8u);
        return uchar(m == 8u ? 0x08u : m);
    }
    uint u = as_type<uint>(x);
    int e_fp8 = int((u >> 23) & 0xFFu) - 120;
    uint mant = u & 0x7FFFFFu;
    uint lsb = (mant >> 20) & 1u;
    uint sticky = mant & 0x7FFFFu;
    uint inc = ((mant & 0x80000u) != 0u && (sticky != 0u || lsb != 0u)) ? 1u : 0u;
    uint code = ((uint(e_fp8) << 3) | (mant >> 20)) + inc;
    return uchar(min(code, 0x7Eu));
}
"""

_ATTN_SOURCE = r"""
    // Grid: (query group, KV head); 2 QPG simdgroups: query sgi / 2, half sgi % 2 of D.
    // Tensor-unit fragments (MLX NAX layout): each lane holds rows (fm, fm + 8)
    // x columns (fn .. fn + 3) of a 16x16 fragment. Rows are the GQA heads of
    // one KV head (rows GQA..15 idle); columns of S are keys.
    constexpr int D = 256;
    constexpr int TDH = 8;      // 16-wide head-dim fragments per half
    constexpr int SB = 8;       // blocks (4 tokens each) per step: 32 keys
    constexpr int PV_K = PV_TERMS == 2 ? 32 : 16;
    threadgroup float xchg[2 * QPG][8 * 32];

    // Simdgroups 2 g and 2 g + 1 are query g of this threadgroup's QPG.
    const ushort sgi = simdgroup_index_in_threadgroup;
    const int lq = params[2];
    const int tq_raw = int(threadgroup_position_in_grid.x) * QPG + int(sgi >> 1);
    const int tq = min(tq_raw, lq - 1);  // a past-the-end query repeats the last, unstored
    const int kvh = int(threadgroup_position_in_grid.y);
    const ushort dh = sgi & 1;
    const ushort lane = thread_index_in_simdgroup;
    const short qid = lane >> 2;
    const short fm = (qid & 4) | ((lane >> 1) & 3);
    const short fn = ((qid & 2) | (lane & 1)) * 4;

    const int q_offset = params[0];
    const int kL = params[1];
    const float scale2 = scale[0] * 1.44269504089f;
    const int p = q_offset + tq;
    const int complete = (p + 1) >> 2;
    const int nsel = min(TOPK, complete);        // valid selected blocks
    const int ntail = p + 1 - (complete << 2);   // 0..3 tail tokens
    const int U = nsel + (ntail > 0 ? 1 : 0);    // blocks: selection, then tail
    // The group steps together (its barriers are shared) to its longest list.
    int nsteps = 0;
    for (int g = 0; g < QPG; ++g) {
      const int pg = q_offset + min(int(threadgroup_position_in_grid.x) * QPG + g, lq - 1);
      const int cg = (pg + 1) >> 2;
      const int ug = min(TOPK, cg) + ((pg + 1 - (cg << 2)) > 0 ? 1 : 0);
      nsteps = max(nsteps, (ug + SB - 1) / SB);
    }
    const bool r1_ok = fm + 8 < GQA;             // row fm + 8 is a real head
    const int h0 = kvh * GQA + fm;
    const int h1 = kvh * GQA + (r1_ok ? fm + 8 : fm);

    // Strides (elements): q [1, H, Lq, D], k/v [1, KVH, kL, D]; the last dim is
    // contiguous and rows are 16-byte aligned. Head dims are permuted per lane:
    // fragment pair (2j, 2j + 1) covers the 8 contiguous dims 32 j + 2 fn .. + 7
    // (the first four in fragment 2j) of Q/K and of V/O, so one 16-byte load
    // feeds both fragments. Q and K share the permutation (only the Q K^T
    // summation order changes); O undoes V's at the store.
    const int64_t sqh = q_strides[1], sql = q_strides[2];
    const uint skl = uint(k_strides[2]), svl = uint(v_strides[2]);
    const short fcol = 2 * fn;
    const device bfloat* kb = (const device bfloat*)k + kvh * k_strides[1] + dh * 128 + fcol;
    const device bfloat* vb = (const device bfloat*)v + kvh * v_strides[1] + dh * 128 + fcol;
    const device bfloat* qp0 = (const device bfloat*)q + h0 * sqh + tq * sql + dh * 128 + fcol;
    const device bfloat* qp1 = (const device bfloat*)q + h1 * sqh + tq * sql + dh * 128 + fcol;
    const device int* blk = sel + size_t(tq) * TOPK;

    constexpr auto qk_desc = mpp::tensor_ops::matmul2d_descriptor(
        16, 32, 32, false, true, true, mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
    mpp::tensor_ops::matmul2d<qk_desc, metal::execution_simdgroup> qk_op;
    constexpr auto pv_desc = mpp::tensor_ops::matmul2d_descriptor(
        16, 32, PV_K, false, false, true, mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
    mpp::tensor_ops::matmul2d<pv_desc, metal::execution_simdgroup> pv_op;
    // Cooperative tensors: element 8 c + i is element i of the c-th 16x16
    // fragment along K (left) / along (K, N) (right) / along N (destination).
    auto qa_ct = qk_op.template get_left_input_cooperative_tensor<bfloat, bfloat, float>();
    auto kb_ct = qk_op.template get_right_input_cooperative_tensor<bfloat, bfloat, float>();
    using qa_t = metal::remove_addrspace_t<decltype(qa_ct)>;
    using kb_t = metal::remove_addrspace_t<decltype(kb_ct)>;
    auto pa_ct = pv_op.template get_left_input_cooperative_tensor<PT, bfloat, float>();
    auto vb_ct = pv_op.template get_right_input_cooperative_tensor<PT, bfloat, float>();
    using pa_t = metal::remove_addrspace_t<decltype(pa_ct)>;
    using vb_t = metal::remove_addrspace_t<decltype(vb_ct)>;
    // O over this half of D: of<j> holds dim fragments (2 j, 2 j + 1).
    auto of0 = pv_op.template get_destination_cooperative_tensor<pa_t, vb_t, float>();
    auto of1 = pv_op.template get_destination_cooperative_tensor<pa_t, vb_t, float>();
    auto of2 = pv_op.template get_destination_cooperative_tensor<pa_t, vb_t, float>();
    auto of3 = pv_op.template get_destination_cooperative_tensor<pa_t, vb_t, float>();
    UNROLL for (short i = 0; i < 16; ++i) {
      of0[i] = 0.0f;
      of1[i] = 0.0f;
      of2[i] = 0.0f;
      of3[i] = 0.0f;
    }
    float max_s[2] = {-FLT_MAX, -FLT_MAX};
    float sum_s[2] = {0.0f, 0.0f};

    // Step metadata, prefetched one step ahead: the block of each key row this
    // lane loads (keys 16 (r / 2) + fm + 8 (r % 2) -> slot key / 4) and the
    // number of visible tokens of this lane's S column block (slot 4 f + fn / 4).
    auto blk_at = [&](int u) -> int { return u < nsel ? blk[u] : complete; };
    int nrow_b[4];
    int ncol_n[2];
    auto fetch = [&](int u0) {
      UNROLL for (short r = 0; r < 4; ++r) {
        const int u = u0 + ((16 * (r >> 1) + fm + 8 * (r & 1)) >> 2);
        nrow_b[r] = u < U ? blk_at(u) : 0;
      }
      UNROLL for (short f = 0; f < 2; ++f) {
        const int u = u0 + 4 * f + (fn >> 2);
        ncol_n[f] = u < nsel ? 4 : (u < U ? ntail : 0);
      }
    };
    fetch(0);

    for (int step = 0; step < nsteps; ++step) {
      // The tail block can extend up to three rows past kL: those keys are
      // masked, but P = 0 must never meet unwritten V (0 * NaN = NaN), so
      // they re-read the last valid row instead.
      uint krow[4];
      UNROLL for (short r = 0; r < 4; ++r) {
        krow[r] = uint(min(nrow_b[r] * 4 + (fm & 3), kL - 1));
      }
      int nvis[2];
      UNROLL for (short f = 0; f < 2; ++f) {
        nvis[f] = ncol_n[f];
      }
      if (step + 1 < nsteps) {
        fetch((step + 1) * SB);
      }

      // S = Q K^T over this half of D: one 16x32x32 op per 32 head dims.
      auto s_ct = qk_op.template get_destination_cooperative_tensor<qa_t, kb_t, float>();
      UNROLL for (short i = 0; i < 16; ++i) {
        s_ct[i] = 0.0f;
      }
      UNROLL for (short jj = 0; jj < TDH / 2; ++jj) {
        const vec<bfloat, 8> qa = *(const device vec<bfloat, 8>*)(qp0 + 32 * jj);
        const vec<bfloat, 8> qb = r1_ok ? *(const device vec<bfloat, 8>*)(qp1 + 32 * jj) : vec<bfloat, 8>(0);
        const vec<bfloat, 8> a0 = *(const device vec<bfloat, 8>*)(kb + (krow[0] * skl + 32 * jj));
        const vec<bfloat, 8> a1 = *(const device vec<bfloat, 8>*)(kb + (krow[1] * skl + 32 * jj));
        const vec<bfloat, 8> a2 = *(const device vec<bfloat, 8>*)(kb + (krow[2] * skl + 32 * jj));
        const vec<bfloat, 8> a3 = *(const device vec<bfloat, 8>*)(kb + (krow[3] * skl + 32 * jj));
        UNROLL for (short j = 0; j < 4; ++j) {
          qa_ct[j] = qa[j];
          qa_ct[4 + j] = qb[j];
          qa_ct[8 + j] = qa[4 + j];
          qa_ct[12 + j] = qb[4 + j];
          kb_ct[j] = a0[j];
          kb_ct[4 + j] = a1[j];
          kb_ct[8 + j] = a2[j];
          kb_ct[12 + j] = a3[j];
          kb_ct[16 + j] = a0[4 + j];
          kb_ct[20 + j] = a1[4 + j];
          kb_ct[24 + j] = a2[4 + j];
          kb_ct[28 + j] = a3[4 + j];
        }
        qk_op.run(qa_ct, kb_ct, s_ct);
      }
      vec<float, 8> s[2];
      UNROLL for (short i = 0; i < 8; ++i) {
        s[0][i] = s_ct[i];
        s[1][i] = s_ct[8 + i];
      }

      // Add the other half's partial scores, one 16-key fragment at a time.
      UNROLL for (short f = 0; f < 2; ++f) {
        threadgroup float* mine = xchg[sgi];
        const threadgroup float* peer = xchg[sgi ^ 1];
        UNROLL for (short i = 0; i < 8; ++i) {
          mine[lane * 8 + i] = s[f][i];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        UNROLL for (short i = 0; i < 8; ++i) {
          s[f][i] += peer[lane * 8 + i];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
      }

      // Scale and mask: this lane's columns fn..fn+3 of fragment f are the four
      // tokens of one block; the first nvis of them are visible.
      UNROLL for (short f = 0; f < 2; ++f) {
        UNROLL for (short j = 0; j < 4; ++j) {
          const bool ok = j < nvis[f];
          s[f][j] = ok ? s[f][j] * scale2 : -INFINITY;
          s[f][4 + j] = ok ? s[f][4 + j] * scale2 : -INFINITY;
        }
      }
      // Online softmax per row (rows fm and fm + 8 of the fragments).
      float factor[2];
      UNROLL for (short i = 0; i < 2; ++i) {
        float m = -INFINITY;
        UNROLL for (short f = 0; f < 2; ++f) {
          m = max(m, max(max(s[f][4 * i], s[f][4 * i + 1]), max(s[f][4 * i + 2], s[f][4 * i + 3])));
        }
        m = max(m, simd_shuffle_xor(m, ushort(1)));
        m = max(m, simd_shuffle_xor(m, ushort(8)));
        const float new_max = max(max_s[i], m);
        float rs = 0.0f;
        UNROLL for (short f = 0; f < 2; ++f) {
          UNROLL for (short j = 0; j < 4; ++j) {
            s[f][4 * i + j] = fast::exp2(s[f][4 * i + j] - new_max);
            rs += s[f][4 * i + j];
          }
        }
        rs += simd_shuffle_xor(rs, ushort(1));
        rs += simd_shuffle_xor(rs, ushort(8));
        factor[i] = fast::exp2(max_s[i] - new_max);
        max_s[i] = new_max;
        sum_s[i] = sum_s[i] * factor[i] + rs;
      }
      // O *= factor (exact no-op when every factor of the simdgroup is 1).
      if (simd_any(factor[0] != 1.0f || factor[1] != 1.0f)) {
        UNROLL for (short h = 0; h < 2; ++h) {
          UNROLL for (short j = 0; j < 4; ++j) {
            of0[8 * h + j] *= factor[0];
            of0[8 * h + 4 + j] *= factor[1];
            of1[8 * h + j] *= factor[0];
            of1[8 * h + 4 + j] *= factor[1];
            of2[8 * h + j] *= factor[0];
            of2[8 * h + 4 + j] *= factor[1];
            of3[8 * h + j] *= factor[0];
            of3[8 * h + 4 + j] *= factor[1];
          }
        }
      }
      // O += P V over this half of D (V fragments are [16 keys x 16 dims]).
      // The tensor unit takes P as PV_TERMS pieces of type PT whose sum is P;
      // two pieces are packed along K into one 16x32x32 op.
      UNROLL for (short f = 0; f < 2; ++f) {
        vec<PT, 8> pc[PV_TERMS];
        {
          vec<float, 8> rest = s[f];
          UNROLL for (short tt = 0; tt < PV_TERMS; ++tt) {
            UNROLL for (short i = 0; i < 8; ++i) {
              const PT piece = PT(rest[i]);
              pc[tt][i] = piece;
              rest[i] -= float(piece);
            }
          }
        }
        UNROLL for (short id = 0; id < TDH; id += 2) {
          const vec<bfloat, 8> ra = *(const device vec<bfloat, 8>*)(vb + (krow[2 * f] * svl + 16 * id));
          const vec<bfloat, 8> rb = *(const device vec<bfloat, 8>*)(vb + (krow[2 * f + 1] * svl + 16 * id));
          UNROLL for (short j = 0; j < 4; ++j) {
            vb_ct[j] = ra[j];
            vb_ct[4 + j] = rb[j];
            vb_ct[8 + j] = ra[4 + j];
            vb_ct[12 + j] = rb[4 + j];
            if (PV_K == 32) {
              vb_ct[16 + j] = ra[j];
              vb_ct[20 + j] = rb[j];
              vb_ct[24 + j] = ra[4 + j];
              vb_ct[28 + j] = rb[4 + j];
            }
          }
          UNROLL for (short tt = 0; tt < PV_TERMS; tt += PV_K / 16) {
            UNROLL for (short i = 0; i < 8; ++i) {
              pa_ct[i] = pc[tt][i];
              if (PV_K == 32) {
                pa_ct[8 + i] = pc[tt + 1][i];
              }
            }
            if (id == 0) {
              pv_op.run(pa_ct, vb_ct, of0);
            } else if (id == 2) {
              pv_op.run(pa_ct, vb_ct, of1);
            } else if (id == 4) {
              pv_op.run(pa_ct, vb_ct, of2);
            } else {
              pv_op.run(pa_ct, vb_ct, of3);
            }
          }
        }
      }
    }

    if (tq_raw >= lq) {
      return;  // after the loop: its barriers need every simdgroup
    }
    UNROLL for (short i = 0; i < 2; ++i) {
      if (i == 1 && !r1_ok) {
        continue;
      }
      const float rr = 1.0f / sum_s[i];
      device bfloat* o = (device bfloat*)out + (size_t(tq) * (2 * GQA) + (i == 0 ? h0 : h1)) * D + dh * 128 + fcol;
      UNROLL for (short jj = 0; jj < TDH / 2; ++jj) {
        vec<bfloat, 8> w;
        UNROLL for (short j = 0; j < 4; ++j) {
          float e0, e1;
          if (jj == 0) {
            e0 = of0[4 * i + j];
            e1 = of0[8 + 4 * i + j];
          } else if (jj == 1) {
            e0 = of1[4 * i + j];
            e1 = of1[8 + 4 * i + j];
          } else if (jj == 2) {
            e0 = of2[4 * i + j];
            e1 = of2[8 + 4 * i + j];
          } else {
            e0 = of3[4 * i + j];
            e1 = of3[8 + 4 * i + j];
          }
          w[j] = bfloat(e0 * rr);
          w[4 + j] = bfloat(e1 * rr);
        }
        *(device vec<bfloat, 8>*)(o + 32 * jj) = w;
      }
    }
"""


_SCALE_CACHE: dict[float, mx.array] = {}


def _scale_array(scale: float) -> mx.array:
    arr = _SCALE_CACHE.get(scale)
    if arr is None:
        arr = mx.array([scale], dtype=mx.float32)
        if len(_SCALE_CACHE) < 32:
            _SCALE_CACHE[scale] = arr
    return arr


def _default_splits(total_q_kvh: int) -> int:
    """Pick Split-K count to saturate Apple Silicon NAX GPU without over-splitting."""
    if total_q_kvh <= 8:
        return 16
    if total_q_kvh <= 18:
        return 8
    if total_q_kvh <= 32:
        return 4
    if total_q_kvh <= 64:
        return 2
    return 1


_ATTN_SPLITK_SOURCE = r"""
    // Split-K Metal 4 NAX QSA main attention. Grid: (query, KV head, split);
    // 2 simdgroups per TG split D=256 into two 128-dim halves.
    constexpr int D = 256;
    constexpr int TDH = 8;
    constexpr int SB = 8;
    constexpr int PV_K = PV_TERMS == 2 ? 32 : 16;
    threadgroup float xchg[2][8 * 32];

    const int tq = int(threadgroup_position_in_grid.x);
    const int kvh = int(threadgroup_position_in_grid.y);
    const int sp = int(threadgroup_position_in_grid.z);
    const ushort dh = simdgroup_index_in_threadgroup;
    const ushort lane = thread_index_in_simdgroup;
    const short qid = lane >> 2;
    const short fm = (qid & 4) | ((lane >> 1) & 3);
    const short fn = ((qid & 2) | (lane & 1)) * 4;

    const int q_offset = params[0];
    const int kL = params[1];
    const float scale2 = scale[0] * 1.44269504089f;
    const int p = q_offset + tq;
    const int complete = (p + 1) >> 2;
    const int nsel = min(TOPK, complete);
    const int ntail = p + 1 - (complete << 2);
    const int U = nsel + (ntail > 0 ? 1 : 0);
    const int nsteps = (U + SB - 1) / SB;
    const int steps_per_sp = (nsteps + SP - 1) / SP;
    const int step_lo = sp * steps_per_sp;
    const int step_hi = min(nsteps, step_lo + steps_per_sp);
    const bool r1_ok = fm + 8 < GQA;
    const int h0 = kvh * GQA + fm;
    const int h1 = kvh * GQA + (r1_ok ? fm + 8 : fm);

    if (step_lo >= step_hi) {
      if (dh == 0 && fn == 0) {
        const size_t qh0 = size_t(tq) * (2 * GQA) + h0;
        lse[qh0 * SP + sp] = -INFINITY;
        if (r1_ok) {
          const size_t qh1 = size_t(tq) * (2 * GQA) + h1;
          lse[qh1 * SP + sp] = -INFINITY;
        }
      }
      return;
    }

    const int64_t sqh = q_strides[1], sql = q_strides[2];
    const uint skl = uint(k_strides[2]), svl = uint(v_strides[2]);
    const short fcol = 2 * fn;
    const device bfloat* kb = (const device bfloat*)k + kvh * k_strides[1] + dh * 128 + fcol;
    const device bfloat* vb = (const device bfloat*)v + kvh * v_strides[1] + dh * 128 + fcol;
    const device bfloat* qp0 = (const device bfloat*)q + h0 * sqh + tq * sql + dh * 128 + fcol;
    const device bfloat* qp1 = (const device bfloat*)q + h1 * sqh + tq * sql + dh * 128 + fcol;
    const device int* blk = sel + size_t(tq) * TOPK;

    constexpr auto qk_desc = mpp::tensor_ops::matmul2d_descriptor(
        16, 32, 32, false, true, true, mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
    mpp::tensor_ops::matmul2d<qk_desc, metal::execution_simdgroup> qk_op;
    constexpr auto pv_desc = mpp::tensor_ops::matmul2d_descriptor(
        16, 32, PV_K, false, false, true, mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
    mpp::tensor_ops::matmul2d<pv_desc, metal::execution_simdgroup> pv_op;
    auto qa_ct = qk_op.template get_left_input_cooperative_tensor<bfloat, bfloat, float>();
    auto kb_ct = qk_op.template get_right_input_cooperative_tensor<bfloat, bfloat, float>();
    using qa_t = metal::remove_addrspace_t<decltype(qa_ct)>;
    using kb_t = metal::remove_addrspace_t<decltype(kb_ct)>;
    auto pa_ct = pv_op.template get_left_input_cooperative_tensor<PT, bfloat, float>();
    auto vb_ct = pv_op.template get_right_input_cooperative_tensor<PT, bfloat, float>();
    using pa_t = metal::remove_addrspace_t<decltype(pa_ct)>;
    using vb_t = metal::remove_addrspace_t<decltype(vb_ct)>;
    auto of0 = pv_op.template get_destination_cooperative_tensor<pa_t, vb_t, float>();
    auto of1 = pv_op.template get_destination_cooperative_tensor<pa_t, vb_t, float>();
    auto of2 = pv_op.template get_destination_cooperative_tensor<pa_t, vb_t, float>();
    auto of3 = pv_op.template get_destination_cooperative_tensor<pa_t, vb_t, float>();
    UNROLL for (short i = 0; i < 16; ++i) {
      of0[i] = 0.0f;
      of1[i] = 0.0f;
      of2[i] = 0.0f;
      of3[i] = 0.0f;
    }
    float max_s[2] = {-FLT_MAX, -FLT_MAX};
    float sum_s[2] = {0.0f, 0.0f};

    auto blk_at = [&](int u) -> int { return u < nsel ? blk[u] : complete; };
    int nrow_b[4];
    int ncol_n[2];
    auto fetch = [&](int u0) {
      UNROLL for (short r = 0; r < 4; ++r) {
        const int u = u0 + ((16 * (r >> 1) + fm + 8 * (r & 1)) >> 2);
        nrow_b[r] = u < U ? blk_at(u) : 0;
      }
      UNROLL for (short f = 0; f < 2; ++f) {
        const int u = u0 + 4 * f + (fn >> 2);
        ncol_n[f] = u < nsel ? 4 : (u < U ? ntail : 0);
      }
    };
    fetch(step_lo * SB);

    for (int step = step_lo; step < step_hi; ++step) {
      uint krow[4];
      UNROLL for (short r = 0; r < 4; ++r) {
        krow[r] = uint(min(nrow_b[r] * 4 + (fm & 3), kL - 1));
      }
      int nvis[2];
      UNROLL for (short f = 0; f < 2; ++f) {
        nvis[f] = ncol_n[f];
      }
      if (step + 1 < step_hi) {
        fetch((step + 1) * SB);
      }

      auto s_ct = qk_op.template get_destination_cooperative_tensor<qa_t, kb_t, float>();
      UNROLL for (short i = 0; i < 16; ++i) {
        s_ct[i] = 0.0f;
      }
      UNROLL for (short jj = 0; jj < TDH / 2; ++jj) {
        const vec<bfloat, 8> qa = *(const device vec<bfloat, 8>*)(qp0 + 32 * jj);
        const vec<bfloat, 8> qb = r1_ok ? *(const device vec<bfloat, 8>*)(qp1 + 32 * jj) : vec<bfloat, 8>(0);
        const vec<bfloat, 8> a0 = *(const device vec<bfloat, 8>*)(kb + (krow[0] * skl + 32 * jj));
        const vec<bfloat, 8> a1 = *(const device vec<bfloat, 8>*)(kb + (krow[1] * skl + 32 * jj));
        const vec<bfloat, 8> a2 = *(const device vec<bfloat, 8>*)(kb + (krow[2] * skl + 32 * jj));
        const vec<bfloat, 8> a3 = *(const device vec<bfloat, 8>*)(kb + (krow[3] * skl + 32 * jj));
        UNROLL for (short j = 0; j < 4; ++j) {
          qa_ct[j] = qa[j];
          qa_ct[4 + j] = qb[j];
          qa_ct[8 + j] = qa[4 + j];
          qa_ct[12 + j] = qb[4 + j];
          kb_ct[j] = a0[j];
          kb_ct[4 + j] = a1[j];
          kb_ct[8 + j] = a2[j];
          kb_ct[12 + j] = a3[j];
          kb_ct[16 + j] = a0[4 + j];
          kb_ct[20 + j] = a1[4 + j];
          kb_ct[24 + j] = a2[4 + j];
          kb_ct[28 + j] = a3[4 + j];
        }
        qk_op.run(qa_ct, kb_ct, s_ct);
      }
      vec<float, 8> s[2];
      UNROLL for (short i = 0; i < 8; ++i) {
        s[0][i] = s_ct[i];
        s[1][i] = s_ct[8 + i];
      }

      UNROLL for (short f = 0; f < 2; ++f) {
        threadgroup float* mine = xchg[dh];
        const threadgroup float* peer = xchg[1 - dh];
        UNROLL for (short i = 0; i < 8; ++i) {
          mine[lane * 8 + i] = s[f][i];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        UNROLL for (short i = 0; i < 8; ++i) {
          s[f][i] += peer[lane * 8 + i];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
      }

      UNROLL for (short f = 0; f < 2; ++f) {
        UNROLL for (short j = 0; j < 4; ++j) {
          const bool ok = j < nvis[f];
          s[f][j] = ok ? s[f][j] * scale2 : -INFINITY;
          s[f][4 + j] = ok ? s[f][4 + j] * scale2 : -INFINITY;
        }
      }
      float factor[2];
      UNROLL for (short i = 0; i < 2; ++i) {
        float m = -INFINITY;
        UNROLL for (short f = 0; f < 2; ++f) {
          m = max(m, max(max(s[f][4 * i], s[f][4 * i + 1]), max(s[f][4 * i + 2], s[f][4 * i + 3])));
        }
        m = max(m, simd_shuffle_xor(m, ushort(1)));
        m = max(m, simd_shuffle_xor(m, ushort(8)));
        const float new_max = max(max_s[i], m);
        float rs = 0.0f;
        UNROLL for (short f = 0; f < 2; ++f) {
          UNROLL for (short j = 0; j < 4; ++j) {
            s[f][4 * i + j] = fast::exp2(s[f][4 * i + j] - new_max);
            rs += s[f][4 * i + j];
          }
        }
        rs += simd_shuffle_xor(rs, ushort(1));
        rs += simd_shuffle_xor(rs, ushort(8));
        factor[i] = fast::exp2(max_s[i] - new_max);
        max_s[i] = new_max;
        sum_s[i] = sum_s[i] * factor[i] + rs;
      }
      if (simd_any(factor[0] != 1.0f || factor[1] != 1.0f)) {
        UNROLL for (short h = 0; h < 2; ++h) {
          UNROLL for (short j = 0; j < 4; ++j) {
            of0[8 * h + j] *= factor[0];
            of0[8 * h + 4 + j] *= factor[1];
            of1[8 * h + j] *= factor[0];
            of1[8 * h + 4 + j] *= factor[1];
            of2[8 * h + j] *= factor[0];
            of2[8 * h + 4 + j] *= factor[1];
            of3[8 * h + j] *= factor[0];
            of3[8 * h + 4 + j] *= factor[1];
          }
        }
      }
      UNROLL for (short f = 0; f < 2; ++f) {
        vec<PT, 8> pc[PV_TERMS];
        {
          vec<float, 8> rest = s[f];
          UNROLL for (short tt = 0; tt < PV_TERMS; ++tt) {
            UNROLL for (short i = 0; i < 8; ++i) {
              const PT piece = PT(rest[i]);
              pc[tt][i] = piece;
              rest[i] -= float(piece);
            }
          }
        }
        UNROLL for (short id = 0; id < TDH; id += 2) {
          const vec<bfloat, 8> ra = *(const device vec<bfloat, 8>*)(vb + (krow[2 * f] * svl + 16 * id));
          const vec<bfloat, 8> rb = *(const device vec<bfloat, 8>*)(vb + (krow[2 * f + 1] * svl + 16 * id));
          UNROLL for (short j = 0; j < 4; ++j) {
            vb_ct[j] = ra[j];
            vb_ct[4 + j] = rb[j];
            vb_ct[8 + j] = ra[4 + j];
            vb_ct[12 + j] = rb[4 + j];
            if (PV_K == 32) {
              vb_ct[16 + j] = ra[j];
              vb_ct[20 + j] = rb[j];
              vb_ct[24 + j] = ra[4 + j];
              vb_ct[28 + j] = rb[4 + j];
            }
          }
          UNROLL for (short tt = 0; tt < PV_TERMS; tt += PV_K / 16) {
            UNROLL for (short i = 0; i < 8; ++i) {
              pa_ct[i] = pc[tt][i];
              if (PV_K == 32) {
                pa_ct[8 + i] = pc[tt + 1][i];
              }
            }
            if (id == 0) {
              pv_op.run(pa_ct, vb_ct, of0);
            } else if (id == 2) {
              pv_op.run(pa_ct, vb_ct, of1);
            } else if (id == 4) {
              pv_op.run(pa_ct, vb_ct, of2);
            } else {
              pv_op.run(pa_ct, vb_ct, of3);
            }
          }
        }
      }
    }

    UNROLL for (short i = 0; i < 2; ++i) {
      if (i == 1 && !r1_ok) {
        continue;
      }
      const size_t qh = size_t(tq) * (2 * GQA) + (i == 0 ? h0 : h1);
      const bool ok = sum_s[i] > 0.0f;
      if (dh == 0 && fn == 0) {
        lse[qh * SP + sp] = ok ? (max_s[i] + fast::log2(sum_s[i])) : -INFINITY;
      }
      const float rr = ok ? (1.0f / sum_s[i]) : 0.0f;
      device float* o = (device float*)o_part + (qh * SP + sp) * D + dh * 128 + fcol;
      UNROLL for (short jj = 0; jj < TDH / 2; ++jj) {
        vec<float, 4> w0, w1;
        UNROLL for (short j = 0; j < 4; ++j) {
          float e0, e1;
          if (jj == 0) {
            e0 = of0[4 * i + j];
            e1 = of0[8 + 4 * i + j];
          } else if (jj == 1) {
            e0 = of1[4 * i + j];
            e1 = of1[8 + 4 * i + j];
          } else if (jj == 2) {
            e0 = of2[4 * i + j];
            e1 = of2[8 + 4 * i + j];
          } else {
            e0 = of3[4 * i + j];
            e1 = of3[8 + 4 * i + j];
          }
          w0[j] = e0 * rr;
          w1[j] = e1 * rr;
        }
        *(device vec<float, 4>*)(o + 32 * jj) = w0;
        *(device vec<float, 4>*)(o + 32 * jj + 4) = w1;
      }
    }
"""


_ATTN_SPLITK_COMBINE_SOURCE = r"""
    // Combine SP Split-K partials with exact base-2 LSE + optional fused BF16 sigmoid gate.
    const int d = int(thread_position_in_threadgroup.x);
    const size_t qh = size_t(threadgroup_position_in_grid.y);
    const device float* lse_p = lse + qh * SP;
    float m_all = -INFINITY;
    UNROLL for (int sp = 0; sp < SP; ++sp) {
      m_all = max(m_all, lse_p[sp]);
    }
    float acc = 0.0f;
    float wsum = 0.0f;
    UNROLL for (int sp = 0; sp < SP; ++sp) {
      const float ls = lse_p[sp];
      if (ls > -1e30f) {
        const float w = fast::exp2(ls - m_all);
        wsum += w;
        acc = fma(w, o_part[(qh * SP + sp) * 256 + d], acc);
      }
    }
    bfloat out_val = (wsum > 0.0f) ? bfloat(acc / wsum) : bfloat(0.0f);
    if (HAS_GATE) {
      const float gf = float(gate_q[qh * 512 + 256 + d]);
      const float ey = 1.0f / (1.0f + metal::precise::exp(metal::abs(gf)));
      const bfloat g_sig = bfloat((gf < 0.0f) ? ey : (1.0f - ey));
      out_val = out_val * g_sig;
    }
    out[qh * 256 + d] = out_val;
"""


@functools.lru_cache(maxsize=None)
def _attn_splitk_kernel():
    return mx.fast.metal_kernel(
        name="omlx_qwen4_qsa_nax_splitk_attention",
        input_names=["q", "k", "v", "sel", "params", "scale"],
        output_names=["o_part", "lse"],
        source=_ATTN_SPLITK_SOURCE,
        header=_ATTN_HEADER,
        ensure_row_contiguous=False,
    )


@functools.lru_cache(maxsize=None)
def _attn_splitk_combine_kernel():
    return mx.fast.metal_kernel(
        name="omlx_qwen4_qsa_nax_splitk_combine",
        input_names=["o_part", "lse", "gate_q"],
        output_names=["out"],
        source=_ATTN_SPLITK_COMBINE_SOURCE,
        header=_ATTN_HEADER,
        ensure_row_contiguous=False,
    )


@functools.lru_cache(maxsize=None)
def _attn_kernel():
    return mx.fast.metal_kernel(
        name="omlx_qwen4_qsa_nax_query_attention",
        input_names=["q", "k", "v", "sel", "params", "scale"],
        output_names=["out"],
        source=_ATTN_SOURCE,
        header=_ATTN_HEADER,
        ensure_row_contiguous=False,
    )


def sparse_gqa_attention(
    queries: mx.array,
    keys: mx.array,
    values: mx.array,
    selected_blocks: mx.array,
    *,
    q_offset: int,
    scale: float | None = None,
    splits: int | None = None,
    gate_q: mx.array | None = None,
) -> mx.array:
    """QSA main attention for ``queries`` [1, H, Lq, 256] at absolute rows
    ``q_offset ..``, K/V [1, 2, kL, 256], chronological ``selected_blocks``
    [1, Lq, 512]. Returns [1, Lq, H, 256].

    When ``gate_q`` (contiguous ``[1, Lq, H * 512]`` pre-gate Q projection) is
    provided and Split-K runs (``splits > 1``), the combine epilogue fuses
    ``sigmoid(gate) * out`` directly. When Split-K is inactive (``sp <= 1``,
    including D1 ``QPG=4`` prefill or C3-off default), runs the D1-compatible
    ``_attn_kernel`` and applies ``sigmoid(gate)`` cleanly on host.
    """

    lq = queries.shape[2]
    kl = keys.shape[2]
    heads = queries.shape[1]
    kvh = keys.shape[1]
    gqa = heads // kvh
    if scale is None:
        scale = HEAD_DIM**-0.5
    sel = selected_blocks.reshape(lq, TOPK)
    if sel.dtype != mx.int32:
        sel = sel.astype(mx.int32)
    sel = mx.contiguous(sel)
    pt, terms = _PV_MODES[PV_MODE]
    scale_arr = _scale_array(float(scale))
    sp = (
        (_default_splits(lq * kvh) if _sparse_qsa_nax_enabled() else 1)
        if splits is None
        else int(splits)
    )
    if gate_q is not None and sp <= 1 and _sparse_qsa_nax_enabled():
        sp = 2
    if sp > 1:
        params = mx.array([q_offset, kl], dtype=mx.int32)
        o_part, lse = _attn_splitk_kernel()(
            inputs=[queries, keys, values, sel, params, scale_arr],
            template=[
                ("GQA", gqa),
                ("TOPK", TOPK),
                ("PT", pt),
                ("PV_TERMS", terms),
                ("SP", sp),
            ],
            grid=(lq * 64, kvh, sp),
            threadgroup=(64, 1, 1),
            output_shapes=[(lq * heads, sp, HEAD_DIM), (lq * heads, sp)],
            output_dtypes=[mx.float32, mx.float32],
        )
        has_gate = gate_q is not None
        gate_in = mx.contiguous(gate_q) if has_gate else scale_arr
        (out,) = _attn_splitk_combine_kernel()(
            inputs=[o_part, lse, gate_in],
            template=[("SP", sp), ("HAS_GATE", 1 if has_gate else 0)],
            grid=(HEAD_DIM, lq * heads, 1),
            threadgroup=(HEAD_DIM, 1, 1),
            output_shapes=[(1, lq, heads, HEAD_DIM)],
            output_dtypes=[queries.dtype],
        )
        return out
    qpg = _effective_queries_per_group()
    params = mx.array([q_offset, kl, lq], dtype=mx.int32)
    (out,) = _attn_kernel()(
        inputs=[
            queries,
            keys,
            values,
            sel,
            params,
            scale_arr,
        ],
        template=[
            ("GQA", gqa),
            ("TOPK", TOPK),
            ("PT", pt),
            ("PV_TERMS", terms),
            ("QPG", qpg),
        ],
        grid=(-(-lq // qpg) * 64 * qpg, kvh, 1),
        threadgroup=(64 * qpg, 1, 1),
        output_shapes=[(1, lq, heads, HEAD_DIM)],
        output_dtypes=[queries.dtype],
    )
    if gate_q is not None:
        gate = mx.sigmoid(
            gate_q.reshape(1, lq, heads, 2, HEAD_DIM)[:, :, :, 1, :]
        )
        out = out * gate
    return out


_ATTN_BATCHED_SOURCE = r"""
    // Batched NAX QSA main attention. Grid: (query, KV head, batch); 2 simdgroups.
    // Row (b, tq) attends its own top-512 four-token blocks + 0..3 causal tail tokens
    // anchored at pads[b] inside keys[b] / values[b], with vis = key_lens[b * Lq + tq].
    constexpr int D = 256;
    constexpr int TDH = 8;
    constexpr int SB = 8;
    constexpr int PV_K = PV_TERMS == 2 ? 32 : 16;
    threadgroup float xchg[2][8 * 32];

    const int tq = int(threadgroup_position_in_grid.x);
    const int kvh = int(threadgroup_position_in_grid.y);
    const int b = int(threadgroup_position_in_grid.z);
    const int lq = int(threadgroups_per_grid.x);
    const ushort dh = simdgroup_index_in_threadgroup;
    const ushort lane = thread_index_in_simdgroup;
    const short qid = lane >> 2;
    const short fm = (qid & 4) | ((lane >> 1) & 3);
    const short fn = ((qid & 2) | (lane & 1)) * 4;

    const int kL = params[0];
    const int pad = pads[b];
    const int vis = key_lens[b * lq + tq];
    const float scale2 = scale[0] * 1.44269504089f;
    const int complete = vis >> 2;
    const int nsel = min(TOPK, complete);
    const int ntail = vis - (complete << 2);
    const int U = nsel + (ntail > 0 ? 1 : 0);
    const int nsteps = (U + SB - 1) / SB;
    const bool r1_ok = fm + 8 < GQA;
    const int h0 = kvh * GQA + fm;
    const int h1 = kvh * GQA + (r1_ok ? fm + 8 : fm);
    const int max_rel = max(0, kL - 1 - pad);

    const int64_t sqh = q_strides[1], sql = q_strides[2];
    const uint skl = uint(k_strides[2]), svl = uint(v_strides[2]);
    const short fcol = 2 * fn;
    const device bfloat* kb = (const device bfloat*)k
        + size_t(b) * k_strides[0] + size_t(kvh) * k_strides[1]
        + size_t(pad) * skl + dh * 128 + fcol;
    const device bfloat* vb = (const device bfloat*)v
        + size_t(b) * v_strides[0] + size_t(kvh) * v_strides[1]
        + size_t(pad) * svl + dh * 128 + fcol;
    const device bfloat* qp0 = (const device bfloat*)q
        + size_t(b) * q_strides[0] + h0 * sqh + tq * sql + dh * 128 + fcol;
    const device bfloat* qp1 = (const device bfloat*)q
        + size_t(b) * q_strides[0] + h1 * sqh + tq * sql + dh * 128 + fcol;
    const device int* blk = sel + size_t(b * lq + tq) * TOPK;

    constexpr auto qk_desc = mpp::tensor_ops::matmul2d_descriptor(
        16, 32, 32, false, true, true, mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
    mpp::tensor_ops::matmul2d<qk_desc, metal::execution_simdgroup> qk_op;
    constexpr auto pv_desc = mpp::tensor_ops::matmul2d_descriptor(
        16, 32, PV_K, false, false, true, mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
    mpp::tensor_ops::matmul2d<pv_desc, metal::execution_simdgroup> pv_op;
    auto qa_ct = qk_op.template get_left_input_cooperative_tensor<bfloat, bfloat, float>();
    auto kb_ct = qk_op.template get_right_input_cooperative_tensor<bfloat, bfloat, float>();
    using qa_t = metal::remove_addrspace_t<decltype(qa_ct)>;
    using kb_t = metal::remove_addrspace_t<decltype(kb_ct)>;
    auto pa_ct = pv_op.template get_left_input_cooperative_tensor<PT, bfloat, float>();
    auto vb_ct = pv_op.template get_right_input_cooperative_tensor<PT, bfloat, float>();
    using pa_t = metal::remove_addrspace_t<decltype(pa_ct)>;
    using vb_t = metal::remove_addrspace_t<decltype(vb_ct)>;
    auto of0 = pv_op.template get_destination_cooperative_tensor<pa_t, vb_t, float>();
    auto of1 = pv_op.template get_destination_cooperative_tensor<pa_t, vb_t, float>();
    auto of2 = pv_op.template get_destination_cooperative_tensor<pa_t, vb_t, float>();
    auto of3 = pv_op.template get_destination_cooperative_tensor<pa_t, vb_t, float>();
    UNROLL for (short i = 0; i < 16; ++i) {
      of0[i] = 0.0f;
      of1[i] = 0.0f;
      of2[i] = 0.0f;
      of3[i] = 0.0f;
    }
    float max_s[2] = {-FLT_MAX, -FLT_MAX};
    float sum_s[2] = {0.0f, 0.0f};

    auto blk_at = [&](int u) -> int { return u < nsel ? blk[u] : complete; };
    int nrow_b[4];
    int ncol_n[2];
    auto fetch = [&](int u0) {
      UNROLL for (short r = 0; r < 4; ++r) {
        const int u = u0 + ((16 * (r >> 1) + fm + 8 * (r & 1)) >> 2);
        nrow_b[r] = u < U ? blk_at(u) : 0;
      }
      UNROLL for (short f = 0; f < 2; ++f) {
        const int u = u0 + 4 * f + (fn >> 2);
        ncol_n[f] = u < nsel ? 4 : (u < U ? ntail : 0);
      }
    };
    fetch(0);

    for (int step = 0; step < nsteps; ++step) {
      uint krow[4];
      UNROLL for (short r = 0; r < 4; ++r) {
        krow[r] = uint(min(nrow_b[r] * 4 + (fm & 3), max_rel));
      }
      int nvis[2];
      UNROLL for (short f = 0; f < 2; ++f) {
        nvis[f] = ncol_n[f];
      }
      if (step + 1 < nsteps) {
        fetch((step + 1) * SB);
      }

      auto s_ct = qk_op.template get_destination_cooperative_tensor<qa_t, kb_t, float>();
      UNROLL for (short i = 0; i < 16; ++i) {
        s_ct[i] = 0.0f;
      }
      UNROLL for (short jj = 0; jj < TDH / 2; ++jj) {
        const vec<bfloat, 8> qa = *(const device vec<bfloat, 8>*)(qp0 + 32 * jj);
        const vec<bfloat, 8> qb = r1_ok ? *(const device vec<bfloat, 8>*)(qp1 + 32 * jj) : vec<bfloat, 8>(0);
        const vec<bfloat, 8> a0 = *(const device vec<bfloat, 8>*)(kb + (krow[0] * skl + 32 * jj));
        const vec<bfloat, 8> a1 = *(const device vec<bfloat, 8>*)(kb + (krow[1] * skl + 32 * jj));
        const vec<bfloat, 8> a2 = *(const device vec<bfloat, 8>*)(kb + (krow[2] * skl + 32 * jj));
        const vec<bfloat, 8> a3 = *(const device vec<bfloat, 8>*)(kb + (krow[3] * skl + 32 * jj));
        UNROLL for (short j = 0; j < 4; ++j) {
          qa_ct[j] = qa[j];
          qa_ct[4 + j] = qb[j];
          qa_ct[8 + j] = qa[4 + j];
          qa_ct[12 + j] = qb[4 + j];
          kb_ct[j] = a0[j];
          kb_ct[4 + j] = a1[j];
          kb_ct[8 + j] = a2[j];
          kb_ct[12 + j] = a3[j];
          kb_ct[16 + j] = a0[4 + j];
          kb_ct[20 + j] = a1[4 + j];
          kb_ct[24 + j] = a2[4 + j];
          kb_ct[28 + j] = a3[4 + j];
        }
        qk_op.run(qa_ct, kb_ct, s_ct);
      }
      vec<float, 8> s[2];
      UNROLL for (short i = 0; i < 8; ++i) {
        s[0][i] = s_ct[i];
        s[1][i] = s_ct[8 + i];
      }

      UNROLL for (short f = 0; f < 2; ++f) {
        threadgroup float* mine = xchg[dh];
        const threadgroup float* peer = xchg[1 - dh];
        UNROLL for (short i = 0; i < 8; ++i) {
          mine[lane * 8 + i] = s[f][i];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        UNROLL for (short i = 0; i < 8; ++i) {
          s[f][i] += peer[lane * 8 + i];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
      }

      UNROLL for (short f = 0; f < 2; ++f) {
        UNROLL for (short j = 0; j < 4; ++j) {
          const bool ok = j < nvis[f];
          s[f][j] = ok ? s[f][j] * scale2 : -INFINITY;
          s[f][4 + j] = ok ? s[f][4 + j] * scale2 : -INFINITY;
        }
      }
      float factor[2];
      UNROLL for (short i = 0; i < 2; ++i) {
        float m = -INFINITY;
        UNROLL for (short f = 0; f < 2; ++f) {
          m = max(m, max(max(s[f][4 * i], s[f][4 * i + 1]), max(s[f][4 * i + 2], s[f][4 * i + 3])));
        }
        m = max(m, simd_shuffle_xor(m, ushort(1)));
        m = max(m, simd_shuffle_xor(m, ushort(8)));
        const float new_max = max(max_s[i], m);
        float rs = 0.0f;
        UNROLL for (short f = 0; f < 2; ++f) {
          UNROLL for (short j = 0; j < 4; ++j) {
            s[f][4 * i + j] = fast::exp2(s[f][4 * i + j] - new_max);
            rs += s[f][4 * i + j];
          }
        }
        rs += simd_shuffle_xor(rs, ushort(1));
        rs += simd_shuffle_xor(rs, ushort(8));
        factor[i] = fast::exp2(max_s[i] - new_max);
        max_s[i] = new_max;
        sum_s[i] = sum_s[i] * factor[i] + rs;
      }
      if (simd_any(factor[0] != 1.0f || factor[1] != 1.0f)) {
        UNROLL for (short h = 0; h < 2; ++h) {
          UNROLL for (short j = 0; j < 4; ++j) {
            of0[8 * h + j] *= factor[0];
            of0[8 * h + 4 + j] *= factor[1];
            of1[8 * h + j] *= factor[0];
            of1[8 * h + 4 + j] *= factor[1];
            of2[8 * h + j] *= factor[0];
            of2[8 * h + 4 + j] *= factor[1];
            of3[8 * h + j] *= factor[0];
            of3[8 * h + 4 + j] *= factor[1];
          }
        }
      }
      UNROLL for (short f = 0; f < 2; ++f) {
        vec<PT, 8> pc[PV_TERMS];
        {
          vec<float, 8> rest = s[f];
          UNROLL for (short tt = 0; tt < PV_TERMS; ++tt) {
            UNROLL for (short i = 0; i < 8; ++i) {
              const PT piece = PT(rest[i]);
              pc[tt][i] = piece;
              rest[i] -= float(piece);
            }
          }
        }
        UNROLL for (short id = 0; id < TDH; id += 2) {
          const vec<bfloat, 8> ra = *(const device vec<bfloat, 8>*)(vb + (krow[2 * f] * svl + 16 * id));
          const vec<bfloat, 8> rb = *(const device vec<bfloat, 8>*)(vb + (krow[2 * f + 1] * svl + 16 * id));
          UNROLL for (short j = 0; j < 4; ++j) {
            vb_ct[j] = ra[j];
            vb_ct[4 + j] = rb[j];
            vb_ct[8 + j] = ra[4 + j];
            vb_ct[12 + j] = rb[4 + j];
            if (PV_K == 32) {
              vb_ct[16 + j] = ra[j];
              vb_ct[20 + j] = rb[j];
              vb_ct[24 + j] = ra[4 + j];
              vb_ct[28 + j] = rb[4 + j];
            }
          }
          UNROLL for (short tt = 0; tt < PV_TERMS; tt += PV_K / 16) {
            UNROLL for (short i = 0; i < 8; ++i) {
              pa_ct[i] = pc[tt][i];
              if (PV_K == 32) {
                pa_ct[8 + i] = pc[tt + 1][i];
              }
            }
            if (id == 0) {
              pv_op.run(pa_ct, vb_ct, of0);
            } else if (id == 2) {
              pv_op.run(pa_ct, vb_ct, of1);
            } else if (id == 4) {
              pv_op.run(pa_ct, vb_ct, of2);
            } else {
              pv_op.run(pa_ct, vb_ct, of3);
            }
          }
        }
      }
    }

    UNROLL for (short i = 0; i < 2; ++i) {
      if (i == 1 && !r1_ok) {
        continue;
      }
      const float rr = 1.0f / sum_s[i];
      device bfloat* o = (device bfloat*)out
          + (size_t(b * lq + tq) * (2 * GQA) + (i == 0 ? h0 : h1)) * D
          + dh * 128 + fcol;
      UNROLL for (short jj = 0; jj < TDH / 2; ++jj) {
        vec<bfloat, 8> w;
        UNROLL for (short j = 0; j < 4; ++j) {
          float e0, e1;
          if (jj == 0) {
            e0 = of0[4 * i + j];
            e1 = of0[8 + 4 * i + j];
          } else if (jj == 1) {
            e0 = of1[4 * i + j];
            e1 = of1[8 + 4 * i + j];
          } else if (jj == 2) {
            e0 = of2[4 * i + j];
            e1 = of2[8 + 4 * i + j];
          } else {
            e0 = of3[4 * i + j];
            e1 = of3[8 + 4 * i + j];
          }
          w[j] = bfloat(e0 * rr);
          w[4 + j] = bfloat(e1 * rr);
        }
        *(device vec<bfloat, 8>*)(o + 32 * jj) = w;
      }
    }
"""


_ATTN_BATCHED_SPLITK_SOURCE = r"""
    // Split-K Batched NAX QSA main attention. Grid: (query, KV head, batch * SP).
    constexpr int D = 256;
    constexpr int TDH = 8;
    constexpr int SB = 8;
    constexpr int PV_K = PV_TERMS == 2 ? 32 : 16;
    threadgroup float xchg[2][8 * 32];

    const int tq = int(threadgroup_position_in_grid.x);
    const int kvh = int(threadgroup_position_in_grid.y);
    const int z = int(threadgroup_position_in_grid.z);
    const int b = z / SP;
    const int sp = z % SP;
    const int lq = int(threadgroups_per_grid.x);
    const ushort dh = simdgroup_index_in_threadgroup;
    const ushort lane = thread_index_in_simdgroup;
    const short qid = lane >> 2;
    const short fm = (qid & 4) | ((lane >> 1) & 3);
    const short fn = ((qid & 2) | (lane & 1)) * 4;

    const int kL = params[0];
    const int pad = pads[b];
    const int vis = key_lens[b * lq + tq];
    const float scale2 = scale[0] * 1.44269504089f;
    const int complete = vis >> 2;
    const int nsel = min(TOPK, complete);
    const int ntail = vis - (complete << 2);
    const int U = nsel + (ntail > 0 ? 1 : 0);
    const int nsteps = (U + SB - 1) / SB;
    const int steps_per_sp = (nsteps + SP - 1) / SP;
    const int step_lo = sp * steps_per_sp;
    const int step_hi = min(nsteps, step_lo + steps_per_sp);
    const bool r1_ok = fm + 8 < GQA;
    const int h0 = kvh * GQA + fm;
    const int h1 = kvh * GQA + (r1_ok ? fm + 8 : fm);
    const int max_rel = max(0, kL - 1 - pad);

    if (step_lo >= step_hi) {
      if (dh == 0 && fn == 0) {
        const size_t qh0 = size_t(b * lq + tq) * (2 * GQA) + h0;
        lse[qh0 * SP + sp] = -INFINITY;
        if (r1_ok) {
          const size_t qh1 = size_t(b * lq + tq) * (2 * GQA) + h1;
          lse[qh1 * SP + sp] = -INFINITY;
        }
      }
      return;
    }

    const int64_t sqh = q_strides[1], sql = q_strides[2];
    const uint skl = uint(k_strides[2]), svl = uint(v_strides[2]);
    const short fcol = 2 * fn;
    const device bfloat* kb = (const device bfloat*)k
        + size_t(b) * k_strides[0] + size_t(kvh) * k_strides[1]
        + size_t(pad) * skl + dh * 128 + fcol;
    const device bfloat* vb = (const device bfloat*)v
        + size_t(b) * v_strides[0] + size_t(kvh) * v_strides[1]
        + size_t(pad) * svl + dh * 128 + fcol;
    const device bfloat* qp0 = (const device bfloat*)q
        + size_t(b) * q_strides[0] + h0 * sqh + tq * sql + dh * 128 + fcol;
    const device bfloat* qp1 = (const device bfloat*)q
        + size_t(b) * q_strides[0] + h1 * sqh + tq * sql + dh * 128 + fcol;
    const device int* blk = sel + size_t(b * lq + tq) * TOPK;

    constexpr auto qk_desc = mpp::tensor_ops::matmul2d_descriptor(
        16, 32, 32, false, true, true, mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
    mpp::tensor_ops::matmul2d<qk_desc, metal::execution_simdgroup> qk_op;
    constexpr auto pv_desc = mpp::tensor_ops::matmul2d_descriptor(
        16, 32, PV_K, false, false, true, mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
    mpp::tensor_ops::matmul2d<pv_desc, metal::execution_simdgroup> pv_op;
    auto qa_ct = qk_op.template get_left_input_cooperative_tensor<bfloat, bfloat, float>();
    auto kb_ct = qk_op.template get_right_input_cooperative_tensor<bfloat, bfloat, float>();
    using qa_t = metal::remove_addrspace_t<decltype(qa_ct)>;
    using kb_t = metal::remove_addrspace_t<decltype(kb_ct)>;
    auto pa_ct = pv_op.template get_left_input_cooperative_tensor<PT, bfloat, float>();
    auto vb_ct = pv_op.template get_right_input_cooperative_tensor<PT, bfloat, float>();
    using pa_t = metal::remove_addrspace_t<decltype(pa_ct)>;
    using vb_t = metal::remove_addrspace_t<decltype(vb_ct)>;
    auto of0 = pv_op.template get_destination_cooperative_tensor<pa_t, vb_t, float>();
    auto of1 = pv_op.template get_destination_cooperative_tensor<pa_t, vb_t, float>();
    auto of2 = pv_op.template get_destination_cooperative_tensor<pa_t, vb_t, float>();
    auto of3 = pv_op.template get_destination_cooperative_tensor<pa_t, vb_t, float>();
    UNROLL for (short i = 0; i < 16; ++i) {
      of0[i] = 0.0f;
      of1[i] = 0.0f;
      of2[i] = 0.0f;
      of3[i] = 0.0f;
    }
    float max_s[2] = {-FLT_MAX, -FLT_MAX};
    float sum_s[2] = {0.0f, 0.0f};

    auto blk_at = [&](int u) -> int { return u < nsel ? blk[u] : complete; };
    int nrow_b[4];
    int ncol_n[2];
    auto fetch = [&](int u0) {
      UNROLL for (short r = 0; r < 4; ++r) {
        const int u = u0 + ((16 * (r >> 1) + fm + 8 * (r & 1)) >> 2);
        nrow_b[r] = u < U ? blk_at(u) : 0;
      }
      UNROLL for (short f = 0; f < 2; ++f) {
        const int u = u0 + 4 * f + (fn >> 2);
        ncol_n[f] = u < nsel ? 4 : (u < U ? ntail : 0);
      }
    };
    fetch(step_lo * SB);

    for (int step = step_lo; step < step_hi; ++step) {
      uint krow[4];
      UNROLL for (short r = 0; r < 4; ++r) {
        krow[r] = uint(min(nrow_b[r] * 4 + (fm & 3), max_rel));
      }
      int nvis[2];
      UNROLL for (short f = 0; f < 2; ++f) {
        nvis[f] = ncol_n[f];
      }
      if (step + 1 < step_hi) {
        fetch((step + 1) * SB);
      }

      auto s_ct = qk_op.template get_destination_cooperative_tensor<qa_t, kb_t, float>();
      UNROLL for (short i = 0; i < 16; ++i) {
        s_ct[i] = 0.0f;
      }
      UNROLL for (short jj = 0; jj < TDH / 2; ++jj) {
        const vec<bfloat, 8> qa = *(const device vec<bfloat, 8>*)(qp0 + 32 * jj);
        const vec<bfloat, 8> qb = r1_ok ? *(const device vec<bfloat, 8>*)(qp1 + 32 * jj) : vec<bfloat, 8>(0);
        const vec<bfloat, 8> a0 = *(const device vec<bfloat, 8>*)(kb + (krow[0] * skl + 32 * jj));
        const vec<bfloat, 8> a1 = *(const device vec<bfloat, 8>*)(kb + (krow[1] * skl + 32 * jj));
        const vec<bfloat, 8> a2 = *(const device vec<bfloat, 8>*)(kb + (krow[2] * skl + 32 * jj));
        const vec<bfloat, 8> a3 = *(const device vec<bfloat, 8>*)(kb + (krow[3] * skl + 32 * jj));
        UNROLL for (short j = 0; j < 4; ++j) {
          qa_ct[j] = qa[j];
          qa_ct[4 + j] = qb[j];
          qa_ct[8 + j] = qa[4 + j];
          qa_ct[12 + j] = qb[4 + j];
          kb_ct[j] = a0[j];
          kb_ct[4 + j] = a1[j];
          kb_ct[8 + j] = a2[j];
          kb_ct[12 + j] = a3[j];
          kb_ct[16 + j] = a0[4 + j];
          kb_ct[20 + j] = a1[4 + j];
          kb_ct[24 + j] = a2[4 + j];
          kb_ct[28 + j] = a3[4 + j];
        }
        qk_op.run(qa_ct, kb_ct, s_ct);
      }
      vec<float, 8> s[2];
      UNROLL for (short i = 0; i < 8; ++i) {
        s[0][i] = s_ct[i];
        s[1][i] = s_ct[8 + i];
      }

      UNROLL for (short f = 0; f < 2; ++f) {
        threadgroup float* mine = xchg[dh];
        const threadgroup float* peer = xchg[1 - dh];
        UNROLL for (short i = 0; i < 8; ++i) {
          mine[lane * 8 + i] = s[f][i];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        UNROLL for (short i = 0; i < 8; ++i) {
          s[f][i] += peer[lane * 8 + i];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
      }

      UNROLL for (short f = 0; f < 2; ++f) {
        UNROLL for (short j = 0; j < 4; ++j) {
          const bool ok = j < nvis[f];
          s[f][j] = ok ? s[f][j] * scale2 : -INFINITY;
          s[f][4 + j] = ok ? s[f][4 + j] * scale2 : -INFINITY;
        }
      }
      float factor[2];
      UNROLL for (short i = 0; i < 2; ++i) {
        float m = -INFINITY;
        UNROLL for (short f = 0; f < 2; ++f) {
          m = max(m, max(max(s[f][4 * i], s[f][4 * i + 1]), max(s[f][4 * i + 2], s[f][4 * i + 3])));
        }
        m = max(m, simd_shuffle_xor(m, ushort(1)));
        m = max(m, simd_shuffle_xor(m, ushort(8)));
        const float new_max = max(max_s[i], m);
        float rs = 0.0f;
        UNROLL for (short f = 0; f < 2; ++f) {
          UNROLL for (short j = 0; j < 4; ++j) {
            s[f][4 * i + j] = fast::exp2(s[f][4 * i + j] - new_max);
            rs += s[f][4 * i + j];
          }
        }
        rs += simd_shuffle_xor(rs, ushort(1));
        rs += simd_shuffle_xor(rs, ushort(8));
        factor[i] = fast::exp2(max_s[i] - new_max);
        max_s[i] = new_max;
        sum_s[i] = sum_s[i] * factor[i] + rs;
      }
      if (simd_any(factor[0] != 1.0f || factor[1] != 1.0f)) {
        UNROLL for (short h = 0; h < 2; ++h) {
          UNROLL for (short j = 0; j < 4; ++j) {
            of0[8 * h + j] *= factor[0];
            of0[8 * h + 4 + j] *= factor[1];
            of1[8 * h + j] *= factor[0];
            of1[8 * h + 4 + j] *= factor[1];
            of2[8 * h + j] *= factor[0];
            of2[8 * h + 4 + j] *= factor[1];
            of3[8 * h + j] *= factor[0];
            of3[8 * h + 4 + j] *= factor[1];
          }
        }
      }
      UNROLL for (short f = 0; f < 2; ++f) {
        vec<PT, 8> pc[PV_TERMS];
        {
          vec<float, 8> rest = s[f];
          UNROLL for (short tt = 0; tt < PV_TERMS; ++tt) {
            UNROLL for (short i = 0; i < 8; ++i) {
              const PT piece = PT(rest[i]);
              pc[tt][i] = piece;
              rest[i] -= float(piece);
            }
          }
        }
        UNROLL for (short id = 0; id < TDH; id += 2) {
          const vec<bfloat, 8> ra = *(const device vec<bfloat, 8>*)(vb + (krow[2 * f] * svl + 16 * id));
          const vec<bfloat, 8> rb = *(const device vec<bfloat, 8>*)(vb + (krow[2 * f + 1] * svl + 16 * id));
          UNROLL for (short j = 0; j < 4; ++j) {
            vb_ct[j] = ra[j];
            vb_ct[4 + j] = rb[j];
            vb_ct[8 + j] = ra[4 + j];
            vb_ct[12 + j] = rb[4 + j];
            if (PV_K == 32) {
              vb_ct[16 + j] = ra[j];
              vb_ct[20 + j] = rb[j];
              vb_ct[24 + j] = ra[4 + j];
              vb_ct[28 + j] = rb[4 + j];
            }
          }
          UNROLL for (short tt = 0; tt < PV_TERMS; tt += PV_K / 16) {
            UNROLL for (short i = 0; i < 8; ++i) {
              pa_ct[i] = pc[tt][i];
              if (PV_K == 32) {
                pa_ct[8 + i] = pc[tt + 1][i];
              }
            }
            if (id == 0) {
              pv_op.run(pa_ct, vb_ct, of0);
            } else if (id == 2) {
              pv_op.run(pa_ct, vb_ct, of1);
            } else if (id == 4) {
              pv_op.run(pa_ct, vb_ct, of2);
            } else {
              pv_op.run(pa_ct, vb_ct, of3);
            }
          }
        }
      }
    }

    UNROLL for (short i = 0; i < 2; ++i) {
      if (i == 1 && !r1_ok) {
        continue;
      }
      const size_t qh = size_t(b * lq + tq) * (2 * GQA) + (i == 0 ? h0 : h1);
      const bool ok = sum_s[i] > 0.0f;
      if (dh == 0 && fn == 0) {
        lse[qh * SP + sp] = ok ? (max_s[i] + fast::log2(sum_s[i])) : -INFINITY;
      }
      const float rr = ok ? (1.0f / sum_s[i]) : 0.0f;
      device float* o = (device float*)o_part + (qh * SP + sp) * D + dh * 128 + fcol;
      UNROLL for (short jj = 0; jj < TDH / 2; ++jj) {
        vec<float, 4> w0, w1;
        UNROLL for (short j = 0; j < 4; ++j) {
          float e0, e1;
          if (jj == 0) {
            e0 = of0[4 * i + j];
            e1 = of0[8 + 4 * i + j];
          } else if (jj == 1) {
            e0 = of1[4 * i + j];
            e1 = of1[8 + 4 * i + j];
          } else if (jj == 2) {
            e0 = of2[4 * i + j];
            e1 = of2[8 + 4 * i + j];
          } else {
            e0 = of3[4 * i + j];
            e1 = of3[8 + 4 * i + j];
          }
          w0[j] = e0 * rr;
          w1[j] = e1 * rr;
        }
        *(device vec<float, 4>*)(o + 32 * jj) = w0;
        *(device vec<float, 4>*)(o + 32 * jj + 4) = w1;
      }
    }
"""


@functools.lru_cache(maxsize=None)
def _attn_batched_splitk_kernel():
    return mx.fast.metal_kernel(
        name="omlx_qwen4_qsa_nax_batched_splitk_attention",
        input_names=["q", "k", "v", "sel", "pads", "key_lens", "params", "scale"],
        output_names=["o_part", "lse"],
        source=_ATTN_BATCHED_SPLITK_SOURCE,
        header=_ATTN_HEADER,
        ensure_row_contiguous=False,
    )


@functools.lru_cache(maxsize=None)
def _attn_batched_kernel():
    return mx.fast.metal_kernel(
        name="omlx_qwen4_qsa_nax_batched_attention",
        input_names=["q", "k", "v", "sel", "pads", "key_lens", "params", "scale"],
        output_names=["out"],
        source=_ATTN_BATCHED_SOURCE,
        header=_ATTN_HEADER,
        ensure_row_contiguous=False,
    )


def sparse_gqa_attention_batched(
    queries: mx.array,
    keys: mx.array,
    values: mx.array,
    selected_blocks: mx.array,
    paddings: list[int],
    key_lens: list[int],
    *,
    scale: float | None = None,
    splits: int | None = None,
) -> mx.array:
    """Batched NAX QSA main attention for ``queries`` [B, H, Lq, 256], K/V
    [B, 2, kL, 256], chronological ``selected_blocks`` [B * Lq, 512].
    Returns [B, Lq, H, 256].
    """
    batch, heads, lq, _ = queries.shape
    kl = keys.shape[2]
    kvh = keys.shape[1]
    gqa = heads // kvh
    if scale is None:
        scale = HEAD_DIM**-0.5
    sel = selected_blocks.reshape(batch * lq, TOPK)
    if sel.dtype != mx.int32:
        sel = sel.astype(mx.int32)
    sel = mx.contiguous(sel)
    pt, terms = _PV_MODES[PV_MODE]
    scale_arr = _scale_array(float(scale))
    sp = (
        (_default_splits(batch * lq * kvh) if _sparse_qsa_nax_enabled() else 1)
        if splits is None
        else int(splits)
    )
    if sp > 1:
        o_part, lse = _attn_batched_splitk_kernel()(
            inputs=[
                queries,
                keys,
                values,
                sel,
                mx.array(paddings, dtype=mx.int32),
                mx.array(key_lens, dtype=mx.int32),
                mx.array([kl], dtype=mx.int32),
                scale_arr,
            ],
            template=[
                ("GQA", gqa),
                ("TOPK", TOPK),
                ("PT", pt),
                ("PV_TERMS", terms),
                ("SP", sp),
            ],
            grid=(lq * 64, kvh, batch * sp),
            threadgroup=(64, 1, 1),
            output_shapes=[(batch * lq * heads, sp, HEAD_DIM), (batch * lq * heads, sp)],
            output_dtypes=[mx.float32, mx.float32],
        )
        (out,) = _attn_splitk_combine_kernel()(
            inputs=[o_part, lse, scale_arr],
            template=[("SP", sp), ("HAS_GATE", 0)],
            grid=(HEAD_DIM, batch * lq * heads, 1),
            threadgroup=(HEAD_DIM, 1, 1),
            output_shapes=[(batch, lq, heads, HEAD_DIM)],
            output_dtypes=[queries.dtype],
        )
        return out
    (out,) = _attn_batched_kernel()(
        inputs=[
            queries,
            keys,
            values,
            sel,
            mx.array(paddings, dtype=mx.int32),
            mx.array(key_lens, dtype=mx.int32),
            mx.array([kl], dtype=mx.int32),
            scale_arr,
        ],
        template=[
            ("GQA", gqa),
            ("TOPK", TOPK),
            ("PT", pt),
            ("PV_TERMS", terms),
        ],
        grid=(lq * 64, kvh, batch),
        threadgroup=(64, 1, 1),
        output_shapes=[(batch, lq, heads, HEAD_DIM)],
        output_dtypes=[queries.dtype],
    )
    return out


_ATTN_Q8_SOURCE = r"""
    // Grid: (query, KV head); 2 simdgroups: sg = which 128-dim half of D.
    // On-chip affine 8-bit (group_size=64) dequantization of packed K/V:
    //   w: [1, KVH, kL, 64] uint32 (= [1, KVH, kL, 256] uchar little-endian)
    //   s, b: [1, KVH, kL, 4] bfloat16 (4 groups of 64 dims)
    // Each lane's 8-element fragment load (fcol = 2 * fn in {0, 8, 16, 24})
    // lies entirely inside a single 64-dim quantization group.
    constexpr int D = 256;
    constexpr int TDH = 8;      // 16-wide head-dim fragments per half
    constexpr int SB = 8;       // blocks (4 tokens each) per step: 32 keys
    constexpr int PV_K = PV_TERMS == 2 ? 32 : 16;
    threadgroup float xchg[2][8 * 32];

    const int tq = int(threadgroup_position_in_grid.x);
    const int kvh = int(threadgroup_position_in_grid.y);
    const ushort dh = simdgroup_index_in_threadgroup;
    const ushort lane = thread_index_in_simdgroup;
    const short qid = lane >> 2;
    const short fm = (qid & 4) | ((lane >> 1) & 3);
    const short fn = ((qid & 2) | (lane & 1)) * 4;

    const int q_offset = params[0];
    const int kL = params[1];
    const float scale2 = scale[0] * 1.44269504089f;
    const int p = q_offset + tq;
    const int complete = (p + 1) >> 2;
    const int nsel = min(TOPK, complete);        // valid selected blocks
    const int ntail = p + 1 - (complete << 2);   // 0..3 tail tokens
    const int U = nsel + (ntail > 0 ? 1 : 0);    // blocks: selection, then tail
    const int nsteps = (U + SB - 1) / SB;
    const bool r1_ok = fm + 8 < GQA;             // row fm + 8 is a real head
    const int h0 = kvh * GQA + fm;
    const int h1 = kvh * GQA + (r1_ok ? fm + 8 : fm);

    const int64_t sqh = int64_t(q_strides[1]), sql = int64_t(q_strides[2]);
    const int64_t kw_row_bytes = int64_t(k_w_strides[2]) * 4;
    const int64_t vw_row_bytes = int64_t(v_w_strides[2]) * 4;
    const int64_t sks = int64_t(k_s_strides[2]), skb = int64_t(k_b_strides[2]);
    const int64_t svs = int64_t(v_s_strides[2]), svb = int64_t(v_b_strides[2]);
    const short fcol = 2 * fn;

    const device uchar* kw_base = (const device uchar*)k_w
        + int64_t(kvh) * int64_t(k_w_strides[1]) * 4 + dh * 128 + fcol;
    const device uchar* vw_base = (const device uchar*)v_w
        + int64_t(kvh) * int64_t(v_w_strides[1]) * 4 + dh * 128 + fcol;
    const device bfloat* ks_base = (const device bfloat*)k_s + int64_t(kvh) * int64_t(k_s_strides[1]);
    const device bfloat* kb_base = (const device bfloat*)k_b + int64_t(kvh) * int64_t(k_b_strides[1]);
    const device bfloat* vs_base = (const device bfloat*)v_s + int64_t(kvh) * int64_t(v_s_strides[1]);
    const device bfloat* vb_base = (const device bfloat*)v_b + int64_t(kvh) * int64_t(v_b_strides[1]);
    const device bfloat* qp0 = (const device bfloat*)q + int64_t(h0) * sqh + int64_t(tq) * sql + dh * 128 + fcol;
    const device bfloat* qp1 = (const device bfloat*)q + int64_t(h1) * sqh + int64_t(tq) * sql + dh * 128 + fcol;
    const device int* blk = sel + size_t(tq) * TOPK;

    constexpr auto qk_desc = mpp::tensor_ops::matmul2d_descriptor(
        16, 32, 32, false, true, true, mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
    mpp::tensor_ops::matmul2d<qk_desc, metal::execution_simdgroup> qk_op;
    constexpr auto pv_desc = mpp::tensor_ops::matmul2d_descriptor(
        16, 32, PV_K, false, false, true, mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
    mpp::tensor_ops::matmul2d<pv_desc, metal::execution_simdgroup> pv_op;
    auto qa_ct = qk_op.template get_left_input_cooperative_tensor<bfloat, bfloat, float>();
    auto kb_ct = qk_op.template get_right_input_cooperative_tensor<bfloat, bfloat, float>();
    using qa_t = metal::remove_addrspace_t<decltype(qa_ct)>;
    using kb_t = metal::remove_addrspace_t<decltype(kb_ct)>;
    auto pa_ct = pv_op.template get_left_input_cooperative_tensor<PT, bfloat, float>();
    auto vb_ct = pv_op.template get_right_input_cooperative_tensor<PT, bfloat, float>();
    using pa_t = metal::remove_addrspace_t<decltype(pa_ct)>;
    using vb_t = metal::remove_addrspace_t<decltype(vb_ct)>;
    auto of0 = pv_op.template get_destination_cooperative_tensor<pa_t, vb_t, float>();
    auto of1 = pv_op.template get_destination_cooperative_tensor<pa_t, vb_t, float>();
    auto of2 = pv_op.template get_destination_cooperative_tensor<pa_t, vb_t, float>();
    auto of3 = pv_op.template get_destination_cooperative_tensor<pa_t, vb_t, float>();
    UNROLL for (short i = 0; i < 16; ++i) {
      of0[i] = 0.0f;
      of1[i] = 0.0f;
      of2[i] = 0.0f;
      of3[i] = 0.0f;
    }
    float max_s[2] = {-FLT_MAX, -FLT_MAX};
    float sum_s[2] = {0.0f, 0.0f};

    auto blk_at = [&](int u) -> int { return u < nsel ? blk[u] : complete; };
    int nrow_b[4];
    int ncol_n[2];
    auto fetch = [&](int u0) {
      UNROLL for (short r = 0; r < 4; ++r) {
        const int u = u0 + ((16 * (r >> 1) + fm + 8 * (r & 1)) >> 2);
        nrow_b[r] = u < U ? blk_at(u) : 0;
      }
      UNROLL for (short f = 0; f < 2; ++f) {
        const int u = u0 + 4 * f + (fn >> 2);
        ncol_n[f] = u < nsel ? 4 : (u < U ? ntail : 0);
      }
    };
    fetch(0);

    for (int step = 0; step < nsteps; ++step) {
      int64_t krow[4];
      UNROLL for (short r = 0; r < 4; ++r) {
        krow[r] = int64_t(min(nrow_b[r] * 4 + (fm & 3), kL - 1));
      }
      int nvis[2];
      UNROLL for (short f = 0; f < 2; ++f) {
        nvis[f] = ncol_n[f];
      }
      if (step + 1 < nsteps) {
        fetch((step + 1) * SB);
      }

      // S = Q K^T over this half of D with on-chip Q8 dequantization.
      auto s_ct = qk_op.template get_destination_cooperative_tensor<qa_t, kb_t, float>();
      UNROLL for (short i = 0; i < 16; ++i) {
        s_ct[i] = 0.0f;
      }
      float ks[4], kbias[4];
      UNROLL for (short jj = 0; jj < TDH / 2; ++jj) {
        const short g = dh * 2 + (jj >> 1);
        if ((jj & 1) == 0) {
          UNROLL for (short r = 0; r < 4; ++r) {
            ks[r] = float(ks_base[krow[r] * sks + g]);
            kbias[r] = float(kb_base[krow[r] * skb + g]);
          }
        }
        const vec<bfloat, 8> qa = *(const device vec<bfloat, 8>*)(qp0 + 32 * jj);
        const vec<bfloat, 8> qb = r1_ok ? *(const device vec<bfloat, 8>*)(qp1 + 32 * jj) : vec<bfloat, 8>(0);
        const vec<uchar, 8> q0 = *(const device vec<uchar, 8>*)(kw_base + krow[0] * kw_row_bytes + 32 * jj);
        const vec<uchar, 8> q1 = *(const device vec<uchar, 8>*)(kw_base + krow[1] * kw_row_bytes + 32 * jj);
        const vec<uchar, 8> q2 = *(const device vec<uchar, 8>*)(kw_base + krow[2] * kw_row_bytes + 32 * jj);
        const vec<uchar, 8> q3 = *(const device vec<uchar, 8>*)(kw_base + krow[3] * kw_row_bytes + 32 * jj);
        UNROLL for (short j = 0; j < 4; ++j) {
          qa_ct[j] = qa[j];
          qa_ct[4 + j] = qb[j];
          qa_ct[8 + j] = qa[4 + j];
          qa_ct[12 + j] = qb[4 + j];
          kb_ct[j] = bfloat(float(q0[j]) * ks[0] + kbias[0]);
          kb_ct[4 + j] = bfloat(float(q1[j]) * ks[1] + kbias[1]);
          kb_ct[8 + j] = bfloat(float(q2[j]) * ks[2] + kbias[2]);
          kb_ct[12 + j] = bfloat(float(q3[j]) * ks[3] + kbias[3]);
          kb_ct[16 + j] = bfloat(float(q0[4 + j]) * ks[0] + kbias[0]);
          kb_ct[20 + j] = bfloat(float(q1[4 + j]) * ks[1] + kbias[1]);
          kb_ct[24 + j] = bfloat(float(q2[4 + j]) * ks[2] + kbias[2]);
          kb_ct[28 + j] = bfloat(float(q3[4 + j]) * ks[3] + kbias[3]);
        }
        qk_op.run(qa_ct, kb_ct, s_ct);
      }
      vec<float, 8> s[2];
      UNROLL for (short i = 0; i < 8; ++i) {
        s[0][i] = s_ct[i];
        s[1][i] = s_ct[8 + i];
      }

      UNROLL for (short f = 0; f < 2; ++f) {
        threadgroup float* mine = xchg[dh];
        const threadgroup float* peer = xchg[1 - dh];
        UNROLL for (short i = 0; i < 8; ++i) {
          mine[lane * 8 + i] = s[f][i];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        UNROLL for (short i = 0; i < 8; ++i) {
          s[f][i] += peer[lane * 8 + i];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
      }

      UNROLL for (short f = 0; f < 2; ++f) {
        UNROLL for (short j = 0; j < 4; ++j) {
          const bool ok = j < nvis[f];
          s[f][j] = ok ? s[f][j] * scale2 : -INFINITY;
          s[f][4 + j] = ok ? s[f][4 + j] * scale2 : -INFINITY;
        }
      }
      float factor[2];
      UNROLL for (short i = 0; i < 2; ++i) {
        float m = -INFINITY;
        UNROLL for (short f = 0; f < 2; ++f) {
          m = max(m, max(max(s[f][4 * i], s[f][4 * i + 1]), max(s[f][4 * i + 2], s[f][4 * i + 3])));
        }
        m = max(m, simd_shuffle_xor(m, ushort(1)));
        m = max(m, simd_shuffle_xor(m, ushort(8)));
        const float new_max = max(max_s[i], m);
        float rs = 0.0f;
        UNROLL for (short f = 0; f < 2; ++f) {
          UNROLL for (short j = 0; j < 4; ++j) {
            s[f][4 * i + j] = fast::exp2(s[f][4 * i + j] - new_max);
            rs += s[f][4 * i + j];
          }
        }
        rs += simd_shuffle_xor(rs, ushort(1));
        rs += simd_shuffle_xor(rs, ushort(8));
        factor[i] = fast::exp2(max_s[i] - new_max);
        max_s[i] = new_max;
        sum_s[i] = sum_s[i] * factor[i] + rs;
      }
      if (simd_any(factor[0] != 1.0f || factor[1] != 1.0f)) {
        UNROLL for (short h = 0; h < 2; ++h) {
          UNROLL for (short j = 0; j < 4; ++j) {
            of0[8 * h + j] *= factor[0];
            of0[8 * h + 4 + j] *= factor[1];
            of1[8 * h + j] *= factor[0];
            of1[8 * h + 4 + j] *= factor[1];
            of2[8 * h + j] *= factor[0];
            of2[8 * h + 4 + j] *= factor[1];
            of3[8 * h + j] *= factor[0];
            of3[8 * h + 4 + j] *= factor[1];
          }
        }
      }
      UNROLL for (short f = 0; f < 2; ++f) {
        vec<PT, 8> pc[PV_TERMS];
        {
          vec<float, 8> rest = s[f];
          UNROLL for (short tt = 0; tt < PV_TERMS; ++tt) {
            UNROLL for (short i = 0; i < 8; ++i) {
              const PT piece = PT(rest[i]);
              pc[tt][i] = piece;
              rest[i] -= float(piece);
            }
          }
        }
        float vs0, vbias0, vs1, vbias1;
        UNROLL for (short id = 0; id < TDH; id += 2) {
          const short g = dh * 2 + (id >> 2);
          if ((id & 2) == 0) {
            vs0 = float(vs_base[krow[2 * f] * svs + g]);
            vbias0 = float(vb_base[krow[2 * f] * svb + g]);
            vs1 = float(vs_base[krow[2 * f + 1] * svs + g]);
            vbias1 = float(vb_base[krow[2 * f + 1] * svb + g]);
          }
          const vec<uchar, 8> qa_v = *(const device vec<uchar, 8>*)(vw_base + krow[2 * f] * vw_row_bytes + 16 * id);
          const vec<uchar, 8> qb_v = *(const device vec<uchar, 8>*)(vw_base + krow[2 * f + 1] * vw_row_bytes + 16 * id);
          UNROLL for (short j = 0; j < 4; ++j) {
            const bfloat ra_lo = bfloat(float(qa_v[j]) * vs0 + vbias0);
            const bfloat rb_lo = bfloat(float(qb_v[j]) * vs1 + vbias1);
            const bfloat ra_hi = bfloat(float(qa_v[4 + j]) * vs0 + vbias0);
            const bfloat rb_hi = bfloat(float(qb_v[4 + j]) * vs1 + vbias1);
            vb_ct[j] = ra_lo;
            vb_ct[4 + j] = rb_lo;
            vb_ct[8 + j] = ra_hi;
            vb_ct[12 + j] = rb_hi;
            if (PV_K == 32) {
              vb_ct[16 + j] = ra_lo;
              vb_ct[20 + j] = rb_lo;
              vb_ct[24 + j] = ra_hi;
              vb_ct[28 + j] = rb_hi;
            }
          }
          UNROLL for (short tt = 0; tt < PV_TERMS; tt += PV_K / 16) {
            UNROLL for (short i = 0; i < 8; ++i) {
              pa_ct[i] = pc[tt][i];
              if (PV_K == 32) {
                pa_ct[8 + i] = pc[tt + 1][i];
              }
            }
            if (id == 0) {
              pv_op.run(pa_ct, vb_ct, of0);
            } else if (id == 2) {
              pv_op.run(pa_ct, vb_ct, of1);
            } else if (id == 4) {
              pv_op.run(pa_ct, vb_ct, of2);
            } else {
              pv_op.run(pa_ct, vb_ct, of3);
            }
          }
        }
      }
    }

    UNROLL for (short i = 0; i < 2; ++i) {
      if (i == 1 && !r1_ok) {
        continue;
      }
      const float rr = 1.0f / sum_s[i];
      device bfloat* o = (device bfloat*)out + (size_t(tq) * (2 * GQA) + (i == 0 ? h0 : h1)) * D + dh * 128 + fcol;
      UNROLL for (short jj = 0; jj < TDH / 2; ++jj) {
        vec<bfloat, 8> w;
        UNROLL for (short j = 0; j < 4; ++j) {
          float e0, e1;
          if (jj == 0) {
            e0 = of0[4 * i + j];
            e1 = of0[8 + 4 * i + j];
          } else if (jj == 1) {
            e0 = of1[4 * i + j];
            e1 = of1[8 + 4 * i + j];
          } else if (jj == 2) {
            e0 = of2[4 * i + j];
            e1 = of2[8 + 4 * i + j];
          } else {
            e0 = of3[4 * i + j];
            e1 = of3[8 + 4 * i + j];
          }
          w[j] = bfloat(e0 * rr);
          w[4 + j] = bfloat(e1 * rr);
        }
        *(device vec<bfloat, 8>*)(o + 32 * jj) = w;
      }
    }
"""


@functools.cache
def _attn_q8_kernel():
    return mx.fast.metal_kernel(
        name="omlx_qwen4_qsa_nax_query_attention_q8",
        input_names=[
            "q",
            "k_w",
            "k_s",
            "k_b",
            "v_w",
            "v_s",
            "v_b",
            "sel",
            "params",
            "scale",
        ],
        output_names=["out"],
        source=_ATTN_Q8_SOURCE,
        header=_ATTN_HEADER,
        ensure_row_contiguous=False,
    )


def sparse_gqa_attention_q8(
    queries: mx.array,
    keys: tuple[mx.array, mx.array, mx.array],
    values: tuple[mx.array, mx.array, mx.array],
    selected_blocks: mx.array,
    *,
    q_offset: int,
    scale: float | None = None,
) -> mx.array:
    """QSA main attention with on-chip affine 8-bit (group_size=64) K/V dequantization.

    ``queries`` [1, H, Lq, 256] (bf16), ``keys``/``values`` are 3-tuples
    ``(w [1, 2, kL, 64] uint32, s [1, 2, kL, 4] bf16, b [1, 2, kL, 4] bf16)``,
    chronological ``selected_blocks`` [1, Lq, 512]. Returns [1, Lq, H, 256].
    """

    k_w, k_s, k_b = keys
    v_w, v_s, v_b = values
    lq = queries.shape[2]
    kvh = k_w.shape[1]
    kl = k_w.shape[2]
    if kvh != 2 or k_w.shape[-1] != 64 or k_s.shape[-1] != 4 or k_b.shape[-1] != 4:
        raise ValueError("sparse_gqa_attention_q8 requires KVH=2, HEAD_DIM=256, group_size=64, bits=8")
    if (
        v_w.shape != k_w.shape
        or v_s.shape != k_s.shape
        or v_b.shape != k_b.shape
        or k_s.shape[:3] != k_w.shape[:3]
        or k_b.shape[:3] != k_w.shape[:3]
    ):
        raise ValueError("sparse_gqa_attention_q8 K/V packed shapes mismatch")
    if (
        queries.dtype != mx.bfloat16
        or k_w.dtype != mx.uint32
        or v_w.dtype != mx.uint32
        or k_s.dtype != mx.bfloat16
        or k_b.dtype != mx.bfloat16
        or v_s.dtype != mx.bfloat16
        or v_b.dtype != mx.bfloat16
    ):
        raise ValueError("sparse_gqa_attention_q8 requires bf16 queries/scales/biases and uint32 packed weights")
    gqa = queries.shape[1] // kvh
    if scale is None:
        scale = HEAD_DIM**-0.5
    sel = selected_blocks.reshape(lq, TOPK)
    if sel.dtype != mx.int32:
        sel = sel.astype(mx.int32)
    sel = mx.contiguous(sel)
    pt, terms = _PV_MODES[PV_MODE]
    params = mx.array([q_offset, kl], dtype=mx.int32)
    (out,) = _attn_q8_kernel()(
        inputs=[
            queries,
            k_w,
            k_s,
            k_b,
            v_w,
            v_s,
            v_b,
            sel,
            params,
            mx.array([scale], dtype=mx.float32),
        ],
        template=[
            ("GQA", gqa),
            ("TOPK", TOPK),
            ("PT", pt),
            ("PV_TERMS", terms),
        ],
        grid=(lq * 64, kvh, 1),
        threadgroup=(64, 1, 1),
        output_shapes=[(1, lq, queries.shape[1], HEAD_DIM)],
        output_dtypes=[queries.dtype],
    )
    return out



_QUANTIZE_NVFP4_QAT_SOURCE = r"""
    const uint gid = thread_position_in_grid.x;
    const uint num_groups = uint(x_shape[0]);
    if (gid >= num_groups) {
        return;
    }
    const device T* src = x + size_t(gid) * 16;
    float g[16];
    float amax = 0.0f;
    bool bad = false;
    UNROLL for (int i = 0; i < 16; ++i) {
        const float v = float(src[i]);
        g[i] = v;
        if (isnan(v) || isinf(v)) {
            bad = true;
        } else {
            amax = max(amax, fabs(v));
        }
    }
    const uchar sb = bad
        ? uchar(0x7Fu)
        : qsa_f32_to_e4m3_pos(clamp(amax * (1.0f / 6.0f), 0.001953125f, 448.0f));
    const float s = float(qsa_e4m3_pos_to_half(sb));
    uint32_t w0 = 0u;
    uint32_t w1 = 0u;
    UNROLL for (int i = 0; i < 16; ++i) {
        const float a = fabs(g[i]);
        const uint code =
            uint(a > 0.25f * s)
            + uint(a >= 0.75f * s)
            + uint(a > 1.25f * s)
            + uint(a >= 1.75f * s)
            + uint(a > 2.5f * s)
            + uint(a >= 3.5f * s)
            + uint(a > 5.0f * s);
        const uint sign = (as_type<uint>(g[i]) >> 31) & 1u;
        const uint nib = code | (sign << 3);
        if (i < 8) {
            w0 |= nib << (4 * i);
        } else {
            w1 |= nib << (4 * (i - 8));
        }
    }
    out_w[size_t(gid) * 2 + 0] = w0;
    out_w[size_t(gid) * 2 + 1] = w1;
    out_s[size_t(gid)] = sb;
"""


@functools.cache
def _quantize_nvfp4_qat_kernel():
    return mx.fast.metal_kernel(
        name="omlx_qwen4_qsa_quantize_nvfp4_qat",
        input_names=["x"],
        output_names=["out_w", "out_s"],
        header=_NVFP4_PLAIN_HEADER,
        source=_QUANTIZE_NVFP4_QAT_SOURCE,
        ensure_row_contiguous=True,
    )


def quantize_nvfp4_qat(x: mx.array) -> tuple[mx.array, mx.array]:
    """Quantize ``x`` [..., D] (D % 16 == 0) to vLLM-exact QAT NVFP4 (gs=16).

    Matches vLLM ``qsa_nvfp4._store_qat_row`` bit for bit: per-16-value E4M3FN
    block scale clamped to ``[2^-9, 448.0]`` (no global scale, no bias) and
    round-to-nearest-even E2M1 nibble packing compatible with
    ``mx.dequantize(..., group_size=16, bits=4, mode="nvfp4")``.
    """

    if x.ndim < 1 or int(x.shape[-1]) % 16 != 0:
        raise ValueError(
            f"quantize_nvfp4_qat requires last dim divisible by 16, got {x.shape}"
        )
    dim = int(x.shape[-1])
    out_w_shape = (*x.shape[:-1], dim // 8)
    out_s_shape = (*x.shape[:-1], dim // 16)
    num_groups = x.size // 16
    if num_groups == 0:
        return (
            mx.zeros(out_w_shape, dtype=mx.uint32),
            mx.zeros(out_s_shape, dtype=mx.uint8),
        )
    if not mx.metal.is_available() or x.dtype not in (
        mx.bfloat16,
        mx.float16,
        mx.float32,
    ):
        return mx.quantize(x, group_size=16, bits=4, mode="nvfp4")
    flat = x.reshape(num_groups, 16)
    tg = min(256, num_groups)
    grid_x = ((num_groups + tg - 1) // tg) * tg
    out_w, out_s = _quantize_nvfp4_qat_kernel()(
        inputs=[flat],
        template=[("T", x.dtype)],
        grid=(grid_x, 1, 1),
        threadgroup=(tg, 1, 1),
        output_shapes=[(num_groups, 2), (num_groups,)],
        output_dtypes=[mx.uint32, mx.uint8],
    )
    return out_w.reshape(out_w_shape), out_s.reshape(out_s_shape)


_ATTN_NVFP4_SOURCE = r"""
    // Grid: (query, KV head); 2 simdgroups: sg = which 128-dim half of D.
    // On-chip QAT NVFP4 (group_size=16, E2M1 + E4M3FN) dequantization of K/V:
    //   w: [1, KVH, kL, 32] uint32 (8 E2M1 nibbles per uint32)
    //   s: [1, KVH, kL, 16] uint8  (16 E4M3FN block scales per 256 dims)
    // Each lane's 8-element fragment load (fcol = 2 * fn in {0, 8, 16, 24})
    // lies entirely inside a single 16-dim NVFP4 group; each simdgroup's 128
    // dims own 8 contiguous scale bytes loaded once per step via vec<uchar, 8>.
    constexpr int D = 256;
    constexpr int TDH = 8;
    constexpr int SB = 8;
    constexpr int PV_K = PV_TERMS == 2 ? 32 : 16;
    threadgroup float xchg[2 * QPG][8 * 32];

    const ushort sgi = simdgroup_index_in_threadgroup;
    const int lq = params[2];
    const int tq_raw = int(threadgroup_position_in_grid.x) * QPG + int(sgi >> 1);
    const int tq = min(tq_raw, lq - 1);
    const int kvh = int(threadgroup_position_in_grid.y);
    const ushort dh = sgi & 1;
    const ushort lane = thread_index_in_simdgroup;
    const short qid = lane >> 2;
    const short fm = (qid & 4) | ((lane >> 1) & 3);
    const short fn = ((qid & 2) | (lane & 1)) * 4;

    const int q_offset = params[0];
    const int kL = params[1];
    const float scale2 = scale[0] * 1.44269504089f;
    const int p = q_offset + tq;
    const int complete = (p + 1) >> 2;
    const int nsel = min(TOPK, complete);
    const int ntail = p + 1 - (complete << 2);
    const int U = nsel + (ntail > 0 ? 1 : 0);
    int nsteps = 0;
    for (int g = 0; g < QPG; ++g) {
      const int pg = q_offset + min(int(threadgroup_position_in_grid.x) * QPG + g, lq - 1);
      const int cg = (pg + 1) >> 2;
      const int ug = min(TOPK, cg) + ((pg + 1 - (cg << 2)) > 0 ? 1 : 0);
      nsteps = max(nsteps, (ug + SB - 1) / SB);
    }
    const bool r1_ok = fm + 8 < GQA;
    const int h0 = kvh * GQA + fm;
    const int h1 = kvh * GQA + (r1_ok ? fm + 8 : fm);

    const int64_t sqh = int64_t(q_strides[1]), sql = int64_t(q_strides[2]);
    const int64_t kw_row_words = int64_t(k_w_strides[2]);
    const int64_t vw_row_words = int64_t(v_w_strides[2]);
    const int64_t sks = int64_t(k_s_strides[2]);
    const int64_t svs = int64_t(v_s_strides[2]);
    const short fcol = 2 * fn;
    const short fword = fcol >> 3;
    const short fg = fcol >> 4;

    const device uint32_t* kw_base = (const device uint32_t*)k_w
        + int64_t(kvh) * int64_t(k_w_strides[1]) + dh * 16 + fword;
    const device uint32_t* vw_base = (const device uint32_t*)v_w
        + int64_t(kvh) * int64_t(v_w_strides[1]) + dh * 16 + fword;
    const device uchar* ks_base = (const device uchar*)k_s
        + int64_t(kvh) * int64_t(k_s_strides[1]) + dh * 8;
    const device uchar* vs_base = (const device uchar*)v_s
        + int64_t(kvh) * int64_t(v_s_strides[1]) + dh * 8;
    const device bfloat* qp0 = (const device bfloat*)q + int64_t(h0) * sqh + int64_t(tq) * sql + dh * 128 + fcol;
    const device bfloat* qp1 = (const device bfloat*)q + int64_t(h1) * sqh + int64_t(tq) * sql + dh * 128 + fcol;
    const device int* blk = sel + size_t(tq) * TOPK;

    constexpr auto qk_desc = mpp::tensor_ops::matmul2d_descriptor(
        16, 32, 32, false, true, true, mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
    mpp::tensor_ops::matmul2d<qk_desc, metal::execution_simdgroup> qk_op;
    constexpr auto pv_desc = mpp::tensor_ops::matmul2d_descriptor(
        16, 32, PV_K, false, false, true, mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
    mpp::tensor_ops::matmul2d<pv_desc, metal::execution_simdgroup> pv_op;
    auto qa_ct = qk_op.template get_left_input_cooperative_tensor<bfloat, bfloat, float>();
    auto kb_ct = qk_op.template get_right_input_cooperative_tensor<bfloat, bfloat, float>();
    using qa_t = metal::remove_addrspace_t<decltype(qa_ct)>;
    using kb_t = metal::remove_addrspace_t<decltype(kb_ct)>;
    auto pa_ct = pv_op.template get_left_input_cooperative_tensor<PT, bfloat, float>();
    auto vb_ct = pv_op.template get_right_input_cooperative_tensor<PT, bfloat, float>();
    using pa_t = metal::remove_addrspace_t<decltype(pa_ct)>;
    using vb_t = metal::remove_addrspace_t<decltype(vb_ct)>;
    auto of0 = pv_op.template get_destination_cooperative_tensor<pa_t, vb_t, float>();
    auto of1 = pv_op.template get_destination_cooperative_tensor<pa_t, vb_t, float>();
    auto of2 = pv_op.template get_destination_cooperative_tensor<pa_t, vb_t, float>();
    auto of3 = pv_op.template get_destination_cooperative_tensor<pa_t, vb_t, float>();
    UNROLL for (short i = 0; i < 16; ++i) {
      of0[i] = 0.0f;
      of1[i] = 0.0f;
      of2[i] = 0.0f;
      of3[i] = 0.0f;
    }
    float max_s[2] = {-FLT_MAX, -FLT_MAX};
    float sum_s[2] = {0.0f, 0.0f};

    auto blk_at = [&](int u) -> int { return u < nsel ? blk[u] : complete; };
    int nrow_b[4];
    int ncol_n[2];
    auto fetch = [&](int u0) {
      UNROLL for (short r = 0; r < 4; ++r) {
        const int u = u0 + ((16 * (r >> 1) + fm + 8 * (r & 1)) >> 2);
        nrow_b[r] = u < U ? blk_at(u) : 0;
      }
      UNROLL for (short f = 0; f < 2; ++f) {
        const int u = u0 + 4 * f + (fn >> 2);
        ncol_n[f] = u < nsel ? 4 : (u < U ? ntail : 0);
      }
    };
    fetch(0);

    for (int step = 0; step < nsteps; ++step) {
      int64_t krow[4];
      UNROLL for (short r = 0; r < 4; ++r) {
        krow[r] = int64_t(min(nrow_b[r] * 4 + (fm & 3), kL - 1));
      }
      int nvis[2];
      UNROLL for (short f = 0; f < 2; ++f) {
        nvis[f] = ncol_n[f];
      }
      if (step + 1 < nsteps) {
        fetch((step + 1) * SB);
      }

      // S = Q K^T over this half of D with on-chip NVFP4 dequantization.
      auto s_ct = qk_op.template get_destination_cooperative_tensor<qa_t, kb_t, float>();
      UNROLL for (short i = 0; i < 16; ++i) {
        s_ct[i] = 0.0f;
      }
      UNROLL for (short jj = 0; jj < TDH / 2; ++jj) {
        const short lg = 2 * jj + fg;
        const float ks0 = qsa_e4m3_scale_14(ks_base[krow[0] * sks + lg]);
        const float ks1 = qsa_e4m3_scale_14(ks_base[krow[1] * sks + lg]);
        const float ks2 = qsa_e4m3_scale_14(ks_base[krow[2] * sks + lg]);
        const float ks3 = qsa_e4m3_scale_14(ks_base[krow[3] * sks + lg]);
        const vec<bfloat, 8> qa = *(const device vec<bfloat, 8>*)(qp0 + 32 * jj);
        const vec<bfloat, 8> qb = r1_ok ? *(const device vec<bfloat, 8>*)(qp1 + 32 * jj) : vec<bfloat, 8>(0);
        const uint32_t p0 = kw_base[krow[0] * kw_row_words + 4 * jj];
        const uint32_t p1 = kw_base[krow[1] * kw_row_words + 4 * jj];
        const uint32_t p2 = kw_base[krow[2] * kw_row_words + 4 * jj];
        const uint32_t p3 = kw_base[krow[3] * kw_row_words + 4 * jj];
        UNROLL for (short j = 0; j < 4; ++j) {
          qa_ct[j] = qa[j];
          qa_ct[4 + j] = qb[j];
          qa_ct[8 + j] = qa[4 + j];
          qa_ct[12 + j] = qb[4 + j];
          const uint sh_lo = uint(4 * j);
          const uint sh_hi = uint(16 + 4 * j);
          kb_ct[j] = qsa_nvfp4_unpack_bf16(p0 >> sh_lo, ks0);
          kb_ct[4 + j] = qsa_nvfp4_unpack_bf16(p1 >> sh_lo, ks1);
          kb_ct[8 + j] = qsa_nvfp4_unpack_bf16(p2 >> sh_lo, ks2);
          kb_ct[12 + j] = qsa_nvfp4_unpack_bf16(p3 >> sh_lo, ks3);
          kb_ct[16 + j] = qsa_nvfp4_unpack_bf16(p0 >> sh_hi, ks0);
          kb_ct[20 + j] = qsa_nvfp4_unpack_bf16(p1 >> sh_hi, ks1);
          kb_ct[24 + j] = qsa_nvfp4_unpack_bf16(p2 >> sh_hi, ks2);
          kb_ct[28 + j] = qsa_nvfp4_unpack_bf16(p3 >> sh_hi, ks3);
        }
        qk_op.run(qa_ct, kb_ct, s_ct);
      }
      vec<float, 8> s[2];
      UNROLL for (short i = 0; i < 8; ++i) {
        s[0][i] = s_ct[i];
        s[1][i] = s_ct[8 + i];
      }

      UNROLL for (short f = 0; f < 2; ++f) {
        threadgroup float* mine = xchg[sgi];
        const threadgroup float* peer = xchg[sgi ^ 1];
        UNROLL for (short i = 0; i < 8; ++i) {
          mine[lane * 8 + i] = s[f][i];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        UNROLL for (short i = 0; i < 8; ++i) {
          s[f][i] += peer[lane * 8 + i];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
      }

      UNROLL for (short f = 0; f < 2; ++f) {
        UNROLL for (short j = 0; j < 4; ++j) {
          const bool ok = j < nvis[f];
          s[f][j] = ok ? s[f][j] * scale2 : -INFINITY;
          s[f][4 + j] = ok ? s[f][4 + j] * scale2 : -INFINITY;
        }
      }
      float factor[2];
      UNROLL for (short i = 0; i < 2; ++i) {
        float m = -INFINITY;
        UNROLL for (short f = 0; f < 2; ++f) {
          m = max(m, max(max(s[f][4 * i], s[f][4 * i + 1]), max(s[f][4 * i + 2], s[f][4 * i + 3])));
        }
        m = max(m, simd_shuffle_xor(m, ushort(1)));
        m = max(m, simd_shuffle_xor(m, ushort(8)));
        const float new_max = max(max_s[i], m);
        float rs = 0.0f;
        UNROLL for (short f = 0; f < 2; ++f) {
          UNROLL for (short j = 0; j < 4; ++j) {
            s[f][4 * i + j] = fast::exp2(s[f][4 * i + j] - new_max);
            rs += s[f][4 * i + j];
          }
        }
        rs += simd_shuffle_xor(rs, ushort(1));
        rs += simd_shuffle_xor(rs, ushort(8));
        factor[i] = fast::exp2(max_s[i] - new_max);
        max_s[i] = new_max;
        sum_s[i] = sum_s[i] * factor[i] + rs;
      }
      if (simd_any(factor[0] != 1.0f || factor[1] != 1.0f)) {
        UNROLL for (short h = 0; h < 2; ++h) {
          UNROLL for (short j = 0; j < 4; ++j) {
            of0[8 * h + j] *= factor[0];
            of0[8 * h + 4 + j] *= factor[1];
            of1[8 * h + j] *= factor[0];
            of1[8 * h + 4 + j] *= factor[1];
            of2[8 * h + j] *= factor[0];
            of2[8 * h + 4 + j] *= factor[1];
            of3[8 * h + j] *= factor[0];
            of3[8 * h + 4 + j] *= factor[1];
          }
        }
      }
      UNROLL for (short f = 0; f < 2; ++f) {
        vec<PT, 8> pc[PV_TERMS];
        {
          vec<float, 8> rest = s[f];
          UNROLL for (short tt = 0; tt < PV_TERMS; ++tt) {
            UNROLL for (short i = 0; i < 8; ++i) {
              const PT piece = PT(rest[i]);
              pc[tt][i] = piece;
              rest[i] -= float(piece);
            }
          }
        }
        UNROLL for (short id = 0; id < TDH; id += 2) {
          const short lg = id + fg;
          const float vs0 = qsa_e4m3_scale_14(vs_base[krow[2 * f] * svs + lg]);
          const float vs1 = qsa_e4m3_scale_14(vs_base[krow[2 * f + 1] * svs + lg]);
          const uint32_t pa_v = vw_base[krow[2 * f] * vw_row_words + 2 * id];
          const uint32_t pb_v = vw_base[krow[2 * f + 1] * vw_row_words + 2 * id];
          UNROLL for (short j = 0; j < 4; ++j) {
            const uint sh_lo = uint(4 * j);
            const uint sh_hi = uint(16 + 4 * j);
            const bfloat ra_lo = qsa_nvfp4_unpack_bf16(pa_v >> sh_lo, vs0);
            const bfloat rb_lo = qsa_nvfp4_unpack_bf16(pb_v >> sh_lo, vs1);
            const bfloat ra_hi = qsa_nvfp4_unpack_bf16(pa_v >> sh_hi, vs0);
            const bfloat rb_hi = qsa_nvfp4_unpack_bf16(pb_v >> sh_hi, vs1);
            vb_ct[j] = ra_lo;
            vb_ct[4 + j] = rb_lo;
            vb_ct[8 + j] = ra_hi;
            vb_ct[12 + j] = rb_hi;
            if (PV_K == 32) {
              vb_ct[16 + j] = ra_lo;
              vb_ct[20 + j] = rb_lo;
              vb_ct[24 + j] = ra_hi;
              vb_ct[28 + j] = rb_hi;
            }
          }
          UNROLL for (short tt = 0; tt < PV_TERMS; tt += PV_K / 16) {
            UNROLL for (short i = 0; i < 8; ++i) {
              pa_ct[i] = pc[tt][i];
              if (PV_K == 32) {
                pa_ct[8 + i] = pc[tt + 1][i];
              }
            }
            if (id == 0) {
              pv_op.run(pa_ct, vb_ct, of0);
            } else if (id == 2) {
              pv_op.run(pa_ct, vb_ct, of1);
            } else if (id == 4) {
              pv_op.run(pa_ct, vb_ct, of2);
            } else {
              pv_op.run(pa_ct, vb_ct, of3);
            }
          }
        }
      }
    }

    if (tq_raw >= lq) {
      return;
    }

    UNROLL for (short i = 0; i < 2; ++i) {
      if (i == 1 && !r1_ok) {
        continue;
      }
      const float rr = 1.0f / sum_s[i];
      device bfloat* o = (device bfloat*)out + (size_t(tq) * (2 * GQA) + (i == 0 ? h0 : h1)) * D + dh * 128 + fcol;
      UNROLL for (short jj = 0; jj < TDH / 2; ++jj) {
        vec<bfloat, 8> w;
        UNROLL for (short j = 0; j < 4; ++j) {
          float e0, e1;
          if (jj == 0) {
            e0 = of0[4 * i + j];
            e1 = of0[8 + 4 * i + j];
          } else if (jj == 1) {
            e0 = of1[4 * i + j];
            e1 = of1[8 + 4 * i + j];
          } else if (jj == 2) {
            e0 = of2[4 * i + j];
            e1 = of2[8 + 4 * i + j];
          } else {
            e0 = of3[4 * i + j];
            e1 = of3[8 + 4 * i + j];
          }
          w[j] = bfloat(e0 * rr);
          w[4 + j] = bfloat(e1 * rr);
        }
        *(device vec<bfloat, 8>*)(o + 32 * jj) = w;
      }
    }
"""


@functools.cache
def _attn_nvfp4_kernel():
    return mx.fast.metal_kernel(
        name="omlx_qwen4_qsa_nax_query_attention_nvfp4",
        input_names=[
            "q",
            "k_w",
            "k_s",
            "v_w",
            "v_s",
            "sel",
            "params",
            "scale",
        ],
        output_names=["out"],
        source=_ATTN_NVFP4_SOURCE,
        header=_ATTN_HEADER,
        ensure_row_contiguous=False,
    )


def sparse_gqa_attention_nvfp4(
    queries: mx.array,
    keys: tuple[mx.array, mx.array],
    values: tuple[mx.array, mx.array],
    selected_blocks: mx.array,
    *,
    q_offset: int,
    scale: float | None = None,
) -> mx.array:
    """QSA main attention with on-chip QAT NVFP4 (group_size=16) K/V dequantization.

    ``queries`` [1, H, Lq, 256] (bf16), ``keys``/``values`` are 2-tuples
    ``(w [1, 2, kL, 32] uint32, s [1, 2, kL, 16] uint8)``, chronological
    ``selected_blocks`` [1, Lq, 512]. Returns [1, Lq, H, 256].
    """

    k_w, k_s = keys
    v_w, v_s = values
    lq = queries.shape[2]
    kvh = k_w.shape[1]
    kl = k_w.shape[2]
    if kvh != 2 or k_w.shape[-1] != 32 or k_s.shape[-1] != 16:
        raise ValueError(
            "sparse_gqa_attention_nvfp4 requires KVH=2, HEAD_DIM=256, group_size=16, bits=4"
        )
    if (
        v_w.shape != k_w.shape
        or v_s.shape != k_s.shape
        or k_s.shape[:3] != k_w.shape[:3]
    ):
        raise ValueError("sparse_gqa_attention_nvfp4 K/V packed shapes mismatch")
    if (
        queries.dtype != mx.bfloat16
        or k_w.dtype != mx.uint32
        or v_w.dtype != mx.uint32
        or k_s.dtype != mx.uint8
        or v_s.dtype != mx.uint8
    ):
        raise ValueError(
            "sparse_gqa_attention_nvfp4 requires bf16 queries, uint32 weights, and uint8 scales"
        )
    gqa = queries.shape[1] // kvh
    if scale is None:
        scale = HEAD_DIM**-0.5
    sel = selected_blocks.reshape(lq, TOPK)
    if sel.dtype != mx.int32:
        sel = sel.astype(mx.int32)
    sel = mx.contiguous(sel)
    pt, terms = _PV_MODES[PV_MODE]
    qpg = _effective_nvfp4_queries_per_group(lq)
    params = mx.array([q_offset, kl, lq], dtype=mx.int32)
    (out,) = _attn_nvfp4_kernel()(
        inputs=[
            queries,
            k_w,
            k_s,
            v_w,
            v_s,
            sel,
            params,
            mx.array([scale], dtype=mx.float32),
        ],
        template=[
            ("GQA", gqa),
            ("TOPK", TOPK),
            ("PT", pt),
            ("PV_TERMS", terms),
            ("QPG", qpg),
        ],
        grid=(((lq + qpg - 1) // qpg) * (qpg * 64), kvh, 1),
        threadgroup=(qpg * 64, 1, 1),
        output_shapes=[(1, lq, queries.shape[1], HEAD_DIM)],
        output_dtypes=[queries.dtype],
    )
    return out


_DECODE_NVFP4_PASS1_SOURCE = r"""
    // Fused split-K decode over gathered NVFP4 K/V rows (no BF16 gather buffer).
    // Threadgroup: (32, GQA, 1); Grid: (KVH * 32, GQA, BLOCKS).
    // Lane simd_lid owns elements [8 * simd_lid .. +7], matching 1 uint32 word
    // and 1 E4M3FN scale byte (simd_lid >> 1).
    constexpr int D = 256;
    const int kv_head_idx = int(threadgroup_position_in_grid.x);
    const int local_h = int(thread_position_in_threadgroup.y);
    const int block_idx = int(threadgroup_position_in_grid.z);
    const int q_head_idx = GQA * kv_head_idx + local_h;
    const uint simd_lid = thread_position_in_threadgroup.x;
    const int M = int(sel_shape[1]);

    const int64_t kw_row_words = int64_t(k_w_strides[2]);
    const int64_t vw_row_words = int64_t(v_w_strides[2]);
    const int64_t sks = int64_t(k_s_strides[2]);
    const int64_t svs = int64_t(v_s_strides[2]);

    const device uint32_t* kw_base = (const device uint32_t*)k_w
        + int64_t(kv_head_idx) * int64_t(k_w_strides[1]) + simd_lid;
    const device uint32_t* vw_base = (const device uint32_t*)v_w
        + int64_t(kv_head_idx) * int64_t(v_w_strides[1]) + simd_lid;
    const device uchar* ks_base = (const device uchar*)k_s
        + int64_t(kv_head_idx) * int64_t(k_s_strides[1]) + (simd_lid >> 1);
    const device uchar* vs_base = (const device uchar*)v_s
        + int64_t(kv_head_idx) * int64_t(v_s_strides[1]) + (simd_lid >> 1);

    const float sc = scale[0];
    const int64_t q_base = int64_t(q_head_idx) * int64_t(q_strides[1]) + int64_t(simd_lid) * 8;
    float qv[8];
    float ov[8];
    UNROLL for (int i = 0; i < 8; ++i) {
        qv[i] = sc * float(q[q_base + i]);
        ov[i] = 0.0f;
    }

    float max_score = -FLT_MAX;
    float sum_exp = 0.0f;
    for (int step = block_idx; step < M; step += BLOCKS) {
        const int64_t row = int64_t(sel[step]);
        const uint32_t kp = kw_base[row * kw_row_words];
        const float ks = qsa_e4m3_scale_14(ks_base[row * sks]);
        float dot = 0.0f;
        UNROLL for (int i = 0; i < 8; ++i) {
            dot += qv[i] * qsa_nvfp4_mag_raw(kp >> (4 * i));
        }
        float score = simd_sum(dot * ks);

        const float new_max = max(max_score, score);
        const float factor = (max_score > -1e37f) ? fast::exp(max_score - new_max) : 0.0f;
        const float exp_score = fast::exp(score - new_max);
        max_score = new_max;
        sum_exp = sum_exp * factor + exp_score;

        const uint32_t vp = vw_base[row * vw_row_words];
        const float wv = exp_score * qsa_e4m3_scale_14(vs_base[row * svs]);
        UNROLL for (int i = 0; i < 8; ++i) {
            ov[i] = ov[i] * factor + wv * qsa_nvfp4_mag_raw(vp >> (4 * i));
        }
    }

    if (simd_lid == 0) {
        sums[q_head_idx * BLOCKS + block_idx] = sum_exp;
        maxs[q_head_idx * BLOCKS + block_idx] = max_score;
    }
    const size_t p_off = (size_t(q_head_idx) * BLOCKS + size_t(block_idx)) * D + size_t(simd_lid) * 8;
    UNROLL for (int i = 0; i < 8; ++i) {
        partials[p_off + i] = ov[i];
    }
"""

_DECODE_NVFP4_PASS2_SOURCE = r"""
    constexpr int BN = 32;
    constexpr int BD = 32;
    constexpr int D = 256;
    constexpr int ELEM = D / BD;

    thread float o[ELEM] = {0.0f};
    threadgroup float outputs[BN * BD];

    const uint simd_gid = simdgroup_index_in_threadgroup;
    const uint simd_lid = thread_index_in_simdgroup;
    const int q_head = int(threadgroup_position_in_grid.x);

    const device float* pp = partials + (size_t(q_head) * BLOCKS + size_t(simd_gid)) * D
        + size_t(simd_lid) * ELEM;
    const device float* sp = sums + size_t(q_head) * BLOCKS;
    const device float* mp = maxs + size_t(q_head) * BLOCKS;

    float max_score = -FLT_MAX;
    for (int b = 0; b < BLOCKS / BN; ++b) {
        max_score = max(max_score, mp[simd_lid + BN * b]);
    }
    max_score = simd_max(max_score);

    float sum_exp = 0.0f;
    for (int b = 0; b < BLOCKS / BN; ++b) {
        const float m = mp[simd_lid + BN * b];
        const float factor = (m > -1e37f) ? fast::exp(m - max_score) : 0.0f;
        sum_exp += factor * sp[simd_lid + BN * b];
    }
    sum_exp = simd_sum(sum_exp);

    for (int b = 0; b < BLOCKS / BN; ++b) {
        const float m = mp[simd_gid + BN * b];
        const float factor = (m > -1e37f) ? fast::exp(m - max_score) : 0.0f;
        const device float* pb = pp + size_t(b * BN) * D;
        UNROLL for (int i = 0; i < ELEM; ++i) {
            o[i] += factor * pb[i];
        }
    }

    const float inv_sum = (sum_exp > 0.0f) ? (1.0f / sum_exp) : 0.0f;
    UNROLL for (int i = 0; i < ELEM; ++i) {
        outputs[simd_lid * BD + simd_gid] = o[i];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        o[i] = simd_sum(outputs[simd_gid * BD + simd_lid]) * inv_sum;
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (simd_lid == 0) {
        device T* dst = out + size_t(q_head) * D + size_t(simd_gid) * ELEM;
        UNROLL for (int i = 0; i < ELEM; ++i) {
            dst[i] = static_cast<T>(o[i]);
        }
    }
"""


@functools.cache
def _decode_nvfp4_kernels():
    p1 = mx.fast.metal_kernel(
        name="omlx_qwen4_qsa_decode_nvfp4_pass1",
        input_names=["q", "k_w", "k_s", "v_w", "v_s", "sel", "scale"],
        output_names=["partials", "sums", "maxs"],
        header=_NVFP4_PLAIN_HEADER,
        source=_DECODE_NVFP4_PASS1_SOURCE,
        ensure_row_contiguous=False,
    )
    p2 = mx.fast.metal_kernel(
        name="omlx_qwen4_qsa_decode_nvfp4_pass2",
        input_names=["partials", "sums", "maxs"],
        output_names=["out"],
        header=_NVFP4_PLAIN_HEADER,
        source=_DECODE_NVFP4_PASS2_SOURCE,
        ensure_row_contiguous=True,
    )
    return p1, p2


def sparse_gqa_decode_nvfp4(
    queries: mx.array,
    keys: tuple[mx.array, mx.array],
    values: tuple[mx.array, mx.array],
    selected_tokens: mx.array,
    *,
    scale: float | None = None,
    blocks: int = 64,
) -> mx.array:
    """Fused 2-pass split-K decode SDPA directly over packed NVFP4 K/V.

    ``queries`` [1, H, 1, 256] (bf16/fp16), ``keys``/``values`` are 2-tuples
    ``(w [1, KVH, kL, 32] uint32, s [1, KVH, kL, 16] uint8)``,
    ``selected_tokens`` [1, M] int32. Returns [1, H, 1, 256].
    """

    k_w, k_s = keys
    v_w, v_s = values
    h = int(queries.shape[1])
    kvh = int(k_w.shape[1])
    gqa = h // kvh
    if scale is None:
        scale = HEAD_DIM**-0.5
    sel = mx.contiguous(selected_tokens.astype(mx.int32).reshape(1, -1))
    p1, p2 = _decode_nvfp4_kernels()
    partials, sums, maxs = p1(
        inputs=[
            mx.contiguous(queries),
            k_w,
            k_s,
            v_w,
            v_s,
            sel,
            mx.array([scale], dtype=mx.float32),
        ],
        template=[("GQA", gqa), ("BLOCKS", blocks)],
        grid=(kvh * 32, gqa, blocks),
        threadgroup=(32, gqa, 1),
        output_shapes=[(h, blocks, HEAD_DIM), (h, blocks), (h, blocks)],
        output_dtypes=[mx.float32, mx.float32, mx.float32],
    )
    (out,) = p2(
        inputs=[partials, sums, maxs],
        template=[("T", queries.dtype), ("BLOCKS", blocks)],
        grid=(h * 32, 32, 1),
        threadgroup=(32, 32, 1),
        output_shapes=[(1, h, 1, HEAD_DIM)],
        output_dtypes=[queries.dtype],
    )
    return out
