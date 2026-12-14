# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 nesso-mlx contributors

"""Portable MSL 3.1 custom Metal shaders for ``Nesso`` Pairformer ops (Phase 2).

All kernels use portable Metal Shading Language 3.1 (compatible with Apple Silicon
M1–M5), ``fp32`` internal accumulators (``simdgroup_float8x8`` for MMA),
``< 32 KB`` threadgroup memory, ``ensure_row_contiguous=True``, and automatic
graceful fallback to the pure-MLX reference path (``use_kernels=False``) on
non-Metal devices or shader compile/dispatch failure.

Implemented kernels (gated on M6.1 profiler evidence):
1. **Kernel 1 (Primary):** Simdgroup-MMA Flash Triangle Attention
   (``tri_attn_start`` / ``tri_attn_end``, ``D=32``, ``B_r=B_c=32``, ~13.6 KB TGM).
2. **Kernel 2 (Profiler-gated — 26–30% non-matmul TriMul overhead):**
   Channel-major Triangle Multiplication fused prologue (``p_in``/``g_in`` gating +
   mask + tiled 2D transpose into ``[B, C, N, N]``) and fused epilogue (tiled
   transpose ``[B, C, N, N] -> [B, N, N, C]`` + ``fp32`` LayerNorm + output cast),
   keeping both ``[C, N, N]`` contraction and ``p_out`` Linear on MLX STEEL.
3. **Kernel 3 (Profiler-gated — 12–16% PairTransition share):**
   Merged ``[C, 8C]`` STEEL GEMM + fused ``silu(a) * b`` SwiGLU Metal kernel.
4. **Kernel 4 (Profiler-gated — 4–5% LayerNorm share):**
   Zero-barrier SIMD-shuffle narrow-row ``FP32LayerNorm`` (``C=128``) with fused
   ``fp32 -> compute_dtype`` output cast.
"""

from __future__ import annotations

import warnings
import weakref
from typing import Any

import mlx.core as mx

from nesso_mlx.runtime import is_metal_backend

# Mega-chunk threshold along pair row axis for huge N (> 512) to bound peak memory on 16 GB Macs.
_FLASH_TRI_ATTN_MEGA_CHUNK_THRESHOLD = 512
_FLASH_TRI_ATTN_MEGA_CHUNK_ROWS = 256
_TRANSITION_KERNEL_CHUNK_THRESHOLD = 512
_TRANSITION_KERNEL_CHUNK_ROWS = 128

_COMMON_MSL_HEADER = """\
#include <metal_stdlib>
#include <metal_simdgroup_matrix>
using namespace metal;
"""

# ---------------------------------------------------------------------------
# Kernel 1: Portable MSL 3.1 Simdgroup-MMA Flash Triangle Attention (D=32)
# TGM = K_smem (4,608 B) + V_smem (4,608 B) + S_smem (4,608 B) + mask (128 B)
#     = 13,952 bytes (< 14 KB << 32 KB Apple7/8 occupancy ceiling).
# ---------------------------------------------------------------------------
_FLASH_TRI_ATTN_SOURCE = """\
constexpr uint D = 32;
constexpr uint BR = 32;
constexpr uint BC = 32;
constexpr uint LD = 36;
constexpr uint HD = HEADS * D;
constexpr uint QKVG_STRIDE = (HAS_GATE ? 4u : 3u) * HD;
constexpr float SCALE = 0.17677669529663687f;

const uint sg = simdgroup_index_in_threadgroup;
const uint lane = thread_index_in_simdgroup;
const uint q_tile = threadgroup_position_in_grid.x;
const uint i_row = threadgroup_position_in_grid.y;
const uint bh = threadgroup_position_in_grid.z;

const uint I_dim = uint(qkvg_shape[1]);
const uint N = uint(qkvg_shape[2]);
const uint b = bh / HEADS;
const uint h = bh % HEADS;
const uint j0 = q_tile * BR;

if (i_row >= I_dim || j0 >= N) {
    return;
}

threadgroup float K_smem[BC * LD];
threadgroup float V_smem[BC * LD];
threadgroup float S_smem[BR * LD];
threadgroup float mask_smem[BC];

const ulong bi_base = (ulong(b) * ulong(I_dim) + ulong(i_row)) * ulong(N);
const ulong qkvg_row_base = bi_base * ulong(QKVG_STRIDE) + ulong(h * D);
const ulong bias_bh_base = (ulong(b) * ulong(HEADS) + ulong(h)) * ulong(N) * ulong(N);
const float inf_val = inf_buf[0];

// 1. Load Q[j0..j0+31, 0..31] * SCALE into K_smem, then into persistent q_reg[0..3]
for (uint r = 0; r < 8; ++r) {
    uint local_r = sg * 8 + r;
    uint q_idx = j0 + local_r;
    float q_val = 0.0f;
    if (q_idx < N) {
        q_val = float(qkvg[qkvg_row_base + ulong(q_idx) * ulong(QKVG_STRIDE) + ulong(lane)]) * SCALE;
    }
    K_smem[local_r * LD + lane] = q_val;
}
threadgroup_barrier(mem_flags::mem_threadgroup);

simdgroup_float8x8 q_reg[4];
for (uint kd = 0; kd < 4; ++kd) {
    simdgroup_load(q_reg[kd], &K_smem[(sg * 8) * LD + kd * 8], LD, ulong2(0, 0), false);
}
threadgroup_barrier(mem_flags::mem_threadgroup);

// 2. Initialize fp32 accumulators & online softmax running statistics
simdgroup_float8x8 o_reg[4];
for (uint cd = 0; cd < 4; ++cd) {
    o_reg[cd] = simdgroup_float8x8(0.0f);
}
float m_row[8];
float l_row[8];
for (uint r = 0; r < 8; ++r) {
    m_row[r] = -INFINITY;
    l_row[r] = 0.0f;
}

threadgroup float* sg_s_smem = &S_smem[(sg * 8) * LD];
const uint sg_q_base = j0 + sg * 8;

// 3. Stream K/V tiles along key axis k = 0..N-1
for (uint k0 = 0; k0 < N; k0 += BC) {
    for (uint r = 0; r < 8; ++r) {
        uint local_r = sg * 8 + r;
        uint k_idx = k0 + local_r;
        float k_val = 0.0f;
        float v_val = 0.0f;
        if (k_idx < N) {
            ulong kv_off = qkvg_row_base + ulong(k_idx) * ulong(QKVG_STRIDE) + ulong(lane);
            k_val = float(qkvg[kv_off + ulong(HD)]);
            v_val = float(qkvg[kv_off + ulong(2u * HD)]);
        }
        K_smem[local_r * LD + lane] = k_val;
        V_smem[local_r * LD + lane] = v_val;
    }
    if (sg == 0) {
        uint k_idx = k0 + lane;
        mask_smem[lane] = (k_idx < N) ? mask[bi_base + ulong(k_idx)] : -1.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Issue tri_bias loads for this K/V tile before Q @ K^T so L2/DRAM latency
    // overlaps with the 16 simdgroup_float8x8 MMA instructions below.
    float bias_reg[8];
    const uint k_col = k0 + lane;
    if (k_col < N) {
        for (uint r = 0; r < 8; ++r) {
            uint q_idx = sg_q_base + r;
            bias_reg[r] = (q_idx < N)
                ? float(tri_bias[bias_bh_base + ulong(q_idx) * ulong(N) + ulong(k_col)])
                : 0.0f;
        }
    } else {
        for (uint r = 0; r < 8; ++r) {
            bias_reg[r] = 0.0f;
        }
    }

    // 3a. S = (Q * SCALE) @ K^T (8 x 32 per simdgroup) via simdgroup_float8x8 MMA
    for (uint ck = 0; ck < 4; ++ck) {
        simdgroup_float8x8 s_acc = simdgroup_float8x8(0.0f);
        for (uint kd = 0; kd < 4; ++kd) {
            simdgroup_float8x8 k_tile;
            simdgroup_load(k_tile, &K_smem[(ck * 8) * LD + kd * 8], LD, ulong2(0, 0), true);
            simdgroup_multiply_accumulate(s_acc, q_reg[kd], k_tile, s_acc);
        }
        simdgroup_store(s_acc, &sg_s_smem[ck * 8], LD);
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);

    // 3b. Fused key mask + tri_bias + online softmax (lane = key col 0..31)
    float m_val = mask_smem[lane];
    float alpha_row[8];
    bool any_rescale = false;
    for (uint r = 0; r < 8; ++r) {
        uint q_idx = sg_q_base + r;
        float p = 0.0f;
        float alpha = 1.0f;
        if (q_idx < N) {
            float s = -INFINITY;
            if (m_val >= 0.0f) {
                float dot = sg_s_smem[r * LD + lane];
                float bias = bias_reg[r];
                if (IS_FP16) {
                    s = (m_val < 0.5f) ? -60000.0f : (dot + bias);
                } else {
                    s = (dot + (m_val - 1.0f) * inf_val) + bias;
                }
            }
            float tile_max = simd_max(s);
            if (tile_max > -INFINITY) {
                float m_old = m_row[r];
                float m_new = metal::max(m_old, tile_max);
                alpha = (m_old > -INFINITY) ? metal::exp(m_old - m_new) : 0.0f;
                p = (s > -INFINITY) ? metal::exp(s - m_new) : 0.0f;
                float tile_sum = simd_sum(p);
                l_row[r] = l_row[r] * alpha + tile_sum;
                m_row[r] = m_new;
                if (m_old > -INFINITY && alpha != 1.0f) {
                    any_rescale = true;
                }
            }
        }
        alpha_row[r] = alpha;
        sg_s_smem[r * LD + lane] = p;
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);

    // 3c. Load P[0..3] into registers so sg_s_smem can rescale O in-place if needed
    simdgroup_float8x8 p_tile[4];
    for (uint kc = 0; kc < 4; ++kc) {
        simdgroup_load(p_tile[kc], &sg_s_smem[kc * 8], LD, ulong2(0, 0), false);
    }

    if (any_rescale) {
        simdgroup_barrier(mem_flags::mem_threadgroup);
        for (uint cd = 0; cd < 4; ++cd) {
            simdgroup_store(o_reg[cd], &sg_s_smem[cd * 8], LD);
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        for (uint r = 0; r < 8; ++r) {
            sg_s_smem[r * LD + lane] *= alpha_row[r];
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        for (uint cd = 0; cd < 4; ++cd) {
            simdgroup_load(o_reg[cd], &sg_s_smem[cd * 8], LD, ulong2(0, 0), false);
        }
    }

    // 3d. O += P @ V via simdgroup_float8x8 MMA
    for (uint kc = 0; kc < 4; ++kc) {
        for (uint cd = 0; cd < 4; ++cd) {
            simdgroup_float8x8 v_tile;
            simdgroup_load(v_tile, &V_smem[(kc * 8) * LD + cd * 8], LD, ulong2(0, 0), false);
            simdgroup_multiply_accumulate(o_reg[cd], p_tile[kc], v_tile, o_reg[cd]);
        }
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);
}

// 4. Normalize (with all-masked-row NaN guard), apply sigmoid(G), write output
for (uint cd = 0; cd < 4; ++cd) {
    simdgroup_store(o_reg[cd], &sg_s_smem[cd * 8], LD);
}
simdgroup_barrier(mem_flags::mem_threadgroup);

const ulong out_row_base = bi_base * ulong(HD) + ulong(h * D);
for (uint r = 0; r < 8; ++r) {
    uint q_idx = sg_q_base + r;
    if (q_idx < N) {
        float inv_l = (l_row[r] > 0.0f) ? (1.0f / l_row[r]) : 0.0f;
        float val = sg_s_smem[r * LD + lane] * inv_l;
        if (HAS_GATE) {
            float g = float(qkvg[qkvg_row_base + ulong(q_idx) * ulong(QKVG_STRIDE) + ulong(3u * HD) + ulong(lane)]);
            float sig;
            if (g >= 0.0f) {
                sig = 1.0f / (1.0f + metal::exp(-g));
            } else {
                float eg = metal::exp(g);
                sig = eg / (1.0f + eg);
            }
            val *= sig;
        }
        out[out_row_base + ulong(q_idx) * ulong(HD) + ulong(lane)] = static_cast<T>(val);
    }
}
"""

# ---------------------------------------------------------------------------
# Kernel 1b: Portable MSL 3.1 Mixed half8x8 -> float8x8 Flash Triangle Attention
# Specialized for fp16 (M1–M5 portable): half K/V/P TGM + simdgroup_half8x8
# inputs with strict fp32 simdgroup_float8x8 accumulators & online softmax.
# TGM = K(2,560 B) + V(2,560 B) + P(2,560 B) + S(4,608 B) + mask(128 B)
#     = 12,416 bytes (< 12.2 KB << 32 KB Apple7/8 occupancy ceiling).
# ---------------------------------------------------------------------------
_FLASH_TRI_ATTN_FP16_SOURCE = """\
constexpr uint D = 32;
constexpr uint BR = 32;
constexpr uint BC = 32;
constexpr uint LD_H = 40;
constexpr uint LD_F = 36;
constexpr uint HD = HEADS * D;
constexpr uint QKVG_STRIDE = (HAS_GATE ? 4u : 3u) * HD;
constexpr float SCALE = 0.17677669529663687f;

const uint sg = simdgroup_index_in_threadgroup;
const uint lane = thread_index_in_simdgroup;
const uint q_tile = threadgroup_position_in_grid.x;
const uint i_row = threadgroup_position_in_grid.y;
const uint bh = threadgroup_position_in_grid.z;

const uint I_dim = uint(qkvg_shape[1]);
const uint N = uint(qkvg_shape[2]);
const uint b = bh / HEADS;
const uint h = bh % HEADS;
const uint j0 = q_tile * BR;

if (i_row >= I_dim || j0 >= N) {
    return;
}

threadgroup half K_smem[BC * LD_H];
threadgroup half V_smem[BC * LD_H];
threadgroup half P_smem[BR * LD_H];
threadgroup float S_smem[BR * LD_F];
threadgroup float mask_smem[BC];

const ulong bi_base = (ulong(b) * ulong(I_dim) + ulong(i_row)) * ulong(N);
const ulong qkvg_row_base = bi_base * ulong(QKVG_STRIDE) + ulong(h * D);
const ulong bias_bh_base = (ulong(b) * ulong(HEADS) + ulong(h)) * ulong(N) * ulong(N);

// 1. Load Q[j0..j0+31, 0..31] * SCALE into half K_smem -> persistent simdgroup_half8x8 q_reg
for (uint r = 0; r < 8; ++r) {
    uint local_r = sg * 8 + r;
    uint q_idx = j0 + local_r;
    K_smem[local_r * LD_H + lane] = (q_idx < N)
        ? half(float(qkvg[qkvg_row_base + ulong(q_idx) * ulong(QKVG_STRIDE) + ulong(lane)]) * SCALE)
        : half(0.0h);
}
threadgroup_barrier(mem_flags::mem_threadgroup);

simdgroup_half8x8 q_reg[4];
for (uint kd = 0; kd < 4; ++kd) {
    simdgroup_load(q_reg[kd], &K_smem[(sg * 8) * LD_H + kd * 8], LD_H, ulong2(0, 0), false);
}
threadgroup_barrier(mem_flags::mem_threadgroup);

// 2. Strict fp32 accumulators & online softmax running statistics
simdgroup_float8x8 o_reg[4];
for (uint cd = 0; cd < 4; ++cd) {
    o_reg[cd] = simdgroup_float8x8(0.0f);
}
float m_row[8];
float l_row[8];
for (uint r = 0; r < 8; ++r) {
    m_row[r] = -INFINITY;
    l_row[r] = 0.0f;
}

threadgroup float* sg_s_smem = &S_smem[(sg * 8) * LD_F];
threadgroup half* sg_p_smem = &P_smem[(sg * 8) * LD_H];
const uint sg_q_base = j0 + sg * 8;

// 3. Stream K/V tiles along key axis k = 0..N-1
for (uint k0 = 0; k0 < N; k0 += BC) {
    for (uint r = 0; r < 8; ++r) {
        uint local_r = sg * 8 + r;
        uint k_idx = k0 + local_r;
        half k_val = 0.0h;
        half v_val = 0.0h;
        if (k_idx < N) {
            ulong kv_off = qkvg_row_base + ulong(k_idx) * ulong(QKVG_STRIDE) + ulong(lane);
            k_val = qkvg[kv_off + ulong(HD)];
            v_val = qkvg[kv_off + ulong(2u * HD)];
        }
        K_smem[local_r * LD_H + lane] = k_val;
        V_smem[local_r * LD_H + lane] = v_val;
    }
    if (sg == 0) {
        uint k_idx = k0 + lane;
        mask_smem[lane] = (k_idx < N) ? mask[bi_base + ulong(k_idx)] : -1.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Prefetch tri_bias into registers to overlap L2/DRAM latency with Q @ K^T MMA
    float bias_reg[8];
    const uint k_col = k0 + lane;
    if (k_col < N) {
        for (uint r = 0; r < 8; ++r) {
            uint q_idx = sg_q_base + r;
            bias_reg[r] = (q_idx < N)
                ? float(tri_bias[bias_bh_base + ulong(q_idx) * ulong(N) + ulong(k_col)])
                : 0.0f;
        }
    } else {
        for (uint r = 0; r < 8; ++r) {
            bias_reg[r] = 0.0f;
        }
    }

    // 3a. S = (Q * SCALE) @ K^T via mixed half8x8 -> float8x8 MMA
    for (uint ck = 0; ck < 4; ++ck) {
        simdgroup_float8x8 s_acc = simdgroup_float8x8(0.0f);
        for (uint kd = 0; kd < 4; ++kd) {
            simdgroup_half8x8 k_tile;
            simdgroup_load(k_tile, &K_smem[(ck * 8) * LD_H + kd * 8], LD_H, ulong2(0, 0), true);
            simdgroup_multiply_accumulate(s_acc, q_reg[kd], k_tile, s_acc);
        }
        simdgroup_store(s_acc, &sg_s_smem[ck * 8], LD_F);
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);

    // 3b. Fused key mask + tri_bias + fp32 online softmax -> store P in half P_smem
    float m_val = mask_smem[lane];
    float alpha_row[8];
    bool any_rescale = false;
    for (uint r = 0; r < 8; ++r) {
        uint q_idx = sg_q_base + r;
        float p = 0.0f;
        float alpha = 1.0f;
        if (q_idx < N) {
            float s = -INFINITY;
            if (m_val >= 0.0f) {
                float dot = sg_s_smem[r * LD_F + lane];
                s = (m_val < 0.5f) ? -60000.0f : (dot + bias_reg[r]);
            }
            float tile_max = simd_max(s);
            if (tile_max > -INFINITY) {
                float m_old = m_row[r];
                float m_new = metal::max(m_old, tile_max);
                alpha = (m_old > -INFINITY) ? metal::exp(m_old - m_new) : 0.0f;
                p = (s > -INFINITY) ? metal::exp(s - m_new) : 0.0f;
                l_row[r] = l_row[r] * alpha + simd_sum(p);
                m_row[r] = m_new;
                if (m_old > -INFINITY && alpha != 1.0f) {
                    any_rescale = true;
                }
            }
        }
        alpha_row[r] = alpha;
        sg_p_smem[r * LD_H + lane] = half(p);
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);

    // 3c. Rescale O in-place via free sg_s_smem only when a row's running max increased
    if (any_rescale) {
        for (uint cd = 0; cd < 4; ++cd) {
            simdgroup_store(o_reg[cd], &sg_s_smem[cd * 8], LD_F);
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        for (uint r = 0; r < 8; ++r) {
            sg_s_smem[r * LD_F + lane] *= alpha_row[r];
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        for (uint cd = 0; cd < 4; ++cd) {
            simdgroup_load(o_reg[cd], &sg_s_smem[cd * 8], LD_F, ulong2(0, 0), false);
        }
    }

    // 3d. O += P @ V via mixed half8x8 -> float8x8 MMA
    for (uint kc = 0; kc < 4; ++kc) {
        simdgroup_half8x8 p_tile;
        simdgroup_load(p_tile, &sg_p_smem[kc * 8], LD_H, ulong2(0, 0), false);
        for (uint cd = 0; cd < 4; ++cd) {
            simdgroup_half8x8 v_tile;
            simdgroup_load(v_tile, &V_smem[(kc * 8) * LD_H + cd * 8], LD_H, ulong2(0, 0), false);
            simdgroup_multiply_accumulate(o_reg[cd], p_tile, v_tile, o_reg[cd]);
        }
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);
}

// 4. Normalize (with all-masked-row NaN guard), apply sigmoid(G), write half output
for (uint cd = 0; cd < 4; ++cd) {
    simdgroup_store(o_reg[cd], &sg_s_smem[cd * 8], LD_F);
}
simdgroup_barrier(mem_flags::mem_threadgroup);

const ulong out_row_base = bi_base * ulong(HD) + ulong(h * D);
for (uint r = 0; r < 8; ++r) {
    uint q_idx = sg_q_base + r;
    if (q_idx < N) {
        float inv_l = (l_row[r] > 0.0f) ? (1.0f / l_row[r]) : 0.0f;
        float val = sg_s_smem[r * LD_F + lane] * inv_l;
        if (HAS_GATE) {
            float g = float(qkvg[qkvg_row_base + ulong(q_idx) * ulong(QKVG_STRIDE) + ulong(3u * HD) + ulong(lane)]);
            float sig;
            if (g >= 0.0f) {
                sig = 1.0f / (1.0f + metal::exp(-g));
            } else {
                float eg = metal::exp(g);
                sig = eg / (1.0f + eg);
            }
            val *= sig;
        }
        out[out_row_base + ulong(q_idx) * ulong(HD) + ulong(lane)] = half(val);
    }
}
"""

# ---------------------------------------------------------------------------
# Kernel 2a: TriMul Fused Prologue — sigmoid gating + mask + fp32 cast +
#            tiled 2D transpose [B, P, 4C] -> (a_c [B, C, P], b_c [B, C, P])
# TGM = smem_a[32*33] (4,224 B) + smem_b[32*33] (4,224 B) = 8,448 B (< 9 KB).
# ---------------------------------------------------------------------------
_TRIMUL_PROLOGUE_SOURCE = """\
const uint tx = thread_position_in_threadgroup.x; // 0..31
const uint ty = thread_position_in_threadgroup.y; // 0..7
const uint p0 = threadgroup_position_in_grid.x * 32u;
const uint c0 = threadgroup_position_in_grid.y * 32u;
const uint b = threadgroup_position_in_grid.z;

const uint P = uint(pg_shape[1]); // N * N
const uint C = uint(pg_shape[2]) / 4u;

threadgroup float smem_a[32 * 33];
threadgroup float smem_b[32 * 33];

const uint c_in = c0 + tx;
for (uint r = 0; r < 4; ++r) {
    uint lp = ty + r * 8u;
    uint p_in = p0 + lp;
    float a_val = 0.0f;
    float b_val = 0.0f;
    if (p_in < P && c_in < C) {
        float m_val = mask[ulong(b) * ulong(P) + ulong(p_in)];
        ulong base = (ulong(b) * ulong(P) + ulong(p_in)) * ulong(4u * C);
        float pa = float(pg[base + ulong(c_in)]);
        float pb = float(pg[base + ulong(C + c_in)]);
        float ga = float(pg[base + ulong(2u * C + c_in)]);
        float gb = float(pg[base + ulong(3u * C + c_in)]);
        float sa = (ga >= 0.0f) ? (1.0f / (1.0f + metal::exp(-ga))) : (metal::exp(ga) / (1.0f + metal::exp(ga)));
        float sb = (gb >= 0.0f) ? (1.0f / (1.0f + metal::exp(-gb))) : (metal::exp(gb) / (1.0f + metal::exp(gb)));
        a_val = pa * sa * m_val;
        b_val = pb * sb * m_val;
    }
    smem_a[lp * 33u + tx] = a_val;
    smem_b[lp * 33u + tx] = b_val;
}
threadgroup_barrier(mem_flags::mem_threadgroup);

const uint p_out = p0 + tx;
if (p_out < P) {
    for (uint r = 0; r < 4; ++r) {
        uint lc = ty + r * 8u;
        uint c_out = c0 + lc;
        if (c_out < C) {
            ulong out_off = (ulong(b) * ulong(C) + ulong(c_out)) * ulong(P) + ulong(p_out);
            a_c[out_off] = smem_a[tx * 33u + lc];
            b_c[out_off] = smem_b[tx * 33u + lc];
        }
    }
}
"""

# ---------------------------------------------------------------------------
# Kernel 2b: TriMul Fused Epilogue — tiled transpose [B, 128, P] -> [B, P, 128]
#            + zero-barrier SIMD-shuffle FP32 LayerNorm + cast to T
# TGM = smem[128 * 33] = 16,896 bytes (~16.5 KB << 32 KB).
# ---------------------------------------------------------------------------
_TRIMUL_EPILOGUE_LN_SOURCE = """\
const uint sg = simdgroup_index_in_threadgroup; // 0..3
const uint lane = thread_index_in_simdgroup;    // 0..31
const uint p0 = threadgroup_position_in_grid.x * 32u;
const uint b = threadgroup_position_in_grid.y;

const uint P = uint(tri_shape[2]); // N * N
const float eps = eps_buf[0];

threadgroup float smem[128 * 33];

const uint p_in = p0 + lane;
const ulong batch_in_base = ulong(b) * 128ul * ulong(P);
for (uint c = sg; c < 128u; c += 4u) {
    float val = 0.0f;
    if (p_in < P) {
        val = tri[batch_in_base + ulong(c) * ulong(P) + ulong(p_in)];
    }
    smem[c * 33u + lane] = val;
}
threadgroup_barrier(mem_flags::mem_threadgroup);

// Hoist per-lane LN weight/bias into registers once for all 8 rows
const float w0 = ln_w[lane];
const float w1 = ln_w[lane + 32u];
const float w2 = ln_w[lane + 64u];
const float w3 = ln_w[lane + 96u];
const float b0 = ln_b[lane];
const float b1 = ln_b[lane + 32u];
const float b2 = ln_b[lane + 64u];
const float b3 = ln_b[lane + 96u];

for (uint r = 0; r < 8; ++r) {
    uint lp = sg * 8u + r;
    uint p_idx = p0 + lp;
    if (p_idx < P) {
        float v0 = smem[lane * 33u + lp];
        float v1 = smem[(lane + 32u) * 33u + lp];
        float v2 = smem[(lane + 64u) * 33u + lp];
        float v3 = smem[(lane + 96u) * 33u + lp];
        float mean = simd_sum(v0 + v1 + v2 + v3) * (1.0f / 128.0f);
        float d0 = v0 - mean;
        float d1 = v1 - mean;
        float d2 = v2 - mean;
        float d3 = v3 - mean;
        float var = simd_sum(d0 * d0 + d1 * d1 + d2 * d2 + d3 * d3) * (1.0f / 128.0f);
        float inv_std = metal::rsqrt(var + eps);
        ulong dst = (ulong(b) * ulong(P) + ulong(p_idx)) * 128ul;
        out[dst + ulong(lane)]       = static_cast<T>(d0 * inv_std * w0 + b0);
        out[dst + ulong(lane + 32u)] = static_cast<T>(d1 * inv_std * w1 + b1);
        out[dst + ulong(lane + 64u)] = static_cast<T>(d2 * inv_std * w2 + b2);
        out[dst + ulong(lane + 96u)] = static_cast<T>(d3 * inv_std * w3 + b3);
    }
}
"""

# ---------------------------------------------------------------------------
# Kernel 3: Fused SwiGLU — reads merged [M, 2H] GEMM output, computes silu(a)*b
# Zero TGM, zero barriers, 100% coalesced reads and writes.
# ---------------------------------------------------------------------------
_FUSED_SWIGLU_SOURCE = """\
const uint col = thread_position_in_grid.x;
const uint row = thread_position_in_grid.y;
const uint M = uint(ab_shape[0]);
const uint H = uint(ab_shape[1]) / 2u;
if (col >= H || row >= M) {
    return;
}
ulong base = ulong(row) * ulong(2u * H);
float a = float(ab[base + ulong(col)]);
float b = float(ab[base + ulong(H + col)]);
float sig;
if (a >= 0.0f) {
    sig = 1.0f / (1.0f + metal::exp(-a));
} else {
    float ea = metal::exp(a);
    sig = ea / (1.0f + ea);
}
out[ulong(row) * ulong(H) + ulong(col)] = static_cast<T>(a * sig * b);
"""

# ---------------------------------------------------------------------------
# Kernel 4: Zero-Barrier SIMD-Shuffle Narrow-Row LayerNorm (C=128) + Cast
# Zero TGM, zero barriers, 1 SIMD-group (32 threads x 4 elems) per row.
# ---------------------------------------------------------------------------
_NARROW_LN_C128_SOURCE = """\
const uint sg = simdgroup_index_in_threadgroup; // 0..3
const uint lane = thread_index_in_simdgroup;    // 0..31
const uint row = threadgroup_position_in_grid.x * 4u + sg;
const uint M = uint(x_shape[0]);
if (row >= M) {
    return;
}
const ulong base = ulong(row) * 128ul;
float v0 = float(x[base + ulong(lane)]);
float v1 = float(x[base + ulong(lane + 32u)]);
float v2 = float(x[base + ulong(lane + 64u)]);
float v3 = float(x[base + ulong(lane + 96u)]);

float mean = simd_sum(v0 + v1 + v2 + v3) * (1.0f / 128.0f);
float d0 = v0 - mean;
float d1 = v1 - mean;
float d2 = v2 - mean;
float d3 = v3 - mean;
float var = simd_sum(d0 * d0 + d1 * d1 + d2 * d2 + d3 * d3) * (1.0f / 128.0f);
float inv_std = metal::rsqrt(var + eps_buf[0]);

out[base + ulong(lane)]       = static_cast<T_OUT>(d0 * inv_std * ln_w[lane]       + ln_b[lane]);
out[base + ulong(lane + 32u)] = static_cast<T_OUT>(d1 * inv_std * ln_w[lane + 32u] + ln_b[lane + 32u]);
out[base + ulong(lane + 64u)] = static_cast<T_OUT>(d2 * inv_std * ln_w[lane + 64u] + ln_b[lane + 64u]);
out[base + ulong(lane + 96u)] = static_cast<T_OUT>(d3 * inv_std * ln_w[lane + 96u] + ln_b[lane + 96u]);
"""

# Runtime toggles (calibrated against M4 GPU microbenchmarks)
ENABLE_KERNEL_TRI_ATTN: bool = True
ENABLE_KERNEL_TRI_MUL: bool = True
ENABLE_KERNEL_SWIGLU: bool = True
ENABLE_KERNEL_NARROW_LN: bool = True

# Compiled kernel caches and per-kernel graceful fallback flags
_TRI_ATTN_KERNEL: Any | None = None
_TRI_ATTN_FP16_KERNEL: Any | None = None
_TRI_ATTN_COMPILED_SPECS: set[tuple[mx.Dtype, int, bool]] = set()
_TRI_ATTN_DISABLED: bool = False

_TRIMUL_PROLOGUE_KERNEL: Any | None = None
_TRIMUL_EPILOGUE_KERNEL: Any | None = None
_TRIMUL_COMPILED_SPECS: set[mx.Dtype] = set()
_TRIMUL_DISABLED: bool = False

_SWIGLU_KERNEL: Any | None = None
_SWIGLU_COMPILED_SPECS: set[mx.Dtype] = set()
_SWIGLU_DISABLED: bool = False

_NARROW_LN_KERNEL: Any | None = None
_NARROW_LN_COMPILED_SPECS: set[tuple[mx.Dtype, mx.Dtype]] = set()
_NARROW_LN_DISABLED: bool = False

_SCALAR_F32_CACHE: dict[float, mx.array] = {}
_QKVG_WEIGHT_CACHE: dict[int, tuple[tuple[Any, ...], mx.array]] = {}
_TRIMUL_PG_WEIGHT_CACHE: dict[int, tuple[tuple[Any, ...], mx.array]] = {}
_SWIGLU_W12_CACHE: dict[int, tuple[tuple[Any, ...], mx.array]] = {}


def _cache_put(
    cache: dict[int, tuple[tuple[Any, ...], mx.array]],
    owner: Any,
    sig: tuple[Any, ...],
    value: mx.array,
) -> None:
    key = id(owner)
    if key not in cache:
        if len(cache) >= 512:
            cache.clear()
        weakref.finalize(owner, cache.pop, key, None)
    cache[key] = (sig, value)


@mx.compile
def _fused_gate_mul(p: mx.array, g: mx.array) -> mx.array:
    return p * mx.sigmoid(g)


def reset_kernel_state() -> None:
    """Reset cached Metal kernel objects and fallback flags (primarily for tests)."""
    global _TRI_ATTN_KERNEL, _TRI_ATTN_FP16_KERNEL, _TRI_ATTN_DISABLED
    global _TRIMUL_PROLOGUE_KERNEL, _TRIMUL_EPILOGUE_KERNEL, _TRIMUL_DISABLED
    global _SWIGLU_KERNEL, _SWIGLU_DISABLED
    global _NARROW_LN_KERNEL, _NARROW_LN_DISABLED
    _TRI_ATTN_KERNEL = None
    _TRI_ATTN_FP16_KERNEL = None
    _TRI_ATTN_COMPILED_SPECS.clear()
    _TRI_ATTN_DISABLED = False
    _TRIMUL_PROLOGUE_KERNEL = None
    _TRIMUL_EPILOGUE_KERNEL = None
    _TRIMUL_COMPILED_SPECS.clear()
    _TRIMUL_DISABLED = False
    _SWIGLU_KERNEL = None
    _SWIGLU_COMPILED_SPECS.clear()
    _SWIGLU_DISABLED = False
    _NARROW_LN_KERNEL = None
    _NARROW_LN_COMPILED_SPECS.clear()
    _NARROW_LN_DISABLED = False
    _SCALAR_F32_CACHE.clear()
    _QKVG_WEIGHT_CACHE.clear()
    _TRIMUL_PG_WEIGHT_CACHE.clear()
    _SWIGLU_W12_CACHE.clear()


def is_metal_kernels_available() -> bool:
    """Return True if Metal custom kernels can run on the active MLX device."""
    if _TRI_ATTN_DISABLED:
        return False
    if not is_metal_backend():
        return False
    return hasattr(mx.fast, "metal_kernel")


metal_kernels_available = is_metal_kernels_available


def _get_scalar_f32(val: float) -> mx.array:
    key = float(val)
    arr = _SCALAR_F32_CACHE.get(key)
    if arr is None:
        arr = mx.array([key], dtype=mx.float32)
        mx.eval(arr)
        if len(_SCALAR_F32_CACHE) < 32:
            _SCALAR_F32_CACHE[key] = arr
    return arr


# ---------------------------------------------------------------------------
# Kernel 4: Zero-Barrier SIMD-Shuffle Narrow-Row LayerNorm (C=128)
# ---------------------------------------------------------------------------


def _build_narrow_ln_kernel() -> Any:
    return mx.fast.metal_kernel(
        name="nesso_narrow_ln_c128",
        input_names=["x", "ln_w", "ln_b", "eps_buf"],
        output_names=["out"],
        header=_COMMON_MSL_HEADER,
        source=_NARROW_LN_C128_SOURCE,
        ensure_row_contiguous=True,
        compile_options={"math_mode": "safe"},
    )


def _dispatch_narrow_ln(
    kernel: Any,
    x_2d: mx.array,
    weight: mx.array,
    bias: mx.array,
    eps_buf: mx.array,
    out_dtype: mx.Dtype,
) -> mx.array:
    n_rows = int(x_2d.shape[0])
    n_tgs = (n_rows + 3) // 4
    outputs = kernel(
        inputs=[x_2d, weight, bias, eps_buf],
        template=[("T_IN", x_2d.dtype), ("T_OUT", out_dtype)],
        grid=(n_tgs * 128, 1, 1),
        threadgroup=(128, 1, 1),
        output_shapes=[(n_rows, 128)],
        output_dtypes=[out_dtype],
    )
    return outputs[0]


def _ensure_narrow_ln_compiled(in_dtype: mx.Dtype, out_dtype: mx.Dtype) -> Any | None:
    global _NARROW_LN_KERNEL, _NARROW_LN_DISABLED
    if _NARROW_LN_DISABLED or not ENABLE_KERNEL_NARROW_LN:
        return None
    spec = (in_dtype, out_dtype)
    if _NARROW_LN_KERNEL is not None and spec in _NARROW_LN_COMPILED_SPECS:
        return _NARROW_LN_KERNEL
    try:
        if _NARROW_LN_KERNEL is None:
            _NARROW_LN_KERNEL = _build_narrow_ln_kernel()
        probe = _dispatch_narrow_ln(
            _NARROW_LN_KERNEL,
            mx.zeros((1, 128), dtype=in_dtype),
            mx.ones((128,), dtype=mx.float32),
            mx.zeros((128,), dtype=mx.float32),
            _get_scalar_f32(1e-5),
            out_dtype,
        )
        mx.eval(probe)
        _NARROW_LN_COMPILED_SPECS.add(spec)
        return _NARROW_LN_KERNEL
    except Exception as exc:  # noqa: BLE001
        _NARROW_LN_DISABLED = True
        warnings.warn(
            f"Metal narrow LayerNorm kernel failed ({exc}); falling back to mx.fast.layer_norm.",
            RuntimeWarning,
            stacklevel=3,
        )
        return None


def narrow_layer_norm(
    x: mx.array,
    norm_module: Any,
    *,
    out_dtype: mx.Dtype | None = None,
    skip_same_fp32: bool = True,
) -> mx.array | None:
    """Zero-barrier SIMD-shuffle FP32 LayerNorm (``C=128``) with fused output cast.

    Returns ``None`` if ``C != 128``, affine weight/bias are missing, device is CPU,
    same-dtype ``fp32 -> fp32`` (where native ``mx.fast.layer_norm`` is faster),
    or shader compilation fails.
    """
    global _NARROW_LN_DISABLED
    if _NARROW_LN_DISABLED or not ENABLE_KERNEL_NARROW_LN:
        return None
    if not is_metal_backend():
        return None
    if x.ndim < 2 or x.shape[-1] != 128 or x.size == 0:
        return None

    in_dtype = x.dtype
    target_dtype = in_dtype if out_dtype is None else out_dtype
    if skip_same_fp32 and in_dtype == mx.float32 and target_dtype == mx.float32:
        return None
    if in_dtype not in (mx.float32, mx.bfloat16, mx.float16) or target_dtype not in (
        mx.float32,
        mx.bfloat16,
        mx.float16,
    ):
        return None

    weight = norm_module.get("weight")
    bias = norm_module.get("bias")
    if weight is None or bias is None:
        return None

    kernel = _ensure_narrow_ln_compiled(in_dtype, target_dtype)
    if kernel is None:
        return None

    orig_shape = x.shape
    x_2d = x.reshape(-1, 128)
    w_f32 = weight if weight.dtype == mx.float32 else weight.astype(mx.float32)
    b_f32 = bias if bias.dtype == mx.float32 else bias.astype(mx.float32)
    eps_buf = _get_scalar_f32(float(norm_module.eps))
    try:
        out_2d = _dispatch_narrow_ln(kernel, x_2d, w_f32, b_f32, eps_buf, target_dtype)
        return out_2d.reshape(orig_shape)
    except Exception as exc:  # noqa: BLE001
        _NARROW_LN_DISABLED = True
        warnings.warn(
            f"Metal narrow LayerNorm kernel dispatch failed ({exc}); falling back to mx.fast.layer_norm.",
            RuntimeWarning,
            stacklevel=2,
        )
        return None


def _apply_norm_cast(x: mx.array, norm_module: Any, target_dtype: mx.Dtype) -> mx.array:
    """Apply FP32LayerNorm + cast to ``target_dtype``, using Kernel 4 when enabled."""
    fast_out = narrow_layer_norm(x, norm_module, out_dtype=target_dtype)
    if fast_out is not None:
        return fast_out
    out = norm_module(x)
    return out if out.dtype == target_dtype else out.astype(target_dtype)


# ---------------------------------------------------------------------------
# Kernel 1: Flash Triangle Attention
# ---------------------------------------------------------------------------


def _get_fused_qkvg_weight_t(mha: Any) -> mx.array:
    """Return cached transposed ``[C_in, P * H * D]`` fused QKV(G) projection weight."""
    w_q = mha.linear_q.weight
    w_k = mha.linear_k.weight
    w_v = mha.linear_v.weight
    w_g = mha.linear_g.weight if mha.linear_g is not None else None

    sig = (
        id(w_q),
        id(w_k),
        id(w_v),
        id(w_g) if w_g is not None else 0,
        w_q.dtype,
    )
    key = id(mha)
    cached = _QKVG_WEIGHT_CACHE.get(key)
    if cached is not None and cached[0] == sig:
        return cached[1]

    parts = [w_q, w_k, w_v] if w_g is None else [w_q, w_k, w_v, w_g]
    w_t = mx.transpose(mx.concatenate(parts, axis=0))
    _cache_put(_QKVG_WEIGHT_CACHE, mha, sig, w_t)
    return w_t


def _build_flash_tri_attn_kernel() -> Any:
    return mx.fast.metal_kernel(
        name="nesso_flash_tri_attn_d32",
        input_names=["qkvg", "tri_bias", "mask", "inf_buf"],
        output_names=["out"],
        header=_COMMON_MSL_HEADER,
        source=_FLASH_TRI_ATTN_SOURCE,
        ensure_row_contiguous=True,
        compile_options={"math_mode": "safe"},
    )


def _build_flash_tri_attn_fp16_kernel() -> Any:
    return mx.fast.metal_kernel(
        name="nesso_flash_tri_attn_fp16_d32",
        input_names=["qkvg", "tri_bias", "mask", "inf_buf"],
        output_names=["out"],
        header=_COMMON_MSL_HEADER,
        source=_FLASH_TRI_ATTN_FP16_SOURCE,
        ensure_row_contiguous=True,
        compile_options={"math_mode": "safe"},
    )


def _dispatch_flash_tri_attn(
    kernel: Any,
    qkvg: mx.array,
    tri_bias: mx.array,
    mask: mx.array,
    inf_buf: mx.array,
    *,
    no_heads: int,
    has_gate: bool,
) -> mx.array:
    batch, n_rows, n_cols, _ = qkvg.shape
    dtype = qkvg.dtype
    n_q_tiles = (n_cols + 31) // 32
    template: list[tuple[str, Any]] = (
        [("HEADS", no_heads), ("HAS_GATE", has_gate)]
        if dtype == mx.float16
        else [
            ("T", dtype),
            ("HEADS", no_heads),
            ("HAS_GATE", has_gate),
            ("IS_FP16", False),
        ]
    )
    outputs = kernel(
        inputs=[qkvg, tri_bias, mask, inf_buf],
        template=template,
        grid=(n_q_tiles * 128, n_rows, batch * no_heads),
        threadgroup=(128, 1, 1),
        output_shapes=[(batch, n_rows, n_cols, no_heads * 32)],
        output_dtypes=[dtype],
    )
    return outputs[0]


def _ensure_flash_tri_attn_compiled(
    dtype: mx.Dtype,
    no_heads: int,
    has_gate: bool,
) -> Any | None:
    global _TRI_ATTN_KERNEL, _TRI_ATTN_FP16_KERNEL, _TRI_ATTN_DISABLED
    if _TRI_ATTN_DISABLED or not ENABLE_KERNEL_TRI_ATTN:
        return None

    spec = (dtype, no_heads, has_gate)
    is_fp16 = dtype == mx.float16
    cached_kernel = _TRI_ATTN_FP16_KERNEL if is_fp16 else _TRI_ATTN_KERNEL
    if cached_kernel is not None and spec in _TRI_ATTN_COMPILED_SPECS:
        return cached_kernel

    try:
        if is_fp16:
            if _TRI_ATTN_FP16_KERNEL is None:
                _TRI_ATTN_FP16_KERNEL = _build_flash_tri_attn_fp16_kernel()
            active_kernel = _TRI_ATTN_FP16_KERNEL
        else:
            if _TRI_ATTN_KERNEL is None:
                _TRI_ATTN_KERNEL = _build_flash_tri_attn_kernel()
            active_kernel = _TRI_ATTN_KERNEL

        p_mult = 4 if has_gate else 3
        probe_out = _dispatch_flash_tri_attn(
            active_kernel,
            mx.zeros((1, 1, 1, p_mult * no_heads * 32), dtype=dtype),
            mx.zeros((1, no_heads, 1, 1), dtype=dtype),
            mx.ones((1, 1, 1), dtype=mx.float32),
            _get_scalar_f32(1e9),
            no_heads=no_heads,
            has_gate=has_gate,
        )
        mx.eval(probe_out)
        _TRI_ATTN_COMPILED_SPECS.add(spec)
        return active_kernel
    except Exception as exc:  # noqa: BLE001
        _TRI_ATTN_DISABLED = True
        warnings.warn(
            f"Metal Flash Triangle Attention kernel compilation/launch failed ({exc}); "
            "falling back to pure-MLX reference path (use_kernels=False).",
            RuntimeWarning,
            stacklevel=3,
        )
        return None


def flash_triangle_attention_raw(
    qkvg: mx.array,
    tri_bias: mx.array,
    mask: mx.array,
    *,
    no_heads: int,
    has_gate: bool = True,
    inf: float = 1e9,
) -> mx.array | None:
    """Low-level dispatch for Flash Triangle Attention (``D == 32``)."""
    global _TRI_ATTN_DISABLED
    if _TRI_ATTN_DISABLED or not ENABLE_KERNEL_TRI_ATTN:
        return None
    if not is_metal_backend():
        return None
    if qkvg.ndim != 4 or tri_bias.ndim != 4 or mask.ndim != 3:
        return None

    dtype = qkvg.dtype
    if dtype not in (mx.float32, mx.bfloat16, mx.float16):
        return None

    batch, n_rows, n_cols, last_dim = qkvg.shape
    p_mult = 4 if has_gate else 3
    if (
        batch <= 0
        or n_rows <= 0
        or n_cols <= 0
        or last_dim != p_mult * no_heads * 32
        or tri_bias.shape != (batch, no_heads, n_cols, n_cols)
        or mask.shape != (batch, n_rows, n_cols)
    ):
        return None

    kernel = _ensure_flash_tri_attn_compiled(dtype, no_heads, has_gate)
    if kernel is None:
        return None

    mask_f32 = mask if mask.dtype == mx.float32 else mask.astype(mx.float32)
    bias_t = tri_bias if tri_bias.dtype == dtype else tri_bias.astype(dtype)
    inf_buf = _get_scalar_f32(inf)

    try:
        return _dispatch_flash_tri_attn(
            kernel,
            qkvg,
            bias_t,
            mask_f32,
            inf_buf,
            no_heads=no_heads,
            has_gate=has_gate,
        )
    except Exception as exc:  # noqa: BLE001
        _TRI_ATTN_DISABLED = True
        warnings.warn(
            f"Metal Flash Triangle Attention kernel dispatch failed ({exc}); "
            "falling back to pure-MLX reference path (use_kernels=False).",
            RuntimeWarning,
            stacklevel=2,
        )
        return None


def triangle_attention(
    *,
    x: mx.array,
    mask: mx.array,
    linear_bias: Any,
    mha: Any,
    inf: float = 1e9,
) -> mx.array | None:
    """Fused MSL 3.1 Flash Triangle Attention drop-in for ``TriangleAttention``."""
    if _TRI_ATTN_DISABLED or not ENABLE_KERNEL_TRI_ATTN:
        return None
    if not is_metal_backend():
        return None
    if mha.c_hidden != 32:
        return None
    if x.ndim != 4 or x.shape[1] != x.shape[2]:
        return None

    dtype = x.dtype
    if dtype not in (mx.float32, mx.bfloat16, mx.float16):
        return None

    n_rows = x.shape[1]
    no_heads = int(mha.no_heads)
    has_gate = mha.linear_g is not None

    if _ensure_flash_tri_attn_compiled(dtype, no_heads, has_gate) is None:
        return None

    tri_bias = mx.transpose(linear_bias(x), (0, 3, 1, 2))
    w_qkvg_t = _get_fused_qkvg_weight_t(mha)
    mask_f32 = mask if mask.dtype == mx.float32 else mask.astype(mx.float32)

    if n_rows <= _FLASH_TRI_ATTN_MEGA_CHUNK_THRESHOLD:
        qkvg = x @ w_qkvg_t
        attn_out = flash_triangle_attention_raw(
            qkvg,
            tri_bias,
            mask_f32,
            no_heads=no_heads,
            has_gate=has_gate,
            inf=inf,
        )
        if attn_out is None:
            return None
        return mha.linear_o(attn_out)

    out_chunks: list[mx.array] = []
    for start in range(0, n_rows, _FLASH_TRI_ATTN_MEGA_CHUNK_ROWS):
        end = min(start + _FLASH_TRI_ATTN_MEGA_CHUNK_ROWS, n_rows)
        qkvg_chunk = x[:, start:end, :, :] @ w_qkvg_t
        attn_chunk = flash_triangle_attention_raw(
            qkvg_chunk,
            tri_bias,
            mask_f32[:, start:end, :],
            no_heads=no_heads,
            has_gate=has_gate,
            inf=inf,
        )
        if attn_chunk is None:
            return None
        out_chunk = mha.linear_o(attn_chunk)
        mx.eval(out_chunk)
        out_chunks.append(out_chunk)
    return mx.concatenate(out_chunks, axis=1)


# ---------------------------------------------------------------------------
# Kernel 2: Channel-Major Triangle Multiplication (Prologue + STEEL + Epilogue)
# ---------------------------------------------------------------------------


def _get_fused_trimul_pg_weight_t(p_in: Any, g_in: Any) -> mx.array:
    w_p = p_in.weight
    w_g = g_in.weight
    sig = (id(w_p), id(w_g), w_p.dtype)
    key = id(p_in)
    cached = _TRIMUL_PG_WEIGHT_CACHE.get(key)
    if cached is not None and cached[0] == sig:
        return cached[1]
    w_t = mx.transpose(mx.concatenate([w_p, w_g], axis=0))
    _cache_put(_TRIMUL_PG_WEIGHT_CACHE, p_in, sig, w_t)
    return w_t


def _build_trimul_prologue_kernel() -> Any:
    return mx.fast.metal_kernel(
        name="nesso_trimul_prologue_transpose",
        input_names=["pg", "mask"],
        output_names=["a_c", "b_c"],
        header=_COMMON_MSL_HEADER,
        source=_TRIMUL_PROLOGUE_SOURCE,
        ensure_row_contiguous=True,
        compile_options={"math_mode": "safe"},
    )


def _build_trimul_epilogue_kernel() -> Any:
    return mx.fast.metal_kernel(
        name="nesso_trimul_epilogue_transpose_ln",
        input_names=["tri", "ln_w", "ln_b", "eps_buf"],
        output_names=["out"],
        header=_COMMON_MSL_HEADER,
        source=_TRIMUL_EPILOGUE_LN_SOURCE,
        ensure_row_contiguous=True,
        compile_options={"math_mode": "safe"},
    )


def _dispatch_trimul_prologue(
    kernel: Any,
    pg_3d: mx.array,
    mask_2d: mx.array,
    *,
    dim: int,
) -> tuple[mx.array, mx.array]:
    batch, n_pos, _ = pg_3d.shape
    p_tiles = (n_pos + 31) // 32
    c_tiles = (dim + 31) // 32
    outputs = kernel(
        inputs=[pg_3d, mask_2d],
        template=[("T", pg_3d.dtype)],
        grid=(p_tiles * 32, c_tiles * 8, batch),
        threadgroup=(32, 8, 1),
        output_shapes=[(batch, dim, n_pos), (batch, dim, n_pos)],
        output_dtypes=[mx.float32, mx.float32],
    )
    return outputs[0], outputs[1]


def _dispatch_trimul_epilogue(
    kernel: Any,
    tri_3d: mx.array,
    ln_w: mx.array,
    ln_b: mx.array,
    eps_buf: mx.array,
    *,
    out_dtype: mx.Dtype,
) -> mx.array:
    batch, _, n_pos = tri_3d.shape
    p_tiles = (n_pos + 31) // 32
    outputs = kernel(
        inputs=[tri_3d, ln_w, ln_b, eps_buf],
        template=[("T", out_dtype)],
        grid=(p_tiles * 128, batch, 1),
        threadgroup=(128, 1, 1),
        output_shapes=[(batch, n_pos, 128)],
        output_dtypes=[out_dtype],
    )
    return outputs[0]


def _ensure_trimul_compiled(dtype: mx.Dtype) -> tuple[Any, Any] | None:
    global _TRIMUL_PROLOGUE_KERNEL, _TRIMUL_EPILOGUE_KERNEL, _TRIMUL_DISABLED
    if _TRIMUL_DISABLED or not ENABLE_KERNEL_TRI_MUL:
        return None
    if (
        _TRIMUL_PROLOGUE_KERNEL is not None
        and _TRIMUL_EPILOGUE_KERNEL is not None
        and dtype in _TRIMUL_COMPILED_SPECS
    ):
        return _TRIMUL_PROLOGUE_KERNEL, _TRIMUL_EPILOGUE_KERNEL

    try:
        if _TRIMUL_PROLOGUE_KERNEL is None:
            _TRIMUL_PROLOGUE_KERNEL = _build_trimul_prologue_kernel()
        if _TRIMUL_EPILOGUE_KERNEL is None:
            _TRIMUL_EPILOGUE_KERNEL = _build_trimul_epilogue_kernel()
        a_p, b_p = _dispatch_trimul_prologue(
            _TRIMUL_PROLOGUE_KERNEL,
            mx.zeros((1, 1, 512), dtype=dtype),
            mx.ones((1, 1), dtype=mx.float32),
            dim=128,
        )
        ep = _dispatch_trimul_epilogue(
            _TRIMUL_EPILOGUE_KERNEL,
            mx.zeros((1, 128, 1), dtype=mx.float32),
            mx.ones((128,), dtype=mx.float32),
            mx.zeros((128,), dtype=mx.float32),
            _get_scalar_f32(1e-5),
            out_dtype=dtype,
        )
        mx.eval(a_p, b_p, ep)
        _TRIMUL_COMPILED_SPECS.add(dtype)
        return _TRIMUL_PROLOGUE_KERNEL, _TRIMUL_EPILOGUE_KERNEL
    except Exception as exc:  # noqa: BLE001
        _TRIMUL_DISABLED = True
        warnings.warn(
            f"Metal TriMul kernel compilation/launch failed ({exc}); "
            "falling back to pure-MLX reference path (use_kernels=False).",
            RuntimeWarning,
            stacklevel=3,
        )
        return None


def triangle_multiplicative_update(
    *,
    x: mx.array,
    mask: mx.array,
    outgoing: bool,
    norm_in: Any,
    p_in: Any,
    g_in: Any,
    norm_out: Any,
    p_out: Any,
    g_out: Any,
) -> mx.array | None:
    """Channel-major Triangle Multiplication with fused Metal prologue & epilogue.

    Delegates both the ``[B, C, N, N]`` contraction and ``p_out`` / ``g_out``
    projections to MLX STEEL while fusing input gating/mask/transpose and output
    transpose/FP32-LayerNorm/cast into two coalesced MSL 3.1 shaders.
    """
    global _TRIMUL_DISABLED
    if _TRIMUL_DISABLED or not ENABLE_KERNEL_TRI_MUL:
        return None
    if not is_metal_backend():
        return None
    if x.ndim != 4 or x.shape[1] != x.shape[2] or x.shape[-1] != 128:
        return None

    w_dtype = p_in.weight.dtype
    if w_dtype not in (mx.float32, mx.bfloat16, mx.float16):
        return None

    ln_out_w = norm_out.get("weight")
    ln_out_b = norm_out.get("bias")
    if ln_out_w is None or ln_out_b is None:
        return None

    compiled = _ensure_trimul_compiled(w_dtype)
    if compiled is None:
        return None
    pro_kernel, epi_kernel = compiled

    batch, n_tok, _, dim = x.shape
    n_pos = n_tok * n_tok

    try:
        x_in = _apply_norm_cast(x, norm_in, w_dtype)
        w_pg_t = _get_fused_trimul_pg_weight_t(p_in, g_in)
        pg = (x_in @ w_pg_t).reshape(batch, n_pos, 4 * dim)
        mask_2d = (
            mask if mask.dtype == mx.float32 else mask.astype(mx.float32)
        ).reshape(batch, n_pos)

        a_flat, b_flat = _dispatch_trimul_prologue(pro_kernel, pg, mask_2d, dim=dim)
        a_c = a_flat.reshape(batch, dim, n_tok, n_tok)
        b_c = b_flat.reshape(batch, dim, n_tok, n_tok)

        # Zero-copy strided transpose consumed natively by MLX STEEL mx.matmul.
        if outgoing:
            tri = mx.matmul(a_c, mx.swapaxes(b_c, -1, -2))
        else:
            tri = mx.matmul(mx.swapaxes(a_c, -1, -2), b_c)

        ln_w_f32 = (
            ln_out_w if ln_out_w.dtype == mx.float32 else ln_out_w.astype(mx.float32)
        )
        ln_b_f32 = (
            ln_out_b if ln_out_b.dtype == mx.float32 else ln_out_b.astype(mx.float32)
        )
        normed = _dispatch_trimul_epilogue(
            epi_kernel,
            tri.reshape(batch, dim, n_pos),
            ln_w_f32,
            ln_b_f32,
            _get_scalar_f32(float(norm_out.eps)),
            out_dtype=w_dtype,
        ).reshape(batch, n_tok, n_tok, dim)

        return _fused_gate_mul(p_out(normed), g_out(x_in))
    except Exception as exc:  # noqa: BLE001
        _TRIMUL_DISABLED = True
        warnings.warn(
            f"Metal TriMul kernel dispatch failed ({exc}); "
            "falling back to pure-MLX reference path (use_kernels=False).",
            RuntimeWarning,
            stacklevel=2,
        )
        return None


# ---------------------------------------------------------------------------
# Kernel 3: Fused SwiGLU Pair Transition (Merged [C, 8C] GEMM + Metal silu(a)*b)
# ---------------------------------------------------------------------------


def _get_fused_swiglu_w12_t(fc1: Any, fc2: Any) -> mx.array:
    w1 = fc1.weight
    w2 = fc2.weight
    sig = (id(w1), id(w2), w1.dtype)
    key = id(fc1)
    cached = _SWIGLU_W12_CACHE.get(key)
    if cached is not None and cached[0] == sig:
        return cached[1]
    w_t = mx.transpose(mx.concatenate([w1, w2], axis=0))
    _cache_put(_SWIGLU_W12_CACHE, fc1, sig, w_t)
    return w_t


def _build_swiglu_kernel() -> Any:
    return mx.fast.metal_kernel(
        name="nesso_fused_swiglu",
        input_names=["ab"],
        output_names=["out"],
        header=_COMMON_MSL_HEADER,
        source=_FUSED_SWIGLU_SOURCE,
        ensure_row_contiguous=True,
        compile_options={"math_mode": "safe"},
    )


def _dispatch_swiglu(kernel: Any, ab_2d: mx.array) -> mx.array:
    n_rows = int(ab_2d.shape[0])
    hidden = int(ab_2d.shape[1]) // 2
    tg_x = min(256, max(1, hidden))
    grid_x = ((hidden + tg_x - 1) // tg_x) * tg_x
    outputs = kernel(
        inputs=[ab_2d],
        template=[("T", ab_2d.dtype)],
        grid=(grid_x, n_rows, 1),
        threadgroup=(tg_x, 1, 1),
        output_shapes=[(n_rows, hidden)],
        output_dtypes=[ab_2d.dtype],
    )
    return outputs[0]


def _ensure_swiglu_compiled(dtype: mx.Dtype) -> Any | None:
    global _SWIGLU_KERNEL, _SWIGLU_DISABLED
    if _SWIGLU_DISABLED or not ENABLE_KERNEL_SWIGLU:
        return None
    if _SWIGLU_KERNEL is not None and dtype in _SWIGLU_COMPILED_SPECS:
        return _SWIGLU_KERNEL
    try:
        if _SWIGLU_KERNEL is None:
            _SWIGLU_KERNEL = _build_swiglu_kernel()
        probe = _dispatch_swiglu(_SWIGLU_KERNEL, mx.zeros((1, 8), dtype=dtype))
        mx.eval(probe)
        _SWIGLU_COMPILED_SPECS.add(dtype)
        return _SWIGLU_KERNEL
    except Exception as exc:  # noqa: BLE001
        _SWIGLU_DISABLED = True
        warnings.warn(
            f"Metal fused SwiGLU kernel compilation/launch failed ({exc}); "
            "falling back to pure-MLX Transition.",
            RuntimeWarning,
            stacklevel=3,
        )
        return None


def pair_transition(
    *,
    x: mx.array,
    norm: Any,
    fc1: Any,
    fc2: Any,
    fc3: Any,
    chunk_size: int | None = None,
) -> mx.array | None:
    """Merged ``[C, 8C]`` STEEL GEMM + fused MSL 3.1 ``silu(a) * b`` for ``Transition``."""
    global _SWIGLU_DISABLED
    if _SWIGLU_DISABLED or not ENABLE_KERNEL_SWIGLU:
        return None
    if not is_metal_backend():
        return None
    if x.size == 0:
        return None

    w_dtype = fc1.weight.dtype
    if w_dtype not in (mx.float32, mx.bfloat16, mx.float16):
        return None

    kernel = _ensure_swiglu_compiled(w_dtype)
    if kernel is None:
        return None

    try:
        x_norm = _apply_norm_cast(x, norm, w_dtype)
        w12_t = _get_fused_swiglu_w12_t(fc1, fc2)
        hidden = int(fc1.weight.shape[0])

        def _run_block(blk: mx.array) -> mx.array:
            orig_prefix = blk.shape[:-1]
            ab_2d = (blk @ w12_t).reshape(-1, 2 * hidden)
            act_2d = _dispatch_swiglu(kernel, ab_2d)
            return fc3(act_2d.reshape(*orig_prefix, hidden))

        eff_chunk = chunk_size
        if (
            eff_chunk is None
            and x_norm.ndim == 4
            and x_norm.shape[1] > _TRANSITION_KERNEL_CHUNK_THRESHOLD
        ):
            eff_chunk = _TRANSITION_KERNEL_CHUNK_ROWS

        if eff_chunk is None or x_norm.ndim != 4 or x_norm.shape[1] <= eff_chunk:
            return _run_block(x_norm)

        n_rows = x_norm.shape[1]
        out_chunks: list[mx.array] = []
        for start in range(0, n_rows, eff_chunk):
            end = min(start + eff_chunk, n_rows)
            chunk_out = _run_block(x_norm[:, start:end, :, :])
            mx.eval(chunk_out)
            out_chunks.append(chunk_out)
        return mx.concatenate(out_chunks, axis=1)
    except Exception as exc:  # noqa: BLE001
        _SWIGLU_DISABLED = True
        warnings.warn(
            f"Metal fused SwiGLU kernel dispatch failed ({exc}); "
            "falling back to pure-MLX Transition.",
            RuntimeWarning,
            stacklevel=2,
        )
        return None


__all__ = [
    "ENABLE_KERNEL_NARROW_LN",
    "ENABLE_KERNEL_SWIGLU",
    "ENABLE_KERNEL_TRI_ATTN",
    "ENABLE_KERNEL_TRI_MUL",
    "flash_triangle_attention_raw",
    "is_metal_kernels_available",
    "metal_kernels_available",
    "narrow_layer_norm",
    "pair_transition",
    "reset_kernel_state",
    "triangle_attention",
    "triangle_multiplicative_update",
]
