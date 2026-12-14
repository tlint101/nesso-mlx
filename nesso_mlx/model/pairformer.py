# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 nesso-mlx contributors
# Adapted from recursionpharma/nesso (Apache-2.0) for Apple MLX.
# Portions adapted from Boltz-2 (MIT) and OpenFold (Apache-2.0).

"""``PairformerNoSeqModule`` with pure-MLX reference and Phase 2 Metal kernel dispatch.

Phase 1 (``use_kernels=False``) serves as the bit-checked reference implementation
and permanent fallback. Phase 2 (``use_kernels=True`` on Metal GPU) dispatches to
portable MSL 3.1 kernels in :mod:`nesso_mlx.model.kernels` with automatic graceful
fallback to the pure-MLX reference path on CPU or shader compile failure.
"""

from __future__ import annotations

import math
from typing import Any

import mlx.core as mx
from mlx import nn

from nesso_mlx.model.config import (
    DEFAULT_CHUNK_SIZE_TRI_ATTN,
    SMALL_N_CHUNK_SIZE_TRI_ATTN,
    SMALL_N_THRESHOLD,
)
from nesso_mlx.model.input_embedder import FP32LayerNorm
from nesso_mlx.runtime import is_metal_backend

# Sequence length above which per-chunk eval is enforced to strictly bound peak GPU memory.
_LARGE_N_EVAL_THRESHOLD = 384
_TRANSITION_ROW_CHUNK_THRESHOLD = 256
_TRANSITION_ROW_CHUNK_SIZE = 64


@mx.compile
def _swiglu_mlp_compiled(
    x: mx.array,
    w1: mx.array,
    w2: mx.array,
    w3: mx.array,
) -> mx.array:
    """Rank-invariant compiled SwiGLU MLP core (``fc3(silu(fc1(x)) * fc2(x))``)."""
    return (nn.silu(x @ w1.T) * (x @ w2.T)) @ w3.T


def _load_phase2_kernels() -> Any | None:
    """Load Phase 2 custom Metal kernels when available (v0.2.0)."""
    try:
        from nesso_mlx.model import kernels
    except ImportError:
        return None
    return kernels


class Transition(nn.Module):
    """Two-layer SwiGLU pair/single transition MLP (``fc3(silu(fc1(norm(x))) * fc2(norm(x)))``)."""

    def __init__(
        self,
        dim: int = 128,
        hidden: int = 512,
        out_dim: int | None = None,
    ) -> None:
        super().__init__()
        effective_out = dim if out_dim is None else out_dim
        self.dim = dim
        self.hidden = hidden
        self.out_dim = effective_out

        self.norm = FP32LayerNorm(dim, eps=1e-5)
        self.fc1 = nn.Linear(dim, hidden, bias=False)
        self.fc2 = nn.Linear(dim, hidden, bias=False)
        self.fc3 = nn.Linear(hidden, effective_out, bias=False)

    def _mlp(self, x: mx.array) -> mx.array:
        return _swiglu_mlp_compiled(
            x,
            self.fc1.weight,
            self.fc2.weight,
            self.fc3.weight,
        )

    def __call__(
        self,
        x: mx.array,
        chunk_size: int | None = None,
        use_kernels: bool = False,
    ) -> mx.array:
        if use_kernels and is_metal_backend():
            kernels = _load_phase2_kernels()
            if kernels is not None and hasattr(kernels, "pair_transition"):
                kernel_out = kernels.pair_transition(
                    x=x,
                    norm=self.norm,
                    fc1=self.fc1,
                    fc2=self.fc2,
                    fc3=self.fc3,
                    chunk_size=chunk_size,
                )
                if kernel_out is not None:
                    return kernel_out

        w_dtype = self.fc1.weight.dtype
        x = self.norm(x)
        if x.dtype != w_dtype:
            x = x.astype(w_dtype)

        # For large 4D pair tensors [B, N, N, C], row-chunk along axis 1 to avoid
        # materializing two [B, N, N, 4C] activations simultaneously (~8x z).
        # Row-chunking produces bit-identical arithmetic to unchunked evaluation.
        effective_chunk = chunk_size
        if (
            effective_chunk is None
            and x.ndim == 4
            and x.shape[1] > _TRANSITION_ROW_CHUNK_THRESHOLD
        ):
            effective_chunk = _TRANSITION_ROW_CHUNK_SIZE

        if effective_chunk is None or x.ndim != 4 or x.shape[1] <= effective_chunk:
            return self._mlp(x)

        n_rows = x.shape[1]
        eval_chunks = n_rows >= _LARGE_N_EVAL_THRESHOLD
        out_chunks: list[mx.array] = []
        for start in range(0, n_rows, effective_chunk):
            end = min(start + effective_chunk, n_rows)
            chunk_out = self._mlp(x[:, start:end, :, :])
            if eval_chunks:
                mx.eval(chunk_out)
            out_chunks.append(chunk_out)
        return mx.concatenate(out_chunks, axis=1)


PairTransition = Transition


class _TriangleMultiplicationBase(nn.Module):
    """Shared base for outgoing and incoming triangular multiplicative updates."""

    def __init__(self, dim: int = 128, *, outgoing: bool) -> None:
        super().__init__()
        self.dim = dim
        self.outgoing = outgoing

        self.norm_in = FP32LayerNorm(dim, eps=1e-5)
        self.p_in = nn.Linear(dim, 2 * dim, bias=False)
        self.g_in = nn.Linear(dim, 2 * dim, bias=False)

        self.norm_out = FP32LayerNorm(dim, eps=1e-5)
        self.p_out = nn.Linear(dim, dim, bias=False)
        self.g_out = nn.Linear(dim, dim, bias=False)

    def __call__(
        self,
        x: mx.array,
        mask: mx.array,
        use_kernels: bool = False,
    ) -> mx.array:
        if use_kernels and is_metal_backend():
            kernels = _load_phase2_kernels()
            if kernels is not None and hasattr(
                kernels, "triangle_multiplicative_update"
            ):
                kernel_out = kernels.triangle_multiplicative_update(
                    x=x,
                    mask=mask,
                    outgoing=self.outgoing,
                    norm_in=self.norm_in,
                    p_in=self.p_in,
                    g_in=self.g_in,
                    norm_out=self.norm_out,
                    p_out=self.p_out,
                    g_out=self.g_out,
                )
                if kernel_out is not None:
                    return kernel_out

        # Input gating: normalize in fp32, project in compute dtype (AMP-style)
        w_dtype = self.p_in.weight.dtype
        x_in = self.norm_in(x)
        if x_in.dtype != w_dtype:
            x_in = x_in.astype(w_dtype)

        proj = self.p_in(x_in) * mx.sigmoid(self.g_in(x_in))
        proj = proj * mask[..., None].astype(w_dtype)

        # Upstream contracts in fp32 even under mixed precision (triangular_mult.py:123):
        # a, b = torch.chunk(x.float(), 2, dim=-1). Avoids 7-bit bf16 truncation and
        # fp16 overflow before norm_out while keeping p_in/g_in/p_out/g_out in compute dtype.
        a, b = mx.split(proj.astype(mx.float32), 2, axis=-1)

        if self.outgoing:
            # einsum("bikd,bjkd->bijd", a, b) via explicit transposes + batched matmul
            a_t = mx.transpose(a, (0, 3, 1, 2))  # [B, D, I, K]
            b_t = mx.transpose(b, (0, 3, 2, 1))  # [B, D, K, J]
        else:
            # einsum("bkid,bkjd->bijd", a, b) via explicit transposes + batched matmul
            a_t = mx.transpose(a, (0, 3, 2, 1))  # [B, D, I, K]
            b_t = mx.transpose(b, (0, 3, 1, 2))  # [B, D, K, J]

        tri = mx.matmul(a_t, b_t)  # [B, D, I, J]
        tri = mx.transpose(tri, (0, 2, 3, 1))  # [B, I, J, D]

        out = self.norm_out(tri)
        if out.dtype != w_dtype:
            out = out.astype(w_dtype)
        return self.p_out(out) * mx.sigmoid(self.g_out(x_in))


class TriangleMultiplicationOutgoing(_TriangleMultiplicationBase):
    """TriangleMultiplicationOutgoing (``einsum("bikd,bjkd->bijd")``)."""

    def __init__(self, dim: int = 128) -> None:
        super().__init__(dim=dim, outgoing=True)


class TriangleMultiplicationIncoming(_TriangleMultiplicationBase):
    """TriangleMultiplicationIncoming (``einsum("bkid,bkjd->bijd")``)."""

    def __init__(self, dim: int = 128) -> None:
        super().__init__(dim=dim, outgoing=False)


class TriangleAttentionMHA(nn.Module):
    """Multi-head attention inner module for ``TriangleAttention`` (matches OpenFold ``mha``)."""

    def __init__(
        self,
        c_q: int,
        c_k: int,
        c_v: int,
        c_hidden: int,
        no_heads: int,
        gating: bool = True,
    ) -> None:
        super().__init__()
        self.c_q = c_q
        self.c_k = c_k
        self.c_v = c_v
        self.c_hidden = c_hidden
        self.no_heads = no_heads
        self.gating = gating
        self._inv_sqrt_d = 1.0 / math.sqrt(c_hidden)

        total_hidden = c_hidden * no_heads
        self.linear_q = nn.Linear(c_q, total_hidden, bias=False)
        self.linear_k = nn.Linear(c_k, total_hidden, bias=False)
        self.linear_v = nn.Linear(c_v, total_hidden, bias=False)
        self.linear_o = nn.Linear(total_hidden, c_q, bias=False)

        if gating:
            self.linear_g: nn.Linear | None = nn.Linear(c_q, total_hidden, bias=False)
        else:
            self.linear_g = None

    def __call__(
        self,
        q_x: mx.array,
        kv_x: mx.array,
        tri_bias: mx.array,
        mask_bias: mx.array,
    ) -> mx.array:
        """Compute gated multi-head attention over a chunk ``[B, R, J, C]``."""
        batch, n_rows, n_cols, _ = q_x.shape
        h = self.no_heads
        d = self.c_hidden

        q = self.linear_q(q_x).reshape(batch, n_rows, n_cols, h, d)
        k = self.linear_k(kv_x).reshape(batch, n_rows, n_cols, h, d)
        v = self.linear_v(kv_x).reshape(batch, n_rows, n_cols, h, d)

        # [B, R, H, J, D] and [B, R, H, D, J]
        q = mx.transpose(q, (0, 1, 3, 2, 4)) / math.sqrt(d)
        k_t = mx.transpose(k, (0, 1, 3, 4, 2))
        v = mx.transpose(v, (0, 1, 3, 2, 4))

        scores = mx.matmul(q, k_t)  # [B, R, H, J, J]
        if scores.dtype == mx.float32:
            scores = scores + mask_bias + tri_bias
            attn = mx.softmax(scores, axis=-1)
        elif scores.dtype == mx.bfloat16:
            # bf16 holds -1e9 cleanly; precise=True runs fp32 softmax in registers
            # without materializing an extra [B, R, H, J, J] fp32 buffer.
            scores = scores + mask_bias + tri_bias
            attn = mx.softmax(scores, axis=-1, precise=True)
        else:
            # fp16: mask_bias is 0 for valid keys and < 0 for masked keys; clamp masked
            # logits to -6e4 (exp(-6e4) == 0, finite in fp16) and accumulate softmax in fp32.
            masked_scores = mx.where(
                mask_bias < 0,
                mx.array(-6e4, dtype=mx.float16),
                scores + tri_bias,
            )
            attn = mx.softmax(masked_scores, axis=-1, precise=True)

        o = mx.matmul(attn, v)  # [B, R, H, J, D]
        o = mx.transpose(o, (0, 1, 3, 2, 4))  # [B, R, J, H, D]

        if self.linear_g is not None:
            g = mx.sigmoid(self.linear_g(q_x)).reshape(batch, n_rows, n_cols, h, d)
            o = o * g

        o = o.reshape(batch, n_rows, n_cols, h * d)
        return self.linear_o(o)


class TriangleAttention(nn.Module):
    """Triangle Attention (Algorithms 13 & 14) with mandatory Phase 1 row-chunking."""

    def __init__(
        self,
        c_in: int,
        c_hidden: int,
        no_heads: int,
        starting: bool = True,
        inf: float = 1e9,
    ) -> None:
        super().__init__()
        self.c_in = c_in
        self.c_hidden = c_hidden
        self.no_heads = no_heads
        self.starting = starting
        self.inf = inf

        self.layer_norm = FP32LayerNorm(c_in, eps=1e-5)
        self.linear = nn.Linear(c_in, no_heads, bias=False)
        self.mha = TriangleAttentionMHA(
            c_q=c_in,
            c_k=c_in,
            c_v=c_in,
            c_hidden=c_hidden,
            no_heads=no_heads,
            gating=True,
        )

    @staticmethod
    def _resolve_chunk_size(n_rows: int, chunk_size: int | None) -> int:
        if chunk_size is not None:
            if chunk_size <= 0:
                raise ValueError(f"chunk_size must be positive, got {chunk_size}")
            return min(chunk_size, n_rows)
        default_chunk = (
            SMALL_N_CHUNK_SIZE_TRI_ATTN
            if n_rows <= SMALL_N_THRESHOLD
            else DEFAULT_CHUNK_SIZE_TRI_ATTN
        )
        return min(default_chunk, n_rows)

    def __call__(
        self,
        x: mx.array,
        mask: mx.array | None = None,
        chunk_size: int | None = None,
        use_kernels: bool = False,
    ) -> mx.array:
        if mask is None:
            mask = mx.ones(x.shape[:-1], dtype=mx.float32)

        # [B, I, J, C_in] — normalize along last axis before optional transpose so
        # ending-node swapaxes operates on compute_dtype instead of fp32.
        w_dtype = self.linear.weight.dtype
        kernels = (
            _load_phase2_kernels() if (use_kernels and is_metal_backend()) else None
        )
        if kernels is not None and hasattr(kernels, "narrow_layer_norm"):
            normed = kernels.narrow_layer_norm(x, self.layer_norm, out_dtype=w_dtype)
            if normed is not None:
                x = normed
            else:
                x = self.layer_norm(x)
                if x.dtype != w_dtype:
                    x = x.astype(w_dtype)
        else:
            x = self.layer_norm(x)
            if x.dtype != w_dtype:
                x = x.astype(w_dtype)

        if not self.starting:
            x = mx.swapaxes(x, -2, -3)
            mask = mx.swapaxes(mask, -1, -2)

        if kernels is not None and hasattr(kernels, "triangle_attention"):
            out = kernels.triangle_attention(
                x=x,
                mask=mask,
                linear_bias=self.linear,
                mha=self.mha,
                inf=self.inf,
            )
            if out is not None:
                return mx.swapaxes(out, -2, -3) if not self.starting else out

        # [B, I, 1, 1, J]: fp32/bf16 use inf*(mask-1); fp16 stores mask-1 (0 / -1) for mx.where.
        if w_dtype == mx.float16:
            mask_arr = mask.astype(mx.float16)[:, :, None, None, :]
            mask_bias = mask_arr - 1.0
        else:
            mask_arr = mask.astype(w_dtype)[:, :, None, None, :]
            mask_bias = mx.array(self.inf, dtype=w_dtype) * (mask_arr - 1.0)

        # [B, I, J, H] -> [B, 1, H, I, J]
        tri_bias = mx.transpose(self.linear(x), (0, 3, 1, 2))[:, None, :, :, :]

        n_rows = x.shape[1]
        n_cols = x.shape[2]
        eff_chunk = self._resolve_chunk_size(n_rows, chunk_size)

        if eff_chunk >= n_rows:
            out = self.mha(x, x, tri_bias, mask_bias)
        else:
            eval_chunks = n_cols >= _LARGE_N_EVAL_THRESHOLD
            out_chunks: list[mx.array] = []
            for start in range(0, n_rows, eff_chunk):
                end = min(start + eff_chunk, n_rows)
                chunk_out = self.mha(
                    x[:, start:end, :, :],
                    x[:, start:end, :, :],
                    tri_bias,
                    mask_bias[:, start:end, :, :, :],
                )
                if eval_chunks:
                    mx.eval(chunk_out)
                out_chunks.append(chunk_out)
            out = mx.concatenate(out_chunks, axis=1)

        if not self.starting:
            out = mx.swapaxes(out, -2, -3)

        return out


class TriangleAttentionStartingNode(TriangleAttention):
    """Triangle attention around the starting node (Algorithm 13)."""

    def __init__(
        self,
        c_in: int,
        c_hidden: int,
        no_heads: int,
        inf: float = 1e9,
    ) -> None:
        super().__init__(
            c_in=c_in,
            c_hidden=c_hidden,
            no_heads=no_heads,
            starting=True,
            inf=inf,
        )


class TriangleAttentionEndingNode(TriangleAttention):
    """Triangle attention around the ending node (Algorithm 14)."""

    def __init__(
        self,
        c_in: int,
        c_hidden: int,
        no_heads: int,
        inf: float = 1e9,
    ) -> None:
        super().__init__(
            c_in=c_in,
            c_hidden=c_hidden,
            no_heads=no_heads,
            starting=False,
            inf=inf,
        )


class PairformerNoSeqLayer(nn.Module):
    """Single ``z``-only Pairformer block (TriMulOut -> TriMulIn -> TriAttnStart -> TriAttnEnd -> Transition)."""

    def __init__(
        self,
        token_z: int,
        dropout: float = 0.25,
        pairwise_head_width: int = 32,
        pairwise_num_heads: int = 4,
        post_layer_norm: bool = False,
    ) -> None:
        super().__init__()
        self.token_z = token_z
        self.dropout = dropout
        self.post_layer_norm = post_layer_norm

        self.tri_mul_out = TriangleMultiplicationOutgoing(token_z)
        self.tri_mul_in = TriangleMultiplicationIncoming(token_z)
        self.tri_att_start = TriangleAttentionStartingNode(
            token_z, pairwise_head_width, pairwise_num_heads, inf=1e9
        )
        self.tri_att_end = TriangleAttentionEndingNode(
            token_z, pairwise_head_width, pairwise_num_heads, inf=1e9
        )
        self.transition_z = Transition(token_z, token_z * 4)

    def __call__(
        self,
        z: mx.array,
        pair_mask: mx.array,
        chunk_size_tri_attn: int | None = None,
        use_kernels: bool = False,
    ) -> mx.array:
        res_dtype = z.dtype

        def _add(base: mx.array, delta: mx.array) -> mx.array:
            return base + (
                delta.astype(res_dtype) if delta.dtype != res_dtype else delta
            )

        z = _add(z, self.tri_mul_out(z, mask=pair_mask, use_kernels=use_kernels))
        z = _add(z, self.tri_mul_in(z, mask=pair_mask, use_kernels=use_kernels))
        z = _add(
            z,
            self.tri_att_start(
                z,
                mask=pair_mask,
                chunk_size=chunk_size_tri_attn,
                use_kernels=use_kernels,
            ),
        )
        z = _add(
            z,
            self.tri_att_end(
                z,
                mask=pair_mask,
                chunk_size=chunk_size_tri_attn,
                use_kernels=use_kernels,
            ),
        )
        z = _add(z, self.transition_z(z, use_kernels=use_kernels))
        return z


class PairformerNoSeqModule(nn.Module):
    """Stack of ``num_blocks`` ``z``-only Pairformer layers."""

    def __init__(
        self,
        token_z: int,
        num_blocks: int,
        dropout: float = 0.25,
        pairwise_head_width: int = 32,
        pairwise_num_heads: int = 4,
        post_layer_norm: bool = False,
        activation_checkpointing: bool = False,
    ) -> None:
        super().__init__()
        self.token_z = token_z
        self.num_blocks = num_blocks
        self.dropout = dropout
        self.post_layer_norm = post_layer_norm
        self.activation_checkpointing = activation_checkpointing

        self.layers: list[PairformerNoSeqLayer] = [
            PairformerNoSeqLayer(
                token_z=token_z,
                dropout=dropout,
                pairwise_head_width=pairwise_head_width,
                pairwise_num_heads=pairwise_num_heads,
                post_layer_norm=post_layer_norm,
            )
            for _ in range(num_blocks)
        ]

    def __call__(
        self,
        z: mx.array,
        pair_mask: mx.array,
        use_kernels: bool = False,
        chunk_size_tri_attn: int | None = None,
    ) -> mx.array:
        n_tokens = z.shape[1]
        eff_chunk = TriangleAttention._resolve_chunk_size(n_tokens, chunk_size_tri_attn)
        eval_per_layer = n_tokens >= SMALL_N_THRESHOLD
        for layer in self.layers:
            z = layer(
                z,
                pair_mask=pair_mask,
                chunk_size_tri_attn=eff_chunk,
                use_kernels=use_kernels,
            )
            if eval_per_layer:
                mx.eval(z)
        return z


__all__ = [
    "PairTransition",
    "PairformerNoSeqLayer",
    "PairformerNoSeqModule",
    "Transition",
    "TriangleAttention",
    "TriangleAttentionEndingNode",
    "TriangleAttentionMHA",
    "TriangleAttentionStartingNode",
    "TriangleMultiplicationIncoming",
    "TriangleMultiplicationOutgoing",
]
