# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 nesso-mlx contributors
# Adapted from recursionpharma/nesso (Apache-2.0) for Apple MLX.

"""Pairwise (``z``-only) recycling helpers for ``Nesso``."""

from __future__ import annotations

from typing import Protocol

import mlx.core as mx
from mlx import nn

from nesso_mlx.model.input_embedder import ESMModule


class PairformerCallable(Protocol):
    """Protocol for the trunk ``PairformerNoSeqModule`` invoked per recycle."""

    def __call__(
        self,
        z: mx.array,
        pair_mask: mx.array,
        use_kernels: bool = False,
        chunk_size_tri_attn: int | None = None,
    ) -> mx.array: ...


def apply_z_recycle(
    z: mx.array,
    z_init: mx.array,
    z_norm: nn.Module,
    z_recycle: nn.Module,
) -> mx.array:
    """Compute ``z_init + z_recycle(z_norm(z))``.

    Note: on pass ``i = 0``, ``z`` is initialized to zeros, so ``z_norm(0)``
    yields ``z_norm.bias`` (non-zero) and ``z_recycle(z_norm(0))`` IS added to
    ``z_init``, matching upstream Nesso-1 forward verbatim.

    Under AMP-style mixed precision (``bf16``/``fp16`` compute weights with
    ``fp32`` residual stream ``z`` and ``z_init``), casts the normalized input
    to ``z_recycle``'s weight dtype for the GEMM and accumulates back into
    ``z_init.dtype`` (``fp32``).
    """
    weight = z_recycle.get("weight")
    proj_dtype = weight.dtype if isinstance(weight, mx.array) else z_init.dtype
    z_normed = z_norm(z)
    if z_normed.dtype != proj_dtype:
        z_normed = z_normed.astype(proj_dtype)
    recycled = z_recycle(z_normed)
    if recycled.dtype != z_init.dtype:
        recycled = recycled.astype(z_init.dtype)
    return z_init + recycled


def run_recycle_iteration(
    z: mx.array,
    z_init: mx.array,
    s_inputs: mx.array,
    s_esm: mx.array,
    pair_mask: mx.array,
    *,
    z_norm: nn.Module,
    z_recycle: nn.Module,
    esm_module: ESMModule,
    pairformer_module: PairformerCallable,
    use_kernels: bool = False,
    chunk_size_tri_attn: int | None = None,
    s_esm_proj: mx.array | None = None,
) -> mx.array:
    """Execute one complete Nesso-1 ``z``-only recycling pass."""
    z = apply_z_recycle(z, z_init, z_norm=z_norm, z_recycle=z_recycle)
    z = esm_module(
        z,
        s_inputs=s_inputs,
        s_esm=s_esm,
        pair_mask=pair_mask,
        use_kernels=use_kernels,
        s_esm_proj=s_esm_proj,
    )
    return pairformer_module(
        z,
        pair_mask=pair_mask,
        use_kernels=use_kernels,
        chunk_size_tri_attn=chunk_size_tri_attn,
    )


__all__ = [
    "PairformerCallable",
    "apply_z_recycle",
    "run_recycle_iteration",
]
