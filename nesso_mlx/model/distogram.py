# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 nesso-mlx contributors
# Adapted from recursionpharma/nesso (Apache-2.0) for Apple MLX.

"""Distogram logits, expected pairwise distances, and normalized Shannon entropies."""

from __future__ import annotations

import math
from collections.abc import Mapping

import mlx.core as mx
from mlx import nn

from nesso_mlx.model.config import (
    CHAIN_TYPE_NONPOLYMER,
    CHAIN_TYPE_PROTEIN,
    MIN_DIST,
)


def distogram_bin_centers(
    num_bins: int = 64,
    min_dist: float = MIN_DIST,
    max_dist: float = 22.0,
) -> mx.array:
    """Return ``[num_bins]`` ``fp32`` distance bin centers matching upstream Nesso-1.

    Endpoint bins use upstream's exact constants (``1.5 Å`` and ``24.5 Å``), with
    interior bins centered between ``num_bins - 1`` linearly spaced boundaries from
    ``min_dist`` to ``max_dist``.
    """
    if num_bins < 3:
        raise ValueError(f"num_bins must be >= 3, got {num_bins}")
    boundaries = mx.linspace(min_dist, max_dist, num_bins - 1, dtype=mx.float32)
    interior = (boundaries[:-1] + boundaries[1:]) * 0.5
    return mx.concatenate(
        [
            mx.array([1.5], dtype=mx.float32),
            interior,
            mx.array([24.5], dtype=mx.float32),
        ],
        axis=0,
    )


def compute_distogram_logits(
    z: mx.array,
    distogram_head: nn.Module,
) -> mx.array:
    """Compute symmetrized distogram logits ``distogram_head(z + z^T)`` in ``fp32``."""
    z_f = z.astype(mx.float32)
    z_sym = z_f + mx.swapaxes(z_f, 1, 2)
    return distogram_head(z_sym).astype(mx.float32)


def compute_expected_distance(
    pdistogram: mx.array,
    min_dist: float = MIN_DIST,
    max_dist: float = 22.0,
) -> mx.array:
    """Compute expected pairwise distances ``[B, N, N]`` (Å) from distogram logits."""
    num_bins = pdistogram.shape[-1]
    probs = mx.softmax(pdistogram.astype(mx.float32), axis=-1)
    centers = distogram_bin_centers(
        num_bins=num_bins,
        min_dist=min_dist,
        max_dist=max_dist,
    )
    return mx.sum(probs * centers, axis=-1)


def compute_distogram_entropy(
    pdistogram: mx.array,
    feats: Mapping[str, mx.array],
    custom_mask: mx.array | None = None,
) -> dict[str, mx.array]:
    """Compute normalized pairwise Shannon entropy and PP/PL/LL masked means in ``fp32``.

    Matches ``nesso.model.inference.distogram.compute_distogram_entropy`` verbatim.
    """
    pred = pdistogram.astype(mx.float32)
    n_bins = pred.shape[-1]

    base_mask_1d = (
        feats["token_disto_mask"] if custom_mask is None else custom_mask
    ).astype(mx.float32)
    n_tokens = base_mask_1d.shape[1]
    base_mask = base_mask_1d[:, None, :] * base_mask_1d[:, :, None]
    base_mask = base_mask * (1.0 - mx.eye(n_tokens, dtype=mx.float32)[None, :, :])

    mol_type = feats["mol_type"].astype(mx.int32)
    is_protein = (mol_type == CHAIN_TYPE_PROTEIN).astype(mx.float32)
    is_ligand = (mol_type == CHAIN_TYPE_NONPOLYMER).astype(mx.float32)

    pp_mask = base_mask * (is_protein[:, :, None] * is_protein[:, None, :])
    ll_mask = base_mask * (is_ligand[:, :, None] * is_ligand[:, None, :])
    pl_mask = base_mask * (
        is_protein[:, :, None] * is_ligand[:, None, :]
        + is_ligand[:, :, None] * is_protein[:, None, :]
    )

    log_q = pred - mx.logsumexp(pred, axis=-1, keepdims=True)
    q = mx.exp(log_q)
    h_pair = -mx.sum(q * log_q, axis=-1) / math.log(n_bins)

    def _masked_mean_batch(val: mx.array, mask: mx.array) -> mx.array:
        num = mx.sum(val * mask, axis=(-1, -2))
        den = mx.maximum(mx.sum(mask, axis=(-1, -2)), 1.0)
        return num / den

    return {
        "entropy_pair": h_pair,
        "entropy_pp": _masked_mean_batch(h_pair, pp_mask),
        "entropy_pl": _masked_mean_batch(h_pair, pl_mask),
        "entropy_ll": _masked_mean_batch(h_pair, ll_mask),
    }


def compute_all_distogram_entropies(
    pdistogram: mx.array,
    feats: Mapping[str, mx.array],
    pocket_mask: mx.array,
) -> dict[str, mx.array]:
    """Compute both full-complex and pocket-cropped distogram entropies.

    Returns ``entropy_pair``, ``entropy_pp``, ``entropy_pl``, ``entropy_ll``,
    ``entropy_crop_pp``, ``entropy_crop_pl``, and ``entropy_crop_ll``.
    """
    full_ent = compute_distogram_entropy(pdistogram, feats)
    disto_crop = feats["token_pad_mask"].astype(mx.float32) * pocket_mask.astype(
        mx.float32
    )
    crop_ent = compute_distogram_entropy(pdistogram, feats, custom_mask=disto_crop)
    return {
        "entropy_pair": full_ent["entropy_pair"],
        "entropy_pp": full_ent["entropy_pp"],
        "entropy_pl": full_ent["entropy_pl"],
        "entropy_ll": full_ent["entropy_ll"],
        "entropy_crop_pp": crop_ent["entropy_pp"],
        "entropy_crop_pl": crop_ent["entropy_pl"],
        "entropy_crop_ll": crop_ent["entropy_ll"],
    }


__all__ = [
    "compute_all_distogram_entropies",
    "compute_distogram_entropy",
    "compute_distogram_logits",
    "compute_expected_distance",
    "distogram_bin_centers",
]
