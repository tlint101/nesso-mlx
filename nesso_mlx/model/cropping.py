# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 nesso-mlx contributors
# Adapted from recursionpharma/nesso (Apache-2.0) for Apple MLX.

"""Pocket token selection (Terrabind Alg. 1), masking, and Pass-1 tensor cropping."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Mapping

import mlx.core as mx
import numpy as np

from nesso_mlx.model.config import (
    CHAIN_TYPE_NONPOLYMER,
    CHAIN_TYPE_PROTEIN,
    MIN_DIST,
)
from nesso_mlx.model.distogram import compute_expected_distance
from nesso_mlx.runtime import MemoryManager

REFINE_CROP_FEAT_KEYS: tuple[str, ...] = (
    "mol_type",
    "token_pad_mask",
    "s_esm",
    "asym_id",
    "residue_index",
    "affinity_token_mask",
)

AFFINITY_CROP_FEAT_KEYS: tuple[str, ...] = (
    "mol_type",
    "token_pad_mask",
    "s_esm",
    "affinity_token_mask",
    "asym_id",
    "residue_index",
)


def select_pocket_token_indices(
    protein_token_indices: np.ndarray,
    protein_asym_ids: np.ndarray,
    protein_res_idxs: np.ndarray,
    dists_to_ligand: np.ndarray,
    ligand_token_indices: np.ndarray,
    max_tokens: int,
    threshold_distance: float,
) -> list[int]:
    """Select token indices (pocket + ligand) using cutoff, budget, and sequence expansion.

    Implements Algorithm 1 from Terrabind (matching ``nesso.data.crop.select_pocket_token_indices``
    verbatim, including exact tie-breaking order).
    """
    if ligand_token_indices.size == 0:
        raise ValueError(
            "select_pocket_token_indices requires at least one ligand token index"
        )

    within_cutoff = dists_to_ligand <= threshold_distance
    valid_non_target_idx = protein_token_indices[within_cutoff]
    valid_dists = dists_to_ligand[within_cutoff]

    sorted_local = np.argsort(valid_dists)
    sorted_indices = valid_non_target_idx[sorted_local]

    cropped: set[int] = set()
    ligand_arr = np.atleast_1d(ligand_token_indices).astype(np.int64, copy=False)
    cropped.update(int(x) for x in ligand_arr.tolist())

    num_ligand_tokens = len(ligand_arr)
    max_protein_tokens = max_tokens - num_ligand_tokens
    if max_protein_tokens < 0:
        return sorted(cropped)

    if len(sorted_indices) <= max_protein_tokens:
        protein_kept = {int(x) for x in sorted_indices.tolist()}
    else:
        protein_kept = {int(x) for x in sorted_indices[:max_protein_tokens].tolist()}
    cropped.update(protein_kept)

    # Contiguous sequence expansion (when under budget)
    if len(cropped) < max_tokens:
        protein_tokens_arr = np.empty(
            len(protein_token_indices),
            dtype=[
                ("token_idx", np.int64),
                ("asym_id", np.int64),
                ("res_idx", np.int64),
            ],
        )
        protein_tokens_arr["token_idx"] = protein_token_indices
        protein_tokens_arr["asym_id"] = protein_asym_ids
        protein_tokens_arr["res_idx"] = protein_res_idxs

        cropped_prot = protein_tokens_arr[
            np.isin(protein_tokens_arr["token_idx"], list(cropped))
        ]
        chains_with_cropped = np.unique(cropped_prot["asym_id"])

        res_to_tokens_lists: dict[tuple[int, int], list[int]] = defaultdict(list)
        for row in protein_tokens_arr:
            res_to_tokens_lists[(int(row["asym_id"]), int(row["res_idx"]))].append(
                int(row["token_idx"])
            )
        res_to_tokens: dict[tuple[int, int], np.ndarray] = {
            k: np.array(v, dtype=np.int64) for k, v in res_to_tokens_lists.items()
        }

        candidates: list[tuple[float, int, int]] = []
        for chain_id in chains_with_cropped:
            chain_cropped = cropped_prot[cropped_prot["asym_id"] == chain_id]
            cropped_res = np.unique(chain_cropped["res_idx"])

            chain_all = protein_tokens_arr[protein_tokens_arr["asym_id"] == chain_id]
            all_res = np.unique(chain_all["res_idx"])

            uncropped_res = np.setdiff1d(all_res, cropped_res)
            if len(uncropped_res) == 0:
                continue

            sorted_cropped_res = np.sort(cropped_res)
            running_diff = np.diff(sorted_cropped_res) - 1
            break_after = np.where(running_diff > 3)[0]
            starts = np.concatenate(([0], break_after + 1))
            ends = np.concatenate((break_after, [len(sorted_cropped_res) - 1]))
            boundary_res = np.unique(
                np.concatenate((sorted_cropped_res[starts], sorted_cropped_res[ends]))
            )

            d_seq = np.min(
                np.abs(uncropped_res[:, None].astype(np.float64) - boundary_res[None]),
                axis=1,
            )

            for j, res_idx in enumerate(uncropped_res):
                candidates.append((float(d_seq[j]), int(chain_id), int(res_idx)))

        candidates.sort(key=lambda x: x[0])
        for _, asym_id, res_idx in candidates:
            if len(cropped) >= max_tokens:
                break
            tokens_for_res = res_to_tokens.get((asym_id, res_idx))
            if tokens_for_res is not None:
                cropped.update(int(x) for x in tokens_for_res.tolist())

    return sorted(cropped)


def get_pocket_mask(
    z_exp: mx.array,
    feats: Mapping[str, mx.array],
    cutoff: float = 15.0,
) -> mx.array:
    """Compute binary ``[B, N]`` ``fp32`` mask retaining ligand + protein tokens within ``cutoff`` Å."""
    mol_type = feats["mol_type"].astype(mx.int32)
    is_protein = mol_type == CHAIN_TYPE_PROTEIN
    is_ligand = mol_type == CHAIN_TYPE_NONPOLYMER
    valid = feats["token_pad_mask"].astype(mx.bool_)

    has_lig = mx.any(is_ligand, axis=-1, keepdims=True)
    large = mx.array(1e6, dtype=z_exp.dtype)
    dist_to_lig = mx.where(is_ligand[:, None, :], z_exp, large)
    min_to_ligand = mx.min(dist_to_lig, axis=-1)
    near = min_to_ligand <= cutoff
    pocket_with_lig = (is_ligand | (is_protein & near)) & valid
    pocket = mx.where(mx.broadcast_to(has_lig, z_exp.shape[:2]), pocket_with_lig, valid)
    return pocket.astype(mx.float32)


def select_refine_indices(
    pdistogram: mx.array,
    feats: Mapping[str, mx.array],
    *,
    cutoff: float = 22.0,
    max_tokens: int = 256,
    min_dist: float = MIN_DIST,
    max_dist: float = 22.0,
) -> mx.array:
    """Select sorted ``int32`` token indices for Pass-2+ refinement cropping (``<= 22.0 Å``)."""
    d_exp = compute_expected_distance(pdistogram, min_dist=min_dist, max_dist=max_dist)
    mx.eval(d_exp)
    d_exp_np = np.asarray(d_exp[0], dtype=np.float32)
    mol_type_np = np.asarray(feats["mol_type"][0], dtype=np.int64)
    pad_np = np.asarray(feats["token_pad_mask"][0], dtype=bool)
    asym_np = np.asarray(feats["asym_id"][0], dtype=np.int64)
    res_np = np.asarray(feats["residue_index"][0], dtype=np.int64)

    prot_np = np.flatnonzero((mol_type_np == CHAIN_TYPE_PROTEIN) & pad_np)
    lig_np = np.flatnonzero((mol_type_np == CHAIN_TYPE_NONPOLYMER) & pad_np)
    if prot_np.size == 0 or lig_np.size == 0:
        raise ValueError("No protein or ligand tokens found in the batch")

    min_d = np.min(d_exp_np[np.ix_(prot_np, lig_np)], axis=1)
    keep_list = select_pocket_token_indices(
        protein_token_indices=prot_np,
        protein_asym_ids=asym_np[prot_np],
        protein_res_idxs=res_np[prot_np],
        dists_to_ligand=min_d,
        ligand_token_indices=lig_np,
        max_tokens=max_tokens,
        threshold_distance=cutoff,
    )
    return mx.array(keep_list, dtype=mx.int32)


def crop_feats_by_indices(
    feats: Mapping[str, mx.array],
    keep_indices: mx.array,
    keys: tuple[str, ...],
) -> dict[str, mx.array]:
    """Slice selected 1D/ND token-axis feature arrays along axis 1 by ``keep_indices``."""
    cropped: dict[str, mx.array] = dict(feats)
    for key in keys:
        val = feats.get(key)
        if isinstance(val, mx.array):
            cropped[key] = val[:, keep_indices]
    return cropped


def crop_pair_tensor(z: mx.array, keep_indices: mx.array) -> mx.array:
    """Slice a ``[B, N, N, ...]`` pairwise tensor to ``[B, N_crop, N_crop, ...]``."""
    return z[:, keep_indices][:, :, keep_indices]


def crop_trunk_state_and_release(
    *,
    z: mx.array,
    z_init: mx.array,
    s_inputs: mx.array,
    feats: Mapping[str, mx.array],
    keep_indices: mx.array,
    memory_manager: MemoryManager | None = None,
) -> tuple[mx.array, mx.array, mx.array, dict[str, mx.array]]:
    """Slice full-length Pass-1 trunk tensors to ``N_crop`` and release Metal cache.

    Forces evaluation of the cropped slices before invoking phase-boundary
    ``memory_manager.on_post_crop()`` (or ``mx.clear_cache()``) so full-``N``
    buffers are reclaimed immediately before Recycles 2..R.
    """
    z_crop = crop_pair_tensor(z, keep_indices)
    z_init_crop = crop_pair_tensor(z_init, keep_indices)
    s_inputs_crop = s_inputs[:, keep_indices]
    feats_crop = crop_feats_by_indices(feats, keep_indices, REFINE_CROP_FEAT_KEYS)

    # Materialize cropped tensors before dropping caller references & clearing cache.
    eval_targets: list[mx.array] = [z_crop, z_init_crop, s_inputs_crop]
    for key in REFINE_CROP_FEAT_KEYS:
        arr = feats_crop.get(key)
        if isinstance(arr, mx.array):
            eval_targets.append(arr)
    mx.eval(*eval_targets)

    # Release references inside this frame and clear Metal cache at phase boundary.
    del z, z_init, s_inputs, feats
    if memory_manager is not None:
        memory_manager.on_post_crop()
    elif mx.default_device().type == mx.gpu:
        mx.clear_cache()

    return z_crop, z_init_crop, s_inputs_crop, feats_crop


__all__ = [
    "AFFINITY_CROP_FEAT_KEYS",
    "REFINE_CROP_FEAT_KEYS",
    "crop_feats_by_indices",
    "crop_pair_tensor",
    "crop_trunk_state_and_release",
    "get_pocket_mask",
    "select_pocket_token_indices",
    "select_refine_indices",
]
