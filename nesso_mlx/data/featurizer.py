# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 nesso-mlx contributors
# Adapted from recursionpharma/nesso (Apache-2.0) for Apple MLX.
# Adapted from https://github.com/jwohlwend/boltz, MIT License, Copyright (c) 2024 Jeremy Wohlwend

"""Zero-PyTorch coarse-grained RDKit/NumPy featurizer and MLX conversion helpers.

Reproduces upstream ``recursionpharma/nesso`` tokenization, atom/bond/conformer
feature encoding, padding, and ESM-2 embedding alignment using pure Python,
RDKit, and NumPy — with **zero** ``torch`` imports — plus:

- Clean-room NumPy Haar-uniform SO(3) random rotation (Mezzadri 2007 QR) for
  ``center_random_augmentation`` (zero PyTorch3D code).
- Deterministic ETKDG conformer generation AND pre-generated 3D conformer +
  ``ref_pos`` injection for exact parity fixtures.
- Direct in-memory ``featurize_complex(sequence, smiles, ...)`` and
  ``featurize_yaml(yaml_path, ...)`` helpers (zero temp pickle round-trips).
- ``to_mlx(feature_dict)`` matching the frozen M0 internal interface contract
  (exact tensor names, shapes, and ``mx.float32`` / ``mx.int32`` dtypes).
"""

from __future__ import annotations

import hashlib
import random as py_random
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
from numpy.random import RandomState
from rdkit import Chem

if TYPE_CHECKING:
    import mlx.core as mx

from nesso_mlx.data.ccd import (
    DEFAULT_MODEL_DIR,
    STANDARD_AA,
    CCDStore,
    open_ccd,
)
from nesso_mlx.data.schema import (
    Interface,
    ParsedSchema,
    Record,
    Structure,
    Token,
    TokenBond,
    Tokenized,
    build_protein_ligand_complex,
    chain_type_ids,
    chirality_type_ids,
    hybridization_type_ids,
    num_elements,
    num_tokens,
    parse_yaml_full,
    pocket_contact_info,
    token_ids,
    unk_chirality_type,
    unk_hybridization_type,
    unk_token,
)

# Frozen M0 contract: exact feature dtypes expected by M4 Nesso.forward(feats).
INT32_FEATURE_KEYS: frozenset[str] = frozenset(
    {
        "token_index",
        "residue_index",
        "asym_id",
        "entity_id",
        "sym_id",
        "mol_type",
        "type_bonds",
        "ref_chirality",
        "ref_hybridization",
        "ref_space_uid",
    }
)

FLOAT32_FEATURE_KEYS: frozenset[str] = frozenset(
    {
        "s_esm",
        "res_type",
        "token_bonds",
        "token_pad_mask",
        "token_disto_mask",
        "affinity_token_mask",
        "pocket_feature",
        "ref_pos",
        "ref_element",
        "ref_atom_name_chars",
        "ref_charge",
        "atom_pad_mask",
        "atom_to_token",
        "atom_resolved_mask",
        "coords",
    }
)

CORE_FEATURE_KEYS: frozenset[str] = (INT32_FEATURE_KEYS | FLOAT32_FEATURE_KEYS) - {
    "affinity_token_mask"
}

ALL_MODEL_FEATURE_KEYS: frozenset[str] = INT32_FEATURE_KEYS | FLOAT32_FEATURE_KEYS

METADATA_KEYS: frozenset[str] = frozenset({"record", "record_id", "exception"})


####################################################################################################
# PADDING & SAFETENSOR I/O UTILITIES (ZERO TORCH)
####################################################################################################


def pad_dim(
    data: np.ndarray,
    dim: int,
    pad_len: int,
    value: float = 0,
) -> np.ndarray:
    """Pad a NumPy array at the end of axis ``dim`` with constant ``value``."""
    if pad_len == 0:
        return data
    if pad_len < 0:
        msg = f"pad_len must be >= 0, got {pad_len}"
        raise ValueError(msg)
    axis = dim if dim >= 0 else data.ndim + dim
    if axis < 0 or axis >= data.ndim:
        msg = f"dim {dim} out of range for array with ndim={data.ndim}"
        raise ValueError(msg)
    pad_width = [(0, 0)] * data.ndim
    pad_width[axis] = (0, int(pad_len))
    return np.pad(data, pad_width, mode="constant", constant_values=value)


def pad_to_max(
    data: Sequence[Any],
    value: float = 0,
) -> tuple[Any, Any]:
    """Pad a list of NumPy arrays along all axes to the per-axis maximum shape.

    Mirrors upstream ``nesso.data.pad.pad_to_max``:
    - Lists of strings return ``(list(data), 0)``.
    - Equal-shaped arrays return ``(np.stack(data, axis=0), 0)``.
    - Ragged arrays return ``(padded_array, bool_valid_mask)``.
    """
    if not data:
        msg = "pad_to_max requires at least one item"
        raise ValueError(msg)
    if isinstance(data[0], str):
        return list(data), 0

    arrays = [np.asarray(d) for d in data]
    first_shape = arrays[0].shape
    if all(a.shape == first_shape for a in arrays):
        return np.stack(arrays, axis=0), 0

    num_dims = len(first_shape)
    max_dims = [max(a.shape[j] for a in arrays) for j in range(num_dims)]
    target_shape = (len(arrays), *max_dims)

    padded_data = np.full(target_shape, value, dtype=arrays[0].dtype)
    padding_masks = np.zeros(target_shape, dtype=np.bool_)

    for i, arr in enumerate(arrays):
        slices: list[Any] = [i] + [slice(0, arr.shape[j]) for j in range(num_dims)]
        padded_data[tuple(slices)] = arr
        padding_masks[tuple(slices)] = True

    return padded_data, padding_masks


def _import_mlx() -> Any:
    import mlx.core as mx

    return mx


def load_safetensor(
    path: Path | str,
    key: str | None = "embeddings",
    *,
    cast_float: bool = True,
) -> np.ndarray | dict[str, np.ndarray]:
    """Load one tensor or all tensors from a ``.safetensors`` file via ``mx.load``.

    Zero ``torch`` and zero Python ``safetensors`` dependency.
    """
    p = Path(path)
    if not p.is_file():
        msg = f"Safetensors file not found: {p}"
        raise FileNotFoundError(msg)
    mx = _import_mlx()
    loaded = mx.load(str(p))
    if not isinstance(loaded, dict):
        msg = f"Expected mapping from mx.load({p}), got {type(loaded).__name__}"
        raise TypeError(msg)
    if key is None:
        if cast_float:
            return {k: np.asarray(v, dtype=np.float32) for k, v in loaded.items()}
        return {k: np.asarray(v) for k, v in loaded.items()}
    if key not in loaded:
        msg = f"Key {key!r} not found in {p} (available: {sorted(loaded)})"
        raise KeyError(msg)
    arr = loaded[key]
    return np.asarray(arr, dtype=np.float32) if cast_float else np.asarray(arr)


def extract_prediction_features(
    safetensors_path: Path | str,
) -> dict[str, np.ndarray]:
    """Load ``predictions.safetensors`` and slice pairwise ``z`` by ``mol_type``.

    Zero-PyTorch port of upstream ``tutorial/extract_features.py``.
    """
    p = Path(safetensors_path)
    data = load_safetensor(p, key=None, cast_float=False)
    assert isinstance(data, dict)

    if "mol_type" not in data:
        msg = (
            f"{p} has no mol_type tensor. Re-run prediction with --save_metadata "
            "to include mol_type."
        )
        raise KeyError(msg)

    z = np.asarray(data["z"], dtype=np.float32)
    mol_type = np.asarray(data["mol_type"])

    protein_id = chain_type_ids["PROTEIN"]
    ligand_id = chain_type_ids["NONPOLYMER"]
    prot_idx = np.nonzero(mol_type == protein_id)[0]
    lig_idx = np.nonzero(mol_type == ligand_id)[0]

    z_pp = z[prot_idx][:, prot_idx]
    z_pl = z[prot_idx][:, lig_idx]
    z_ll = z[lig_idx][:, lig_idx]

    s_prot = z[prot_idx].mean(axis=1)
    s_lig = z[lig_idx].mean(axis=1)

    return {
        "z_pp": z_pp,
        "z_pl": z_pl,
        "z_ll": z_ll,
        "s_prot": s_prot,
        "s_lig": s_lig,
    }


####################################################################################################
# CLEAN-ROOM NUMPY SO(3) RANDOM ROTATION & AUGMENTATION
####################################################################################################


def random_so3_matrices(
    n: int,
    rng: np.random.Generator | RandomState | None = None,
    dtype: np.dtype[Any] | type[np.floating[Any]] = np.float32,
) -> np.ndarray:
    """Sample ``n`` Haar-uniform 3x3 rotation matrices in SO(3).

    Uses QR factorization of i.i.d. standard normal 3x3 matrices with positive
    R-diagonal normalization (Mezzadri, 2007) and determinant sign correction
    so every matrix satisfies ``R.T @ R == I`` and ``det(R) == +1``.
    """
    if n <= 0:
        return np.empty((0, 3, 3), dtype=dtype)
    if rng is None:
        rng = np.random.default_rng()
    if isinstance(rng, np.random.Generator):
        z = rng.standard_normal((n, 3, 3))
    else:
        z = rng.randn(n, 3, 3)

    rotations = np.empty((n, 3, 3), dtype=np.float64)
    for idx in range(n):
        q, r = np.linalg.qr(z[idx])
        diag_sign = np.sign(np.diag(r))
        diag_sign[diag_sign == 0.0] = 1.0
        q = q * diag_sign[None, :]
        if np.linalg.det(q) < 0.0:
            q[:, 0] = -q[:, 0]
        rotations[idx] = q
    return rotations.astype(dtype, copy=False)


def center_random_augmentation(
    atom_coords: np.ndarray,
    atom_mask: np.ndarray,
    *,
    s_trans: float = 1.0,
    augmentation: bool = True,
    centering: bool = True,
    rng: np.random.Generator | RandomState | None = None,
) -> np.ndarray:
    """Center and randomly roto-translate ``atom_coords`` (AF3 Algorithm 19).

    Parameters
    ----------
    atom_coords
        Array of shape ``[B, M, 3]``.
    atom_mask
        Array of shape ``[B, M]`` with non-zero entries for valid atoms.
    s_trans
        Standard deviation (Å) of isotropic Gaussian translation.
    augmentation
        Whether to apply random SO(3) rotation and Gaussian translation.
    centering
        Whether to subtract the masked mean coordinate first.
    rng
        Optional NumPy ``Generator`` or ``RandomState`` for reproducibility.
    """
    coords = np.asarray(atom_coords, dtype=np.float32).copy()
    mask = np.asarray(atom_mask, dtype=np.float32)

    if centering:
        denom = np.sum(mask[:, :, None], axis=1, keepdims=True)
        denom = np.maximum(denom, np.float32(1e-8))
        atom_mean = np.sum(coords * mask[:, :, None], axis=1, keepdims=True) / denom
        coords = coords - atom_mean

    if augmentation:
        if rng is None:
            rng = np.random.default_rng()
        rot = random_so3_matrices(coords.shape[0], rng=rng, dtype=np.float32)
        coords = np.einsum("bmd,bds->bms", coords, rot)
        if isinstance(rng, np.random.Generator):
            trans = rng.standard_normal((coords.shape[0], 1, coords.shape[2]))
        else:
            trans = rng.randn(coords.shape[0], 1, coords.shape[2])
        coords = coords + trans.astype(np.float32) * np.float32(s_trans)

    return coords.astype(np.float32, copy=False)


####################################################################################################
# TOKENIZATION (EXACT UPSTREAM PORT)
####################################################################################################


@dataclass
class TokenData:
    """Intermediate per-token record matching upstream ``nesso.data.tokenize.TokenData``."""

    token_idx: int
    atom_idx: int
    atom_num: int
    res_idx: int
    res_type: int
    res_name: str
    sym_id: int
    asym_id: int
    entity_id: int
    mol_type: int
    center_idx: int
    disto_idx: int
    center_coords: np.ndarray
    disto_coords: np.ndarray
    resolved_mask: bool
    disto_mask: bool
    modified: bool


def _token_astuple(token: TokenData) -> tuple[Any, ...]:
    return (
        token.token_idx,
        token.atom_idx,
        token.atom_num,
        token.res_idx,
        token.res_type,
        token.res_name,
        token.sym_id,
        token.asym_id,
        token.entity_id,
        token.mol_type,
        token.center_idx,
        token.disto_idx,
        token.center_coords,
        token.disto_coords,
        token.resolved_mask,
        token.disto_mask,
        token.modified,
    )


def get_unk_token(chain: Any) -> int:
    """Return the unknown residue token ID for ``chain``."""
    if chain["mol_type"] == chain_type_ids["DNA"]:
        unk = unk_token["DNA"]
    elif chain["mol_type"] == chain_type_ids["RNA"]:
        unk = unk_token["RNA"]
    else:
        unk = unk_token["PROTEIN"]
    return token_ids[unk]


def tokenize_structure(struct: Structure) -> tuple[np.ndarray, np.ndarray]:
    """Tokenize ``struct`` into coarse-grained protein residue + ligand heavy-atom tokens."""
    token_data: list[tuple[Any, ...]] = []
    token_idx = 0
    atom_to_token: dict[int, int] = {}

    chains = struct.chains[struct.mask]
    offset = int(struct.ensemble[0]["atom_coord_idx"])

    for chain in chains:
        res_start = int(chain["res_idx"])
        res_end = res_start + int(chain["res_num"])

        for res in struct.residues[res_start:res_end]:
            atom_start = int(res["atom_idx"])
            atom_end = atom_start + int(res["atom_num"])

            if res["is_standard"]:
                if atom_start > int(res["atom_center"]):
                    atom_center_idx = int(res["atom_center"]) + atom_start
                    atom_disto_idx = int(res["atom_disto"]) + atom_start
                else:
                    atom_center_idx = int(res["atom_center"])
                    atom_disto_idx = int(res["atom_disto"])

                center = struct.atoms[atom_center_idx]
                disto = struct.atoms[atom_disto_idx]
                is_present = bool(res["is_present"] & center["is_present"])
                is_disto_present = bool(res["is_present"] & disto["is_present"])

                c_coords = struct.coords[offset + atom_center_idx]["coords"]
                d_coords = struct.coords[offset + atom_disto_idx]["coords"]

                tok = TokenData(
                    token_idx=token_idx,
                    atom_idx=int(res["atom_idx"]),
                    atom_num=int(res["atom_num"]),
                    res_idx=int(res["res_idx"]),
                    res_type=int(res["res_type"]),
                    res_name=str(res["name"]),
                    sym_id=int(chain["sym_id"]),
                    asym_id=int(chain["asym_id"]),
                    entity_id=int(chain["entity_id"]),
                    mol_type=int(chain["mol_type"]),
                    center_idx=atom_center_idx,
                    disto_idx=atom_disto_idx,
                    center_coords=c_coords,
                    disto_coords=d_coords,
                    resolved_mask=is_present,
                    disto_mask=is_disto_present,
                    modified=False,
                )
                token_data.append(_token_astuple(tok))
                atom_to_token.update(
                    dict.fromkeys(range(atom_start, atom_end), token_idx)
                )
                token_idx += 1

            elif int(chain["mol_type"]) == chain_type_ids["NONPOLYMER"]:
                unk_id = token_ids[unk_token["PROTEIN"]]
                atom_data = struct.atoms[atom_start:atom_end]
                atom_coords = struct.coords[offset + atom_start : offset + atom_end][
                    "coords"
                ]

                for i, atom in enumerate(atom_data):
                    if int(atom["element"]) == 1:
                        continue
                    is_present = bool(res["is_present"] & atom["is_present"])
                    index = atom_start + i
                    tok = TokenData(
                        token_idx=token_idx,
                        atom_idx=index,
                        atom_num=1,
                        res_idx=int(res["res_idx"]),
                        res_type=unk_id,
                        res_name=str(res["name"]),
                        sym_id=int(chain["sym_id"]),
                        asym_id=int(chain["asym_id"]),
                        entity_id=int(chain["entity_id"]),
                        mol_type=int(chain["mol_type"]),
                        center_idx=index,
                        disto_idx=index,
                        center_coords=atom_coords[i],
                        disto_coords=atom_coords[i],
                        resolved_mask=is_present,
                        disto_mask=is_present,
                        modified=int(chain["mol_type"]) != chain_type_ids["NONPOLYMER"],
                    )
                    token_data.append(_token_astuple(tok))
                    atom_to_token[index] = token_idx
                    token_idx += 1

            else:
                res_type_id = get_unk_token(chain)
                if atom_start > int(res["atom_center"]):
                    atom_center_idx = int(res["atom_center"]) + atom_start
                    atom_disto_idx = int(res["atom_disto"]) + atom_start
                else:
                    atom_center_idx = int(res["atom_center"])
                    atom_disto_idx = int(res["atom_disto"])

                center = struct.atoms[atom_center_idx]
                disto = struct.atoms[atom_disto_idx]
                is_present = bool(res["is_present"] & center["is_present"])
                is_disto_present = bool(res["is_present"] & disto["is_present"])
                c_coords = struct.coords[offset + atom_center_idx]["coords"]
                d_coords = struct.coords[offset + atom_disto_idx]["coords"]

                tok = TokenData(
                    token_idx=token_idx,
                    atom_idx=int(res["atom_idx"]),
                    atom_num=int(res["atom_num"]),
                    res_idx=int(res["res_idx"]),
                    res_type=res_type_id,
                    res_name=str(res["name"]),
                    sym_id=int(chain["sym_id"]),
                    asym_id=int(chain["asym_id"]),
                    entity_id=int(chain["entity_id"]),
                    mol_type=int(chain["mol_type"]),
                    center_idx=atom_center_idx,
                    disto_idx=atom_disto_idx,
                    center_coords=c_coords,
                    disto_coords=d_coords,
                    resolved_mask=is_present,
                    disto_mask=is_disto_present,
                    modified=True,
                )
                token_data.append(_token_astuple(tok))
                atom_to_token.update(
                    dict.fromkeys(range(atom_start, atom_end), token_idx)
                )
                token_idx += 1

    token_bonds: list[tuple[int, int, int]] = []
    for bond in struct.bonds:
        a1 = int(bond["atom_1"])
        a2 = int(bond["atom_2"])
        if a1 not in atom_to_token or a2 not in atom_to_token:
            continue
        token_bonds.append(
            (atom_to_token[a1], atom_to_token[a2], int(bond["type"]) + 1)
        )

    return np.array(token_data, dtype=Token), np.array(token_bonds, dtype=TokenBond)


####################################################################################################
# FEATURE EXTRACTION (NUMPY + RDKIT, ZERO TORCH)
####################################################################################################


def _one_hot(
    indices: np.ndarray, num_classes: int, dtype: Any = np.float32
) -> np.ndarray:
    """Fast NumPy one-hot encoding along a new trailing axis."""
    idx = np.asarray(indices, dtype=np.int64)
    out = np.zeros((*idx.shape, num_classes), dtype=dtype)
    if idx.size > 0:
        flat_out = out.reshape(-1, num_classes)
        flat_idx = idx.reshape(-1)
        flat_out[np.arange(flat_idx.size), flat_idx] = 1
    return out


def convert_atom_name(name: str) -> tuple[int, int, int, int]:
    """Encode a <=4-char atom name as ASCII ``ord(c) - 32`` zero-padded to 4 ints."""
    clipped = name[:4]
    encoded = [ord(c) - 32 for c in clipped]
    if any(code < 0 or code >= 64 for code in encoded):
        msg = f"Atom name {name!r} contains character outside ASCII 32..95"
        raise ValueError(msg)
    encoded.extend([0] * (4 - len(encoded)))
    return (encoded[0], encoded[1], encoded[2], encoded[3])


def _is_mlx_array(value: Any) -> bool:
    cls = type(value)
    return cls.__module__ == "mlx.core" and cls.__name__ == "array"


def _load_esm_array(source: Path | str | np.ndarray | mx.array) -> np.ndarray:
    if isinstance(source, np.ndarray):
        return source.astype(np.float32, copy=False)
    if _is_mlx_array(source) or not isinstance(source, (Path, str)):
        return np.asarray(source, dtype=np.float32)
    p = Path(source)
    if not p.is_file():
        msg = f"ESM embedding file not found: {p}"
        raise FileNotFoundError(msg)
    if p.suffix.lower() == ".npz":
        with np.load(p, allow_pickle=False) as loaded:
            key = "embeddings" if "embeddings" in loaded else loaded.files[0]
            return np.asarray(loaded[key], dtype=np.float32)
    arr = load_safetensor(p, key="embeddings", cast_float=True)
    assert isinstance(arr, np.ndarray)
    return arr


def extract_esm_features(
    esm_source: Path | str | np.ndarray | mx.array,
    *,
    use_final_layer_only: bool = True,
    expected_length: int | None = None,
) -> np.ndarray:
    """Extract per-residue ESM embeddings from a file or array.

    Handles both ``[1, L + 2, D]`` and ``[K, L + 2, D]`` layouts (stripping
    BOS/EOS tokens via ``[-1, 1:-1]`` when ``use_final_layer_only=True``), as
    well as already-sliced ``[L, D]`` arrays passed in memory.
    """
    arr = _load_esm_array(esm_source)
    if arr.ndim == 3:
        if use_final_layer_only:
            return np.ascontiguousarray(arr[-1, 1:-1], dtype=np.float32)
        return np.ascontiguousarray(
            np.transpose(arr[:, 1:-1, :], (1, 0, 2)), dtype=np.float32
        )
    if arr.ndim == 2:
        if not use_final_layer_only:
            msg = "2D ESM embedding cannot satisfy use_final_layer_only=False"
            raise ValueError(msg)
        if expected_length is not None and arr.shape[0] == expected_length + 2:
            return np.ascontiguousarray(arr[1:-1], dtype=np.float32)
        return np.ascontiguousarray(arr, dtype=np.float32)
    msg = f"Expected 2D or 3D ESM embedding tensor, got shape {arr.shape}"
    raise ValueError(msg)


def select_subset_from_mask(
    mask: np.ndarray,
    p: float,
    rng: np.random.Generator | RandomState | None = None,
) -> np.ndarray:
    """Subsample True entries in ``mask`` using a geometric draw."""
    num_true = int(np.sum(mask))
    if rng is None:
        v = int(np.random.geometric(p)) + 1
        k = min(v, num_true)
        true_indices = np.where(mask)[0]
        selected_indices = np.random.choice(true_indices, size=k, replace=False)
    else:
        v = int(rng.geometric(p)) + 1
        k = min(v, num_true)
        true_indices = np.where(mask)[0]
        selected_indices = rng.choice(true_indices, size=k, replace=False)
    new_mask = np.zeros_like(mask)
    new_mask[selected_indices] = 1
    return new_mask


def _token_atom_coords(data: Tokenized, token: Any) -> np.ndarray:
    """Heavy-atom coordinates for one token (aligned with ``process_atom_features``)."""
    offset = int(data.structure.ensemble[0]["atom_coord_idx"])
    start = int(token["atom_idx"])
    end = start + int(token["atom_num"])
    atoms = data.structure.atoms[start:end]
    valid_indices = [start + i for i, a in enumerate(atoms) if int(a["element"]) != 1]
    if not valid_indices:
        return np.zeros((0, 3), dtype=np.float32)
    idx = offset + np.array(valid_indices, dtype=np.int64)
    return data.structure.coords[idx]["coords"].astype(np.float32)


def process_token_features(
    data: Tokenized,
    max_tokens: int | None = None,
    min_dist: float = 2.0,
    max_dist: float = 22.0,
    num_dist_bins: int = 64,
    binder_pocket_conditioned_prop: float = 0.0,
    binder_pocket_cutoff: float = 6.0,
    binder_pocket_sampling_geometric_p: float = 0.0,
    only_ligand_binder_pocket: bool = True,
) -> dict[str, np.ndarray]:
    """Build NumPy token-level feature dict matching upstream ``process_token_features``."""
    _ = (min_dist, max_dist, num_dist_bins)  # retained for upstream signature parity
    token_data = data.tokens
    token_bonds = data.bonds
    n_tok = len(token_data)

    token_index = np.arange(n_tok, dtype=np.int32)
    residue_index = token_data["res_idx"].astype(np.int32, copy=True)
    asym_id = token_data["asym_id"].astype(np.int32, copy=True)
    entity_id = token_data["entity_id"].astype(np.int32, copy=True)
    sym_id = token_data["sym_id"].astype(np.int32, copy=True)
    mol_type = token_data["mol_type"].astype(np.int32, copy=True)
    res_type_idx = token_data["res_type"].astype(np.int64, copy=True)
    res_type = _one_hot(res_type_idx, num_classes=num_tokens, dtype=np.float32)

    pad_mask = np.ones(n_tok, dtype=np.float32)
    disto_mask = token_data["disto_mask"].astype(np.float32, copy=True)

    if max_tokens is not None:
        pad_len = max_tokens - n_tok
        total_tokens = max_tokens if pad_len > 0 else n_tok
    else:
        pad_len = 0
        total_tokens = n_tok

    tok_to_idx = {int(tok["token_idx"]): idx for idx, tok in enumerate(token_data)}
    bonds = np.zeros((total_tokens, total_tokens), dtype=np.float32)
    bonds_type = np.zeros((total_tokens, total_tokens), dtype=np.int32)
    for token_bond in token_bonds:
        t1 = tok_to_idx[int(token_bond["token_1"])]
        t2 = tok_to_idx[int(token_bond["token_2"])]
        bonds[t1, t2] = 1.0
        bonds[t2, t1] = 1.0
        bt = int(token_bond["type"])
        bonds_type[t1, t2] = bt
        bonds_type[t2, t1] = bt
    bonds = bonds[:, :, None]

    # Pocket / binder conditioning (always UNSPECIFIED=0 at inference)
    pocket_labels = np.full(n_tok, pocket_contact_info["UNSPECIFIED"], dtype=np.int64)
    if (
        binder_pocket_conditioned_prop > 0.0
        and py_random.random() < binder_pocket_conditioned_prop
    ):
        binder_asym_ids = np.unique(
            token_data["asym_id"][
                token_data["mol_type"] == chain_type_ids["NONPOLYMER"]
            ]
        )
        if len(binder_asym_ids) == 0 and not only_ligand_binder_pocket:
            binder_asym_ids = np.unique(token_data["asym_id"])

        if len(binder_asym_ids) > 0:
            pocket_asym_id = int(py_random.choice(binder_asym_ids.tolist()))
            binder_mask = token_data["asym_id"] == pocket_asym_id

            binder_coords_list = [
                _token_atom_coords(data, tok)
                for tok in token_data
                if int(tok["asym_id"]) == pocket_asym_id
            ]
            binder_coords = (
                np.concatenate(binder_coords_list, axis=0)
                if binder_coords_list
                else np.zeros((0, 3), dtype=np.float32)
            )

            token_dist = np.full(n_tok, 1000.0, dtype=np.float32)
            for i, tok in enumerate(token_data):
                if (
                    int(tok["mol_type"]) != chain_type_ids["NONPOLYMER"]
                    and int(tok["asym_id"]) != pocket_asym_id
                    and bool(tok["resolved_mask"])
                ):
                    token_coords = _token_atom_coords(data, tok)
                    if token_coords.shape[0] == 0 or binder_coords.shape[0] == 0:
                        continue
                    token_dist[i] = float(
                        np.min(
                            np.linalg.norm(
                                token_coords[:, None, :] - binder_coords[None, :, :],
                                axis=-1,
                            )
                        )
                    )

            pocket_mask = token_dist < binder_pocket_cutoff
            if np.sum(pocket_mask) > 0:
                pocket_labels = np.full(
                    n_tok, pocket_contact_info["UNSELECTED"], dtype=np.int64
                )
                pocket_labels[binder_mask] = pocket_contact_info["BINDER"]
                if binder_pocket_sampling_geometric_p > 0.0:
                    pocket_mask = select_subset_from_mask(
                        pocket_mask, binder_pocket_sampling_geometric_p
                    )
                pocket_labels[pocket_mask.astype(bool)] = pocket_contact_info["POCKET"]

    pocket_feature = _one_hot(
        pocket_labels, num_classes=len(pocket_contact_info), dtype=np.float32
    )

    if max_tokens is not None and pad_len > 0:
        token_index = pad_dim(token_index, 0, pad_len)
        residue_index = pad_dim(residue_index, 0, pad_len)
        asym_id = pad_dim(asym_id, 0, pad_len)
        entity_id = pad_dim(entity_id, 0, pad_len)
        sym_id = pad_dim(sym_id, 0, pad_len)
        mol_type = pad_dim(mol_type, 0, pad_len)
        res_type = pad_dim(res_type, 0, pad_len)
        pad_mask = pad_dim(pad_mask, 0, pad_len)
        disto_mask = pad_dim(disto_mask, 0, pad_len)
        unspecified_oh = np.zeros((pad_len, len(pocket_contact_info)), dtype=np.float32)
        unspecified_oh[:, pocket_contact_info["UNSPECIFIED"]] = 1.0
        pocket_feature = np.concatenate([pocket_feature, unspecified_oh], axis=0)

    return {
        "token_index": token_index,
        "residue_index": residue_index,
        "asym_id": asym_id,
        "entity_id": entity_id,
        "sym_id": sym_id,
        "mol_type": mol_type,
        "res_type": res_type,
        "token_bonds": bonds,
        "type_bonds": bonds_type,
        "token_pad_mask": pad_mask,
        "token_disto_mask": disto_mask,
        "pocket_feature": pocket_feature,
    }


def _get_atom_name_to_ref(
    molecules: Mapping[str, Any], res_name: str
) -> dict[str, Chem.Atom]:
    """Return ``atom_name -> RDKit Atom`` for ``res_name``."""
    mol_or_ref = molecules.get(res_name)
    if mol_or_ref is None:
        msg = f"Missing reference RDKit Mol for residue {res_name!r}"
        raise KeyError(msg)
    if isinstance(mol_or_ref, Mapping):
        return dict(mol_or_ref)
    if res_name == "LIG":
        canonical_order = Chem.CanonicalRankAtoms(mol_or_ref)
        return {
            f"{a.GetSymbol().upper()}{int(canonical_order[a.GetIdx()]) + 1}"[:4]: a
            for a in mol_or_ref.GetAtoms()
            if a.GetAtomicNum() != 1
        }
    return {
        str(a.GetProp("name")).strip(): a
        for a in mol_or_ref.GetAtoms()
        if a.GetAtomicNum() != 1
    }


def process_atom_features(
    data: Tokenized,
    random: RandomState | np.random.Generator,
    molecules: Mapping[str, Any],
    atoms_per_window_queries: int = 32,
    max_tokens: int | None = None,
    *,
    augment_ref_pos: bool = True,
    ref_pos_override: np.ndarray | None = None,
    conformer_ids: Mapping[tuple[int, int], int] | None = None,
    aug_rng: np.random.Generator | RandomState | None = None,
) -> dict[str, Any]:
    """Build NumPy atom-level features matching upstream ``process_atom_features``.

    Parameters
    ----------
    augment_ref_pos
        Whether to apply per-residue random SO(3) rotation + translation
        (``center_random_augmentation``) to ``ref_pos`` (default ``True``).
    ref_pos_override
        Optional pre-generated ``ref_pos`` array (shape ``[N_atoms, 3]``,
        ``[M, 3]``, or ``[1, M, 3]``) injected verbatim to decouple RNG drift
        from feature-encoding math in parity tests.
    conformer_ids
        Optional ``(chain_idx, res_id) -> conf_idx`` override for deterministic
        conformer selection on multi-conformer CCD templates.
    aug_rng
        Optional RNG passed to ``center_random_augmentation`` (defaults to
        ``random`` so seeding ``random`` makes ``ref_pos`` reproducible).
    """
    tokens_arr = data.tokens
    structure = data.structure
    offset = int(structure.ensemble[0]["atom_coord_idx"])
    unk_chirality = chirality_type_ids[unk_chirality_type]
    unk_hybridization = hybridization_type_ids.get(unk_hybridization_type, 0)

    atom_name_list: list[np.ndarray] = []
    atom_element_list: list[int] = []
    atom_charge_list: list[float] = []
    atom_conformer_list: list[np.ndarray] = []
    atom_chirality_list: list[int] = []
    atom_hybridization_list: list[int] = []
    ref_space_uid_list: list[int] = []
    coord_data_list: list[np.ndarray] = []
    atom_to_token_list: list[int] = []
    resolved_mask_list: list[np.ndarray] = []

    chain_res_ids: dict[tuple[int, int], int] = {}
    res_index_to_conf_id: dict[tuple[int, int], int] = {}
    atom_idx = 0

    for token_id, token in enumerate(tokens_arr):
        res_name = str(token["res_name"]).strip()
        chain_idx = int(token["asym_id"])
        res_id = int(token["res_idx"])
        key = (chain_idx, res_id)
        if key not in chain_res_ids:
            chain_res_ids[key] = len(chain_res_ids)

        start = int(token["atom_idx"])
        end = start + int(token["atom_num"])
        valid_indices = [
            start + i
            for i, a in enumerate(structure.atoms[start:end])
            if int(a["element"]) != 1
        ]
        token_atoms = structure.atoms[valid_indices]
        n_atoms = len(valid_indices)

        ref_space_uid_list.extend([chain_res_ids[key]] * n_atoms)
        atom_to_token_list.extend([token_id] * n_atoms)

        atom_name_list.append(
            np.array(
                [convert_atom_name(str(a["name"]).strip()) for a in token_atoms],
                dtype=np.int64,
            )
        )

        atom_name_to_ref = _get_atom_name_to_ref(molecules, res_name)
        token_atoms_ref = [
            atom_name_to_ref[str(a["name"]).strip()] for a in token_atoms
        ]
        atom_element_list.extend(int(a.GetAtomicNum()) for a in token_atoms_ref)
        atom_charge_list.extend(float(a.GetFormalCharge()) for a in token_atoms_ref)
        atom_chirality_list.extend(
            chirality_type_ids.get(a.GetChiralTag().name, unk_chirality)
            for a in token_atoms_ref
        )
        atom_hybridization_list.extend(
            hybridization_type_ids.get(a.GetHybridization().name, unk_hybridization)
            for a in token_atoms_ref
        )

        mol = molecules[res_name]
        if hasattr(mol, "GetConformers") and list(mol.GetConformers()):
            conformers = list(mol.GetConformers())
            if key not in res_index_to_conf_id:
                if conformer_ids is not None and key in conformer_ids:
                    res_index_to_conf_id[key] = int(conformer_ids[key])
                elif isinstance(random, np.random.Generator):
                    res_index_to_conf_id[key] = int(random.integers(0, len(conformers)))
                else:
                    res_index_to_conf_id[key] = int(random.randint(0, len(conformers)))
            conf_id = res_index_to_conf_id[key]
            conf = conformers[min(conf_id, len(conformers) - 1)]
            conformer_pos = np.array(
                [
                    (
                        conf.GetAtomPosition(a.GetIdx()).x,
                        conf.GetAtomPosition(a.GetIdx()).y,
                        conf.GetAtomPosition(a.GetIdx()).z,
                    )
                    for a in token_atoms_ref
                ],
                dtype=np.float32,
            )
        else:
            if isinstance(random, np.random.Generator):
                conformer_pos = random.standard_normal((n_atoms, 3)).astype(np.float32)
            else:
                conformer_pos = random.randn(n_atoms, 3).astype(np.float32)
        atom_conformer_list.append(conformer_pos)

        token_coords = structure.coords[
            offset + np.array(valid_indices, dtype=np.int64)
        ]["coords"].astype(np.float32, copy=False)
        coord_data_list.append(token_coords[np.newaxis, ...])
        resolved_mask_list.append(token_atoms["is_present"].copy())
        atom_idx += n_atoms

    num_atoms = atom_idx
    n_tok = len(tokens_arr)
    atom_name_arr = np.concatenate(atom_name_list, axis=0)
    atom_element = np.array(atom_element_list, dtype=np.int64)
    ref_charge = np.array(atom_charge_list, dtype=np.float32)
    ref_pos = np.concatenate(atom_conformer_list, axis=0).astype(np.float32, copy=True)
    ref_chirality = np.array(atom_chirality_list, dtype=np.int32)
    ref_hybridization = np.array(atom_hybridization_list, dtype=np.int32)
    ref_space_uid = np.array(ref_space_uid_list, dtype=np.int32)
    coords = np.concatenate(coord_data_list, axis=1).astype(np.float32, copy=True)
    resolved_mask = np.concatenate(resolved_mask_list).astype(np.float32, copy=False)

    ref_atom_name_chars = _one_hot(
        atom_name_arr, num_classes=64, dtype=np.float32
    ).reshape(atom_name_arr.shape[0], -1)
    ref_element = _one_hot(atom_element, num_classes=num_elements, dtype=np.float32)

    # Center coordinates over resolved atoms
    center = (coords * resolved_mask[None, :, None]).sum(axis=1)
    center = center / max(float(resolved_mask.sum()), 1.0)
    coords = (coords - center[:, None, :]).astype(np.float32, copy=False)

    pad_len = (
        ((num_atoms - 1) // atoms_per_window_queries + 1) * atoms_per_window_queries
        - num_atoms
        if num_atoms > 0
        else 0
    )
    padded_atoms = num_atoms + pad_len

    if ref_pos_override is not None:
        override = np.asarray(ref_pos_override, dtype=np.float32)
        if override.ndim == 3 and override.shape[0] == 1:
            override = override[0]
        if override.shape == (padded_atoms, 3):
            ref_pos = override[:num_atoms].copy()
        elif override.shape == (num_atoms, 3):
            ref_pos = override.copy()
        else:
            msg = (
                f"ref_pos_override has shape {override.shape}; expected "
                f"({num_atoms}, 3) or ({padded_atoms}, 3)"
            )
            raise ValueError(msg)
    elif num_atoms > 0:
        effective_rng = aug_rng if aug_rng is not None else random
        max_uid = int(np.max(ref_space_uid))
        for uid in range(max_uid + 1):
            included = ref_space_uid == uid
            if np.any(included) and np.any(resolved_mask[included] > 0):
                ref_pos[included] = center_random_augmentation(
                    ref_pos[included][None, :, :],
                    resolved_mask[included][None, :],
                    augmentation=augment_ref_pos,
                    centering=True,
                    rng=effective_rng,
                )[0]

    num_token_classes = max_tokens if max_tokens is not None else n_tok
    atom_to_token = _one_hot(
        np.array(atom_to_token_list, dtype=np.int64),
        num_classes=num_token_classes,
        dtype=np.float32,
    )

    pad_mask = np.ones(num_atoms, dtype=np.float32)
    if pad_len > 0:
        pad_mask = pad_dim(pad_mask, 0, pad_len)
        ref_pos = pad_dim(ref_pos, 0, pad_len)
        resolved_mask = pad_dim(resolved_mask, 0, pad_len)
        ref_atom_name_chars = pad_dim(ref_atom_name_chars, 0, pad_len)
        ref_element = pad_dim(ref_element, 0, pad_len)
        ref_charge = pad_dim(ref_charge, 0, pad_len)
        ref_chirality = pad_dim(ref_chirality, 0, pad_len)
        ref_hybridization = pad_dim(ref_hybridization, 0, pad_len)
        ref_space_uid = pad_dim(ref_space_uid, 0, pad_len)
        coords = pad_dim(coords, 1, pad_len)
        atom_to_token = pad_dim(atom_to_token, 0, pad_len)

    return {
        "ref_pos": ref_pos,
        "atom_resolved_mask": resolved_mask,
        "ref_atom_name_chars": ref_atom_name_chars,
        "ref_element": ref_element,
        "ref_charge": ref_charge,
        "ref_chirality": ref_chirality,
        "ref_hybridization": ref_hybridization,
        "ref_space_uid": ref_space_uid,
        "coords": coords,
        "atom_pad_mask": pad_mask,
        "atom_to_token": atom_to_token,
        "res_index_to_conf_id": res_index_to_conf_id,
    }


def _resolve_chain_esm(
    *,
    chain_name: str,
    entity_id: int,
    msa_id: str | int,
    chain_len: int,
    entity_to_seq: Mapping[int, str] | None,
    entity_to_esm_path: Mapping[int, str | Path] | None,
    esm_embeddings: Mapping[str, np.ndarray | mx.array | Path | str] | None,
    esm_emb_dir: Path | None,
    use_esm_all_layers: bool,
) -> np.ndarray | None:
    """Resolve the ESM embedding array for one protein chain from available sources."""
    source: Path | str | np.ndarray | mx.array | None = None

    # 1. Explicit in-memory embeddings (keyed by msa_id, sequence, or chain_name)
    if esm_embeddings is not None:
        msa_key = str(msa_id)
        seq = entity_to_seq.get(entity_id) if entity_to_seq is not None else None
        if msa_key in esm_embeddings:
            source = esm_embeddings[msa_key]
        elif seq is not None and seq in esm_embeddings:
            source = esm_embeddings[seq]
        elif chain_name in esm_embeddings:
            source = esm_embeddings[chain_name]
        elif len(esm_embeddings) == 1 and "" in esm_embeddings:
            source = esm_embeddings[""]

    # 2. Precomputed YAML `esm:` path for this entity
    if (
        source is None
        and entity_to_esm_path is not None
        and entity_id in entity_to_esm_path
    ):
        source = Path(entity_to_esm_path[entity_id])

    # 3. Upstream-compatible `{esm_emb_dir}/{msa_id}.safetensors`
    if source is None and esm_emb_dir is not None:
        candidate = esm_emb_dir / f"{msa_id}.safetensors"
        if candidate.is_file():
            source = candidate
        else:
            msg = f"ESM embedding file not found: {candidate}"
            raise FileNotFoundError(msg)

    if source is None:
        return None

    return extract_esm_features(
        source,
        use_final_layer_only=not use_esm_all_layers,
        expected_length=chain_len,
    )


def process_esm_features(
    data: Tokenized,
    record: Record,
    esm_emb_dir: Path | str | None = None,
    use_esm_all_layers: bool = False,
    max_tokens: int | None = None,
    esm_emb_dim: int = 1280,
    esm_num_layers: int = 33,
    *,
    esm_embeddings: Mapping[str, np.ndarray | mx.array | Path | str] | None = None,
    entity_to_seq: Mapping[int, str] | None = None,
    entity_to_esm_path: Mapping[int, str | Path] | None = None,
    allow_missing_esm: bool = False,
) -> dict[str, np.ndarray]:
    """Build per-token ESM single representation aligned with protein tokens (zeros on ligands)."""
    n_tok = len(data.tokens)
    if use_esm_all_layers:
        esm_full = np.zeros((n_tok, esm_num_layers, esm_emb_dim), dtype=np.float32)
    else:
        esm_full = np.zeros((n_tok, esm_emb_dim), dtype=np.float32)

    emb_dir = Path(esm_emb_dir) if esm_emb_dir is not None else None
    record_chains = record.chains

    for chain in data.structure.chains:
        if int(chain["mol_type"]) != chain_type_ids["PROTEIN"]:
            continue
        chain_name = str(chain["name"]).strip()
        record_chain = next(
            c for c in record_chains if c.chain_name.strip() == chain_name
        )
        chain_token_mask = (data.tokens["asym_id"] == int(chain["asym_id"])) & (
            data.tokens["mol_type"] == chain_type_ids["PROTEIN"]
        )
        if not np.any(chain_token_mask):
            continue

        chain_esm = _resolve_chain_esm(
            chain_name=chain_name,
            entity_id=int(chain["entity_id"]),
            msa_id=record_chain.msa_id,
            chain_len=int(chain["res_num"]),
            entity_to_seq=entity_to_seq,
            entity_to_esm_path=entity_to_esm_path,
            esm_embeddings=esm_embeddings,
            esm_emb_dir=emb_dir,
            use_esm_all_layers=use_esm_all_layers,
        )
        if chain_esm is None:
            if allow_missing_esm:
                continue
            msg = (
                f"No ESM embedding provided for protein chain {chain_name!r} "
                f"(msa_id={record_chain.msa_id!r})"
            )
            raise ValueError(msg)

        if int(chain["res_num"]) != chain_esm.shape[0]:
            msg = (
                f"ESM embedding length ({chain_esm.shape[0]}) does not match "
                f"protein chain {chain_name!r} length ({int(chain['res_num'])})"
            )
            raise ValueError(msg)

        local_res_idxs = data.tokens["res_idx"][chain_token_mask].astype(np.int64)
        esm_full[chain_token_mask] = chain_esm[local_res_idxs]

    s_esm = esm_full
    if max_tokens is not None and s_esm.shape[0] < max_tokens:
        pad_shape = list(s_esm.shape)
        pad_shape[0] = max_tokens - s_esm.shape[0]
        s_esm = np.concatenate([s_esm, np.zeros(pad_shape, dtype=np.float32)], axis=0)

    return {"s_esm": s_esm}


def compute_affinity_token_mask(
    features: Mapping[str, np.ndarray],
    record: Record | None = None,
) -> np.ndarray:
    """Compute ``affinity_token_mask``: ``1.0`` on binder chain, else all ``NONPOLYMER``."""
    if record is not None and record.binder_asym_id is not None:
        return (features["asym_id"] == record.binder_asym_id).astype(np.float32)
    return (features["mol_type"] == chain_type_ids["NONPOLYMER"]).astype(np.float32)


class NessoFeaturizer:
    """Zero-PyTorch orchestrator for token, atom, and ESM feature extraction."""

    def __init__(
        self,
        esm_emb_dir: Path | str | None = None,
        esm_emb_dim: int = 1280,
        esm_num_layers: int = 33,
    ) -> None:
        self.esm_emb_dir = Path(esm_emb_dir) if esm_emb_dir is not None else None
        self.esm_emb_dim = esm_emb_dim
        self.esm_num_layers = esm_num_layers

    def process(
        self,
        tokenized: Tokenized,
        record: Record,
        molecules: Mapping[str, Any],
        random: RandomState | np.random.Generator,
        num_dist_bins: int = 64,
        min_dist: float = 2.0,
        max_dist: float = 22.0,
        use_esm_all_layers: bool = False,
        atoms_per_window_queries: int = 32,
        binder_pocket_conditioned_prop: float = 0.0,
        binder_pocket_cutoff: float = 6.0,
        binder_pocket_sampling_geometric_p: float = 0.0,
        only_ligand_binder_pocket: bool = False,
        max_tokens: int | None = None,
        *,
        esm_embeddings: Mapping[str, np.ndarray | mx.array | Path | str] | None = None,
        entity_to_seq: Mapping[int, str] | None = None,
        entity_to_esm_path: Mapping[int, str | Path] | None = None,
        allow_missing_esm: bool = False,
        augment_ref_pos: bool = True,
        ref_pos_override: np.ndarray | None = None,
        conformer_ids: Mapping[tuple[int, int], int] | None = None,
        aug_rng: np.random.Generator | RandomState | None = None,
    ) -> dict[str, np.ndarray]:
        """Build the 24 core NumPy feature arrays for one ``tokenized`` example."""
        esm_features = process_esm_features(
            tokenized,
            record=record,
            esm_emb_dir=self.esm_emb_dir,
            max_tokens=max_tokens,
            use_esm_all_layers=use_esm_all_layers,
            esm_emb_dim=self.esm_emb_dim,
            esm_num_layers=self.esm_num_layers,
            esm_embeddings=esm_embeddings,
            entity_to_seq=entity_to_seq,
            entity_to_esm_path=entity_to_esm_path,
            allow_missing_esm=allow_missing_esm,
        )
        token_features = process_token_features(
            tokenized,
            max_tokens=max_tokens,
            num_dist_bins=num_dist_bins,
            min_dist=min_dist,
            max_dist=max_dist,
            binder_pocket_conditioned_prop=binder_pocket_conditioned_prop,
            binder_pocket_cutoff=binder_pocket_cutoff,
            binder_pocket_sampling_geometric_p=binder_pocket_sampling_geometric_p,
            only_ligand_binder_pocket=only_ligand_binder_pocket,
        )
        atom_features = process_atom_features(
            tokenized,
            random=random,
            molecules=molecules,
            atoms_per_window_queries=atoms_per_window_queries,
            max_tokens=max_tokens,
            augment_ref_pos=augment_ref_pos,
            ref_pos_override=ref_pos_override,
            conformer_ids=conformer_ids,
            aug_rng=aug_rng,
        )
        atom_features.pop("res_index_to_conf_id")
        return {**esm_features, **token_features, **atom_features}


####################################################################################################
# HIGH-LEVEL IN-MEMORY FEATURIZATION & MLX CONVERSION
####################################################################################################


def _prepare_structure_for_inference(struct: Structure) -> Structure:
    """Apply upstream ``InferenceDataset.__getitem__`` chain compaction & interface setup."""
    compacted = struct.remove_invalid_chains(struct.mask.copy())
    ligand_type = chain_type_ids["NONPOLYMER"]
    if (
        len(compacted.chains) == 2
        and len(compacted.interfaces) == 0
        and int(compacted.chains[-1]["mol_type"]) == ligand_type
    ):
        compacted = replace(compacted, interfaces=np.array([(0, 1)], dtype=Interface))
    return compacted


def _build_molecules_map(
    parsed: ParsedSchema,
    ccd: Mapping[str, Chem.Mol] | None,
) -> dict[str, Chem.Mol]:
    """Assemble ``res_name -> Chem.Mol`` for standard AAs + ligands in memory."""
    molecules: dict[str, Chem.Mol] = {}
    if ccd is not None:
        for aa in STANDARD_AA:
            if aa in ccd:
                molecules[aa] = Chem.Mol(ccd[aa])
    for res_name, mol in parsed.ligand_mols.items():
        molecules.setdefault(res_name, mol)
    return molecules


def featurize_parsed(
    parsed: ParsedSchema,
    *,
    ccd: Mapping[str, Chem.Mol] | None = None,
    esm_embeddings: Mapping[str, np.ndarray | mx.array | Path | str] | None = None,
    esm_emb_dir: Path | str | None = None,
    allow_missing_esm: bool = False,
    use_esm_all_layers: bool = False,
    esm_emb_dim: int = 1280,
    esm_num_layers: int = 33,
    atoms_per_window_queries: int = 32,
    rng_seed: int = 0,
    augment_ref_pos: bool = True,
    ref_pos_override: np.ndarray | None = None,
    conformer_ids: Mapping[tuple[int, int], int] | None = None,
    aug_rng: np.random.Generator | RandomState | None = None,
    include_affinity_mask: bool = True,
) -> dict[str, np.ndarray]:
    """Featurize a :class:`ParsedSchema` into NumPy arrays in memory (zero disk I/O)."""
    structure = _prepare_structure_for_inference(parsed.structure)
    tok_data, tok_bonds = tokenize_structure(structure)
    tokenized = Tokenized(
        tokens=tok_data,
        bonds=tok_bonds,
        structure=structure,
        record=parsed.record,
    )
    molecules = _build_molecules_map(parsed, ccd)
    featurizer = NessoFeaturizer(
        esm_emb_dir=esm_emb_dir,
        esm_emb_dim=esm_emb_dim,
        esm_num_layers=esm_num_layers,
    )
    features = featurizer.process(
        tokenized,
        record=parsed.record,
        molecules=molecules,
        random=RandomState(rng_seed),
        use_esm_all_layers=use_esm_all_layers,
        atoms_per_window_queries=atoms_per_window_queries,
        esm_embeddings=esm_embeddings,
        entity_to_seq=parsed.entity_to_seq,
        entity_to_esm_path=parsed.entity_to_esm,
        allow_missing_esm=allow_missing_esm,
        augment_ref_pos=augment_ref_pos,
        ref_pos_override=ref_pos_override,
        conformer_ids=conformer_ids,
        aug_rng=aug_rng,
    )
    if include_affinity_mask:
        features["affinity_token_mask"] = compute_affinity_token_mask(
            features, parsed.record
        )
    return features


def _open_or_reuse_ccd(
    ccd: Mapping[str, Chem.Mol] | Path | str | None,
    *,
    model_dir: Path | str,
    prefer_sqlite: bool,
) -> tuple[Mapping[str, Chem.Mol], CCDStore | None]:
    if isinstance(ccd, Mapping):
        return ccd, None
    store = open_ccd(ccd, model_dir=model_dir, prefer_sqlite=prefer_sqlite)
    return store, store


def featurize_complex(
    sequence: str,
    smiles: str,
    *,
    ccd: Mapping[str, Chem.Mol] | Path | str | None = None,
    model_dir: Path | str = DEFAULT_MODEL_DIR,
    prefer_sqlite: bool = True,
    esm_embedding: np.ndarray | mx.array | Path | str | None = None,
    esm_emb_dir: Path | str | None = None,
    allow_missing_esm: bool = False,
    ligand_mol: Chem.Mol | Path | str | bytes | None = None,
    record_id: str = "complex",
    etkdg_seed: int | None = 42,
    rng_seed: int = 0,
    augment_ref_pos: bool = True,
    ref_pos_override: np.ndarray | None = None,
    conformer_ids: Mapping[tuple[int, int], int] | None = None,
    aug_rng: np.random.Generator | RandomState | None = None,
    atoms_per_window_queries: int = 32,
    to_mlx_arrays: bool = False,
) -> dict[str, Any]:
    """Direct ``(sequence, smiles)`` featurization for ``nesso-mlx screen`` / ``predict_batch``.

    Accepts a raw amino-acid sequence (or ``.fasta`` path), a SMILES string, an
    optional pre-computed ESM-2 embedding, and optional pre-generated ligand
    conformer / ``ref_pos`` for parity testing.
    """
    ccd_map, owned_store = _open_or_reuse_ccd(
        ccd, model_dir=model_dir, prefer_sqlite=prefer_sqlite
    )
    try:
        parsed = build_protein_ligand_complex(
            sequence,
            smiles,
            ccd_dict=ccd_map,
            record_id=record_id,
            ligand_mol=ligand_mol,
            etkdg_seed=etkdg_seed,
        )
        esm_map: dict[str, np.ndarray | mx.array | Path | str] | None = None
        if esm_embedding is not None:
            seq_str = next(iter(parsed.entity_to_seq.values()))
            msa_id = hashlib.md5(seq_str.encode("utf-8")).hexdigest()
            esm_map = {
                msa_id: esm_embedding,
                seq_str: esm_embedding,
                "A": esm_embedding,
            }

        feats = featurize_parsed(
            parsed,
            ccd=ccd_map,
            esm_embeddings=esm_map,
            esm_emb_dir=esm_emb_dir,
            allow_missing_esm=allow_missing_esm,
            atoms_per_window_queries=atoms_per_window_queries,
            rng_seed=rng_seed,
            augment_ref_pos=augment_ref_pos,
            ref_pos_override=ref_pos_override,
            conformer_ids=conformer_ids,
            aug_rng=aug_rng,
            include_affinity_mask=True,
        )
        return to_mlx(feats) if to_mlx_arrays else feats
    finally:
        if owned_store is not None:
            owned_store.close()


def featurize_yaml(
    yaml_path: Path | str,
    *,
    ccd: Mapping[str, Chem.Mol] | Path | str | None = None,
    model_dir: Path | str = DEFAULT_MODEL_DIR,
    prefer_sqlite: bool = True,
    esm_embeddings: Mapping[str, np.ndarray | mx.array | Path | str] | None = None,
    esm_emb_dir: Path | str | None = None,
    allow_missing_esm: bool = False,
    conformer_mols: Mapping[str, Chem.Mol | Path | str | bytes] | None = None,
    record_id: str | None = None,
    etkdg_seed: int | None = 42,
    rng_seed: int = 0,
    augment_ref_pos: bool = True,
    ref_pos_override: np.ndarray | None = None,
    conformer_ids: Mapping[tuple[int, int], int] | None = None,
    aug_rng: np.random.Generator | RandomState | None = None,
    atoms_per_window_queries: int = 32,
    to_mlx_arrays: bool = False,
) -> tuple[dict[str, Any], Record]:
    """Parse and featurize a Boltz-2-style YAML file in memory."""
    ccd_map, owned_store = _open_or_reuse_ccd(
        ccd, model_dir=model_dir, prefer_sqlite=prefer_sqlite
    )
    try:
        parsed = parse_yaml_full(
            yaml_path,
            ccd_dict=ccd_map,
            model_dir=model_dir,
            record_id=record_id,
            conformer_mols=conformer_mols,
            etkdg_seed=etkdg_seed,
        )
        feats = featurize_parsed(
            parsed,
            ccd=ccd_map,
            esm_embeddings=esm_embeddings,
            esm_emb_dir=esm_emb_dir,
            allow_missing_esm=allow_missing_esm,
            atoms_per_window_queries=atoms_per_window_queries,
            rng_seed=rng_seed,
            augment_ref_pos=augment_ref_pos,
            ref_pos_override=ref_pos_override,
            conformer_ids=conformer_ids,
            aug_rng=aug_rng,
            include_affinity_mask=True,
        )
        out: dict[str, Any] = to_mlx(feats) if to_mlx_arrays else feats
        return out, parsed.record
    finally:
        if owned_store is not None:
            owned_store.close()


def to_mlx(
    feature_dict: Mapping[str, Any],
    *,
    add_batch_dim: bool = True,
) -> dict[str, mx.array]:
    """Convert a NumPy feature dict to MLX arrays matching the frozen M0 contract.

    - Integer keys (``token_index``, ``residue_index``, ``asym_id``,
      ``entity_id``, ``sym_id``, ``mol_type``, ``type_bonds``, ``ref_chirality``,
      ``ref_hybridization``, ``ref_space_uid``) are cast to ``mx.int32``.
    - Float & one-hot/mask keys (``s_esm``, ``res_type``, ``token_bonds``,
      ``token_pad_mask``, ``token_disto_mask``, ``affinity_token_mask``,
      ``pocket_feature``, ``ref_pos``, ``ref_element``, ``ref_atom_name_chars``,
      ``ref_charge``, ``atom_pad_mask``, ``atom_to_token``,
      ``atom_resolved_mask``, ``coords``) are cast to ``mx.float32``.
    - Non-tensor metadata keys (``record``, ``record_id``, ``exception``) are
      skipped.
    - When ``add_batch_dim=True`` (default), prepends leading batch dimension
      ``B=1`` to each tensor.
    """
    mlx_core = _import_mlx()
    out: dict[str, mx.array] = {}
    for key, val in feature_dict.items():
        if key in METADATA_KEYS or val is None:
            continue
        if isinstance(val, mlx_core.array):
            arr = val
        elif isinstance(val, np.ndarray):
            arr = mlx_core.array(val)
        else:
            continue

        if key in INT32_FEATURE_KEYS:
            arr = arr.astype(mlx_core.int32)
        elif key in FLOAT32_FEATURE_KEYS:
            arr = arr.astype(mlx_core.float32)

        if add_batch_dim:
            arr = mlx_core.expand_dims(arr, axis=0)

        out[key] = arr
    return out
