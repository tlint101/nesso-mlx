# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 nesso-mlx contributors
# Adapted from recursionpharma/nesso (Apache-2.0) for Apple MLX.

"""Direct ``.safetensors`` weight sanitization and strict loading for ``Nesso``."""

from __future__ import annotations

import re
from collections.abc import Mapping
from pathlib import Path

import mlx.core as mx
from mlx import nn
from mlx.utils import tree_flatten

_STRIP_PREFIXES = ("model.", "_orig_mod.")

# Upstream PyTorch DiffusionTransformerLayer exposes both
# `self.output_projection_linear` and `self.output_projection = Sequential(self.output_projection_linear, Sigmoid())`.
# `safetensors` serializes both keys with bitwise-identical tensors (6 duplicates across layers 0..2).
_ALIAS_SUFFIX_RE = re.compile(
    r"^(?P<prefix>.+\.diffusion_transformer\.layers\.\d+)\.output_projection_linear\.(?P<param>weight|bias)$"
)

# Named LayerNorm parameter parent segments across the Nesso-1 hierarchy.
_LAYERNORM_PARENT_NAMES = frozenset(
    {
        "norm",
        "norm_in",
        "norm_out",
        "layer_norm",
        "z_norm",
        "s_norm",
        "a_norm",
        "post_lnorm",
    }
)

# Sequential indices that correspond strictly to LayerNorm layers in Nesso-1.
_SEQUENTIAL_LAYERNORM_PATTERNS = (
    ".esm_mlp.0.",
    ".atom_enc_proj_z.0.",
    ".dim_pairwise_init_proj.0.",
    ".esm_proj.0.",
    ".s_to_c_trans.0.",
    ".z_to_p_trans.0.",
    ".proj_z.0.",
)

# Prefixes that must always remain in fp32 even under bf16/fp16 compute precision.
# Keeping embedder/ESM/trunk-init projections (<1% of FLOPs, matching upstream
# AtomEncoder autocast=False) alongside distogram_head, affinity ensemble, and
# Pairformer SwiGLU transition_z MLPs (which write quadratic gated deltas directly
# into the |z| ~ 6,132 residual stream across 48x6 blocks) in fp32 keeps AMP bf16
# affinity drift <= 5e-3 (and eliminates fp16 SwiGLU overflow) while all heavy
# O(N^3) TriangleAttention and TriangleMultiplication projections run in compute_dtype.
_FP32_PROTECTED_PREFIXES = (
    "distogram_head.",
    "affinity_module.",
    "affinity_module2.",
    "input_embedder.",
    "rel_pos.",
    "z_init_1.",
    "z_init_2.",
    "token_bonds.",
    "token_bonds_type.",
    "z_recycle.",
    "esm_module.",
)

# Sub-module segments kept in fp32 across Pairformer layers under mixed precision.
_FP32_PROTECTED_SUBMODULES = (".transition_z.",)


def _strip_framework_prefixes(key: str) -> str:
    """Strip common PyTorch/Lightning/compile wrapper prefixes from a weight key."""
    cleaned = key
    changed = True
    while changed:
        changed = False
        for prefix in _STRIP_PREFIXES:
            if cleaned.startswith(prefix):
                cleaned = cleaned[len(prefix) :]
                changed = True
    return cleaned


def is_fp32_protected_key(key: str) -> bool:
    """Return True if a parameter must stay in ``fp32`` under mixed precision.

    Keeps all ``LayerNorm`` parameters, ``distogram_head``, ``affinity_module``,
    ``affinity_module2``, embedder/init/ESM projections, Pairformer SwiGLU
    ``transition_z`` MLPs, and optional ESM layer-mix weights in ``fp32``.
    """
    if key.startswith(_FP32_PROTECTED_PREFIXES):
        return True
    if key.endswith(".esm_layer_weights") or key == "esm_layer_weights":
        return True

    padded_key = f".{key}"
    if any(seg in padded_key for seg in _FP32_PROTECTED_SUBMODULES):
        return True

    parts = key.split(".")
    if (
        len(parts) >= 2
        and parts[-1] in {"weight", "bias"}
        and parts[-2] in _LAYERNORM_PARENT_NAMES
    ):
        return True

    return any(pattern in padded_key for pattern in _SEQUENTIAL_LAYERNORM_PATTERNS)


def sanitize_nesso_weights(
    raw_weights: Mapping[str, mx.array],
    *,
    compute_dtype: mx.Dtype = mx.float32,
    verify_aliases: bool = True,
) -> dict[str, mx.array]:
    """Sanitize raw Nesso-1 ``.safetensors`` weights for MLX ``strict=True`` loading.

    Steps:
    1. Strip framework prefixes (``model.``, ``_orig_mod.``) if present.
    2. Deduplicate the 6 bitwise-identical aliased ``output_projection_linear.{weight,bias}``
       tensors in ``diffusion_transformer.layers.{0..2}`` against their canonical
       ``output_projection.0.{weight,bias}`` siblings (verifying exact equality when
       ``verify_aliases=True``).
    3. Cast floating-point compute weights to ``compute_dtype`` while keeping
       ``LayerNorm``, ``distogram_head``, ``affinity_module``, ``affinity_module2``,
       and optional ``esm_layer_weights`` strictly in ``mx.float32``.
    """
    normalized: dict[str, mx.array] = {}
    for raw_key, tensor in raw_weights.items():
        key = _strip_framework_prefixes(raw_key)
        if key in normalized:
            raise ValueError(
                f"Duplicate weight key after prefix normalization: {key!r}"
            )
        normalized[key] = tensor

    sanitized: dict[str, mx.array] = {}
    for key, tensor in normalized.items():
        alias_match = _ALIAS_SUFFIX_RE.match(key)
        if alias_match is not None:
            canonical_key = (
                f"{alias_match.group('prefix')}.output_projection.0."
                f"{alias_match.group('param')}"
            )
            if canonical_key in normalized:
                if verify_aliases:
                    canonical_tensor = normalized[canonical_key]
                    if tensor.shape != canonical_tensor.shape or not bool(
                        mx.array_equal(tensor, canonical_tensor).item()
                    ):
                        raise ValueError(
                            f"Aliased key {key!r} does not match canonical key "
                            f"{canonical_key!r}."
                        )
                continue
            key = canonical_key

        if mx.issubdtype(tensor.dtype, mx.floating):
            target_dtype = mx.float32 if is_fp32_protected_key(key) else compute_dtype
            if tensor.dtype != target_dtype:
                tensor = tensor.astype(target_dtype)

        sanitized[key] = tensor

    return sanitized


def validate_weight_keys(
    model: nn.Module,
    weights: Mapping[str, mx.array],
    *,
    strict: bool = True,
) -> tuple[list[str], list[str]]:
    """Validate weight keys and shapes against an MLX module's parameter tree.

    Returns ``(missing_keys, unexpected_keys)``. Raises ``ValueError`` when
    ``strict=True`` and keys are missing/unexpected, or whenever any matched
    tensor has a mismatched shape.
    """
    expected: dict[str, mx.array] = dict(tree_flatten(model.parameters()))
    expected_keys = set(expected.keys())
    provided_keys = set(weights.keys())

    missing = sorted(expected_keys - provided_keys)
    unexpected = sorted(provided_keys - expected_keys)

    shape_errors: list[str] = []
    for key in sorted(expected_keys & provided_keys):
        exp_shape = tuple(expected[key].shape)
        got_shape = tuple(weights[key].shape)
        if exp_shape != got_shape:
            shape_errors.append(f"{key}: expected {exp_shape}, got {got_shape}")

    if shape_errors:
        preview = "; ".join(shape_errors[:10])
        raise ValueError(
            f"Weight shape mismatch ({len(shape_errors)} tensor(s)): {preview}"
        )

    if strict and (missing or unexpected):
        parts: list[str] = []
        if missing:
            parts.append(f"missing {len(missing)} key(s): {missing[:10]}")
        if unexpected:
            parts.append(f"unexpected {len(unexpected)} key(s): {unexpected[:10]}")
        raise ValueError(f"Strict weight loading failed ({'; '.join(parts)}).")

    return missing, unexpected


def load_nesso_weights(
    model: nn.Module,
    weights_path: str | Path,
    *,
    compute_dtype: mx.Dtype = mx.float32,
    strict: bool = True,
    verify_aliases: bool = True,
) -> dict[str, mx.array]:
    """Load, sanitize, validate, and apply ``model.safetensors`` weights onto ``model``."""
    path = Path(weights_path)
    if not path.is_file():
        raise FileNotFoundError(f"Missing weights file: {path}")

    loaded = mx.load(str(path))
    if not isinstance(loaded, dict):
        raise TypeError(
            f"Expected safetensors weight dictionary from {path}, got {type(loaded).__name__}"
        )

    sanitized = sanitize_nesso_weights(
        loaded,
        compute_dtype=compute_dtype,
        verify_aliases=verify_aliases,
    )
    validate_weight_keys(model, sanitized, strict=strict)
    model.load_weights(list(sanitized.items()), strict=strict)
    mx.eval(model.parameters())
    return sanitized


__all__ = [
    "is_fp32_protected_key",
    "load_nesso_weights",
    "sanitize_nesso_weights",
    "validate_weight_keys",
]
