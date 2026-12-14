# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 nesso-mlx contributors
# Adapted from recursionpharma/nesso (Apache-2.0) for Apple MLX.

"""Typed configuration dataclasses parsed from Nesso-1 ``hparams.json``."""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

# Upstream Nesso / Boltz-2 vocabulary & chain-type constants (frozen M0 contract)
CHAIN_TYPE_PROTEIN = 0
CHAIN_TYPE_DNA = 1
CHAIN_TYPE_RNA = 2
CHAIN_TYPE_NONPOLYMER = 3

NUM_TOKENS = 33
NUM_BOND_TYPES = 6
MIN_DIST = 2.0

# Phase 1 default row-chunk size for TriangleAttention (prevents head_dim=32 O(H N^3) OOM)
DEFAULT_CHUNK_SIZE_TRI_ATTN = 32
SMALL_N_CHUNK_SIZE_TRI_ATTN = 64
SMALL_N_THRESHOLD = 128


@dataclass(frozen=True)
class EmbedderConfig:
    """Configuration for ``InputEmbedder`` / ``AtomEncoder`` / ``AtomAttentionEncoder``."""

    atom_encoder_depth: int = 3
    atom_encoder_heads: int = 4
    add_additional_atom_features: bool = True
    pocket_conditioning: bool = False
    activation_checkpointing: bool = False
    add_cyclic_flag: bool = False
    add_mol_type_feat: bool = False
    use_no_atom_char: bool = False

    @classmethod
    def from_dict(cls, data: Mapping[str, Any] | None) -> EmbedderConfig:
        raw = dict(data or {})
        return cls(
            atom_encoder_depth=int(raw.get("atom_encoder_depth", 3)),
            atom_encoder_heads=int(raw.get("atom_encoder_heads", 4)),
            add_additional_atom_features=bool(
                raw.get("add_additional_atom_features", True)
            ),
            pocket_conditioning=bool(raw.get("pocket_conditioning", False)),
            activation_checkpointing=bool(raw.get("activation_checkpointing", False)),
            add_cyclic_flag=bool(raw.get("add_cyclic_flag", False)),
            add_mol_type_feat=bool(raw.get("add_mol_type_feat", False)),
            use_no_atom_char=bool(raw.get("use_no_atom_char", False)),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "atom_encoder_depth": self.atom_encoder_depth,
            "atom_encoder_heads": self.atom_encoder_heads,
            "add_additional_atom_features": self.add_additional_atom_features,
            "pocket_conditioning": self.pocket_conditioning,
            "activation_checkpointing": self.activation_checkpointing,
            "add_cyclic_flag": self.add_cyclic_flag,
            "add_mol_type_feat": self.add_mol_type_feat,
            "use_no_atom_char": self.use_no_atom_char,
        }


@dataclass(frozen=True)
class ESMModuleConfig:
    """Configuration for ``ESMModule``."""

    esm_embed_dim: int = 1280
    esm_num_layers: int = 34
    use_esm_all_layers: bool = False
    dropout: float = 0.05

    @classmethod
    def from_dict(cls, data: Mapping[str, Any] | None) -> ESMModuleConfig:
        raw = dict(data or {})
        return cls(
            esm_embed_dim=int(raw.get("esm_embed_dim", 1280)),
            esm_num_layers=int(raw.get("esm_num_layers", 34)),
            use_esm_all_layers=bool(raw.get("use_esm_all_layers", False)),
            dropout=float(raw.get("dropout", 0.05)),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "esm_embed_dim": self.esm_embed_dim,
            "esm_num_layers": self.esm_num_layers,
            "use_esm_all_layers": self.use_esm_all_layers,
            "dropout": self.dropout,
        }


@dataclass(frozen=True)
class PairformerConfig:
    """Configuration for ``PairformerNoSeqModule``."""

    num_blocks: int = 48
    pairwise_head_width: int = 32
    pairwise_num_heads: int = 4
    dropout: float = 0.25
    post_layer_norm: bool = False
    activation_checkpointing: bool = False

    @classmethod
    def from_dict(cls, data: Mapping[str, Any] | None) -> PairformerConfig:
        raw = dict(data or {})
        return cls(
            num_blocks=int(raw.get("num_blocks", 48)),
            pairwise_head_width=int(raw.get("pairwise_head_width", 32)),
            pairwise_num_heads=int(raw.get("pairwise_num_heads", 4)),
            dropout=float(raw.get("dropout", 0.25)),
            post_layer_norm=bool(raw.get("post_layer_norm", False)),
            activation_checkpointing=bool(raw.get("activation_checkpointing", False)),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "num_blocks": self.num_blocks,
            "pairwise_head_width": self.pairwise_head_width,
            "pairwise_num_heads": self.pairwise_num_heads,
            "dropout": self.dropout,
            "post_layer_norm": self.post_layer_norm,
            "activation_checkpointing": self.activation_checkpointing,
        }


@dataclass(frozen=True)
class AffinityTransformerConfig:
    """Configuration block carried inside ``affinity_model_args.transformer_args``."""

    token_s: int = 384
    num_blocks: int = 2
    num_heads: int = 4
    classification_head: bool = True
    activation_checkpointing: bool = False

    @classmethod
    def from_dict(cls, data: Mapping[str, Any] | None) -> AffinityTransformerConfig:
        raw = dict(data or {})
        return cls(
            token_s=int(raw.get("token_s", 384)),
            num_blocks=int(raw.get("num_blocks", 2)),
            num_heads=int(raw.get("num_heads", 4)),
            classification_head=bool(raw.get("classification_head", True)),
            activation_checkpointing=bool(raw.get("activation_checkpointing", False)),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "token_s": self.token_s,
            "num_blocks": self.num_blocks,
            "num_heads": self.num_heads,
            "classification_head": self.classification_head,
            "activation_checkpointing": self.activation_checkpointing,
        }


@dataclass(frozen=True)
class AffinityModelConfig:
    """Configuration for a single ``AffinityModule`` ensemble member."""

    esm_embed_dim: int = 1280
    pairformer_args: PairformerConfig = field(
        default_factory=lambda: PairformerConfig(
            num_blocks=8,
            pairwise_head_width=32,
            pairwise_num_heads=4,
            dropout=0.1,
            post_layer_norm=False,
        )
    )
    transformer_args: AffinityTransformerConfig = field(
        default_factory=AffinityTransformerConfig
    )
    num_dist_bins: int = 64
    max_dist: float = 22.0

    @classmethod
    def from_dict(
        cls,
        data: Mapping[str, Any] | None,
        *,
        default_num_dist_bins: int = 64,
        default_max_dist: float = 22.0,
    ) -> AffinityModelConfig:
        raw = dict(data or {})
        pf_raw = raw.get("pairformer_args")
        if pf_raw is None:
            pf_cfg = PairformerConfig(
                num_blocks=8,
                pairwise_head_width=32,
                pairwise_num_heads=4,
                dropout=0.1,
                post_layer_norm=False,
            )
        else:
            pf_cfg = PairformerConfig.from_dict(pf_raw)
        return cls(
            esm_embed_dim=int(raw.get("esm_embed_dim", 1280)),
            pairformer_args=pf_cfg,
            transformer_args=AffinityTransformerConfig.from_dict(
                raw.get("transformer_args")
            ),
            num_dist_bins=int(raw.get("num_dist_bins", default_num_dist_bins)),
            max_dist=float(raw.get("max_dist", default_max_dist)),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "esm_embed_dim": self.esm_embed_dim,
            "pairformer_args": self.pairformer_args.to_dict(),
            "transformer_args": self.transformer_args.to_dict(),
            "num_dist_bins": self.num_dist_bins,
            "max_dist": self.max_dist,
        }


@dataclass(frozen=True)
class PredictConfig:
    """Inference-time recycling and pocket-cropping defaults.

    Matches upstream ``hparams.json`` ``predict_args`` combined with upstream CLI
    defaults (``refine_protein_inference=True``, ``refine_protein_cutoff=22.0``,
    ``refine_protein_tokens_budget=256``, ``affinity_protein_cutoff=15.0``).
    """

    recycling_steps: int = 5
    pose_protein_cutoff: float = 15.0
    affinity_protein_cutoff: float = 15.0
    refine_protein_inference: bool = True
    refine_protein_cutoff: float = 22.0
    refine_protein_tokens_budget: int = 256
    save_metadata: bool = False

    @classmethod
    def from_dict(cls, data: Mapping[str, Any] | None) -> PredictConfig:
        raw = dict(data or {})
        return cls(
            recycling_steps=int(raw.get("recycling_steps", 5)),
            pose_protein_cutoff=float(raw.get("pose_protein_cutoff", 15.0)),
            affinity_protein_cutoff=float(raw.get("affinity_protein_cutoff", 15.0)),
            refine_protein_inference=bool(raw.get("refine_protein_inference", True)),
            refine_protein_cutoff=float(raw.get("refine_protein_cutoff", 22.0)),
            refine_protein_tokens_budget=int(
                raw.get("refine_protein_tokens_budget", 256)
            ),
            save_metadata=bool(raw.get("save_metadata", False)),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "recycling_steps": self.recycling_steps,
            "pose_protein_cutoff": self.pose_protein_cutoff,
            "affinity_protein_cutoff": self.affinity_protein_cutoff,
            "refine_protein_inference": self.refine_protein_inference,
            "refine_protein_cutoff": self.refine_protein_cutoff,
            "refine_protein_tokens_budget": self.refine_protein_tokens_budget,
            "save_metadata": self.save_metadata,
        }


@dataclass(frozen=True)
class NessoConfig:
    """Full typed configuration for ``Nesso``, parsed from ``hparams.json``."""

    atom_s: int = 128
    atom_z: int = 16
    token_s: int = 384
    token_z: int = 128
    atom_feature_dim: int = 390
    atoms_per_window_queries: int = 32
    atoms_per_window_keys: int = 128
    num_dist_bins: int = 64
    max_dist: float = 22.0
    min_dist: float = MIN_DIST
    affinity_prediction: bool = True
    use_kernels: bool = False
    embedder_args: EmbedderConfig = field(default_factory=EmbedderConfig)
    esm_module_args: ESMModuleConfig = field(default_factory=ESMModuleConfig)
    pairformer_model_args: PairformerConfig = field(default_factory=PairformerConfig)
    affinity_model_args: AffinityModelConfig = field(
        default_factory=AffinityModelConfig
    )
    affinity_model_args2: AffinityModelConfig | None = None
    predict_args: PredictConfig = field(default_factory=PredictConfig)

    @property
    def effective_affinity_model_args2(self) -> AffinityModelConfig:
        """Second ensemble member config (falls back to member 1 when omitted)."""
        return (
            self.affinity_model_args2
            if self.affinity_model_args2 is not None
            else self.affinity_model_args
        )

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> NessoConfig:
        """Construct ``NessoConfig`` from a parsed ``hparams.json`` mapping."""
        num_dist_bins = int(data.get("num_dist_bins", 64))
        max_dist = float(data.get("max_dist", 22.0))

        aff1 = AffinityModelConfig.from_dict(
            data.get("affinity_model_args"),
            default_num_dist_bins=num_dist_bins,
            default_max_dist=max_dist,
        )
        aff2_raw = data.get("affinity_model_args2")
        aff2 = (
            AffinityModelConfig.from_dict(
                aff2_raw,
                default_num_dist_bins=num_dist_bins,
                default_max_dist=max_dist,
            )
            if aff2_raw is not None
            else None
        )

        return cls(
            atom_s=int(data.get("atom_s", 128)),
            atom_z=int(data.get("atom_z", 16)),
            token_s=int(data.get("token_s", 384)),
            token_z=int(data.get("token_z", 128)),
            atom_feature_dim=int(data.get("atom_feature_dim", 390)),
            atoms_per_window_queries=int(data.get("atoms_per_window_queries", 32)),
            atoms_per_window_keys=int(data.get("atoms_per_window_keys", 128)),
            num_dist_bins=num_dist_bins,
            max_dist=max_dist,
            min_dist=float(data.get("min_dist", MIN_DIST)),
            affinity_prediction=bool(data.get("affinity_prediction", True)),
            use_kernels=bool(data.get("use_kernels", False)),
            embedder_args=EmbedderConfig.from_dict(data.get("embedder_args")),
            esm_module_args=ESMModuleConfig.from_dict(data.get("esm_module_args")),
            pairformer_model_args=PairformerConfig.from_dict(
                data.get("pairformer_model_args")
            ),
            affinity_model_args=aff1,
            affinity_model_args2=aff2,
            predict_args=PredictConfig.from_dict(data.get("predict_args")),
        )

    @classmethod
    def from_json(cls, path: str | Path) -> NessoConfig:
        """Load ``NessoConfig`` from a ``hparams.json`` file."""
        hparams_path = Path(path)
        if not hparams_path.is_file():
            raise FileNotFoundError(f"Missing hyperparameters file: {hparams_path}")
        with hparams_path.open("r", encoding="utf-8") as handle:
            raw = json.load(handle)
        if not isinstance(raw, Mapping):
            raise TypeError(
                f"Expected JSON object in {hparams_path}, got {type(raw).__name__}"
            )
        return cls.from_dict(raw)

    def to_dict(self) -> dict[str, Any]:
        """Serialize configuration back into an upstream-compatible dictionary."""
        return {
            "atom_s": self.atom_s,
            "atom_z": self.atom_z,
            "token_s": self.token_s,
            "token_z": self.token_z,
            "atom_feature_dim": self.atom_feature_dim,
            "atoms_per_window_queries": self.atoms_per_window_queries,
            "atoms_per_window_keys": self.atoms_per_window_keys,
            "num_dist_bins": self.num_dist_bins,
            "max_dist": self.max_dist,
            "min_dist": self.min_dist,
            "affinity_prediction": self.affinity_prediction,
            "use_kernels": self.use_kernels,
            "embedder_args": self.embedder_args.to_dict(),
            "esm_module_args": self.esm_module_args.to_dict(),
            "pairformer_model_args": self.pairformer_model_args.to_dict(),
            "affinity_model_args": self.affinity_model_args.to_dict(),
            "affinity_model_args2": self.effective_affinity_model_args2.to_dict(),
            "predict_args": self.predict_args.to_dict(),
        }


__all__ = [
    "CHAIN_TYPE_DNA",
    "CHAIN_TYPE_NONPOLYMER",
    "CHAIN_TYPE_PROTEIN",
    "CHAIN_TYPE_RNA",
    "DEFAULT_CHUNK_SIZE_TRI_ATTN",
    "MIN_DIST",
    "NUM_BOND_TYPES",
    "NUM_TOKENS",
    "SMALL_N_CHUNK_SIZE_TRI_ATTN",
    "SMALL_N_THRESHOLD",
    "AffinityModelConfig",
    "AffinityTransformerConfig",
    "ESMModuleConfig",
    "EmbedderConfig",
    "NessoConfig",
    "PairformerConfig",
    "PredictConfig",
]
