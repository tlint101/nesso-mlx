# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 nesso-mlx contributors

"""Pure-MLX ``Nesso`` model architecture, weight loading, and inference primitives."""

from __future__ import annotations

from nesso_mlx.model.affinity import (
    AffinityHeadsTransformer,
    AffinityModule,
    PairwiseConditioning,
    aggregate_affinity_ensemble,
)
from nesso_mlx.model.config import (
    AffinityModelConfig,
    AffinityTransformerConfig,
    EmbedderConfig,
    ESMModuleConfig,
    NessoConfig,
    PairformerConfig,
    PredictConfig,
)
from nesso_mlx.model.cropping import (
    crop_feats_by_indices,
    crop_pair_tensor,
    crop_trunk_state_and_release,
    get_pocket_mask,
    select_pocket_token_indices,
    select_refine_indices,
)
from nesso_mlx.model.distogram import (
    compute_all_distogram_entropies,
    compute_distogram_entropy,
    compute_distogram_logits,
    compute_expected_distance,
    distogram_bin_centers,
)
from nesso_mlx.model.input_embedder import (
    AdaLN,
    AtomAttentionEncoder,
    AtomEncoder,
    AtomTransformer,
    AttentionPairBias,
    ConditionedTransitionBlock,
    DiffusionTransformer,
    DiffusionTransformerLayer,
    ESMModule,
    FP32LayerNorm,
    InputEmbedder,
    RelativePositionEncoder,
    SwiGLU,
)
from nesso_mlx.model.nesso import AffinityPrediction, Nesso
from nesso_mlx.model.pairformer import (
    PairformerNoSeqLayer,
    PairformerNoSeqModule,
    PairTransition,
    Transition,
    TriangleAttention,
    TriangleAttentionEndingNode,
    TriangleAttentionMHA,
    TriangleAttentionStartingNode,
    TriangleMultiplicationIncoming,
    TriangleMultiplicationOutgoing,
)
from nesso_mlx.model.recycling import apply_z_recycle, run_recycle_iteration
from nesso_mlx.model.weights import (
    is_fp32_protected_key,
    load_nesso_weights,
    sanitize_nesso_weights,
    validate_weight_keys,
)

__all__ = [
    "AdaLN",
    "AffinityHeadsTransformer",
    "AffinityModelConfig",
    "AffinityModule",
    "AffinityPrediction",
    "AffinityTransformerConfig",
    "AtomAttentionEncoder",
    "AtomEncoder",
    "AtomTransformer",
    "AttentionPairBias",
    "ConditionedTransitionBlock",
    "DiffusionTransformer",
    "DiffusionTransformerLayer",
    "ESMModule",
    "ESMModuleConfig",
    "EmbedderConfig",
    "FP32LayerNorm",
    "InputEmbedder",
    "Nesso",
    "NessoConfig",
    "PairTransition",
    "PairformerConfig",
    "PairformerNoSeqLayer",
    "PairformerNoSeqModule",
    "PairwiseConditioning",
    "PredictConfig",
    "RelativePositionEncoder",
    "SwiGLU",
    "Transition",
    "TriangleAttention",
    "TriangleAttentionEndingNode",
    "TriangleAttentionMHA",
    "TriangleAttentionStartingNode",
    "TriangleMultiplicationIncoming",
    "TriangleMultiplicationOutgoing",
    "aggregate_affinity_ensemble",
    "apply_z_recycle",
    "compute_all_distogram_entropies",
    "compute_distogram_entropy",
    "compute_distogram_logits",
    "compute_expected_distance",
    "crop_feats_by_indices",
    "crop_pair_tensor",
    "crop_trunk_state_and_release",
    "distogram_bin_centers",
    "get_pocket_mask",
    "is_fp32_protected_key",
    "load_nesso_weights",
    "run_recycle_iteration",
    "sanitize_nesso_weights",
    "select_pocket_token_indices",
    "select_refine_indices",
    "validate_weight_keys",
]
