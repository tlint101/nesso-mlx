# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 nesso-mlx contributors
# Adapted from recursionpharma/nesso (Apache-2.0) for Apple MLX.
# Portions adapted from Boltz-2 (MIT) and AlphaFold3-PyTorch (MIT).

"""Two-member ``fp32`` affinity readout ensemble and binary binder classifier."""

from __future__ import annotations

from collections.abc import Mapping

import mlx.core as mx
from mlx import nn

from nesso_mlx.model.config import (
    CHAIN_TYPE_PROTEIN,
    AffinityModelConfig,
)
from nesso_mlx.model.input_embedder import FP32LayerNorm, _apply_layers
from nesso_mlx.model.pairformer import PairformerNoSeqModule, Transition


class PairwiseConditioning(nn.Module):
    """Condition pairwise representations on projected distogram probabilities (Algorithm 21)."""

    def __init__(
        self,
        token_z: int,
        dim_token_rel_pos_feats: int,
        num_transitions: int = 2,
        transition_expansion_factor: int = 2,
    ) -> None:
        super().__init__()
        combined = token_z + dim_token_rel_pos_feats
        self.dim_pairwise_init_proj: list[nn.Module] = [
            FP32LayerNorm(combined),
            nn.Linear(combined, token_z, bias=False),
        ]
        self.transitions: list[Transition] = [
            Transition(dim=token_z, hidden=transition_expansion_factor * token_z)
            for _ in range(num_transitions)
        ]

    def __call__(
        self,
        z_trunk: mx.array,
        token_rel_pos_feats: mx.array,
    ) -> mx.array:
        z = mx.concatenate([z_trunk, token_rel_pos_feats], axis=-1)
        z = _apply_layers(self.dim_pairwise_init_proj, z)
        for transition in self.transitions:
            z = transition(z) + z
        return z


class AffinityHeadsTransformer(nn.Module):
    """Masked cross-pair mean pooling and affinity regression + binary binder MLPs.

    Matches ``nesso.model.modules.affinity.AffinityHeadsTransformer`` verbatim.
    """

    def __init__(
        self,
        token_z: int,
        hidden_dim: int,
        classification_head: bool = True,
    ) -> None:
        super().__init__()
        self.affinity_out_mlp: list[nn.Module] = [
            nn.Linear(token_z, token_z, bias=True),
            nn.ReLU(),
            nn.Linear(token_z, hidden_dim, bias=True),
            nn.ReLU(),
        ]
        self.to_affinity_pred_value: list[nn.Module] = [
            nn.Linear(hidden_dim, hidden_dim, bias=True),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim, bias=True),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1, bias=True),
        ]
        self.to_affinity_pred_score: list[nn.Module] = [
            nn.Linear(hidden_dim, hidden_dim, bias=True),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim, bias=True),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1, bias=True),
        ]
        self.to_affinity_logits_binary = nn.Linear(1, 1, bias=True)

    def __call__(
        self,
        z: mx.array,
        feats: Mapping[str, mx.array],
    ) -> dict[str, mx.array]:
        z_f = z.astype(mx.float32)
        pad_token_mask = feats["token_pad_mask"].astype(mx.float32)[..., None]
        rec_mask = (feats["mol_type"] == CHAIN_TYPE_PROTEIN).astype(mx.float32)[
            ..., None
        ] * pad_token_mask
        lig_mask = (
            feats["affinity_token_mask"].astype(mx.float32)[..., None] * pad_token_mask
        )

        n_tokens = lig_mask.shape[1]
        off_diag = 1.0 - mx.eye(n_tokens, dtype=mx.float32)[None, :, :, None]
        cross_pair_mask = (
            lig_mask[:, :, None, :] * rec_mask[:, None, :, :]
            + rec_mask[:, :, None, :] * lig_mask[:, None, :, :]
            + lig_mask[:, :, None, :] * lig_mask[:, None, :, :]
        ) * off_diag

        g = mx.sum(z_f * cross_pair_mask, axis=(1, 2)) / (
            mx.sum(cross_pair_mask, axis=(1, 2)) + 1e-7
        )
        g = _apply_layers(self.affinity_out_mlp, g)
        affinity_pred_value = _apply_layers(self.to_affinity_pred_value, g).reshape(
            -1, 1
        )
        affinity_pred_score = _apply_layers(self.to_affinity_pred_score, g).reshape(
            -1, 1
        )
        affinity_logits_binary = self.to_affinity_logits_binary(
            affinity_pred_score
        ).reshape(-1, 1)

        return {
            "affinity_pred_value": affinity_pred_value,
            "affinity_repr": g,
            "affinity_logits_binary": affinity_logits_binary,
        }


class AffinityModule(nn.Module):
    """Single ``fp32`` affinity ensemble member (8-block Pairformer + readout heads)."""

    def __init__(
        self,
        token_s: int,
        token_z: int,
        config: AffinityModelConfig,
    ) -> None:
        super().__init__()
        self.distogram_proj = nn.Linear(config.num_dist_bins, token_z, bias=False)
        self.esm_proj: list[nn.Module] = [
            FP32LayerNorm(config.esm_embed_dim),
            nn.Linear(config.esm_embed_dim, token_s, bias=True),
            nn.ReLU(),
            nn.Linear(token_s, token_s, bias=True),
        ]
        self.z_norm = FP32LayerNorm(token_z)
        self.z_linear = nn.Linear(token_z, token_z, bias=False)
        self.s_to_z_prod_in1 = nn.Linear(token_s, token_z, bias=False)
        self.s_to_z_prod_in2 = nn.Linear(token_s, token_z, bias=False)
        self.pairwise_conditioner = PairwiseConditioning(
            token_z=token_z,
            dim_token_rel_pos_feats=token_z,
            num_transitions=2,
        )
        pf = config.pairformer_args
        self.pairformer_stack = PairformerNoSeqModule(
            token_z=token_z,
            num_blocks=pf.num_blocks,
            dropout=pf.dropout,
            pairwise_head_width=pf.pairwise_head_width,
            pairwise_num_heads=pf.pairwise_num_heads,
            post_layer_norm=pf.post_layer_norm,
            activation_checkpointing=pf.activation_checkpointing,
        )
        self.affinity_heads = AffinityHeadsTransformer(
            token_z=token_z,
            hidden_dim=token_s,
            classification_head=config.transformer_args.classification_head,
        )

    def project_esm(self, s_esm: mx.array) -> mx.array:
        """Project raw ESM-2 token embeddings into ``token_s`` in ``fp32`` (ligand-independent)."""
        return _apply_layers(self.esm_proj, s_esm.astype(mx.float32))

    def __call__(
        self,
        s_inputs: mx.array,
        z: mx.array,
        pdistogram: mx.array,
        feats: Mapping[str, mx.array],
        use_kernels: bool = False,
        chunk_size_tri_attn: int | None = None,
        *,
        s_esm_proj: mx.array | None = None,
    ) -> dict[str, mx.array]:
        # Affinity ensemble always runs strictly in fp32 (matches upstream autocast=False).
        s_in = s_inputs.astype(mx.float32)
        z_f = z.astype(mx.float32)
        pdist_f = pdistogram.astype(mx.float32)

        pad_token_mask = feats["token_pad_mask"].astype(mx.float32)
        is_protein = (
            (feats["mol_type"] == CHAIN_TYPE_PROTEIN).astype(mx.float32)
            * pad_token_mask
        )[..., None]

        if s_esm_proj is None:
            proj = self.project_esm(feats["s_esm"])
        else:
            proj = s_esm_proj.astype(mx.float32)
        s_in = s_in + (proj * is_protein)

        z_f = self.z_linear(self.z_norm(z_f))
        z_f = (
            z_f
            + self.s_to_z_prod_in1(s_in)[:, :, None, :]
            + self.s_to_z_prod_in2(s_in)[:, None, :, :]
        )

        distogram = self.distogram_proj(pdist_f)
        z_f = z_f + self.pairwise_conditioner(
            z_trunk=z_f, token_rel_pos_feats=distogram
        )

        rec_mask = (feats["mol_type"] == CHAIN_TYPE_PROTEIN).astype(
            mx.float32
        ) * pad_token_mask
        lig_mask = feats["affinity_token_mask"].astype(mx.float32) * pad_token_mask
        cross_pair_mask = (
            lig_mask[:, :, None] * rec_mask[:, None, :]
            + rec_mask[:, :, None] * lig_mask[:, None, :]
            + lig_mask[:, :, None] * lig_mask[:, None, :]
        )

        z_f = self.pairformer_stack(
            z_f,
            pair_mask=cross_pair_mask,
            use_kernels=use_kernels,
            chunk_size_tri_attn=chunk_size_tri_attn,
        )
        return self.affinity_heads(z=z_f, feats=feats)


def aggregate_affinity_ensemble(
    out1: Mapping[str, mx.array],
    out2: Mapping[str, mx.array],
) -> dict[str, mx.array]:
    """Aggregate the 2-member affinity ensemble outputs matching upstream verbatim.

    - ``affinity_pred_value = (v1 + v2) / 2.0``
    - ``affinity_probability_binary = (sigmoid(l1) + sigmoid(l2)) / 2.0``
    - ``affinity_logits_binary = logit(clamp(prob, 1e-6, 1 - 1e-6))``
      (logit of averaged probabilities, NOT average of logits).
    """
    v1 = out1["affinity_pred_value"].astype(mx.float32)
    v2 = out2["affinity_pred_value"].astype(mx.float32)
    v_mean = (v1 + v2) / 2.0

    p1 = mx.sigmoid(out1["affinity_logits_binary"].astype(mx.float32))
    p2 = mx.sigmoid(out2["affinity_logits_binary"].astype(mx.float32))
    prob = (p1 + p2) / 2.0
    prob_clamped = mx.clip(prob, 1e-6, 1.0 - 1e-6)
    logits = mx.log(prob_clamped / (1.0 - prob_clamped))

    return {
        "affinity_pred_value": v_mean,
        "affinity_pred_value1": v1,
        "affinity_pred_value2": v2,
        "affinity_probability_binary": prob,
        "affinity_logits_binary": logits,
        "affinity_repr": out1["affinity_repr"],
    }


__all__ = [
    "AffinityHeadsTransformer",
    "AffinityModule",
    "PairwiseConditioning",
    "aggregate_affinity_ensemble",
]
