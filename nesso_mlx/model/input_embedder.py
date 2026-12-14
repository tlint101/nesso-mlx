# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 nesso-mlx contributors
# Adapted from recursionpharma/nesso (Apache-2.0) for Apple MLX.
# Portions adapted from Boltz-2 (MIT) and AlphaFold3-PyTorch (MIT).

"""Input embedding modules for ``Nesso`` in Apple MLX.

Includes:
- ``FP32LayerNorm`` (keeps norm parameters and statistics in fp32 while preserving input dtype)
- ``AtomEncoder`` & ``AtomAttentionEncoder`` / ``AtomTransformer``
- ``InputEmbedder``
- ``RelativePositionEncoder``
- ``ESMModule``
"""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping
from functools import partial
from typing import Any

import mlx.core as mx
from mlx import nn

from nesso_mlx.model.config import NUM_TOKENS


def _apply_layers(layers: list[Any], x: mx.array) -> mx.array:
    """Apply a plain Python list of MLX modules/callables sequentially."""
    for layer in layers:
        x = layer(x)
    return x


class FP32LayerNorm(nn.LayerNorm):
    """LayerNorm that computes statistics in ``fp32`` and restores input dtype.

    Matches PyTorch mixed-precision LayerNorm semantics and prevents MLX from
    silently upcasting ``bf16``/``fp16`` compute streams to ``fp32`` when
    LayerNorm weights are kept in ``fp32``.
    """

    def __init__(
        self,
        dims: int,
        eps: float = 1e-5,
        affine: bool = True,
        bias: bool = True,
    ) -> None:
        super().__init__(dims=dims, eps=eps, affine=affine, bias=bias)

    def __call__(self, x: mx.array) -> mx.array:
        in_dtype = x.dtype
        weight = self.get("weight")
        bias = self.get("bias")
        out = mx.fast.layer_norm(
            x.astype(mx.float32),
            weight.astype(mx.float32) if weight is not None else None,
            bias.astype(mx.float32) if bias is not None else None,
            self.eps,
        )
        return out.astype(in_dtype) if in_dtype != mx.float32 else out


class SwiGLU(nn.Module):
    """AlphaFold3/Boltz SwiGLU splitting ``[x, gates]`` along the last axis."""

    def __call__(self, x: mx.array) -> mx.array:
        x_val, gates = mx.split(x, 2, axis=-1)
        return nn.silu(gates) * x_val


class AdaLN(nn.Module):
    """Adaptive LayerNorm (Algorithm 26).

    ``a_norm`` has no learnable parameters; ``s_norm`` has ``weight`` only (no bias).
    """

    def __init__(self, dim: int, dim_single_cond: int) -> None:
        super().__init__()
        self.a_norm = FP32LayerNorm(dim, affine=False, bias=False)
        self.s_norm = FP32LayerNorm(dim_single_cond, affine=True, bias=False)
        self.s_scale = nn.Linear(dim_single_cond, dim, bias=True)
        self.s_bias = nn.Linear(dim_single_cond, dim, bias=False)

    def __call__(self, a: mx.array, s: mx.array) -> mx.array:
        a = self.a_norm(a)
        s = self.s_norm(s)
        return mx.sigmoid(self.s_scale(s)) * a + self.s_bias(s)


class AttentionPairBias(nn.Module):
    """Multi-head attention with pairwise additive bias and query output gating."""

    def __init__(
        self,
        c_s: int,
        c_z: int | None = None,
        num_heads: int = 4,
        inf: float = 1e6,
        compute_pair_bias: bool = True,
    ) -> None:
        super().__init__()
        if c_s % num_heads != 0:
            raise ValueError(
                f"c_s ({c_s}) must be divisible by num_heads ({num_heads})"
            )

        self.c_s = c_s
        self.num_heads = num_heads
        self.head_dim = c_s // num_heads
        self.inf = inf
        self.compute_pair_bias = compute_pair_bias

        self.proj_q = nn.Linear(c_s, c_s, bias=True)
        self.proj_k = nn.Linear(c_s, c_s, bias=False)
        self.proj_v = nn.Linear(c_s, c_s, bias=False)
        self.proj_g = nn.Linear(c_s, c_s, bias=False)

        if compute_pair_bias:
            if c_z is None:
                raise ValueError("c_z must be provided when compute_pair_bias=True")
            self.proj_z: list[nn.Module] = [
                FP32LayerNorm(c_z),
                nn.Linear(c_z, num_heads, bias=False),
            ]

        self.proj_o = nn.Linear(c_s, c_s, bias=False)

    def __call__(
        self,
        s: mx.array,
        z: mx.array,
        mask: mx.array,
        k_in: mx.array | None = None,
        multiplicity: int = 1,
    ) -> mx.array:
        batch = s.shape[0]
        if k_in is None:
            k_in = s

        q = self.proj_q(s).reshape(batch, -1, self.num_heads, self.head_dim)
        k = self.proj_k(k_in).reshape(batch, -1, self.num_heads, self.head_dim)
        v = self.proj_v(k_in).reshape(batch, -1, self.num_heads, self.head_dim)

        z_proj = _apply_layers(self.proj_z, z) if self.compute_pair_bias else z
        # Rearrange("b ... h -> b h ...")
        bias = mx.moveaxis(z_proj, -1, 1)
        if multiplicity > 1:
            bias = mx.repeat(bias, multiplicity, axis=0)

        g = mx.sigmoid(self.proj_g(s))

        # Upstream runs attention scores & softmax in fp32 (autocast disabled).
        q_f = mx.transpose(q.astype(mx.float32), (0, 2, 1, 3))
        k_f = mx.transpose(k.astype(mx.float32), (0, 2, 3, 1))
        v_f = mx.transpose(v.astype(mx.float32), (0, 2, 1, 3))

        attn = mx.matmul(q_f, k_f) / math.sqrt(self.head_dim) + bias.astype(mx.float32)
        if mask.ndim == 2:
            mask_exp = mask[:, None, None, :].astype(mx.float32)
        else:
            mask_exp = mask[:, None, :, :].astype(mx.float32)
        attn = attn + (1.0 - mask_exp) * (-self.inf)
        attn = mx.softmax(attn, axis=-1)

        o = mx.matmul(attn, v_f)
        o = mx.transpose(o, (0, 2, 1, 3)).astype(v.dtype)
        o = o.reshape(batch, -1, self.c_s)
        return self.proj_o(g * o)


class ConditionedTransitionBlock(nn.Module):
    """Conditioned SwiGLU transition block (Algorithm 25)."""

    def __init__(
        self,
        dim_single: int,
        dim_single_cond: int,
        expansion_factor: int = 2,
    ) -> None:
        super().__init__()
        self.adaln = AdaLN(dim_single, dim_single_cond)

        dim_inner = int(dim_single * expansion_factor)
        self.swish_gate: list[nn.Module] = [
            nn.Linear(dim_single, dim_inner * 2, bias=False),
            SwiGLU(),
        ]
        self.a_to_b = nn.Linear(dim_single, dim_inner, bias=False)
        self.b_to_a = nn.Linear(dim_inner, dim_single, bias=False)
        self.output_projection: list[nn.Module] = [
            nn.Linear(dim_single_cond, dim_single, bias=True),
            nn.Sigmoid(),
        ]

    def __call__(self, a: mx.array, s: mx.array) -> mx.array:
        a = self.adaln(a, s)
        b = _apply_layers(self.swish_gate, a) * self.a_to_b(a)
        return _apply_layers(self.output_projection, s) * self.b_to_a(b)


class DiffusionTransformerLayer(nn.Module):
    """Single layer of the windowed AtomTransformer / DiffusionTransformer (Algorithm 23)."""

    def __init__(
        self,
        heads: int,
        dim: int = 384,
        dim_single_cond: int | None = None,
        post_layer_norm: bool = False,
    ) -> None:
        super().__init__()
        cond_dim = dim if dim_single_cond is None else dim_single_cond

        self.adaln = AdaLN(dim, cond_dim)
        self.pair_bias_attn = AttentionPairBias(
            c_s=dim,
            num_heads=heads,
            compute_pair_bias=False,
        )
        self.output_projection: list[nn.Module] = [
            nn.Linear(cond_dim, dim, bias=True),
            nn.Sigmoid(),
        ]
        self.transition = ConditionedTransitionBlock(
            dim_single=dim,
            dim_single_cond=cond_dim,
        )
        self.post_lnorm: nn.Module = (
            FP32LayerNorm(dim) if post_layer_norm else nn.Identity()
        )

    def __call__(
        self,
        a: mx.array,
        s: mx.array,
        bias: mx.array,
        mask: mx.array,
        to_keys: Callable[[mx.array], mx.array] | None = None,
        multiplicity: int = 1,
    ) -> mx.array:
        b = self.adaln(a, s)

        k_in = b
        attn_mask = mask
        if to_keys is not None:
            k_in = to_keys(b)
            attn_mask = to_keys(mask[..., None])[..., 0]

        b = self.pair_bias_attn(
            s=b,
            z=bias,
            mask=attn_mask,
            k_in=k_in,
            multiplicity=multiplicity,
        )
        b = _apply_layers(self.output_projection, s) * b
        a = a + b
        a = a + self.transition(a, s)
        return self.post_lnorm(a)


class DiffusionTransformer(nn.Module):
    """Stack of ``DiffusionTransformerLayer`` blocks (Algorithm 23)."""

    def __init__(
        self,
        depth: int,
        heads: int,
        dim: int = 384,
        dim_single_cond: int | None = None,
        pair_bias_attn: bool = True,
        post_layer_norm: bool = False,
    ) -> None:
        super().__init__()
        cond_dim = dim if dim_single_cond is None else dim_single_cond
        self.pair_bias_attn = pair_bias_attn
        self.layers: list[DiffusionTransformerLayer] = [
            DiffusionTransformerLayer(
                heads=heads,
                dim=dim,
                dim_single_cond=cond_dim,
                post_layer_norm=post_layer_norm,
            )
            for _ in range(depth)
        ]

    def __call__(
        self,
        a: mx.array,
        s: mx.array,
        bias: mx.array,
        mask: mx.array,
        to_keys: Callable[[mx.array], mx.array] | None = None,
        multiplicity: int = 1,
    ) -> mx.array:
        num_layers = len(self.layers)
        if self.pair_bias_attn:
            b_dim, n_q, n_k, d_bias = bias.shape
            bias = bias.reshape(b_dim, n_q, n_k, num_layers, d_bias // num_layers)

        for idx, layer in enumerate(self.layers):
            bias_l = bias[:, :, :, idx] if self.pair_bias_attn else bias
            a = layer(
                a=a,
                s=s,
                bias=bias_l,
                mask=mask,
                to_keys=to_keys,
                multiplicity=multiplicity,
            )
        return a


class AtomTransformer(nn.Module):
    """Windowed local atom transformer (Algorithm 7)."""

    def __init__(
        self,
        attn_window_queries: int,
        attn_window_keys: int,
        depth: int,
        heads: int,
        dim: int,
        dim_single_cond: int | None = None,
        post_layer_norm: bool = False,
    ) -> None:
        super().__init__()
        self.attn_window_queries = attn_window_queries
        self.attn_window_keys = attn_window_keys
        self.diffusion_transformer = DiffusionTransformer(
            depth=depth,
            heads=heads,
            dim=dim,
            dim_single_cond=dim_single_cond,
            post_layer_norm=post_layer_norm,
        )

    def __call__(
        self,
        q: mx.array,
        c: mx.array,
        bias: mx.array,
        to_keys: Callable[[mx.array], mx.array],
        mask: mx.array,
        multiplicity: int = 1,
    ) -> mx.array:
        w = self.attn_window_queries
        h = self.attn_window_keys

        batch, n_atoms, dim = q.shape
        n_windows = n_atoms // w

        q_win = q.reshape(batch * n_windows, w, dim)
        c_win = c.reshape(batch * n_windows, w, c.shape[-1])
        mask_win = mask.reshape(batch * n_windows, w)
        if multiplicity > 1:
            bias = mx.repeat(bias, multiplicity, axis=0)
        bias_win = bias.reshape(bias.shape[0] * n_windows, w, h, -1)

        def to_keys_windowed(x: mx.array) -> mx.array:
            return to_keys(x.reshape(batch, n_windows * w, -1)).reshape(
                batch * n_windows, h, -1
            )

        out = self.diffusion_transformer(
            a=q_win,
            s=c_win,
            bias=bias_win,
            mask=mask_win.astype(mx.float32),
            to_keys=to_keys_windowed,
            multiplicity=1,
        )
        return out.reshape(batch, n_windows * w, dim)


def get_indexing_matrix(k_windows: int, w: int, h: int) -> mx.array:
    """Build the ``[2*K, h*K]`` sliding-window gather matrix for ``AtomEncoder``."""
    if w % 2 != 0:
        raise ValueError(f"Window query size W must be even, got {w}")
    if h % (w // 2) != 0:
        raise ValueError(
            f"Window key size H ({h}) must be divisible by W//2 ({w // 2})"
        )
    h_blocks = h // (w // 2)
    if h_blocks % 2 != 0:
        raise ValueError(f"H / (W//2) must be even, got {h_blocks}")

    arange = mx.arange(2 * k_windows, dtype=mx.int32)
    index = mx.clip(
        (arange[None, :] - arange[:, None]) + h_blocks // 2, 0, h_blocks + 1
    )
    index = index.reshape(k_windows, 2, 2 * k_windows)[:, 0, :]
    classes = mx.arange(h_blocks + 2, dtype=mx.int32)
    onehot = (index[..., None] == classes)[..., 1:-1]
    onehot = mx.transpose(onehot, (1, 0, 2))
    return onehot.reshape(2 * k_windows, h_blocks * k_windows).astype(mx.float32)


def single_to_keys(
    single: mx.array,
    indexing_matrix: mx.array,
    w: int,
    h: int,
) -> mx.array:
    """Gather local key windows ``[B, K, H, D]`` from ``[B, N, D]`` atom features."""
    batch, n_atoms, dim = single.shape
    k_windows = n_atoms // w
    single_4d = single.reshape(batch, 2 * k_windows, w // 2, dim)
    idx_mat = indexing_matrix.astype(single.dtype)
    # Equivalent to einsum("b j i d, j k -> b k i d", single_4d, idx_mat)
    single_t = mx.transpose(single_4d, (0, 2, 3, 1))
    keys_t = mx.matmul(single_t, idx_mat)
    keys = mx.transpose(keys_t, (0, 3, 1, 2))
    return keys.reshape(batch, k_windows, h, dim)


class AtomEncoder(nn.Module):
    """Encodes per-atom and windowed local atom-pair features."""

    def __init__(
        self,
        atom_s: int,
        atom_z: int,
        token_s: int,
        token_z: int,
        atoms_per_window_queries: int,
        atoms_per_window_keys: int,
        atom_feature_dim: int,
        structure_prediction: bool = False,
        use_no_atom_char: bool = False,
        add_additional_atom_features: bool = True,
    ) -> None:
        super().__init__()
        self.embed_atom_features = nn.Linear(atom_feature_dim, atom_s, bias=True)
        self.embed_atompair_ref_pos = nn.Linear(3, atom_z, bias=False)
        self.embed_atompair_ref_dist = nn.Linear(1, atom_z, bias=False)
        self.embed_atompair_mask = nn.Linear(1, atom_z, bias=False)
        self.atoms_per_window_queries = atoms_per_window_queries
        self.atoms_per_window_keys = atoms_per_window_keys
        self.use_no_atom_char = use_no_atom_char
        self.add_additional_atom_features = add_additional_atom_features
        self.structure_prediction = structure_prediction

        if structure_prediction:
            self.s_to_c_trans: list[nn.Module] = [
                FP32LayerNorm(token_s),
                nn.Linear(token_s, atom_s, bias=False),
            ]
            self.z_to_p_trans: list[nn.Module] = [
                FP32LayerNorm(token_z),
                nn.Linear(token_z, atom_z, bias=False),
            ]

        self.c_to_p_trans_k: list[nn.Module] = [
            nn.ReLU(),
            nn.Linear(atom_s, atom_z, bias=False),
        ]
        self.c_to_p_trans_q: list[nn.Module] = [
            nn.ReLU(),
            nn.Linear(atom_s, atom_z, bias=False),
        ]
        self.p_mlp: list[nn.Module] = [
            nn.ReLU(),
            nn.Linear(atom_z, atom_z, bias=False),
            nn.ReLU(),
            nn.Linear(atom_z, atom_z, bias=False),
            nn.ReLU(),
            nn.Linear(atom_z, atom_z, bias=False),
        ]

    def __call__(
        self,
        feats: Mapping[str, mx.array],
        s_trunk: mx.array | None = None,
        z: mx.array | None = None,
    ) -> tuple[mx.array, mx.array, mx.array, Callable[[mx.array], mx.array]]:
        # Keep coordinate geometry and integer UID gathers in fp32 even in fp16/bf16 mode.
        w_dtype = self.embed_atom_features.weight.dtype
        atom_ref_pos = feats["ref_pos"].astype(mx.float32)
        batch, n_atoms, _ = atom_ref_pos.shape
        atom_mask = feats["atom_pad_mask"].astype(mx.bool_)
        atom_uid = feats["ref_space_uid"].astype(mx.int32)

        atom_feat_parts: list[mx.array] = [
            atom_ref_pos,
            feats["ref_element"].astype(mx.float32),
        ]
        if not self.use_no_atom_char:
            atom_feat_parts.append(
                feats["ref_atom_name_chars"]
                .astype(mx.float32)
                .reshape(batch, n_atoms, 4 * 64)
            )
        if self.add_additional_atom_features:
            atom_feat_parts.append(feats["ref_charge"].astype(mx.float32)[..., None])
            atom_feat_parts.append(feats["ref_chirality"].astype(mx.float32)[..., None])
            atom_feat_parts.append(
                feats["ref_hybridization"].astype(mx.float32)[..., None]
            )

        atom_feats = mx.concatenate(atom_feat_parts, axis=-1).astype(w_dtype)
        c = self.embed_atom_features(atom_feats)

        w = self.atoms_per_window_queries
        h = self.atoms_per_window_keys
        k_windows = n_atoms // w
        keys_indexing_matrix = get_indexing_matrix(k_windows, w, h)
        to_keys = partial(
            single_to_keys, indexing_matrix=keys_indexing_matrix, w=w, h=h
        )

        atom_ref_pos_queries = atom_ref_pos.reshape(batch, k_windows, w, 1, 3)
        atom_ref_pos_keys = to_keys(atom_ref_pos).reshape(batch, k_windows, 1, h, 3)

        d = atom_ref_pos_keys - atom_ref_pos_queries
        d_norm = mx.sum(d * d, axis=-1, keepdims=True)
        d_norm = 1.0 / (1.0 + d_norm)

        atom_mask_queries = atom_mask.reshape(batch, k_windows, w, 1)
        atom_mask_keys = (
            to_keys(atom_mask[..., None].astype(mx.float32))
            .reshape(batch, k_windows, 1, h)
            .astype(mx.bool_)
        )
        atom_uid_queries = atom_uid.reshape(batch, k_windows, w, 1)
        atom_uid_keys = (
            to_keys(atom_uid[..., None].astype(mx.float32))
            .reshape(batch, k_windows, 1, h)
            .astype(mx.int32)
        )
        valid_pair = (
            atom_mask_queries & atom_mask_keys & (atom_uid_queries == atom_uid_keys)
        ).astype(w_dtype)[..., None]

        p = self.embed_atompair_ref_pos(d.astype(w_dtype)) * valid_pair
        p = p + self.embed_atompair_ref_dist(d_norm.astype(w_dtype)) * valid_pair
        p = p + self.embed_atompair_mask(valid_pair) * valid_pair

        q = c

        if self.structure_prediction and s_trunk is not None and z is not None:
            atom_to_token = feats["atom_to_token"].astype(mx.float32)
            s_to_c = _apply_layers(self.s_to_c_trans, s_trunk.astype(mx.float32))
            s_to_c = mx.matmul(atom_to_token, s_to_c)
            c = c + s_to_c.astype(c.dtype)

            n_tokens = atom_to_token.shape[-1]
            a2t_q = atom_to_token.reshape(batch, k_windows, w, n_tokens)
            a2t_k = to_keys(atom_to_token)
            z_to_p = _apply_layers(self.z_to_p_trans, z.astype(mx.float32))
            # einsum("bijd,bwki,bwlj->bwkld")
            tmp = mx.einsum("bijd,bwki->bwkjd", z_to_p, a2t_q)
            z_to_p_win = mx.einsum("bwkjd,bwlj->bwkld", tmp, a2t_k)
            p = p + z_to_p_win.astype(p.dtype)

        p = p + _apply_layers(
            self.c_to_p_trans_q, c.reshape(batch, k_windows, w, 1, c.shape[-1])
        )
        p = p + _apply_layers(
            self.c_to_p_trans_k, to_keys(c).reshape(batch, k_windows, 1, h, c.shape[-1])
        )
        p = p + _apply_layers(self.p_mlp, p)
        return q, c, p, to_keys


class AtomAttentionEncoder(nn.Module):
    """Runs windowed ``AtomTransformer`` and mean-pools atom embeddings into tokens."""

    def __init__(
        self,
        atom_s: int,
        token_s: int,
        atoms_per_window_queries: int,
        atoms_per_window_keys: int,
        atom_encoder_depth: int = 3,
        atom_encoder_heads: int = 4,
        structure_prediction: bool = False,
        transformer_post_layer_norm: bool = False,
        structure_conditioning: bool = False,
    ) -> None:
        super().__init__()
        self.structure_prediction = structure_prediction
        self.structure_conditioning = structure_conditioning

        if structure_prediction:
            input_dim = 6 if structure_conditioning else 3
            self.r_to_q_trans = nn.Linear(input_dim, atom_s, bias=False)

        self.atom_encoder = AtomTransformer(
            dim=atom_s,
            dim_single_cond=atom_s,
            attn_window_queries=atoms_per_window_queries,
            attn_window_keys=atoms_per_window_keys,
            depth=atom_encoder_depth,
            heads=atom_encoder_heads,
            post_layer_norm=transformer_post_layer_norm,
        )
        self.atom_to_token_trans: list[nn.Module] = [
            nn.Linear(
                atom_s, 2 * token_s if structure_prediction else token_s, bias=False
            ),
            nn.ReLU(),
        ]

    def __call__(
        self,
        feats: Mapping[str, mx.array],
        q: mx.array,
        c: mx.array,
        atom_enc_bias: mx.array,
        to_keys: Callable[[mx.array], mx.array],
        r: mx.array | None = None,
        atom_cond_coords: mx.array | None = None,
        multiplicity: int = 1,
    ) -> tuple[mx.array, mx.array, mx.array, Callable[[mx.array], mx.array]]:
        atom_mask = feats["atom_pad_mask"].astype(mx.bool_)

        if self.structure_prediction and r is not None:
            if q.shape[0] != r.shape[0]:
                q = mx.repeat(q, multiplicity, axis=0)
            if self.structure_conditioning:
                if atom_cond_coords is None:
                    raise ValueError(
                        "atom_cond_coords must be provided if structure_conditioning=True"
                    )
                r = mx.concatenate([r, atom_cond_coords], axis=-1)
            q = q + self.r_to_q_trans(r)

        if multiplicity > 1:
            c = mx.repeat(c, multiplicity, axis=0)
            atom_mask = mx.repeat(atom_mask, multiplicity, axis=0)

        q = self.atom_encoder(
            q=q,
            c=c,
            bias=atom_enc_bias,
            to_keys=to_keys,
            mask=atom_mask,
            multiplicity=multiplicity,
        )

        # Upstream runs atom-to-token pooling in fp32 (autocast disabled).
        q_to_a = _apply_layers(self.atom_to_token_trans, q).astype(mx.float32)
        atom_to_token = feats["atom_to_token"].astype(mx.float32)
        if multiplicity > 1:
            atom_to_token = mx.repeat(atom_to_token, multiplicity, axis=0)
        atom_to_token_mean = atom_to_token / (
            mx.sum(atom_to_token, axis=1, keepdims=True) + 1e-6
        )
        a = mx.matmul(mx.swapaxes(atom_to_token_mean, 1, 2), q_to_a).astype(q.dtype)
        return a, q, c, to_keys


class InputEmbedder(nn.Module):
    """Embeds atom and residue-type features into initial single token representation ``s_inputs``."""

    def __init__(
        self,
        atom_s: int,
        atom_z: int,
        token_s: int,
        token_z: int,
        atoms_per_window_queries: int = 32,
        atoms_per_window_keys: int = 128,
        atom_feature_dim: int = 390,
        atom_encoder_depth: int = 3,
        atom_encoder_heads: int = 4,
        add_cyclic_flag: bool = False,
        add_mol_type_feat: bool = False,
        use_no_atom_char: bool = False,
        add_additional_atom_features: bool = True,
    ) -> None:
        super().__init__()
        self.token_s = token_s
        self.add_cyclic_flag = add_cyclic_flag
        self.add_mol_type_feat = add_mol_type_feat

        self.atom_encoder = AtomEncoder(
            atom_s=atom_s,
            atom_z=atom_z,
            token_s=token_s,
            token_z=token_z,
            atoms_per_window_queries=atoms_per_window_queries,
            atoms_per_window_keys=atoms_per_window_keys,
            atom_feature_dim=atom_feature_dim,
            structure_prediction=False,
            use_no_atom_char=use_no_atom_char,
            add_additional_atom_features=add_additional_atom_features,
        )
        self.atom_enc_proj_z: list[nn.Module] = [
            FP32LayerNorm(atom_z),
            nn.Linear(atom_z, atom_encoder_depth * atom_encoder_heads, bias=False),
        ]
        self.atom_attention_encoder = AtomAttentionEncoder(
            atom_s=atom_s,
            token_s=token_s,
            atoms_per_window_queries=atoms_per_window_queries,
            atoms_per_window_keys=atoms_per_window_keys,
            atom_encoder_depth=atom_encoder_depth,
            atom_encoder_heads=atom_encoder_heads,
            structure_prediction=False,
        )
        self.res_type_encoding = nn.Linear(NUM_TOKENS, token_s, bias=False)

        if add_cyclic_flag:
            self.cyclic_conditioning_init = nn.Linear(1, token_s, bias=False)
        if add_mol_type_feat:
            self.mol_type_conditioning_init = nn.Embedding(4, token_s)

    def encode_res_type(self, res_type: mx.array) -> mx.array:
        """Project one-hot ``res_type`` tokens into ``token_s`` (ligand-independent on protein)."""
        w_dtype = self.res_type_encoding.weight.dtype
        return self.res_type_encoding(res_type.astype(w_dtype))

    def __call__(
        self,
        feats: Mapping[str, mx.array],
        *,
        prot_res_type_emb: mx.array | None = None,
    ) -> mx.array:
        q, c, p, to_keys = self.atom_encoder(feats)
        atom_enc_bias = _apply_layers(self.atom_enc_proj_z, p)
        a, _, _, _ = self.atom_attention_encoder(
            feats=feats,
            q=q,
            c=c,
            atom_enc_bias=atom_enc_bias,
            to_keys=to_keys,
        )
        res_type = feats["res_type"].astype(a.dtype)
        if (
            prot_res_type_emb is not None
            and res_type.shape[0] == prot_res_type_emb.shape[0]
            and 0 < prot_res_type_emb.shape[1] <= res_type.shape[1]
        ):
            n_prot = prot_res_type_emb.shape[1]
            prot_part = (
                prot_res_type_emb
                if prot_res_type_emb.dtype == a.dtype
                else prot_res_type_emb.astype(a.dtype)
            )
            if n_prot == res_type.shape[1]:
                res_emb = prot_part
            else:
                lig_part = self.res_type_encoding(res_type[:, n_prot:, :]).astype(
                    a.dtype
                )
                res_emb = mx.concatenate([prot_part, lig_part], axis=1)
        else:
            res_emb = self.res_type_encoding(res_type)
        s = a + res_emb
        if self.add_cyclic_flag:
            cyclic = mx.minimum(feats["cyclic_period"].astype(a.dtype), 1.0)[..., None]
            s = s + self.cyclic_conditioning_init(cyclic)
        if self.add_mol_type_feat:
            s = s + self.mol_type_conditioning_init(feats["mol_type"].astype(mx.int32))
        return s


class RelativePositionEncoder(nn.Module):
    """Relative positional pairwise encoding (Algorithm 3; ``fix_sym_check=False``)."""

    def __init__(
        self,
        token_z: int,
        r_max: int = 32,
        s_max: int = 2,
        fix_sym_check: bool = False,
    ) -> None:
        super().__init__()
        self.r_max = r_max
        self.s_max = s_max
        self.fix_sym_check = fix_sym_check
        in_dim = 4 * (r_max + 1) + 2 * (s_max + 1) + 1
        self.linear_layer = nn.Linear(in_dim, token_z, bias=False)

    def _encode_tokens(
        self,
        asym_id: mx.array,
        residue_index: mx.array,
        entity_id: mx.array,
        token_index: mx.array,
        sym_id: mx.array,
    ) -> mx.array:
        b_same_chain = asym_id[:, :, None] == asym_id[:, None, :]
        b_same_residue = residue_index[:, :, None] == residue_index[:, None, :]
        b_same_entity = entity_id[:, :, None] == entity_id[:, None, :]

        d_residue = mx.clip(
            residue_index[:, :, None] - residue_index[:, None, :] + self.r_max,
            0,
            2 * self.r_max,
        )
        d_residue = mx.where(b_same_chain, d_residue, 2 * self.r_max + 1)
        rel_pos_classes = mx.arange(2 * self.r_max + 2, dtype=mx.int32)
        a_rel_pos = d_residue[..., None] == rel_pos_classes

        d_token = mx.clip(
            token_index[:, :, None] - token_index[:, None, :] + self.r_max,
            0,
            2 * self.r_max,
        )
        d_token = mx.where(b_same_chain & b_same_residue, d_token, 2 * self.r_max + 1)
        a_rel_token = d_token[..., None] == rel_pos_classes

        d_chain = mx.clip(
            sym_id[:, :, None] - sym_id[:, None, :] + self.s_max,
            0,
            2 * self.s_max,
        )
        d_chain = mx.where(
            mx.logical_not(b_same_entity) if self.fix_sym_check else b_same_chain,
            2 * self.s_max + 1,
            d_chain,
        )
        chain_classes = mx.arange(2 * self.s_max + 2, dtype=mx.int32)
        a_rel_chain = d_chain[..., None] == chain_classes

        w_dtype = self.linear_layer.weight.dtype
        rel_feats = mx.concatenate(
            [
                a_rel_pos.astype(w_dtype),
                a_rel_token.astype(w_dtype),
                b_same_entity[..., None].astype(w_dtype),
                a_rel_chain.astype(w_dtype),
            ],
            axis=-1,
        )
        return self.linear_layer(rel_feats)

    def encode_slice(
        self,
        feats: Mapping[str, mx.array],
        start: int,
        end: int,
    ) -> mx.array:
        """Compute pairwise relative position encodings for token slice ``[start:end]``."""
        return self._encode_tokens(
            asym_id=feats["asym_id"][:, start:end].astype(mx.int32),
            residue_index=feats["residue_index"][:, start:end].astype(mx.int32),
            entity_id=feats["entity_id"][:, start:end].astype(mx.int32),
            token_index=feats["token_index"][:, start:end].astype(mx.int32),
            sym_id=feats["sym_id"][:, start:end].astype(mx.int32),
        )

    def __call__(
        self,
        feats: Mapping[str, mx.array],
        *,
        prot_rel_pos: mx.array | None = None,
    ) -> mx.array:
        asym_id = feats["asym_id"].astype(mx.int32)
        residue_index = feats["residue_index"].astype(mx.int32)
        entity_id = feats["entity_id"].astype(mx.int32)
        token_index = feats["token_index"].astype(mx.int32)
        sym_id = feats["sym_id"].astype(mx.int32)

        if (
            prot_rel_pos is not None
            and asym_id.shape[0] == prot_rel_pos.shape[0] == 1
            and 0 < prot_rel_pos.shape[1] < asym_id.shape[1]
        ):
            n_prot = prot_rel_pos.shape[1]
            n_total = asym_id.shape[1]
            n_lig = n_total - n_prot
            # Exact for single-chain protein [0:n_prot] + single-chain ligand [n_prot:n_total]
            # where cross-chain (prot, lig) & (lig, prot) features are constant across residues/atoms.
            pair_idx = mx.array([0, n_prot], dtype=mx.int32)
            cross_2x2 = self._encode_tokens(
                asym_id=asym_id[:, pair_idx],
                residue_index=residue_index[:, pair_idx],
                entity_id=entity_id[:, pair_idx],
                token_index=token_index[:, pair_idx],
                sym_id=sym_id[:, pair_idx],
            )
            pl_vec = cross_2x2[:, 0:1, 1:2, :]
            lp_vec = cross_2x2[:, 1:2, 0:1, :]
            ll_block = self._encode_tokens(
                asym_id=asym_id[:, n_prot:],
                residue_index=residue_index[:, n_prot:],
                entity_id=entity_id[:, n_prot:],
                token_index=token_index[:, n_prot:],
                sym_id=sym_id[:, n_prot:],
            )
            c_dim = ll_block.shape[-1]
            prot_block = (
                prot_rel_pos
                if prot_rel_pos.dtype == ll_block.dtype
                else prot_rel_pos.astype(ll_block.dtype)
            )
            top = mx.concatenate(
                [prot_block, mx.broadcast_to(pl_vec, (1, n_prot, n_lig, c_dim))],
                axis=2,
            )
            bottom = mx.concatenate(
                [mx.broadcast_to(lp_vec, (1, n_lig, n_prot, c_dim)), ll_block],
                axis=2,
            )
            return mx.concatenate([top, bottom], axis=1)

        return self._encode_tokens(
            asym_id=asym_id,
            residue_index=residue_index,
            entity_id=entity_id,
            token_index=token_index,
            sym_id=sym_id,
        )


class ESMModule(nn.Module):
    """MSA-like pairwise update combining ``s_inputs`` and frozen ESM-2 embeddings."""

    def __init__(
        self,
        token_s: int,
        token_z: int,
        esm_embed_dim: int = 1280,
        use_esm_all_layers: bool = False,
        esm_num_layers: int = 34,
        dropout: float = 0.05,
    ) -> None:
        super().__init__()
        self.use_esm_all_layers = use_esm_all_layers
        self.esm_num_layers = esm_num_layers
        if use_esm_all_layers:
            self.esm_layer_weights = mx.zeros((esm_num_layers,), dtype=mx.float32)

        # Indices 0, 1, 4 carry parameters matching upstream Sequential(LN, Linear, ReLU, Dropout, Linear).
        self.esm_mlp: list[nn.Module] = [
            FP32LayerNorm(esm_embed_dim),
            nn.Linear(esm_embed_dim, token_s, bias=True),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(token_s, token_s, bias=True),
        ]
        self.s_inputs_proj = nn.Linear(token_s, token_s, bias=True)
        self.esm_z_1 = nn.Linear(token_s, token_z, bias=False)
        self.esm_z_2 = nn.Linear(token_s, token_z, bias=False)

    def project_esm(self, s_esm: mx.array) -> mx.array:
        """Project raw ESM-2 token embeddings into ``token_s`` (ligand-independent)."""
        if s_esm.ndim == 4 and self.use_esm_all_layers:
            weights = mx.softmax(self.esm_layer_weights.astype(mx.float32), axis=0)
            s_esm = mx.sum(
                s_esm.astype(mx.float32) * weights[None, None, :, None], axis=2
            )
        w_dtype = self.s_inputs_proj.weight.dtype
        return _apply_layers(self.esm_mlp, s_esm.astype(w_dtype))

    def __call__(
        self,
        z: mx.array,
        s_inputs: mx.array,
        s_esm: mx.array,
        pair_mask: mx.array,
        use_kernels: bool = False,
        *,
        s_esm_proj: mx.array | None = None,
    ) -> mx.array:
        w_dtype = self.s_inputs_proj.weight.dtype
        if s_esm_proj is None:
            s_esm_proj = self.project_esm(s_esm)
        else:
            s_esm_proj = s_esm_proj.astype(w_dtype)

        s = self.s_inputs_proj(s_inputs.astype(w_dtype)) + s_esm_proj
        left = self.esm_z_1(s)
        right = self.esm_z_2(s)
        delta_z = (left[:, :, None, :] + right[:, None, :, :]) * pair_mask[
            ..., None
        ].astype(left.dtype)
        return z + (delta_z.astype(z.dtype) if delta_z.dtype != z.dtype else delta_z)


__all__ = [
    "AdaLN",
    "AtomAttentionEncoder",
    "AtomEncoder",
    "AtomTransformer",
    "AttentionPairBias",
    "ConditionedTransitionBlock",
    "DiffusionTransformer",
    "DiffusionTransformerLayer",
    "ESMModule",
    "FP32LayerNorm",
    "InputEmbedder",
    "RelativePositionEncoder",
    "SwiGLU",
    "get_indexing_matrix",
    "single_to_keys",
]
