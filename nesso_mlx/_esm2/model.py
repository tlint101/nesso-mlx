# SPDX-License-Identifier: MIT
# Copyright (c) 2025 esm-mlx contributors
# Modified for nesso-mlx (Apache-2.0) to match official Hugging Face
# facebook/esm2_t33_650M_UR50D numerical semantics and upstream nesso output
# layout ([1, seq_len + 2, 1280] post-emb_layer_norm_after, plus all-layer mode).

"""Vendored ESM-2 protein language model implemented in Apple MLX."""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import mlx.core as mx
from mlx import nn

from .tokenizer import ESM2Tokenizer

# Hardcoded training mask ratio used in all Meta ESM-2 runs:
# 15% of tokens selected for MLM, 80% of those replaced with <mask>.
_TOKEN_DROPOUT_MASK_RATIO_TRAIN = 0.15 * 0.8  # 0.12 -> eval scale = 0.88


# Architecture presets matching Meta's released ESM-2 checkpoints.
MODEL_CONFIGS: dict[str, dict[str, int]] = {
    "esm2_t6_8M_UR50D": {
        "num_layers": 6,
        "embed_dim": 320,
        "intermediate_size": 1280,
        "attention_heads": 20,
    },
    "esm2_t12_35M_UR50D": {
        "num_layers": 12,
        "embed_dim": 480,
        "intermediate_size": 1920,
        "attention_heads": 20,
    },
    "esm2_t30_150M_UR50D": {
        "num_layers": 30,
        "embed_dim": 640,
        "intermediate_size": 2560,
        "attention_heads": 20,
    },
    "esm2_t33_650M_UR50D": {
        "num_layers": 33,
        "embed_dim": 1280,
        "intermediate_size": 5120,
        "attention_heads": 20,
    },
    "esm2_t36_3B_UR50D": {
        "num_layers": 36,
        "embed_dim": 2560,
        "intermediate_size": 10240,
        "attention_heads": 40,
    },
    "esm2_t48_15B_UR50D": {
        "num_layers": 48,
        "embed_dim": 5120,
        "intermediate_size": 20480,
        "attention_heads": 40,
    },
}


@dataclass(frozen=True)
class ESM2Config:
    """Configuration for vendored MLX :class:`ESM2`.

    Defaults match official ``facebook/esm2_t33_650M_UR50D``.
    """

    num_layers: int = 33
    embed_dim: int = 1280
    intermediate_size: int = 5120
    attention_heads: int = 20
    vocab_size: int = 33
    padding_idx: int = 1
    eos_idx: int = 2
    mask_idx: int = 32
    layer_norm_eps: float = 1e-5
    token_dropout: bool = True
    rope_base: float = 10000.0

    @property
    def head_dim(self) -> int:
        """Per-head attention dimension."""
        if self.embed_dim % self.attention_heads != 0:
            raise ValueError(
                f"embed_dim ({self.embed_dim}) must be divisible by "
                f"attention_heads ({self.attention_heads})"
            )
        return self.embed_dim // self.attention_heads

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> ESM2Config:
        """Construct an :class:`ESM2Config` from a Hugging Face ``config.json`` dict."""
        embed_dim = int(data.get("hidden_size", data.get("embed_dim", 1280)))
        intermediate_size = int(data.get("intermediate_size", 4 * embed_dim))
        return cls(
            num_layers=int(data.get("num_hidden_layers", data.get("num_layers", 33))),
            embed_dim=embed_dim,
            intermediate_size=intermediate_size,
            attention_heads=int(
                data.get("num_attention_heads", data.get("attention_heads", 20))
            ),
            vocab_size=int(data.get("vocab_size", 33)),
            padding_idx=int(data.get("pad_token_id", data.get("padding_idx", 1))),
            eos_idx=int(data.get("eos_token_id", data.get("eos_idx", 2))),
            mask_idx=int(data.get("mask_token_id", data.get("mask_idx", 32))),
            layer_norm_eps=float(data.get("layer_norm_eps", 1e-5)),
            token_dropout=bool(data.get("token_dropout", True)),
            rope_base=float(data.get("rope_theta", data.get("rope_base", 10000.0))),
        )

    @classmethod
    def from_json(cls, path: str | Path) -> ESM2Config:
        """Load an :class:`ESM2Config` from a Hugging Face ``config.json`` file."""
        raw = json.loads(Path(path).read_text(encoding="utf-8"))
        if not isinstance(raw, Mapping):
            raise TypeError(f"Expected JSON object in {path}")
        return cls.from_dict(raw)


def _compute_default_inv_freq(head_dim: int, base: float = 10000.0) -> mx.array:
    """Compute analytic float32 rotary inverse frequencies of shape ``(head_dim // 2,)``."""
    exponents = mx.arange(0, head_dim, 2, dtype=mx.float32) / float(head_dim)
    return 1.0 / (float(base) ** exponents)


def _layer_norm_fp32(
    norm: nn.LayerNorm,
    x: mx.array,
    *,
    output_dtype: mx.Dtype | None = None,
) -> mx.array:
    """Apply LayerNorm in float32 for numerical stability across precisions."""
    x_f32 = x if x.dtype == mx.float32 else x.astype(mx.float32)
    weight = norm.weight
    bias = norm.bias
    if weight is not None and weight.dtype != mx.float32:
        weight = weight.astype(mx.float32)
    if bias is not None and bias.dtype != mx.float32:
        bias = bias.astype(mx.float32)
    out = mx.fast.layer_norm(x_f32, weight, bias, norm.eps)
    if output_dtype is not None and output_dtype != mx.float32:
        return out.astype(output_dtype)
    return out


class MultiHeadAttention(nn.Module):
    """Multi-head self-attention with half-split RoPE and fused SDPA."""

    def __init__(
        self,
        hidden_dim: int,
        num_heads: int,
        *,
        rope_base: float = 10000.0,
    ) -> None:
        super().__init__()
        if hidden_dim % num_heads != 0:
            raise ValueError(
                f"hidden_dim ({hidden_dim}) must be divisible by num_heads ({num_heads})"
            )
        self.hidden_dim = hidden_dim
        self.num_heads = num_heads
        self.head_dim = hidden_dim // num_heads
        self.scale = float(self.head_dim**-0.5)
        self.rope_base = float(rope_base)

        self.q_proj = nn.Linear(hidden_dim, hidden_dim)
        self.k_proj = nn.Linear(hidden_dim, hidden_dim)
        self.v_proj = nn.Linear(hidden_dim, hidden_dim)
        self.out_proj = nn.Linear(hidden_dim, hidden_dim)

    def __call__(
        self,
        x: mx.array,
        *,
        attn_mask: mx.array | None = None,
        rope_freqs: mx.array | None = None,
    ) -> mx.array:
        batch_size, seq_len, _ = x.shape

        q = (
            self.q_proj(x)
            .reshape(batch_size, seq_len, self.num_heads, self.head_dim)
            .transpose(0, 2, 1, 3)
        )
        k = (
            self.k_proj(x)
            .reshape(batch_size, seq_len, self.num_heads, self.head_dim)
            .transpose(0, 2, 1, 3)
        )
        v = (
            self.v_proj(x)
            .reshape(batch_size, seq_len, self.num_heads, self.head_dim)
            .transpose(0, 2, 1, 3)
        )

        # Match HF EsmSelfAttention: scale queries before applying half-split RoPE,
        # then pass scale=1.0 into fused STEEL SDPA (head_dim=64 hits fused kernel).
        q = q * self.scale

        if rope_freqs is not None:
            q = mx.fast.rope(
                q,
                self.head_dim,
                traditional=False,
                base=None,
                scale=1.0,
                offset=0,
                freqs=rope_freqs,
            )
            k = mx.fast.rope(
                k,
                self.head_dim,
                traditional=False,
                base=None,
                scale=1.0,
                offset=0,
                freqs=rope_freqs,
            )
        else:
            q = mx.fast.rope(
                q,
                self.head_dim,
                traditional=False,
                base=self.rope_base,
                scale=1.0,
                offset=0,
            )
            k = mx.fast.rope(
                k,
                self.head_dim,
                traditional=False,
                base=self.rope_base,
                scale=1.0,
                offset=0,
            )

        out = mx.fast.scaled_dot_product_attention(
            q,
            k,
            v,
            scale=1.0,
            mask=attn_mask,
        )
        out = out.transpose(0, 2, 1, 3).reshape(batch_size, seq_len, self.hidden_dim)
        return self.out_proj(out)


class TransformerLayer(nn.Module):
    """Pre-LayerNorm ESM-2 transformer block with exact erf GELU FFN."""

    def __init__(
        self,
        embed_dim: int,
        ffn_dim: int,
        num_heads: int,
        *,
        layer_norm_eps: float = 1e-5,
        rope_base: float = 10000.0,
    ) -> None:
        super().__init__()
        self.self_attn = MultiHeadAttention(embed_dim, num_heads, rope_base=rope_base)
        self.self_attn_layer_norm = nn.LayerNorm(embed_dim, eps=layer_norm_eps)
        self.fc1 = nn.Linear(embed_dim, ffn_dim)
        self.fc2 = nn.Linear(ffn_dim, embed_dim)
        self.final_layer_norm = nn.LayerNorm(embed_dim, eps=layer_norm_eps)

    def __call__(
        self,
        x: mx.array,
        *,
        attn_mask: mx.array | None = None,
        rope_freqs: mx.array | None = None,
    ) -> mx.array:
        compute_dtype = self.self_attn.q_proj.weight.dtype
        residual = x if x.dtype == mx.float32 else x.astype(mx.float32)

        h = _layer_norm_fp32(
            self.self_attn_layer_norm, residual, output_dtype=compute_dtype
        )
        attn_out = self.self_attn(h, attn_mask=attn_mask, rope_freqs=rope_freqs)
        if attn_out.dtype != mx.float32:
            attn_out = attn_out.astype(mx.float32)
        residual = residual + attn_out

        h = _layer_norm_fp32(
            self.final_layer_norm, residual, output_dtype=compute_dtype
        )
        h = self.fc1(h)
        if compute_dtype != mx.float32:
            h = nn.gelu(h.astype(mx.float32)).astype(compute_dtype)
        else:
            h = nn.gelu(h)
        ffn_out = self.fc2(h)
        if ffn_out.dtype != mx.float32:
            ffn_out = ffn_out.astype(mx.float32)
        return residual + ffn_out


class ESM2(nn.Module):
    """Vendored MLX ESM-2 encoder for hidden-state extraction.

    Contains strictly the 531 encoder parameters (for ``esm2_t33_650M_UR50D``):
    ``embed_tokens``, 33 ``layers``, and ``emb_layer_norm_after``.

    By default, ``__call__(tokens)`` returns the final post-``emb_layer_norm_after``
    hidden state of shape ``(B, seq_len + 2, embed_dim)`` (so ``(1, L + 2, 1280)``
    for single-sequence Nesso-1 inference), matching upstream
    ``recursionpharma/nesso``. Pass ``all_layers=True`` to collect all
    ``num_layers + 1`` hidden states in a single pass.
    """

    def __init__(
        self,
        num_layers: int = 33,
        embed_dim: int = 1280,
        attention_heads: int = 20,
        *,
        intermediate_size: int | None = None,
        vocab_size: int = 33,
        padding_idx: int = 1,
        eos_idx: int = 2,
        mask_idx: int = 32,
        layer_norm_eps: float = 1e-5,
        token_dropout: bool = True,
        rope_base: float = 10000.0,
        rotary_inv_freq: mx.array | None = None,
    ) -> None:
        super().__init__()
        ffn_dim = intermediate_size if intermediate_size is not None else 4 * embed_dim
        self.config = ESM2Config(
            num_layers=num_layers,
            embed_dim=embed_dim,
            intermediate_size=ffn_dim,
            attention_heads=attention_heads,
            vocab_size=vocab_size,
            padding_idx=padding_idx,
            eos_idx=eos_idx,
            mask_idx=mask_idx,
            layer_norm_eps=layer_norm_eps,
            token_dropout=token_dropout,
            rope_base=rope_base,
        )
        self.num_layers = num_layers
        self.embed_dim = embed_dim
        self.attention_heads = attention_heads
        self.padding_idx = padding_idx
        self.eos_idx = eos_idx
        self.mask_idx = mask_idx
        self.token_dropout = token_dropout

        self.embed_tokens = nn.Embedding(vocab_size, embed_dim)
        self.layers = [
            TransformerLayer(
                embed_dim,
                ffn_dim,
                attention_heads,
                layer_norm_eps=layer_norm_eps,
                rope_base=rope_base,
            )
            for _ in range(num_layers)
        ]
        self.emb_layer_norm_after = nn.LayerNorm(embed_dim, eps=layer_norm_eps)

        # Private `_`-prefixed rotary frequency buffers: excluded from
        # `Module.parameters()` so `load_weights(..., strict=True)` validates
        # the exact 531 trainable encoder parameters while preserving checkpoint
        # `inv_freq` values (important for official HF `esm2_t33_650M_UR50D`).
        inv_freq = (
            rotary_inv_freq.astype(mx.float32)
            if rotary_inv_freq is not None
            else _compute_default_inv_freq(self.config.head_dim, base=rope_base)
        )
        self._inv_freq: mx.array = inv_freq
        self._rope_freqs: mx.array = (1.0 / inv_freq).astype(mx.float32)

    @classmethod
    def from_config(
        cls,
        config: ESM2Config,
        *,
        rotary_inv_freq: mx.array | None = None,
    ) -> ESM2:
        """Instantiate :class:`ESM2` from an :class:`ESM2Config`."""
        return cls(
            num_layers=config.num_layers,
            embed_dim=config.embed_dim,
            attention_heads=config.attention_heads,
            intermediate_size=config.intermediate_size,
            vocab_size=config.vocab_size,
            padding_idx=config.padding_idx,
            eos_idx=config.eos_idx,
            mask_idx=config.mask_idx,
            layer_norm_eps=config.layer_norm_eps,
            token_dropout=config.token_dropout,
            rope_base=config.rope_base,
            rotary_inv_freq=rotary_inv_freq,
        )

    @property
    def rotary_inv_freq(self) -> mx.array:
        """Float32 rotary inverse frequencies of shape ``(head_dim // 2,)``."""
        return self._inv_freq

    def set_rotary_inv_freq(self, inv_freq: mx.array) -> None:
        """Set float32 rotary inverse frequencies and derived wavelengths."""
        inv_freq_f32 = inv_freq.astype(mx.float32)
        expected_shape = (self.config.head_dim // 2,)
        if inv_freq_f32.shape != expected_shape:
            raise ValueError(
                f"rotary inv_freq shape {inv_freq_f32.shape} does not match "
                f"expected {expected_shape}"
            )
        self._inv_freq = inv_freq_f32
        self._rope_freqs = (1.0 / inv_freq_f32).astype(mx.float32)

    def _apply_embeddings(
        self, tokens: mx.array, padding_mask: mx.array, has_padding: bool
    ) -> mx.array:
        x = self.embed_tokens(tokens)
        if x.dtype != mx.float32:
            x = x.astype(mx.float32)
        if self.token_dropout:
            is_mask = tokens == self.mask_idx
            x = mx.where(is_mask[..., None], mx.zeros_like(x), x)
            if has_padding:
                src_lengths = mx.maximum(
                    (~padding_mask).sum(axis=-1).astype(mx.float32), 1.0
                )
            else:
                src_lengths = mx.full(
                    (tokens.shape[0],), float(tokens.shape[1]), dtype=mx.float32
                )
            mask_ratio_observed = is_mask.sum(axis=-1).astype(mx.float32) / src_lengths
            denom = mx.where(mask_ratio_observed < 1.0, 1.0 - mask_ratio_observed, 1.0)
            scale = ((1.0 - _TOKEN_DROPOUT_MASK_RATIO_TRAIN) / denom)[:, None, None]
            x = x * scale

        if has_padding:
            x = mx.where(padding_mask[..., None], mx.zeros_like(x), x)
        return x

    def forward_layers(
        self,
        tokens: mx.array,
        *,
        repr_layers: Sequence[int] | None = None,
        output_fp32: bool = True,
    ) -> dict[int, mx.array]:
        """Run a single forward pass and return requested hidden states by layer index.

        Layer indexing matches Hugging Face ``outputs.hidden_states``:
        - ``0``: embedding output (after ``token_dropout`` and padding zeroing)
        - ``1 .. num_layers - 1``: outputs of transformer blocks ``0 .. num_layers - 2``
        - ``num_layers`` (default ``33``): output of the final transformer block
          **after** ``emb_layer_norm_after``.
        """
        if tokens.ndim != 2:
            raise ValueError(
                f"Expected 2-D token array (batch, seq_len), got shape {tokens.shape}"
            )

        if repr_layers is None:
            requested = {self.num_layers}
        else:
            requested = {
                layer_idx % (self.num_layers + 1) if layer_idx < 0 else int(layer_idx)
                for layer_idx in repr_layers
            }
            invalid = [idx for idx in requested if not (0 <= idx <= self.num_layers)]
            if invalid:
                raise ValueError(
                    f"repr_layers contains out-of-range indices {invalid}; "
                    f"valid range is [0, {self.num_layers}]"
                )

        padding_mask = tokens == self.padding_idx
        has_padding = bool(mx.any(padding_mask).item())
        attn_mask = (~padding_mask)[:, None, None, :] if has_padding else None

        x = self._apply_embeddings(tokens, padding_mask, has_padding)
        representations: dict[int, mx.array] = {}
        if 0 in requested:
            representations[0] = x.astype(mx.float32) if output_fp32 else x

        for layer_idx, layer in enumerate(self.layers):
            x = layer(x, attn_mask=attn_mask, rope_freqs=self._rope_freqs)
            if (layer_idx + 1) in requested and (layer_idx + 1) < self.num_layers:
                representations[layer_idx + 1] = (
                    x.astype(mx.float32) if output_fp32 else x
                )

        # Final post-LayerNorm representation (computed in fp32 for accuracy).
        out_dtype = (
            mx.float32
            if output_fp32
            else (
                self.layers[-1].fc2.weight.dtype
                if self.layers
                else self.embed_tokens.weight.dtype
            )
        )
        final_hidden = _layer_norm_fp32(
            self.emb_layer_norm_after,
            x,
            output_dtype=out_dtype,
        )
        if self.num_layers in requested:
            representations[self.num_layers] = final_hidden

        return representations

    def __call__(
        self,
        tokens: mx.array,
        *,
        all_layers: bool = False,
        output_fp32: bool = True,
    ) -> mx.array:
        """Extract ESM-2 hidden states in a single forward pass.

        Args:
            tokens: Integer token array of shape ``(B, T)``.
            all_layers: When ``False`` (default, matching upstream ``nesso``),
                returns only the final post-``emb_layer_norm_after`` hidden state
                with shape ``(B, T, embed_dim)`` (``(1, L + 2, 1280)`` for a
                single sequence). When ``True``, collects all ``num_layers + 1``
                hidden states into shape ``(num_layers + 1, T, embed_dim)`` for
                ``B == 1`` or ``(B, num_layers + 1, T, embed_dim)`` for ``B > 1``.
            output_fp32: If ``True`` (default), returns ``mx.float32`` outputs
                even when transformer weights run in ``bf16`` or ``fp16``.
        """
        if not all_layers:
            reps = self.forward_layers(
                tokens, repr_layers=(self.num_layers,), output_fp32=output_fp32
            )
            return reps[self.num_layers]

        all_indices = tuple(range(self.num_layers + 1))
        reps = self.forward_layers(
            tokens, repr_layers=all_indices, output_fp32=output_fp32
        )
        ordered = [reps[i] for i in all_indices]
        if tokens.shape[0] == 1:
            return mx.concatenate(ordered, axis=0)
        return mx.stack(ordered, axis=1)

    def embed_sequence(
        self,
        sequence: str,
        *,
        tokenizer: ESM2Tokenizer | None = None,
        all_layers: bool = False,
        output_fp32: bool = True,
    ) -> mx.array:
        """Tokenize and embed a single amino-acid sequence.

        Returns shape ``(1, L + 2, embed_dim)`` when ``all_layers=False`` or
        ``(num_layers + 1, L + 2, embed_dim)`` when ``all_layers=True``.
        """
        tok = tokenizer if tokenizer is not None else ESM2Tokenizer()
        tokens = tok.encode(sequence)
        embeddings = self(tokens, all_layers=all_layers, output_fp32=output_fp32)
        mx.eval(embeddings)
        return embeddings


__all__ = [
    "ESM2",
    "MODEL_CONFIGS",
    "ESM2Config",
    "MultiHeadAttention",
    "TransformerLayer",
]
