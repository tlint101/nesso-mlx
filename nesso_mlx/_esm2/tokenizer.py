# SPDX-License-Identifier: MIT
# Copyright (c) 2025 esm-mlx contributors
# Modified for nesso-mlx (Apache-2.0) to match Hugging Face EsmTokenizer
# splitting semantics with zero `transformers` dependency.

"""Standalone ESM-2 tokenizer for MLX.

Matches the vocabulary and tokenization behavior of Hugging Face's
``EsmTokenizer`` (``facebook/esm2_t33_650M_UR50D``) without importing
``torch`` or ``transformers``.
"""

from __future__ import annotations

import re
from collections.abc import Sequence

import mlx.core as mx

# Standard single-character tokens in ESM-2 canonical order (indices 4..30).
STANDARD_TOKS: tuple[str, ...] = tuple("LAGVSERTIDPKQNFYMHWCXBUZO.-")

# Full 33-token ESM-2 vocabulary:
# <cls>=0, <pad>=1, <eos>=2, <unk>=3, L..-=4..30, <null_1>=31, <mask>=32.
VOCAB: tuple[str, ...] = (
    "<cls>",
    "<pad>",
    "<eos>",
    "<unk>",
    *STANDARD_TOKS,
    "<null_1>",
    "<mask>",
)

CLS_TOKEN = "<cls>"
PAD_TOKEN = "<pad>"
EOS_TOKEN = "<eos>"
UNK_TOKEN = "<unk>"
MASK_TOKEN = "<mask>"

# Longest-match pattern over every vocabulary token (multi-char specials first),
# reproducing HF `EsmTokenizer`'s `unique_no_split_tokens` trie splitting.
_VOCAB_SPLIT_RE = re.compile(
    "(" + "|".join(re.escape(tok) for tok in sorted(VOCAB, key=len, reverse=True)) + ")"
)


class ESM2Tokenizer:
    """Standalone ESM-2 alphabet tokenizer.

    Encodes protein amino-acid sequences into integer token IDs compatible with
    :class:`nesso_mlx._esm2.model.ESM2`. Handles canonical amino acids,
    non-canonical ESM-2 tokens (``X``, ``B``, ``U``, ``Z``, ``O``, ``.``, ``-``),
    multi-character special tokens (e.g. ``<mask>``), and unknown symbols
    (mapped to ``<unk>`` = 3) identically to Hugging Face ``EsmTokenizer``.
    """

    def __init__(self) -> None:
        self.vocab: tuple[str, ...] = VOCAB
        self.tok_to_idx: dict[str, int] = {t: i for i, t in enumerate(self.vocab)}
        self.idx_to_tok: dict[int, str] = {i: t for i, t in enumerate(self.vocab)}

        self.cls_idx: int = self.tok_to_idx[CLS_TOKEN]
        self.pad_idx: int = self.tok_to_idx[PAD_TOKEN]
        self.eos_idx: int = self.tok_to_idx[EOS_TOKEN]
        self.unk_idx: int = self.tok_to_idx[UNK_TOKEN]
        self.mask_idx: int = self.tok_to_idx[MASK_TOKEN]

    @property
    def vocab_size(self) -> int:
        """Number of tokens in the ESM-2 alphabet (33)."""
        return len(self.vocab)

    def tokenize(self, sequence: str) -> list[str]:
        """Split a protein sequence string into ESM-2 vocabulary tokens.

        Reproduces Hugging Face ``EsmTokenizer.tokenize``:
        - Every token in ``VOCAB`` (including multi-character tokens such as
          ``<mask>``) is matched greedily without splitting.
        - Any intervening non-vocabulary substring is split on whitespace
          (discarding pure whitespace), and each resulting unknown piece is
          later mapped to ``<unk>``.
        """
        if not sequence:
            return []
        tokens: list[str] = []
        for piece in _VOCAB_SPLIT_RE.split(sequence):
            if not piece:
                continue
            if piece in self.tok_to_idx:
                tokens.append(piece)
            else:
                tokens.extend(piece.split())
        return tokens

    def token_to_id(self, token: str) -> int:
        """Convert a single token string to its integer ID (default ``<unk>``)."""
        return self.tok_to_idx.get(token, self.unk_idx)

    def id_to_token(self, index: int) -> str:
        """Convert an integer token ID back to its token string."""
        return self.idx_to_tok.get(index, UNK_TOKEN)

    def encode_ids(
        self, sequence: str, *, add_special_tokens: bool = True
    ) -> list[int]:
        """Encode a single sequence string into a Python list of token IDs."""
        ids = [
            self.tok_to_idx.get(tok, self.unk_idx) for tok in self.tokenize(sequence)
        ]
        if add_special_tokens:
            return [self.cls_idx, *ids, self.eos_idx]
        return ids

    def encode(self, sequence: str, *, add_special_tokens: bool = True) -> mx.array:
        """Encode a single sequence to an ``mx.int32`` array of shape ``(1, T)``."""
        return mx.array(
            [self.encode_ids(sequence, add_special_tokens=add_special_tokens)],
            dtype=mx.int32,
        )

    def batch_encode(
        self, sequences: Sequence[str], *, add_special_tokens: bool = True
    ) -> mx.array:
        """Encode multiple sequences with right-padding using ``<pad>`` (1).

        Returns an ``mx.int32`` array of shape ``(batch_size, max_len)``.
        """
        if not sequences:
            raise ValueError("sequences must be non-empty")
        encoded = [
            self.encode_ids(seq, add_special_tokens=add_special_tokens)
            for seq in sequences
        ]
        max_len = max(len(seq_ids) for seq_ids in encoded)
        padded = [
            seq_ids + [self.pad_idx] * (max_len - len(seq_ids)) for seq_ids in encoded
        ]
        return mx.array(padded, dtype=mx.int32)

    def decode(self, indices: mx.array | Sequence[int]) -> list[str]:
        """Decode a 1-D sequence of token IDs back to token strings."""
        if isinstance(indices, mx.array):
            flat = indices.reshape(-1).astype(mx.int32).tolist()
            if not isinstance(flat, list):
                return [self.id_to_token(int(flat))]  # type: ignore[arg-type]
            return [
                self.id_to_token(int(x))
                for x in flat
                if isinstance(x, int) and not isinstance(x, bool)
            ]
        return [self.id_to_token(int(i)) for i in indices]


# Upstream esm-mlx compatibility alias.
Tokenizer = ESM2Tokenizer

__all__ = [
    "CLS_TOKEN",
    "EOS_TOKEN",
    "MASK_TOKEN",
    "PAD_TOKEN",
    "STANDARD_TOKS",
    "UNK_TOKEN",
    "VOCAB",
    "ESM2Tokenizer",
    "Tokenizer",
]
