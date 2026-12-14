# SPDX-License-Identifier: MIT
# Copyright (c) 2025 esm-mlx contributors
# Modified for nesso-mlx (Apache-2.0).

"""Private vendored Apple MLX ESM-2 encoder and tokenizer."""

from __future__ import annotations

from .model import ESM2, MODEL_CONFIGS, ESM2Config, MultiHeadAttention, TransformerLayer
from .tokenizer import (
    CLS_TOKEN,
    EOS_TOKEN,
    MASK_TOKEN,
    PAD_TOKEN,
    STANDARD_TOKS,
    UNK_TOKEN,
    VOCAB,
    ESM2Tokenizer,
    Tokenizer,
)
from .weights import (
    DEFAULT_ESM2_REPO,
    DEFAULT_ESM2_REVISION,
    DEFAULT_MODEL_DIR,
    ESM_CACHE_SUBDIR,
    ESM_EMBEDDING_KEY,
    ESM2Embedder,
    cast_esm2_weights,
    embedding_cache_key,
    embedding_cache_path,
    esm_repo_slug,
    extract_rotary_inv_freq,
    get_or_compute_embedding,
    load_cached_embedding,
    load_esm2,
    load_precomputed_esm,
    map_esm2_weight_key,
    resolve_local_esm_paths,
    sanitize_esm2_weights,
    save_cached_embedding,
    sequence_sha256,
    unload,
)

__all__ = [
    "CLS_TOKEN",
    "DEFAULT_ESM2_REPO",
    "DEFAULT_ESM2_REVISION",
    "DEFAULT_MODEL_DIR",
    "EOS_TOKEN",
    "ESM2",
    "ESM_CACHE_SUBDIR",
    "ESM_EMBEDDING_KEY",
    "MASK_TOKEN",
    "MODEL_CONFIGS",
    "PAD_TOKEN",
    "STANDARD_TOKS",
    "UNK_TOKEN",
    "VOCAB",
    "ESM2Config",
    "ESM2Embedder",
    "ESM2Tokenizer",
    "MultiHeadAttention",
    "Tokenizer",
    "TransformerLayer",
    "cast_esm2_weights",
    "embedding_cache_key",
    "embedding_cache_path",
    "esm_repo_slug",
    "extract_rotary_inv_freq",
    "get_or_compute_embedding",
    "load_cached_embedding",
    "load_esm2",
    "load_precomputed_esm",
    "map_esm2_weight_key",
    "resolve_local_esm_paths",
    "sanitize_esm2_weights",
    "save_cached_embedding",
    "sequence_sha256",
    "unload",
]
