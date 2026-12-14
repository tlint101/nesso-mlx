# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 nesso-mlx contributors

"""Direct safetensors weight loading, sanitization, disk caching, and unload for ESM-2."""

from __future__ import annotations

import gc
import hashlib
import json
import os
import re
from collections.abc import Mapping, Sequence
from pathlib import Path

import mlx.core as mx

from nesso_mlx.runtime import PrecisionMode, precision_to_dtype

from .model import ESM2, ESM2Config
from .tokenizer import ESM2Tokenizer

DEFAULT_ESM2_REPO = "facebook/esm2_t33_650M_UR50D"
DEFAULT_ESM2_REVISION = "08e4846e537177426273712802403f7ba8261b6c"
DEFAULT_MODEL_DIR = Path(".model")
ESM_EMBEDDING_KEY = "embeddings"
ESM_CACHE_SUBDIR = "esm_embeddings"

_HF_LAYER_RE = re.compile(r"^esm\.encoder\.layer\.(\d+)\.(.+)$")
_FAIRSEQ_PREFIX = "encoder.sentence_encoder."

# Direct per-layer mapping from Hugging Face `EsmForMaskedLM` keys to vendored `_esm2` keys.
_HF_LAYER_SUFFIX_MAP: dict[str, str] = {
    "attention.LayerNorm.weight": "self_attn_layer_norm.weight",
    "attention.LayerNorm.bias": "self_attn_layer_norm.bias",
    "attention.self.query.weight": "self_attn.q_proj.weight",
    "attention.self.query.bias": "self_attn.q_proj.bias",
    "attention.self.key.weight": "self_attn.k_proj.weight",
    "attention.self.key.bias": "self_attn.k_proj.bias",
    "attention.self.value.weight": "self_attn.v_proj.weight",
    "attention.self.value.bias": "self_attn.v_proj.bias",
    "attention.output.dense.weight": "self_attn.out_proj.weight",
    "attention.output.dense.bias": "self_attn.out_proj.bias",
    "LayerNorm.weight": "final_layer_norm.weight",
    "LayerNorm.bias": "final_layer_norm.bias",
    "intermediate.dense.weight": "fc1.weight",
    "intermediate.dense.bias": "fc1.bias",
    "output.dense.weight": "fc2.weight",
    "output.dense.bias": "fc2.bias",
}

_HF_DIRECT_MAP: dict[str, str] = {
    "esm.embeddings.word_embeddings.weight": "embed_tokens.weight",
    "esm.encoder.emb_layer_norm_after.weight": "emb_layer_norm_after.weight",
    "esm.encoder.emb_layer_norm_after.bias": "emb_layer_norm_after.bias",
}

# Unused checkpoint keys dropped by `sanitize_esm2_weights` (42 tensors in official HF checkpoint):
# - 5 `lm_head.*` tensors
# - 2 `esm.contact_head.*` tensors
# - 2 `esm.embeddings.position_*` tensors
# - 33 `esm.encoder.layer.{i}.attention.self.rotary_embeddings.inv_freq` buffers
_SKIP_EXACT_KEYS = frozenset(
    {
        "esm.embeddings.position_embeddings.weight",
        "esm.embeddings.position_ids",
        "esm.rotary_emb.inv_freq",
        "esm.rotary_embeddings.inv_freq",
        "encoder.lm_head.weight",
    }
)
_SKIP_PREFIXES = (
    "lm_head.",
    "encoder.lm_head.",
    "esm.contact_head.",
    "contact_head.",
    "esm.pooler.",
)
_SKIP_SUFFIXES = (
    ".rotary_embeddings.inv_freq",
    ".rot_emb.inv_freq",
    ".self_attn.bias_k",
    ".self_attn.bias_v",
)

_MLX_NATIVE_RE = re.compile(
    r"^(?:"
    r"embed_tokens\.weight"
    r"|emb_layer_norm_after\.(?:weight|bias)"
    r"|layers\.\d+\.(?:"
    r"self_attn_layer_norm\.(?:weight|bias)"
    r"|final_layer_norm\.(?:weight|bias)"
    r"|self_attn\.(?:q_proj|k_proj|v_proj|out_proj)\.(?:weight|bias)"
    r"|fc1\.(?:weight|bias)"
    r"|fc2\.(?:weight|bias)"
    r"))$"
)


def esm_repo_slug(esm_repo: str) -> str:
    """Derive local directory slug from an HF repo ID (e.g. ``esm2_t33_650M_UR50D``)."""
    slug = esm_repo.strip().rstrip("/").split("/")[-1]
    if not slug:
        raise ValueError(f"Invalid esm_repo identifier: {esm_repo!r}")
    return slug


def resolve_local_esm_paths(
    *,
    model_dir: Path | str = DEFAULT_MODEL_DIR,
    esm_repo: str = DEFAULT_ESM2_REPO,
    weights_path: Path | str | None = None,
    config_path: Path | str | None = None,
) -> tuple[Path, Path | None]:
    """Resolve local ESM-2 ``model.safetensors`` and optional ``config.json`` paths."""
    if weights_path is not None:
        resolved_weights = Path(weights_path)
        if config_path is not None:
            resolved_config: Path | None = Path(config_path)
        else:
            candidate = resolved_weights.parent / "config.json"
            resolved_config = candidate if candidate.is_file() else None
        return resolved_weights, resolved_config

    repo_dir = Path(model_dir) / esm_repo_slug(esm_repo)
    resolved_weights = repo_dir / "model.safetensors"
    if config_path is not None:
        resolved_config = Path(config_path)
    else:
        candidate = repo_dir / "config.json"
        resolved_config = candidate if candidate.is_file() else None
    return resolved_weights, resolved_config


def map_esm2_weight_key(key: str) -> str | None:
    """Map an official HF (or fairseq / native MLX) ESM-2 key to `_esm2` schema.

    Returns ``None`` for intentionally dropped unused buffers/heads, and raises
    :class:`ValueError` on unrecognized keys.
    """
    if (
        key in _SKIP_EXACT_KEYS
        or key.startswith(_SKIP_PREFIXES)
        or key.endswith(_SKIP_SUFFIXES)
    ):
        return None

    direct = _HF_DIRECT_MAP.get(key)
    if direct is not None:
        return direct

    hf_match = _HF_LAYER_RE.match(key)
    if hf_match is not None:
        layer_idx, suffix = hf_match.group(1), hf_match.group(2)
        mapped_suffix = _HF_LAYER_SUFFIX_MAP.get(suffix)
        if mapped_suffix is not None:
            return f"layers.{layer_idx}.{mapped_suffix}"
        raise ValueError(f"Unrecognized HF ESM-2 layer weight key: {key!r}")

    # Fairseq body prefix compatibility.
    if key.startswith(_FAIRSEQ_PREFIX):
        stripped = key[len(_FAIRSEQ_PREFIX) :]
        if _MLX_NATIVE_RE.match(stripped):
            return stripped
        raise ValueError(f"Unrecognized fairseq ESM-2 weight key: {key!r}")

    # Already-sanitized MLX key (idempotent).
    if _MLX_NATIVE_RE.match(key):
        return key

    raise ValueError(f"Unrecognized ESM-2 weight key: {key!r}")


def extract_rotary_inv_freq(raw_weights: Mapping[str, mx.array]) -> mx.array | None:
    """Extract rotary ``inv_freq`` from a raw HF checkpoint if present.

    Official ``facebook/esm2_t33_650M_UR50D/model.safetensors`` stores
    fp16-rounded ``inv_freq`` buffers matching Meta's original training run;
    preserving them matches Hugging Face ``EsmModel.load_hook``.
    """
    for direct_key in ("esm.rotary_emb.inv_freq", "esm.rotary_embeddings.inv_freq"):
        if direct_key in raw_weights:
            return raw_weights[direct_key].astype(mx.float32)

    layer_keys = sorted(
        k
        for k in raw_weights
        if k.endswith(
            (
                ".attention.self.rotary_embeddings.inv_freq",
                ".self_attn.rot_emb.inv_freq",
            )
        )
    )
    if not layer_keys:
        return None

    return raw_weights[layer_keys[0]].astype(mx.float32)


def sanitize_esm2_weights(
    raw_weights: Mapping[str, mx.array],
) -> dict[str, mx.array]:
    """Sanitize raw ESM-2 checkpoint weights into the vendored MLX parameter schema.

    For ``facebook/esm2_t33_650M_UR50D/model.safetensors`` (573 tensors), maps
    all 531 encoder parameters and drops the 42 unused head/position/inv_freq
    tensors. Raises :class:`ValueError` on duplicate targets or unknown keys.
    """
    sanitized: dict[str, mx.array] = {}
    for raw_key, tensor in raw_weights.items():
        mapped = map_esm2_weight_key(raw_key)
        if mapped is None:
            continue
        if mapped in sanitized:
            raise ValueError(
                f"Duplicate target key {mapped!r} while sanitizing {raw_key!r}"
            )
        sanitized[mapped] = tensor
    return sanitized


def _keep_fp32_key(key: str) -> bool:
    return (
        key == "embed_tokens.weight"
        or key.startswith("emb_layer_norm_after.")
        or ".self_attn_layer_norm." in key
        or ".final_layer_norm." in key
    )


def _normalize_precision(precision: str) -> PrecisionMode:
    normalized = precision.strip().lower()
    if normalized == "fp32":
        return "fp32"
    if normalized == "fp16":
        return "fp16"
    if normalized == "bf16":
        return "bf16"
    raise ValueError(
        f"Unsupported ESM-2 precision {precision!r}; expected 'fp32', 'fp16', or 'bf16'."
    )


def cast_esm2_weights(
    weights: Mapping[str, mx.array],
    precision: PrecisionMode = "fp32",
) -> dict[str, mx.array]:
    """Cast transformer Linear weights to ``precision`` while keeping embeddings and LayerNorms in ``fp32``."""
    target_dtype = precision_to_dtype(precision)
    casted: dict[str, mx.array] = {}
    for key, tensor in weights.items():
        if _keep_fp32_key(key):
            casted[key] = (
                tensor if tensor.dtype == mx.float32 else tensor.astype(mx.float32)
            )
        else:
            casted[key] = (
                tensor if tensor.dtype == target_dtype else tensor.astype(target_dtype)
            )
    return casted


def load_esm2(
    *,
    weights_path: Path | str | None = None,
    config_path: Path | str | None = None,
    model_dir: Path | str = DEFAULT_MODEL_DIR,
    esm_repo: str = DEFAULT_ESM2_REPO,
    precision: str = "fp32",
    config: ESM2Config | None = None,
) -> ESM2:
    """Load official ESM-2 weights directly via ``mx.load()`` + ``sanitize()``.

    Accepts explicit ``weights_path`` / ``config_path`` or defaults to
    ``<model_dir>/<esm_repo_slug>/{model.safetensors,config.json}`` so this
    module has zero dependency on ``assets.py`` or ``torch``/``transformers``.
    """
    resolved_precision = _normalize_precision(precision)
    resolved_weights, resolved_config = resolve_local_esm_paths(
        model_dir=model_dir,
        esm_repo=esm_repo,
        weights_path=weights_path,
        config_path=config_path,
    )
    if not resolved_weights.is_file():
        raise FileNotFoundError(f"ESM-2 weights file not found: {resolved_weights}")

    if config is not None:
        model_config = config
    elif resolved_config is not None and resolved_config.is_file():
        model_config = ESM2Config.from_json(resolved_config)
    else:
        model_config = ESM2Config()

    loaded = mx.load(str(resolved_weights))
    if not isinstance(loaded, dict):
        raise TypeError(
            f"Expected mapping of tensors in {resolved_weights}, got {type(loaded).__name__}"
        )

    inv_freq = extract_rotary_inv_freq(loaded)
    sanitized = sanitize_esm2_weights(loaded)
    casted = cast_esm2_weights(sanitized, precision=resolved_precision)

    model = ESM2.from_config(model_config, rotary_inv_freq=inv_freq)
    model.load_weights(list(casted.items()), strict=True)
    mx.eval(model.parameters())
    if inv_freq is not None:
        mx.eval(model._inv_freq, model._rope_freqs)
    return model


def sequence_sha256(sequence: str) -> str:
    """Return hex SHA-256 digest of a protein sequence string."""
    return hashlib.sha256(sequence.encode("utf-8")).hexdigest()


def embedding_cache_key(
    *,
    esm_repo: str,
    esm_revision: str,
    precision: str,
    sequence: str,
    all_layers: bool = False,
) -> str:
    """Compute composite SHA-256 disk-cache key for an ESM-2 embedding.

    Keyed by ``sha256(esm_repo, esm_revision, precision, sequence_sha256)`` for
    standard final-layer embeddings (matching the frozen M0 contract), with an
    explicit namespace suffix only when ``all_layers=True`` so all-layer caches
    cannot collide with standard ``[1, L+2, 1280]`` cache entries.
    """
    resolved_precision = _normalize_precision(precision)
    seq_hash = sequence_sha256(sequence)
    payload: list[str] = [esm_repo, esm_revision, resolved_precision, seq_hash]
    if all_layers:
        payload.append("all_layers")
    encoded = json.dumps(payload, separators=(",", ":"), ensure_ascii=True).encode(
        "utf-8"
    )
    return hashlib.sha256(encoded).hexdigest()


def embedding_cache_path(
    sequence: str,
    *,
    model_dir: Path | str = DEFAULT_MODEL_DIR,
    esm_repo: str = DEFAULT_ESM2_REPO,
    esm_revision: str = DEFAULT_ESM2_REVISION,
    precision: str = "fp32",
    all_layers: bool = False,
) -> Path:
    """Return ``<model_dir>/esm_embeddings/<cache_key>.safetensors``."""
    cache_key = embedding_cache_key(
        esm_repo=esm_repo,
        esm_revision=esm_revision,
        precision=precision,
        sequence=sequence,
        all_layers=all_layers,
    )
    return Path(model_dir) / ESM_CACHE_SUBDIR / f"{cache_key}.safetensors"


def load_cached_embedding(cache_path: Path | str) -> mx.array | None:
    """Load cached ``"embeddings"`` tensor from disk if present, else ``None``."""
    path = Path(cache_path)
    if not path.is_file():
        return None
    loaded = mx.load(str(path))
    if not isinstance(loaded, dict) or ESM_EMBEDDING_KEY not in loaded:
        raise ValueError(
            f"Cached ESM-2 file {path} is missing required key {ESM_EMBEDDING_KEY!r}"
        )
    embedding = loaded[ESM_EMBEDDING_KEY]
    mx.eval(embedding)
    return embedding


def save_cached_embedding(
    embedding: mx.array,
    cache_path: Path | str,
    *,
    metadata: dict[str, str] | None = None,
) -> Path:
    """Atomically save an ESM-2 embedding tensor under key ``"embeddings"``."""
    path = Path(cache_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    mx.eval(embedding)
    tmp_path = path.with_name(f".{path.stem}.tmp.{os.getpid()}.safetensors")
    try:
        mx.save_safetensors(str(tmp_path), {ESM_EMBEDDING_KEY: embedding}, metadata)
        os.replace(tmp_path, path)
    finally:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
    return path


def load_precomputed_esm(
    path: Path | str,
    *,
    final_layer_only: bool = True,
) -> mx.array:
    """Load a precomputed ESM-2 ``.safetensors`` file per the frozen M0 contract.

    Reads tensor key ``"embeddings"`` with shape ``[1, L+2, D]`` or ``[K, L+2, D]``
    (BOS/EOS included). When ``final_layer_only=True`` (default), returns
    ``arr[-1, 1:-1]`` with shape ``[L, D]`` and dtype ``mx.float32``; otherwise
    returns ``[L, K, D]`` in ``mx.float32``.
    """
    loaded = mx.load(str(path))
    if not isinstance(loaded, dict) or ESM_EMBEDDING_KEY not in loaded:
        raise ValueError(
            f"Precomputed ESM-2 file {path} is missing required key {ESM_EMBEDDING_KEY!r}"
        )
    arr = loaded[ESM_EMBEDDING_KEY]
    if arr.ndim != 3 or arr.shape[1] < 2:
        raise ValueError(
            f"Expected 3-D ESM-2 tensor [K, L+2, D] in {path}, got shape {arr.shape}"
        )
    if final_layer_only:
        out = arr[-1, 1:-1].astype(mx.float32)
    else:
        out = arr[:, 1:-1].transpose(1, 0, 2).astype(mx.float32)
    mx.eval(out)
    return out


def unload(model: ESM2 | None = None) -> None:
    """Release ESM-2 weights from memory and reclaim MLX Metal buffer cache."""
    if model is not None:
        # Clear dict-backed nn.Module state so GPU parameter references drop
        # immediately even if a caller still holds an outer variable temporarily.
        model.clear()
        del model
    gc.collect()
    try:
        mx.clear_cache()
    except (RuntimeError, AttributeError, NotImplementedError):
        pass


def get_or_compute_embedding(
    sequence: str,
    *,
    model: ESM2 | None = None,
    tokenizer: ESM2Tokenizer | None = None,
    model_dir: Path | str = DEFAULT_MODEL_DIR,
    weights_path: Path | str | None = None,
    config_path: Path | str | None = None,
    esm_repo: str = DEFAULT_ESM2_REPO,
    esm_revision: str = DEFAULT_ESM2_REVISION,
    precision: str = "fp32",
    use_cache: bool = True,
    all_layers: bool = False,
    unload_after: bool = False,
) -> mx.array:
    """Return cached or freshly computed ESM-2 embeddings for ``sequence``.

    Returns shape ``[1, L + 2, 1280]`` (final layer after ``emb_layer_norm_after``)
    when ``all_layers=False`` or ``[34, L + 2, 1280]`` when ``all_layers=True``.
    """
    resolved_precision = _normalize_precision(precision)
    cache_file = embedding_cache_path(
        sequence,
        model_dir=model_dir,
        esm_repo=esm_repo,
        esm_revision=esm_revision,
        precision=resolved_precision,
        all_layers=all_layers,
    )
    if use_cache:
        cached = load_cached_embedding(cache_file)
        if cached is not None:
            return cached

    loaded_locally = model is None
    active_model = (
        model
        if model is not None
        else load_esm2(
            weights_path=weights_path,
            config_path=config_path,
            model_dir=model_dir,
            esm_repo=esm_repo,
            precision=resolved_precision,
        )
    )
    try:
        embedding = active_model.embed_sequence(
            sequence,
            tokenizer=tokenizer,
            all_layers=all_layers,
            output_fp32=True,
        )
        if use_cache:
            save_cached_embedding(
                embedding,
                cache_file,
                metadata={
                    "esm_repo": esm_repo,
                    "esm_revision": esm_revision,
                    "precision": resolved_precision,
                    "sequence_sha256": sequence_sha256(sequence),
                },
            )
        return embedding
    finally:
        if unload_after and loaded_locally:
            unload(active_model)


class ESM2Embedder:
    """Stateful ESM-2 embedding extractor with disk caching and explicit unload."""

    def __init__(
        self,
        *,
        model_dir: Path | str = DEFAULT_MODEL_DIR,
        weights_path: Path | str | None = None,
        config_path: Path | str | None = None,
        esm_repo: str = DEFAULT_ESM2_REPO,
        esm_revision: str = DEFAULT_ESM2_REVISION,
        precision: str = "fp32",
        use_cache: bool = True,
    ) -> None:
        self.model_dir = Path(model_dir)
        self.weights_path = Path(weights_path) if weights_path is not None else None
        self.config_path = Path(config_path) if config_path is not None else None
        self.esm_repo = esm_repo
        self.esm_revision = esm_revision
        self.precision: PrecisionMode = _normalize_precision(precision)
        self.use_cache = use_cache
        self.tokenizer = ESM2Tokenizer()
        self._model: ESM2 | None = None

    @property
    def is_loaded(self) -> bool:
        """Whether the ESM-2 weights are currently resident in memory."""
        return self._model is not None

    def load(self) -> ESM2:
        """Load the underlying :class:`ESM2` model into memory if not already loaded."""
        if self._model is None:
            self._model = load_esm2(
                weights_path=self.weights_path,
                config_path=self.config_path,
                model_dir=self.model_dir,
                esm_repo=self.esm_repo,
                precision=self.precision,
            )
        return self._model

    def unload(self) -> None:
        """Unload ESM-2 weights and reclaim Metal buffer cache."""
        model = self._model
        self._model = None
        unload(model)

    def cache_path_for(self, sequence: str, *, all_layers: bool = False) -> Path:
        """Return the composite-key disk-cache path for ``sequence``."""
        return embedding_cache_path(
            sequence,
            model_dir=self.model_dir,
            esm_repo=self.esm_repo,
            esm_revision=self.esm_revision,
            precision=self.precision,
            all_layers=all_layers,
        )

    def embed(self, sequence: str, *, all_layers: bool = False) -> mx.array:
        """Return cached or computed embedding for a single protein sequence."""
        if self.use_cache:
            cached = load_cached_embedding(
                self.cache_path_for(sequence, all_layers=all_layers)
            )
            if cached is not None:
                return cached

        model = self.load()
        return get_or_compute_embedding(
            sequence,
            model=model,
            tokenizer=self.tokenizer,
            model_dir=self.model_dir,
            esm_repo=self.esm_repo,
            esm_revision=self.esm_revision,
            precision=self.precision,
            use_cache=self.use_cache,
            all_layers=all_layers,
            unload_after=False,
        )

    def embed_many(
        self,
        sequences: Sequence[str],
        *,
        all_layers: bool = False,
        unload_after: bool = False,
    ) -> dict[str, mx.array]:
        """Deduplicate and embed multiple sequences, loading ESM-2 only on cache miss."""
        results: dict[str, mx.array] = {}
        try:
            for seq in dict.fromkeys(sequences):
                results[seq] = self.embed(seq, all_layers=all_layers)
            return results
        finally:
            if unload_after:
                self.unload()


__all__ = [
    "DEFAULT_ESM2_REPO",
    "DEFAULT_ESM2_REVISION",
    "DEFAULT_MODEL_DIR",
    "ESM_CACHE_SUBDIR",
    "ESM_EMBEDDING_KEY",
    "ESM2Embedder",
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
