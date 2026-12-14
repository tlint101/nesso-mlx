# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 nesso-mlx contributors

"""Hugging Face asset resolution, repo-local caching, and integrity verification."""

from __future__ import annotations

import hashlib
import os
import shutil
import tempfile
import warnings
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from huggingface_hub import hf_hub_download
from huggingface_hub.utils import HfHubHTTPError, LocalEntryNotFoundError

DEFAULT_MODEL_DIR = Path(".model")
ENV_CACHE_VAR = "NESSO_CACHE"

DEFAULT_NESSO_REPO = "recursionpharma/nesso"
DEFAULT_NESSO_REVISION = "1896c84c7186c506c7efd79051480809d51098bf"
DEFAULT_NESSO_CHECKPOINT_SUBDIR = "v1.0.0"
DEFAULT_CCD_SHA256 = "7ed0ccd3903f19627926a5e41a5c0b5309c127a071cb9498dcae96926799ffd8"

DEFAULT_ESM_REPO = "facebook/esm2_t33_650M_UR50D"
DEFAULT_ESM_REVISION = "08e4846e537177426273712802403f7ba8261b6c"

_HASH_CHUNK_BYTES = 8 * 1024 * 1024


class AssetError(RuntimeError):
    """Raised when a required model or data asset cannot be resolved or downloaded."""


class AssetIntegrityError(AssetError):
    """Raised when an asset fails SHA-256 digest verification."""


@dataclass(frozen=True)
class CheckpointPaths:
    """Resolved local paths for a Nesso-1 checkpoint."""

    checkpoint_dir: Path
    hparams_path: Path
    weights_path: Path
    repo_id: str | None = None
    revision: str | None = None


@dataclass(frozen=True)
class ESMWeightPaths:
    """Resolved local paths for ESM-2 weights and configuration."""

    esm_dir: Path
    config_path: Path
    weights_path: Path
    repo_id: str
    revision: str | None = None


def esm_repo_slug(esm_repo: str = DEFAULT_ESM_REPO) -> str:
    """Derive a safe local subdirectory name from a Hugging Face ESM repo ID.

    Example: `"facebook/esm2_t33_650M_UR50D"` -> `"esm2_t33_650M_UR50D"`.
    """
    cleaned = esm_repo.strip().rstrip("/")
    slug = cleaned.split("/")[-1] if cleaned else ""
    if not slug or slug in {".", ".."} or "\\" in slug:
        raise ValueError(f"Invalid ESM repository identifier: {esm_repo!r}")
    return slug


def resolve_model_dir(
    cache: str | Path | None = None,
    *,
    model_dir: str | Path | None = None,
    env: Mapping[str, str] | None = None,
) -> Path:
    """Resolve the active asset root directory.

    Precedence (per `plan.md` §3.1):
    1. Explicit `cache` (`--cache`) or `model_dir` (`--model_dir` alias)
    2. `$NESSO_CACHE` environment variable
    3. Default repo-local `./.model` directory
    """
    cache_path = Path(cache).expanduser() if cache is not None else None
    alias_path = Path(model_dir).expanduser() if model_dir is not None else None

    if cache_path is not None and alias_path is not None:
        if cache_path.resolve() != alias_path.resolve():
            raise ValueError(
                f"Conflicting asset directories passed via cache={str(cache)!r} "
                f"and model_dir={str(model_dir)!r}."
            )
        return cache_path
    if cache_path is not None:
        return cache_path
    if alias_path is not None:
        return alias_path

    env_map = env if env is not None else os.environ
    env_val = env_map.get(ENV_CACHE_VAR, "").strip()
    if env_val:
        return Path(env_val).expanduser()

    return DEFAULT_MODEL_DIR


def nesso_dir(root: Path) -> Path:
    """Return `<model_dir>/nesso`."""
    return root / "nesso"


def esm_dir(root: Path, esm_repo: str = DEFAULT_ESM_REPO) -> Path:
    """Return `<model_dir>/<esm_repo_slug>`."""
    return root / esm_repo_slug(esm_repo)


def esm_embeddings_dir(root: Path) -> Path:
    """Return `<model_dir>/esm_embeddings`."""
    return root / "esm_embeddings"


def compute_sha256(
    path: str | Path,
    *,
    chunk_size: int = _HASH_CHUNK_BYTES,
) -> str:
    """Compute the lowercase hex SHA-256 digest of a file in streaming chunks."""
    file_path = Path(path)
    hasher = hashlib.sha256()
    with file_path.open("rb") as handle:
        while True:
            chunk = handle.read(chunk_size)
            if not chunk:
                break
            hasher.update(chunk)
    return hasher.hexdigest()


def verify_sha256(path: str | Path, expected_sha256: str) -> str:
    """Verify a file against an expected SHA-256 hex digest.

    Raises `FileNotFoundError` if the file does not exist, or
    `AssetIntegrityError` if the computed digest does not match.
    """
    file_path = Path(path)
    if not file_path.is_file():
        raise FileNotFoundError(f"Expected asset file not found: {file_path}")

    expected = expected_sha256.strip().lower()
    actual = compute_sha256(file_path)
    if actual != expected:
        raise AssetIntegrityError(
            f"SHA-256 mismatch for {file_path}: expected {expected}, got {actual}. "
            "Refusing to load potentially corrupted or tampered file."
        )
    return actual


def _cleanup_empty_parents(start_dir: Path, stop_dir: Path) -> None:
    """Remove empty intermediate subdirectories created by nested HF filenames."""
    current = start_dir.resolve()
    stop = stop_dir.resolve()
    while current != stop and current.is_relative_to(stop):
        try:
            current.rmdir()
        except OSError:
            break
        current = current.parent


def _flatten_into_destination(
    downloaded: Path,
    dest_path: Path,
    target_dir: Path,
) -> Path:
    """Place a downloaded asset cleanly at `dest_path`, removing nested subdirs."""
    src_resolved = downloaded.resolve()
    dest_resolved = dest_path.resolve()
    if src_resolved == dest_resolved:
        return dest_path

    dest_path.parent.mkdir(parents=True, exist_ok=True)
    target_resolved = target_dir.resolve()

    if src_resolved.is_relative_to(target_resolved):
        parent_to_clean = downloaded.parent
        os.replace(src_resolved, dest_path)
        _cleanup_empty_parents(parent_to_clean, target_dir)
    else:
        fd, tmp_name = tempfile.mkstemp(
            prefix=f".{dest_path.name}.",
            dir=str(dest_path.parent),
        )
        os.close(fd)
        tmp_path = Path(tmp_name)
        try:
            shutil.copy2(src_resolved, tmp_path)
            os.replace(tmp_path, dest_path)
        except Exception:
            tmp_path.unlink(missing_ok=True)
            raise

    return dest_path


def _fetch_hf_file(
    *,
    repo_id: str,
    remote_filename: str,
    target_dir: Path,
    local_filename: str,
    revision: str | None,
    offline: bool,
    force_download: bool,
) -> Path:
    """Resolve or download a single file from Hugging Face Hub into `target_dir`."""
    dest_path = target_dir / local_filename

    if not force_download:
        if dest_path.is_file() and dest_path.stat().st_size > 0:
            return dest_path
        if remote_filename != local_filename:
            nested_path = target_dir / remote_filename
            if nested_path.is_file() and nested_path.stat().st_size > 0:
                return _flatten_into_destination(nested_path, dest_path, target_dir)

    if not offline:
        target_dir.mkdir(parents=True, exist_ok=True)

    kwargs: dict[str, Any] = {
        "repo_id": repo_id,
        "filename": remote_filename,
        "revision": revision,
        "local_dir": str(target_dir),
        "local_files_only": offline,
    }
    if force_download:
        kwargs["force_download"] = True

    try:
        downloaded_path = Path(hf_hub_download(**kwargs))
    except LocalEntryNotFoundError as exc:
        mode_note = " in --offline mode" if offline else ""
        raise AssetError(
            f"Asset '{remote_filename}' from '{repo_id}' (revision={revision!r}) "
            f"was not found locally at {dest_path}{mode_note}."
        ) from exc
    except HfHubHTTPError as exc:
        raise AssetError(
            f"Failed to download '{remote_filename}' from '{repo_id}' "
            f"(revision={revision!r}): {exc}"
        ) from exc

    return _flatten_into_destination(downloaded_path, dest_path, target_dir)


def resolve_checkpoint(
    checkpoint: str | Path | None = None,
    *,
    cache: str | Path | None = None,
    model_dir: str | Path | None = None,
    repo_id: str = DEFAULT_NESSO_REPO,
    revision: str | None = None,
    checkpoint_subdir: str = DEFAULT_NESSO_CHECKPOINT_SUBDIR,
    offline: bool = False,
    force_download: bool = False,
    env: Mapping[str, str] | None = None,
) -> CheckpointPaths:
    """Resolve local paths to Nesso-1 `hparams.json` and `model.safetensors`.

    When `checkpoint` is provided, uses that local directory directly without
    contacting Hugging Face Hub. Otherwise downloads (or reuses) files under
    `<model_dir>/nesso/`, flattening upstream `v1.0.0/*` paths automatically.
    """
    if checkpoint is not None:
        ckpt_dir = Path(checkpoint).expanduser()
        hparams_path = ckpt_dir / "hparams.json"
        weights_path = ckpt_dir / "model.safetensors"
        missing = [p for p in (hparams_path, weights_path) if not p.is_file()]
        if missing:
            missing_str = ", ".join(str(p) for p in missing)
            raise FileNotFoundError(
                f"Local checkpoint directory {ckpt_dir} is missing required file(s): {missing_str}"
            )
        return CheckpointPaths(
            checkpoint_dir=ckpt_dir,
            hparams_path=hparams_path,
            weights_path=weights_path,
            repo_id=None,
            revision=None,
        )

    root = resolve_model_dir(cache=cache, model_dir=model_dir, env=env)
    target_dir = nesso_dir(root)
    effective_revision = (
        revision
        if revision is not None
        else (DEFAULT_NESSO_REVISION if repo_id == DEFAULT_NESSO_REPO else None)
    )
    prefix = checkpoint_subdir.strip("/")
    remote_hparams = f"{prefix}/hparams.json" if prefix else "hparams.json"
    remote_weights = f"{prefix}/model.safetensors" if prefix else "model.safetensors"

    hparams_path = _fetch_hf_file(
        repo_id=repo_id,
        remote_filename=remote_hparams,
        target_dir=target_dir,
        local_filename="hparams.json",
        revision=effective_revision,
        offline=offline,
        force_download=force_download,
    )
    weights_path = _fetch_hf_file(
        repo_id=repo_id,
        remote_filename=remote_weights,
        target_dir=target_dir,
        local_filename="model.safetensors",
        revision=effective_revision,
        offline=offline,
        force_download=force_download,
    )
    return CheckpointPaths(
        checkpoint_dir=target_dir,
        hparams_path=hparams_path,
        weights_path=weights_path,
        repo_id=repo_id,
        revision=effective_revision,
    )


def resolve_ccd(
    ccd: str | Path | None = None,
    *,
    cache: str | Path | None = None,
    model_dir: str | Path | None = None,
    repo_id: str = DEFAULT_NESSO_REPO,
    revision: str | None = None,
    expected_sha256: str | None = None,
    verify_hash: bool = True,
    offline: bool = False,
    force_download: bool = False,
    env: Mapping[str, str] | None = None,
) -> Path:
    """Resolve `ccd.pkl` and enforce SHA-256 verification on the default managed file.

    Custom `--ccd` pickle paths emit a security `UserWarning` because loading
    arbitrary pickle files executes deserialization code.
    """
    if ccd is not None:
        ccd_path = Path(ccd).expanduser()
        if not ccd_path.is_file():
            raise FileNotFoundError(f"Custom CCD file not found: {ccd_path}")
        warnings.warn(
            f"Loading user-supplied CCD pickle {ccd_path}. Only load custom --ccd "
            "pickle files from trusted sources.",
            UserWarning,
            stacklevel=2,
        )
        if verify_hash and expected_sha256 is not None:
            verify_sha256(ccd_path, expected_sha256)
        return ccd_path

    root = resolve_model_dir(cache=cache, model_dir=model_dir, env=env)
    target_dir = nesso_dir(root)
    effective_revision = (
        revision
        if revision is not None
        else (DEFAULT_NESSO_REVISION if repo_id == DEFAULT_NESSO_REPO else None)
    )

    ccd_path = _fetch_hf_file(
        repo_id=repo_id,
        remote_filename="ccd.pkl",
        target_dir=target_dir,
        local_filename="ccd.pkl",
        revision=effective_revision,
        offline=offline,
        force_download=force_download,
    )

    if verify_hash:
        digest = expected_sha256
        if (
            digest is None
            and repo_id == DEFAULT_NESSO_REPO
            and effective_revision == DEFAULT_NESSO_REVISION
        ):
            digest = DEFAULT_CCD_SHA256

        if digest is not None:
            verify_sha256(ccd_path, digest)
        else:
            warnings.warn(
                f"Skipping pinned SHA-256 verification for non-default CCD source "
                f"({repo_id}@{effective_revision}); pass expected_sha256 to enforce.",
                UserWarning,
                stacklevel=2,
            )

    return ccd_path


def resolve_esm_weights(
    *,
    esm_dir_override: str | Path | None = None,
    cache: str | Path | None = None,
    model_dir: str | Path | None = None,
    esm_repo: str = DEFAULT_ESM_REPO,
    esm_revision: str | None = None,
    offline: bool = False,
    force_download: bool = False,
    env: Mapping[str, str] | None = None,
) -> ESMWeightPaths:
    """Resolve local paths to ESM-2 `config.json` and `model.safetensors`."""
    effective_revision = (
        esm_revision
        if esm_revision is not None
        else (DEFAULT_ESM_REVISION if esm_repo == DEFAULT_ESM_REPO else None)
    )

    if esm_dir_override is not None:
        local_dir = Path(esm_dir_override).expanduser()
        config_path = local_dir / "config.json"
        weights_path = local_dir / "model.safetensors"
        missing = [p for p in (config_path, weights_path) if not p.is_file()]
        if missing:
            missing_str = ", ".join(str(p) for p in missing)
            raise FileNotFoundError(
                f"Local ESM directory {local_dir} is missing required file(s): {missing_str}"
            )
        return ESMWeightPaths(
            esm_dir=local_dir,
            config_path=config_path,
            weights_path=weights_path,
            repo_id=esm_repo,
            revision=effective_revision,
        )

    root = resolve_model_dir(cache=cache, model_dir=model_dir, env=env)
    target_dir = esm_dir(root, esm_repo)

    config_path = _fetch_hf_file(
        repo_id=esm_repo,
        remote_filename="config.json",
        target_dir=target_dir,
        local_filename="config.json",
        revision=effective_revision,
        offline=offline,
        force_download=force_download,
    )
    weights_path = _fetch_hf_file(
        repo_id=esm_repo,
        remote_filename="model.safetensors",
        target_dir=target_dir,
        local_filename="model.safetensors",
        revision=effective_revision,
        offline=offline,
        force_download=force_download,
    )
    return ESMWeightPaths(
        esm_dir=target_dir,
        config_path=config_path,
        weights_path=weights_path,
        repo_id=esm_repo,
        revision=effective_revision,
    )


def _file_size(path: Path) -> int:
    return path.stat().st_size if path.is_file() else 0


def _dir_size_and_count(directory: Path, pattern: str = "*") -> tuple[int, int]:
    if not directory.is_dir():
        return 0, 0
    total_bytes = 0
    count = 0
    for item in directory.glob(pattern):
        if item.is_file():
            total_bytes += item.stat().st_size
            count += 1
    return total_bytes, count


def cache_status(
    cache: str | Path | None = None,
    *,
    model_dir: str | Path | None = None,
    esm_repo: str = DEFAULT_ESM_REPO,
    env: Mapping[str, str] | None = None,
) -> dict[str, Any]:
    """Inspect managed asset status and disk usage under the active model directory."""
    root = resolve_model_dir(cache=cache, model_dir=model_dir, env=env)
    n_dir = nesso_dir(root)
    e_dir = esm_dir(root, esm_repo)
    emb_dir = esm_embeddings_dir(root)

    hparams_path = n_dir / "hparams.json"
    nesso_weights_path = n_dir / "model.safetensors"
    ccd_pkl_path = n_dir / "ccd.pkl"
    ccd_sqlite_path = n_dir / "ccd.sqlite"

    esm_config_path = e_dir / "config.json"
    esm_weights_path = e_dir / "model.safetensors"

    emb_bytes, emb_count = _dir_size_and_count(emb_dir, "*.safetensors")

    nesso_info = {
        "dir": str(n_dir),
        "hparams_exists": hparams_path.is_file(),
        "weights_exists": nesso_weights_path.is_file(),
        "weights_size_bytes": _file_size(nesso_weights_path),
        "ccd_exists": ccd_pkl_path.is_file(),
        "ccd_size_bytes": _file_size(ccd_pkl_path),
        "ccd_sqlite_exists": ccd_sqlite_path.is_file(),
        "ccd_sqlite_size_bytes": _file_size(ccd_sqlite_path),
    }
    esm_info = {
        "repo_id": esm_repo,
        "dir": str(e_dir),
        "config_exists": esm_config_path.is_file(),
        "weights_exists": esm_weights_path.is_file(),
        "weights_size_bytes": _file_size(esm_weights_path),
    }
    embeddings_info = {
        "dir": str(emb_dir),
        "count": emb_count,
        "total_size_bytes": emb_bytes,
    }

    total_bytes = (
        _file_size(hparams_path)
        + _file_size(nesso_weights_path)
        + _file_size(ccd_pkl_path)
        + _file_size(ccd_sqlite_path)
        + _file_size(esm_config_path)
        + _file_size(esm_weights_path)
        + emb_bytes
    )

    return {
        "model_dir": str(root),
        "exists": root.is_dir(),
        "nesso": nesso_info,
        "esm": esm_info,
        "esm_embeddings": embeddings_info,
        "total_size_bytes": total_bytes,
    }


def clear_cache(
    cache: str | Path | None = None,
    *,
    model_dir: str | Path | None = None,
    esm_repo: str = DEFAULT_ESM_REPO,
    embeddings_only: bool = False,
    env: Mapping[str, str] | None = None,
) -> list[Path]:
    """Remove cached assets under the active model directory.

    When `embeddings_only=True`, removes only `<model_dir>/esm_embeddings/`.
    Otherwise removes managed subdirectories (`nesso`, `esm_embeddings`, and
    downloaded ESM model directories). Returns the list of removed paths.
    """
    root = resolve_model_dir(cache=cache, model_dir=model_dir, env=env)
    if not root.is_dir():
        return []

    targets: list[Path] = []
    emb_dir = esm_embeddings_dir(root)
    if embeddings_only:
        if emb_dir.exists():
            targets.append(emb_dir)
    else:
        known = {nesso_dir(root), emb_dir, esm_dir(root, esm_repo)}
        for child in sorted(root.iterdir()):
            if not child.is_dir():
                continue
            if child in known or (
                (child / "config.json").is_file()
                and (child / "model.safetensors").is_file()
            ):
                targets.append(child)

    removed: list[Path] = []
    for target in targets:
        if target.is_dir():
            shutil.rmtree(target)
            removed.append(target)
        elif target.exists():
            target.unlink()
            removed.append(target)
    return removed


__all__ = [
    "DEFAULT_CCD_SHA256",
    "DEFAULT_ESM_REPO",
    "DEFAULT_ESM_REVISION",
    "DEFAULT_MODEL_DIR",
    "DEFAULT_NESSO_CHECKPOINT_SUBDIR",
    "DEFAULT_NESSO_REPO",
    "DEFAULT_NESSO_REVISION",
    "ENV_CACHE_VAR",
    "AssetError",
    "AssetIntegrityError",
    "CheckpointPaths",
    "ESMWeightPaths",
    "cache_status",
    "clear_cache",
    "compute_sha256",
    "esm_dir",
    "esm_embeddings_dir",
    "esm_repo_slug",
    "nesso_dir",
    "resolve_ccd",
    "resolve_checkpoint",
    "resolve_esm_weights",
    "resolve_model_dir",
    "verify_sha256",
]
