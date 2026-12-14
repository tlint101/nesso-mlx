# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 nesso-mlx contributors
# Adapted from recursionpharma/nesso (Apache-2.0) for Apple MLX.

"""Top-level ``Nesso`` MLX module and ``AffinityPrediction`` result container."""

from __future__ import annotations

import hashlib
from collections import deque
from collections.abc import Callable, Iterable, Mapping, Sequence
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import AbstractContextManager, nullcontext
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Self, overload

import mlx.core as mx
import numpy as np
import yaml  # type: ignore[import-untyped]
from mlx import nn
from mlx.utils import tree_flatten
from rdkit import Chem

from nesso_mlx._esm2 import (
    DEFAULT_ESM2_REPO,
    DEFAULT_ESM2_REVISION,
    ESM2Embedder,
)
from nesso_mlx.assets import (
    DEFAULT_ESM_REPO,
    DEFAULT_ESM_REVISION,
    CheckpointPaths,
    resolve_ccd,
    resolve_checkpoint,
    resolve_esm_weights,
    resolve_model_dir,
)
from nesso_mlx.data import (
    CCDStore,
    SmilesRecord,
    collect_esm_from_yamls,
    default_ccd_sqlite_path,
    discover_yaml_inputs,
    featurize_complex,
    featurize_yaml,
    load_safetensor,
    normalize_smiles_batch,
    open_ccd,
    parse_protein_sequence,
    to_mlx,
)
from nesso_mlx.model.affinity import AffinityModule, aggregate_affinity_ensemble
from nesso_mlx.model.config import NUM_BOND_TYPES, NessoConfig
from nesso_mlx.model.cropping import (
    AFFINITY_CROP_FEAT_KEYS,
    crop_feats_by_indices,
    crop_pair_tensor,
    crop_trunk_state_and_release,
    get_pocket_mask,
    select_refine_indices,
)
from nesso_mlx.model.distogram import (
    compute_all_distogram_entropies,
    compute_distogram_logits,
    compute_expected_distance,
)
from nesso_mlx.model.input_embedder import (
    ESMModule,
    FP32LayerNorm,
    InputEmbedder,
    RelativePositionEncoder,
)
from nesso_mlx.model.pairformer import PairformerNoSeqModule
from nesso_mlx.model.recycling import run_recycle_iteration
from nesso_mlx.model.weights import load_nesso_weights
from nesso_mlx.runtime import (
    BackendKind,
    DeviceProfile,
    MemoryManager,
    PrecisionMode,
    detect_device_profile,
    has_non_finite,
    precision_to_dtype,
    resolve_backend,
    resolve_precision,
    run_with_fp32_fallback,
)


def _smiles_heavy_atom_count(smiles: str) -> int:
    """Fast RDKit heavy-atom count for length-bucketing SMILES (no 3D conformer)."""
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return 1_000_000
    return int(mol.GetNumHeavyAtoms())


class _NoOpProgressBar:
    """Minimal context-manager fallback when progress bars are disabled or unavailable."""

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *exc: object) -> None:
        return None

    def update(self, n: int = 1) -> None:
        del n


def _make_progress_bar(
    total: int,
    *,
    desc: str,
    unit: str,
    enabled: bool,
) -> Any:
    """Return a ``tqdm.auto`` progress bar (notebook- & CLI-aware), or a no-op stub."""
    if not enabled or total <= 0:
        return _NoOpProgressBar()
    try:
        from tqdm.auto import tqdm  # type: ignore[import-untyped]
    except ImportError:
        return _NoOpProgressBar()
    return tqdm(total=total, desc=desc, unit=unit, leave=True)


def _pad_1d_token(arr: mx.array, target_len: int) -> mx.array:
    """Zero-pad a ``[B, N, ...]`` tensor along axis 1 to ``target_len``."""
    pad = target_len - int(arr.shape[1])
    if pad <= 0:
        return arr
    pad_width = [(0, 0)] * arr.ndim
    pad_width[1] = (0, pad)
    return mx.pad(arr, pad_width)


def _pad_2d_pair(arr: mx.array, target_len: int) -> mx.array:
    """Zero-pad a ``[B, N, N, ...]`` pair tensor along axes 1 and 2 to ``target_len``."""
    pad = target_len - int(arr.shape[1])
    if pad <= 0:
        return arr
    pad_width = [(0, 0)] * arr.ndim
    pad_width[1] = (0, pad)
    pad_width[2] = (0, pad)
    return mx.pad(arr, pad_width)


@dataclass(frozen=True)
class TargetProjectionCache:
    """Strictly ligand-independent protein-side projections cached once per target.

    Caches only M0-verified 100% ligand-independent projections (bit-exact parity):
    - ``esm_module.esm_mlp(s_esm_prot)`` and ``esm_module.esm_mlp(zeros)``
    - ``affinity_module{,2}.esm_proj(s_esm_prot)``
    - ``input_embedder.res_type_encoding(res_type_prot)``
    - ``rel_pos`` protein-protein block ``[1, L_prot, L_prot, token_z]``
    """

    sequence: str
    n_prot: int
    precision: PrecisionMode
    esm_mlp_prot: mx.array
    esm_mlp_zero: mx.array
    aff1_esm_proj_prot: mx.array | None
    aff2_esm_proj_prot: mx.array | None
    res_type_emb_prot: mx.array
    rel_pos_prot: mx.array


@dataclass
class _CroppedTrunkState:
    """Intermediate Pass-1 post-crop trunk state for batched Recycles 2..R."""

    orig_idx: int
    record_id: str
    smiles: str
    feats_full: Mapping[str, mx.array]
    z_crop: mx.array
    z_init_crop: mx.array
    s_inputs_crop: mx.array
    active_feats: dict[str, mx.array]
    s_esm_proj_crop: mx.array
    pdistogram_full: mx.array
    keep_for_merge: mx.array
    n_crop: int


def _extract_eval_arrays(
    outputs: Mapping[str, Any],
    *,
    include_metadata: bool,
) -> tuple[dict[str, Any], list[mx.array]]:
    """Extract only scalar outputs (plus optional metadata) to allow early GPU buffer release."""
    compact: dict[str, Any] = {}
    eval_list: list[mx.array] = []
    scalar_keys = (
        "affinity_pred_value",
        "affinity_pred_value1",
        "affinity_pred_value2",
        "affinity_logits_binary",
        "affinity_probability_binary",
        "entropy_pp",
        "entropy_pl",
        "entropy_ll",
        "entropy_crop_pp",
        "entropy_crop_pl",
        "entropy_crop_ll",
    )
    for key in scalar_keys:
        if key in outputs:
            val = outputs[key]
            compact[key] = val
            if isinstance(val, mx.array):
                eval_list.append(val)
    if include_metadata and isinstance(outputs.get("metadata"), dict):
        meta = outputs["metadata"]
        compact["metadata"] = meta
        for arr in meta.values():
            if isinstance(arr, mx.array):
                eval_list.append(arr)
    return compact, eval_list


def _scalar_float(value: Any, default: float = 0.0) -> float:
    if value is None:
        return default
    if isinstance(value, mx.array):
        mx.eval(value)
        return float(np.asarray(value.astype(mx.float32)).reshape(-1)[0])
    return float(value)


def _extract_yaml_ligand_info(yaml_path: Path) -> tuple[str | None, list[str]]:
    """Extract primary SMILES (if any) and ligand chain IDs from a YAML input."""
    raw = yaml.safe_load(yaml_path.read_text(encoding="utf-8"))
    if not isinstance(raw, Mapping):
        return None, []

    ligand_ids: list[str] = []
    smiles_by_id: dict[str, str] = {}
    for item in raw.get("sequences", []) or []:
        if not isinstance(item, Mapping):
            continue
        lig = item.get("ligand")
        if not isinstance(lig, Mapping):
            continue
        raw_id = lig.get("id")
        ids = [raw_id] if isinstance(raw_id, str) else list(raw_id or [])
        for cid in ids:
            cid_s = str(cid)
            ligand_ids.append(cid_s)
            if lig.get("smiles"):
                smiles_by_id[cid_s] = str(lig["smiles"])

    binder_id: str | None = None
    for prop in raw.get("properties", []) or []:
        if isinstance(prop, Mapping) and isinstance(prop.get("affinity"), Mapping):
            binder = prop["affinity"].get("binder")
            if binder:
                binder_id = str(binder)
                break

    if binder_id is not None and binder_id in smiles_by_id:
        return smiles_by_id[binder_id], ligand_ids
    if smiles_by_id:
        return next(iter(smiles_by_id.values())), ligand_ids
    return None, ligand_ids


def _resolve_single_esm_override(
    sequence: str,
    esm_embeddings: Mapping[str, Any] | np.ndarray | mx.array | Path | str | None,
) -> np.ndarray | mx.array | Path | str | None:
    """Resolve an explicit user-provided ESM embedding for a single protein sequence."""
    if esm_embeddings is None:
        return None
    if isinstance(esm_embeddings, Mapping):
        seq_md5 = hashlib.md5(sequence.encode("utf-8")).hexdigest()
        for key in (seq_md5, sequence, "A", ""):
            if key in esm_embeddings:
                return esm_embeddings[key]
        if len(esm_embeddings) == 1:
            return next(iter(esm_embeddings.values()))
        return None
    return esm_embeddings


@dataclass(frozen=True)
class AffinityPrediction:
    """Structured binding-affinity and distogram-entropy prediction from ``Nesso``.

    - ``to_affinity_json()`` returns the exact 11 upstream ``affinity.json`` keys.
    - ``to_flat_row()`` returns the exact 8 ``nesso-mlx screen`` table columns
      including ``pIC50 = 6.0 - affinity_pred_value`` and ``uncertainty = |v1 - v2|``.
    """

    record_id: str
    smiles: str | None
    affinity_pred_value: float
    pIC50: float
    affinity_pred_value1: float
    affinity_pred_value2: float
    uncertainty: float
    affinity_logits_binary: float
    affinity_probability_binary: float
    entropy_pp: float
    entropy_pl: float
    entropy_ll: float
    entropy_crop_pp: float
    entropy_crop_pl: float
    entropy_crop_ll: float
    metadata: dict[str, mx.array] | None = None

    @property
    def id(self) -> str:
        """Alias for ``record_id`` matching screening table conventions."""
        return self.record_id

    @classmethod
    def from_forward_outputs(
        cls,
        outputs: Mapping[str, Any],
        *,
        record_id: str = "complex",
        smiles: str | None = None,
        include_metadata: bool = False,
    ) -> AffinityPrediction:
        """Build an ``AffinityPrediction`` from ``Nesso.forward()`` outputs."""
        v = _scalar_float(outputs.get("affinity_pred_value"))
        v1 = _scalar_float(outputs.get("affinity_pred_value1"), default=v)
        v2 = _scalar_float(outputs.get("affinity_pred_value2"), default=v)
        logits_bin = _scalar_float(outputs.get("affinity_logits_binary"))
        prob_bin = _scalar_float(outputs.get("affinity_probability_binary"))
        meta = outputs.get("metadata") if include_metadata else None
        return cls(
            record_id=record_id,
            smiles=smiles,
            affinity_pred_value=v,
            pIC50=6.0 - v,
            affinity_pred_value1=v1,
            affinity_pred_value2=v2,
            uncertainty=abs(v1 - v2),
            affinity_logits_binary=logits_bin,
            affinity_probability_binary=prob_bin,
            entropy_pp=_scalar_float(outputs.get("entropy_pp")),
            entropy_pl=_scalar_float(outputs.get("entropy_pl")),
            entropy_ll=_scalar_float(outputs.get("entropy_ll")),
            entropy_crop_pp=_scalar_float(outputs.get("entropy_crop_pp")),
            entropy_crop_pl=_scalar_float(outputs.get("entropy_crop_pl")),
            entropy_crop_ll=_scalar_float(outputs.get("entropy_crop_ll")),
            metadata=meta if isinstance(meta, dict) else None,
        )

    def to_affinity_json(self) -> dict[str, float]:
        """Serialize the exact 11 float keys written to upstream ``affinity.json``."""
        return {
            "entropy_pp": self.entropy_pp,
            "entropy_pl": self.entropy_pl,
            "entropy_ll": self.entropy_ll,
            "entropy_crop_pp": self.entropy_crop_pp,
            "entropy_crop_pl": self.entropy_crop_pl,
            "entropy_crop_ll": self.entropy_crop_ll,
            "affinity_pred_value": self.affinity_pred_value,
            "affinity_pred_value1": self.affinity_pred_value1,
            "affinity_pred_value2": self.affinity_pred_value2,
            "affinity_logits_binary": self.affinity_logits_binary,
            "affinity_probability_binary": self.affinity_probability_binary,
        }

    def to_flat_row(self) -> dict[str, Any]:
        """Serialize the exact 8 columns for ``nesso-mlx screen`` CSV/JSON outputs."""
        return {
            "id": self.record_id,
            "smiles": self.smiles if self.smiles is not None else "",
            "affinity_pred_value": self.affinity_pred_value,
            "pIC50": self.pIC50,
            "affinity_pred_value1": self.affinity_pred_value1,
            "affinity_pred_value2": self.affinity_pred_value2,
            "uncertainty": self.uncertainty,
            "affinity_probability_binary": self.affinity_probability_binary,
        }

    # Backwards-compatible aliases
    to_affinity_json_dict = to_affinity_json
    to_screen_dict = to_flat_row


class Nesso(nn.Module):
    """Pure-MLX Nesso-1 coarse-grained cofolding binding-affinity model."""

    def __init__(
        self,
        config: NessoConfig,
        *,
        use_kernels: bool = True,
        chunk_size_tri_attn: int | None = None,
        precision: PrecisionMode = "fp32",
        backend: BackendKind | None = None,
        device_profile: DeviceProfile | None = None,
        memory_manager: MemoryManager | None = None,
        model_dir: Path | None = None,
        ccd_path: Path | None = None,
        revision: str | None = None,
        esm_repo: str = DEFAULT_ESM_REPO,
        esm_revision: str | None = DEFAULT_ESM_REVISION,
        esm_precision: PrecisionMode = "fp32",
        offline: bool = False,
        use_sqlite_ccd: bool = True,
    ) -> None:
        super().__init__()
        self.config = config
        self.device_profile: DeviceProfile = (
            device_profile if device_profile is not None else detect_device_profile()
        )
        self.backend: BackendKind = (
            backend if backend is not None else self.device_profile.backend
        )
        self.use_kernels = bool(use_kernels and self.backend == "metal")
        self.chunk_size_tri_attn = chunk_size_tri_attn
        self.precision: PrecisionMode = precision
        self.compute_dtype: mx.Dtype = precision_to_dtype(precision)
        self.memory_manager: MemoryManager = (
            memory_manager
            if memory_manager is not None
            else MemoryManager(self.device_profile)
        )
        self.checkpoint_paths: CheckpointPaths | None = None
        self.model_dir: Path = (
            model_dir if model_dir is not None else resolve_model_dir()
        )
        self._ccd_override: Path | None = ccd_path
        self.revision: str | None = revision
        self.esm_repo: str = esm_repo
        self.esm_revision: str | None = esm_revision
        self.esm_precision: PrecisionMode = esm_precision
        self.offline: bool = offline
        self.use_sqlite_ccd: bool = use_sqlite_ccd

        self._ccd_store: CCDStore | None = None
        self._esm_embedder: ESM2Embedder | None = None

        emb_cfg = config.embedder_args
        self.input_embedder = InputEmbedder(
            atom_s=config.atom_s,
            atom_z=config.atom_z,
            token_s=config.token_s,
            token_z=config.token_z,
            atoms_per_window_queries=config.atoms_per_window_queries,
            atoms_per_window_keys=config.atoms_per_window_keys,
            atom_feature_dim=config.atom_feature_dim,
            atom_encoder_depth=emb_cfg.atom_encoder_depth,
            atom_encoder_heads=emb_cfg.atom_encoder_heads,
            add_cyclic_flag=emb_cfg.add_cyclic_flag,
            add_mol_type_feat=emb_cfg.add_mol_type_feat,
            use_no_atom_char=emb_cfg.use_no_atom_char,
            add_additional_atom_features=emb_cfg.add_additional_atom_features,
        )

        self.rel_pos = RelativePositionEncoder(config.token_z)

        self.z_init_1 = nn.Linear(config.token_s, config.token_z, bias=False)
        self.z_init_2 = nn.Linear(config.token_s, config.token_z, bias=False)
        self.token_bonds = nn.Linear(1, config.token_z, bias=False)
        self.token_bonds_type = nn.Embedding(NUM_BOND_TYPES + 1, config.token_z)

        self.z_norm = FP32LayerNorm(config.token_z)
        self.z_recycle = nn.Linear(config.token_z, config.token_z, bias=False)

        esm_cfg = config.esm_module_args
        self.esm_module = ESMModule(
            token_s=config.token_s,
            token_z=config.token_z,
            esm_embed_dim=esm_cfg.esm_embed_dim,
            use_esm_all_layers=esm_cfg.use_esm_all_layers,
            esm_num_layers=esm_cfg.esm_num_layers,
            dropout=esm_cfg.dropout,
        )

        pf_cfg = config.pairformer_model_args
        self.pairformer_module = PairformerNoSeqModule(
            token_z=config.token_z,
            num_blocks=pf_cfg.num_blocks,
            dropout=pf_cfg.dropout,
            pairwise_head_width=pf_cfg.pairwise_head_width,
            pairwise_num_heads=pf_cfg.pairwise_num_heads,
            post_layer_norm=pf_cfg.post_layer_norm,
            activation_checkpointing=pf_cfg.activation_checkpointing,
        )

        self.distogram_head = nn.Linear(config.token_z, config.num_dist_bins, bias=True)

        self.affinity_prediction = config.affinity_prediction
        if self.affinity_prediction:
            self.affinity_module: AffinityModule | None = AffinityModule(
                token_s=config.token_s,
                token_z=config.token_z,
                config=config.affinity_model_args,
            )
            self.affinity_module2: AffinityModule | None = AffinityModule(
                token_s=config.token_s,
                token_z=config.token_z,
                config=config.effective_affinity_model_args2,
            )
        else:
            self.affinity_module = None
            self.affinity_module2 = None

        # Inference-only model: disable dropout by default.
        self.eval()

    def _execution_stream(self) -> AbstractContextManager[Any]:
        """Scope MLX ops to the model's resolved backend without mutating global default device."""
        if self.backend == "cpu":
            return mx.stream(mx.cpu)
        if self.backend in {"metal", "cuda"}:
            try:
                if mx.default_device().type != mx.gpu:
                    is_avail = getattr(mx, "is_available", None)
                    if callable(is_avail) and is_avail(mx.gpu):
                        return mx.stream(mx.gpu)
            except (RuntimeError, ValueError, AttributeError):
                pass
        return nullcontext()

    @classmethod
    def from_pretrained(
        cls,
        checkpoint_dir: str | Path | None = None,
        *,
        model_dir: str | Path | None = None,
        cache_dir: str | Path | None = None,
        checkpoint: str | Path | None = None,
        ccd: str | Path | None = None,
        precision: str = "auto",
        backend: str = "auto",
        use_kernels: bool = True,
        revision: str | None = None,
        esm_repo: str | None = None,
        esm_revision: str | None = None,
        offline: bool = False,
        allow_auto_bf16: bool = False,
        phase2_fp16_validated: bool = True,
        esm_precision: str = "fp32",
        use_sqlite_ccd: bool = True,
        chunk_size_tri_attn: int | None = None,
        strict: bool = True,
        configure_cache: bool = True,
    ) -> Nesso:
        """Load ``Nesso`` from a local checkpoint directory or managed ``model_dir``.

        Integrates ``assets.py`` (pinned HF revisions & local ``./.model`` layout),
        ``runtime.py`` (Metal/CUDA/CPU backend resolution, precision dispatch, buffer
        cache limits), lazy ``CCDStore`` (SQLite or verified ``ccd.pkl``), and vendored
        ``ESM2Embedder`` (defaulting to ``fp32`` per #56).
        """
        if (
            checkpoint_dir is not None
            and checkpoint is not None
            and Path(checkpoint_dir).resolve() != Path(checkpoint).resolve()
        ):
            raise ValueError(
                "Conflicting checkpoint paths passed via 'checkpoint_dir' and 'checkpoint'."
            )
        effective_checkpoint = checkpoint if checkpoint is not None else checkpoint_dir
        effective_model_dir = model_dir
        if effective_checkpoint is None and effective_model_dir is not None:
            candidate = Path(effective_model_dir).expanduser()
            if (candidate / "hparams.json").is_file() and (
                candidate / "model.safetensors"
            ).is_file():
                effective_checkpoint = candidate
                effective_model_dir = None

        resolved_backend, profile = resolve_backend(backend)
        resolved_precision = resolve_precision(
            precision,
            profile,
            allow_auto_bf16=allow_auto_bf16,
            phase2_fp16_validated=phase2_fp16_validated,
        )
        compute_dtype = precision_to_dtype(resolved_precision)
        effective_use_kernels = bool(use_kernels and profile.supports_metal_kernels)

        resolved_root = resolve_model_dir(
            cache=cache_dir, model_dir=effective_model_dir
        )
        paths = resolve_checkpoint(
            checkpoint=effective_checkpoint,
            cache=cache_dir,
            model_dir=effective_model_dir,
            revision=revision,
            offline=offline,
        )
        config = NessoConfig.from_json(paths.hparams_path)

        resolved_esm_precision = resolve_precision(esm_precision, profile)
        effective_esm_repo = esm_repo if esm_repo is not None else DEFAULT_ESM_REPO
        effective_esm_revision = (
            esm_revision
            if esm_revision is not None
            else (
                DEFAULT_ESM_REVISION if effective_esm_repo == DEFAULT_ESM_REPO else None
            )
        )

        mem_mgr = MemoryManager(profile)
        if configure_cache:
            mem_mgr.configure()

        model = cls(
            config=config,
            use_kernels=effective_use_kernels,
            chunk_size_tri_attn=chunk_size_tri_attn,
            precision=resolved_precision,
            backend=resolved_backend,
            device_profile=profile,
            memory_manager=mem_mgr,
            model_dir=resolved_root,
            ccd_path=Path(ccd).expanduser() if ccd is not None else None,
            revision=revision,
            esm_repo=effective_esm_repo,
            esm_revision=effective_esm_revision,
            esm_precision=resolved_esm_precision,
            offline=offline,
            use_sqlite_ccd=use_sqlite_ccd,
        )
        with model._execution_stream():
            load_nesso_weights(
                model,
                paths.weights_path,
                compute_dtype=compute_dtype,
                strict=strict,
            )
        model.checkpoint_paths = paths
        model.eval()
        return model

    def _get_ccd_store(self) -> CCDStore:
        """Lazily open the CCD store (preferring lightweight SQLite index when present)."""
        if self._ccd_store is not None and not self._ccd_store.is_closed:
            return self._ccd_store

        if self._ccd_override is not None:
            p = self._ccd_override
            if p.suffix.lower() in {".sqlite", ".sqlite3", ".db"}:
                self._ccd_store = CCDStore.from_sqlite(p)
            else:
                ccd_file = resolve_ccd(
                    ccd=p,
                    model_dir=self.model_dir,
                    revision=self.revision,
                    offline=self.offline,
                )
                self._ccd_store = open_ccd(
                    ccd_file,
                    model_dir=self.model_dir,
                    prefer_sqlite=False,
                    verify_default_sha256=False,
                    warn_on_custom=False,
                )
            return self._ccd_store

        sqlite_path = default_ccd_sqlite_path(self.model_dir)
        if self.use_sqlite_ccd and sqlite_path.is_file():
            self._ccd_store = CCDStore.from_sqlite(sqlite_path)
            return self._ccd_store

        ccd_pkl = resolve_ccd(
            ccd=None,
            model_dir=self.model_dir,
            revision=self.revision,
            offline=self.offline,
        )
        self._ccd_store = open_ccd(
            ccd_pkl,
            model_dir=self.model_dir,
            prefer_sqlite=False,
            verify_default_sha256=False,
            warn_on_custom=False,
        )
        return self._ccd_store

    def _get_esm_embedder(self) -> ESM2Embedder:
        """Lazily construct the composite-key cached vendored ``ESM2Embedder``."""
        if self._esm_embedder is None:
            esm_paths = resolve_esm_weights(
                model_dir=self.model_dir,
                esm_repo=self.esm_repo,
                esm_revision=self.esm_revision,
                offline=self.offline,
            )
            revision_tag = (
                esm_paths.revision
                if esm_paths.revision is not None
                else (
                    DEFAULT_ESM2_REVISION
                    if self.esm_repo == DEFAULT_ESM2_REPO
                    else "custom"
                )
            )
            self._esm_embedder = ESM2Embedder(
                model_dir=self.model_dir,
                weights_path=esm_paths.weights_path,
                config_path=esm_paths.config_path,
                esm_repo=self.esm_repo,
                esm_revision=revision_tag,
                precision=self.esm_precision,
                use_cache=True,
            )
        return self._esm_embedder

    def _embed_sequences(self, sequences: Sequence[str]) -> dict[str, mx.array]:
        """Compute or load cached ESM-2 embeddings for unique sequences, unloading if needed."""
        unique_seqs = list(dict.fromkeys(sequences))
        if not unique_seqs:
            return {}
        embedder = self._get_esm_embedder()
        max_len = max(len(s) for s in unique_seqs)
        should_unload = self.device_profile.should_unload_esm(max_len)
        with self._execution_stream():
            embeddings = embedder.embed_many(unique_seqs, unload_after=should_unload)
        if should_unload:
            self.memory_manager.on_esm_unloaded()
        return embeddings

    def unload_esm(self) -> None:
        """Explicitly unload resident ESM-2 weights and reclaim Metal buffer cache."""
        if self._esm_embedder is not None:
            self._esm_embedder.unload()
            self.memory_manager.on_esm_unloaded()

    def close(self) -> None:
        """Release resident CCD and ESM-2 resources."""
        if self._ccd_store is not None and not self._ccd_store.is_closed:
            self._ccd_store.close()
        self._ccd_store = None
        self.unload_esm()

    def _promote_weights_to_fp32(self) -> list[tuple[str, mx.array]]:
        """Promote model weights to ``fp32`` for NaN/Inf fallback, returning previous snapshot."""
        flat: dict[str, mx.array] = dict(tree_flatten(self.parameters()))
        previous: list[tuple[str, mx.array]] = list(flat.items())
        if (
            self.checkpoint_paths is not None
            and self.checkpoint_paths.weights_path.is_file()
        ):
            load_nesso_weights(
                self,
                self.checkpoint_paths.weights_path,
                compute_dtype=mx.float32,
                strict=True,
            )
        else:
            fp32_params: list[tuple[str, mx.array]] = [
                (k, v.astype(mx.float32) if mx.issubdtype(v.dtype, mx.floating) else v)
                for k, v in previous
            ]
            self.load_weights(fp32_params, strict=True)
            mx.eval(self.parameters())
        return previous

    def _build_target_cache(
        self,
        sequence: str,
        feats: Mapping[str, mx.array],
    ) -> TargetProjectionCache | None:
        """Precompute M0-verified strictly ligand-independent target projections once."""
        n_prot = len(sequence)
        n_total = int(feats["token_pad_mask"].shape[1])
        if (
            n_prot <= 0
            or n_prot >= n_total
            or int(feats["token_pad_mask"].shape[0]) != 1
        ):
            return None

        with self._execution_stream():
            s_esm_prot = feats["s_esm"][:, :n_prot, :]
            esm_mlp_prot = self.esm_module.project_esm(s_esm_prot)
            zero_shape = (
                (1, 1, s_esm_prot.shape[2], s_esm_prot.shape[3])
                if s_esm_prot.ndim == 4
                else (1, 1, s_esm_prot.shape[-1])
            )
            esm_mlp_zero = self.esm_module.project_esm(
                mx.zeros(zero_shape, dtype=s_esm_prot.dtype)
            )
            aff1_proj = (
                self.affinity_module.project_esm(s_esm_prot)
                if self.affinity_module is not None
                else None
            )
            aff2_proj = (
                self.affinity_module2.project_esm(s_esm_prot)
                if self.affinity_module2 is not None
                else None
            )
            res_type_emb_prot = self.input_embedder.encode_res_type(
                feats["res_type"][:, :n_prot, :]
            )
            rel_pos_prot = self.rel_pos.encode_slice(feats, 0, n_prot)

            eval_targets: list[mx.array] = [
                esm_mlp_prot,
                esm_mlp_zero,
                res_type_emb_prot,
                rel_pos_prot,
            ]
            if aff1_proj is not None:
                eval_targets.append(aff1_proj)
            if aff2_proj is not None:
                eval_targets.append(aff2_proj)
            mx.eval(*eval_targets)

        return TargetProjectionCache(
            sequence=sequence,
            n_prot=n_prot,
            precision=self.precision,
            esm_mlp_prot=esm_mlp_prot,
            esm_mlp_zero=esm_mlp_zero,
            aff1_esm_proj_prot=aff1_proj,
            aff2_esm_proj_prot=aff2_proj,
            res_type_emb_prot=res_type_emb_prot,
            rel_pos_prot=rel_pos_prot,
        )

    def _compute_initial_pair(
        self,
        s_inputs: mx.array,
        feats: Mapping[str, mx.array],
        *,
        prot_rel_pos: mx.array | None = None,
    ) -> mx.array:
        w_dtype = self.z_init_1.weight.dtype
        s_w = s_inputs if s_inputs.dtype == w_dtype else s_inputs.astype(w_dtype)
        rel_pos = self.rel_pos(feats, prot_rel_pos=prot_rel_pos)
        z_init = (
            self.z_init_1(s_w)[:, :, None, :] + self.z_init_2(s_w)[:, None, :, :]
        ).astype(mx.float32)
        z_init = z_init + rel_pos.astype(mx.float32)
        z_init = z_init + self.token_bonds(feats["token_bonds"].astype(w_dtype)).astype(
            mx.float32
        )
        z_init = z_init + self.token_bonds_type(
            feats["type_bonds"].astype(mx.int32)
        ).astype(mx.float32)
        return z_init

    def _resolve_esm_proj_full(
        self,
        s_esm: mx.array,
        target_cache: TargetProjectionCache | None,
    ) -> mx.array:
        """Compute ``esm_module.project_esm(s_esm)`` once, reusing cached protein rows when valid."""
        if (
            target_cache is not None
            and target_cache.precision == self.precision
            and s_esm.shape[0] == 1
            and int(s_esm.shape[1]) > target_cache.n_prot
        ):
            n_lig = int(s_esm.shape[1]) - target_cache.n_prot
            token_s = int(target_cache.esm_mlp_zero.shape[-1])
            lig_part = mx.broadcast_to(target_cache.esm_mlp_zero, (1, n_lig, token_s))
            return mx.concatenate([target_cache.esm_mlp_prot, lig_part], axis=1)
        return self.esm_module.project_esm(s_esm)

    def _finish_after_recycles(
        self,
        *,
        z: mx.array,
        s_inputs: mx.array,
        feats_full: Mapping[str, mx.array],
        active_feats: Mapping[str, mx.array],
        pdistogram_full: mx.array | None,
        keep_for_merge: mx.array | None,
        eff_aff_cutoff: float,
        eff_pose_cutoff: float,
        compute_entropies: bool,
        save_metadata: bool,
        target_cache: TargetProjectionCache | None,
        dict_out: dict[str, Any],
    ) -> dict[str, Any]:
        """Run distogram merge, entropies, 2-member affinity readout, and metadata packing."""
        pdistogram_crop = compute_distogram_logits(z, self.distogram_head)
        pdistogram_local = pdistogram_crop

        if pdistogram_full is not None and keep_for_merge is not None:
            merged_pdist = mx.array(pdistogram_full)
            merged_pdist[0, keep_for_merge[:, None], keep_for_merge[None, :], :] = (
                pdistogram_crop[0]
            )
            dict_out["pdistogram"] = merged_pdist
        else:
            dict_out["pdistogram"] = pdistogram_crop

        dict_out["z"] = z

        if compute_entropies or save_metadata:
            z_exp_full = compute_expected_distance(
                dict_out["pdistogram"],
                min_dist=self.config.min_dist,
                max_dist=self.config.max_dist,
            )
            pocket_mask_full_f = get_pocket_mask(
                z_exp_full, feats_full, cutoff=eff_pose_cutoff
            )
            dict_out["pocket_mask"] = pocket_mask_full_f
            dict_out["token_mask"] = (
                feats_full["token_pad_mask"].astype(mx.float32) * pocket_mask_full_f
            )
            if compute_entropies:
                dict_out.update(
                    compute_all_distogram_entropies(
                        dict_out["pdistogram"], feats_full, pocket_mask_full_f
                    )
                )

        if (
            self.affinity_prediction
            and self.affinity_module is not None
            and self.affinity_module2 is not None
        ):
            z_exp_local = compute_expected_distance(
                pdistogram_local,
                min_dist=self.config.min_dist,
                max_dist=self.config.max_dist,
            )
            pocket_mask_local = get_pocket_mask(
                z_exp_local, active_feats, cutoff=eff_aff_cutoff
            )[0].astype(mx.bool_)
            mx.eval(pocket_mask_local)
            keep_aff = mx.array(
                np.flatnonzero(np.asarray(pocket_mask_local)), dtype=mx.int32
            )
            dict_out["affinity_keep_indices"] = keep_aff

            s_aff = s_inputs[:, keep_aff]
            z_aff = crop_pair_tensor(z, keep_aff)
            pdist_logits = crop_pair_tensor(pdistogram_local, keep_aff)
            pdistogram_aff = mx.softmax(pdist_logits.astype(mx.float32), axis=-1)
            feats_aff = crop_feats_by_indices(
                active_feats, keep_aff, AFFINITY_CROP_FEAT_KEYS
            )

            aff1_esm_proj: mx.array | None = None
            aff2_esm_proj: mx.array | None = None
            if (
                target_cache is not None
                and target_cache.precision == self.precision
                and target_cache.aff1_esm_proj_prot is not None
                and target_cache.aff2_esm_proj_prot is not None
                and int(s_aff.shape[0]) == 1
            ):
                orig_idx = (
                    keep_for_merge[keep_aff] if keep_for_merge is not None else keep_aff
                )
                safe_idx = mx.minimum(
                    orig_idx, mx.array(target_cache.n_prot - 1, dtype=mx.int32)
                )
                aff1_esm_proj = target_cache.aff1_esm_proj_prot[:, safe_idx]
                aff2_esm_proj = target_cache.aff2_esm_proj_prot[:, safe_idx]

            out_aff1 = self.affinity_module(
                s_inputs=s_aff,
                z=z_aff,
                pdistogram=pdistogram_aff,
                feats=feats_aff,
                use_kernels=self.use_kernels,
                chunk_size_tri_attn=self.chunk_size_tri_attn,
                s_esm_proj=aff1_esm_proj,
            )
            out_aff2 = self.affinity_module2(
                s_inputs=s_aff,
                z=z_aff,
                pdistogram=pdistogram_aff,
                feats=feats_aff,
                use_kernels=self.use_kernels,
                chunk_size_tri_attn=self.chunk_size_tri_attn,
                s_esm_proj=aff2_esm_proj,
            )
            dict_out.update(aggregate_affinity_ensemble(out_aff1, out_aff2))

        if save_metadata:
            n_full = int(feats_full["token_pad_mask"].shape[1])
            if keep_for_merge is not None:
                mx.eval(keep_for_merge)
                refine_mask_np = np.zeros(n_full, dtype=bool)
                keep_np = np.asarray(keep_for_merge, dtype=np.int64)
                refine_mask_np[keep_np] = True
                refine_mask_full = mx.array(refine_mask_np, dtype=mx.bool_)
                mol_type_refined = feats_full["mol_type"][0][keep_for_merge].astype(
                    mx.int64
                )
            else:
                refine_mask_full = feats_full["token_pad_mask"][0].astype(mx.bool_)
                mx.eval(refine_mask_full)
                keep_idx = mx.array(
                    np.flatnonzero(np.asarray(refine_mask_full)), dtype=mx.int32
                )
                mol_type_refined = feats_full["mol_type"][0][keep_idx].astype(mx.int64)

            pocket_mask_full_bool = (
                dict_out["pocket_mask"][0].astype(mx.bool_) & refine_mask_full
            )
            dict_out["metadata"] = {
                "z": z[0].astype(mx.bfloat16),
                "pdistogram": dict_out["pdistogram"][0].astype(mx.float32),
                "refine_mask": refine_mask_full,
                "pocket_mask": pocket_mask_full_bool,
                "token_pad_mask": feats_full["token_pad_mask"][0].astype(mx.float32),
                "mol_type": mol_type_refined,
            }

        return dict_out

    def _forward_impl(
        self,
        feats: Mapping[str, mx.array],
        *,
        recycling_steps: int | None = None,
        refine_protein_inference: bool | None = None,
        refine_protein_cutoff: float | None = None,
        refine_protein_tokens_budget: int | None = None,
        affinity_protein_cutoff: float | None = None,
        pose_protein_cutoff: float | None = None,
        compute_entropies: bool = True,
        save_metadata: bool = False,
        return_intermediates: bool = False,
        target_cache: TargetProjectionCache | None = None,
        on_recycle_step: Callable[[int, int], None] | None = None,
    ) -> dict[str, Any]:
        """Execute the two-stage Nesso-1 forward pass with AMP ``fp32`` residual stream."""
        pa = self.config.predict_args
        eff_recycling_steps = (
            pa.recycling_steps if recycling_steps is None else recycling_steps
        )
        eff_refine = (
            pa.refine_protein_inference
            if refine_protein_inference is None
            else refine_protein_inference
        )
        eff_refine_cutoff = (
            pa.refine_protein_cutoff
            if refine_protein_cutoff is None
            else refine_protein_cutoff
        )
        eff_refine_budget = (
            pa.refine_protein_tokens_budget
            if refine_protein_tokens_budget is None
            else refine_protein_tokens_budget
        )
        eff_aff_cutoff = (
            pa.affinity_protein_cutoff
            if affinity_protein_cutoff is None
            else affinity_protein_cutoff
        )
        eff_pose_cutoff = (
            pa.pose_protein_cutoff
            if pose_protein_cutoff is None
            else pose_protein_cutoff
        )

        dict_out: dict[str, Any] = {}
        active_cache = (
            target_cache
            if (
                target_cache is not None
                and target_cache.precision == self.precision
                and int(feats["token_pad_mask"].shape[0]) == 1
                and int(feats["token_pad_mask"].shape[1]) > target_cache.n_prot
            )
            else None
        )

        # Keep s_inputs, z_init, and residual stream z strictly in fp32 (AMP-style).
        s_inputs = self.input_embedder(
            feats,
            prot_res_type_emb=(
                active_cache.res_type_emb_prot if active_cache is not None else None
            ),
        ).astype(mx.float32)
        z_init = self._compute_initial_pair(
            s_inputs,
            feats,
            prot_rel_pos=(
                active_cache.rel_pos_prot if active_cache is not None else None
            ),
        )
        z = mx.zeros_like(z_init)

        active_feats: Mapping[str, mx.array] = feats
        mask = active_feats["token_pad_mask"].astype(mx.float32)
        pair_mask = mask[:, :, None] * mask[:, None, :]
        s_esm = active_feats["s_esm"]
        s_esm_proj_active = self._resolve_esm_proj_full(s_esm, active_cache)

        pdistogram_full: mx.array | None = None
        keep_for_merge: mx.array | None = None
        refine_pocket = eff_refine and eff_recycling_steps >= 1

        total_passes = eff_recycling_steps + 1
        for step_idx in range(total_passes):
            z = run_recycle_iteration(
                z=z,
                z_init=z_init,
                s_inputs=s_inputs,
                s_esm=s_esm,
                pair_mask=pair_mask,
                z_norm=self.z_norm,
                z_recycle=self.z_recycle,
                esm_module=self.esm_module,
                pairformer_module=self.pairformer_module,
                use_kernels=self.use_kernels,
                chunk_size_tri_attn=self.chunk_size_tri_attn,
                s_esm_proj=s_esm_proj_active,
            )

            if refine_pocket and step_idx == 0:
                pdistogram_full = compute_distogram_logits(z, self.distogram_head)
                keep_t = select_refine_indices(
                    pdistogram_full,
                    active_feats,
                    cutoff=eff_refine_cutoff,
                    max_tokens=eff_refine_budget,
                    min_dist=self.config.min_dist,
                    max_dist=self.config.max_dist,
                )
                keep_for_merge = keep_t
                dict_out["keep_indices"] = keep_t
                dict_out["crop_protein_tokens"] = keep_t
                if return_intermediates:
                    dict_out["z_pass1"] = z

                s_esm_proj_active = s_esm_proj_active[:, keep_t]
                # Slice full-N trunk tensors to N_crop and reclaim full-N Metal buffers.
                z, z_init, s_inputs, active_feats = crop_trunk_state_and_release(
                    z=z,
                    z_init=z_init,
                    s_inputs=s_inputs,
                    feats=active_feats,
                    keep_indices=keep_t,
                    memory_manager=self.memory_manager,
                )
                s_esm = active_feats["s_esm"]
                mask = active_feats["token_pad_mask"].astype(mx.float32)
                pair_mask = mask[:, :, None] * mask[:, None, :]

            if on_recycle_step is not None:
                mx.eval(z)
                on_recycle_step(step_idx + 1, total_passes)

        return self._finish_after_recycles(
            z=z,
            s_inputs=s_inputs,
            feats_full=feats,
            active_feats=active_feats,
            pdistogram_full=pdistogram_full,
            keep_for_merge=keep_for_merge,
            eff_aff_cutoff=eff_aff_cutoff,
            eff_pose_cutoff=eff_pose_cutoff,
            compute_entropies=compute_entropies,
            save_metadata=save_metadata,
            target_cache=active_cache,
            dict_out=dict_out,
        )

    def _run_pass1_to_crop(
        self,
        feats: Mapping[str, mx.array],
        *,
        orig_idx: int,
        record_id: str,
        smiles: str,
        eff_refine_cutoff: float,
        eff_refine_budget: int,
        target_cache: TargetProjectionCache | None,
    ) -> _CroppedTrunkState:
        """Execute Pass 1 (``B=1``) and crop trunk state to ``N_crop`` for batched recycles."""
        with self._execution_stream():
            active_cache = (
                target_cache
                if (
                    target_cache is not None
                    and target_cache.precision == self.precision
                    and int(feats["token_pad_mask"].shape[0]) == 1
                    and int(feats["token_pad_mask"].shape[1]) > target_cache.n_prot
                )
                else None
            )
            s_inputs = self.input_embedder(
                feats,
                prot_res_type_emb=(
                    active_cache.res_type_emb_prot if active_cache is not None else None
                ),
            ).astype(mx.float32)
            z_init = self._compute_initial_pair(
                s_inputs,
                feats,
                prot_rel_pos=(
                    active_cache.rel_pos_prot if active_cache is not None else None
                ),
            )
            z = mx.zeros_like(z_init)
            mask = feats["token_pad_mask"].astype(mx.float32)
            pair_mask = mask[:, :, None] * mask[:, None, :]
            s_esm = feats["s_esm"]
            s_esm_proj_full = self._resolve_esm_proj_full(s_esm, active_cache)

            z = run_recycle_iteration(
                z=z,
                z_init=z_init,
                s_inputs=s_inputs,
                s_esm=s_esm,
                pair_mask=pair_mask,
                z_norm=self.z_norm,
                z_recycle=self.z_recycle,
                esm_module=self.esm_module,
                pairformer_module=self.pairformer_module,
                use_kernels=self.use_kernels,
                chunk_size_tri_attn=self.chunk_size_tri_attn,
                s_esm_proj=s_esm_proj_full,
            )
            pdistogram_full = compute_distogram_logits(z, self.distogram_head)
            keep_t = select_refine_indices(
                pdistogram_full,
                feats,
                cutoff=eff_refine_cutoff,
                max_tokens=eff_refine_budget,
                min_dist=self.config.min_dist,
                max_dist=self.config.max_dist,
            )
            s_esm_proj_crop = s_esm_proj_full[:, keep_t]
            mx.eval(pdistogram_full, s_esm_proj_crop)
            z_crop, z_init_crop, s_inputs_crop, active_feats = (
                crop_trunk_state_and_release(
                    z=z,
                    z_init=z_init,
                    s_inputs=s_inputs,
                    feats=feats,
                    keep_indices=keep_t,
                    memory_manager=self.memory_manager,
                )
            )
            return _CroppedTrunkState(
                orig_idx=orig_idx,
                record_id=record_id,
                smiles=smiles,
                feats_full=feats,
                z_crop=z_crop,
                z_init_crop=z_init_crop,
                s_inputs_crop=s_inputs_crop,
                active_feats=active_feats,
                s_esm_proj_crop=s_esm_proj_crop,
                pdistogram_full=pdistogram_full,
                keep_for_merge=keep_t,
                n_crop=int(z_crop.shape[1]),
            )

    def _run_cropped_recycles_batch(
        self,
        states: Sequence[_CroppedTrunkState],
        *,
        eff_recycling_steps: int,
        eff_refine_cutoff: float,
        eff_refine_budget: int,
        eff_aff_cutoff: float,
        eff_pose_cutoff: float,
        save_metadata: bool,
        target_cache: TargetProjectionCache | None,
    ) -> list[AffinityPrediction]:
        """Run Recycles 2..R batched across ``len(states)`` cropped complexes on GPU."""
        with self._execution_stream():
            n_max = max(st.n_crop for st in states)
            z_b = mx.concatenate(
                [_pad_2d_pair(st.z_crop, n_max) for st in states], axis=0
            )
            z_init_b = mx.concatenate(
                [_pad_2d_pair(st.z_init_crop, n_max) for st in states], axis=0
            )
            s_inputs_b = mx.concatenate(
                [_pad_1d_token(st.s_inputs_crop, n_max) for st in states], axis=0
            )
            s_esm_b = mx.concatenate(
                [_pad_1d_token(st.active_feats["s_esm"], n_max) for st in states],
                axis=0,
            )
            s_esm_proj_b = mx.concatenate(
                [_pad_1d_token(st.s_esm_proj_crop, n_max) for st in states], axis=0
            )
            mask_b = mx.concatenate(
                [
                    _pad_1d_token(
                        st.active_feats["token_pad_mask"].astype(mx.float32), n_max
                    )
                    for st in states
                ],
                axis=0,
            )
            pair_mask_b = mask_b[:, :, None] * mask_b[:, None, :]

            for _ in range(1, eff_recycling_steps + 1):
                z_b = run_recycle_iteration(
                    z=z_b,
                    z_init=z_init_b,
                    s_inputs=s_inputs_b,
                    s_esm=s_esm_b,
                    pair_mask=pair_mask_b,
                    z_norm=self.z_norm,
                    z_recycle=self.z_recycle,
                    esm_module=self.esm_module,
                    pairformer_module=self.pairformer_module,
                    use_kernels=self.use_kernels,
                    chunk_size_tri_attn=self.chunk_size_tri_attn,
                    s_esm_proj=s_esm_proj_b,
                )
            mx.eval(z_b)

            preds: list[AffinityPrediction] = []
            for idx, st in enumerate(states):
                n_c = st.n_crop
                z_item = z_b[idx : idx + 1, :n_c, :n_c, :]
                out_item = self._finish_after_recycles(
                    z=z_item,
                    s_inputs=st.s_inputs_crop,
                    feats_full=st.feats_full,
                    active_feats=st.active_feats,
                    pdistogram_full=st.pdistogram_full,
                    keep_for_merge=st.keep_for_merge,
                    eff_aff_cutoff=eff_aff_cutoff,
                    eff_pose_cutoff=eff_pose_cutoff,
                    compute_entropies=True,
                    save_metadata=save_metadata,
                    target_cache=target_cache,
                    dict_out={
                        "keep_indices": st.keep_for_merge,
                        "crop_protein_tokens": st.keep_for_merge,
                    },
                )
                if self.precision != "fp32" and has_non_finite(
                    out_item.get("z"),
                    out_item.get("pdistogram"),
                    out_item.get("affinity_pred_value"),
                    out_item.get("affinity_probability_binary"),
                ):
                    # Automatic fp32 single-complex retry if any batched item hits NaN/Inf.
                    out_item = self.forward(
                        st.feats_full,
                        recycling_steps=eff_recycling_steps,
                        refine_protein_inference=True,
                        refine_protein_cutoff=eff_refine_cutoff,
                        refine_protein_tokens_budget=eff_refine_budget,
                        affinity_protein_cutoff=eff_aff_cutoff,
                        pose_protein_cutoff=eff_pose_cutoff,
                        compute_entropies=True,
                        save_metadata=save_metadata,
                        target_cache=None,
                    )
                preds.append(
                    AffinityPrediction.from_forward_outputs(
                        out_item,
                        record_id=st.record_id,
                        smiles=st.smiles,
                        include_metadata=save_metadata,
                    )
                )
            return preds

    def forward(
        self,
        feats: Mapping[str, mx.array],
        *,
        recycling_steps: int | None = None,
        refine_protein_inference: bool | None = None,
        refine_protein_cutoff: float | None = None,
        refine_protein_tokens_budget: int | None = None,
        affinity_protein_cutoff: float | None = None,
        pose_protein_cutoff: float | None = None,
        compute_entropies: bool = True,
        save_metadata: bool = False,
        return_intermediates: bool = False,
        target_cache: TargetProjectionCache | None = None,
        on_recycle_step: Callable[[int, int], None] | None = None,
    ) -> dict[str, Any]:
        """Run the two-stage Nesso-1 forward pass with automatic ``fp32`` fallback on NaN/Inf."""
        kwargs: dict[str, Any] = {
            "recycling_steps": recycling_steps,
            "refine_protein_inference": refine_protein_inference,
            "refine_protein_cutoff": refine_protein_cutoff,
            "refine_protein_tokens_budget": refine_protein_tokens_budget,
            "affinity_protein_cutoff": affinity_protein_cutoff,
            "pose_protein_cutoff": pose_protein_cutoff,
            "compute_entropies": compute_entropies,
            "save_metadata": save_metadata,
            "return_intermediates": return_intermediates,
            "target_cache": target_cache,
            "on_recycle_step": on_recycle_step,
        }
        with self._execution_stream():
            if self.precision == "fp32":
                return self._forward_impl(feats, **kwargs)

            previous_weights: list[tuple[str, mx.array]] | None = None

            def _run(mode: PrecisionMode) -> dict[str, Any]:
                nonlocal previous_weights
                if mode == "fp32":
                    previous_weights = self._promote_weights_to_fp32()
                    return self._forward_impl(
                        feats,
                        **{**kwargs, "target_cache": None, "on_recycle_step": None},
                    )
                return self._forward_impl(feats, **kwargs)

            def _is_bad(out: dict[str, Any]) -> bool:
                targets: list[Any] = [out.get("z"), out.get("pdistogram")]
                for k in (
                    "affinity_pred_value",
                    "affinity_pred_value1",
                    "affinity_pred_value2",
                    "affinity_logits_binary",
                    "affinity_probability_binary",
                ):
                    if k in out:
                        targets.append(out[k])
                return has_non_finite(*targets)

            try:
                result, _ = run_with_fp32_fallback(
                    _run, self.precision, check_fn=_is_bad
                )
                return result
            finally:
                if previous_weights is not None:
                    self.load_weights(previous_weights, strict=True)
                    mx.eval(self.parameters())

    def __call__(
        self,
        feats: Mapping[str, mx.array],
        **kwargs: Any,
    ) -> dict[str, Any]:
        return self.forward(feats, **kwargs)

    def predict_features(
        self,
        feats: Mapping[str, mx.array],
        *,
        record_id: str = "complex",
        smiles: str | None = None,
        save_metadata: bool = False,
        **forward_kwargs: Any,
    ) -> AffinityPrediction:
        """Run inference on an already-featurized MLX tensor dict and wrap results."""
        with self._execution_stream():
            outputs = self.forward(
                feats,
                compute_entropies=True,
                save_metadata=save_metadata,
                **forward_kwargs,
            )
            return AffinityPrediction.from_forward_outputs(
                outputs,
                record_id=record_id,
                smiles=smiles,
                include_metadata=save_metadata,
            )

    def predict(
        self,
        sequence: str | Path,
        smiles: str,
        *,
        record_id: str = "complex",
        recycling_steps: int = 5,
        refine_protein_inference: bool = True,
        refine_protein_cutoff: float = 22.0,
        refine_protein_tokens_budget: int = 256,
        affinity_protein_cutoff: float = 15.0,
        save_metadata: bool = False,
        esm_embeddings: Mapping[str, Any]
        | np.ndarray
        | mx.array
        | Path
        | str
        | None = None,
        conformer_mol: Any | None = None,
        ref_pos_override: np.ndarray | None = None,
        seed: int = 42,
        show_progress: bool = True,
    ) -> AffinityPrediction:
        """Score a single ``(sequence, smiles)`` protein-ligand complex end-to-end."""
        seq = parse_protein_sequence(sequence)
        seq_emb = _resolve_single_esm_override(seq, esm_embeddings)
        if seq_emb is None:
            seq_emb = self._embed_sequences([seq])[seq]

        ccd_store = self._get_ccd_store()
        with self._execution_stream():
            feats = featurize_complex(
                seq,
                smiles,
                ccd=ccd_store,
                model_dir=self.model_dir,
                prefer_sqlite=self.use_sqlite_ccd,
                esm_embedding=seq_emb,
                ligand_mol=conformer_mol,
                record_id=record_id,
                etkdg_seed=seed,
                rng_seed=0,
                aug_rng=np.random.default_rng(seed),
                ref_pos_override=ref_pos_override,
                atoms_per_window_queries=self.config.atoms_per_window_queries,
                to_mlx_arrays=True,
            )
        with _make_progress_bar(
            recycling_steps + 1,
            desc=f"Predicting {record_id}",
            unit="pass",
            enabled=show_progress,
        ) as pbar:
            return self.predict_features(
                feats,
                record_id=record_id,
                smiles=smiles,
                save_metadata=save_metadata,
                recycling_steps=recycling_steps,
                refine_protein_inference=refine_protein_inference,
                refine_protein_cutoff=refine_protein_cutoff,
                refine_protein_tokens_budget=refine_protein_tokens_budget,
                affinity_protein_cutoff=affinity_protein_cutoff,
                on_recycle_step=(lambda _s, _t: pbar.update(1))
                if show_progress
                else None,
            )

    def predict_batch(
        self,
        sequence: str | Path,
        smiles: Iterable[str | tuple[str, str] | SmilesRecord],
        *,
        recycling_steps: int = 5,
        refine_protein_inference: bool = True,
        refine_protein_cutoff: float = 22.0,
        refine_protein_tokens_budget: int = 256,
        affinity_protein_cutoff: float = 15.0,
        save_metadata: bool = False,
        esm_embeddings: Mapping[str, Any]
        | np.ndarray
        | mx.array
        | Path
        | str
        | None = None,
        seed: int = 42,
        on_result: Callable[[AffinityPrediction], None] | None = None,
        num_workers: int = 2,
        prefetch: int = 4,
        sort_by_length: bool = False,
        cropped_batch_size: int = 1,
        use_target_cache: bool = True,
        show_progress: bool = True,
    ) -> list[AffinityPrediction]:
        """Score one target sequence against a batch of SMILES with overlapped screening.

        Optimizations enabled transparently while preserving exact input-order return
        alignment and ``record_id`` ↔ prediction mapping:
        - Single ESM-2 embedding + M0-verified strictly ligand-independent target
          projection caching (``esm_mlp``, ``affinity.esm_proj``, protein ``res_type``,
          protein–protein ``rel_pos``).
        - Overlapped CPU RDKit featurization via ``ThreadPoolExecutor`` (2–4 threads,
          pure-NumPy worker outputs, never ``fork``) + ``mx.async_eval()``.
        - Optional heavy-atom length-bucketing (``sort_by_length=True``) for Metal
          buffer-cache reuse, always returning predictions in exact input order.
        - Optional GPU-batched cropped recycles (``cropped_batch_size > 1`` on
          24–32+ GB Macs; safely clamped to ``1`` on ``<= 16 GB`` / CPU tiers).
        """
        seq = parse_protein_sequence(sequence)
        records = normalize_smiles_batch(smiles)
        if not records:
            return []

        seq_emb = _resolve_single_esm_override(seq, esm_embeddings)
        if seq_emb is None:
            seq_emb = self._embed_sequences([seq])[seq]

        # Materialize pure NumPy ESM array on the main thread so worker threads never call MLX.
        with self._execution_stream():
            if isinstance(seq_emb, mx.array):
                mx.eval(seq_emb)
                seq_emb_np: np.ndarray = np.asarray(seq_emb.astype(mx.float32))
            elif isinstance(seq_emb, (Path, str)):
                loaded_esm = load_safetensor(seq_emb)
                assert isinstance(loaded_esm, np.ndarray)
                seq_emb_np = loaded_esm
            else:
                seq_emb_np = np.asarray(seq_emb, dtype=np.float32)

        ccd_store = self._get_ccd_store()
        # Warm standard amino acid entries in the thread-safe CCD cache before worker threads start.
        ccd_store.load_standard_aa_mols()

        indexed: list[tuple[int, SmilesRecord]] = list(enumerate(records))
        if sort_by_length and len(indexed) > 1:
            indexed.sort(
                key=lambda item: (_smiles_heavy_atom_count(item[1].smiles), item[0])
            )

        eff_workers = max(1, min(int(num_workers), 4))
        eff_prefetch = max(1, min(int(prefetch), 8))

        # Clamp cropped_batch_size to 1 on <= 16 GB RAM/VRAM or CPU devices for OOM safety;
        # allow opt-in > 1 on >= 24 GB Apple Silicon Macs and >= 24 GB discrete NVIDIA GPUs.
        eff_crop_batch = max(1, int(cropped_batch_size))
        if (
            self.backend == "cpu"
            or self.device_profile.memory_tier in {"cpu", "tier_16gb"}
            or not refine_protein_inference
            or recycling_steps < 1
        ):
            eff_crop_batch = 1

        def _featurize_numpy(rec: SmilesRecord) -> dict[str, Any]:
            return featurize_complex(
                seq,
                rec.smiles,
                ccd=ccd_store,
                model_dir=self.model_dir,
                prefer_sqlite=self.use_sqlite_ccd,
                esm_embedding=seq_emb_np,
                record_id=rec.id,
                etkdg_seed=seed,
                rng_seed=0,
                aug_rng=np.random.default_rng(seed),
                atoms_per_window_queries=self.config.atoms_per_window_queries,
                to_mlx_arrays=False,
            )

        def _iter_featurized() -> Iterable[
            tuple[int, SmilesRecord, dict[str, mx.array]]
        ]:
            if eff_workers <= 1 or len(indexed) <= 1:
                for orig_idx, rec in indexed:
                    np_feats = _featurize_numpy(rec)
                    with self._execution_stream():
                        mlx_feats = to_mlx(np_feats)
                    yield orig_idx, rec, mlx_feats
                return

            with ThreadPoolExecutor(max_workers=eff_workers) as pool:
                queue: deque[tuple[int, SmilesRecord, Future[dict[str, Any]]]] = deque()
                next_pos = 0
                while next_pos < len(indexed) and len(queue) < eff_prefetch:
                    orig_idx, rec = indexed[next_pos]
                    queue.append((orig_idx, rec, pool.submit(_featurize_numpy, rec)))
                    next_pos += 1

                while queue:
                    orig_idx, rec, fut = queue.popleft()
                    if next_pos < len(indexed):
                        n_orig, n_rec = indexed[next_pos]
                        queue.append(
                            (n_orig, n_rec, pool.submit(_featurize_numpy, n_rec))
                        )
                        next_pos += 1
                    np_feats = fut.result()
                    with self._execution_stream():
                        mlx_feats = to_mlx(np_feats)
                    yield orig_idx, rec, mlx_feats

        results: list[AffinityPrediction | None] = [None] * len(records)
        target_cache: TargetProjectionCache | None = None
        cache_attempted = not use_target_cache
        pa = self.config.predict_args

        with _make_progress_bar(
            len(records),
            desc="Scoring",
            unit="lig",
            enabled=show_progress,
        ) as pbar:
            if eff_crop_batch > 1 and len(indexed) > 1:
                pending_states: list[_CroppedTrunkState] = []

                def _flush_crop_batch() -> None:
                    if not pending_states:
                        return
                    with self._execution_stream():
                        if len(pending_states) == 1:
                            st = pending_states[0]
                            out_single = self._finish_after_recycles(
                                z=run_recycle_iteration(
                                    z=st.z_crop,
                                    z_init=st.z_init_crop,
                                    s_inputs=st.s_inputs_crop,
                                    s_esm=st.active_feats["s_esm"],
                                    pair_mask=(
                                        st.active_feats["token_pad_mask"].astype(
                                            mx.float32
                                        )[:, :, None]
                                        * st.active_feats["token_pad_mask"].astype(
                                            mx.float32
                                        )[:, None, :]
                                    ),
                                    z_norm=self.z_norm,
                                    z_recycle=self.z_recycle,
                                    esm_module=self.esm_module,
                                    pairformer_module=self.pairformer_module,
                                    use_kernels=self.use_kernels,
                                    chunk_size_tri_attn=self.chunk_size_tri_attn,
                                    s_esm_proj=st.s_esm_proj_crop,
                                )
                                if recycling_steps == 1
                                else self._run_single_cropped_recycles(
                                    st, recycling_steps
                                ),
                                s_inputs=st.s_inputs_crop,
                                feats_full=st.feats_full,
                                active_feats=st.active_feats,
                                pdistogram_full=st.pdistogram_full,
                                keep_for_merge=st.keep_for_merge,
                                eff_aff_cutoff=affinity_protein_cutoff,
                                eff_pose_cutoff=pa.pose_protein_cutoff,
                                compute_entropies=True,
                                save_metadata=save_metadata,
                                target_cache=target_cache,
                                dict_out={
                                    "keep_indices": st.keep_for_merge,
                                    "crop_protein_tokens": st.keep_for_merge,
                                },
                            )
                            batch_preds = [
                                AffinityPrediction.from_forward_outputs(
                                    out_single,
                                    record_id=st.record_id,
                                    smiles=st.smiles,
                                    include_metadata=save_metadata,
                                )
                            ]
                        else:
                            batch_preds = self._run_cropped_recycles_batch(
                                pending_states,
                                eff_recycling_steps=recycling_steps,
                                eff_refine_cutoff=refine_protein_cutoff,
                                eff_refine_budget=refine_protein_tokens_budget,
                                eff_aff_cutoff=affinity_protein_cutoff,
                                eff_pose_cutoff=pa.pose_protein_cutoff,
                                save_metadata=save_metadata,
                                target_cache=target_cache,
                            )

                    for st_item, pred_item in zip(
                        pending_states, batch_preds, strict=True
                    ):
                        results[st_item.orig_idx] = pred_item
                        pbar.update(1)
                        if on_result is not None:
                            on_result(pred_item)
                    pending_states.clear()
                    self.memory_manager.on_between_ligands()

                for orig_idx, rec, feats in _iter_featurized():
                    if not cache_attempted:
                        target_cache = self._build_target_cache(seq, feats)
                        cache_attempted = True
                    state = self._run_pass1_to_crop(
                        feats,
                        orig_idx=orig_idx,
                        record_id=rec.id,
                        smiles=rec.smiles,
                        eff_refine_cutoff=refine_protein_cutoff,
                        eff_refine_budget=refine_protein_tokens_budget,
                        target_cache=target_cache,
                    )
                    pending_states.append(state)
                    if len(pending_states) >= eff_crop_batch:
                        _flush_crop_batch()
                _flush_crop_batch()
                return [p for p in results if p is not None]

            # Standard overlapped streaming path (batch_size=1 + ThreadPoolExecutor + mx.async_eval)
            pending_gpu: tuple[int, SmilesRecord, dict[str, Any]] | None = None

            def _finalize_pending() -> None:
                nonlocal pending_gpu
                if pending_gpu is None:
                    return
                p_idx, p_rec, p_compact = pending_gpu
                pending_gpu = None
                with self._execution_stream():
                    pred = AffinityPrediction.from_forward_outputs(
                        p_compact,
                        record_id=p_rec.id,
                        smiles=p_rec.smiles,
                        include_metadata=save_metadata,
                    )
                results[p_idx] = pred
                pbar.update(1)
                if on_result is not None:
                    on_result(pred)
                self.memory_manager.on_between_ligands()

            for orig_idx, rec, feats in _iter_featurized():
                if not cache_attempted:
                    target_cache = self._build_target_cache(seq, feats)
                    cache_attempted = True

                outputs = self.forward(
                    feats,
                    recycling_steps=recycling_steps,
                    refine_protein_inference=refine_protein_inference,
                    refine_protein_cutoff=refine_protein_cutoff,
                    refine_protein_tokens_budget=refine_protein_tokens_budget,
                    affinity_protein_cutoff=affinity_protein_cutoff,
                    compute_entropies=True,
                    save_metadata=save_metadata,
                    target_cache=target_cache,
                )
                compact, eval_arrays = _extract_eval_arrays(
                    outputs, include_metadata=save_metadata
                )
                # Release large intermediate trunk tensors immediately while GPU evaluates asynchronously.
                del outputs
                if eval_arrays:
                    with self._execution_stream():
                        mx.async_eval(*eval_arrays)

                # Finalize previous complex while current complex runs asynchronously on GPU.
                _finalize_pending()
                pending_gpu = (orig_idx, rec, compact)

            _finalize_pending()
            return [p for p in results if p is not None]

    def _run_single_cropped_recycles(
        self,
        st: _CroppedTrunkState,
        eff_recycling_steps: int,
    ) -> mx.array:
        """Run Recycles 2..R for a single trailing complex in a cropped micro-batch."""
        with self._execution_stream():
            z = st.z_crop
            mask = st.active_feats["token_pad_mask"].astype(mx.float32)
            pair_mask = mask[:, :, None] * mask[:, None, :]
            for _ in range(1, eff_recycling_steps + 1):
                z = run_recycle_iteration(
                    z=z,
                    z_init=st.z_init_crop,
                    s_inputs=st.s_inputs_crop,
                    s_esm=st.active_feats["s_esm"],
                    pair_mask=pair_mask,
                    z_norm=self.z_norm,
                    z_recycle=self.z_recycle,
                    esm_module=self.esm_module,
                    pairformer_module=self.pairformer_module,
                    use_kernels=self.use_kernels,
                    chunk_size_tri_attn=self.chunk_size_tri_attn,
                    s_esm_proj=st.s_esm_proj_crop,
                )
            return z

    @overload
    def predict_yaml(  # type: ignore[overload-overlap]
        self,
        yaml_input: str | Path,
        *,
        recycling_steps: int = 5,
        refine_protein_inference: bool = True,
        refine_protein_cutoff: float = 22.0,
        refine_protein_tokens_budget: int = 256,
        affinity_protein_cutoff: float = 15.0,
        save_metadata: bool = False,
        esm_embeddings: Mapping[str, Any] | None = None,
        conformer_mol: Any | None = None,
        conformer_mols_by_record: Mapping[str, Any] | None = None,
        ref_pos_override: np.ndarray | None = None,
        ref_pos_by_record: Mapping[str, np.ndarray] | None = None,
        seed: int = 42,
        on_result: Callable[[AffinityPrediction], None] | None = None,
        show_progress: bool = True,
    ) -> AffinityPrediction | list[AffinityPrediction]: ...

    @overload
    def predict_yaml(
        self,
        yaml_input: Sequence[str | Path],
        *,
        recycling_steps: int = 5,
        refine_protein_inference: bool = True,
        refine_protein_cutoff: float = 22.0,
        refine_protein_tokens_budget: int = 256,
        affinity_protein_cutoff: float = 15.0,
        save_metadata: bool = False,
        esm_embeddings: Mapping[str, Any] | None = None,
        conformer_mol: Any | None = None,
        conformer_mols_by_record: Mapping[str, Any] | None = None,
        ref_pos_override: np.ndarray | None = None,
        ref_pos_by_record: Mapping[str, np.ndarray] | None = None,
        seed: int = 42,
        on_result: Callable[[AffinityPrediction], None] | None = None,
        show_progress: bool = True,
    ) -> list[AffinityPrediction]: ...

    def predict_yaml(
        self,
        yaml_input: str | Path | Sequence[str | Path],
        *,
        recycling_steps: int = 5,
        refine_protein_inference: bool = True,
        refine_protein_cutoff: float = 22.0,
        refine_protein_tokens_budget: int = 256,
        affinity_protein_cutoff: float = 15.0,
        save_metadata: bool = False,
        esm_embeddings: Mapping[str, Any] | None = None,
        conformer_mol: Any | None = None,
        conformer_mols_by_record: Mapping[str, Any] | None = None,
        ref_pos_override: np.ndarray | None = None,
        ref_pos_by_record: Mapping[str, np.ndarray] | None = None,
        seed: int = 42,
        on_result: Callable[[AffinityPrediction], None] | None = None,
        show_progress: bool = True,
    ) -> AffinityPrediction | list[AffinityPrediction]:
        """Parse, featurize, and score a Boltz-2-style YAML file, directory, or list of YAMLs.

        - Passing a single ``.yaml`` file path returns an :class:`AffinityPrediction`.
        - Passing a directory of ``.yaml`` files or a sequence of paths deduplicates
          protein ESM-2 embeddings across inputs and returns ``list[AffinityPrediction]``.
        """
        if isinstance(yaml_input, (str, Path)):
            input_path = Path(yaml_input)
            return_single = not input_path.is_dir()
            paths = discover_yaml_inputs(input_path)
        else:
            return_single = False
            paths = [Path(p) for p in yaml_input]

        if not paths:
            return []

        merged_conformers: dict[str, Any] = (
            dict(conformer_mols_by_record)
            if conformer_mols_by_record is not None
            else {}
        )
        if conformer_mol is not None:
            merged_conformers.setdefault(paths[0].stem, conformer_mol)

        merged_ref_pos: dict[str, np.ndarray] = (
            dict(ref_pos_by_record) if ref_pos_by_record is not None else {}
        )
        if ref_pos_override is not None:
            merged_ref_pos.setdefault(paths[0].stem, ref_pos_override)

        seq_by_md5, yaml_esm_paths = collect_esm_from_yamls(paths)
        resolved_esm: dict[str, Any] = dict(esm_embeddings) if esm_embeddings else {}

        missing_seqs: list[str] = []
        missing_md5s: list[str] = []
        for md5_id, seq in seq_by_md5.items():
            if (
                md5_id in resolved_esm
                or seq in resolved_esm
                or md5_id in yaml_esm_paths
            ):
                continue
            missing_md5s.append(md5_id)
            missing_seqs.append(seq)

        if missing_seqs:
            computed = self._embed_sequences(missing_seqs)
            for md5_id, seq in zip(missing_md5s, missing_seqs, strict=True):
                emb = computed[seq]
                resolved_esm[md5_id] = emb
                resolved_esm[seq] = emb

        ccd_store = self._get_ccd_store()
        predictions: list[AffinityPrediction] = []
        single_complex_progress = show_progress and len(paths) == 1
        batch_progress = show_progress and len(paths) > 1

        with _make_progress_bar(
            len(paths),
            desc="Predicting complexes",
            unit="complex",
            enabled=batch_progress,
        ) as batch_pbar:
            for yp in paths:
                rid = yp.stem
                primary_smiles, ligand_ids = _extract_yaml_ligand_info(yp)

                conformer_mols_arg: Mapping[str, Any] | None = None
                if rid in merged_conformers:
                    raw_conf = merged_conformers[rid]
                    if isinstance(raw_conf, Mapping):
                        conformer_mols_arg = raw_conf
                    elif ligand_ids:
                        conformer_mols_arg = {ligand_ids[0]: raw_conf}

                ref_pos_arg = merged_ref_pos.get(rid)

                with self._execution_stream():
                    feats, rec = featurize_yaml(
                        yp,
                        ccd=ccd_store,
                        model_dir=self.model_dir,
                        prefer_sqlite=self.use_sqlite_ccd,
                        esm_embeddings=resolved_esm if resolved_esm else None,
                        conformer_mols=conformer_mols_arg,
                        etkdg_seed=seed,
                        rng_seed=0,
                        aug_rng=np.random.default_rng(seed),
                        ref_pos_override=ref_pos_arg,
                        atoms_per_window_queries=self.config.atoms_per_window_queries,
                        to_mlx_arrays=True,
                    )
                with _make_progress_bar(
                    recycling_steps + 1,
                    desc=f"Predicting {rec.id}",
                    unit="pass",
                    enabled=single_complex_progress,
                ) as step_pbar:
                    pred = self.predict_features(
                        feats,
                        record_id=rec.id,
                        smiles=primary_smiles,
                        save_metadata=save_metadata,
                        recycling_steps=recycling_steps,
                        refine_protein_inference=refine_protein_inference,
                        refine_protein_cutoff=refine_protein_cutoff,
                        refine_protein_tokens_budget=refine_protein_tokens_budget,
                        affinity_protein_cutoff=affinity_protein_cutoff,
                        on_recycle_step=(lambda _s, _t: step_pbar.update(1))
                        if single_complex_progress
                        else None,
                    )
                predictions.append(pred)
                batch_pbar.update(1)
                if on_result is not None:
                    on_result(pred)
                self.memory_manager.on_between_ligands()

        return predictions[0] if return_single else predictions


__all__ = [
    "AffinityPrediction",
    "Nesso",
    "TargetProjectionCache",
]
