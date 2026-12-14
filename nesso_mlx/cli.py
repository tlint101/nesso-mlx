# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 nesso-mlx contributors

"""Command-line interface for ``nesso-mlx``."""

from __future__ import annotations

import csv
import json
import os
import platform
import sys
import tempfile
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import click
import mlx.core as mx

from nesso_mlx import __version__
from nesso_mlx.assets import (
    DEFAULT_ESM_REPO,
    AssetError,
    cache_status,
    clear_cache,
    resolve_ccd,
    resolve_model_dir,
)
from nesso_mlx.data.ccd import build_ccd_sqlite_index, verify_ccd_sqlite_index
from nesso_mlx.data.schema import (
    discover_yaml_inputs,
    parse_protein_sequence,
    parse_smiles_file,
)
from nesso_mlx.model import AffinityPrediction, Nesso
from nesso_mlx.model.kernels import is_metal_kernels_available
from nesso_mlx.runtime import detect_device_profile, resolve_precision

SCREEN_FIELDNAMES: tuple[str, ...] = (
    "id",
    "smiles",
    "affinity_pred_value",
    "pIC50",
    "affinity_pred_value1",
    "affinity_pred_value2",
    "uncertainty",
    "affinity_probability_binary",
)

_SCREEN_FLOAT_FIELDS = frozenset(SCREEN_FIELDNAMES[2:])
_PRECISION_CHOICES = click.Choice(
    ["auto", "fp16", "bf16", "fp32"],
    case_sensitive=False,
)
_BACKEND_CHOICES = click.Choice(
    ["auto", "metal", "cuda", "cpu"],
    case_sensitive=False,
)
_GIB = 1024**3
_MIB = 1024**2


def _format_bytes(num_bytes: int) -> str:
    if num_bytes >= _GIB:
        return f"{num_bytes / _GIB:.2f} GiB"
    if num_bytes >= _MIB:
        return f"{num_bytes / _MIB:.2f} MiB"
    if num_bytes >= 1024:
        return f"{num_bytes / 1024:.1f} KiB"
    return f"{num_bytes} B"


def _atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", dir=str(path.parent))
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="") as handle:
            handle.write(text)
        os.replace(tmp_path, path)
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise


def write_prediction_artifacts(
    prediction: AffinityPrediction,
    *,
    out_dir: Path,
    save_metadata: bool = False,
) -> Path:
    """Write ``affinity.json`` and optional ``predictions.safetensors`` for one record.

    Matches upstream ``{out_dir}/predictions/{record_id}/`` layout verbatim.
    """
    record_id = prediction.record_id
    if not record_id:
        raise ValueError("Prediction is missing a non-empty record_id")

    record_dir = out_dir / "predictions" / record_id
    record_dir.mkdir(parents=True, exist_ok=True)

    affinity_payload = prediction.to_affinity_json()
    _atomic_write_text(
        record_dir / "affinity.json",
        json.dumps(affinity_payload, indent=2) + "\n",
    )

    if save_metadata:
        if prediction.metadata is None:
            raise ValueError(
                f"save_metadata=True requested for record {record_id!r}, "
                "but prediction.metadata is None."
            )
        meta_path = record_dir / "predictions.safetensors"
        fd, tmp_name = tempfile.mkstemp(
            prefix=".predictions.",
            suffix=".safetensors",
            dir=str(record_dir),
        )
        os.close(fd)
        tmp_path = Path(tmp_name)
        try:
            mx.save_safetensors(str(tmp_path), prediction.metadata)
            os.replace(tmp_path, meta_path)
        except Exception:
            tmp_path.unlink(missing_ok=True)
            raise

    return record_dir


def _normalize_screen_row(row: Mapping[str, Any]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for field in SCREEN_FIELDNAMES:
        val = row.get(field)
        if field in _SCREEN_FLOAT_FIELDS:
            out[field] = float(val) if val is not None and val != "" else 0.0
        else:
            out[field] = "" if val is None else str(val)
    return out


def _validate_screen_output_path(out_path: Path) -> str:
    suffix = out_path.suffix.lower()
    if suffix not in {".csv", ".json"}:
        raise click.BadParameter(
            f"Unsupported --out extension {out_path.suffix!r}; expected '.csv' or '.json'.",
            param_hint="--out",
        )
    return suffix


def _read_existing_screen_rows(out_path: Path) -> list[dict[str, Any]]:
    if not out_path.is_file() or out_path.stat().st_size == 0:
        return []
    suffix = _validate_screen_output_path(out_path)
    if suffix == ".json":
        raw = json.loads(out_path.read_text(encoding="utf-8"))
        if not isinstance(raw, list):
            raise ValueError(
                f"Expected a JSON list in existing screen output {out_path}, "
                f"got {type(raw).__name__}"
            )
        return [_normalize_screen_row(item) for item in raw if isinstance(item, dict)]

    with out_path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        return [_normalize_screen_row(row) for row in reader if row.get("id")]


def _write_screen_results(
    out_path: Path,
    rows: Sequence[Mapping[str, Any]],
) -> None:
    suffix = _validate_screen_output_path(out_path)
    normalized = [_normalize_screen_row(r) for r in rows]

    if suffix == ".json":
        _atomic_write_text(out_path, json.dumps(normalized, indent=2) + "\n")
        return

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(
        prefix=f".{out_path.name}.",
        dir=str(out_path.parent),
    )
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(
                handle,
                fieldnames=SCREEN_FIELDNAMES,
                extrasaction="ignore",
            )
            writer.writeheader()
            writer.writerows(normalized)
        os.replace(tmp_path, out_path)
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise


def _close_model_safely(model: Any) -> None:
    close_fn = getattr(model, "close", None)
    if callable(close_fn):
        close_fn()


@click.group(
    context_settings={"help_option_names": ["-h", "--help"]},
    help=(
        "MLX port of Nesso-1 for protein-ligand binding-affinity prediction on "
        "Apple Silicon (Metal), Linux NVIDIA (CUDA), and CPU (zero PyTorch "
        "runtime dependency). Packages contain code only; model weights and "
        "ccd.pkl are fetched from Hugging Face at runtime under their upstream "
        "licenses."
    ),
)
@click.version_option(version=__version__, prog_name="nesso-mlx")
def main() -> None:
    """Entry point for the ``nesso-mlx`` CLI."""


@main.command("predict")
@click.argument(
    "data",
    type=click.Path(exists=True, path_type=Path),
)
@click.option(
    "--out_dir",
    type=click.Path(path_type=Path),
    default=Path("./"),
    show_default=True,
    help="Output root directory (writes {out_dir}/predictions/{record_id}/affinity.json).",
)
@click.option(
    "--cache",
    type=click.Path(path_type=Path),
    default=None,
    help="Asset directory overriding $NESSO_CACHE and default ./.model.",
)
@click.option(
    "--model_dir",
    type=click.Path(path_type=Path),
    default=None,
    help="Alias for --cache (default: $NESSO_CACHE or ./.model).",
)
@click.option(
    "--checkpoint",
    type=click.Path(exists=True, file_okay=False, path_type=Path),
    default=None,
    help="Local checkpoint directory containing hparams.json and model.safetensors.",
)
@click.option(
    "--ccd",
    type=click.Path(exists=True, dir_okay=False, path_type=Path),
    default=None,
    help="Path to a local CCD pickle file (only load custom pickles from trusted sources).",
)
@click.option(
    "--recycling_steps",
    type=int,
    default=5,
    show_default=True,
    help="Number of Pairformer recycling iterations.",
)
@click.option(
    "--refine_protein_inference/--no_refine_protein_inference",
    default=True,
    show_default=True,
    help="Enable two-stage pocket cropping after Pass 1.",
)
@click.option(
    "--refine_protein_cutoff",
    type=float,
    default=22.0,
    show_default=True,
    help="Distance cutoff (Angstroms) for pocket cropping after Pass 1.",
)
@click.option(
    "--refine_protein_tokens_budget",
    type=int,
    default=256,
    show_default=True,
    help="Maximum token budget during refined recycles.",
)
@click.option(
    "--affinity_protein_cutoff",
    type=float,
    default=15.0,
    show_default=True,
    help="Distance cutoff (Angstroms) around the ligand for affinity head readout.",
)
@click.option(
    "--save_metadata",
    is_flag=True,
    default=False,
    help="Also write predictions.safetensors (z, pdistogram, masks, mol_type).",
)
@click.option(
    "--num_workers",
    type=int,
    default=2,
    show_default=True,
    help="Worker threads for ligand preparation (upstream CLI compatibility).",
)
@click.option(
    "--backend",
    type=_BACKEND_CHOICES,
    default="auto",
    show_default=True,
    help="Compute backend: auto, metal (Apple Silicon), cuda (Linux NVIDIA), or cpu.",
)
@click.option(
    "--precision",
    type=_PRECISION_CHOICES,
    default="auto",
    show_default=True,
    help="Compute precision on GPU (Metal or CUDA; CPU always uses fp32).",
)
@click.option(
    "--no_kernels",
    is_flag=True,
    default=False,
    help="Force pure-MLX reference path (disable custom Metal kernels).",
)
@click.option(
    "--revision",
    "--model_revision",
    "revision",
    type=str,
    default=None,
    help="Hugging Face commit SHA/revision for recursionpharma/nesso.",
)
@click.option(
    "--offline",
    is_flag=True,
    default=False,
    help="Disable Hugging Face network access; require all assets locally.",
)
@click.option(
    "--esm_repo",
    type=str,
    default=DEFAULT_ESM_REPO,
    show_default=True,
    help="Hugging Face repository ID for ESM-2 weights.",
)
@click.option(
    "--esm_revision",
    type=str,
    default=None,
    help="Hugging Face commit SHA/revision for ESM-2 weights.",
)
@click.option(
    "--seed",
    type=int,
    default=42,
    show_default=True,
    help="Random seed for deterministic conformer/augmentation preparation.",
)
@click.option(
    "--no_progress",
    is_flag=True,
    default=False,
    help="Disable tqdm progress bar.",
)
def predict_cmd(
    data: Path,
    out_dir: Path,
    cache: Path | None,
    model_dir: Path | None,
    checkpoint: Path | None,
    ccd: Path | None,
    recycling_steps: int,
    refine_protein_inference: bool,
    refine_protein_cutoff: float,
    refine_protein_tokens_budget: int,
    affinity_protein_cutoff: float,
    save_metadata: bool,
    num_workers: int,
    backend: str,
    precision: str,
    no_kernels: bool,
    revision: str | None,
    offline: bool,
    esm_repo: str,
    esm_revision: str | None,
    seed: int,
    no_progress: bool,
) -> None:
    """Run upstream-compatible Nesso-1 affinity prediction from YAML input(s)."""
    del num_workers  # Reserved for Phase 2 ThreadPoolExecutor pipeline
    try:
        resolved_model_dir = resolve_model_dir(cache=cache, model_dir=model_dir)
        yaml_paths = discover_yaml_inputs(data)
        model = Nesso.from_pretrained(
            model_dir=resolved_model_dir,
            checkpoint=checkpoint,
            ccd=ccd,
            precision=precision.lower(),
            backend=backend.lower(),
            use_kernels=not no_kernels,
            revision=revision,
            esm_repo=esm_repo,
            esm_revision=esm_revision,
            offline=offline,
        )
    except (AssetError, FileNotFoundError, RuntimeError, ValueError) as exc:
        raise click.ClickException(str(exc)) from exc

    written_count = 0

    def _on_result(pred: AffinityPrediction) -> None:
        nonlocal written_count
        write_prediction_artifacts(
            pred,
            out_dir=out_dir,
            save_metadata=save_metadata,
        )
        written_count += 1

    try:
        predictions = model.predict_yaml(
            yaml_paths,
            recycling_steps=recycling_steps,
            refine_protein_inference=refine_protein_inference,
            refine_protein_cutoff=refine_protein_cutoff,
            refine_protein_tokens_budget=refine_protein_tokens_budget,
            affinity_protein_cutoff=affinity_protein_cutoff,
            save_metadata=save_metadata,
            seed=seed,
            on_result=_on_result,
            show_progress=not no_progress,
        )
        # Fallback write if a mocked predict_yaml did not invoke on_result
        if written_count == 0 and predictions:
            for pred in predictions:
                _on_result(pred)
    except (AssetError, FileNotFoundError, ValueError) as exc:
        raise click.ClickException(str(exc)) from exc
    finally:
        _close_model_safely(model)

    click.echo(f"Predicted {written_count} complex(es) -> {out_dir / 'predictions'}")


@main.command("screen")
@click.option(
    "--sequence",
    type=str,
    required=True,
    help="Target amino-acid sequence string or path to a .fasta file.",
)
@click.option(
    "--smiles",
    type=click.Path(exists=True, dir_okay=False, path_type=Path),
    required=True,
    help="Path to ligand table (.csv, .tsv with 'smiles' column, or .smi).",
)
@click.option(
    "--out",
    type=click.Path(dir_okay=False, path_type=Path),
    required=True,
    help="Output flat results table (.csv or .json).",
)
@click.option(
    "--smiles_column",
    type=str,
    default=None,
    help="Explicit SMILES column name when reading CSV/TSV inputs.",
)
@click.option(
    "--id_column",
    type=str,
    default=None,
    help="Explicit ligand ID column name when reading CSV/TSV inputs.",
)
@click.option(
    "--cache",
    type=click.Path(path_type=Path),
    default=None,
    help="Asset directory overriding $NESSO_CACHE and default ./.model.",
)
@click.option(
    "--model_dir",
    type=click.Path(path_type=Path),
    default=None,
    help="Alias for --cache (default: $NESSO_CACHE or ./.model).",
)
@click.option(
    "--checkpoint",
    type=click.Path(exists=True, file_okay=False, path_type=Path),
    default=None,
    help="Local checkpoint directory containing hparams.json and model.safetensors.",
)
@click.option(
    "--ccd",
    type=click.Path(exists=True, dir_okay=False, path_type=Path),
    default=None,
    help="Path to a local CCD pickle file (only load custom pickles from trusted sources).",
)
@click.option(
    "--recycling_steps",
    type=int,
    default=5,
    show_default=True,
    help="Number of Pairformer recycling iterations.",
)
@click.option(
    "--refine_protein_inference/--no_refine_protein_inference",
    default=True,
    show_default=True,
    help="Enable two-stage pocket cropping after Pass 1.",
)
@click.option(
    "--refine_protein_cutoff",
    type=float,
    default=22.0,
    show_default=True,
    help="Distance cutoff (Angstroms) for pocket cropping after Pass 1.",
)
@click.option(
    "--refine_protein_tokens_budget",
    type=int,
    default=256,
    show_default=True,
    help="Maximum token budget during refined recycles.",
)
@click.option(
    "--affinity_protein_cutoff",
    type=float,
    default=15.0,
    show_default=True,
    help="Distance cutoff (Angstroms) around the ligand for affinity head readout.",
)
@click.option(
    "--save_metadata",
    is_flag=True,
    default=False,
    help="Write per-ligand affinity.json and predictions.safetensors under --out_dir.",
)
@click.option(
    "--out_dir",
    type=click.Path(path_type=Path),
    default=None,
    help="Output root for --save_metadata artifacts (defaults to parent directory of --out).",
)
@click.option(
    "--resume",
    is_flag=True,
    default=False,
    help="Resume an interrupted screen by skipping ligand IDs already present in --out.",
)
@click.option(
    "--num_workers",
    type=int,
    default=2,
    show_default=True,
    help="Worker threads for ligand preparation.",
)
@click.option(
    "--backend",
    type=_BACKEND_CHOICES,
    default="auto",
    show_default=True,
    help="Compute backend: auto, metal (Apple Silicon), cuda (Linux NVIDIA), or cpu.",
)
@click.option(
    "--precision",
    type=_PRECISION_CHOICES,
    default="auto",
    show_default=True,
    help="Compute precision on GPU (Metal or CUDA; CPU always uses fp32).",
)
@click.option(
    "--no_kernels",
    is_flag=True,
    default=False,
    help="Force pure-MLX reference path (disable custom Metal kernels).",
)
@click.option(
    "--revision",
    "--model_revision",
    "revision",
    type=str,
    default=None,
    help="Hugging Face commit SHA/revision for recursionpharma/nesso.",
)
@click.option(
    "--offline",
    is_flag=True,
    default=False,
    help="Disable Hugging Face network access; require all assets locally.",
)
@click.option(
    "--esm_repo",
    type=str,
    default=DEFAULT_ESM_REPO,
    show_default=True,
    help="Hugging Face repository ID for ESM-2 weights.",
)
@click.option(
    "--esm_revision",
    type=str,
    default=None,
    help="Hugging Face commit SHA/revision for ESM-2 weights.",
)
@click.option(
    "--seed",
    type=int,
    default=42,
    show_default=True,
    help="Random seed for deterministic conformer/augmentation preparation.",
)
@click.option(
    "--no_progress",
    is_flag=True,
    default=False,
    help="Disable tqdm progress bar.",
)
def screen_cmd(
    sequence: str,
    smiles: Path,
    out: Path,
    smiles_column: str | None,
    id_column: str | None,
    cache: Path | None,
    model_dir: Path | None,
    checkpoint: Path | None,
    ccd: Path | None,
    recycling_steps: int,
    refine_protein_inference: bool,
    refine_protein_cutoff: float,
    refine_protein_tokens_budget: int,
    affinity_protein_cutoff: float,
    save_metadata: bool,
    out_dir: Path | None,
    resume: bool,
    num_workers: int,
    backend: str,
    precision: str,
    no_kernels: bool,
    revision: str | None,
    offline: bool,
    esm_repo: str,
    esm_revision: str | None,
    seed: int,
    no_progress: bool,
) -> None:
    """Screen a batch of SMILES ligands against one target protein sequence."""
    del num_workers  # Reserved for Phase 2 ThreadPoolExecutor pipeline
    _validate_screen_output_path(out)

    try:
        resolved_model_dir = resolve_model_dir(cache=cache, model_dir=model_dir)
        target_sequence = parse_protein_sequence(sequence)
        ligand_records = parse_smiles_file(
            smiles,
            smiles_column=smiles_column,
            id_column=id_column,
        )
        existing_rows = _read_existing_screen_rows(out) if resume else []
    except (FileNotFoundError, ValueError) as exc:
        raise click.ClickException(str(exc)) from exc

    completed_ids = {str(row["id"]) for row in existing_rows}
    pending_records = [rec for rec in ligand_records if rec.id not in completed_ids]

    if not pending_records:
        click.echo(
            f"All {len(ligand_records)} ligand(s) already present in {out}; nothing to run."
        )
        return

    meta_root = out_dir if out_dir is not None else out.parent

    try:
        model = Nesso.from_pretrained(
            model_dir=resolved_model_dir,
            checkpoint=checkpoint,
            ccd=ccd,
            precision=precision.lower(),
            backend=backend.lower(),
            use_kernels=not no_kernels,
            revision=revision,
            esm_repo=esm_repo,
            esm_revision=esm_revision,
            offline=offline,
        )
    except (AssetError, FileNotFoundError, RuntimeError, ValueError) as exc:
        raise click.ClickException(str(exc)) from exc

    all_rows: list[dict[str, Any]] = list(existing_rows)
    scored_this_run = 0

    def _on_result(pred: AffinityPrediction) -> None:
        nonlocal scored_this_run
        all_rows.append(_normalize_screen_row(pred.to_flat_row()))
        _write_screen_results(out, all_rows)
        if save_metadata:
            write_prediction_artifacts(
                pred,
                out_dir=meta_root,
                save_metadata=True,
            )
        scored_this_run += 1

    try:
        predictions = model.predict_batch(
            target_sequence,
            [(rec.id, rec.smiles) for rec in pending_records],
            recycling_steps=recycling_steps,
            refine_protein_inference=refine_protein_inference,
            refine_protein_cutoff=refine_protein_cutoff,
            refine_protein_tokens_budget=refine_protein_tokens_budget,
            affinity_protein_cutoff=affinity_protein_cutoff,
            save_metadata=save_metadata,
            seed=seed,
            on_result=_on_result,
            show_progress=not no_progress,
        )
        if scored_this_run == 0 and predictions:
            for pred in predictions:
                _on_result(pred)
    except (AssetError, FileNotFoundError, ValueError) as exc:
        raise click.ClickException(str(exc)) from exc
    finally:
        _close_model_safely(model)

    skipped = len(ligand_records) - len(pending_records)
    click.echo(
        f"Screened {scored_this_run} ligand(s) (skipped {skipped}, total {len(all_rows)}) -> {out}"
    )


@main.command("doctor")
@click.option(
    "--cache",
    type=click.Path(path_type=Path),
    default=None,
    help="Asset directory overriding $NESSO_CACHE and default ./.model.",
)
@click.option(
    "--model_dir",
    type=click.Path(path_type=Path),
    default=None,
    help="Alias for --cache (default: $NESSO_CACHE or ./.model).",
)
@click.option(
    "--esm_repo",
    type=str,
    default=DEFAULT_ESM_REPO,
    show_default=True,
    help="Hugging Face repository ID for ESM-2 weights.",
)
@click.option(
    "--json",
    "as_json",
    is_flag=True,
    default=False,
    help="Print diagnostics as JSON.",
)
def doctor_cmd(
    cache: Path | None,
    model_dir: Path | None,
    esm_repo: str,
    as_json: bool,
) -> None:
    """Inspect MLX runtime hardware (Metal/CUDA/CPU) and local model asset status."""
    try:
        resolved_model_dir = resolve_model_dir(cache=cache, model_dir=model_dir)
        profile = detect_device_profile()
    except (RuntimeError, ValueError) as exc:
        raise click.ClickException(str(exc)) from exc

    default_prec = resolve_precision("auto", profile)
    early_bf16_prec = resolve_precision("auto", profile, allow_auto_bf16=True)
    status = cache_status(model_dir=resolved_model_dir, esm_repo=esm_repo)

    if profile.is_metal:
        kernel_mode = "metal-msl3.1"
        metal_kernels_status = (
            "enabled" if is_metal_kernels_available() else "disabled (unavailable)"
        )
    elif profile.is_cuda:
        kernel_mode = "pure-mlx-cuda"
        metal_kernels_status = "disabled (pure-MLX CUDA)"
    else:
        kernel_mode = "cpu"
        metal_kernels_status = "disabled (CPU)"

    cc = profile.cuda_compute_capability
    cc_str = f"{cc[0]}.{cc[1]}" if cc is not None else None

    mac_ver = platform.mac_ver()[0] if sys.platform == "darwin" else ""
    os_summary = f"macOS {mac_ver}" if mac_ver else platform.platform()
    mlx_version = str(getattr(mx, "__version__", "unknown"))

    report: dict[str, Any] = {
        "nesso_mlx_version": __version__,
        "python_version": platform.python_version(),
        "mlx_version": mlx_version,
        "os": os_summary,
        "platform": platform.platform(),
        "default_device": str(mx.default_device()),
        "backend": profile.backend,
        "kernel_mode": kernel_mode,
        "metal_kernels": metal_kernels_status,
        "cuda_compute_capability": cc_str,
        "device_profile": profile.to_dict(),
        "default_precision": default_prec,
        "early_bf16_precision": early_bf16_prec,
        "assets": status,
    }

    if as_json:
        click.echo(json.dumps(report, indent=2))
        return

    click.echo(f"nesso-mlx:            {__version__}")
    click.echo(f"Python:               {platform.python_version()}")
    click.echo(f"MLX:                  {mlx_version}")
    click.echo(f"OS:                   {os_summary}")
    click.echo(f"Backend:              {profile.backend}")
    click.echo(f"Active MLX device:    {mx.default_device()} ({profile.device_type})")
    click.echo(f"Chip / Device name:   {profile.device_name}")
    click.echo(f"Architecture:         {profile.architecture}")
    if profile.is_cuda:
        cc_display = f"sm_{cc[0]}{cc[1]} ({cc_str})" if cc is not None else "unknown"
        click.echo(f"CUDA compute cap:     {cc_display}")
        click.echo(
            f"Discrete VRAM:        {_format_bytes(profile.memory_size) if profile.memory_size else 'n/a'}"
        )
        click.echo(
            f"GPU working set:      {_format_bytes(profile.effective_working_set_bytes) if profile.effective_working_set_bytes else 'n/a'}"
        )
    else:
        click.echo(
            f"Unified RAM:          {_format_bytes(profile.memory_size) if profile.memory_size else 'n/a'}"
        )
        click.echo(
            "Metal working set:    "
            + (
                _format_bytes(profile.max_recommended_working_set_size)
                if profile.max_recommended_working_set_size
                else "n/a (CPU fallback)"
            )
        )
    click.echo(f"Memory tier:          {profile.memory_tier}")
    click.echo(f"Metal kernels:        {metal_kernels_status}")
    click.echo(
        f"Native bf16 GPU:      {'yes' if profile.supports_native_bf16 else 'no'}"
    )
    click.echo(f"Default precision:    {default_prec}")
    click.echo(f"Active model dir:     {status['model_dir']}")

    nesso_info = status["nesso"]
    esm_info = status["esm"]
    emb_info = status["esm_embeddings"]
    click.echo(
        "  Nesso checkpoint:   "
        f"hparams={'ok' if nesso_info['hparams_exists'] else 'missing'}, "
        f"weights={'ok (' + _format_bytes(nesso_info['weights_size_bytes']) + ')' if nesso_info['weights_exists'] else 'missing'}"
    )
    click.echo(
        "  CCD assets:         "
        f"ccd.pkl={'ok (' + _format_bytes(nesso_info['ccd_size_bytes']) + ')' if nesso_info['ccd_exists'] else 'missing'}, "
        f"ccd.sqlite={'ok (' + _format_bytes(nesso_info['ccd_sqlite_size_bytes']) + ')' if nesso_info['ccd_sqlite_exists'] else 'not built'}"
    )
    click.echo(
        f"  ESM-2 ({esm_info['repo_id']}): "
        f"config={'ok' if esm_info['config_exists'] else 'missing'}, "
        f"weights={'ok (' + _format_bytes(esm_info['weights_size_bytes']) + ')' if esm_info['weights_exists'] else 'missing'}"
    )
    click.echo(
        f"  ESM cache files:    {emb_info['count']} file(s) "
        f"({_format_bytes(emb_info['total_size_bytes'])})"
    )


@main.group("cache")
def cache_group() -> None:
    """Inspect, clear, or index cached model and CCD assets."""


@cache_group.command("info")
@click.option(
    "--cache",
    type=click.Path(path_type=Path),
    default=None,
    help="Asset directory overriding $NESSO_CACHE and default ./.model.",
)
@click.option(
    "--model_dir",
    type=click.Path(path_type=Path),
    default=None,
    help="Alias for --cache (default: $NESSO_CACHE or ./.model).",
)
@click.option(
    "--esm_repo",
    type=str,
    default=DEFAULT_ESM_REPO,
    show_default=True,
    help="Hugging Face repository ID for ESM-2 weights.",
)
@click.option(
    "--json",
    "as_json",
    is_flag=True,
    default=False,
    help="Print cache info as JSON.",
)
def cache_info_cmd(
    cache: Path | None,
    model_dir: Path | None,
    esm_repo: str,
    as_json: bool,
) -> None:
    """Show asset presence and disk usage under the active model directory."""
    try:
        resolved_model_dir = resolve_model_dir(cache=cache, model_dir=model_dir)
    except ValueError as exc:
        raise click.ClickException(str(exc)) from exc

    status = cache_status(model_dir=resolved_model_dir, esm_repo=esm_repo)
    if as_json:
        click.echo(json.dumps(status, indent=2))
        return

    click.echo(f"Model directory: {status['model_dir']}")
    click.echo(f"Total cached:    {_format_bytes(status['total_size_bytes'])}")
    n = status["nesso"]
    click.echo(
        f"  nesso/:          hparams={'yes' if n['hparams_exists'] else 'no'}, "
        f"model.safetensors={'yes' if n['weights_exists'] else 'no'} ({_format_bytes(n['weights_size_bytes'])}), "
        f"ccd.pkl={'yes' if n['ccd_exists'] else 'no'} ({_format_bytes(n['ccd_size_bytes'])}), "
        f"ccd.sqlite={'yes' if n['ccd_sqlite_exists'] else 'no'} ({_format_bytes(n['ccd_sqlite_size_bytes'])})"
    )
    e = status["esm"]
    click.echo(
        f"  esm ({e['repo_id']}): config={'yes' if e['config_exists'] else 'no'}, "
        f"model.safetensors={'yes' if e['weights_exists'] else 'no'} ({_format_bytes(e['weights_size_bytes'])})"
    )
    emb = status["esm_embeddings"]
    click.echo(
        f"  esm_embeddings/: {emb['count']} file(s) ({_format_bytes(emb['total_size_bytes'])})"
    )


@cache_group.command("clear")
@click.option(
    "--cache",
    type=click.Path(path_type=Path),
    default=None,
    help="Asset directory overriding $NESSO_CACHE and default ./.model.",
)
@click.option(
    "--model_dir",
    type=click.Path(path_type=Path),
    default=None,
    help="Alias for --cache (default: $NESSO_CACHE or ./.model).",
)
@click.option(
    "--esm_repo",
    type=str,
    default=DEFAULT_ESM_REPO,
    show_default=True,
    help="Hugging Face repository ID for ESM-2 weights.",
)
@click.option(
    "--embeddings_only",
    "--embeddings-only",
    "embeddings_only",
    is_flag=True,
    default=False,
    help="Clear only cached ESM-2 embedding files, keeping model weights and CCD.",
)
def cache_clear_cmd(
    cache: Path | None,
    model_dir: Path | None,
    esm_repo: str,
    embeddings_only: bool,
) -> None:
    """Clear cached assets under the active model directory."""
    try:
        resolved_model_dir = resolve_model_dir(cache=cache, model_dir=model_dir)
    except ValueError as exc:
        raise click.ClickException(str(exc)) from exc

    removed = clear_cache(
        model_dir=resolved_model_dir,
        esm_repo=esm_repo,
        embeddings_only=embeddings_only,
    )
    if not removed:
        click.echo(f"Nothing to clear in {resolved_model_dir}.")
        return
    for path in removed:
        click.echo(f"Removed {path}")


@cache_group.command("build-ccd-index")
@click.option(
    "--cache",
    type=click.Path(path_type=Path),
    default=None,
    help="Asset directory overriding $NESSO_CACHE and default ./.model.",
)
@click.option(
    "--model_dir",
    type=click.Path(path_type=Path),
    default=None,
    help="Alias for --cache (default: $NESSO_CACHE or ./.model).",
)
@click.option(
    "--ccd",
    type=click.Path(exists=True, dir_okay=False, path_type=Path),
    default=None,
    help="Optional custom ccd.pkl source path.",
)
@click.option(
    "--overwrite",
    is_flag=True,
    default=False,
    help="Rebuild ccd.sqlite even if it already exists.",
)
@click.option(
    "--offline",
    is_flag=True,
    default=False,
    help="Disable Hugging Face download if ccd.pkl is missing.",
)
@click.option(
    "--revision",
    "--model_revision",
    "revision",
    type=str,
    default=None,
    help="Hugging Face revision SHA for recursionpharma/nesso.",
)
def cache_build_ccd_index_cmd(
    cache: Path | None,
    model_dir: Path | None,
    ccd: Path | None,
    overwrite: bool,
    offline: bool,
    revision: str | None,
) -> None:
    """Build and verify the lazy SQLite CCD index (<model_dir>/nesso/ccd.sqlite)."""
    try:
        resolved_model_dir = resolve_model_dir(cache=cache, model_dir=model_dir)
        ccd_pkl = resolve_ccd(
            ccd=ccd,
            model_dir=resolved_model_dir,
            revision=revision,
            offline=offline,
        )
        sqlite_path = build_ccd_sqlite_index(
            ccd_pkl,
            model_dir=resolved_model_dir,
            overwrite=overwrite,
            verify_default_sha256=(ccd is None),
            warn_on_custom=False,
        )
        meta = verify_ccd_sqlite_index(sqlite_path)
    except (AssetError, FileNotFoundError, TypeError, ValueError) as exc:
        raise click.ClickException(str(exc)) from exc

    click.echo(
        f"Built & verified {sqlite_path} "
        f"(entries={meta.get('entry_count', '?')}, rdkit={meta.get('rdkit_version', '?')})"
    )


__all__ = [
    "SCREEN_FIELDNAMES",
    "main",
    "write_prediction_artifacts",
]
