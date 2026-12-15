# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 nesso-mlx contributors

"""Simple numerical parity test comparing `nesso-mlx` against saved PyTorch Nesso-1 outputs."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from nesso_mlx import Nesso

REPO_ROOT = Path(__file__).resolve().parent.parent
MODEL_DIR = REPO_ROOT / ".model"
FIXTURE_DIR = REPO_ROOT / "tests" / "fixtures" / "tiny_32aa"


def _has_local_weights() -> bool:
    return (MODEL_DIR / "nesso" / "model.safetensors").is_file() and (
        MODEL_DIR / "nesso" / "hparams.json"
    ).is_file()


def _load_pytorch_reference() -> tuple[
    str, str, dict[str, float], np.ndarray, np.ndarray
]:
    meta = json.loads((FIXTURE_DIR / "metadata.json").read_text(encoding="utf-8"))
    ref_affinity = json.loads(
        (FIXTURE_DIR / "affinity.json").read_text(encoding="utf-8")
    )
    with np.load(FIXTURE_DIR / "features.npz") as feats:
        ref_pos = np.asarray(feats["ref_pos"])
    with np.load(FIXTURE_DIR / "esm_embedding.npz") as esm:
        ref_esm = np.asarray(esm["embeddings"])
    return (
        str(meta["sequence"]),
        str(meta["smiles"]),
        {k: float(v) for k, v in ref_affinity.items()},
        ref_pos,
        ref_esm,
    )


@pytest.mark.parametrize(
    ("precision", "val_tol", "prob_tol"),
    [
        ("fp32", 1e-4, 1e-4),
        ("auto", 5e-3, 2e-3),
    ],
)
def test_mlx_vs_pytorch_golden_parity(
    precision: str, val_tol: float, prob_tol: float
) -> None:
    """Compare MLX predictions against upstream PyTorch CPU fp32 reference outputs."""
    if not _has_local_weights():
        pytest.skip("Local weights under ./.model are not downloaded")

    seq, smiles, ref, ref_pos, ref_esm = _load_pytorch_reference()

    model = Nesso.from_pretrained(
        model_dir=MODEL_DIR,
        backend="auto",
        precision=precision,
        offline=True,
    )
    try:
        pred = model.predict(
            sequence=seq,
            smiles=smiles,
            name="tiny_32aa",
            esm_embeddings=ref_esm,
            conformer_mol=FIXTURE_DIR / "ligand.sdf",
            ref_pos_override=ref_pos,
            seed=42,
        )
    finally:
        model.close()

    val_diff = abs(pred.affinity_pred_value - ref["affinity_pred_value"])
    prob_diff = abs(
        pred.affinity_probability_binary - ref["affinity_probability_binary"]
    )
    print(
        f"[{precision}/{model.precision}] "
        f"pIC50: MLX={pred.pIC50:.5f} vs PyTorch={6.0 - ref['affinity_pred_value']:.5f} "
        f"(|diff|={val_diff:.2e}) | "
        f"P(binder): MLX={pred.affinity_probability_binary:.5f} vs "
        f"PyTorch={ref['affinity_probability_binary']:.5f} (|diff|={prob_diff:.2e})"
    )

    assert val_diff <= val_tol, f"affinity_pred_value diff {val_diff:.3e} > {val_tol}"
    assert prob_diff <= prob_tol, f"probability diff {prob_diff:.3e} > {prob_tol}"


if __name__ == "__main__":
    test_mlx_vs_pytorch_golden_parity("fp32", 1e-4, 1e-4)
    test_mlx_vs_pytorch_golden_parity("auto", 5e-3, 2e-3)
    print("Parity tests passed.")
