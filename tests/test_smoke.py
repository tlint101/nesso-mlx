# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 nesso-mlx contributors

"""Simple end-to-end smoke test verifying that `nesso-mlx` imports and runs cleanly."""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import pytest
from click.testing import CliRunner

import nesso_mlx
from nesso_mlx import AffinityPrediction, Nesso
from nesso_mlx.cli import main

REPO_ROOT = Path(__file__).resolve().parent.parent
MODEL_DIR = REPO_ROOT / ".model"
FIXTURE_DIR = REPO_ROOT / "tests" / "fixtures" / "tiny_32aa"


def _has_local_weights() -> bool:
    return (MODEL_DIR / "nesso" / "model.safetensors").is_file() and (
        MODEL_DIR / "esm2_t33_650M_UR50D" / "model.safetensors"
    ).is_file()


def test_import_and_cli_doctor() -> None:
    """Package imports without PyTorch/Transformers and `nesso-mlx doctor` succeeds."""
    assert "torch" not in sys.modules
    assert "transformers" not in sys.modules
    assert nesso_mlx.__version__

    res = CliRunner().invoke(main, ["doctor", "--model_dir", str(MODEL_DIR)])
    assert res.exit_code == 0, res.output
    assert "Active MLX device:" in res.output


def test_predict_single_batch_and_yaml() -> None:
    """Single, batch, and YAML predictions return valid finite AffinityPrediction outputs."""
    if not _has_local_weights():
        pytest.skip("Local weights under ./.model are not downloaded")

    meta = json.loads((FIXTURE_DIR / "metadata.json").read_text(encoding="utf-8"))
    seq = str(meta["sequence"])
    smiles = str(meta["smiles"])

    model = Nesso.from_pretrained(model_dir=MODEL_DIR, backend="auto", precision="auto")
    try:
        single = model.predict(sequence=seq, smiles=smiles, name="tyr", seed=42)
        assert isinstance(single, AffinityPrediction)
        assert single.name == "tyr"
        assert math.isfinite(single.affinity_pred_value)
        assert single.pIC50 == pytest.approx(6.0 - single.affinity_pred_value)
        assert single.uncertainty == pytest.approx(
            abs(single.affinity_pred_value1 - single.affinity_pred_value2)
        )
        assert 0.0 <= single.affinity_probability_binary <= 1.0

        batch = model.predict_batch(
            sequence=seq,
            smiles=[("tyr", smiles), ("ethanol", "CCO")],
            seed=42,
            show_progress=False,
        )
        assert [p.name for p in batch] == ["tyr", "ethanol"]
        assert all(math.isfinite(p.pIC50) for p in batch)

        yaml_pred = model.predict_yaml(
            FIXTURE_DIR / "input.yaml", seed=42, show_progress=False
        )
        assert isinstance(yaml_pred, AffinityPrediction)
        assert math.isfinite(yaml_pred.pIC50)
    finally:
        model.close()


if __name__ == "__main__":
    test_import_and_cli_doctor()
    test_predict_single_batch_and_yaml()
    print("Smoke tests passed.")
