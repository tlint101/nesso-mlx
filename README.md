# Nesso-MLX

[![PyPI](https://img.shields.io/pypi/v/nesso-mlx?label=nesso-mlx)](https://pypi.org/project/nesso-mlx/)
[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/downloads/)
[![MLX](https://img.shields.io/badge/MLX-0.30.0+-black?logo=apple&labelColor=gray)](https://github.com/ml-explore/mlx)
[![License: Apache-2.0](https://img.shields.io/badge/license-Apache--2.0-blue)](https://github.com/tlint101/nesso-mlx/blob/main/LICENSE)

A native [MLX](https://github.com/ml-explore/mlx) implementation of [**Nesso-1**](https://github.com/recursionpharma/nesso) for protein–ligand binding-affinity prediction on **Apple Silicon GPU**.

## Highlights
Predict bidning affinity from a target prtein sequence and small-molecule SMILES or SDF files.
- Built on [MLX](https://github.com/ml-explore/mlx) + [RDKit](https://github.com/rdkit/rdkit) + [NumPy](https://numpy.org/) + [esm-mlx](https://github.com/josephjojoe/esm-mlx).
- **Official weights:** Downloads and loads Recursion's unmodified Nesso-1 and Meta's ESM-2 `.safetensors` checkpoints directly from Hugging Face — no weight conversion needed.
- **Cross-platform:** Runs the same CLI and Python API on Apple Silicon Macs and Linux CUDA workstations (`nesso-mlx[cuda12]` / `[cuda13]`).

---

## Installation

Requires **Python ≥ 3.11**.

### macOS (Apple Silicon GPU)

```bash
uv add nesso-mlx        # or: pip install nesso-mlx
```

### Linux (CUDA or CPU)

Install one backend per environment depending on your setup:

```bash
uv add "nesso-mlx[cuda12]"    # CUDA 12
uv add "nesso-mlx[cuda13]"    # CUDA 13
uv add "nesso-mlx[cpu]"       # CPU only
```

### From Source

```bash
git clone https://github.com/tlint101/nesso-mlx.git && cd nesso-mlx
uv sync                       # macOS arm64 (use --extra cuda12 on Linux)
```

---

## Nesso-1 (PyTorch) vs. Nesso-MLX

Measured on an **Apple M4 Mac mini (32 GB RAM)**, Nesso-1 (PyTorch CPU and MPS) vs. Nesso-MLX.

![Performance and Prediction Parity Comparison](https://raw.githubusercontent.com/tlint101/nesso-mlx/main/img/performance_barplot.png)
*Left: Single-complex inference time on Apple M4 across three protein–ligand complexes. Right: Predicted pIC<sub>50</sub> agreement between Nesso-1 (PyTorch CPU) and Nesso-MLX across all 8 matched complexes (r = 0.999999, RMSE = 0.0005 pIC<sub>50</sub>).*

**Single-complex inference on Apple M4 (`recycling_steps=5`, cached ESM-2):**

| Complex | Residues | Nesso-1 (CPU) | Nesso-1 (MPS) | **Nesso-MLX (Apple Silicon GPU)** | vs. CPU | vs. MPS |
| :--- | :---: | ---: | ---: | ---: | ---: | ---: |
| `tiny_32aa` | 32 | `1.85 s` | `0.86 s` | **`0.51 s`** | **`3.63×`** | **`1.69×`** |
| `medium_150aa` | 150 | `47.23 s` | `27.78 s` | **`9.32 s`** | **`5.07×`** | **`2.98×`** |
| `crop_trigger_320aa` | 320 | `129.38 s` | `78.68 s` | **`21.02 s`** | **`6.15×`** | **`3.74×`** |

*Full benchmarks and implementation notes: [`notes/performance.md`](https://github.com/tlint101/nesso-mlx/blob/main/performance.md) · [`notes/summary.md`](https://github.com/tlint101/nesso-mlx/blob/main/summary.md).*

---

## Quick Start

### CLI — YAML Prediction (`nesso-mlx predict`)

Upstream-compatible with original `nesso predict` (supports SMILES, CCD, and SDF ligands.

**Example YAML** (`example.yaml`):

```yaml
sequences:
  - protein:
      id: A
      sequence: MGVQVETISPGDGRTFPKRGQTCVVHYTGMLEDGKKFDSSRDRNKPFKFMLGKQEVIRGWEEGVAQMSVGQRAKLTISPDYAYGATGHPGIIPPHATLVFDVELLKLE
  - ligand:
      id: B
      smiles: "Cc1ccc(NC(=O)c2ccc(CN3CCN(C)CC3)cc2)cc1Nc1nccc(-c2cccnc2)n1"
properties:
  - affinity:
      binder: B
```

**Run prediction** (pass a single `.yaml` file or a folder of `.yaml` files):

```bash
nesso-mlx predict complex.yaml --out_dir ./out
```

Writes `./out/predictions/<record_id>/affinity.json` (add `--save_metadata` to also write `predictions.safetensors`). Run `nesso-mlx predict --help` for backend (`--backend`), precision (`--precision`), and cache options.

### CLI — Batch SMILES Screening (`nesso-mlx screen`)

Score a `.csv`, `.tsv`, or `.smi` library against one target protein without writing YAML files:

```bash
nesso-mlx screen \
  --sequence target.fasta \
  --smiles ligands.csv \
  --out results.csv \
  --resume
```

- `--sequence` accepts a `.fasta` file or raw amino-acid string.
- `ligands.csv` requires a `smiles` column and an optional `id` column (use `--id_column name` for `name,smiles` CSVs).
- Output table (`results.csv` or `.json`): `id`, `smiles`, `affinity_pred_value`, `pIC50`, `affinity_pred_value1`, `affinity_pred_value2`, `uncertainty`, `affinity_probability_binary`.

### Python API

A full walkthrough is in [`tutorial/nesso-mlx.ipynb`](https://github.com/tlint101/nesso-mlx/blob/main/tutorial/binding_affinity_tutorial.ipynb).

```python
from nesso_mlx import Nesso

# backend defaults to "auto" (Apple Silicon GPU, Linux CUDA, or CPU)
model = Nesso.from_pretrained(backend="auto")

# Single complex (FKBP1A, UniProt P62942)
pred = model.predict(
    sequence="MGVQVETISPGDGRTFPKRGQTCVVHYTGMLEDGKKFDSSRDRNKPFKFMLGKQEVIRGWEEGVAQMSVGQRAKLTISPDYAYGATGHPGIIPPHATLVFDVELLKLE",
    smiles="Cc1ccc(NC(=O)c2ccc(CN3CCN(C)CC3)cc2)cc1Nc1nccc(-c2cccnc2)n1",
    record_id="imatinib",
)
print(f"pIC50={pred.pIC50:.3f}  P(binder)={pred.affinity_probability_binary:.3f}")

# Batch SMILES screening (computes ESM-2 once per target)
ligands = [
    ("aspirin", "CC(=O)Oc1ccccc1C(=O)O"),
    ("ibuprofen", "CC(C)Cc1ccc(C(C)C(=O)O)cc1"),
    ("naproxen", "COc1ccc2cc(C(C)C(=O)O)ccc2c1"),
]
preds = model.predict_batch(sequence="target.fasta", smiles=ligands, sort_by_length=True)
```

### Interpreting Predictions

- **`affinity_pred_value`**: Ensemble mean log<sub>10</sub>(IC<sub>50</sub> / μM) — **lower** = tighter binding (`0.0` = 1 μM, `-3.0` = 1 nM).
- **`pIC50`**: `6.0 - affinity_pred_value` (-log<sub>10</sub>(IC<sub>50</sub> / M)) — **higher** = tighter binding (`6.0` = 1 μM, `9.0` = 1 nM).
- **`uncertainty`**: `|v1 - v2|` ensemble disagreement (lower = higher consensus).
- **`affinity_probability_binary`**: Predicted binder probability in `[0, 1]`.

### Model Weights & Caching

Official pinned Hugging Face weights are downloaded automatically on first run into `.model/` and reused offline afterward (pin a custom folder via `--model_dir`, `model_dir=`, or `NESSO_CACHE`):

```text
.model/
├── nesso/                  # Nesso-1 v1.0.0 weights, hparams.json & SHA-256-verified ccd.pkl (~552 MB)
├── esm2_t33_650M_UR50D/    # Meta ESM-2 650M (~2.4 GB)
└── esm_embeddings/         # Cached per-target ESM-2 embeddings (.safetensors)
```

*(Run `nesso-mlx doctor` to check backend/asset status, or `nesso-mlx cache build-ccd-index` to build the lightweight SQLite CCD index.)*

---

## Citation

If you use Nesso-1 in your work, please cite the original technical report:

```bibtex
@article{shenoy2026nesso1,
  author = {Shenoy, Nikhil and Errington, David and Bengio, Emmanuel and Kapu\'sniak, Kacper and Klaeser, Kerstin and Pang, Yui Tik and Radenkovic, Vladimir and Tossou, Prudencio and Bois, Therence and Wedlake, Andrew and Di Giovanni, Francesco},
  title = {Nesso-1: Accelerating Open-Source Binding Affinity Predictions},
  year = {2026},
  url = {https://www.biorxiv.org/content/10.64898/2026.08.01.742196v1},
  doi = {10.64898/2026.08.01.742196},
  journal = {bioRxiv}
}
```

---

## Attribution & License

Licensed under **Apache License 2.0** ([`LICENSE`](https://github.com/tlint101/nesso-mlx/blob/main/LICENSE), [`NOTICE`](https://github.com/tlint101/nesso-mlx/blob/main/NOTICE)). Packages contain code only; weights are fetched at runtime under their upstream licenses. Independent community port — not affiliated with Recursion Pharmaceuticals or Meta Platforms.

- **Nesso-1 (`v1.0.0`):** [recursionpharma/nesso](https://github.com/recursionpharma/nesso) & [Hugging Face](https://huggingface.co/recursionpharma/nesso) (Apache-2.0)
- **ESM-2 (`esm2_t33_650M_UR50D`):** [facebook/esm2_t33_650M_UR50D](https://huggingface.co/facebook/esm2_t33_650M_UR50D) (MIT)
- **Vendored MLX ESM-2 Core:** [josephjojoe/esm-mlx](https://github.com/josephjojoe/esm-mlx) (MIT)
- **MLX:** [ml-explore/mlx](https://github.com/ml-explore/mlx) (MIT)
