# nesso-mlx

Native [MLX](https://github.com/ml-explore/mlx) port of **Nesso-1** ([`recursionpharma/nesso`](https://github.com/recursionpharma/nesso)) for coarse-grained protein–ligand binding-affinity prediction and virtual screening on **Apple Silicon (Metal)**, **Linux NVIDIA GPUs (CUDA 12/13)**, and **Linux CPU** — with **zero PyTorch, zero `transformers`, and zero `scipy` dependencies at runtime**.

- **Up to 6.15× faster than PyTorch CPU and 3.74× faster than PyTorch MPS** on Apple M4 (`21.02s` vs. `129.38s` CPU / `78.68s` MPS on a 320-aa protein–ligand complex; **`492.8 lig/hr`** single-target batch screening at 150 aa) using portable **MSL 3.1 custom Metal kernels** and validated **AMP `fp16`** (`auto` default).
- **Near-oracle accuracy:** `max |Δ affinity| = 4.25e-4` log₁₀ IC₅₀ (`RMSE = 5.92e-4`, Spearman $\rho = 1.000000$, **100.0%** pocket crop parity) in default `fp16`, and **`1.31e-6`** in bit-checked `fp32` (`5.65×` vs. CPU) — with **0 / 81 NaN/Inf** across a 31-complex overflow audit and 50-ligand sustained stress test.
- **Zero offline weight conversion:** Loads official Hugging Face `.safetensors` checkpoints directly via C++/Metal `mx.load()` into repo-local `./.model/` (or `--cache` / `$NESSO_CACHE`), with pinned revision SHAs, vendored MIT MLX ESM-2 (`nesso_mlx/_esm2/`), and a lazy SQLite CCD store (~5 MB RSS vs. ~1.2 GB full `ccd.pkl` unpickle).

![Performance and Prediction Parity Comparison](https://raw.githubusercontent.com/tlint101/nesso-mlx/main/img/performance_barplot.png)
*Left: Inference speed of Nesso-1 and Nesso-MLX.*
> Full benchmark methodology, per-op profiles, 31-complex overflow audit, and 50-ligand stress test results live in **[`performance.md`](performance.md)** and **[`summary.md`](summary.md)**.

---

## Requirements & Installation

- **Python `>=3.11`** (local development pinned to `3.12` via `.python-version`)
- **Apple Silicon Mac (`macOS 14.0+`, `arm64`)** — zero-extra automatic Metal GPU + custom MSL 3.1 kernels
- **Linux `x86_64` with NVIDIA GPU (CUDA 12 or CUDA 13)** — official MLX CUDA backend via mutually exclusive `[cuda12]` / `[cuda13]` / `[cuda]` extra (zero PyTorch or `cuEquivariance` required)
- **Linux `x86_64` CPU** — pure-MLX CPU fallback via `[cpu]` extra
- **[`uv`](https://docs.astral.sh/uv/)** (recommended) or `pip`

### Apple Silicon macOS (Zero-Extra Metal GPU)

```bash
# Add to an existing uv project (installs mlx + mlx-metal automatically)
uv add nesso-mlx

# Or install the CLI globally as a uv tool
uv tool install nesso-mlx

# Or install via pip
pip install nesso-mlx
```

### Linux NVIDIA CUDA or Linux CPU (Mutually Exclusive Extras)

> **Important (Linux):** MLX's Linux backend wheels (`mlx-cpu`, `mlx-cuda-12`, `mlx-cuda-13`) provide mutually exclusive `libmlx.so` libraries. Install **exactly one** extra per virtual environment (`cuda12`, `cuda13`, `cuda`, or `cpu`).

```bash
# Linux NVIDIA GPU (CUDA 12)
uv add "nesso-mlx[cuda12]"        # or: pip install "nesso-mlx[cuda12]"

# Linux NVIDIA GPU (CUDA 13)
uv add "nesso-mlx[cuda13]"        # or: pip install "nesso-mlx[cuda13]"

# Linux CPU only
uv add "nesso-mlx[cpu]"           # or: pip install "nesso-mlx[cpu]"
```

For local development from source:

```bash
uv sync                     # macOS arm64: runtime + dev group incl. Jupyter Notebook/Lab (zero PyTorch)
uv sync --extra cuda12      # Linux NVIDIA CUDA 12 development
uv sync --extra cpu         # Linux CPU development / CI
uv sync --group bench       # optional: adds matplotlib for scripts/benchmark.py
```

---

## Quickstart

### 1. Python API (`from nesso_mlx import Nesso`)

No YAML files required — pass a protein sequence (raw string or `.fasta` path) and one or more SMILES strings directly:

```python
from nesso_mlx import Nesso

# Loads official pinned HF .safetensors into ./.model/
# backend="auto" selects metal (Apple Silicon), cuda (Linux NVIDIA), or cpu;
# precision="auto" selects validated AMP fp16 on Metal/CUDA (fp32 on CPU)
model = Nesso.from_pretrained(backend="auto", precision="auto")

# Score a single protein-ligand complex
pred = model.predict(
    sequence="MVTPEGNVSLVDESLLVGVTDEDRAVRSAHQFYERLIGLWAPAVMEAAHELGVFAALAEAPADSGELARRLDCDARAMRVLLDALYAYDVIDRIHDTNGFRYLLSAEARECLLPGTLFSLVGKFMHDINVAWPAWRNLAEVVRHGARDTS",
    smiles="Cc1ccc(NC(=O)c2ccc(CN3CCN(C)CC3)cc2)cc1Nc1nccc(-c2cccnc2)n1",
    record_id="imatinib",
)
print(
    f"log10(IC50/uM)={pred.affinity_pred_value:.3f}  "
    f"pIC50={pred.pIC50:.3f}  "
    f"P(binder)={pred.affinity_probability_binary:.3f}  "
    f"uncertainty={pred.uncertainty:.3f}"
)

# Virtual screening: embed target ESM-2 + target projections once, overlap RDKit + Metal GPU
ligands = [
    ("aspirin", "CC(=O)Oc1ccccc1C(=O)O"),
    ("ibuprofen", "CC(C)Cc1ccc(C(C)C(=O)O)cc1"),
    ("naproxen", "COc1ccc2cc(C(C)C(=O)O)ccc2c1"),
]
preds = model.predict_batch(
    sequence="target.fasta",
    smiles=ligands,
    sort_by_length=True,  # length-buckets Metal shapes while preserving exact input order
)
for p in sorted(preds, key=lambda r: r.pIC50, reverse=True):
    print(p.to_flat_row())
```

### 2. Command-Line Interface (`nesso-mlx`)

```bash
# Check active backend (metal/cuda/cpu), memory tier, kernel status, and ./.model/ assets
nesso-mlx doctor

# Batch SMILES virtual screening -> flat CSV or JSON table (with --resume support)
nesso-mlx screen \
  --sequence target.fasta \
  --smiles ligands.csv \
  --out results.csv \
  --resume

# Upstream-compatible Boltz-2-style YAML prediction -> affinity.json (+ optional predictions.safetensors)
nesso-mlx predict complex.yaml --out_dir ./out --save_metadata

# Explicitly pick backend (auto|metal|cuda|cpu), strict fp32, or disable custom Metal kernels
nesso-mlx predict complex.yaml --out_dir ./out --backend cuda --precision fp32
nesso-mlx predict complex.yaml --out_dir ./out --backend cpu --precision fp32
nesso-mlx predict complex.yaml --out_dir ./out --precision fp32 --no_kernels

# Inspect or build the lazy SQLite CCD index under ./.model/
nesso-mlx cache info
nesso-mlx cache build-ccd-index
```

### 3. Interactive Tutorial Notebook

See **[`tutorial/binding_affinity_tutorial.ipynb`](tutorial/binding_affinity_tutorial.ipynb)** (and [`tutorial/README.md`](tutorial/README.md)) for a complete walkthrough covering hardware diagnostics, single-complex scoring, batch virtual screening with CSV export, `fp16` vs. `fp32` comparison, pocket-cropping metadata inspection, and YAML prediction (`uv sync` installs Jupyter Notebook and JupyterLab automatically via the default `dev` group):

```bash
uv run jupyter notebook tutorial/binding_affinity_tutorial.ipynb
# Or JupyterLab:
uv run jupyter lab tutorial/binding_affinity_tutorial.ipynb
```

---

## Benchmarks & Accuracy Summary (Apple M4 32 GB)

Measured against upstream `recursionpharma/nesso` (`PyTorch CPU fp32` oracle & `PyTorch MPS`, `.venv-ref/`) with `MLX_ENABLE_TF32=0` and identical pre-generated 3D conformers (full tables in [`performance.md`](performance.md), detailed analysis in [`summary.md`](summary.md)):

| Backend & Mode | `medium_150aa` (s) | `crop_trigger_320aa` (s) | Speedup vs. CPU (320 aa) | 5-SMILES Batch (lig/hr) | Peak GPU Mem (320 aa) | Max `|Δ aff|` (3 Golden) | Crop Mask Match |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Upstream PyTorch CPU `fp32` | `47.23` | `129.38` | `1.00×` | `80.4` | `16.93 GB` *(HWM)* | `0.0` (ref) | `100.0%` |
| Upstream PyTorch MPS `fp32` | `27.78` | `78.68` | `1.64×` | — | `3.92 GB` | `2.38e-7` | `100.0%` |
| Upstream PyTorch MPS `bf16` | `35.81` | `76.84` | `1.68×` | — | `3.92 GB` | `9.72e-2` | `95.2%` |
| Phase 1 MLX `fp32` (`--no_kernels`) | `16.13` | `38.81` | `3.33×` | `298.2` | `1.96 GB` | `2.26e-6` | `100.0%` |
| Phase 2 MLX `fp32` (Kernels) | `10.22` | `22.91` | **5.65×** | `443.5` | `2.27 GB` | `1.31e-6` | `100.0%` |
| Phase 2 MLX `bf16` (Kernels) | `9.21` | `21.17` | **6.11×** | `483.4` | `1.84 GB` | `6.26e-3` | `100.0%` |
| **Phase 2 MLX `fp16` (`auto` + Kernels)** | **`9.32`** | **`21.02`** | **6.15×** | **`492.8`** | **`1.84 GB`** | **`4.25e-4`** | **`100.0%`** |

- **50-ligand sustained stress test (`medium_150aa`, `precision="auto"` → `fp16` + Kernels, MW 129–595):** **`426.5 lig/hr`** (`422.08s`), **`0 / 50` NaN/Inf**, **`50 / 50` exact `record_id` alignment** under `sort_by_length=True`, **`1.80 GB` peak MLX GPU memory** (`active_mlx` `0.252 → 0.210 GB`, flat `2.86 GB` RSS).

---

## Hardware, Backend & Precision Matrix

`nesso-mlx` auto-detects the active backend (`metal` / `cuda` / `cpu`) and configures precision, custom Metal shaders, ESM-2 residency, and buffer-cache limits from `mx.device_info()` and `mx.cuda.is_available()`:

| Backend & Hardware Tier | Default Precision (`--precision auto`) | Kernel Mode | ESM-2 Lifecycle | Recommended Screening Notes |
| :--- | :---: | :---: | :--- | :--- |
| **Apple Metal M1–M5 (16 GB RAM)** | AMP `fp16` *(auto `fp32` fallback)* | MSL 3.1 Metal kernels | Auto-unloaded after embedding | `cropped_batch_size=1` (enforced), `mx.clear_cache()` between phases |
| **Apple Metal M1–M5 (24–32 GB RAM)** | AMP `fp16` *(auto `fp32` fallback)* | MSL 3.1 Metal kernels | Unloaded for long targets (`>1,500 aa`) | `sort_by_length=True` + 2-thread RDKit prefetch (`426–493 lig/hr` on M4) |
| **Apple Metal Max / Ultra (48–128+ GB)** | AMP `fp16` *(auto `fp32` fallback)* | MSL 3.1 Metal kernels | Resident across targets | Supports opt-in `cropped_batch_size=2..4` to saturate 30–80 GPU cores |
| **Linux NVIDIA CUDA (`<= 16 GB` VRAM, e.g. T4)** | AMP `fp16` *(auto `fp32` fallback)* | Pure-MLX CUDA *(cuBLAS/CUTLASS)* | Auto-unloaded after embedding | `cropped_batch_size=1` (enforced); pre-Ampere `SM < 8.0` warns on `bf16` |
| **Linux NVIDIA CUDA (`24–32 GB` VRAM, e.g. L4 / RTX 4090 / 5090)** | AMP `fp16` *(native `bf16` opt-in on `SM >= 8.0`)* | Pure-MLX CUDA *(cuBLAS/CUTLASS)* | Unloaded for long targets (`>1,500 aa`) | Supports opt-in `cropped_batch_size=2..4`; Metal shaders cleanly disabled |
| **Linux NVIDIA CUDA (`48–80+ GB` VRAM, e.g. L40S / A100 / H100)** | AMP `fp16` *(native `bf16` opt-in on `SM >= 8.0`)* | Pure-MLX CUDA *(cuBLAS/CUTLASS)* | Resident across targets | Supports opt-in `cropped_batch_size=2..8`; skips routine `clear_cache()` |
| **CPU (`--backend cpu` / `nesso-mlx[cpu]`)** | `fp32` | Pure-MLX CPU (`use_kernels=False`) | Standard CPU | Bit-exact pure-MLX fallback; `--backend cpu` scopes via `mx.stream(mx.cpu)` |

- All AMP modes (`fp16` and `bf16`) keep trunk residual `z`, `LayerNorm`, `TriMul` contraction, Pairformer SwiGLU `transition_z`, `distogram_head`, and both `affinity_module` heads in **`fp32`**, with automatic runtime NaN/Inf detection and transparent `fp32` retry in `Nesso.forward()`.
- Override backend with `--backend auto|metal|cuda|cpu` (`Nesso.from_pretrained(backend=...)`), override precision with `--precision fp32|fp16|bf16`, and disable custom Metal shaders on macOS with `--no_kernels`.

---

## Licensing, Weights & Security Disclaimers

- **Code license:** `nesso-mlx` is licensed under the **Apache License 2.0** (`Apache-2.0`); see [`LICENSE`](LICENSE), [`NOTICE`](NOTICE), and [`licenses/`](licenses/).
- **Code-only distributions:** Wheels and source distributions contain **code only**. Model weights and chemical component dictionaries are downloaded at runtime into `./.model/` (configurable via `--cache`, `--model_dir`, or `$NESSO_CACHE`) from Hugging Face at pinned commit SHAs under their respective upstream licenses:
  - [`recursionpharma/nesso`](https://huggingface.co/recursionpharma/nesso) (`v1.0.0`, Apache-2.0)
  - [`facebook/esm2_t33_650M_UR50D`](https://huggingface.co/facebook/esm2_t33_650M_UR50D) (MIT)
- **Pickle safety (`ccd.pkl`):** `nesso-mlx` verifies the exact SHA-256 digest of the official pinned `.model/nesso/ccd.pkl` before unpickling and converts it to a lazy SQLite index (`ccd.sqlite`) using RDKit binary serialization. Custom `--ccd` pickle files emit an explicit security warning — only pass trusted files.
- **Non-endorsement:** `nesso-mlx` is an independent community MLX port and is not affiliated with or endorsed by Recursion Pharmaceuticals or Meta Platforms.
