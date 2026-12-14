# Third-Party Notices

`nesso-mlx` — Copyright 2026 nesso-mlx contributors  
Licensed under the Apache License, Version 2.0 (see [`../LICENSE`](../LICENSE) and [`../NOTICE`](../NOTICE)).

---

## Upstream & Adapted Source Code

The following open-source projects were ported, adapted, or vendored into `nesso-mlx`:

### 1. Nesso-1 (`recursionpharma/nesso`)
- **Repository:** <https://github.com/recursionpharma/nesso> (`6c72f66720d9d3447fd73c515cda963e39128b1f`)
- **Copyright:** Copyright 2026 Recursion Pharmaceuticals
- **License:** Apache License 2.0 — see [`LICENSE-nesso.txt`](LICENSE-nesso.txt)
- **Usage:** Architecture, featurization, cropping, CLI/I/O contract, and reference test suite adapted for Apple MLX.

### 2. Upstream Attributions Carried Forward from `recursionpharma/nesso`
- **Boltz2** (<https://github.com/jwohlwend/boltz>) — **MIT**  
  `Copyright (c) 2024 Jeremy Wohlwend, Gabriele Corso, Saro Passaro`
- **OpenFold** (<https://github.com/aqlaboratory/openfold>) — **Apache License 2.0**  
  `Copyright 2024 AlQuraishi Laboratory` *(upstream source headers also retain `Copyright 2021 AlQuraishi Laboratory` and `Copyright 2021 DeepMind Technologies Limited`)*
- **AlphaFold3 PyTorch** (<https://github.com/lucidrains/alphafold3-pytorch>) — **MIT**  
  `Copyright (c) 2024 Phil Wang`

*Omitted upstream components:*
- **NVIDIA cuEquivariance** (Apache-2.0): Not ported or bundled (no CUDA dependencies in `nesso-mlx`).
- **PyTorch3D** (BSD-3-Clause): Omitted; `nesso-mlx` uses a clean-room NumPy SO(3) rotation implementation.

### 3. `esm-mlx` (`josephjojoe/esm-mlx`)
- **Repository:** <https://github.com/josephjojoe/esm-mlx> (`8d9adf42fc2b6745d807978ef590d70184f79531`)
- **Copyright:** Copyright (c) 2025 esm-mlx contributors
- **License:** MIT — see [`LICENSE-esm-mlx.txt`](LICENSE-esm-mlx.txt) and `nesso_mlx/_esm2/LICENSE`
- **Usage:** Privately vendored under `nesso_mlx/_esm2/` for PyTorch-free, `transformers`-free ESM-2 inference on MLX.

---

## Runtime Assets (Downloaded at Runtime — Not Redistributed)

PyPI wheels and sdists for `nesso-mlx` contain **code only**. The following model weights and data files are fetched directly from Hugging Face at runtime under their upstream licenses:

- **Nesso-1 weights & CCD (`recursionpharma/nesso`)** — Apache License 2.0 (model weights/config) and wwPDB Chemical Component Dictionary data (CC0-1.0 / Apache-2.0) serialized in `ccd.pkl`.
- **Meta ESM-2 (`facebook/esm2_t33_650M_UR50D`, <https://github.com/facebookresearch/esm>)** — MIT (`Copyright (c) Meta Platforms, Inc. and affiliates.`).

---

## Runtime Python Dependencies (Not Redistributed as Source)

- **Apple MLX** (`mlx`, `mlx-metal`) — MIT
- **RDKit** (`rdkit`) — BSD-3-Clause
- **NumPy** (`numpy`) — BSD-3-Clause
- **Click** (`click`) — BSD-3-Clause
- **PyYAML** (`pyyaml`) — MIT
- **Hugging Face Hub** (`huggingface-hub`) — Apache License 2.0

---

## Verbatim MIT License Terms for Adapted Upstream Components

### Boltz2 (`jwohlwend/boltz`)

```text
MIT License

Copyright (c) 2024 Jeremy Wohlwend, Gabriele Corso, Saro Passaro

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

### AlphaFold3 PyTorch (`lucidrains/alphafold3-pytorch`)

```text
MIT License

Copyright (c) 2024 Phil Wang

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```
