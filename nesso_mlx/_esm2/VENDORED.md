# Vendored ESM-2 MLX Implementation (`_esm2`)

This private subpackage (`nesso_mlx._esm2`) vendors and adapts the core ESM-2
transformer architecture and tokenizer from
[`josephjojoe/esm-mlx`](https://github.com/josephjojoe/esm-mlx) under the MIT
License (see [`LICENSE`](./LICENSE)).

- **Upstream Repository:** `https://github.com/josephjojoe/esm-mlx`
- **Vendored Commit SHA:** `8d9adf42fc2b6745d807978ef590d70184f79531`
- **Upstream License:** MIT License (`Copyright (c) 2025 esm-mlx contributors`)
- **Upstream Weight Source:** Official Meta ESM-2 weights on Hugging Face
  (`facebook/esm2_t33_650M_UR50D`, pinned revision
  `08e4846e537177426273712802403f7ba8261b6c`, MIT License)

## Modifications for `nesso-mlx`

1. **Private namespace & zero PyTorch / `transformers` dependency:**
   Relocated into private `nesso_mlx/_esm2/` to avoid any top-level package
   name collision. Removed PyTorch weight-conversion scripts and unused
   `RobertaLMHead` / `ContactPredictionHead` modules (Nesso-1 consumes only
   encoder hidden states).
2. **Direct Hugging Face `model.safetensors` loading (`weights.py`):**
   Added `sanitize_esm2_weights()` and `load_esm2()` to load official
   `facebook/esm2_t33_650M_UR50D/model.safetensors` directly via `mx.load()`
   with `strict=True`, mapping all 531 encoder parameters and dropping the 42
   unused tensors (`lm_head.*`, `esm.contact_head.*`,
   `esm.embeddings.position_*`, and per-layer `rotary_embeddings.inv_freq`).
3. **Exact rotary frequency fidelity:**
   Preserves checkpoint rotary `inv_freq` buffers (in `fp32`) when present in
   official HF checkpoints—matching Hugging Face `EsmModel.load_hook` for
   `facebook/esm2_t33_650M_UR50D`, whose training checkpoint stored
   fp16-rounded `inv_freq` values—with analytic `fp32` `inv_freq` fallback for
   checkpoints without stored `inv_freq`, and uses fused half-split RoPE
   (`traditional=False`).
4. **Upstream `nesso` hidden-state contract & precision discipline (`model.py`):**
   Returns final post-`emb_layer_norm_after` hidden states `[1, seq_len + 2, 1280]`
   matching upstream `recursionpharma/nesso` (plus optional `all_layers=True`
   for `[num_layers + 1, seq_len + 2, 1280]` single-pass extraction and
   `repr_layers`), keeps `LayerNorm(eps=1e-5)` weights and normalization math in
   `fp32` across `fp32`/`bf16`/`fp16` modes, uses exact `erf` `nn.gelu`,
   generalizes `token_dropout` eval scaling (`0.88` with 0 masks, matching HF
   `EsmEmbeddings`), and uses `mx.fast.scaled_dot_product_attention`.
5. **Hugging Face `EsmTokenizer` compatibility (`tokenizer.py`):**
   Added longest-match tokenization over the full 33-token ESM-2 alphabet
   (`<cls>=0, <pad>=1, <eos>=2, <unk>=3, <mask>=32`, non-canonical amino acids
   `X/B/U/Z/O/./-`) so special tokens and unknown characters match Hugging Face
   `EsmTokenizer` identically with zero `transformers` import.
6. **Composite-key disk caching & memory unload (`weights.py`):**
   Added atomic `.safetensors` embedding caching under
   `<model_dir>/esm_embeddings/<sha256>.safetensors` (keyed by
   `(esm_repo, esm_revision, precision, sequence_sha256)`, tensor key
   `"embeddings"`) plus `unload()` and `ESM2Embedder` helpers calling
   `gc.collect()` and `mx.clear_cache()`.
