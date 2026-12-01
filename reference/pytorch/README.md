# CRA CPU references

## Three-arm decoder

`decoder.py` independently constructs T0, L0 and C0 from named parameter values; it shares only the standalone Python CRA suboperator below. It emits logits, packed next-token labels, mean causal cross-entropy, detailed pair indices and named autograd gradients in FP64 and FP32. Loop executions reuse the same leaves; input and output use the same embedding leaf.

```sh
CRA_TORCH_PYTHON=/absolute/path/to/venv/bin/python \
  cargo test -p cra-models --locked --offline --lib decoder_pytorch_oracle -- \
  --ignored --nocapture --test-threads=1
```

This Rust verifier compares all fixture logits, labels and losses. It checks one centered finite-difference direction per unique parameter tensor and requires identical CRA pairs in both precisions and at both perturbed points. The [fixture and logs](../../experiments/verification/backward/three-arm-decoder-torch-cpu-v1/) use tiny CPU decoders, not the 45M models or a CUDA gate. `CRA_DECODER_EVIDENCE_DIR` optionally records the input and results in an existing, empty absolute directory. This does not implement Rust analytic backpropagation or validate accelerator numerics or a training update.

## AdamW update

`optimizer.py` uses PyTorch's CPU FP64 AdamW with supplied gradients, an explicit learning-rate sequence, and a global norm clip without an epsilon in the clipping denominator. Rust checks parameter values, first and second moments, and clipping for each step. This is a separate optimizer oracle, not a model training run or evidence for a GPU optimizer.

```sh
CRA_TORCH_PYTHON=/absolute/path/to/venv/bin/python \
  cargo test -p cra-models --locked --offline --test adamw \
  cpu_adamw_matches_pytorch_updates_and_moments -- --ignored --nocapture
```

[Inputs, outputs and replay evidence](../../experiments/verification/adamw-torch-cpu-v1/) are archived separately. `CRA_OPTIMIZER_EVIDENCE_DIR` optionally records results in an existing, empty absolute directory.

## Fixed CRA attention

`cra_fixed.py` is an independent eager implementation of the fixed CRA **attention increment**, not a model, trainer, or test driver. It reads one JSON case on stdin and emits FP64 and FP32 increments, internal traces and vector–Jacobian products. PyTorch never calls the Rust implementation. The Rust verifier supplies the input, compares both traces, and differentiates the separate FP64 Rust forward by centered differences for each scalar leaf. It requires the exact same proposal indices at both perturbations; no derivative through sorting or top-k is claimed.

The three [verification fixtures](../../experiments/verification/backward/cra-fixed-torch-v1/) cover full dual-read with rotary embeddings, disabled relation branch with no rotary embeddings, and a cotangent supported only on one position. The last case checks exact zero input gradients outside that position's batch, segment and prefix, including padded rows. Per-case JSON records include named tensor shapes and values, packed segment IDs, output cotangent, both PyTorch result precisions and the Rust finite-difference VJP. `SHA256SUMS` covers the fixtures and test log.

The Rust scalar reverse pass can be verified without Python against those already-recorded PyTorch results and the independent centered differences:

```sh
cargo test -p cra-reference --test pytorch_oracle --locked --offline \
  analytic_fp64_vjp_matches_archived_pytorch_and_causal_zeros -- --nocapture
```

The reverse pass uses the actual Rust forward-selected ordered pairs and does not differentiate selection. The three cases compare every scalar and require exact zero gradients on inaccessible rows. It is a bounded CPU FP64 reference, not a trainer or CUDA implementation.

To regenerate the PyTorch comparisons from the workspace root, use a Python with the pinned CPU dependencies:

```sh
CRA_TORCH_PYTHON=/absolute/path/to/venv/bin/python \
  cargo test -p cra-reference --test pytorch_oracle --locked --offline -- \
  --ignored --nocapture --test-threads=1
```

An optional `CRA_ORACLE_EVIDENCE_DIR` must be a new, empty, absolute output directory; the verifier creates each result exclusively and will not overwrite a fixture. The normal workspace suite does not run the two Python-dependent tests; running the explicit command is required for this evidence. The archived `oracle.Cargo.lock` is the dependency snapshot used for that run; the current workspace lockfile may include newer, unrelated crates.

Scope: this verifies only the local CPU reference attention operator. It does not establish BF16 behavior, GPU allocator or cache behavior, end-to-end decoder gradients, optimizer updates, or CUDA readiness.
