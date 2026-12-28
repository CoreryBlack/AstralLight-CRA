# Python research training backend

Independent PyTorch training backend for CRA-EXP-001. It implements the frozen
CRA v0.5.1 operator and the T0/L0/C0 decoders with batched tensor operations,
but it never imports the oracle under `reference/pytorch/` and shares no state
with the Rust/CUDA crates. Results from this backend are a separate ledger and
do not release Rust Gate 0.

**Status: research candidate, Gate 0-PY BLOCKED.** CPU and A100 GPU acceptance
have run; formal corpus admission, a frozen tokenizer and a frozen validation
protocol are still missing. Formal training is refused by
`TrainingAuthorization(profile="formal")`.

## Quick start

```sh
# requires Python 3.12 + torch 2.8 (the repository venv is target/cra-mixed-v1/torch)
cd research/python-training
PYTHONPATH=. ../../target/cra-mixed-v1/torch/bin/python -m unittest discover -s tests -v
```

S4 (width 512 / context 512) is opt-in on CPU:

```sh
CRA_SCALING_S4=1 PYTHONPATH=. ../../target/cra-mixed-v1/torch/bin/python \
  -m unittest tests.test_scaling -v
```

## What is here

| Module | Purpose |
|---|---|
| `cra_training/config.py` | frozen configurations and the same-backbone / param-matched profiles |
| `cra_training/selection.py` | segment-major causal layout, exact stable top-k, rank-sum pair traversal |
| `cra_training/model.py` | vectorized T0/L0/C0 decoder; FP64 / FP32 / simulated BF16 / CUDA-only native BF16 |
| `cra_training/optimizer.py` | AdamW (reference semantics) and warmup+cosine schedule |
| `cra_training/data.py` | Rust-compatible packed stream, cursor, fail-closed tokenizer contract |
| `cra_training/checkpoint.py` | complete checkpoint save/restore with identity and checksum checks |
| `cra_training/runtime.py` | training steps, accumulation, metrics, validation, release gate |
| `cra_training/evaluate.py` | deterministic exact-answer evaluation, greedy decode helper |
| `cra_training/manifest.py` | experiment manifest and Gate 0-PY ledger |
| `cra_training/scaling.py` | S0–S4 measured ladder |
| `tools/` | inventory, fixture debug, acceptance battery |

## Guarantees verified here

- T0/L0/C0 FP64 logits, loss and every gradient match the independent oracle
  exactly on the archived width-8 fixtures; C0 ordered pair reads match exactly.
- The first CRA block trace (positional weights, pair weights, mix gate, read,
  writeback, pooling) matches the oracle to ≤8.9e-16.
- FP32 stays inside the declared 2e-5 tolerance.
- Simulated BF16 matches the reference `--mixed` policy (360/360 pair reads).
- AdamW matches the archived oracle for weights and both moments.
- 10-step and 100-step checkpoint resumes are bit-exact.
- Activation checkpointing matches the plain backward pass on every gradient.
- Python/Rust tensor names, shapes, parameter counts and stage schedules are identical
  (cross-backend loading itself is not executed).
- S0–S4 complete forward/backward/AdamW with finite values.

## What is not verified here

Formal corpus and
tokenizer admission; frozen validation/blind evaluation; cross-language byte
equality of the packed stream; cross-backend checkpoint loading and moment
 transfer; P3 fixed-index replay. A100 numbers are batch-1 at context 1024 and
 must be re-measured after the microbatch is frozen. See
`experiments/verification/python-training-v1/` for the versioned evidence.

## Acceptance battery

```sh
cd ../..
PYTHONPATH=research/python-training CRA_SCALING_S4=1 \
  target/cra-mixed-v1/torch/bin/python \
  research/python-training/tools/run_acceptance.py \
  --output-dir experiments/verification/python-training-v1 --force
```

The runner refuses to overwrite a non-empty directory without `--force` and
writes a SHA-256 manifest for every report.
