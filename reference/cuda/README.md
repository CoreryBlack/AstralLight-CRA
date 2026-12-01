# Fixed CRA on SM80

`fixed_fixture.cu` is a bounded scalar CUDA correctness fixture, not a decoder backend or throughput benchmark. It evaluates two packed samples (up to eight rows each), two heads, three slots, and one or two rounds, then computes the input and parameter VJP. The Rust acceptance test supplies the existing archived fixtures and owns the numerical assertions. No corpus, tokenizer, optimizer, or training run is involved.

Run from the CRA workspace root on an already approved, idle SM80 device, with an SM80-capable `nvcc` and Cargo dependencies staged. Run the separate device probe first, if present. This recipe neither allocates a cloud instance nor starts training.

```sh
mkdir -p target/cra-fixture-precision
nvcc -std=c++17 -arch=compute_80 -code=sm_80 --fmad=false -O2 \
  -DCRA_FIXTURE_FP64 reference/cuda/fixed_fixture.cu -o target/cra-fixture-precision/cuda-f64
nvcc -std=c++17 -arch=compute_80 -code=sm_80 --fmad=false -O2 \
  reference/cuda/fixed_fixture.cu -o target/cra-fixture-precision/cuda-f32
nvcc -std=c++17 -arch=compute_80 -code=sm_80 --fmad=false -O2 \
  -DCRA_FIXTURE_BF16 reference/cuda/fixed_fixture.cu -o target/cra-fixture-precision/cuda-bf16
```

For each executable, inspect the SM80 cubin with `cuobjdump --list-elf`, then run the corresponding bounded check, substituting `f32` or `bf16` for `f64`:

```sh
CRA_FIXED_EXECUTABLE="$PWD/target/cra-fixture-precision/cuda-f64" \
CRA_FIXED_BACKEND=cuda-sm80-f64 CRA_FIXED_REPEATS=32 \
  timeout 120s cargo test -p cra-reference --test cuda_fixed --locked --offline -- \
  --ignored --exact cuda_fixed_exec_l1_fixture_verification --nocapture
```

The test compares exact pair lists and reports the continuous errors. FP64 and FP32 use the corresponding archived PyTorch arithmetic; BF16 is compared to the FP32 archive with a separately declared error envelope. BF16 rounds both operands of linear projections to nearest-even BF16. Products, accumulation, logits, gating, softmax, state and gradients are FP32. The VJP uses a straight-through cast and does not differentiate the discrete pair selection. This checks a mixed scalar policy, not Tensor Core use or mixed-precision training.

Run FP64 and FP32 first. The full-projection BF16 candidate's [FP32 agreement preflight](../../experiments/verification/fixed-fixture-precision-v2/host-precision-r2.log) shows a hard pair-selection change and a forward value outside the FP32 envelope. The same-policy comparison below is separate; it does not change the FP32 agreement test or its thresholds.

### Fixed-pair counterfactual and FP32 shadow selection

Build the shadow variant alongside the FP32 and BF16 fixtures. It runs an unquantized FP32 forward on the same inputs, then uses the resulting legal pair lists in the mixed pass. It does not backpropagate through the shadow. The extra forward preserves the entire FP32 state ancestry, including prior-round writes, and logs the extra projection and tape-node counts. It is a semantic control, not an optimized precision split.

```sh
nvcc -std=c++17 -arch=compute_80 -code=sm_80 --fmad=false -O2 \
  -DCRA_FIXTURE_BF16 -DCRA_FIXTURE_FP32_SELECTION reference/cuda/fixed_fixture.cu \
  -o target/cra-fixture-precision/cuda-p3

CRA_PRECISION_PLATFORM=cuda-sm80 CRA_FIXED_REPEATS=32 \
CRA_P1_EXECUTABLE="$PWD/target/cra-fixture-precision/cuda-f32" \
CRA_P2_EXECUTABLE="$PWD/target/cra-fixture-precision/cuda-bf16" \
CRA_P3_EXECUTABLE="$PWD/target/cra-fixture-precision/cuda-p3" \
CRA_TORCH_PYTHON=/absolute/path/to/pinned/python \
  timeout 120s cargo test -p cra-reference --test cuda_fixed --locked --offline -- \
  --ignored --exact precision_paths::bf16_fixed_pair_counterfactual --nocapture
```

The Rust test compares autonomous and forced BF16 each against a same-policy PyTorch oracle. P3 must be exactly equal to the mixed run forced to use the external FP32 indices, but P3 itself cannot accept those indices from outside. Metrics separate ordered-list changes, membership changes and overlap with FP32 reference pairs (not relevance recall), fixed-path gradient error, and per-round state differences. Endpoint shortlists rank scores; the crossed pair cap ranks by rank sum and then left rank. A score margin at one boundary is not a stability guarantee for the other.

For offline device verification, generate the six CPU references with the ignored `precision_paths::archive_bf16_oracle` test, setting `CRA_TORCH_PYTHON` and `CRA_BF16_ORACLE_DIR` to an existing empty absolute directory. After transfer, verify the archive's SHA-256 manifest and run `precision_paths::bf16_fixed_pair_counterfactual_archived` with `CRA_BF16_ORACLE_DIR` instead of `CRA_TORCH_PYTHON`; keep the same device executable variables. The verifier compares the exact fixture request and FP32 schedule against the archived request before using its result. See the [original A100 FP64/FP32 run](../../experiments/verification/a100-fixed-fixture-v1/device.log) and [offline BF16 comparison](../../experiments/verification/a100-fixed-fixture-v1/device-bf16-oracle.log).

Each process includes a warmup and then `CRA_FIXED_REPEATS` (1–64) allocate/execute/free cycles. It checks identical results within a process and logs `cudaMemGetInfo` for live and released samples. The released free-memory drift threshold is 4 MiB from the warmed baseline; device-wide counters require an idle GPU to be interpretable. Timing includes allocation, launch, synchronization and copies. It is not kernel throughput; the byte count is owned fixture scratch, not a model's peak VRAM. Archive the device inventory, source/binary hashes, compile output, test output and pre/post-run occupancy together. Keep a failed comparison separate from an unstarted or interrupted run.

## Three-arm bounded decoder and one optimizer update

`decoder_fixture.cu` shares the CRA attention and analytic reverse tape with the fixed operator fixture. It takes the named weights for the archived width-8 T0, L0 and C0 cases. It computes the full packed decoder and mean next-token loss, including tied embedding gradients and L0's shared-weight executions. `--one-step` adds a single matrix-decay AdamW update from zero moments with global clipping and then recomputes the loss. The Rust tests check all archived logits, labels, selected pairs and gradients, and separately check both moments, all updated weights and exact parity with reloading only those weights. This is not a trainer, checkpoint, incremental KV cache, or performance backend.

From a verified source snapshot, with an idle approved SM80 and locked Cargo dependencies staged, run the FP32 and FP64 checks serially. Select only the approved device via `CUDA_VISIBLE_DEVICES`. Use a new output directory to preserve prior evidence.

```sh
mkdir target/cra-decoder-fixture-v1
nvcc -std=c++17 -arch=compute_80 -code=sm_80 --fmad=false -O2 \
  reference/cuda/decoder_fixture.cu -o target/cra-decoder-fixture-v1/cuda-f32
nvcc -std=c++17 -arch=compute_80 -code=sm_80 --fmad=false -O2 -DCRA_FIXTURE_FP64 \
  reference/cuda/decoder_fixture.cu -o target/cra-decoder-fixture-v1/cuda-f64
for mode in f32 f64; do
  executable="$PWD/target/cra-decoder-fixture-v1/cuda-$mode"
  cuobjdump --list-elf "$executable" | grep 'sm_80' || exit 1
  sha256sum "$executable" || exit 1
  CRA_DECODER_EXECUTABLE="$executable" CRA_DECODER_BACKEND="cuda-sm80-$mode" \
    timeout -k 5s 120s cargo test -p cra-models --test cuda_decoder --locked --offline \
    cuda_decoder_ -- --ignored --nocapture --test-threads=1 || exit 1
done
```

## Three-arm mixed precision diagnostics and checkpoint replay

The same width-8 decoder also builds P2 with `-DCRA_FIXTURE_BF16` and P3 with both `-DCRA_FIXTURE_BF16 -DCRA_FIXTURE_FP32_SELECTION`. P3 computes a fresh full FP32 schedule, does not accept caller-provided pair IDs, and differentiates only the mixed pass. `--trace` appends CRA per-head/slot/round projections, scores/ranks, read values, gate and state to an otherwise identical result. Neither mode uses a Tensor Core kernel.

Use a new run directory and verify the source, executables and the three PyTorch CPU oracle JSON files before executing. Generate each oracle with `python -I -B reference/pytorch/decoder.py --mixed` and the corresponding unchanged `*.input.json` in `experiments/verification/backward/three-arm-decoder-torch-cpu-v1`. Set `CRA_DECODER_ORACLE_DIR` to the directory containing `T0.json`, `L0.json`, `C0.json`. Set `CRA_DECODER_P1`, `CRA_DECODER_P2`, `CRA_DECODER_P3` to absolute executable paths and `CRA_DECODER_P1_BACKEND`, `CRA_DECODER_P2_BACKEND`, `CRA_DECODER_P3_BACKEND` to `cuda-sm80-f32`, `cuda-sm80-bf16`, `cuda-sm80-bf16-fp32-selection`, respectively. A host build may use only matching `host-*` tags and has no weight as device evidence.

Run the following exact filters separately with `cargo test -p cra-models --test cuda_decoder --locked --offline FILTER -- --ignored --nocapture --test-threads=1`:

- `decoder_bf16_matches_independent_oracle`: all named gradients, logits, causal labels, ordered pairs and the first AdamW update in P2/P3. Independently checks clips and moments against PyTorch and the Rust optimizer reference.
- `decoder_precision_counterfactual`: FP32 trajectory vs autonomous and fixed-index mixed paths. `CRA_DECODER_DIAGNOSTICS_OUT` may point to a new JSON file for complete rank/score/state evidence. A passing measurement test does not imply that BF16 agrees with FP32; inspect `NUMERICAL_DRIFT` and `DISCRETE_SELECTION_DRIFT` separately.
- `decoder_micro_adamw_checkpoint_replay`: P1/P2 only, opt in to 10 or 100 steps via `CRA_DECODER_TRAIN_STEPS`. Supply the checked source hash as `CRA_DECODER_SOURCE_SHA256` and a new output directory via `CRA_DECODER_TRAIN_OUT`. The Rust fixture coordinator owns FP32 AdamW state and sampler/scheduler, and evaluates each batch in a fresh fixture process. Replays from the legal after-optimizer boundary are bit-exact; no accumulation in flight is supported. This is bounded synthetic verification, not a production Rust CUDA trainer or a device-resident optimizer benchmark.

See the [mixed precision contract and frozen synthetic gates](../../experiments/verification/decoder-mixed-replay-v1/precision-and-gates.md). Full-size execution, a parallel Rust backend, and proof of native BF16 acceleration require separate measurements.

