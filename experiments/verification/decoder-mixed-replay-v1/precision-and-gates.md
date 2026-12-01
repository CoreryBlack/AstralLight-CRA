# CRA-EXP-001 bounded decoder mixed precision and replay

Task/run ID: `cra-exp001-decoder-mixed-replay-20261201-v1`. Fixture-only verification; no formal training, tokenizer, corpus, blind data, paid GPU, changes to old snapshots, or P4. P0/P1 regression gates unchanged. Maximum 10 then 100 synthetic steps per arm and precision, checkpoint suffix replay included; no 1,000-step run. Local command budget: at most 10 minutes per verification invocation, serial device/fixture checks, one retry per identified issue after reconciling which files and tests ran, under 512 MiB new durable evidence. Any already-authorized A100 run additionally requires a pinned host and usable credentials, a new isolated operation directory, one idle SM80 device, a bounded compile/test window and a final independent idle/log check. No 45M profiling on the scalar fixture.

## Precision contract

| Boundary | P0 | P1 | P2 / P3 |
|---|---|---|---|
| Master parameters, tied input lookup, optimizer moments, gradient storage and accumulation | FP64 | FP32 | FP32 |
| Linear weights and activation operands (including logits, endpoint and relation projections, gate projections) | FP64 | FP32 | rounded RN-even to BF16 immediately before multiplication, represented as decoded FP32 scalars in the fixture |
| Projection multiplication and accumulation, RMSNorm, RoPE, attention scoring after the projection, Softmax, gate nonlinearity/mixing, slot writeback, pooling, add/residual, loss, clipping and AdamW | FP64 | FP32 | FP32 |
| Rank and pair selection | stable indices from FP64 scores | stable indices from FP32 scores | P2: FP32 scores derived from mixed operands and state; P3: indices from a complete independent P1 state trajectory |

Tied input embeddings are not rounded at lookup; their output matvec uses rounded operands. Backward uses the rounded multiplication operands with straight-through casts, no lower-precision gradient cast and no gradient through discrete selection. No native Tensor Core claim; the fixture only intends to exercise per-operand BF16 rounding (native CUDA conversion where built) with scalar FP32 arithmetic. No external retrieval. P3 is a diagnostic double forward and does not establish an efficient mixed precision policy. It is not equivalent to re-sorting an existing mixed state in FP32.

## Three independent decisions

1. **Implementation:** exact targets and ordered pairs; PyTorch 2.8.0 eager CPU independently checks all logits, gradients and the first AdamW update under the same selected precision. Bound `abs + rel*|reference|`, forward `2e-5 + 1e-4*|ref|`, gradient `3e-5 + 2e-4*|ref|` for FP32-accumulated mixed output, separate norm/state gate. P3 must exactly match explicit P1 index replay. Finiteness, shapes and causal invariants are hard gates.
2. **Behavior:** for this synthetic fixture only, persisted forward `0.015 + 0.02*|P1|` and gradient `0.01 + 0.05*|P1|` envelopes. Any component outside is `NUMERICAL_DRIFT` for that BF16-to-P1 comparison, independently of implementation. Any changed ordered pair list is `DISCRETE_SELECTION_DRIFT` (report membership separately). Auto vs fixed is a counterfactual effect; no required monotonicity and no inference about semantic pair relevance. These diagnostics are not gates for other dataset/model sizes.
3. **Learning / recovery:** repeat the same synthetic stream and scheduler for P1 and P2. Log paired trajectories; hard checks on finite loss and state, bounded nonzero gradients/updates, fixed-anchor loss improvement, and exact post-boundary restart. No requirement of long-run elementwise P1/P2 equality. No in-flight accumulated gradient checkpoint; batch/optimizer boundary only. Runtime states must either be stored or derived under checkpoint identity.
