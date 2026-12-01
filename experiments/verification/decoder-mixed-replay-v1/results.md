# Width-8 decoder: mixed precision and deterministic recovery

**Run:** `cra-exp001-decoder-mixed-replay-20261201-v1`, host `r2`, 2026-12-01 UTC. This run verifies bounded synthetic computation only. It does not release Gate 0 or change any formal architecture, training data, tokenizer, or evaluation asset.

## Decisions

| Check | Outcome | Evidence |
|---|---|---|
| P0/P1 regression | PASS, host | [Decoder FP64/FP32](host-r2/regression.log): 4 explicit tests; [fixed operator](fixed-host-regression.log): 3 explicit tests (FP64, FP32, archived mixed counterfactual). Prior [A100 decoder](../three-arm-cuda-decoder-v1/device-r1.log) and [fixed operator](../a100-fixed-fixture-v1/device-bf16-oracle.log) are separate evidence. |
| P2/P3 implementation | PASS, host width 8 | [Mixed oracle test](host-r2/mixed.log) checks 1,044 logits, 36 target entries (including unscored rows), 10,446 gradients and 360 C0 ordered lists per mode. Maximum difference vs PyTorch 2.8.0 CPU: logits `1.20e-7`, gradients `3.46e-6`; after first AdamW update: weights `2.95e-8`, first moment `3.82e-8`, second moment `6.52e-9`. Earlier watched logits and target are unchanged after a future token perturbation. |
| BF16 behavior vs FP32 | FAIL: `NUMERICAL_DRIFT` in all three arms; `DISCRETE_SELECTION_DRIFT` in C0 | [Counterfactual](host-r2/counterfactual.json); the Rust measurement test itself passed. P3 is bit-exact with explicit P1-index replay in the same mixed evaluator, and rejects external schedules. It does not remove continuous drift. |
| 10/100-step optimization and recovery | PASS, same-host synthetic fixture, P1/P2 | [10 steps](host-r2/train10.log) and [100 steps](host-r2/train100.log). All six paths passed the declared finite, nonzero update and gradient-bound checks and reduced the fixed in-sample anchor loss. |
| New SM80 decoder work | `INFRASTRUCTURE_BLOCKED` before execution | [Strict SSH preflight](device-preflight.log) exit 255: no usable pinned ED25519 key in this session. No password was attempted, no remote command ran, no GPU was used, and no remote state was modified. |
| Scale ladder, native BF16 acceleration and P4 | NOT RUN | Width-8 scalar timings are not forward/backward/optimizer phase measurements for a CUDA training backend. No device tokens/s, actual FLOPs, utilization, peak/resident VRAM, power, or Tensor Core evidence. No scale ladder or 1,000-step run was started. |

## Numerical and discrete drift

| Arm | Fixed P1 IDs: max logit / gradient error | Autonomous: max logit / gradient error | Autonomous: components outside behavior envelope, logits / gradients |
|---|---:|---:|---:|
| T0 | 0.07687 / 0.37694 | 0.07687 / 0.37694 | 38 / 368 |
| L0 | 0.05058 / 0.05176 | 0.05058 / 0.05176 | 21 / 4 |
| C0 | 0.04778 / 0.05163 | 0.09509 / 0.05156 | 26 / 10 |

The C0 autonomous path replaced a member in four lists out of 360; retained pair overlap was 788/792, not relevance recall. Three changed lists involved internal shortlist reordering without a membership change; one changed a shortlist membership. The trace stores every adjacent score gap and the complete rank-sum ordering with left-rank tiebreak, not only the endpoint cutoff. The same-weight C0 autonomous-vs-fixed max logit difference was `0.09232`, separate from P3-vs-P1. C0 max state-write difference by round was `0.03825 → 0.05279` for fixed BF16 vs FP32, and `0.20402 → 0.19125` for autonomous vs fixed. These are maxima across sites, not the progression of a single slot or proof of amplification. The instrument counted 60 CRA head-token K/V materializations in the continuous pass and 60 more in P3's shadow pass, not a measured speedup. Ranking uses FP32 dot products on the relevant policy's projected operands and state. See the [precision contract](precision-and-gates.md) for conversion sites and accumulation rules.

## Multi-step trajectory and restart

| Arm | FP32 anchor at 0 → 10 → 100 | BF16 anchor at 0 → 10 → 100 | Final relative parameter L2 | Minimum paired gradient cosine over 100 steps |
|---|---:|---:|---:|---:|
| T0 | 4.4915 → 3.6331 → 1.5580 | 4.4837 → 3.6000 → 1.6007 | 3.63% | −0.4644 |
| L0 | 4.1229 → 3.6437 → 1.9106 | 4.1213 → 3.6334 → 1.7481 | 5.31% | −0.4153 |
| C0 | 4.7231 → 3.1528 → 1.2647 | 4.7155 → 3.1780 → 1.2210 | 5.11% | −0.2583 |

The trajectories used paired initialization, identical packed segmented batches, and the same FP32 Rust AdamW (four-step warmup to `0.004`, then linear decay to a quarter of peak at step 100). These are not the `1e-4` single-step oracle checks. The norm used in clipping is computed in FP32; the descriptive norms and cosine use FP64 accumulation on FP32 gradients. The observed pre-clip range across both paths was approximately `[1.1168, 53.6898]`. C0's sequences were exactly equal for 28,956 of 36,000 ordered lists across the 100 steps (80.43%). This cross-trajectory statistic mixes numerical policy effects and accumulated parameter differences and is not a single-step causal decomposition. Moment deltas, update L2, variance in gradient direction/size, and all pair metrics are in [steps.csv](host-r2/train100/steps.csv), per-module gradient distributions in [modules.csv](host-r2/train100/modules.csv), and C0 per-round/slot state norms in [state_norms.jsonl](host-r2/train100/state_norms.jsonl). [Derived trajectory summary](host-r2/trajectory-summary.json) is descriptive. There is no comparison on blind data.

The test reconstructs fresh coordinator state from on-disk checkpoints at step 7 or 73; 3 or 27 remaining steps per path match the uninterrupted run (18 and 162 exact replay steps in aggregate). Raw checkpoints, [runtime log](host-r2/train100/train.log), model/data/source/runner bindings and final-state hashes are in the [10-step report](host-r2/train10/report.json) and [100-step report](host-r2/train100/report.json). The checkpoint contains master weights, FP32 moments and step, scheduler step and last LR, sampler cursor and RNG, and the model/precision/optimizer/source/data/runner contract. Save is legal only after an optimizer step with zero pending accumulation. Each fixture process recreates its scratch; no device-resident state or forced process crash is certified. Corrupt/checksum-valid but semantically invalid/mismatched checkpoints were rejected. Learning/replay passing does not reverse the failure of BF16 to preserve FP32 behavior.

## Integrity, failures and remaining work

- [Host launcher](host-commands.sh) and phase logs contain the precise Cargo invocations. [Source manifest](host-r2/source.SHA256SUMS), [binary manifest](host-r2/binary.SHA256SUMS), [oracle manifest](host-r2/oracle.SHA256SUMS), source and binary snapshots and [environment versions](host-r2/environment.log) belong to the settled host `r2` evidence. Sources are content-hashed, not a Git commit. Rust owns all acceptance assertions; PyTorch only produces independent reference values.
- [Workspace gate](workspace-r2.log): formatting, check, strict clippy and default tests exit 0, with **69 passed, 0 failed, 14 ignored**. An additional **11 explicit host tests** passed: 4 FP32/FP64 decoder, 3 fixed-operator, 2 mixed/diagnostic and 2 staged replay. **New explicit GPU tests: 0.** Filtered suites are not counted as passed. The sibling AstralLight.Next Git checkout was not changed.
- `IMPLEMENTATION_ERROR`: initial Rust [macro parse failure](compile-attempt.log) and [missing import during module extraction](host-final/regression.log) are retained. After local reconciliation the latter was corrected in `r2`; no GPU work was started on either attempt. The [early workspace lint/test failures](workspace.log) are preserved. The [historical byte-level C0 archive comparison](legacy-oracle-regression.log) failed against an older associativity/order in `cra_fixed.py`; a [controlled rerun](legacy-oracle-controlled.log) with the same current fixed kernel demonstrates unchanged default CLI output on all three arms. Neither archived outputs nor P0/P1 tolerances were rewritten.
- Keep FP32 as the reference path. The architecture-independent continuous drift means an FP32 relation rank alone cannot resolve the entire behavior gap. P4 stays deferred until diagnostics can motivate an explicit precision boundary. After device preflight and a parallel Rust path are available, start the scale ladder in FP32 and keep same-backbone and parameter-matched profiles separate; rerun P2/P3 on the tiny SM80 fixture before claiming device mixed-precision correctness or acceleration.
