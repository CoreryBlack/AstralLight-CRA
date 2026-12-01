# Training cost: no estimate until full-step device throughput

**Status: BLOCKED.** No complete parallel training steps have been measured. Historical width-8 scalar timings, static projection MAC subtotals, and peak device specifications cannot be used as input. No listed run is authorized by this paper estimate.

| Tokens per arm per seed | T0 GPU hours | L0 GPU hours | C0 GPU hours | Three-arm hours |
|---:|---:|---:|---:|---:|
| 32,000,000 | — | — | — | — |
| 64,000,000 | — | — | — | — |
| 128,000,000 | — | — | — | — |
| 268,435,456 | — | — | — | — |
| 500,000,000 | — | — | — | — |
| 1,000,000,000 | — | — | — | — |

Use a throughput `s[a,p]` in **effective training tokens/s**, measured end to end for one arm `a`, precision `p` and pinned match condition. For `N` tokens, pure training hours are `N/(3600*s[a,p])`. Add independently measured startup, validation, checkpoint writes, and final verification, without counting overhead already included in `s`. For three arms sum their separate hours; for multiple seeds sum per-seed hours or multiply by the number of comparable seeds only with that assumption explicit. Multi-GPU estimates count per-device hours separately from wall time. If pricing is approved, multiply hours by the corresponding approved rate; integrate measured device power over the relevant phases for kWh. Report median/range across benchmark repetitions and whether runtime includes validation or checkpoints. Do not pool precisions, configs, or compute budgets.

Measured inputs currently absent: [throughput benchmark](throughput-benchmark.json), [device preflight](device-preflight.log). No rent, training, or remote modifications performed.
