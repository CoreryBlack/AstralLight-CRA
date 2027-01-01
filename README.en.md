# AstralLight-CRA

[简体中文](README.md) · **English**　|　[V2 report (Chinese)](experiments/verification/cra-native-training-v2/README.md) · [Rust core](crates/cra-general/) · [Apache 2.0](LICENSE)

[CRA-UCB V1 · Three development rounds and reproduction](cra-unified-benchmark/README.md#english) · [T6–T7 results (Chinese)](cra-unified-benchmark/round3/README.md)

AstralLight-CRA is a Rust research project on general cognitive architectures. Can a model form connections from experience, use them in its next computation, and revise the way it computes when new evidence arrives? We study these questions through mathematics and synthetic symbolic worlds.

## CRA 008 · Long-horizon structure selection

[Training and direct inference](cra-n-limits/phase03-horizon/README.en.md) · [Findings in Chinese](cra-n-limits/phase03-horizon/reports/FINDINGS.md) · [Individual failures](cra-n-limits/phase03-horizon/reports/CASES.md)

This standalone Rust snapshot compares short trials, longer trials, selection from personal history and Transformers using the same graph. Two cohorts of 20 seeds each confirmed noninferiority on 7 of 24 generalization comparisons at the same instruction budget. Four also met the superiority criterion. Overall parity remains unconfirmed.

## CRA N stable research snapshot · `cra-n-stable`

[Report and reproduction instructions (Chinese)](experiments/verification/cra-novelty-v1/README.md) · [Operation discovery](crates/cra-general/src/reversible/fold/circuit/morph/novelty.rs) · [Paired records](experiments/verification/cra-novelty-v1/results.jsonl)

N keeps 8,478 neural parameters frozen and stores operation graphs derived from failures at runtime. Each of three individuals passed 522 of 558 groups across 31 synthetic task families. No group passed in the absolute-value or three-condition families. The V2 working memory baseline follows below.

```sh
cargo fetch --locked
bash experiments/verification/cra-novelty-v1/run.sh experiments/runs/cra-n-replay
```

## A worked example

The model computes three intermediate results. Only later does it learn which one it needs. This example comes from the [recorded V2 predictions](experiments/verification/cra-native-training-v2/results.json) for seed 211, under `first_case`. Arithmetic wraps around the numbers 0 through 7, so subtracting 1 from 0 gives 7.

```text
B = 1 → A = 0 → C = 4 → 4 distractors → cue A or B → 4 distractors → add or subtract 1
```

| Final operation | Target | Standard training | Paired training |
|---|---:|---:|---:|
| A + 1 | 1 | 1 | 1 |
| A − 1 | 7 | 7 | 7 |
| B + 1 | 2 | 1 | 2 |
| B − 1 | 0 | 7 | 0 |

On these four trials, the standard model always answers as if the cue were A. Paired training presents two problems that differ only in the cue. To get both right, the model has to distinguish A from B. This example illustrates the test. The aggregate results below cover all three seeds.

## What V2 measured

V2 reuses all **8,478 parameters** from [V1](experiments/verification/cra-native-training-v1/README.md). Training included zero to three ordinary distractors. The table summarizes frozen evaluations across three seeds (101, 211, 307) and 12 new worlds. Each distractor count has 2,304 trials scored on the final symbol. A pair counts only when both answers are correct. The forced overwrite control replaces the state with its proposed update at every step. That proposal can still carry information from earlier events.

| Test | Standard training | Paired training | Forced overwrite |
|---|---:|---:|---:|
| Answer after 8 distractors | 78.65% | 79.90% | 24.52% |
| Answer after 32 distractors | 76.87% | 75.69% | 23.09% |
| 8 distractors, cue flipped, both correct | 667/1,152 | 812/1,152 | Not measured |

Paired training improved average consistency when the cue changed. Standard training scored higher after 32 distractors. With eight distractors, blocking a single read at the cue reduced paired accuracy from 79.90% to 61.59%. Blocking a read at an ordinary distractor gave 80.12%.

**Scope**　The experiment supplies event boundaries, role symbols and a review schedule. On the original unsegmented token stream, the paired model answered only 348 of 8,064 questions correctly (4.32%) after a two-token delay. Learning to identify events and retain several results over long intervals remains an open problem.

[Design and limitations](experiments/verification/cra-native-training-v2/README.md) · [Per-seed results](experiments/verification/cra-native-training-v2/results.json) · [Training trace](experiments/verification/cra-native-training-v2/trace.json) · [Scoring code](crates/cra-general/examples/working_memory/score.rs)

## Reading the code

| Research question | Implementation |
|---|---|
| How does one input affect the next computation? | [Recurrent core](crates/cra-general/src/core/stream.rs) and [language model](crates/cra-general/src/lm/mod.rs) |
| Which experiences can change future inference? | [Persistent units](crates/cra-general/src/core/evolution/mod.rs), [HNSW retrieval](crates/cra-general/src/core/evolution/hnsw.rs) and [relation diffusion](crates/cra-general/src/core/evolution/diffusion.rs) |
| When does an intermediate result affect a prediction? | [Working memory](crates/cra-general/src/lm/working.rs) reads the prior state, predicts, then writes the next state |
| How do we test whether the model uses the cue? | [Task generator](crates/cra-general/examples/working_memory/task.rs), [trainer](crates/cra-general/src/train.rs) and [intervention tests](crates/cra-general/tests/working.rs) |

`forward` reads persistent state. `observe` updates it with actual feedback. V2's `forward_events` carries working memory within a single call, starting each event stream at zero. These two forms of state have different lifetimes.

## Run locally

Use stable Rust and Cargo with support for the 2024 edition. The commands below run on CPU without a GPU, external datasets or pretrained weights.

```sh
git clone https://github.com/CoreryBlack/AstralLight-CRA.git
cd AstralLight-CRA
cargo test --locked -p cra-general --test working --test episodic --example working_memory
```

Full reproduction requires a POSIX shell, `shasum` and `cmp`. Build the examples first to cache their dependencies. The replay script then runs offline.

```sh
cargo build --locked --release -p cra-general --example native_training --example working_memory
experiments/verification/cra-native-training-v2/replay.sh --train
```

On a fresh checkout, the script rebuilds the V1 parent checkpoints in a temporary directory, reruns V2, and verifies the training trace, 15 checkpoints and full scores. Omit `--train` only if the checkpoints are already available locally. The original run used Rust CPU `f64` on an Apple M5. Bitwise agreement across platforms or toolchains remains unverified.

## Further reading and license

[Earlier architecture comparisons](docs/architecture.md) · [Math learning research branch](https://github.com/CoreryBlack/AstralLight-CRA/tree/research/cra-math-learning) · [Data policy](docs/data-policy.md)

The project code is licensed under the [Apache License 2.0](LICENSE). Third-party data and materials retain their own licenses.

**Keywords**　Rust · cognitive architecture · working memory · continual learning · compositional generalization · neural networks · HNSW · relational reasoning · reproducible research
