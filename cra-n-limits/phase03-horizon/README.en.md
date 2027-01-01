# CRA 008 · Long-horizon structure selection

[简体中文](README.md) · **English**　|　[Findings in Chinese](reports/FINDINGS.md) · [Full report](reports/REPORT.md) · [Failures](reports/CASES.md) · [Preregistration](cfg/PREREGISTRATION.md)

Can an individual learn to distinguish fast early progress from later generalization? Each run allows four competitions. Two branches start from the same state and train for 376 steps each. The learner commits at step 232. Both branches train for another 144 steps, and their outcomes can change future choices. The edit space is hand-designed. This standalone snapshot uses its own [Rust core](vendor/cra-general/src/) and leaves the stable model at the repository root intact.

Two cohorts of 20 seeds each confirmed noninferiority on 7 of 24 generalization comparisons against Transformers using the same graph under the instruction budget. Four also met the superiority criterion, all on curriculum shifts against fixed graphs. Retention met 17 of 27 criteria. Overall parity remains unconfirmed. Individual history changed 43 of 480 decisions. Reversing one decision at a time showed 5 gains, 34 ties and 4 losses for the history-based choice. The two cohorts did not establish a consistent independent gain from history.

## Verify the published tables

From the repository root, use Python 3 and shasum. No model build is needed. This checks SHA-256 digests and recomputes 316 comparisons in each cohort from paired per-seed tables. Open [the interactive charts](reports/explorer.html) locally after checkout.

~~~sh
cd cra-n-limits/phase03-horizon
bash verify.sh
~~~

## Train and query a model

Run the following inside this directory on an Apple Silicon Mac with rustup and Python 3. The training meter uses macOS process instruction counters. Exact trajectories may depend on the [recorded compiler and hardware](cfg/hardware.txt).

~~~sh
cargo fetch --locked
cargo fetch --locked --manifest-path demo/Cargo.toml
cargo fetch --locked --manifest-path vendor/cra-general/Cargo.toml
bash setup.sh
python3 rerun.py math work/compare --methods CRA Post Quick Tf TfPrior
python3 scripts/export_demo.py work/compare/2666886717/K-LongContrastScopeDelayed work/demo
echo '{"kind":"calculate","left":"1000","op":"-","right":"0001"}' | tmp/engine/cra-horizon-demo work/demo
echo '{"kind":"remember","a":8,"b":3,"delay":32}' | tmp/engine/cra-horizon-demo work/demo
python3 rerun.py late work/reversal --batch replica --seed 1669289988 \
  --methods CRA Post LongContrastJointLateScopeFlip1Delayed
~~~

Setup regenerates and verifies 680 files across 40 seeds. Use fresh output directories. The first demo returns `0999` and then `[8,3]`. In the last example CRA solved 0/48 new mixed items and both controls solved 48/48. The `same` marker checks exact training and prediction digests, including failed runs.

The public runner covers 197 conditions per seed. Another 22 historical controls per seed are preserved as results only. Original raw archives, checkpoints and executables stay outside Git. The default `repeat` mode uses the recorded training lengths. Use `--mode meter` for a new hardware budget measurement. See [commands and scope](PUBLIC.md), [training](src/bin/horizon.rs), [inference](src/bin/assess.rs), [scoring](audit/exact.rs) and [license](LICENSE).
