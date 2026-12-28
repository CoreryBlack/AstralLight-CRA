use super::{CASES, Case, Input, Output, ROWS, encode, parse, run_program};
use cra_models::{AdamW, AdamWConfig, CausalTargets, Input as Token, Parameter};
use sha2::{Digest, Sha256};
use std::{collections::BTreeMap, env, path::Path, time::Instant};

const WARMUP: usize = 4;

const STEPS: usize = 60;
const SPLIT: usize = 50;
const CONFIG: AdamWConfig = AdamWConfig {
    beta1: 0.9,
    beta2: 0.95,
    epsilon: 1e-8,
    weight_decay: 0.1,
    max_grad_norm: 1.0,
};

fn evaluate(executable: &Path, case: &Case, input: &mut Input, state: &AdamW) -> Output {
    for (name, leaf) in &mut input.leaves {
        leaf.values.copy_from_slice(state.values(name).unwrap());
    }
    let label = format!("local-overfit/{}/{}", case.arm, state.steps());
    let request = encode(case, input, &input.batch);
    parse(
        &run_program(executable, &label, &request, &[]),
        &label,
        "host-f64",
        case,
        &input.batch,
    )
}

fn check_loss(input: &Input, output: &Output, targets: &CausalTargets) {
    let mut flat = output.logits.chunks_exact(input.config.vocab);
    let logits = ROWS.map(|rows| flat.by_ref().take(rows).map(<[f64]>::to_vec).collect());
    assert!(flat.next().is_none());
    let expected_targets = targets
        .labels()
        .iter()
        .flatten()
        .map(|label| label.map_or(-1, |v| i32::try_from(v).unwrap()));
    assert!(output.targets.iter().copied().eq(expected_targets));
    let loss = targets.loss(&logits).unwrap();
    assert!((loss.mean() - output.mean_loss).abs() < 1e-11);
}

fn update(input: &Input, state: &mut AdamW, out: &Output) {
    let mut flat = out.gradients.as_slice();
    let gradients = input
        .leaves
        .iter()
        .map(|(key, leaf)| {
            let (head, tail) = flat.split_at(leaf.values.len());
            flat = tail;
            (key.clone(), head.to_vec())
        })
        .collect();
    assert!(flat.is_empty());
    let lr = 0.004 * ((state.steps() + 1).min(4) as f64 / 4.0);
    let result = state.update(lr, &gradients).unwrap();
    assert!(result.grad_norm > 0.0 && result.grad_norm.is_finite());
}

#[test]
#[ignore = "requires the hash-verified local CRA_OVERFIT_HOST_F64 executable"]
fn same_packed_fixture_overfits_all_three_arms_with_exact_restart() {
    let executable = env::var_os("CRA_OVERFIT_HOST_F64").unwrap();
    let executable = Path::new(&executable);
    assert!(executable.is_absolute() && executable.is_file());
    let first: Input = serde_json::from_str(CASES[0].input_json).unwrap();
    let batch = first.batch.each_ref().map(|sample| {
        sample
            .iter()
            .map(|row| {
                row.map(|r| Token {
                    token: r.token,
                    segment: r.segment,
                })
            })
            .collect::<Vec<_>>()
    });
    let refs = batch.each_ref().map(Vec::as_slice);
    let targets = CausalTargets::new(&refs, first.config.vocab).unwrap();
    let supervised = targets.labels().iter().flatten().flatten().count();
    let active = refs
        .iter()
        .flat_map(|sample| sample.iter())
        .flatten()
        .count();
    let packed = ROWS.iter().sum::<usize>();
    for case in &CASES {
        let mut input: Input = serde_json::from_str(case.input_json).unwrap();
        assert_eq!(input.batch, first.batch);
        assert_eq!(input.config, first.config);
        let initial = input.leaves.clone();
        let run: [u8; 32] = Sha256::digest(case.input_json.as_bytes()).into();
        let make_state = || {
            AdamW::new(
                CONFIG,
                run,
                initial
                    .iter()
                    .map(|(key, leaf)| {
                        (
                            key.clone(),
                            Parameter {
                                shape: leaf.shape.clone(),
                                values: leaf.values.clone(),
                                decay: leaf.shape.len() == 2,
                            },
                        )
                    })
                    .collect::<BTreeMap<_, _>>(),
            )
            .unwrap()
        };
        let mut state = make_state();
        let mut start = 0.0;
        let mut saved = None;
        let mut step_seconds = Vec::new();
        let mut fixture_seconds = 0.0;
        let mut optimizer_seconds = 0.0;
        let mut validation_seconds = 0.0;
        for step in 0..STEPS {
            let started = Instant::now();
            let out = evaluate(executable, case, &mut input, &state);
            let evaluated = started.elapsed();
            check_loss(&input, &out, &targets);
            if step == 0 {
                start = out.mean_loss;
            }
            let validated = started.elapsed();
            update(&input, &mut state, &out);
            let finished = started.elapsed();
            if step >= WARMUP {
                step_seconds.push(finished.as_secs_f64());
                fixture_seconds += evaluated.as_secs_f64();
                validation_seconds += (validated - evaluated).as_secs_f64();
                optimizer_seconds += (finished - validated).as_secs_f64();
            }
            if step + 1 == SPLIT {
                saved = Some(state.checkpoint().unwrap());
            }
        }
        let final_out = evaluate(executable, case, &mut input, &state);
        assert!(
            start > 0.0 && final_out.mean_loss < 0.5 * start,
            "{}: {start} -> {}",
            case.arm,
            final_out.mean_loss
        );
        check_loss(&input, &final_out, &targets);
        let mut replay = make_state();
        replay.restore(&saved.unwrap()).unwrap();
        for _ in SPLIT..STEPS {
            let out = evaluate(executable, case, &mut input, &replay);
            update(&input, &mut replay, &out);
        }
        let replay_out = evaluate(executable, case, &mut input, &replay);
        assert_eq!(replay_out.logits, final_out.logits);
        assert_eq!(replay_out.pairs, final_out.pairs);
        assert_eq!(
            replay_out.mean_loss.to_bits(),
            final_out.mean_loss.to_bits()
        );
        let checkpoint = state.checkpoint().unwrap();
        assert_eq!(checkpoint, replay.checkpoint().unwrap());
        let elapsed = step_seconds.iter().sum::<f64>();
        step_seconds.sort_unstable_by(f64::total_cmp);
        let n = step_seconds.len();
        let p50_ms = (step_seconds[(n - 1) / 2] + step_seconds[n / 2]) * 500.0;
        let p95_ms = step_seconds[(95 * n).div_ceil(100) - 1] * 1e3;
        let samples_ms = step_seconds.iter().map(|s| s * 1e3).collect::<Vec<_>>();
        eprintln!(
            "CPU arm={} phase=fixture_train_step width={} context={} samples={} vocab={} precision=fp64 warmup={WARMUP} repeats={n} supervised_per_step={supervised} active_per_step={active} packed_per_step={packed} supervised_tok_s={:.2} active_tok_s={:.2} steps_s={:.2} p50_ms={p50_ms:.3} p95_ms={p95_ms:.3} fixture_mean_ms={:.3} optimizer_mean_ms={:.3} validation_mean_ms={:.3} samples_ms={samples_ms:?}",
            case.arm,
            first.config.width,
            first.config.context,
            ROWS.len(),
            first.config.vocab,
            (supervised * n) as f64 / elapsed,
            (active * n) as f64 / elapsed,
            n as f64 / elapsed,
            fixture_seconds * 1e3 / n as f64,
            optimizer_seconds * 1e3 / n as f64,
            validation_seconds * 1e3 / n as f64,
        );
        eprintln!(
            "{} fixed_batch host-f64 steps={STEPS} exact_replay={} initial_loss={start:.9} final_loss={:.9} checkpoint_sha256={:x}",
            case.arm,
            STEPS - SPLIT,
            final_out.mean_loss,
            Sha256::digest(&checkpoint)
        );
    }
}
