//! Bounded fixture training, not a production trainer: FP32 master weights and AdamW
//! live in this Rust coordinator; each forward/backward is a fresh fixture process.

use super::*;
use serde::Serialize;
use sha2::{Digest, Sha256};
use std::fs::{self, File};
use std::time::Instant;

use super::diagnostics::{SlotNorm, parse_trace};

#[path = "multi_step/evidence.rs"]
mod evidence;
#[path = "multi_step/runtime.rs"]
mod runtime;

use evidence::{Anchor, ArmReport, Evidence, STATE_NORMS_FILE};
use runtime::{
    Contract, DATA_VERSION, Layout, MAX_GRAD_NORM, MAX_STEPS, State, Update, assert_state,
    check_atomic_update, checked_restore, checkpoint, layout,
};

const MAX_REQUEST: usize = 256 * 1024;
const MAX_EXECUTABLE: u64 = 128 * 1024 * 1024;
fn remap(template: &Batch, shift: usize) -> Batch {
    template.each_ref().map(|sample| {
        sample
            .iter()
            .map(|row| {
                row.map(|row| Row {
                    token: (row.token + shift) % CONFIG.vocab,
                    ..row
                })
            })
            .collect()
    })
}

fn batch_key(batch: &Batch) -> [Vec<Option<(usize, u32)>>; 2] {
    batch.each_ref().map(|sample| {
        sample
            .iter()
            .map(|row| row.map(|row| (row.token, row.segment)))
            .collect()
    })
}

fn expected_targets(batch: &Batch) -> Vec<i32> {
    batch
        .iter()
        .flat_map(|sample| {
            sample.iter().enumerate().map(|(i, row)| {
                row.and_then(|row| {
                    sample[i + 1..]
                        .iter()
                        .flatten()
                        .find(|next| next.segment == row.segment)
                })
                .map_or(-1, |row| row.token as i32)
            })
        })
        .collect()
}

#[derive(Clone, Copy, Debug, Deserialize, PartialEq, Serialize)]
#[serde(rename_all = "kebab-case")]
enum Precision {
    F32,
    Bf16,
}

#[derive(Clone, Debug, Deserialize, PartialEq, Serialize)]
#[serde(deny_unknown_fields)]
struct Backend {
    tag: String,
    device: String,
    precision: Precision,
    executable_sha256: String,
}

struct Runner {
    executable: PathBuf,
    backend: Backend,
}

fn digest(bytes: &[u8]) -> String {
    format!("{:x}", Sha256::digest(bytes))
}

fn executable_digest(path: &Path) -> String {
    assert!(path.is_file(), "not a fixture file: {path:?}");
    let file = File::open(path).expect("open fixture executable");
    let mut hash = Sha256::new();
    let bytes = std::io::copy(&mut file.take(MAX_EXECUTABLE + 1), &mut hash).unwrap();
    assert!(
        (1..=MAX_EXECUTABLE).contains(&bytes),
        "fixture size out of bounds: {path:?}"
    );
    format!("{:x}", hash.finalize())
}

fn runner(path_var: &str, backend_var: &str, precision: Precision) -> Runner {
    let path = env::var_os(path_var).unwrap_or_else(|| panic!("set {path_var}"));
    assert!(!path.is_empty(), "{path_var} is empty");
    let executable = fs::canonicalize(path).unwrap_or_else(|e| panic!("{path_var}: {e}"));
    let tag = env::var(backend_var).unwrap_or_else(|_| panic!("set {backend_var}"));
    let suffix = match precision {
        Precision::F32 => "-f32",
        Precision::Bf16 => "-bf16",
    };
    let device = tag
        .strip_suffix(suffix)
        .filter(|device| matches!(*device, "host" | "cuda-sm80"))
        .unwrap_or_else(|| panic!("{backend_var}: expected host{suffix} or cuda-sm80{suffix}"))
        .to_owned();
    let executable_sha256 = executable_digest(&executable);
    Runner {
        executable,
        backend: Backend {
            tag,
            device,
            precision,
            executable_sha256,
        },
    }
}

fn source_sha256() -> String {
    let sha = env::var("CRA_DECODER_SOURCE_SHA256").expect("set CRA_DECODER_SOURCE_SHA256");
    assert!(
        sha.len() == 64
            && sha.bytes().all(|b| b.is_ascii_hexdigit())
            && sha.bytes().any(|b| b != b'0'),
        "CRA_DECODER_SOURCE_SHA256 must be a nonzero 64-digit source SHA-256"
    );
    sha.to_ascii_lowercase()
}

struct EvaluationRun<'a> {
    case: &'a Case,
    input: &'a mut Input,
    template: &'a Batch,
    evidence: &'a mut Evidence,
}

impl EvaluationRun<'_> {
    fn evaluate(
        &mut self,
        runner: &Runner,
        state: &State,
        batch: &Batch,
        phase: &str,
        step: u32,
    ) -> FixtureEvaluation {
        let Self {
            case,
            input,
            evidence,
            ..
        } = self;
        let label = format!("{}/{}/{phase}/{step}", case.arm, runner.backend.tag);
        let mut weights = state.weights().iter();
        for weight in input.leaves.values_mut().flat_map(|leaf| &mut leaf.values) {
            *weight = f64::from(*weights.next().expect("FP32 weight dimensions"));
        }
        assert!(weights.next().is_none(), "{label}: unused weights");
        let request = encode(case, input, batch);
        assert!(
            request.len() <= MAX_REQUEST,
            "{label}: request exceeds fixture bound"
        );
        let traced = case.arm == "C0";
        let args: &[&str] = if traced { &["--trace"] } else { &[] };
        evidence.log(format_args!(
            "launch {label} request_sha256={} bytes={} args={args:?}",
            digest(request.as_bytes()),
            request.len()
        ));
        let start = Instant::now();
        let stdout = run_program(&runner.executable, &label, &request, args);
        let elapsed = start.elapsed().as_micros();
        let stdout_sha256 = digest(&stdout);
        evidence.log(format_args!(
            "response {label} elapsed_us={elapsed} stdout_sha256={stdout_sha256} bytes={}",
            stdout.len()
        ));
        let tag = &runner.backend.tag;
        let (output, trace) = if traced {
            let (output, trace) = parse_trace(&stdout, &label, tag, case, batch);
            let norms = trace.state_norms();
            assert_eq!(
                norms.len(),
                output.pairs.iter().map(Vec::len).sum::<usize>(),
                "{label}: one state norm per CRA slot record"
            );
            assert!(
                !norms.is_empty()
                    && norms
                        .iter()
                        .all(|norm| norm.l2.is_finite() && norm.l2 >= 0.0),
                "{label}: absent or invalid state norm"
            );
            evidence.record_state_norms(tag, phase, step, &norms);
            (
                output,
                Some(TraceEvidence {
                    norms,
                    stdout_sha256,
                }),
            )
        } else {
            (parse(&stdout, &label, tag, case, batch), None)
        };
        assert_eq!(
            output.targets,
            expected_targets(batch),
            "{label}: packed next-token targets"
        );
        assert!(
            output.mean_loss.is_finite() && output.mean_loss > 0.0,
            "{label}: nonpositive or nonfinite loss"
        );
        FixtureEvaluation { output, trace }
    }

    fn step(
        &mut self,
        runner: &Runner,
        state: &mut State,
        layout: &Layout,
        limit: u32,
        phase: &str,
    ) -> StepTrace {
        let shift = state.next_shift();
        let batch = remap(self.template, shift);
        let step = state.step() + 1;
        let evaluation = self.evaluate(runner, state, &batch, phase, step);
        let update = state
            .update(&evaluation.output.gradients, layout, limit)
            .unwrap_or_else(|e| {
                panic!(
                    "{}/{}/{phase}/{step}: {e}",
                    self.case.arm, runner.backend.tag
                )
            });
        StepTrace {
            batch,
            shift,
            evaluation,
            update,
            state: state.clone(),
        }
    }
}

struct TraceEvidence {
    norms: Vec<SlotNorm>,
    stdout_sha256: String,
}

struct FixtureEvaluation {
    output: Output,
    trace: Option<TraceEvidence>,
}

struct StepTrace {
    batch: Batch,
    shift: usize,
    evaluation: FixtureEvaluation,
    update: Update,
    state: State,
}

fn assert_bits<T: PartialEq>(
    actual: impl IntoIterator<Item = T>,
    expected: impl IntoIterator<Item = T>,
    label: &str,
) {
    let (mut actual, mut expected) = (actual.into_iter(), expected.into_iter());
    let mut i = 0;
    loop {
        match (actual.next(), expected.next()) {
            (Some(a), Some(b)) => assert!(a == b, "{label}: bit mismatch at {i}"),
            (None, None) => return,
            _ => panic!("{label}: dimensions differ at {i}"),
        }
        i += 1;
    }
}

fn assert_output(actual: &Output, expected: &Output, label: &str) {
    assert_eq!(
        actual.mean_loss.to_bits(),
        expected.mean_loss.to_bits(),
        "{label}: loss"
    );
    assert_eq!(actual.targets, expected.targets, "{label}: targets");
    assert_eq!(actual.pairs, expected.pairs, "{label}: pair trace");
    assert_eq!(
        actual.tape_nodes, expected.tape_nodes,
        "{label}: tape nodes"
    );
    for (kind, a, b) in [
        ("logits", &actual.logits, &expected.logits),
        ("gradients", &actual.gradients, &expected.gradients),
    ] {
        assert_bits(
            a.iter().map(|x| x.to_bits()),
            b.iter().map(|x| x.to_bits()),
            &format!("{label}: {kind}"),
        );
    }
}

fn assert_evaluation(actual: &FixtureEvaluation, expected: &FixtureEvaluation, label: &str) {
    assert_output(&actual.output, &expected.output, label);
    match (&actual.trace, &expected.trace) {
        (Some(a), Some(b)) => {
            assert!(a.norms == b.norms, "{label}: C0 slot state norms differ");
            assert_eq!(
                a.stdout_sha256, b.stdout_sha256,
                "{label}: complete C0 trace bytes differ"
            );
        }
        (None, None) => (),
        _ => panic!("{label}: inconsistent trace presence"),
    }
}

fn assert_replay(actual: &StepTrace, expected: &StepTrace, label: &str) {
    assert_eq!(actual.shift, expected.shift, "{label}: vocabulary shift");
    assert_eq!(
        batch_key(&actual.batch),
        batch_key(&expected.batch),
        "{label}: batch"
    );
    assert_evaluation(&actual.evaluation, &expected.evaluation, label);
    assert_state(&actual.state, &expected.state, label);
    actual.update.assert_exact(&expected.update, label);
}

fn train_arm(
    case: &Case,
    runners: &[Runner; 2],
    source: &str,
    limit: u32,
    split: u32,
    evidence: &mut Evidence,
) -> ArmReport {
    let mut input: Input = serde_json::from_str(case.input_json).unwrap();
    let layout = layout(case, &input);
    let template = input.batch.clone();
    let mut eval = EvaluationRun {
        case,
        input: &mut input,
        template: &template,
        evidence,
    };
    let initial = State::initial(eval.input, case.scalars);
    let mut states = [initial.clone(), initial];
    let contracts = runners
        .each_ref()
        .map(|r| Contract::new(source, &r.backend, &layout, limit, case.arm == "C0"));
    check_atomic_update(&states[0], &layout, &contracts[0]);
    let mut anchors = Vec::new();
    let mut final_anchor = None;
    let mut prefix = None;
    let mut suffix = Vec::with_capacity((limit - split) as usize);
    let mut remap_counts = BTreeMap::<usize, usize>::new();
    let mut clipped_steps = [0, 0];
    let mut prior_lr = 0.0_f32;
    let checkpoint_files = runners
        .each_ref()
        .map(|r| format!("{}.{}.step{split}.ckpt", case.arm, r.backend.tag));
    for step in 0..=limit {
        if step > 0 {
            let traces = std::array::from_fn(|i| {
                eval.step(&runners[i], &mut states[i], &layout, limit, "uninterrupted")
            });
            let lr = states[0].last_lr();
            assert!(
                lr.is_finite() && lr > 0.0 && lr != prior_lr,
                "{}: scheduler did not advance",
                case.arm
            );
            prior_lr = lr;
            eval.evidence.record(case.arm, &layout, runners, &traces);
            *remap_counts.entry(traces[0].shift).or_default() += 1;
            for i in 0..2 {
                clipped_steps[i] += usize::from(traces[i].update.clip < 1.0);
            }
            if step == split {
                let hashes = std::array::from_fn(|i| {
                    let bytes = checkpoint(&contracts[i], &states[i]);
                    eval.evidence.write_checkpoint(&checkpoint_files[i], &bytes);
                    digest(&bytes)
                });
                prefix = Some((hashes, states.clone()));
            } else if step > split {
                suffix.push(traces);
            }
        }
        if matches!(step, 0 | 1 | 10 | 100) {
            let [p1, p2] = std::array::from_fn(|i| {
                eval.evaluate(&runners[i], &states[i], &template, "anchor", step)
            });
            eprintln!(
                "{} step {step}: fixed anchor loss {}={:.9} {}={:.9}",
                case.arm,
                runners[0].backend.tag,
                p1.output.mean_loss,
                runners[1].backend.tag,
                p2.output.mean_loss
            );
            anchors.push(Anchor {
                step,
                p1_loss: p1.output.mean_loss,
                p2_loss: p2.output.mean_loss,
            });
            if step == limit {
                final_anchor = Some([p1, p2]);
            }
        }
    }
    let end = anchors.last().unwrap();
    assert!(
        end.p1_loss < anchors[0].p1_loss && end.p2_loss < anchors[0].p2_loss,
        "{}: both fixed anchor losses must improve",
        case.arm
    );
    assert!(
        remap_counts.contains_key(&0) && remap_counts.len() >= 3,
        "{}: sampler did not diversify training batches",
        case.arm
    );
    assert!(
        clipped_steps.iter().all(|&n| n > 0),
        "{}: global clipping not exercised on both paths",
        case.arm
    );

    let (checkpoint_sha256, expected_prefix) = prefix.unwrap();
    let mut replay: [State; 2] = std::array::from_fn(|i| {
        let r = &runners[i];
        assert_eq!(
            executable_digest(&r.executable),
            r.backend.executable_sha256,
            "runner changed before replay"
        );
        let bytes = eval.evidence.read_checkpoint(&checkpoint_files[i]);
        assert_eq!(
            digest(&bytes),
            checkpoint_sha256[i],
            "recorded checkpoint changed on disk"
        );
        checked_restore(
            &bytes,
            &contracts[i],
            &contracts[1 - i],
            &expected_prefix[i],
        )
    });
    for traces in suffix {
        for i in 0..2 {
            let actual = eval.step(&runners[i], &mut replay[i], &layout, limit, "replay");
            let label = format!(
                "{}/{}/replay/{}",
                case.arm,
                runners[i].backend.tag,
                actual.state.step()
            );
            assert_replay(&actual, &traces[i], &label);
            eval.evidence.log(format_args!("parity {label} exact"));
        }
    }
    let final_anchor = final_anchor.unwrap();
    let final_sha256 = std::array::from_fn(|i| {
        let tag = &runners[i].backend.tag;
        let label = format!("{}/{tag}/final", case.arm);
        assert_eq!(replay[i].step(), limit);
        let actual = eval.evaluate(&runners[i], &replay[i], &template, "replay-anchor", limit);
        assert_evaluation(&actual, &final_anchor[i], &label);
        let final_bytes = checkpoint(&contracts[i], &states[i]);
        assert_eq!(
            checkpoint(&contracts[i], &replay[i]),
            final_bytes,
            "{label}: final snapshot"
        );
        let sha = digest(&final_bytes);
        eval.evidence
            .log(format_args!("parity {label} exact snapshot_sha256={sha}"));
        eprintln!(
            "{label}: {} replay steps exact, final SHA-256 {sha}",
            limit - split
        );
        sha
    });
    ArmReport {
        contracts,
        anchors,
        remap_counts,
        clipped_steps,
        checkpoint_files,
        checkpoint_sha256,
        final_sha256,
    }
}

#[test]
#[ignore = "requires separate CRA_DECODER_P1/P2 fixture executables, backend tags, and source SHA-256"]
fn decoder_micro_adamw_checkpoint_replay() {
    let runners = [
        runner("CRA_DECODER_P1", "CRA_DECODER_P1_BACKEND", Precision::F32),
        runner("CRA_DECODER_P2", "CRA_DECODER_P2_BACKEND", Precision::Bf16),
    ];
    let [p1, p2] = &runners;
    assert_eq!(
        p1.backend.device, p2.backend.device,
        "P1 and P2 must use the same device prefix"
    );
    assert_ne!(
        p1.executable, p2.executable,
        "P1 and P2 require separate executables"
    );
    assert_ne!(
        p1.backend.executable_sha256, p2.backend.executable_sha256,
        "P1 and P2 binary digests must differ"
    );
    let source = source_sha256();
    let (limit, split) = match env::var("CRA_DECODER_TRAIN_STEPS").as_deref() {
        Err(env::VarError::NotPresent) | Ok("100") => (MAX_STEPS, 73),
        Ok("10") => (10, 7),
        _ => panic!("CRA_DECODER_TRAIN_STEPS must be exactly 10 or 100"),
    };
    let mut evidence = Evidence::create();
    evidence.log(format_args!("scope=bounded-fixture device={} steps={limit} checkpoint_after={split} source_sha256={source} data_version={DATA_VERSION}", p1.backend.device));
    for runner in &runners {
        evidence.log(format_args!(
            "executable={} backend={} sha256={}",
            runner.executable.display(),
            runner.backend.tag,
            runner.backend.executable_sha256
        ));
    }
    let started = Instant::now();
    let arms: Vec<_> = CASES
        .iter()
        .map(|case| train_arm(case, &runners, &source, limit, split, &mut evidence))
        .collect();
    evidence.log(format_args!(
        "completed all arms elapsed_ms={} retries=0",
        started.elapsed().as_millis()
    ));
    let report = serde_json::json!({
        "scope": "synthetic width-8 fixture; Rust FP32 optimizer; no production or independent trajectory claim",
        "device": p1.backend.device,
        "steps": limit,
        "checkpoint_after_step": split,
        "replayed_steps_per_path": limit - split,
        "state_norms_file": STATE_NORMS_FILE,
        "checks": {
            "global_FP32_gradient_L2_exclusive": [0.0, MAX_GRAD_NORM],
            "update_L2": "finite and > 0",
            "anchor": "fixed in-sample batch; final loss strictly lower than step 0 for each path",
            "clipping": "FP32 sum of squares and sqrt; at least one clipped step per path",
            "replay": "exact batch, outputs, full pair traces, C0 traced output and slot norms, optimizer and final snapshot",
        },
        "metric_notes": [
            "Paired precision statistics are descriptive, not assertions of precision equivalence.",
            "Gradient diagnostics measure pre-clip FP32 values with f64 accumulation, separately from the FP32 clipping arithmetic; invalid gradients fail without a successful CSV row.",
            "Pair overlap is micro set Jaccard over lists and blank for dense paths; exact count compares ordered lists.",
            "State norms are C0 only (state-after-write L2, keyed by backend, phase, step and trace location); T0 and L0 use the ordinary fixture ABI.",
            "Source SHA-256 is caller-supplied provenance; binary and archive digests are computed here. Checksum detects corruption, not malicious replacement.",
        ],
        "arms": arms,
    });
    evidence.finish(&report);
}
