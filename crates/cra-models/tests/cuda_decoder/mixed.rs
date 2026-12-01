use super::*;
use cra_models::{AdamW, AdamWConfig, Parameter};
use sha2::{Digest, Sha256};

const SOURCE_SHA256SUMS: &str = include_str!(
    "../../../../experiments/verification/backward/three-arm-decoder-torch-cpu-v1/SHA256SUMS"
);
const ADAMW: AdamWConfig = AdamWConfig {
    beta1: 0.9,
    beta2: 0.95,
    epsilon: 1e-8,
    weight_decay: 0.1,
    max_grad_norm: 1.0,
};
const LR: f64 = 1e-4;

// The master weights, gradient reduction, and moments remain FP32. These
// envelopes are fixed independently of the test results.
const NORM_TOL: Tolerance = Tolerance {
    abs: 3e-6,
    rel: 2e-5,
};
const CLIP_TOL: Tolerance = Tolerance {
    abs: 3e-7,
    rel: 2e-5,
};
const STATE_TOLS: [Tolerance; 3] = [
    Tolerance {
        abs: 3e-7,
        rel: 0.0,
    },
    Tolerance {
        abs: 3e-6,
        rel: 0.0,
    },
    Tolerance {
        abs: 3e-7,
        rel: 0.0,
    },
];

#[derive(Deserialize)]
struct MixedArchive {
    torch_version: String,
    python_version: String,
    device: String,
    bf16: MixedEvaluation,
    p3: MixedEvaluation,
    fp32_pairs: PairLists,
    fixed: Option<MixedEvaluation>,
}

#[derive(Deserialize)]
struct MixedEvaluation {
    #[serde(flatten)]
    evaluation: Evaluation,
    adamw: AdamwState,
}

#[derive(Deserialize)]
struct AdamwState {
    norm: f64,
    clip: f64,
    weights: Vec<f64>,
    first: Vec<f64>,
    second: Vec<f64>,
}

struct Program {
    executable: PathBuf,
    backend: String,
}

impl Program {
    fn from_env(executable_var: &str, backend_var: &str) -> Self {
        let path = env::var_os(executable_var).unwrap_or_else(|| panic!("set {executable_var}"));
        assert!(!path.is_empty(), "{executable_var} is empty");
        let executable =
            std::path::absolute(path).unwrap_or_else(|err| panic!("{executable_var}: {err}"));
        assert!(
            executable.is_file(),
            "{executable_var} is not a file: {}",
            executable.display()
        );
        let backend = env::var(backend_var).unwrap_or_else(|err| panic!("{backend_var}: {err}"));
        Self {
            executable,
            backend,
        }
    }
}

fn source_hash(case: &Case) -> [u8; 32] {
    let name = format!("{}.input.json", case.arm);
    let expected = SOURCE_SHA256SUMS
        .lines()
        .filter_map(|line| line.split_once("  "))
        .find_map(|(hash, file)| (file == name).then_some(hash))
        .unwrap_or_else(|| panic!("no archived SHA-256 for {name}"));
    let actual = Sha256::digest(case.input_json.as_bytes());
    assert_eq!(format!("{actual:x}"), expected, "{name}: source input hash");
    actual.into()
}

fn request(case: &Case, input: &Input, replay: Option<&PairLists>) -> String {
    let mut request = encode(case, input, &input.batch);
    if let Some(schedules) = replay {
        let count = schedules.iter().map(Vec::len).sum::<usize>();
        if count > 0 {
            writeln!(request, "replay {count}").unwrap();
            for list in schedules.iter().flatten() {
                write!(request, "{}", list.len()).unwrap();
                for [left, right] in list {
                    write!(request, " {left} {right}").unwrap();
                }
                request.push('\n');
            }
        }
    }
    request
}

fn split_step<'a>(
    bytes: &'a [u8],
    label: &str,
    backend: &str,
    scalars: usize,
) -> (&'a [u8], AdamwState, &'a [u8]) {
    assert!(bytes.is_ascii(), "{label}: expected ASCII stdout");
    let (before, rest) = std::str::from_utf8(bytes)
        .unwrap()
        .split_once("adamw-step1 ")
        .unwrap_or_else(|| panic!("{label}: missing AdamW update"));
    let after_start = rest
        .find(&format!("\n{backend} "))
        .unwrap_or_else(|| panic!("{label}: missing post-update evaluation"));
    let (state, after) = rest.split_at(after_start + 1);
    let mut tokens = Tokens {
        rest: state.split_ascii_whitespace(),
        label,
        index: 0,
    };
    let norm = tokens.finite("gradient norm");
    let clip = tokens.finite("clipping scale");
    tokens.count("updated scalar count", scalars);
    let mut read = |field| (0..scalars).map(|_| tokens.finite(field)).collect();
    let state = AdamwState {
        norm,
        clip,
        weights: read("updated weight"),
        first: read("first moment"),
        second: read("second moment"),
    };
    assert!(
        tokens.rest.next().is_none(),
        "{label}: trailing AdamW tokens"
    );
    assert!(
        norm >= 0.0 && clip > 0.0 && clip <= 1.0,
        "{label}: invalid norm/clip"
    );
    (before.as_bytes(), state, after.as_bytes())
}

fn rust_adamw(input: &Input, before: &Output, source_hash: [u8; 32]) -> AdamwState {
    let mut optimizer = AdamW::new(
        ADAMW,
        source_hash,
        input
            .leaves
            .iter()
            .map(|(name, leaf)| {
                (
                    name.clone(),
                    Parameter {
                        shape: leaf.shape.clone(),
                        values: leaf.values.iter().map(|&x| f64::from(x as f32)).collect(),
                        decay: leaf.shape.len() == 2,
                    },
                )
            })
            .collect(),
    )
    .unwrap();
    let mut offset = 0;
    let gradients = input
        .leaves
        .iter()
        .map(|(name, leaf)| {
            let start = offset;
            offset += leaf.values.len();
            (name.clone(), before.gradients[start..offset].to_vec())
        })
        .collect();
    assert_eq!(offset, before.gradients.len());
    let step = optimizer.update(LR, &gradients).unwrap();
    assert_eq!(step.step, 1);
    let mut state = AdamwState {
        norm: step.grad_norm,
        clip: step.clipping_scale,
        weights: Vec::with_capacity(offset),
        first: Vec::with_capacity(offset),
        second: Vec::with_capacity(offset),
    };
    for name in input.leaves.keys() {
        let (first, second) = optimizer.moments(name).unwrap();
        state
            .weights
            .extend_from_slice(optimizer.values(name).unwrap());
        state.first.extend_from_slice(first);
        state.second.extend_from_slice(second);
    }
    state
}

fn verify_adamw(label: &str, actual: &AdamwState, expected: &AdamwState) {
    let norm = NORM_TOL.check(format_args!("{label}: norm"), actual.norm, expected.norm);
    let clip = CLIP_TOL.check(format_args!("{label}: clip"), actual.clip, expected.clip);
    let mut max_errors = [0.0_f64; 3];
    for (kind, (name, got, want)) in [
        ("weights", &actual.weights, &expected.weights),
        ("first", &actual.first, &expected.first),
        ("second", &actual.second, &expected.second),
    ]
    .into_iter()
    .enumerate()
    {
        assert_eq!(got.len(), want.len(), "{label}: {name} scalar count");
        for (i, (&got, &want)) in got.iter().zip(want).enumerate() {
            max_errors[kind] = max_errors[kind].max(STATE_TOLS[kind].check(
                format_args!("{label}: {name}[{i}]"),
                got,
                want,
            ));
        }
    }
    eprintln!(
        "{label}: max_abs_error norm={norm:.8e} clip={clip:.8e} weights={:.8e} first={:.8e} second={:.8e}",
        max_errors[0], max_errors[1], max_errors[2],
    );
}

fn verify_causality(label: &str, program: &Program, case: &Case, input: &Input, before: &Output) {
    let mut batch = input.batch.clone();
    let (watch, next, later) = (4, 5, 7);
    let watched = batch[0][watch].unwrap();
    let target = batch[0][next].unwrap();
    let changed = batch[0][later].as_mut().unwrap();
    assert_eq!(watched.segment, target.segment, "{label}: target segment");
    assert_eq!(watched.segment, changed.segment, "{label}: future segment");
    let replacement = (changed.token + 1) % CONFIG.vocab;
    changed.token = replacement;

    // No replay argument: P2 selects afresh and P3 reruns the full FP32 shadow
    // on the perturbed batch before evaluating the mixed decoder.
    let bytes = run(&program.executable, label, &encode(case, input, &batch));
    let changed = parse(&bytes, label, &program.backend, case, &batch);
    assert_eq!(
        changed.targets[next], replacement as i32,
        "{label}: future mutation did not reach the executable"
    );
    assert_eq!(
        before.targets[watch], target.token as i32,
        "{label}: target"
    );
    assert_eq!(
        changed.targets[watch], before.targets[watch],
        "{label}: earlier target"
    );
    for token in 0..CONFIG.vocab {
        let i = watch * CONFIG.vocab + token;
        assert_eq!(
            changed.logits[i].to_bits(),
            before.logits[i].to_bits(),
            "{label}: future change affected logits[0][{watch}][{token}]"
        );
    }
    eprintln!("{label}: identical earlier target and logits");
}

fn verify_step(
    program: &Program,
    case: &Case,
    input: &Input,
    expected: &MixedEvaluation,
    source_hash: [u8; 32],
    replay: Option<&PairLists>,
) {
    let backend = &program.backend;
    let mode = if replay.is_some() { "/fixed" } else { "" };
    let label = format!("{}/{backend}{mode}", case.arm);
    let req = request(case, input, replay);
    let output = run_program(&program.executable, &label, &req, &["--one-step"]);
    let (before_bytes, state, after_bytes) = split_step(&output, &label, backend, case.scalars);
    let plain = run(&program.executable, &label, &req);
    assert!(
        before_bytes == plain.as_slice(),
        "{label}: pre-step bytes differ from plain run"
    );

    let before = parse(before_bytes, &label, backend, case, &input.batch);
    // Compare same-precision evaluations with the unchanged FP32 forward and
    // gradient envelopes. Neither side's master gradients are cast to BF16.
    verify(
        &label,
        input,
        &expected.evaluation,
        &before,
        FP32_FORWARD,
        FP32_GRADIENT,
    );
    verify_adamw(
        &format!("{label} AdamW vs PyTorch"),
        &state,
        &expected.adamw,
    );
    let given_gradients = rust_adamw(input, &before, source_hash);
    verify_adamw(
        &format!("{label} AdamW vs Rust on emitted gradients"),
        &state,
        &given_gradients,
    );

    let mut reload_input = input.clone();
    let mut offset = 0;
    for leaf in reload_input.leaves.values_mut() {
        let end = offset + leaf.values.len();
        leaf.values.copy_from_slice(&state.weights[offset..end]);
        offset = end;
    }
    assert_eq!(offset, case.scalars, "{label}: reloaded scalar count");
    let reload_label = format!("{label} reload");
    let reload = run(
        &program.executable,
        &reload_label,
        &request(case, &reload_input, replay),
    );
    assert!(
        after_bytes == reload.as_slice(),
        "{label}: post-step bytes differ after reload"
    );
    let after = parse(after_bytes, &reload_label, backend, case, &input.batch);
    assert_eq!(
        after.targets, before.targets,
        "{label}: targets changed after update"
    );
    eprintln!(
        "{label}: exact before/reload parity, norm={:.8e} clip={:.8e}, loss {:.9} -> {:.9} (delta {:+.9e})",
        state.norm,
        state.clip,
        before.mean_loss,
        after.mean_loss,
        after.mean_loss - before.mean_loss
    );

    if replay.is_none() {
        verify_causality(
            &format!("{label} causal isolation"),
            program,
            case,
            input,
            &before,
        );
    }
}

#[test]
#[ignore = "requires local CRA_DECODER_P2/P3, exact CRA_DECODER_P2_BACKEND/P3_BACKEND and CRA_DECODER_ORACLE_DIR archives"]
fn decoder_bf16_matches_independent_oracle() {
    let p2 = Program::from_env("CRA_DECODER_P2", "CRA_DECODER_P2_BACKEND");
    let p3 = Program::from_env("CRA_DECODER_P3", "CRA_DECODER_P3_BACKEND");
    assert!(
        matches!(
            (p2.backend.as_str(), p3.backend.as_str()),
            ("host-bf16", "host-bf16-fp32-selection")
                | ("cuda-sm80-bf16", "cuda-sm80-bf16-fp32-selection")
        ),
        "expected matching host or cuda-sm80 P2/P3 backend tags; got {:?} and {:?}",
        p2.backend,
        p3.backend
    );
    let oracle_dir = env::var_os("CRA_DECODER_ORACLE_DIR").expect("set CRA_DECODER_ORACLE_DIR");
    assert!(!oracle_dir.is_empty(), "CRA_DECODER_ORACLE_DIR is empty");
    let oracle_dir = PathBuf::from(oracle_dir);
    for case in &CASES {
        let hash = source_hash(case);
        let input: Input = serde_json::from_str(case.input_json).unwrap();
        assert_eq!(input.arm, case.arm, "{}: input arm", case.arm);
        assert_eq!(input.config, CONFIG, "{}: input config", case.arm);
        assert_eq!(
            input.leaves.len(),
            case.tensors,
            "{}: input tensor count",
            case.arm
        );
        let path = oracle_dir.join(format!("{}.json", case.arm));
        let bytes = std::fs::read(&path).unwrap_or_else(|err| panic!("{}: {err}", path.display()));
        let archive: MixedArchive = serde_json::from_slice(&bytes)
            .unwrap_or_else(|err| panic!("{}: {err}", path.display()));
        assert_eq!(archive.device, "cpu", "{}: oracle device", case.arm);
        let torch_release = archive.torch_version.split('+').next().unwrap();
        assert_eq!(torch_release, "2.8.0", "{}: oracle Torch release", case.arm);
        assert!(
            !archive.python_version.is_empty(),
            "{}: missing oracle Python version",
            case.arm
        );
        eprintln!(
            "{}: Torch {} Python {} CPU oracle at {}",
            case.arm,
            archive.torch_version,
            archive.python_version,
            path.display()
        );
        assert_eq!(
            archive.p3.evaluation.pairs, archive.fp32_pairs,
            "{}: P3 oracle did not retain the FP32 shadow schedule",
            case.arm
        );
        // The ordinary P3 input contains no replay bytes: the binary must
        // supply the independent FP32 schedule, not consume the oracle's.
        verify_step(&p2, case, &input, &archive.bf16, hash, None);
        verify_step(&p3, case, &input, &archive.p3, hash, None);
        if let Some(fixed) = &archive.fixed {
            verify_step(
                &p2,
                case,
                &input,
                fixed,
                hash,
                Some(&fixed.evaluation.pairs),
            );
        }
    }
}
