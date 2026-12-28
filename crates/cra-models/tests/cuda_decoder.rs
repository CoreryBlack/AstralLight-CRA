use std::collections::BTreeMap;
use std::env;
use std::fmt::{self, Write as _};
use std::io::{Read, Write as _};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::str::{FromStr, SplitAsciiWhitespace};
use std::thread;

use serde::Deserialize;

#[path = "cuda_decoder/diagnostics.rs"]
mod diagnostics;
#[path = "cuda_decoder/local_overfit.rs"]
mod local_overfit;
#[path = "cuda_decoder/mixed.rs"]
mod mixed;
#[path = "cuda_decoder/multi_step.rs"]
mod multi_step;
#[path = "cuda_decoder/one_step.rs"]
mod one_step;

const ROWS: [usize; 2] = [8, 4];
// Bounds both decoder records plus weights and two moments for at most 4,800 leaves.
const MAX_STDOUT_BYTES: u64 = 1024 * 1024;
const CONFIG: Config = Config {
    width: 8,
    heads: 2,
    ffn: 16,
    blocks: 4,
    vocab: 29,
    context: 9,
    selected: [1, 2, 4],
    relation: 3,
    slot_width: 4,
    slots: 3,
    shortlist: 3,
    pair_cap: 4,
    rounds: 2,
};

struct Case {
    arm: &'static str,
    id: usize,
    stages: usize,
    tensors: usize,
    scalars: usize,
    input_json: &'static str,
    torch_json: &'static str,
}

macro_rules! archived_case {
    ($arm:literal, $id:literal, $stages:literal, $tensors:literal, $scalars:literal) => {
        Case {
            arm: $arm,
            id: $id,
            stages: $stages,
            tensors: $tensors,
            scalars: $scalars,
            input_json: include_str!(concat!(
                "../../../experiments/verification/backward/three-arm-decoder-torch-cpu-v1/",
                $arm,
                ".input.json"
            )),
            torch_json: include_str!(concat!(
                "../../../experiments/verification/backward/three-arm-decoder-torch-cpu-v1/",
                $arm,
                ".torch.json"
            )),
        }
    };
}

const CASES: [Case; 3] = [
    archived_case!("T0", 0, 4, 50, 2864),
    archived_case!("L0", 1, 7, 50, 2864),
    archived_case!("C0", 2, 4, 146, 4718),
];

#[derive(Clone, Debug, Deserialize, PartialEq, serde::Serialize)]
struct Config {
    width: usize,
    heads: usize,
    ffn: usize,
    blocks: usize,
    vocab: usize,
    context: usize,
    selected: [usize; 3],
    relation: usize,
    slot_width: usize,
    slots: usize,
    shortlist: usize,
    pair_cap: usize,
    rounds: usize,
}

#[derive(Clone, Copy, Debug, Deserialize, PartialEq, serde::Serialize)]
struct Row {
    token: usize,
    segment: u32,
}

type Batch = [Vec<Option<Row>>; 2];
type PairLists = [Vec<Vec<[usize; 2]>>; 2];

#[derive(Clone, Deserialize)]
struct Leaf {
    shape: Vec<usize>,
    values: Vec<f64>,
}

#[derive(Clone, Deserialize)]
struct Input {
    arm: String,
    config: Config,
    batch: Batch,
    leaves: BTreeMap<String, Leaf>,
}

#[derive(Deserialize)]
struct Archive {
    device: String,
    fp64: Evaluation,
    fp32: Evaluation,
}

#[derive(Deserialize)]
struct Evaluation {
    logits: [Vec<Vec<f64>>; 2],
    targets: [Vec<Option<i32>>; 2],
    mean_loss: f64,
    gradients: BTreeMap<String, Vec<f64>>,
    pairs: PairLists,
}

#[derive(Clone, Copy)]
struct Tolerance {
    abs: f64,
    rel: f64,
}

impl Tolerance {
    fn check(self, label: fmt::Arguments<'_>, actual: f64, expected: f64) -> f64 {
        let error = (actual - expected).abs();
        let limit = self.abs + self.rel * expected.abs();
        assert!(
            actual.is_finite() && expected.is_finite() && error <= limit,
            "{label}: actual={actual:.17e}, expected={expected:.17e}, abs_error={error:.9e}, limit={limit:.9e}"
        );
        error
    }
}

const FP64: Tolerance = Tolerance {
    abs: 2e-11,
    rel: 1e-9,
};
const FP32_FORWARD: Tolerance = Tolerance {
    abs: 2e-5,
    rel: 1e-4,
};
const FP32_GRADIENT: Tolerance = Tolerance {
    abs: 3e-5,
    rel: 2e-4,
};

fn encode(case: &Case, input: &Input, batch: &Batch) -> String {
    let [n0, n1] = batch.each_ref().map(Vec::len);
    assert_eq!([n0, n1], ROWS, "{} input row counts", case.arm);
    let mut request = String::new();
    writeln!(request, "{} {n0} {n1}", case.id).unwrap();
    for row in batch.iter().flatten() {
        if let Some(Row { token, segment }) = row {
            assert!(*token < CONFIG.vocab && i32::try_from(*segment).is_ok());
            writeln!(request, "{token} {segment}").unwrap();
        } else {
            request.push_str("-1 -1\n");
        }
    }
    writeln!(request, "{}", input.leaves.len()).unwrap();
    // The map's lexicographic order defines both the input and gradient ABI.
    for (name, leaf) in &input.leaves {
        assert!(
            !name.is_empty()
                && name.is_ascii()
                && name.split_ascii_whitespace().next() == Some(name)
        );
        assert_eq!(
            leaf.shape.iter().product::<usize>(),
            leaf.values.len(),
            "{name}"
        );
        write!(request, "{name} {}", leaf.values.len()).unwrap();
        for &value in &leaf.values {
            assert!(value.is_finite(), "{name}: non-finite input weight");
            write!(request, " {value:.17e}").unwrap();
        }
        request.push('\n');
    }
    request
}

fn run(executable: &Path, label: &str, request: &str) -> Vec<u8> {
    run_program(executable, label, request, &[])
}

fn run_program(executable: &Path, label: &str, request: &str, args: &[&str]) -> Vec<u8> {
    let mut child = Command::new(executable)
        .args(args)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .spawn()
        .unwrap_or_else(|err| panic!("{label}: could not launch {}: {err}", executable.display()));
    let mut stdin = child.stdin.take().unwrap();
    let stdout = child.stdout.take().unwrap();
    let mut bytes = Vec::new();
    // Drain stdout concurrently with the request to avoid pipe buffer deadlocks.
    thread::scope(|scope| {
        let writer = scope.spawn(move || stdin.write_all(request.as_bytes()));
        let read = stdout.take(MAX_STDOUT_BYTES + 1).read_to_end(&mut bytes);
        let oversized = bytes.len() as u64 > MAX_STDOUT_BYTES;
        if read.is_err() || oversized {
            let _ = child.kill();
        }
        let status = child
            .wait()
            .unwrap_or_else(|err| panic!("{label}: wait failed: {err}"));
        let written = writer.join().unwrap();
        read.unwrap_or_else(|err| panic!("{label}: stdout read failed: {err}"));
        assert!(
            !oversized,
            "{label}: stdout exceeds {MAX_STDOUT_BYTES} bytes"
        );
        assert!(status.success(), "{label}: executable exited with {status}");
        written.unwrap_or_else(|err| panic!("{label}: stdin write failed: {err}"));
    });
    bytes
}

struct Tokens<'a> {
    rest: SplitAsciiWhitespace<'a>,
    label: &'a str,
    index: usize,
}

impl<'a> Tokens<'a> {
    fn next(&mut self, field: &str) -> &'a str {
        let token = self
            .rest
            .next()
            .unwrap_or_else(|| panic!("{}: missing {field} at token {}", self.label, self.index));
        self.index += 1;
        token
    }

    fn number<T: FromStr>(&mut self, field: &str) -> T {
        let token = self.next(field);
        token.parse().unwrap_or_else(|_| {
            panic!(
                "{}: invalid {field} at token {}: {token:?}",
                self.label,
                self.index - 1
            )
        })
    }

    fn count(&mut self, field: &str, expected: usize) {
        let actual: usize = self.number(field);
        assert_eq!(actual, expected, "{}: {field}", self.label);
    }

    fn finite(&mut self, field: &str) -> f64 {
        let value: f64 = self.number(field);
        assert!(
            value.is_finite(),
            "{}: non-finite {field} at token {}",
            self.label,
            self.index - 1
        );
        value
    }
}

struct Output {
    tape_nodes: usize,
    logits: Vec<f64>,
    targets: Vec<i32>,
    mean_loss: f64,
    gradients: Vec<f64>,
    pairs: PairLists,
}

fn parse(bytes: &[u8], label: &str, backend: &str, case: &Case, batch: &Batch) -> Output {
    assert!(bytes.is_ascii(), "{label}: expected ASCII stdout");
    let mut tokens = Tokens {
        rest: std::str::from_utf8(bytes).unwrap().split_ascii_whitespace(),
        label,
        index: 0,
    };
    assert_eq!(tokens.next("backend"), backend, "{label}: backend tag");
    let tape_nodes = tokens.number("tape_nodes");
    assert!(tape_nodes > 0, "{label}: empty reverse tape");
    tokens.count("stages", case.stages);
    let n_rows = ROWS.iter().sum::<usize>();
    let n_logits = n_rows * CONFIG.vocab;
    tokens.count("n_logits", n_logits);
    let logits = (0..n_logits).map(|_| tokens.finite("logit")).collect();
    tokens.count("n_targets", n_rows);
    let targets = (0..n_rows)
        .map(|_| {
            let value: i32 = tokens.number("target");
            assert!(
                (-1..CONFIG.vocab as i32).contains(&value),
                "{label}: invalid target {value}"
            );
            value
        })
        .collect();
    let mean_loss = tokens.finite("mean_loss");
    tokens.count("n_gradients", case.scalars);
    let gradients = (0..case.scalars)
        .map(|_| tokens.finite("gradient"))
        .collect();
    tokens.count("n_pair_samples", ROWS.len());
    let pairs = std::array::from_fn(|sample| {
        // Each sample is already flattened by stage, non-padding token, head,
        // round, slot. Dense stages do not emit any lists; empty slot lists do.
        let n_lists = if case.arm == "C0" {
            CONFIG.selected.len()
                * batch[sample].iter().flatten().count()
                * CONFIG.heads
                * CONFIG.rounds
                * CONFIG.slots
        } else {
            0
        };
        tokens.count("n_lists", n_lists);
        (0..n_lists)
            .map(|list| {
                let len: usize = tokens.number("pair list length");
                assert!(
                    len <= CONFIG.pair_cap,
                    "{label}: sample {sample} list {list} exceeds pair cap"
                );
                (0..len)
                    .map(|_| {
                        let left: usize = tokens.number("pair left row");
                        let right: usize = tokens.number("pair right row");
                        assert!(
                            left < ROWS[sample] && right < ROWS[sample],
                            "{label}: invalid pair [{left}, {right}] in sample {sample} list {list}"
                        );
                        [left, right]
                    })
                    .collect()
            })
            .collect()
    });
    assert!(
        tokens.rest.next().is_none(),
        "{label}: trailing stdout tokens"
    );
    Output {
        tape_nodes,
        logits,
        targets,
        mean_loss,
        gradients,
        pairs,
    }
}

fn verify(
    label: &str,
    input: &Input,
    archive: &Evaluation,
    actual: &Output,
    forward_tol: Tolerance,
    grad_tol: Tolerance,
) {
    let mut max_logit = 0.0_f64;
    let mut row_offset = 0;
    for (sample, n_rows) in ROWS.into_iter().enumerate() {
        assert_eq!(
            archive.logits[sample].len(),
            n_rows,
            "{label}: archive logit rows"
        );
        assert_eq!(
            archive.targets[sample].len(),
            n_rows,
            "{label}: archive target rows"
        );
        for row in 0..n_rows {
            assert_eq!(
                archive.logits[sample][row].len(),
                CONFIG.vocab,
                "{label}: archive vocab"
            );
            let index = row_offset + row;
            for (token, &expected) in archive.logits[sample][row].iter().enumerate() {
                max_logit = max_logit.max(forward_tol.check(
                    format_args!("{label}: logits[{sample}][{row}][{token}]"),
                    actual.logits[index * CONFIG.vocab + token],
                    expected,
                ));
            }
            assert_eq!(
                actual.targets[index],
                archive.targets[sample][row].unwrap_or(-1),
                "{label}: target[{sample}][{row}]"
            );
        }
        row_offset += n_rows;
        assert_eq!(
            actual.pairs[sample].len(),
            archive.pairs[sample].len(),
            "{label}: sample {sample} pair list count"
        );
        for (list, (got, want)) in actual.pairs[sample]
            .iter()
            .zip(&archive.pairs[sample])
            .enumerate()
        {
            assert_eq!(got, want, "{label}: sample {sample} pair list {list}");
        }
    }
    let loss_error = forward_tol.check(
        format_args!("{label}: mean loss"),
        actual.mean_loss,
        archive.mean_loss,
    );

    assert_eq!(
        archive.gradients.len(),
        input.leaves.len(),
        "{label}: archive gradient tensor count"
    );
    let mut max_grad = 0.0_f64;
    let mut offset = 0;
    for (name, leaf) in &input.leaves {
        let want = archive
            .gradients
            .get(name)
            .unwrap_or_else(|| panic!("{label}: archive missing gradient {name}"));
        assert_eq!(
            want.len(),
            leaf.values.len(),
            "{label}: archive gradient length for {name}"
        );
        for (i, &expected) in want.iter().enumerate() {
            max_grad = max_grad.max(grad_tol.check(
                format_args!("{label}: gradient {name}[{i}]"),
                actual.gradients[offset + i],
                expected,
            ));
        }
        offset += want.len();
    }
    assert_eq!(
        offset,
        actual.gradients.len(),
        "{label}: checked gradient scalar count"
    );
    eprintln!(
        "{label}: tape_nodes={}, checked logits={}, targets={}, pair_lists={:?}, gradients={} across {} tensors; max_abs_error logits={max_logit:.9e} loss={loss_error:.9e} gradients={max_grad:.9e}",
        actual.tape_nodes,
        actual.logits.len(),
        actual.targets.len(),
        actual.pairs.each_ref().map(Vec::len),
        offset,
        input.leaves.len(),
    );
}

fn selected_backend() -> (PathBuf, String, bool, Tolerance, Tolerance) {
    let path =
        PathBuf::from(env::var_os("CRA_DECODER_EXECUTABLE").expect("set CRA_DECODER_EXECUTABLE"));
    assert!(
        !path.as_os_str().is_empty(),
        "CRA_DECODER_EXECUTABLE is empty"
    );
    let executable = std::path::absolute(path).expect("resolve CRA_DECODER_EXECUTABLE");
    assert!(
        executable.is_file(),
        "CRA_DECODER_EXECUTABLE is not a file: {}",
        executable.display()
    );
    let backend = env::var("CRA_DECODER_BACKEND").expect("set CRA_DECODER_BACKEND");
    let (fp64, forward_tol, grad_tol) = match backend.as_str() {
        "host-f64" | "cuda-sm80-f64" => (true, FP64, FP64),
        "host-f32" | "cuda-sm80-f32" => (false, FP32_FORWARD, FP32_GRADIENT),
        _ => panic!(
            "invalid CRA_DECODER_BACKEND {backend:?}: expected host-f32, host-f64, cuda-sm80-f32 or cuda-sm80-f64"
        ),
    };
    (executable, backend, fp64, forward_tol, grad_tol)
}

#[test]
#[ignore = "requires the local CRA_DECODER_EXECUTABLE and exact CRA_DECODER_BACKEND tag"]
fn cuda_decoder_matches_archived_torch() {
    let (executable, backend, fp64, forward_tol, grad_tol) = selected_backend();
    for case in &CASES {
        let label = format!("{}/{backend}", case.arm);
        let input: Input = serde_json::from_str(case.input_json)
            .unwrap_or_else(|err| panic!("{label}: invalid input archive: {err}"));
        let archive: Archive = serde_json::from_str(case.torch_json)
            .unwrap_or_else(|err| panic!("{label}: invalid PyTorch archive: {err}"));
        assert_eq!(archive.device, "cpu", "{label}: PyTorch archive device");
        assert_eq!(input.arm, case.arm, "{label}: input arm");
        assert_eq!(input.config, CONFIG, "{label}: input config");
        assert_eq!(
            input.leaves.len(),
            case.tensors,
            "{label}: input tensor count"
        );
        assert_eq!(
            input.leaves.values().map(|l| l.values.len()).sum::<usize>(),
            case.scalars,
            "{label}: input scalar count"
        );
        let expected = if fp64 { &archive.fp64 } else { &archive.fp32 };
        let request = encode(case, &input, &input.batch);
        let output = run(&executable, &label, &request);
        let actual = parse(&output, &label, &backend, case, &input.batch);
        verify(&label, &input, expected, &actual, forward_tol, grad_tol);

        // Row 4 predicts row 5; changing the later row 7 in the same segment
        // must not influence row 4. Row 5's target and other traces can change.
        let mut batch = input.batch.clone();
        let (watch, next, later) = (4, 5, 7);
        let watched = batch[0][watch].unwrap();
        let next_row = batch[0][next].unwrap();
        let changed = batch[0][later].as_mut().unwrap();
        assert_eq!(watched.segment, next_row.segment);
        assert_eq!(watched.segment, changed.segment);
        assert_eq!(expected.targets[0][watch], Some(next_row.token as i32));
        changed.token = (changed.token + 1) % CONFIG.vocab;
        let isolation = format!("{label} causal isolation");
        let request = encode(case, &input, &batch);
        let output = run(&executable, &isolation, &request);
        let perturbed = parse(&output, &isolation, &backend, case, &batch);
        let mut max_error = 0.0_f64;
        for token in 0..CONFIG.vocab {
            let i = watch * CONFIG.vocab + token;
            max_error = max_error.max(forward_tol.check(
                format_args!("{isolation}: logits[0][{watch}][{token}]"),
                perturbed.logits[i],
                actual.logits[i],
            ));
        }
        eprintln!("{isolation}: max_abs_error logits[0][{watch}]={max_error:.9e}");
    }
}
