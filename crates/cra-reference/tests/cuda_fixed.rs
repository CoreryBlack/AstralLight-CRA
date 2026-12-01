#![forbid(unsafe_code)]

use std::collections::BTreeMap;
use std::env;
use std::fmt::{self, Write as FmtWrite};
use std::io::Write as IoWrite;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};

use serde::Deserialize;

#[path = "cuda_fixed/precision_paths.rs"]
mod precision_paths;

const D: usize = 4;
const EXPECTED_TOTAL_GRADIENTS: usize = 1_186;
const MAX_TAPE_NODES: usize = 1 << 18;
const ISOLATION_LABEL: &str = "causal-gradient-isolation";
const ISOLATION_CASE: (usize, usize) = (0, 3);
const MAX_STDOUT_BYTES: usize = 2 * 1024 * 1024;
const MAX_BF16_CASTS: usize = MAX_TAPE_NODES;
const HEAD_LEAF_ORDER: &[&str] = &[
    "query",
    "key",
    "value",
    "state_query",
    "init",
    "slot_ids",
    "write_gate",
    "write_bias",
    "delta",
    "pool_input",
    "pool_state",
];
const PAIR_LEAF_ORDER: &[&str] = &[
    "left",
    "right",
    "pair_query",
    "pair_value",
    "pair_gate",
    "pair_bias",
];

#[derive(Deserialize)]
struct Archive {
    input: Case,
    pytorch: Oracle,
}

#[derive(Clone, Deserialize, serde::Serialize)]
struct Case {
    spec: Spec,
    segments: Vec<Vec<Option<u32>>>,
    leaves: BTreeMap<String, Leaf>,
    cotangent: Vec<f64>,
}

#[derive(Clone, Deserialize, serde::Serialize)]
struct Spec {
    heads: usize,
    rounds: usize,
    rope_base: Option<f64>,
    pair_enabled: bool,
    shortlist: usize,
    pair_cap: usize,
}

#[derive(Clone, Deserialize, serde::Serialize)]
struct Leaf {
    shape: Vec<usize>,
    values: Vec<f64>,
}

#[derive(Deserialize)]
struct Oracle {
    fp32: Evaluation,
    fp64: Evaluation,
}

#[derive(Deserialize)]
struct Evaluation {
    increment: Vec<f64>,
    continuous: Vec<f64>,
    pairs: Vec<Vec<[usize; 2]>>,
    gradients: BTreeMap<String, Vec<f64>>,
}

struct RunnerOutput {
    backend: String,
    tape_nodes: usize,
    projection_count: usize,
    increments: Vec<f64>,
    continuous: Vec<f64>,
    pairs: Vec<Vec<[usize; 2]>>,
    gradients: Vec<f64>,
    bf16_cast_count: usize,
}

#[derive(Clone, Copy)]
enum Precision {
    Fp32,
    Fp64,
    Bf16,
}

struct Tokens<'a> {
    inner: std::str::SplitWhitespace<'a>,
    position: usize,
}

const FIXTURES: [(&str, &str); 3] = [
    (
        "dual-read-rope",
        include_str!(
            "../../../experiments/verification/backward/cra-fixed-torch-v1/dual-read-rope.json"
        ),
    ),
    (
        "single-read",
        include_str!(
            "../../../experiments/verification/backward/cra-fixed-torch-v1/single-read.json"
        ),
    ),
    (
        ISOLATION_LABEL,
        include_str!(
            "../../../experiments/verification/backward/cra-fixed-torch-v1/causal-gradient-isolation.json"
        ),
    ),
];

#[test]
#[ignore = "requires CRA_FIXED_EXECUTABLE and CRA_FIXED_BACKEND for the local Exec-L1 runner"]
fn cuda_fixed_exec_l1_fixture_verification() {
    let executable = env::var_os("CRA_FIXED_EXECUTABLE")
        .expect("set CRA_FIXED_EXECUTABLE to the absolute path of the local CRA executable");
    let executable = PathBuf::from(executable);
    assert!(
        executable.is_absolute(),
        "CRA_FIXED_EXECUTABLE must be an absolute path"
    );
    assert!(
        executable.is_file(),
        "CRA_FIXED_EXECUTABLE is not a file: {}",
        executable.display()
    );

    let required_backend = env::var("CRA_FIXED_BACKEND")
        .expect("set CRA_FIXED_BACKEND to an exact host/cuda precision backend tag");
    let precision = match required_backend.as_str() {
        "host-f32" | "cuda-sm80-f32" => Precision::Fp32,
        "host-f64" | "cuda-sm80-f64" => Precision::Fp64,
        "host-bf16" | "cuda-sm80-bf16" => Precision::Bf16,
        _ => panic!(
            "CRA_FIXED_BACKEND must be one of host-f32, cuda-sm80-f32, host-f64, cuda-sm80-f64, host-bf16, cuda-sm80-bf16"
        ),
    };

    let mut total_gradients = 0usize;
    for (label, fixture) in FIXTURES {
        let archive: Archive = serde_json::from_str(fixture)
            .unwrap_or_else(|error| panic!("{label}: invalid archived fixture: {error}"));
        let case = archive.input;
        let expected = match precision {
            Precision::Fp64 => archive.pytorch.fp64,
            Precision::Fp32 | Precision::Bf16 => archive.pytorch.fp32,
        };
        verify_case(
            label,
            &executable,
            &required_backend,
            precision,
            &case,
            &expected,
        );
        total_gradients += expected.gradients.values().map(Vec::len).sum::<usize>();
    }
    assert_eq!(
        total_gradients, EXPECTED_TOTAL_GRADIENTS,
        "the archived fixture set must cover 1,186 gradient scalars"
    );
}

fn verify_case(
    label: &str,
    executable: &Path,
    required_backend: &str,
    precision: Precision,
    case: &Case,
    expected: &Evaluation,
) {
    let actual = run_case(
        label,
        executable,
        required_backend,
        precision,
        case,
        expected,
    );
    let pair_changes = actual
        .pairs
        .iter()
        .zip(&expected.pairs)
        .enumerate()
        .filter(|(_, (a, b))| a != b)
        .collect::<Vec<_>>();
    if let Some(&(index, (observed, archived))) = pair_changes.first() {
        let reads_per_row = case.spec.heads * case.spec.rounds * 3;
        let (sample, row) = case
            .segments
            .iter()
            .enumerate()
            .flat_map(|(sample, rows)| {
                rows.iter()
                    .enumerate()
                    .filter_map(move |(row, segment)| segment.map(|_| (sample, row)))
            })
            .nth(index / reads_per_row)
            .expect("pair list belongs to a valid row");
        eprintln!(
            "{label}: {} of {} pair lists differ; first list={index} sample={sample} packed_row={row} observed={observed:?} archived={archived:?}",
            pair_changes.len(),
            actual.pairs.len()
        );
    }
    let (forward_absolute, forward_relative, gradient_absolute, gradient_relative) = match precision
    {
        Precision::Fp32 => (2e-6, 1e-5, 8e-7, 2e-5),
        Precision::Fp64 => (1e-12, 1e-10, 1e-12, 1e-10),
        Precision::Bf16 => (4e-3, 2e-2, 5e-3, 3e-2),
    };
    let increment_error = assert_close(
        label,
        "increment",
        &actual.increments,
        &expected.increment,
        forward_absolute,
        forward_relative,
    );
    let trace_error = assert_close(
        label,
        "continuous trace",
        &actual.continuous,
        &expected.continuous,
        forward_absolute,
        forward_relative,
    );
    assert_eq!(actual.pairs, expected.pairs, "{label}: exact pair lists");

    let order = leaf_order(case);
    assert_eq!(
        expected.gradients.len(),
        case.leaves.len(),
        "{label}: archived gradient tensor names"
    );
    let mut expected_gradients = Vec::new();
    for name in &order {
        let leaf = &case.leaves[name];
        let gradient = expected
            .gradients
            .get(name)
            .unwrap_or_else(|| panic!("{label}: missing archived gradient {name}"));
        assert_eq!(
            leaf.values.len(),
            gradient.len(),
            "{label}/{name}: archived gradient length"
        );
        expected_gradients.extend_from_slice(gradient);
    }
    let gradient_error = assert_close(
        label,
        "gradient",
        &actual.gradients,
        &expected_gradients,
        gradient_absolute,
        gradient_relative,
    );
    let mut changed = case.clone();
    let mut isolated = 0;
    let mut offset = 0;
    for (sample, segments) in case.segments.iter().enumerate() {
        let name = format!("input.{sample}");
        let activations = &mut changed.leaves.get_mut(&name).unwrap().values;
        for (row, segment) in segments.iter().enumerate() {
            let (target_sample, target_row) = ISOLATION_CASE;
            let index = offset + row * D;
            if label == ISOLATION_LABEL && (sample, row) != ISOLATION_CASE {
                assert!(case.cotangent[index..index + D].iter().all(|&x| x == 0.0));
            }
            let inaccessible = segment.is_none()
                || (label == ISOLATION_LABEL
                    && (sample != target_sample
                        || row > target_row
                        || *segment != case.segments[target_sample][target_row]));
            if inaccessible {
                assert!(
                    actual.gradients[index..index + D].iter().all(|&x| x == 0.0),
                    "{label}/{name}/{row}: nonzero inaccessible gradient"
                );
                for (i, x) in activations[row * D..(row + 1) * D].iter_mut().enumerate() {
                    *x = -3.0 * *x + (i + 1) as f64;
                }
                isolated += 1;
            }
        }
        offset += segments.len() * D;
    }
    if label == ISOLATION_LABEL {
        assert_eq!(isolated, 9);
        let (_, row) = ISOLATION_CASE;
        assert!(
            case.cotangent[row * D..(row + 1) * D]
                .iter()
                .any(|&x| x != 0.0)
        );
        let perturbed = run_case(
            label,
            executable,
            required_backend,
            precision,
            &changed,
            expected,
        );
        assert_eq!(
            &actual.increments[row * D..(row + 1) * D],
            &perturbed.increments[row * D..(row + 1) * D],
            "target increment crossed causal boundary"
        );
        assert_eq!(
            actual.gradients, perturbed.gradients,
            "VJP crossed causal boundary"
        );
        // The target is preceded by unrelated rows; trace offsets use the archive layout,
        // not the perturbed rows' continuous values.
        let (mut list, mut trace) = (0, 0);
        for (i, segment) in case.segments[0][..=row].iter().enumerate() {
            if segment.is_none() {
                continue;
            }
            let prefix = case.segments[0][..=i]
                .iter()
                .filter(|s| *s == segment)
                .count();
            let (first_list, first_trace) = (list, trace);
            for _ in 0..case.spec.heads {
                for _ in 0..case.spec.rounds * 3 {
                    trace += prefix + expected.pairs[list].len() + 1 + 2 + 3;
                    list += 1;
                }
                trace += 3 + 2;
            }
            if i == row {
                assert_eq!(
                    actual.pairs[first_list..list],
                    perturbed.pairs[first_list..list]
                );
                assert_eq!(
                    actual.continuous[first_trace..trace],
                    perturbed.continuous[first_trace..trace]
                );
            }
        }
        eprintln!(
            "{label}: perturbed {isolated} blocked rows; exact target increment, read/write trace, pair lists and full VJP"
        );
    }

    eprintln!(
        "{label}: backend={}, tape_nodes={}, projections={}, bf16_cast_count={}, increments={}, trace={}, pair_lists={}, gradients={}, exact_zero_rows={isolated}; max_abs_error increment={increment_error:.9e} trace={trace_error:.9e} gradient={gradient_error:.9e}",
        actual.backend,
        actual.tape_nodes,
        actual.projection_count,
        actual.bf16_cast_count,
        actual.increments.len(),
        actual.continuous.len(),
        actual.pairs.len(),
        actual.gradients.len()
    );
}

fn run_case(
    label: &str,
    executable: &Path,
    required_backend: &str,
    precision: Precision,
    case: &Case,
    expected: &Evaluation,
) -> RunnerOutput {
    let actual = invoke_runner(label, executable, required_backend, case, expected, None);
    match precision {
        Precision::Bf16 => assert!(actual.bf16_cast_count > 0, "{label}: no BF16 operand casts"),
        Precision::Fp32 | Precision::Fp64 => assert_eq!(actual.bf16_cast_count, 0),
    }
    actual
}

fn encode_replay(request: &mut String, pair_lists: &[Vec<[usize; 2]>]) {
    push_token(request, "replay");
    push_token(request, pair_lists.len());
    for list in pair_lists {
        push_token(request, list.len());
        for [left, right] in list {
            push_token(request, left);
            push_token(request, right);
        }
    }
}

fn invoke_runner(
    label: &str,
    executable: &Path,
    required_backend: &str,
    case: &Case,
    expected: &Evaluation,
    replay: Option<&[Vec<[usize; 2]>]>,
) -> RunnerOutput {
    let mut request = encode_request(case);
    if let Some(pair_lists) = replay {
        encode_replay(&mut request, pair_lists);
    }
    let mut child = Command::new(executable)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap_or_else(|error| panic!("{label}: failed to start runner: {error}"));
    let write_result = child.stdin.take().unwrap().write_all(request.as_bytes());
    let output = child
        .wait_with_output()
        .unwrap_or_else(|error| panic!("{label}: failed waiting for runner: {error}"));
    assert!(
        output.status.success(),
        "{label}: runner exited with {}; stderr: {}",
        output.status,
        String::from_utf8_lossy(&output.stderr)
    );
    if !output.stderr.is_empty() {
        eprintln!(
            "{label}: runner stderr:\n{}",
            String::from_utf8_lossy(&output.stderr)
        );
    }
    write_result.unwrap_or_else(|e| panic!("{label}: failed to send fixture: {e}"));
    assert!(
        output.stdout.len() <= MAX_STDOUT_BYTES && output.stdout.is_ascii(),
        "{label}: invalid runner stdout"
    );
    let actual = parse_output(
        label,
        std::str::from_utf8(&output.stdout).unwrap(),
        case,
        expected,
    );
    assert_eq!(
        actual.backend, required_backend,
        "{label}: runner backend mismatch"
    );
    assert!(actual.tape_nodes > 0, "{label}: empty reverse tape");
    actual
}

fn encode_request(case: &Case) -> String {
    assert_eq!(
        case.segments.len(),
        2,
        "the fixed ABI has exactly two samples"
    );
    assert_eq!(case.spec.heads, 2, "the fixed ABI has exactly two heads");

    let n0 = case.segments[0].len();
    let n1 = case.segments[1].len();
    let mut request = String::new();
    push_token(&mut request, n0);
    push_token(&mut request, n1);
    push_token(&mut request, case.spec.rounds);
    push_float(&mut request, case.spec.rope_base.unwrap_or(0.0));
    push_token(&mut request, usize::from(case.spec.pair_enabled));
    push_token(&mut request, case.spec.shortlist);
    push_token(&mut request, case.spec.pair_cap);

    for segment in case.segments.iter().flatten() {
        match segment {
            Some(segment) => push_token(&mut request, *segment),
            None => push_token(&mut request, -1),
        }
    }
    assert_eq!(case.cotangent.len(), (n0 + n1) * D);
    for &value in &case.cotangent {
        push_float(&mut request, value);
    }

    for name in leaf_order(case) {
        let leaf = &case.leaves[&name];
        assert_eq!(
            leaf.shape.iter().product::<usize>(),
            leaf.values.len(),
            "{name}: leaf shape does not match value count"
        );
        for &value in &leaf.values {
            push_float(&mut request, value);
        }
    }
    request
}

fn leaf_order(case: &Case) -> Vec<String> {
    let mut order = vec!["input.0".to_owned(), "input.1".to_owned()];
    for head in 0..case.spec.heads {
        order.extend(HEAD_LEAF_ORDER.iter().map(|name| format!("h{head}.{name}")));
        if case.spec.pair_enabled {
            order.extend(PAIR_LEAF_ORDER.iter().map(|name| format!("h{head}.{name}")));
        }
    }
    order.push("output".to_owned());
    assert_eq!(
        order.len(),
        case.leaves.len(),
        "fixture contains missing or unexpected leaves"
    );
    for name in &order {
        assert!(case.leaves.contains_key(name), "fixture is missing {name}");
    }
    order
}

fn push_token<T: fmt::Display>(request: &mut String, value: T) {
    write!(request, "{value} ").expect("writing into a String cannot fail");
}

fn push_float(request: &mut String, value: f64) {
    assert!(
        value.is_finite(),
        "fixture contains a non-finite input value"
    );
    write!(request, "{value:.17e} ").expect("writing into a String cannot fail");
}

fn parse_output(label: &str, stdout: &str, case: &Case, expected: &Evaluation) -> RunnerOutput {
    let mut tokens = Tokens {
        inner: stdout.split_whitespace(),
        position: 0,
    };
    let backend = tokens.next(label, "backend tag").to_owned();
    let tape_nodes = tokens.count(label, "tape_nodes", MAX_TAPE_NODES);
    let expected_projection_count = case
        .segments
        .iter()
        .flatten()
        .filter(|segment| segment.is_some())
        .count()
        .checked_mul(case.spec.heads)
        .expect("projection count overflow");
    let projection_count = tokens.count(label, "projection_count", expected_projection_count);
    assert_eq!(
        projection_count, expected_projection_count,
        "{label}: projection_count"
    );

    let increments = tokens.counted_floats(label, "n_increments", expected.increment.len());
    let continuous = tokens.counted_floats(label, "n_continuous", expected.continuous.len());
    let pair_list_count = tokens.count(label, "n_pair_lists", expected.pairs.len());
    assert_eq!(
        pair_list_count,
        expected.pairs.len(),
        "{label}: n_pair_lists"
    );
    let max_rows = case.segments.iter().map(Vec::len).max().unwrap_or(0);
    let mut pairs = Vec::with_capacity(pair_list_count);
    for _ in 0..pair_list_count {
        let pair_count = tokens.count(label, "pair list length", case.spec.pair_cap);
        let mut list = Vec::with_capacity(pair_count);
        for _ in 0..pair_count {
            let left = tokens.count(label, "pair row index", max_rows.saturating_sub(1));
            let right = tokens.count(label, "pair row index", max_rows.saturating_sub(1));
            list.push([left, right]);
        }
        pairs.push(list);
    }

    let expected_gradient_count = leaf_order(case)
        .iter()
        .map(|name| case.leaves[name].values.len())
        .sum();
    let gradients = tokens.counted_floats(label, "n_gradients", expected_gradient_count);
    let bf16_cast_count = tokens.count(label, "BF16 operand cast count", MAX_BF16_CASTS);
    tokens.finish(label);
    RunnerOutput {
        backend,
        tape_nodes,
        projection_count,
        increments,
        continuous,
        pairs,
        gradients,
        bf16_cast_count,
    }
}

impl<'a> Tokens<'a> {
    fn next(&mut self, label: &str, what: &str) -> &'a str {
        let token = self
            .inner
            .next()
            .unwrap_or_else(|| panic!("{label}: missing {what} at output token {}", self.position));
        self.position += 1;
        token
    }

    fn count(&mut self, label: &str, what: &str, maximum: usize) -> usize {
        let token = self.next(label, what);
        let value = token.parse::<usize>().unwrap_or_else(|error| {
            panic!(
                "{label}: invalid {what} token {token:?} at output token {}: {error}",
                self.position - 1
            )
        });
        assert!(
            value <= maximum,
            "{label}: {what} {value} exceeds bound {maximum}"
        );
        value
    }

    fn counted_floats(&mut self, label: &str, count_name: &str, expected: usize) -> Vec<f64> {
        let count = self.count(label, count_name, expected);
        assert_eq!(count, expected, "{label}: {count_name}");
        (0..count)
            .map(|index| {
                let token = self.next(label, "float value");
                let value = token.parse::<f64>().unwrap_or_else(|error| {
                    panic!(
                        "{label}: invalid float at output token {}: {token:?}: {error}",
                        self.position - 1
                    )
                });
                assert!(
                    value.is_finite(),
                    "{label}: non-finite value in {count_name} at index {index}"
                );
                value
            })
            .collect()
    }

    fn finish(&mut self, label: &str) {
        assert!(
            self.inner.next().is_none(),
            "{label}: unexpected trailing output token at position {}",
            self.position
        );
    }
}

fn assert_close(
    label: &str,
    section: &str,
    actual: &[f64],
    expected: &[f64],
    absolute_tolerance: f64,
    relative_tolerance: f64,
) -> f64 {
    assert_eq!(
        actual.len(),
        expected.len(),
        "{label}/{section}: section length"
    );
    let mut max_error: f64 = 0.0;
    for (index, (&actual, &expected)) in actual.iter().zip(expected).enumerate() {
        let difference = (actual - expected).abs();
        let tolerance = absolute_tolerance + relative_tolerance * actual.abs().max(expected.abs());
        assert!(
            actual.is_finite() && expected.is_finite() && difference <= tolerance,
            "{label}/{section}[{index}]: actual={actual:.16e}, expected={expected:.16e}, error={difference:.3e}, tolerance={tolerance:.3e}"
        );
        max_error = max_error.max(difference);
    }
    max_error
}
