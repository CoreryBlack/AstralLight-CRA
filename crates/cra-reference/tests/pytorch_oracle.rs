#![forbid(unsafe_code)]

use std::collections::BTreeMap;
use std::env;
use std::fs::{self, OpenOptions};
use std::io::Write;
use std::path::PathBuf;
use std::process::{Command, Stdio};

use cra_reference::{
    FixedConfig, FixedLayer, HeadWeights, Matrix, PairWeights, PoolWeights, Token, WriteWeights,
};
use serde::{Deserialize, Serialize};

const D: usize = 4;
const K: usize = 4;
const V: usize = 2;
const H: usize = 3;
const J: usize = 3;
const POOL: usize = 2;
const SLOTS: usize = 3;
const HEADS: usize = 2;

#[derive(Deserialize, Serialize)]
struct Case {
    spec: Spec,
    segments: Vec<Vec<Option<u32>>>,
    leaves: BTreeMap<String, Leaf>,
    cotangent: Vec<f64>,
}

#[derive(Deserialize, Serialize)]
struct Spec {
    heads: usize,
    rounds: usize,
    rope_base: Option<f64>,
    pair_enabled: bool,
    shortlist: usize,
    pair_cap: usize,
}

#[derive(Deserialize, Serialize)]
struct Leaf {
    shape: Vec<usize>,
    values: Vec<f64>,
}

type PairTrace = Vec<Vec<[usize; 2]>>;

#[derive(Serialize)]
struct Forward {
    increment: Vec<f64>,
    continuous: Vec<f64>,
    pairs: PairTrace,
    objective: f64,
}

#[derive(Deserialize, Serialize)]
struct Oracle {
    torch_version: String,
    python_version: String,
    device: String,
    fp64: Evaluation,
    fp32: Evaluation,
}

#[derive(Deserialize, Serialize)]
struct Evaluation {
    increment: Vec<f64>,
    continuous: Vec<f64>,
    pairs: PairTrace,
    loss: f64,
    gradients: BTreeMap<String, Vec<f64>>,
}

#[test]
fn analytic_fp64_vjp_matches_archived_pytorch_and_causal_zeros() {
    #[derive(Deserialize)]
    struct Archive {
        input: Case,
        pytorch: Oracle,
        rust_fp64_finite_difference_vjp: BTreeMap<String, Vec<f64>>,
    }
    let fixtures = [
        (
            "dual-read-rope",
            include_str!(
                "../../../experiments/verification/backward/cra-fixed-torch-v1/dual-read-rope.json"
            ),
            440,
        ),
        (
            "single-read",
            include_str!(
                "../../../experiments/verification/backward/cra-fixed-torch-v1/single-read.json"
            ),
            306,
        ),
        (
            "causal-gradient-isolation",
            include_str!(
                "../../../experiments/verification/backward/cra-fixed-torch-v1/causal-gradient-isolation.json"
            ),
            440,
        ),
    ];
    for (label, fixture, count) in fixtures {
        let archive: Archive = serde_json::from_str(fixture).unwrap();
        let case = archive.input;
        let samples = case.samples();
        let samples: Vec<_> = samples.iter().map(Vec::as_slice).collect();
        let mut rows = case.cotangent.chunks_exact(D);
        let seeds = samples
            .iter()
            .map(|sample| {
                rows.by_ref()
                    .take(sample.len())
                    .map(<[f64]>::to_vec)
                    .collect::<Vec<_>>()
            })
            .collect::<Vec<_>>();
        assert_eq!(rows.len(), 0);
        let seeds = seeds.iter().map(Vec::as_slice).collect::<Vec<_>>();
        let layer = case.layer();
        assert_eq!(
            case.forward().pairs,
            archive.pytorch.fp64.pairs,
            "{label}: branch selection"
        );
        let gradients = layer.vjp(&samples, &seeds).unwrap();
        let mut actual = gradients.parameters;
        let mut exact_zero_rows = 0;
        for (index, rows) in gradients.inputs.into_iter().enumerate() {
            for (row, grad) in rows.iter().enumerate() {
                let unreachable = case.segments[index][row].is_none()
                    || (label == "causal-gradient-isolation"
                        && (index != 0
                            || row > 3
                            || case.segments[index][row] != case.segments[0][3]));
                if unreachable {
                    assert!(
                        grad.iter().all(|&x| x == 0.0),
                        "{label}: {index}/{row}: {grad:?}"
                    );
                    exact_zero_rows += 1;
                }
            }
            assert!(
                actual
                    .insert(
                        format!("input.{index}"),
                        rows.into_iter().flatten().collect()
                    )
                    .is_none()
            );
        }
        if label == "causal-gradient-isolation" {
            assert_eq!(exact_zero_rows, 9);
        }
        let reference = &archive.pytorch.fp64.gradients;
        assert_eq!(actual.len(), case.leaves.len());
        assert_eq!(actual.len(), reference.len());
        assert_eq!(actual.values().map(Vec::len).sum::<usize>(), count);
        let (mut exact, mut finite_diff) = (0.0_f64, 0.0_f64);
        for (name, values) in &actual {
            let expected = &reference[name];
            let fd = &archive.rust_fp64_finite_difference_vjp[name];
            assert_eq!(values.len(), expected.len());
            assert_eq!(values.len(), fd.len());
            for (i, ((&value, &expected), &fd)) in values.iter().zip(expected).zip(fd).enumerate() {
                let err = (value - expected).abs();
                assert!(
                    err <= 1e-12 + 1e-10 * expected.abs(),
                    "{label}/{name}/{i}: {value} != {expected}"
                );
                assert!(
                    (value - fd).abs() <= 3e-9,
                    "{label}/{name}/{i}: centered difference disagrees"
                );
                exact = exact.max(err);
                finite_diff = finite_diff.max((value - fd).abs());
            }
        }
        assert!(layer.vjp(&samples, &[]).is_err());
        let not_finite = [
            vec![vec![f64::NAN; D]; samples[0].len()],
            vec![vec![0.0; D]; samples[1].len()],
        ];
        assert!(
            layer
                .vjp(&samples, &[&not_finite[0], &not_finite[1]])
                .is_err()
        );
        println!(
            "{label}: {count} scalars across {} tensors; {exact_zero_rows} exact-zero inaccessible rows; max |Rust - PyTorch| = {exact:.9e}; max |Rust - finite difference| = {finite_diff:.9e}",
            actual.len()
        );
    }
}

impl Case {
    fn fixture(pair_enabled: bool, rope_base: Option<f64>) -> Self {
        let segments = vec![
            vec![Some(1), None, Some(3), Some(1), Some(1), Some(1)],
            vec![Some(1), Some(1), None, Some(2), Some(1)],
        ];
        let spec = Spec {
            heads: HEADS,
            rounds: 2,
            rope_base,
            pair_enabled,
            shortlist: 3,
            pair_cap: 4,
        };
        let mut rng = 0x4264_3a17_ea45_62b1u64;
        let mut sample = || {
            rng = rng
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((rng >> 40) as f64 / (1u64 << 24) as f64 - 0.5) * 1.3
        };
        let mut leaves = BTreeMap::new();
        let mut add = |name: String, shape: &[usize]| {
            let values = (0..shape.iter().product()).map(|_| sample()).collect();
            assert!(
                leaves
                    .insert(
                        name,
                        Leaf {
                            shape: shape.to_vec(),
                            values
                        }
                    )
                    .is_none()
            );
        };
        for (index, rows) in segments.iter().enumerate() {
            add(format!("input.{index}"), &[rows.len(), D]);
        }
        for head in 0..HEADS {
            for (name, shape) in [
                ("query", &[K, D][..]),
                ("key", &[K, D]),
                ("value", &[V, D]),
                ("state_query", &[K, H]),
                ("init", &[H, D]),
                ("slot_ids", &[SLOTS, H]),
                ("write_gate", &[H, D + H + V]),
                ("write_bias", &[H]),
                ("delta", &[H, V]),
                ("pool_input", &[POOL, D]),
                ("pool_state", &[POOL, H]),
            ] {
                add(format!("h{head}.{name}"), shape);
            }
            if pair_enabled {
                for (name, shape) in [
                    ("left", &[J, K][..]),
                    ("right", &[J, K]),
                    ("pair_query", &[J, D + H]),
                    ("pair_value", &[V, 2 * V + J]),
                    ("pair_gate", &[1, D + H]),
                    ("pair_bias", &[1]),
                ] {
                    add(format!("h{head}.{name}"), shape);
                }
            }
        }
        add("output".into(), &[D, HEADS * V]);
        let cotangent = (0..segments.iter().map(|sample| sample.len() * D).sum())
            .map(|_| sample())
            .collect();
        Self {
            spec,
            segments,
            leaves,
            cotangent,
        }
    }

    fn make_matrix(leaf: &Leaf) -> Matrix {
        Matrix::new(leaf.shape[0], leaf.shape[1], leaf.values.clone()).unwrap()
    }

    fn layer(&self) -> FixedLayer {
        let heads = (0..HEADS)
            .map(|index| {
                let leaf = |name| &self.leaves[&format!("h{index}.{name}")];
                let matrix = |name| Self::make_matrix(leaf(name));
                HeadWeights {
                    query: matrix("query"),
                    key: matrix("key"),
                    value: matrix("value"),
                    state_query: matrix("state_query"),
                    init: matrix("init"),
                    slot_ids: leaf("slot_ids")
                        .values
                        .chunks_exact(H)
                        .map(<[f64]>::to_vec)
                        .collect(),
                    pair: self.spec.pair_enabled.then(|| PairWeights {
                        left: matrix("left"),
                        right: matrix("right"),
                        query: matrix("pair_query"),
                        value: matrix("pair_value"),
                        gate: matrix("pair_gate"),
                        gate_bias: leaf("pair_bias").values[0],
                        shortlist: self.spec.shortlist,
                        max_pairs: self.spec.pair_cap,
                    }),
                    write: WriteWeights {
                        gate: matrix("write_gate"),
                        gate_bias: leaf("write_bias").values.clone(),
                        delta: matrix("delta"),
                    },
                    pool: PoolWeights {
                        input: matrix("pool_input"),
                        state: matrix("pool_state"),
                    },
                }
            })
            .collect();
        FixedLayer::new(
            FixedConfig {
                rounds: self.spec.rounds,
                rope_base: self.spec.rope_base,
            },
            heads,
            Self::make_matrix(&self.leaves["output"]),
        )
        .unwrap()
    }

    fn samples(&self) -> Vec<Vec<Token>> {
        self.segments
            .iter()
            .enumerate()
            .map(|(index, rows)| {
                let x = &self.leaves[&format!("input.{index}")].values;
                rows.iter()
                    .zip(x.chunks_exact(D))
                    .map(|(&segment, row)| {
                        segment.map_or(Token::Padding, |segment| Token::Valid {
                            segment,
                            activation: row.to_vec(),
                        })
                    })
                    .collect::<Vec<_>>()
            })
            .collect()
    }

    fn forward(&self) -> Forward {
        let samples = self.samples();
        let traces = self
            .layer()
            .forward(&samples.iter().map(Vec::as_slice).collect::<Vec<_>>())
            .unwrap();
        let mut increment = Vec::new();
        let mut continuous = Vec::new();
        let mut pairs = Vec::new();
        for trace in traces {
            for token in trace.tokens {
                increment.extend(token.increment);
                for head in token.heads {
                    for round in head.rounds {
                        for read in round {
                            pairs.push(read.pairs.into_iter().map(|(a, b)| [a, b]).collect());
                            continuous.extend(read.position_weights);
                            continuous.extend(read.pair_weights);
                            continuous.push(read.mix_gate);
                            continuous.extend(read.mixed_read);
                            continuous.extend(read.state_after);
                        }
                    }
                    continuous.extend(head.pool_weights);
                    continuous.extend(head.pooled);
                }
            }
        }
        let objective = increment
            .iter()
            .zip(&self.cotangent)
            .map(|(y, u)| y * u)
            .sum();
        Forward {
            increment,
            pairs,
            continuous,
            objective,
        }
    }

    fn run_torch_oracle(&self) -> Oracle {
        let python = env::var_os("CRA_TORCH_PYTHON")
            .expect("set CRA_TORCH_PYTHON to an absolute Python with PyTorch");
        let python = PathBuf::from(python);
        assert!(python.is_absolute());
        let script =
            PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../reference/pytorch/cra_fixed.py");
        let mut child = Command::new(python)
            .arg("-I")
            .arg(script)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .unwrap();
        let mut stdin = child.stdin.take().unwrap();
        let request = serde_json::to_vec(self).unwrap();
        let send = stdin.write_all(&request);
        drop(stdin);
        let output = child.wait_with_output().unwrap();
        assert!(
            output.status.success(),
            "PyTorch oracle failed: {}",
            String::from_utf8_lossy(&output.stderr)
        );
        send.unwrap();
        let oracle: Oracle = serde_json::from_slice(&output.stdout).unwrap();
        assert_eq!(oracle.device, "cpu");
        eprintln!(
            "Independent oracle: torch={} python={} device={}",
            oracle.torch_version, oracle.python_version, oracle.device
        );
        oracle
    }
}

fn compare(label: &str, actual: &[f64], expected: &[f64], absolute: f64, relative: f64) -> f64 {
    assert_eq!(actual.len(), expected.len(), "{label} length");
    let mut maximum = 0f64;
    for (i, (&a, &b)) in actual.iter().zip(expected).enumerate() {
        let difference = (a - b).abs();
        assert!(
            a.is_finite()
                && b.is_finite()
                && difference <= absolute + relative * a.abs().max(b.abs()),
            "{label}[{i}]: Rust={a:.16e}, reference={b:.16e}, error={difference:.3e}"
        );
        maximum = maximum.max(difference);
    }
    maximum
}

fn verify_case(label: &str, case: &mut Case, expects_pairs: bool, isolated: bool) {
    let baseline = case.forward();
    let oracle = case.run_torch_oracle();
    assert_eq!(baseline.pairs, oracle.fp64.pairs, "FP64 pair layout");
    assert_eq!(baseline.pairs, oracle.fp32.pairs, "FP32 pair layout");
    if expects_pairs {
        assert!(
            baseline.pairs.iter().any(Vec::is_empty),
            "one-position prefixes must take the single-read branch"
        );
        assert!(
            baseline.pairs.iter().any(|pairs| pairs.len() > 1),
            "pair softmax must see competing relations"
        );
        assert!(
            baseline
                .pairs
                .iter()
                .any(|pairs| pairs.len() == case.spec.pair_cap)
        );
    } else {
        assert!(baseline.pairs.iter().all(Vec::is_empty));
    }
    let mut forward64: f64 = 0.0;
    let mut forward32: f64 = 0.0;
    for (oracle, absolute, relative, max) in [
        (&oracle.fp64, 1e-12, 1e-12, &mut forward64),
        (&oracle.fp32, 2e-6, 1e-5, &mut forward32),
    ] {
        *max = compare(
            "increment",
            &baseline.increment,
            &oracle.increment,
            absolute,
            relative,
        )
        .max(compare(
            "internal trace",
            &baseline.continuous,
            &oracle.continuous,
            absolute,
            relative,
        ))
        .max(compare(
            "loss",
            &[baseline.objective],
            &[oracle.loss],
            absolute,
            relative,
        ));
        assert_eq!(
            case.leaves.keys().collect::<Vec<_>>(),
            oracle.gradients.keys().collect::<Vec<_>>()
        );
    }

    let names = case.leaves.keys().cloned().collect::<Vec<_>>();
    let mut checked = 0;
    let mut active_tensors = 0;
    let mut max64: f64 = 0.0;
    let mut max32: f64 = 0.0;
    let mut zero_rows = 0;
    let mut finite_differences = BTreeMap::new();
    for name in &names {
        let observed64 = &oracle.fp64.gradients[name];
        let observed32 = &oracle.fp32.gradients[name];
        assert_eq!(case.leaves[name].values.len(), observed64.len());
        assert_eq!(observed64.len(), observed32.len());
        if observed64.iter().any(|v| v.abs() > 1e-8) {
            active_tensors += 1;
        }
        let mut estimates = Vec::new();
        for index in 0..observed64.len() {
            let value = case.leaves[name].values[index];
            let h = 1e-5 * (1.0 + value.abs());
            let mut at = |coordinate| {
                case.leaves.get_mut(name).unwrap().values[index] = coordinate;
                let current = case.forward();
                assert_eq!(
                    current.pairs, baseline.pairs,
                    "discrete proposal changed: {name}[{index}]"
                );
                current.objective
            };
            let plus = at(value + h);
            let minus = at(value - h);
            case.leaves.get_mut(name).unwrap().values[index] = value;
            estimates.push((plus - minus) / (2.0 * h));
            checked += 1;
        }
        max64 = max64.max(compare(name, &estimates, observed64, 5e-10, 1e-6));
        max32 = max32.max(compare(name, &estimates, observed32, 8e-7, 2e-5));
        if let Some(sample) = name.strip_prefix("input.") {
            let sample: usize = sample.parse().unwrap();
            for (row, segment) in case.segments[sample].iter().enumerate() {
                let blocked = if isolated {
                    sample != 0 || *segment != Some(1) || row > 3
                } else {
                    segment.is_none()
                };
                if blocked {
                    let i = row * D;
                    assert!(observed64[i..i + D].iter().all(|&g| g == 0.0));
                    assert!(observed32[i..i + D].iter().all(|&g| g == 0.0));
                    assert!(estimates[i..i + D].iter().all(|&g| g == 0.0));
                    zero_rows += 1;
                }
            }
        }
        finite_differences.insert(name, estimates);
    }
    if !isolated {
        assert_eq!(active_tensors, names.len(), "unexercised parameter tensor");
    }
    assert!(zero_rows > 0);
    eprintln!(
        "{label}: {checked} scalar gradients / {} tensors, {active_tensors} active tensors, {zero_rows} exactly zero input rows; max forward errors (f64={forward64:.3e}, f32={forward32:.3e}); max gradient errors (f64={max64:.3e}, f32={max32:.3e})",
        names.len()
    );
    if let Some(dir) = env::var_os("CRA_ORACLE_EVIDENCE_DIR") {
        let dir = PathBuf::from(dir);
        assert!(dir.is_absolute() && fs::metadata(&dir).unwrap().is_dir());
        let name = match (expects_pairs, isolated) {
            (true, false) => "dual-read-rope.json",
            (true, true) => "causal-gradient-isolation.json",
            (false, false) => "single-read.json",
            (false, true) => unreachable!("not a named fixture"),
        };
        let mut file = OpenOptions::new()
            .create_new(true)
            .write(true)
            .open(dir.join(name))
            .unwrap();
        serde_json::to_writer(&mut file, &serde_json::json!({
            "schema": 1, "status": "cpu_operator_reference_only",
            "input": case, "pytorch": oracle, "rust_fp64": baseline,
            "rust_fp64_finite_difference_vjp": finite_differences,
            "comparison": {"coefficients": checked, "tensors": names.len(), "active_tensors": active_tensors,
                "exact_zero_input_rows": zero_rows,
                "max_forward_error": {"fp64": forward64, "fp32": forward32},
                "max_gradient_error": {"fp64": max64, "fp32": max32}},
        })).unwrap();
        file.write_all(b"\n").unwrap();
        file.sync_all().unwrap();
    }
}

#[test]
#[ignore = "requires an isolated PyTorch CPU runtime (CRA_TORCH_PYTHON)"]
fn fixed_dual_read_complete_forward_and_vector_jacobian_product() {
    verify_case(
        "fixed dual read with rotary",
        &mut Case::fixture(true, Some(10_000.0)),
        true,
        false,
    );
}

#[test]
#[ignore = "requires an isolated PyTorch CPU runtime (CRA_TORCH_PYTHON)"]
fn fixed_single_read_without_rotary_and_backward_batch_isolation() {
    verify_case(
        "relation branch disabled, no rotary",
        &mut Case::fixture(false, None),
        false,
        false,
    );
    let mut case = Case::fixture(true, Some(10_000.0));
    case.cotangent.fill(0.0);
    case.cotangent[3 * D..4 * D].copy_from_slice(&[0.3, -0.4, 0.2, 0.5]);
    verify_case(
        "causal objective at sample 0 row 3 only",
        &mut case,
        true,
        true,
    );
}
