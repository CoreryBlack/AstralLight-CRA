use std::fs::{self, OpenOptions};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};

use super::{
    Archive, Case, D, Evaluation, FIXTURES, RunnerOutput, assert_close, encode_replay,
    encode_request, invoke_runner, leaf_order,
};

type PairLists = [Vec<[usize; 2]>];

struct Runners {
    fp32: PathBuf,
    bf16: PathBuf,
    p3: PathBuf,
    platform: String,
}

fn binary(name: &str) -> PathBuf {
    let path = PathBuf::from(std::env::var_os(name).unwrap_or_else(|| panic!("set {name}")));
    assert!(path.is_absolute() && path.is_file(), "invalid {name}");
    path
}

#[derive(serde::Deserialize)]
struct OracleResult {
    #[serde(flatten)]
    evaluation: Evaluation,
    torch_version: String,
    device: String,
    selection: Option<Vec<Option<Boundary>>>,
    fp32_selection: Option<Vec<Option<Boundary>>>,
    fp32_pairs: Option<Vec<Vec<[usize; 2]>>>,
}

#[derive(serde::Deserialize)]
struct Boundary {
    positions: Vec<usize>,
    left: Role,
    right: Role,
    pair_cap_boundary_keys: Option<[[usize; 2]; 2]>,
}

#[derive(serde::Deserialize)]
struct Role {
    scores: Vec<f64>,
    ranking: Vec<usize>,
    cutoff_margin: Option<f64>,
}

fn oracle_request(case: &Case, forced: Option<&PairLists>) -> String {
    serde_json::json!({"case": case, "forced_pairs": forced}).to_string()
}

fn oracle_response(python: &Path, request: &str) -> String {
    let script = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../reference/pytorch/cra_fixed.py");
    let mut child = Command::new(python)
        .args(["-I", "-B"])
        .arg(script)
        .arg("--bf16-policy")
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    child
        .stdin
        .take()
        .unwrap()
        .write_all(request.as_bytes())
        .unwrap();
    let out = child.wait_with_output().unwrap();
    assert!(
        out.status.success(),
        "BF16 oracle {}: {}",
        out.status,
        String::from_utf8_lossy(&out.stderr)
    );
    String::from_utf8(out.stdout).unwrap()
}

#[derive(serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
struct StoredOracle {
    request: String,
    response: String,
}

enum Reference {
    Live(PathBuf),
    Archived(PathBuf),
    DriftOnly,
}

impl Reference {
    fn oracle(&self, label: &str, case: &Case, forced: Option<&PairLists>) -> Option<OracleResult> {
        if matches!(self, Self::DriftOnly) {
            return None;
        }
        let request = oracle_request(case, forced);
        let response = match self {
            Self::Live(python) => oracle_response(python, &request),
            Self::Archived(dir) => {
                let path = oracle_path(dir, label, forced.is_some());
                let stored: StoredOracle =
                    serde_json::from_slice(&fs::read(path).unwrap()).unwrap();
                assert!(
                    stored.request == request,
                    "{label}: reference input or pair schedule changed"
                );
                stored.response
            }
            Self::DriftOnly => unreachable!(),
        };
        Some(serde_json::from_str(&response).unwrap())
    }
}

fn oracle_path(dir: &Path, label: &str, forced: bool) -> PathBuf {
    let mode = if forced { "fixed" } else { "autonomous" };
    dir.join(format!("{label}-{mode}.json"))
}

fn oracle_dir() -> PathBuf {
    let path =
        PathBuf::from(std::env::var_os("CRA_BF16_ORACLE_DIR").expect("set CRA_BF16_ORACLE_DIR"));
    assert!(path.is_absolute() && path.is_dir());
    path
}

fn same_policy(label: &str, case: &Case, actual: &RunnerOutput, expected: &Evaluation) {
    assert!(actual.bf16_cast_count > 0);
    assert_eq!(
        actual.pairs, expected.pairs,
        "{label}: same-policy pair selection"
    );
    let expected_gradients = leaf_order(case)
        .iter()
        .flat_map(|name| {
            let values = &expected.gradients[name];
            assert_eq!(values.len(), case.leaves[name].values.len());
            values.iter().copied()
        })
        .collect::<Vec<_>>();
    assert_eq!(expected.gradients.len(), case.leaves.len());
    let forward = assert_close(
        label,
        "increment",
        &actual.increments,
        &expected.increment,
        2e-6,
        1e-5,
    );
    let trace = assert_close(
        label,
        "continuous trace",
        &actual.continuous,
        &expected.continuous,
        2e-6,
        1e-5,
    );
    let gradient = assert_close(
        label,
        "gradient",
        &actual.gradients,
        &expected_gradients,
        8e-7,
        2e-5,
    );
    println!(
        "{label}: same_policy_abs_errors output={forward:.9e} trace={trace:.9e} gradients={gradient:.9e} scalars={}",
        actual.gradients.len()
    );
}

fn difference(a: &[f64], b: &[f64]) -> f64 {
    assert_eq!(a.len(), b.len());
    a.iter()
        .zip(b)
        .map(|(x, y)| (x - y).abs())
        .fold(0.0, f64::max)
}

fn describe_boundaries(label: &str, oracle: &OracleResult, fp32: &RunnerOutput) {
    assert_eq!(oracle.fp32_pairs.as_deref().unwrap(), fp32.pairs);
    let before = oracle.fp32_selection.as_deref().unwrap();
    let after = oracle.selection.as_deref().unwrap();
    assert_eq!(before.len(), fp32.pairs.len());
    assert_eq!(after.len(), before.len());
    for (index, (old, new)) in before.iter().zip(after).enumerate() {
        if fp32.pairs[index] == oracle.evaluation.pairs[index] {
            continue;
        }
        let (old, new) = (old.as_ref().unwrap(), new.as_ref().unwrap());
        assert_eq!(old.positions, new.positions);
        println!(
            "{label}: changed_list={index} prefix={:?} pair_cap_keys_fp32={:?} pair_cap_keys_bf16={:?}",
            old.positions, old.pair_cap_boundary_keys, new.pair_cap_boundary_keys
        );
        for (role, a, b) in [
            ("left", &old.left, &new.left),
            ("right", &old.right, &new.right),
        ] {
            println!(
                "{label}: changed_list={index} role={role} fp32_rank={:?} bf16_rank={:?} fp32_cutoff_score_margin={:?} bf16_cutoff_score_margin={:?} max_score_drift={:.9e}",
                a.ranking,
                b.ranking,
                a.cutoff_margin,
                b.cutoff_margin,
                difference(&a.scores, &b.scores)
            );
        }
    }
}

fn state_by_round(case: &Case, run: &RunnerOutput) -> Vec<Vec<f64>> {
    let mut states = vec![vec![]; case.spec.rounds];
    let mut pairs = run.pairs.iter();
    let mut trace = 0;
    for sample in &case.segments {
        for (row, segment) in sample.iter().enumerate() {
            if segment.is_none() {
                continue;
            }
            let prefix = sample[..=row].iter().filter(|s| *s == segment).count();
            for _ in 0..case.spec.heads {
                for state in &mut states {
                    for _ in 0..3 {
                        trace += prefix + pairs.next().unwrap().len() + 1 + 2;
                        state.extend_from_slice(&run.continuous[trace..trace + 3]);
                        trace += 3;
                    }
                }
                trace += 3 + 2;
            }
        }
    }
    assert!(pairs.next().is_none());
    assert_eq!(trace, run.continuous.len());
    states
}

fn describe_effect(
    label: &str,
    case: &Case,
    fp32: &RunnerOutput,
    fixed: &RunnerOutput,
    auto: &RunnerOutput,
) -> bool {
    let ordered_changed = fp32
        .pairs
        .iter()
        .zip(&auto.pairs)
        .filter(|(a, b)| a != b)
        .count();
    let (mut membership_changed, mut kept, mut total) = (0, 0, 0);
    for (before, after) in fp32.pairs.iter().zip(&auto.pairs) {
        let overlap = before.iter().filter(|p| after.contains(p)).count();
        kept += overlap;
        total += before.len();
        membership_changed += usize::from(overlap != before.len() || overlap != after.len());
    }
    let (idx, ((base, frozen), autonomous)) = fp32
        .increments
        .iter()
        .zip(&fixed.increments)
        .zip(&auto.increments)
        .enumerate()
        .max_by(|(_, ((a, _), b)), (_, ((c, _), d))| (*a - *b).abs().total_cmp(&(*c - *d).abs()))
        .unwrap();
    let continuous = frozen - base;
    let selection = autonomous - frozen;
    let limit = 4e-3 + 2e-2 * base.abs().max(frozen.abs());
    let fixed_forward_within_envelope = fp32
        .increments
        .iter()
        .zip(&fixed.increments)
        .all(|(a, b)| (a - b).abs() <= 4e-3 + 2e-2 * a.abs().max(b.abs()));
    println!(
        "{label}: pair_lists={} ordered_changed={ordered_changed} membership_changed={membership_changed} reference_pair_overlap={kept}/{total}",
        fp32.pairs.len()
    );
    println!(
        "{label}: largest_autonomous_output_error index={idx} row_component={} fp32={base:.9e} fixed={frozen:.9e} autonomous={autonomous:.9e} fixed_minus_fp32={continuous:.9e} autonomous_minus_fixed={selection:.9e} fixed_envelope={limit:.9e} all_fixed_output_in_envelope={fixed_forward_within_envelope}",
        idx % D
    );
    println!(
        "{label}: max_abs_output fixed_vs_fp32={:.9e} auto_vs_fixed={:.9e} auto_vs_fp32={:.9e} fixed_vs_fp32_gradient={:.9e}",
        difference(&fixed.increments, &fp32.increments),
        difference(&auto.increments, &fixed.increments),
        difference(&auto.increments, &fp32.increments),
        difference(&fixed.gradients, &fp32.gradients)
    );
    let fp32_states = state_by_round(case, fp32);
    let fixed_states = state_by_round(case, fixed);
    let auto_states = state_by_round(case, auto);
    for round in 0..case.spec.rounds {
        println!(
            "{label}: round={} max_state_drift fixed_vs_fp32={:.9e} autonomous_vs_fixed={:.9e}",
            round + 1,
            difference(&fixed_states[round], &fp32_states[round]),
            difference(&auto_states[round], &fixed_states[round])
        );
    }
    ordered_changed != 0
}

#[test]
#[ignore = "requires FP32, BF16 and P3 fixture executables and independent PyTorch runtime"]
fn bf16_fixed_pair_counterfactual() {
    counterfactual(Reference::Live(binary("CRA_TORCH_PYTHON")));
}

#[test]
#[ignore = "requires FP32, BF16 and P3 executables and an archived BF16 oracle"]
fn bf16_fixed_pair_counterfactual_archived() {
    counterfactual(Reference::Archived(oracle_dir()));
}

#[test]
#[ignore = "requires independent PyTorch and an empty output directory"]
fn archive_bf16_oracle() {
    let python = binary("CRA_TORCH_PYTHON");
    let dir = oracle_dir();
    assert!(
        dir.read_dir().unwrap().next().is_none(),
        "oracle directory must be empty"
    );
    for (label, fixture) in FIXTURES {
        let archive: Archive = serde_json::from_str(fixture).unwrap();
        for forced in [None, Some(archive.pytorch.fp32.pairs.as_slice())] {
            let request = oracle_request(&archive.input, forced);
            let response = oracle_response(&python, &request);
            let result: OracleResult = serde_json::from_str(&response).unwrap();
            assert_eq!(result.device, "cpu");
            if let Some(schedule) = forced {
                assert_eq!(result.evaluation.pairs, schedule);
            } else {
                assert_eq!(
                    result.fp32_pairs.as_deref().unwrap(),
                    archive.pytorch.fp32.pairs
                );
            }
            let path = oracle_path(&dir, label, forced.is_some());
            let file = OpenOptions::new()
                .write(true)
                .create_new(true)
                .open(&path)
                .unwrap();
            serde_json::to_writer(file, &StoredOracle { request, response }).unwrap();
            println!(
                "{}: oracle=pytorch-{} device={}",
                path.display(),
                result.torch_version,
                result.device
            );
        }
    }
}

#[test]
#[ignore = "requires FP32, BF16 and P3 fixture executables; does not run the BF16 oracle"]
fn bf16_counterfactual_drift_only() {
    counterfactual(Reference::DriftOnly);
}

fn reject_replay(executable: &Path, case: &Case, pairs: &PairLists) {
    let mut request = encode_request(case);
    encode_replay(&mut request, pairs);
    let mut child = Command::new(executable)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    child
        .stdin
        .take()
        .unwrap()
        .write_all(request.as_bytes())
        .unwrap();
    let out = child.wait_with_output().unwrap();
    assert_eq!(out.status.code(), Some(2));
    assert!(out.stdout.is_empty());
    assert!(String::from_utf8_lossy(&out.stderr).contains("invalid fixed CRA fixture"));
}

fn counterfactual(reference: Reference) {
    let runners = Runners {
        fp32: binary("CRA_P1_EXECUTABLE"),
        bf16: binary("CRA_P2_EXECUTABLE"),
        p3: binary("CRA_P3_EXECUTABLE"),
        platform: std::env::var("CRA_PRECISION_PLATFORM").unwrap(),
    };
    assert!(matches!(runners.platform.as_str(), "host" | "cuda-sm80"));
    let tag = |mode| format!("{}-{mode}", runners.platform);
    let mut changed = 0;
    for (label, fixture) in FIXTURES {
        let archive: Archive = serde_json::from_str(fixture).unwrap();
        let case = archive.input;
        let p1_ref = archive.pytorch.fp32;
        let p1 = invoke_runner(label, &runners.fp32, &tag("f32"), &case, &p1_ref, None);
        assert_eq!(
            p1.pairs, p1_ref.pairs,
            "{label}: FP32 schedule differs from oracle"
        );
        assert_close(
            label,
            "FP32 baseline",
            &p1.increments,
            &p1_ref.increment,
            2e-6,
            1e-5,
        );
        assert_eq!(p1.bf16_cast_count, 0);
        if label == "dual-read-rope" {
            reject_replay(&runners.p3, &case, &p1.pairs);
            let mut illicit = p1.pairs.clone();
            illicit[0].push([0, 5]);
            reject_replay(&runners.bf16, &case, &illicit);
        }
        let auto_ref = reference.oracle(label, &case, None);
        let fixed_ref = reference.oracle(label, &case, Some(&p1.pairs));
        let auto = invoke_runner(
            label,
            &runners.bf16,
            &tag("bf16"),
            &case,
            auto_ref.as_ref().map_or(&p1_ref, |x| &x.evaluation),
            None,
        );
        let fixed = invoke_runner(
            label,
            &runners.bf16,
            &tag("bf16"),
            &case,
            fixed_ref.as_ref().map_or(&p1_ref, |x| &x.evaluation),
            Some(&p1.pairs),
        );
        let p3 = invoke_runner(
            label,
            &runners.p3,
            &tag("bf16-fp32-selection"),
            &case,
            fixed_ref.as_ref().map_or(&p1_ref, |x| &x.evaluation),
            None,
        );
        if let (Some(auto_ref), Some(fixed_ref)) = (auto_ref, fixed_ref) {
            assert_eq!(auto_ref.device, "cpu");
            assert_eq!(fixed_ref.device, auto_ref.device);
            assert_eq!(fixed_ref.torch_version, auto_ref.torch_version);
            println!(
                "{label}: oracle=pytorch-{} device={}",
                auto_ref.torch_version, auto_ref.device
            );
            same_policy(
                &format!("{label}/autonomous"),
                &case,
                &auto,
                &auto_ref.evaluation,
            );
            same_policy(
                &format!("{label}/fixed"),
                &case,
                &fixed,
                &fixed_ref.evaluation,
            );
            describe_boundaries(label, &auto_ref, &p1);
        }
        assert!(auto.bf16_cast_count > 0 && fixed.bf16_cast_count > 0);
        assert_eq!(fixed.pairs, p1.pairs);
        assert_eq!(p3.pairs, fixed.pairs, "{label}: FP32 shadow schedule");
        assert_eq!(p3.increments, fixed.increments);
        assert_eq!(p3.continuous, fixed.continuous);
        assert_eq!(p3.gradients, fixed.gradients);
        assert_eq!(p3.bf16_cast_count, fixed.bf16_cast_count);
        if label == super::ISOLATION_LABEL {
            let (target_sample, target_row) = super::ISOLATION_CASE;
            let target_segment = case.segments[target_sample][target_row];
            let mut row = 0;
            let mut excluded = 0;
            for (sample, segments) in case.segments.iter().enumerate() {
                for (index, segment) in segments.iter().enumerate() {
                    if sample != target_sample || index > target_row || *segment != target_segment {
                        for run in [&auto, &fixed, &p3] {
                            assert!(
                                run.gradients[row * D..(row + 1) * D]
                                    .iter()
                                    .all(|&x| x == 0.0),
                                "{label}/{sample}/{index}: inaccessible BF16 gradient"
                            );
                        }
                        excluded += 1;
                    }
                    row += 1;
                }
            }
            assert_eq!(excluded, 9);
            println!("{label}: exact BF16 gradient zeros on {excluded} inaccessible rows");
        }
        changed += usize::from(describe_effect(label, &case, &p1, &fixed, &auto));
    }
    println!(
        "{}: autonomous BF16 changed pair lists in {changed} archived cases",
        runners.platform
    );
}
