use std::collections::BTreeMap;
use std::fs::OpenOptions;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};

use serde::Deserialize;
use serde_json::json;

use super::*;
use crate::tests::{tiny, word};
use crate::weights::Probe;

#[derive(Deserialize)]
struct Oracle {
    torch_version: String,
    python_version: String,
    device: String,
    fp64: Precision,
    fp32: Precision,
}

#[derive(Deserialize)]
struct Precision {
    logits: Vec<Vec<Vec<f64>>>,
    targets: Vec<Vec<Option<usize>>>,
    mean_loss: f64,
    gradients: BTreeMap<String, Vec<f64>>,
    pairs: Vec<PairLedger>,
}

fn run_oracle(case: &serde_json::Value) -> Vec<u8> {
    let python = PathBuf::from(std::env::var_os("CRA_TORCH_PYTHON").expect("set CRA_TORCH_PYTHON"));
    assert!(python.is_absolute());
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let mut process = Command::new(python)
        .current_dir(&root)
        .args(["-I", "-B"])
        .arg(root.join("reference/pytorch/decoder.py"))
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    serde_json::to_writer(process.stdin.take().unwrap(), case).unwrap();
    let output = process.wait_with_output().unwrap();
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    output.stdout
}

type Logits = Vec<Vec<Vec<f64>>>;

fn capture(model: &Decoder, batch: &[&[Option<Input>]]) -> (Logits, Vec<PairLedger>) {
    batch
        .iter()
        .map(|rows| {
            let mut pairs = Vec::new();
            let logits = model.sample(rows, Some(&mut pairs)).unwrap();
            (logits, pairs)
        })
        .unzip()
}

fn error(label: &str, actual: f64, expected: f64, atol: f64, rtol: f64) -> f64 {
    let diff = (actual - expected).abs();
    assert!(
        diff <= atol + rtol * expected.abs(),
        "{label}: {actual} vs {expected} (diff {diff})"
    );
    diff
}

fn check_forward(
    out: &Precision,
    logits: &[Vec<Vec<f64>>],
    targets: &CausalTargets,
    pairs: &[PairLedger],
    atol: f64,
    rtol: f64,
) -> (f64, f64) {
    assert_eq!(out.targets, targets.labels());
    assert_eq!(&out.pairs, pairs);
    assert_eq!(out.logits.len(), logits.len());
    let mut max = 0.0_f64;
    for (torch, rust) in out.logits.iter().zip(logits) {
        assert_eq!(torch.len(), rust.len());
        for (torch, rust) in torch.iter().zip(rust) {
            assert_eq!(torch.len(), rust.len());
            for (&actual, &expected) in torch.iter().zip(rust) {
                max = max.max(error("logit", actual, expected, atol, rtol));
            }
        }
    }
    (
        max,
        error(
            "mean causal CE",
            out.mean_loss,
            targets.loss(logits).unwrap().mean(),
            atol,
            rtol,
        ),
    )
}

fn check_arm(arm: Arm) {
    let cfg = tiny();
    let first = [
        word(2, 5),
        None,
        word(7, 5),
        word(3, 6),
        word(8, 5),
        word(6, 5),
        word(10, 6),
        word(4, 5),
    ];
    let second = [word(11, 5), word(1, 5), None, word(9, 5)];
    let batch = [first.as_slice(), second.as_slice()];
    let seed = 42;
    let mut factory = Factory::new(seed);
    factory.probe = Some(Probe::Record(BTreeMap::new()));
    let model = Decoder::build(cfg, arm, &mut factory).unwrap();
    let Some(Probe::Record(values)) = factory.probe else {
        unreachable!()
    };
    let inv = model.tensor_inventory();
    assert_eq!(values.len(), inv.len());
    let specs: BTreeMap<_, _> = inv
        .iter()
        .map(|t| {
            (
                &t.name,
                json!({"shape": t.shape, "values": values[&t.name]}),
            )
        })
        .collect();
    let case = json!({"arm": arm, "config": cfg, "batch": batch, "leaves": specs});
    let raw = run_oracle(&case);
    let oracle: Oracle = serde_json::from_slice(&raw).unwrap();
    assert_eq!(oracle.device, "cpu");
    let (logits, pairs) = capture(&model, &batch);
    assert_eq!(logits, model.forward(&batch).unwrap());
    assert_eq!(pairs.len(), batch.len());
    if arm == Arm::Cra {
        assert!(pairs.iter().flatten().any(|row| !row.is_empty()));
        assert!(pairs.iter().flatten().any(|row| row.len() == cfg.pair_cap));
    } else {
        assert!(pairs.iter().all(Vec::is_empty));
    }
    let targets = CausalTargets::new(&batch, cfg.vocab).unwrap();
    assert_eq!(targets.loss(&logits).unwrap().supervised_tokens, 7);
    let (fp64_logits, fp64_loss) =
        check_forward(&oracle.fp64, &logits, &targets, &pairs, 1e-11, 1e-10);
    let (fp32_logits, fp32_loss) =
        check_forward(&oracle.fp32, &logits, &targets, &pairs, 2e-5, 2e-5);
    assert_eq!(oracle.fp64.gradients.len(), inv.len());
    assert_eq!(oracle.fp32.gradients.len(), inv.len());
    let mut max64 = 0.0_f64;
    let mut max32 = 0.0_f64;
    let mut active = 0;
    let mut directions = BTreeMap::new();
    let eps = 1e-5;
    for spec in inv {
        let name = &spec.name;
        let grad64 = &oracle.fp64.gradients[name];
        let grad32 = &oracle.fp32.gradients[name];
        assert_eq!(grad64.len(), spec.elements);
        assert_eq!(grad32.len(), spec.elements);
        // One deterministic dense direction per actual tensor, including each
        // shared tensor exactly once. A direction is not an element-wise check.
        let direction = (0..spec.elements)
            .map(|i| (((i * 19 + 7) % 41) as f64 - 20.0) / (20.0 * (spec.elements as f64).sqrt()))
            .collect::<Vec<_>>();
        let [plus, minus] = [eps, -eps].map(|step| {
            let mut factory = Factory::new(seed);
            factory.probe = Some(Probe::Shift {
                tensor: name.clone(),
                delta: direction.iter().map(|x| x * step).collect(),
            });
            let model = Decoder::build(cfg, arm, &mut factory).unwrap();
            let (logits, after) = capture(&model, &batch);
            assert_eq!(
                pairs, after,
                "{arm:?}/{name}: hard selection crossed a boundary"
            );
            targets.loss(&logits).unwrap().mean()
        });
        let expected = (plus - minus) / (2.0 * eps);
        let v64 = weights::dot(grad64, &direction);
        let v32 = weights::dot(grad32, &direction);
        max64 = max64.max(error(name, v64, expected, 2e-8, 1e-6));
        max32 = max32.max(error(name, v32, expected, 3e-5, 3e-4));
        active += usize::from(expected.abs() > 1e-8);
        directions.insert(name, [expected, v64, v32]);
    }
    assert!(active > inv.len() / 2);
    let summary = json!({
        "arm": arm, "seed": seed, "torch": oracle.torch_version, "python": oracle.python_version,
        "directions": inv.len(), "active_directions": active, "epsilon": eps,
        "pair_read_count": pairs.iter().map(Vec::len).sum::<usize>(), "matched_pair_indices": true,
        "max_fp64_abs": {"logits": fp64_logits, "loss": fp64_loss, "directions": max64},
        "max_fp32_abs": {"logits": fp32_logits, "loss": fp32_loss, "directions": max32},
    });
    println!("{summary}");
    if let Some(dir) = std::env::var_os("CRA_DECODER_EVIDENCE_DIR") {
        let dir = PathBuf::from(dir);
        assert!(dir.is_absolute());
        let name = serde_json::to_value(arm).unwrap();
        let name = name.as_str().unwrap();
        let write = |suffix: &str, bytes: &[u8]| {
            OpenOptions::new()
                .write(true)
                .create_new(true)
                .open(dir.join(format!("{name}.{suffix}.json")))
                .unwrap()
                .write_all(bytes)
                .unwrap();
        };
        write("input", &serde_json::to_vec(&case).unwrap());
        write("torch", &raw);
        write("rust", &serde_json::to_vec(&json!({"summary": summary, "logits": logits, "pairs": pairs, "targets": targets.labels(), "mean_loss": targets.loss(&logits).unwrap().mean(), "directions_rust_fp64_fp32": directions})).unwrap());
    }
}

#[test]
#[ignore = "requires the pinned PyTorch CPU runtime (CRA_TORCH_PYTHON)"]
fn decoder_pytorch_oracle() {
    Arm::ALL.into_iter().for_each(check_arm);
}
