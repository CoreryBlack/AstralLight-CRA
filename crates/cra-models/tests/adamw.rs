use std::collections::BTreeMap;

use cra_models::{AdamW, AdamWConfig, Parameter};

const RUN: [u8; 32] = [42; 32];
const CFG: AdamWConfig = AdamWConfig {
    beta1: 0.9,
    beta2: 0.95,
    epsilon: 1e-8,
    weight_decay: 0.1,
    max_grad_norm: 1.0,
};

fn parameters() -> BTreeMap<String, Parameter> {
    [
        (
            "embedding.weight",
            vec![2, 2],
            vec![0.42, -0.1122334455667789, 0.0015, -0.0],
            true,
        ),
        ("final_norm", vec![2], vec![1.0, 1.25], false),
    ]
    .into_iter()
    .map(|(name, shape, values, decay)| {
        (
            name.into(),
            Parameter {
                shape,
                values,
                decay,
            },
        )
    })
    .collect()
}

fn updates() -> [(f64, BTreeMap<String, Vec<f64>>); 4] {
    [
        (0.001, [3.0, -4.0, 0.0, 0.0], [0.0, 12.0]),
        (0.0003, [-0.12, 0.2, 0.0, 0.0], [0.01, -0.09]),
        (0.0, [-0.2, 0.3, -0.4, -0.0], [0.01, 0.05]),
        (0.00027, [0.0; 4], [0.0; 2]),
    ]
    .map(|(lr, embedding, norm)| {
        (
            lr,
            BTreeMap::from([
                ("embedding.weight".into(), embedding.to_vec()),
                ("final_norm".into(), norm.to_vec()),
            ]),
        )
    })
}

#[test]
fn global_clip_precedes_moments_and_decay_is_decoupled() {
    let mut optimizer = AdamW::new(CFG, RUN, parameters()).unwrap();
    let (lr, grad) = &updates()[0];
    let step = optimizer.update(*lr, grad).unwrap();
    assert_eq!(step.step, 1);
    assert!((step.grad_norm - 13.0).abs() < 1e-12);
    assert!((step.clipping_scale - 1.0 / 13.0).abs() < 1e-12);
    let (m, v) = optimizer.moments("final_norm").unwrap();
    assert_eq!((m[0], v[0]), (0.0, 0.0));
    let g = 12.0 / 13.0;
    assert!((m[1] - 0.1 * g).abs() < 1e-15);
    assert!((v[1] - 0.05 * g * g).abs() < 1e-15);
    assert_eq!(optimizer.values("final_norm").unwrap()[0], 1.0);
    let expected = 0.0015 * (1.0 - lr * CFG.weight_decay);
    assert_eq!(optimizer.values("embedding.weight").unwrap()[2], expected);
}

#[test]
fn checkpoint_replays_weights_and_moments_byte_for_byte() {
    let mut original = AdamW::new(CFG, RUN, parameters()).unwrap();
    let updates = updates();
    for (lr, grad) in &updates[..2] {
        original.update(*lr, grad).unwrap();
    }
    let wire = original.checkpoint().unwrap();
    let mut resumed = AdamW::new(CFG, RUN, parameters()).unwrap();
    resumed.restore(&wire).unwrap();
    assert_eq!(resumed.steps(), 2);
    assert_eq!(resumed.checkpoint().unwrap(), wire);
    for (lr, grad) in &updates[2..] {
        let [left, right] =
            [&mut original, &mut resumed].map(|optimizer| optimizer.update(*lr, grad).unwrap());
        assert_eq!(left, right);
        assert_eq!(
            resumed.checkpoint().unwrap(),
            original.checkpoint().unwrap()
        );
    }
}

#[test]
fn corrupt_or_mismatched_checkpoint_does_not_mutate_the_target() {
    let mut original = AdamW::new(CFG, RUN, parameters()).unwrap();
    let (lr, gradients) = &updates()[0];
    original.update(*lr, gradients).unwrap();
    let wire = original.checkpoint().unwrap();
    let mut changed_layout = parameters();
    changed_layout.get_mut("embedding.weight").unwrap().shape = vec![4];
    let mut changed_decay = parameters();
    changed_decay.get_mut("final_norm").unwrap().decay = true;
    for mut mismatch in [
        AdamW::new(CFG, [0; 32], parameters()).unwrap(),
        AdamW::new(
            AdamWConfig {
                beta2: 0.999,
                ..CFG
            },
            RUN,
            parameters(),
        )
        .unwrap(),
        AdamW::new(CFG, RUN, changed_layout).unwrap(),
        AdamW::new(CFG, RUN, changed_decay).unwrap(),
    ] {
        let before = mismatch.checkpoint().unwrap();
        assert!(mismatch.restore(&wire).is_err());
        assert_eq!(mismatch.checkpoint().unwrap(), before);
    }
    let mut broken = wire.clone();
    broken[30] ^= 0b1;
    assert!(original.restore(&broken).is_err());
    assert!(original.restore(&wire[..wire.len() - 1]).is_err());
    // Integrity alone must not bypass semantic validation.
    use sha2::{Digest, Sha256};
    let start = wire.iter().position(|&byte| byte == b'{').unwrap();
    let mut json: serde_json::Value =
        serde_json::from_slice(&wire[start..wire.len() - 32]).unwrap();
    json["tensors"]["final_norm"]["v"][0] = (-1).into();
    let mut shaped = wire[..start].to_vec();
    serde_json::to_writer(&mut shaped, &json).unwrap();
    shaped.extend_from_slice(&Sha256::digest(&shaped));
    assert!(original.restore(&shaped).is_err());
    assert_eq!(original.checkpoint().unwrap(), wire);
}

#[test]
fn unusable_gradient_or_overflow_does_not_publish_a_partial_step() {
    let config = AdamWConfig {
        max_grad_norm: f64::MAX,
        ..CFG
    };
    let mut optimizer = AdamW::new(config, RUN, parameters()).unwrap();
    let start = optimizer.checkpoint().unwrap();
    let (_, mut g) = updates().into_iter().next().unwrap();
    assert!(optimizer.update(f64::INFINITY, &g).is_err());
    g.get_mut("final_norm").unwrap()[1] = f64::NAN;
    assert!(optimizer.update(0.001, &g).is_err());
    g.get_mut("final_norm").unwrap()[1] = 1e300;
    assert!(optimizer.update(0.001, &g).is_err());
    g.get_mut("final_norm").unwrap().pop();
    assert!(optimizer.update(0.001, &g).is_err());
    g.remove("final_norm");
    assert!(optimizer.update(0.001, &g).is_err());
    assert_eq!(optimizer.steps(), 0);
    assert_eq!(optimizer.checkpoint().unwrap(), start);
    let bad = AdamWConfig { beta1: 1.0, ..CFG };
    assert!(AdamW::new(bad, RUN, parameters()).is_err());
}

#[test]
#[ignore = "requires the pinned PyTorch CPU runtime (CRA_TORCH_PYTHON)"]
fn cpu_adamw_matches_pytorch_updates_and_moments() {
    use std::path::PathBuf;
    use std::process::{Command, Stdio};

    use serde::Deserialize;
    use serde_json::json;

    #[derive(Deserialize)]
    struct Oracle {
        torch_version: String,
        steps: Vec<Step>,
    }
    #[derive(Deserialize)]
    struct Step {
        step: u64,
        grad_norm: f64,
        clipping_scale: f64,
        tensors: BTreeMap<String, Tensor>,
    }
    #[derive(Deserialize)]
    struct Tensor {
        values: Vec<f64>,
        m: Vec<f64>,
        v: Vec<f64>,
    }

    let params = parameters();
    let case_parameters: BTreeMap<_, _> = params
        .iter()
        .map(|(name, p)| (name, json!({"values": p.values, "decay": p.decay})))
        .collect();
    let updates = updates();
    let inputs: Vec<_> = updates
        .iter()
        .map(|(lr, grad)| json!({"lr": lr, "gradients": grad}))
        .collect();
    let case = json!({"config": CFG, "parameters": case_parameters, "updates": inputs});
    let python = PathBuf::from(std::env::var_os("CRA_TORCH_PYTHON").expect("set CRA_TORCH_PYTHON"));
    assert!(python.is_absolute());
    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..");
    let mut child = Command::new(python)
        .args(["-I", "-B"])
        .arg(root.join("reference/pytorch/optimizer.py"))
        .current_dir(&root)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    serde_json::to_writer(child.stdin.take().unwrap(), &case).unwrap();
    let output = child.wait_with_output().unwrap();
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let expected: Oracle = serde_json::from_slice(&output.stdout).unwrap();
    assert_eq!(expected.steps.len(), updates.len());
    let mut max = 0.0_f64;
    let mut compare = |actual: f64, expected: f64| {
        let delta = (actual - expected).abs();
        assert!(delta < 2e-15, "{actual} vs {expected}: diff = {delta}");
        max = max.max(delta);
    };
    let mut actual = AdamW::new(CFG, RUN, params).unwrap();
    let mut rust_steps = Vec::new();
    for ((lr, gradients), step) in updates.iter().zip(&expected.steps) {
        let update = actual.update(*lr, gradients).unwrap();
        assert_eq!(update.step, step.step);
        compare(update.grad_norm, step.grad_norm);
        compare(update.clipping_scale, step.clipping_scale);
        assert_eq!(step.tensors.len(), gradients.len());
        let mut tensors = BTreeMap::new();
        for name in gradients.keys() {
            let tensor = &step.tensors[name];
            let values = actual.values(name).unwrap();
            let (m, v) = actual.moments(name).unwrap();
            for (real, oracle) in [(values, &tensor.values), (m, &tensor.m), (v, &tensor.v)] {
                assert_eq!(real.len(), oracle.len());
                for (&a, &b) in real.iter().zip(oracle) {
                    compare(a, b);
                }
            }
            tensors.insert(name, json!({"values": values, "m": m, "v": v}));
        }
        rust_steps.push(json!({"step": update.step, "grad_norm": update.grad_norm, "clipping_scale": update.clipping_scale, "tensors": tensors}));
    }
    println!(
        "CPU FP64: steps={} unique_tensors=2 scalar_parameters=6 torch={} max_abs_difference={max:.9e}",
        actual.steps(),
        expected.torch_version
    );
    if let Some(out) = std::env::var_os("CRA_OPTIMIZER_EVIDENCE_DIR") {
        use std::fs::OpenOptions;
        use std::io::Write;

        let out = PathBuf::from(out);
        assert!(out.is_absolute());
        for (name, bytes) in [
            ("input.json", serde_json::to_vec_pretty(&case).unwrap()),
            ("torch.json", output.stdout),
            ("rust.json", serde_json::to_vec_pretty(&rust_steps).unwrap()),
            ("checkpoint.bin", actual.checkpoint().unwrap()),
        ] {
            OpenOptions::new()
                .write(true)
                .create_new(true)
                .open(out.join(name))
                .unwrap()
                .write_all(&bytes)
                .unwrap();
        }
    }
}
