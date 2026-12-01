use cra_models::{AdamW, AdamWConfig, Parameter};

use super::{CASES, Input, Tokens, Tolerance, encode, parse, run, run_program, selected_backend};

const LR: f64 = 1e-4;
const CONFIG: AdamWConfig = AdamWConfig {
    beta1: 0.9,
    beta2: 0.95,
    epsilon: 1e-8,
    weight_decay: 0.1,
    max_grad_norm: 1.0,
};

#[test]
#[ignore = "requires the local CRA_DECODER_EXECUTABLE and exact CRA_DECODER_BACKEND tag"]
fn cuda_decoder_adamw_one_step() {
    let (executable, backend, fp64, _, _) = selected_backend();
    let round = |x: f64| if fp64 { x } else { f64::from(x as f32) };
    let tol = if fp64 {
        Tolerance {
            abs: 1e-12,
            rel: 1e-10,
        }
    } else {
        Tolerance {
            abs: 5e-8,
            rel: 2e-5,
        }
    };
    for case in &CASES {
        let label = format!("{}/{backend}/adamw-step1", case.arm);
        let mut input: Input = serde_json::from_str(case.input_json).unwrap();
        let request = encode(case, &input, &input.batch);
        let output = run_program(&executable, &label, &request, &["--one-step"]);
        let text = std::str::from_utf8(&output).unwrap();
        let (before_bytes, rest) = text
            .split_once("adamw-step1 ")
            .expect("missing AdamW update");
        let baseline = run(&executable, &label, &request);
        assert_eq!(
            before_bytes.as_bytes(),
            baseline,
            "{label}: step must use the ordinary forward and backward result"
        );
        let before = parse(
            before_bytes.as_bytes(),
            &label,
            &backend,
            case,
            &input.batch,
        );
        let (state, after_bytes) = rest
            .split_once(&backend)
            .expect("missing post-update forward");
        let mut tokens = Tokens {
            rest: state.split_ascii_whitespace(),
            label: &label,
            index: 0,
        };
        let norm = tokens.finite("gradient norm");
        let clip = tokens.finite("clipping scale");
        tokens.count("updated scalar count", case.scalars);
        let mut read = || {
            (0..case.scalars)
                .map(|_| tokens.finite("AdamW state"))
                .collect::<Vec<_>>()
        };
        let (weights, first, second) = (read(), read(), read());
        assert!(tokens.rest.next().is_none());
        let mut reference = AdamW::new(
            CONFIG,
            [0; 32],
            input
                .leaves
                .iter()
                .map(|(name, leaf)| {
                    (
                        name.clone(),
                        Parameter {
                            shape: leaf.shape.clone(),
                            values: leaf.values.iter().copied().map(round).collect(),
                            decay: leaf.shape.len() == 2,
                        },
                    )
                })
                .collect(),
        )
        .unwrap();
        let mut offset = 0;
        let grads = input
            .leaves
            .iter()
            .map(|(name, leaf)| {
                let start = offset;
                offset += leaf.values.len();
                (name.clone(), before.gradients[start..offset].to_vec())
            })
            .collect();
        assert_eq!(offset, case.scalars);
        let step = reference.update(LR, &grads).unwrap();
        assert_eq!(step.step, 1);
        tol.check(format_args!("{label} norm"), norm, step.grad_norm);
        tol.check(format_args!("{label} clip"), clip, step.clipping_scale);
        assert!(
            clip < 1.0,
            "{label}: the fixture should exercise global clipping"
        );
        offset = 0;
        let mut worst = [0.0_f64; 3];
        for (name, leaf) in &mut input.leaves {
            let (m, v) = reference.moments(name).unwrap();
            for (kind, (observed, expected)) in [
                (&weights, reference.values(name).unwrap()),
                (&first, m),
                (&second, v),
            ]
            .into_iter()
            .enumerate()
            {
                for (i, &want) in expected.iter().enumerate() {
                    worst[kind] = worst[kind].max(tol.check(
                        format_args!("{label} state[{kind}] {name}[{i}]"),
                        observed[offset + i],
                        want,
                    ));
                }
            }
            let end = offset + leaf.values.len();
            leaf.values.copy_from_slice(&weights[offset..end]);
            offset = end;
        }
        let after = parse(
            format!("{backend}{after_bytes}").as_bytes(),
            &label,
            &backend,
            case,
            &input.batch,
        );
        let replay = run(&executable, &label, &encode(case, &input, &input.batch));
        let replay = parse(&replay, &label, &backend, case, &input.batch);
        assert_eq!(after.logits, replay.logits);
        assert_eq!(after.gradients, replay.gradients);
        assert_eq!(after.targets, before.targets);
        assert_eq!(after.targets, replay.targets);
        assert_eq!(after.pairs, replay.pairs);
        assert_eq!(after.mean_loss, replay.mean_loss);
        assert!(
            after.mean_loss < before.mean_loss,
            "{label}: loss did not decrease"
        );
        eprintln!(
            "{label}: {} parameters, norm={norm:.8e} clip={clip:.8e}, max_abs_errors weight={:.8e} m={:.8e} v={:.8e}, loss {:.9} -> {:.9}, exact reload parity",
            case.scalars, worst[0], worst[1], worst[2], before.mean_loss, after.mean_loss
        );
    }
}
