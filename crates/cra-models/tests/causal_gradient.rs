use cra_models::{CausalTargets, Input};

#[test]
fn mean_loss_gradient_matches_all_logit_coordinates() {
    let token = |token, segment| Some(Input { token, segment });
    let a = [
        token(0, 3),
        None,
        token(2, 4),
        token(1, 3),
        token(0, 4),
        token(2, 3),
    ];
    let b = [token(2, 3), token(1, 3)];
    let targets = CausalTargets::new(&[&a, &b], 3).unwrap();
    let mut logits = targets
        .labels()
        .iter()
        .enumerate()
        .map(|(sample, labels)| {
            (0..labels.len())
                .map(|row| {
                    (0..3)
                        .map(|col| ((sample * 17 + row * 7 + col * 11) as f64 * 0.23).sin())
                        .collect()
                })
                .collect::<Vec<Vec<_>>>()
        })
        .collect::<Vec<_>>();
    let (loss, grad) = targets.loss_and_gradient(&logits).unwrap();
    assert_eq!(loss.supervised_tokens, 4);
    assert_eq!(
        loss.nll_sum.to_bits(),
        targets.loss(&logits).unwrap().nll_sum.to_bits()
    );
    let step = 1e-5;
    for (sample, rows) in grad.iter().enumerate() {
        for (row, cols) in rows.iter().enumerate() {
            assert!(cols.iter().sum::<f64>().abs() < 1e-15);
            for (col, &analytic) in cols.iter().enumerate() {
                let x = logits[sample][row][col];
                logits[sample][row][col] = x + step;
                let plus = targets.loss(&logits).unwrap().mean();
                logits[sample][row][col] = x - step;
                let minus = targets.loss(&logits).unwrap().mean();
                logits[sample][row][col] = x;
                assert!(
                    (analytic - (plus - minus) / (2.0 * step)).abs() < 2e-10,
                    "sample {sample}, row {row}, logit {col}"
                );
                if targets.labels()[sample][row].is_none() {
                    assert_eq!(analytic.to_bits(), 0);
                }
            }
        }
    }
    logits[0][1][0] = f64::NAN;
    assert!(targets.loss_and_gradient(&logits).is_err());
}

#[test]
fn confident_target_retains_the_small_negative_cotangent() {
    let targets = CausalTargets::new(
        &[&[
            Some(Input {
                token: 0,
                segment: 2,
            }),
            Some(Input {
                token: 2,
                segment: 2,
            }),
        ]],
        3,
    )
    .unwrap();
    let (_, g) = targets
        .loss_and_gradient(&[vec![vec![0.0, 0.0, 50.0], vec![0.0; 3]]])
        .unwrap();
    let tail = (-50.0_f64).exp();
    assert_eq!(g[0][0], [tail, tail, -2.0 * tail]);
}
