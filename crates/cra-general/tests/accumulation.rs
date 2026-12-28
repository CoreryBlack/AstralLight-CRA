use cra_general::lm::{GeneralCraLm, TokenBatch};
use cra_general::train::{TrainConfig, Trainer};
use cra_general::{LmConfig, Mask, init_lm};

fn trainer() -> Trainer {
    let config = LmConfig::new(8, 4, 1, 2, 4).unwrap();
    let model = GeneralCraLm::new(config, init_lm(&config, 7)).unwrap();
    Trainer::new(
        model,
        TrainConfig {
            lr: 0.01,
            beta1: 0.9,
            beta2: 0.95,
            epsilon: 1e-8,
            weight_decay: 0.01,
            max_grad_norm: 1.0,
        },
    )
    .unwrap()
}

fn batch(ids: Vec<i64>, valid: Vec<bool>, rows: usize) -> TokenBatch {
    let shape = vec![rows, 4];
    TokenBatch::from_i64(shape.clone(), ids, Some(Mask::new(shape, valid).unwrap())).unwrap()
}

#[test]
fn accumulation_weights_microbatches_by_supervised_tokens() {
    let a = batch(vec![0, 1, 2, 3], vec![true, true, true, true], 1);
    let b = batch(vec![4, 5, 0, 0], vec![true, true, false, false], 1);
    let combined = batch(
        vec![0, 1, 2, 3, 4, 5, 0, 0],
        vec![true, true, true, true, true, true, false, false],
        2,
    );
    let mut accumulated = trainer();
    let mut full = trainer();
    let x = accumulated.train_accumulated([&a, &b], 0.01).unwrap();
    let y = full.train_step(&combined, 0.01).unwrap();
    assert_eq!((x.step, x.supervised), (1, 4));
    assert!((x.loss - y.loss).abs() < 1e-12);
    assert!((x.grad_norm - y.grad_norm).abs() < 1e-12);
    for (name, tensor) in accumulated.model().weights().iter() {
        let expected = full.model().weights().tensor(name).unwrap();
        for (actual, expected) in tensor.data().iter().zip(expected.data()) {
            assert!((actual - expected).abs() < 1e-12, "{name}");
        }
    }
}

#[test]
fn failed_accumulation_does_not_advance_or_change_weights() {
    let good = batch(vec![0, 1, 2, 3], vec![true; 4], 1);
    let invalid = batch(vec![0, 0, 0, 0], vec![true, false, false, false], 1);
    let mut actual = trainer();
    assert!(actual.train_accumulated([&good, &invalid], 0.01).is_err());
    assert!(actual.train_accumulated([], 0.01).is_err());
    let mut expected = trainer();
    let a = actual.train_step(&good, 0.01).unwrap();
    let b = expected.train_step(&good, 0.01).unwrap();
    assert_eq!(a.step, 1);
    assert_eq!(a.loss, b.loss);
    for (name, tensor) in actual.model().weights().iter() {
        assert_eq!(
            tensor.data(),
            expected.model().weights().tensor(name).unwrap().data()
        );
    }
}

#[test]
fn streamed_microbatches_match_borrowed_accumulation_and_stop_on_source_error() {
    let a = batch(vec![0, 1, 2, 3], vec![true; 4], 1);
    let b = batch(vec![4, 5, 0, 0], vec![true, true, false, false], 1);
    let mut borrowed = trainer();
    let mut streamed = trainer();
    let expected = borrowed.train_accumulated([&a, &b], 0.01).unwrap();
    let actual = streamed
        .train_accumulated_stream([Ok(a.clone()), Ok(b)], 0.01, false)
        .unwrap();
    assert_eq!(actual.step, expected.step);
    assert_eq!(actual.supervised, expected.supervised);
    assert_eq!(actual.loss.to_bits(), expected.loss.to_bits());
    assert_eq!(streamed.model().weights(), borrowed.model().weights());

    let mut attempts = 0;
    let source = std::iter::from_fn(|| {
        attempts += 1;
        match attempts {
            1 => Some(Ok(a.clone())),
            2 => Some(Err(cra_general::Error::Value("source failed".into()))),
            _ => panic!("source must not be polled after an error"),
        }
    });
    let before = streamed.model().weights().clone();
    assert!(
        streamed
            .train_accumulated_stream(source, 0.01, true)
            .is_err()
    );
    assert_eq!(attempts, 2);
    assert_eq!(streamed.model().weights(), &before);
    let next = streamed.train_step(&a, 0.01).unwrap();
    assert_eq!(next.step, 2, "failed source must not advance optimizer");
}
