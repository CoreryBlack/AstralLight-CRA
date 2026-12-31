use cra_general::core::{Batch, GeneralCra};
use cra_general::lm::{GeneralCraLm, TokenBatch};
use cra_general::train::{TrainConfig, Trainer};
use cra_general::{CoreConfig, LmConfig, Mask, Tensor, init_core, init_lm};

const TOKENS: usize = 6;
const SLOTS: usize = 3;
const PAIR_CAP: usize = TOKENS * TOKENS + 4;
const VOCAB: usize = 11;

fn zero_pair_score_projections(weights: &mut cra_general::Weights, prefix: &str) {
    for name in [
        "pair_query_x.weight",
        "pair_query_state.weight",
        "pair_left_address.weight",
        "pair_right_address.weight",
    ] {
        let tensor = weights
            .tensor_mut(&format!("{prefix}{name}"))
            .expect("pair score projection exists");
        tensor.data_mut().fill(0.0);
    }
}

fn sparse_batch(mask_rows: [[bool; TOKENS]; 2], offset: usize) -> TokenBatch {
    let shape = vec![2, TOKENS];
    let ids = (0..2 * TOKENS)
        .map(|index| ((index * 3 + offset) % VOCAB) as i64)
        .collect();
    let valid = mask_rows.into_iter().flatten().collect();
    TokenBatch::from_i64(shape.clone(), ids, Some(Mask::new(shape, valid).unwrap())).unwrap()
}

fn train_config() -> TrainConfig {
    TrainConfig {
        lr: 0.002,
        beta1: 0.9,
        beta2: 0.95,
        epsilon: 1e-8,
        weight_decay: 0.01,
        max_grad_norm: 1.0,
    }
}

fn trainers(seed: u64, tied_pair_scores: bool) -> (Trainer, Trainer) {
    let config = LmConfig::new(VOCAB, 5, SLOTS, PAIR_CAP, TOKENS).unwrap();
    let mut weights = init_lm(&config, seed);
    if tied_pair_scores {
        zero_pair_score_projections(&mut weights, "core.");
    }
    let standard = GeneralCraLm::new(config, weights.clone()).unwrap();
    let streamed = GeneralCraLm::new(config, weights).unwrap();
    (
        Trainer::new(standard, train_config()).unwrap(),
        Trainer::new(streamed, train_config()).unwrap(),
    )
}

fn assert_weights_equal(left: &Trainer, right: &Trainer, context: &str) {
    for (name, tensor) in left.model().weights().iter() {
        assert_eq!(
            tensor,
            right.model().weights().tensor(name).unwrap(),
            "{context}, parameter {name}"
        );
    }
}

#[test]
fn multi_step_low_memory_training_matches_sparse_batches_across_seeds() {
    assert!(PAIR_CAP > TOKENS * TOKENS);
    let batches = [
        sparse_batch(
            [
                [true, false, true, true, true, true],
                [true, true, false, false, true, true],
            ],
            1,
        ),
        sparse_batch(
            [
                [true, true, false, true, true, false],
                [false, true, true, true, false, true],
            ],
            4,
        ),
        sparse_batch(
            [
                [true, true, true, false, true, true],
                [true, false, true, true, true, false],
            ],
            7,
        ),
    ];

    for seed in [3, 29, 101] {
        let (mut standard, mut low_memory) = trainers(seed, false);
        for step in 0..9 {
            let batch = &batches[step % batches.len()];
            let expected = standard.train_step(batch, train_config().lr).unwrap();
            let actual = low_memory
                .train_step_low_memory(batch, train_config().lr)
                .unwrap();
            assert_eq!(expected, actual, "seed {seed}, step {}", step + 1);
            assert_weights_equal(
                &standard,
                &low_memory,
                &format!("seed {seed}, step {}", step + 1),
            );
        }
    }
}

#[test]
fn tied_pair_scores_keep_stable_flat_index_order_in_low_memory_training() {
    let config = CoreConfig::new(3, 4, SLOTS, PAIR_CAP, TOKENS).unwrap();
    let mut weights = init_core(&config, 73);
    zero_pair_score_projections(&mut weights, "");
    let core = GeneralCra::new(config, weights).unwrap();
    let input = Tensor::from_vec(
        vec![1, TOKENS, 3],
        (0..TOKENS * 3)
            .map(|index| (index as f64 - 7.0) / 13.0)
            .collect(),
    )
    .unwrap();
    let mask = Mask::new(vec![1, TOKENS], vec![true; TOKENS]).unwrap();
    let batch = Batch::new(input, Some(mask));
    let standard = core.forward(&batch, true).unwrap();
    let low_memory = core.forward_low_memory(&batch, true).unwrap();

    assert!(
        standard
            .value("pair_scores")
            .unwrap()
            .data()
            .iter()
            .all(|&score| score == 0.0)
    );
    assert_eq!(standard.selection(), low_memory.selection());
    let trace = standard.selection();
    assert_eq!(trace.shape, vec![1, TOKENS, SLOTS, TOKENS * TOKENS]);
    assert_eq!(trace.k, TOKENS * TOKENS);

    for target in 0..TOKENS {
        let valid_pairs: Vec<u32> = (0..TOKENS)
            .flat_map(|left| {
                (0..TOKENS).filter_map(move |right| {
                    (left < target && right < target && left != right)
                        .then_some((left * TOKENS + right) as u32)
                })
            })
            .collect();
        let invalid_pairs: Vec<u32> = (0..TOKENS * TOKENS)
            .map(|pair| pair as u32)
            .filter(|pair| !valid_pairs.contains(pair))
            .collect();
        let expected_indices: Vec<u32> =
            valid_pairs.iter().chain(&invalid_pairs).copied().collect();
        let mut expected_valid = vec![true; valid_pairs.len()];
        expected_valid.resize(TOKENS * TOKENS, false);
        let expected_weight = if valid_pairs.is_empty() {
            0.0
        } else {
            1.0 / valid_pairs.len() as f64
        };

        for slot in 0..SLOTS {
            let start = (target * SLOTS + slot) * TOKENS * TOKENS;
            let end = start + TOKENS * TOKENS;
            assert_eq!(&trace.indices[start..end], expected_indices);
            assert_eq!(&trace.valid[start..end], expected_valid);
            for (rank, &weight) in trace.weights[start..end].iter().enumerate() {
                assert_eq!(
                    weight,
                    if expected_valid[rank] {
                        expected_weight
                    } else {
                        0.0
                    },
                    "target {target}, slot {slot}, rank {rank}"
                );
            }
        }
    }

    // The same tied-score setup exercises several optimizer updates through
    // the LM's internal training-only low-memory graph.
    let tied_batch = sparse_batch(
        [
            [true, true, true, true, true, true],
            [true, false, true, true, true, true],
        ],
        2,
    );
    let (mut standard, mut low_memory) = trainers(73, true);
    let initial = standard.model().forward(&tied_batch).unwrap();
    assert!(
        initial
            .value("core.pair_scores")
            .unwrap()
            .data()
            .iter()
            .all(|&score| score == 0.0)
    );
    assert!(
        initial
            .value("core.selected_scores")
            .unwrap()
            .data()
            .iter()
            .all(|&score| score == 0.0)
    );

    for step in 0..4 {
        let expected = standard.train_step(&tied_batch, train_config().lr).unwrap();
        let actual = low_memory
            .train_step_low_memory(&tied_batch, train_config().lr)
            .unwrap();
        assert_eq!(expected, actual, "tied-score step {}", step + 1);
        assert_weights_equal(
            &standard,
            &low_memory,
            &format!("tied-score step {}", step + 1),
        );
    }
}
