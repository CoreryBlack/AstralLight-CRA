use crate::head::Position;
use crate::proposal::{ProjectedToken, propose};
use crate::*;

fn matrix(rows: usize, cols: usize, coefficients: &[f64]) -> Matrix {
    Matrix::new(rows, cols, coefficients.to_vec()).unwrap()
}

fn zeros(rows: usize, cols: usize) -> Matrix {
    Matrix::new(rows, cols, vec![0.0; rows * cols]).unwrap()
}

fn valid(segment: u32, activation: &[f64]) -> Token {
    Token::Valid {
        segment,
        activation: activation.to_vec(),
    }
}

fn close(actual: f64, expected: f64, tolerance: f64) {
    assert!(
        (actual - expected).abs() <= tolerance,
        "actual {actual}, expected {expected}, tolerance {tolerance}"
    );
}

fn fixed(rounds: usize, head: HeadWeights) -> FixedLayer {
    FixedLayer::new(
        FixedConfig {
            rounds,
            rope_base: None,
        },
        vec![head],
        matrix(3, 1, &[1.0, 0.0, 0.0]),
    )
    .unwrap()
}

fn scalar_head(write_delta: f64) -> HeadWeights {
    HeadWeights {
        query: zeros(1, 3),
        key: matrix(1, 3, &[1.0, 0.0, 0.0]),
        value: matrix(1, 3, &[0.0, 1.0, 0.0]),
        state_query: matrix(1, 1, &[1.0]),
        init: zeros(1, 3),
        slot_ids: vec![vec![0.0]],
        pair: Some(PairWeights {
            left: matrix(1, 1, &[1.0]),
            right: matrix(1, 1, &[-1.0]),
            query: matrix(1, 4, &[0.0, 0.0, 1.0, 0.0]),
            value: matrix(1, 3, &[0.0, 0.0, 1.0]),
            gate: zeros(1, 4),
            gate_bias: 0.0,
            shortlist: 1,
            max_pairs: 1,
        }),
        write: WriteWeights {
            gate: zeros(1, 5),
            gate_bias: vec![0.0],
            delta: matrix(1, 1, &[write_delta]),
        },
        pool: PoolWeights {
            input: matrix(1, 3, &[0.0, 0.0, 1.0]),
            state: matrix(1, 1, &[1.0]),
        },
    }
}

const TOY: [[f64; 3]; 3] = [[-1.0, 0.0, 0.0], [0.0, 0.0, 0.0], [1.0, 1.0, 1.0]];
const TOY_WRITE_DELTA: f64 = 3.2 * std::f64::consts::LN_2;

fn toy_tokens() -> Vec<Token> {
    TOY.iter().map(|u| valid(0, u)).collect()
}

fn toy_keys(head: &HeadWeights) -> Vec<ProjectedToken> {
    TOY.iter()
        .enumerate()
        .map(|(i, u)| head.project(u, i, i, None).unwrap())
        .collect()
}

fn toy_position(prefix: &[ProjectedToken]) -> Position<'_> {
    Position {
        activation: &TOY[2],
        prefix,
        base_query: vec![0.0],
        rope_base: None,
    }
}

fn paper_reads(write_delta: f64) -> [ReadTrace; 2] {
    let head = scalar_head(write_delta);
    let prefix = toy_keys(&head);
    let position = toy_position(&prefix);
    let mut slot = head.initialize(position.activation).unwrap().remove(0);
    let bias = [std::f64::consts::LN_2, 0.0, 0.0];
    std::array::from_fn(|_| {
        head.update(&position, &mut slot, true, Some(&bias))
            .unwrap()
            .unwrap()
    })
}

#[test]
fn v01_single_slot_one_round_matches_independent_causal_mha_with_rope() {
    fn base_head(value: [f64; 2]) -> HeadWeights {
        HeadWeights {
            query: matrix(2, 2, &[1.0, 0.0, 0.0, 1.0]),
            key: matrix(2, 2, &[1.0, 0.0, 0.0, 1.0]),
            value: matrix(1, 2, &value),
            state_query: zeros(2, 1),
            init: matrix(1, 2, &[2.0, -1.0]),
            slot_ids: vec![vec![2.0]],
            pair: None,
            write: WriteWeights {
                gate: zeros(1, 4),
                gate_bias: vec![0.0],
                delta: matrix(1, 1, &[3.0]),
            },
            pool: PoolWeights {
                input: matrix(1, 2, &[0.5, 1.0]),
                state: matrix(1, 1, &[0.75]),
            },
        }
    }
    let layer = FixedLayer::new(
        FixedConfig {
            rounds: 1,
            rope_base: Some(10_000.0),
        },
        vec![base_head([1.0, 0.0]), base_head([0.0, 1.0])],
        matrix(2, 2, &[0.5, 1.0, -1.0, 0.25]),
    )
    .unwrap();
    let input = [[1.0, -0.5], [0.25, 2.0], [-1.0, 0.75]];
    let sample = input.iter().map(|u| valid(0, u)).collect::<Vec<_>>();
    let actual = layer.forward(&[&sample]).unwrap();
    for (t, q) in input.iter().enumerate() {
        // For one rotary pair, the relative-angle identity is independent of
        // the implementation's absolute query/key rotations.
        let mut sums = [0.0f64; 2];
        let mut partition = 0.0;
        for (i, k) in input[..=t].iter().enumerate() {
            let relative = i as f64 - t as f64;
            let score = ((q[0] * k[0] + q[1] * k[1]) * relative.cos()
                + (q[1] * k[0] - q[0] * k[1]) * relative.sin())
                / 2.0_f64.sqrt();
            let weight = score.exp();
            partition += weight;
            sums[0] += weight * k[0];
            sums[1] += weight * k[1];
        }
        let expected = [
            (0.5 * sums[0] + sums[1]) / partition,
            (-sums[0] + 0.25 * sums[1]) / partition,
        ];
        for (&got, want) in actual[0].tokens[t].increment.iter().zip(expected) {
            close(got, want, 2e-15);
        }
        for trace in &actual[0].tokens[t].heads {
            assert_eq!(trace.pool_weights, [1.0]);
            assert_eq!(trace.rounds[0][0].mix_gate, 0.0);
        }
    }
}

#[test]
fn v02_paper_two_round_read_changes() {
    let [first, second] = paper_reads(TOY_WRITE_DELTA);
    assert_eq!(first.pairs, [(2, 0)]);
    assert_eq!(first.pair_weights, [1.0]);
    assert_eq!(first.mix_gate, 0.5);
    for (got, want) in first.position_weights.into_iter().zip([0.5, 0.25, 0.25]) {
        close(got, want, 1e-14);
    }
    for (got, want) in second.position_weights.into_iter().zip([0.25, 0.25, 0.5]) {
        close(got, want, 1e-14);
    }
    close(first.state_after[0], std::f64::consts::LN_2, 1e-14);
    close(first.mixed_read[0], 0.625, 1e-14);
    close(second.mixed_read[0], 0.750, 1e-14);
}

#[test]
fn v03_zero_write_preserves_read() {
    let [first, second] = paper_reads(0.0);
    assert_eq!(first, second);
    close(second.mixed_read[0], 0.625, 1e-14);
}

#[test]
fn v04_future_does_not_change_prefix_outputs_or_candidate_traces() {
    let mut head = scalar_head(TOY_WRITE_DELTA);
    head.slot_ids = vec![vec![0.0], vec![0.25], vec![-0.25]];
    let pair = head.pair.as_mut().unwrap();
    pair.query = matrix(1, 4, &[0.0, 0.0, 1.0, 0.35]);
    pair.gate = matrix(1, 4, &[0.05, -0.1, 0.2, 0.2]);
    pair.shortlist = 2;
    pair.max_pairs = 3;
    let model = fixed(2, head);
    let prefix = toy_tokens();
    let mut first = prefix.clone();
    first.push(valid(0, &[1e6, 4.0, 1.0]));
    let mut second = prefix.clone();
    second.extend([valid(0, &[-1e6, -4.0, -1.0]), valid(0, &[2e6, 5.0, 2.0])]);
    let expected = model.forward(&[&prefix]).unwrap();
    let actual = model.forward(&[&first, &second]).unwrap();
    for sample in &actual {
        assert_eq!(&sample.tokens[..prefix.len()], &expected[0].tokens);
        for (t, token) in sample.tokens.iter().take(prefix.len()).enumerate() {
            for round in &token.heads[0].rounds {
                assert_eq!(round.len(), 3);
                for slot in round {
                    assert!(slot.pairs.iter().all(|&(i, j)| i <= t && j <= t && i != j));
                }
            }
        }
    }
    assert!(!actual[0].tokens[2].heads[0].rounds[1][0].pairs.is_empty());
    assert_ne!(actual[0].tokens[3].increment, actual[1].tokens[3].increment);
}

#[test]
fn v05_partial_two_round_write_derivative_matches_centered_difference() {
    let epsilon = 1e-5;
    let at = |delta| paper_reads(delta)[1].mixed_read[0];
    let numeric = (at(TOY_WRITE_DELTA + epsilon) - at(TOY_WRITE_DELTA - epsilon)) / (2.0 * epsilon);
    // Branch mixture × ds/dq × dq/dWz. In round two E[k] = 1/4.
    let analytic = 0.5 * (0.5 * (1.0 - 0.25)) * (0.5 * 0.625);
    close(numeric, analytic, 1e-10);
}

#[test]
fn v06_padding_and_empty_pair_pool_do_not_read_other_segments_or_samples() {
    let mut head = scalar_head(TOY_WRITE_DELTA);
    let pair = head.pair.as_mut().unwrap();
    pair.shortlist = 2;
    pair.max_pairs = 4;
    let layer = fixed(2, head);
    let first = [
        valid(7, &TOY[0]),
        Token::Padding,
        valid(9, &[900.0, 900.0, 1.0]),
        valid(7, &TOY[2]),
    ];
    let second = [valid(7, &TOY[2]), Token::Padding];
    let all_pad = [Token::Padding, Token::Padding];
    let output = layer.forward(&[&first, &second, &all_pad]).unwrap();
    for token in [
        &output[0].tokens[1],
        &output[1].tokens[1],
        &output[2].tokens[0],
        &output[2].tokens[1],
    ] {
        assert_eq!(token.increment, [0.0; 3]);
        assert!(token.heads.is_empty());
    }
    assert_eq!(output[2].shared_kv_projections, [0]);
    for (s, t, value) in [(0, 0, 0.0), (0, 2, 900.0), (1, 0, 1.0)] {
        let token = &output[s].tokens[t];
        assert_eq!(token.increment, [value, 0.0, 0.0]);
        for round in &token.heads[0].rounds {
            let trace = &round[0];
            assert_eq!(trace.positions, [t]);
            assert_eq!(trace.position_weights, [1.0]);
            assert!(trace.pairs.is_empty());
            assert!(trace.pair_weights.is_empty());
            assert_eq!(trace.mix_gate, 0.0);
        }
    }
    for round in &output[0].tokens[3].heads[0].rounds {
        assert_eq!(round[0].positions, [0, 3]);
        assert_eq!(round[0].pairs, [(3, 0), (0, 3)]);
    }
}

#[test]
fn fixed_cache_matches_every_pair_read_and_write_in_the_packed_prefix() {
    let mut head = scalar_head(TOY_WRITE_DELTA);
    head.slot_ids = vec![vec![0.0], vec![0.3], vec![-0.3]];
    let layer = fixed(2, head);
    let first = [
        valid(2, &TOY[0]),
        Token::Padding,
        valid(7, &TOY[2]),
        valid(2, &TOY[1]),
        valid(2, &TOY[2]),
        Token::Padding,
    ];
    let full = layer.forward(&[&first]).unwrap().pop().unwrap();
    let increments = layer.forward_increments(&first).unwrap();
    assert!(layer.forward_increments(&[]).unwrap().is_empty());
    assert_eq!(
        increments,
        full.tokens
            .iter()
            .map(|t| t.increment.clone())
            .collect::<Vec<_>>()
    );
    let mut stream = layer.stream(first.len()).unwrap();
    let mut valid_rows = 0;
    assert!(layer.stream(0).is_err());
    assert!(stream.push(Some((2, &[f64::NAN; 3]))).is_err());
    assert!(stream.push(Some((2, &[1.0]))).is_err());
    for (token, expected) in first.iter().zip(full.tokens) {
        let input = match token {
            Token::Padding => None,
            Token::Valid {
                segment,
                activation,
            } => Some((*segment, activation.as_slice())),
        };
        valid_rows += usize::from(input.is_some());
        assert_eq!(stream.push(input).unwrap(), expected);
        assert_eq!(stream.cached_rows_per_head(), [valid_rows]);
    }
    assert_eq!(stream.cached_rows_per_head(), full.shared_kv_projections);
    assert!(stream.push(None).is_err());
}

#[test]
fn v07_cpu_shared_kv_projection_count_does_not_scale_with_rounds_or_slots() {
    let input = toy_tokens();
    let mut more = scalar_head(TOY_WRITE_DELTA);
    more.slot_ids = vec![vec![0.0], vec![0.3], vec![-0.3]];
    let one = fixed(1, scalar_head(TOY_WRITE_DELTA))
        .forward(&[&input])
        .unwrap();
    let two = fixed(2, more).forward(&[&input]).unwrap();
    assert_eq!(one[0].shared_kv_projections, [input.len()]);
    assert_eq!(two[0].shared_kv_projections, one[0].shared_kv_projections);
    assert_eq!(
        two[0].tokens[2].heads[0]
            .rounds
            .iter()
            .map(Vec::len)
            .sum::<usize>(),
        6
    );
}

#[test]
fn v08_inactive_slot_keeps_state_and_latest_read_used_by_pool() {
    let mut head = scalar_head(TOY_WRITE_DELTA);
    head.slot_ids.push(vec![0.5_f64.atanh()]);
    let prefix = toy_keys(&head);
    let position = toy_position(&prefix);
    let mut slots = head.initialize(position.activation).unwrap();
    for slot in &mut slots {
        head.update(&position, slot, true, None).unwrap();
    }
    let held = slots[1].clone();
    let previous = slots[0].clone();
    head.update(&position, &mut slots[0], true, None).unwrap();
    assert!(
        head.update(&position, &mut slots[1], false, None)
            .unwrap()
            .is_none()
    );
    assert_ne!(slots[0].latest_read, previous.latest_read);
    assert_eq!(slots[1], held);
    let (weights, pooled) = head.pool(position.activation, &slots).unwrap();
    let held_weight = 1.0 / (1.0 + (slots[0].state[0] - held.state[0]).exp());
    let active_read = slots[0].latest_read.as_ref().unwrap()[0];
    let held_read = held.latest_read.unwrap()[0];
    close(weights[1], held_weight, 2e-15);
    close(
        pooled[0],
        (1.0 - held_weight) * active_read + held_weight * held_read,
        2e-15,
    );
    assert!((pooled[0] - (1.0 - held_weight) * active_read).abs() > 0.1);
}

#[test]
fn pair_reranking_uses_ordered_interactions_and_a_separate_softmax() {
    fn read(query: f64) -> ReadTrace {
        let mut head = scalar_head(0.0);
        let pair = head.pair.as_mut().unwrap();
        pair.shortlist = 3;
        pair.max_pairs = 2;
        pair.query = matrix(1, 4, &[0.0, 0.0, query, 0.0]);
        fixed(1, head).forward(&[&toy_tokens()]).unwrap()[0].tokens[2].heads[0].rounds[0][0].clone()
    }
    let trace = read(1.0);
    assert_eq!(trace.pairs, [(2, 0), (2, 1)]);
    for weight in trace.position_weights {
        close(weight, 1.0 / 3.0, 1e-14);
    }
    let p = std::f64::consts::E / (1.0 + std::f64::consts::E);
    close(trace.pair_weights[0], p, 1e-14);
    close(trace.pair_weights[1], 1.0 - p, 1e-14);
    close(trace.mixed_read[0], 1.0 / 6.0 + p / 2.0, 1e-14);
    let epsilon = 1e-5;
    let plus = read(1.0 + epsilon);
    let minus = read(1.0 - epsilon);
    assert_eq!(plus.pairs, minus.pairs);
    close(
        (plus.mixed_read[0] - minus.mixed_read[0]) / (2.0 * epsilon),
        0.5 * p * (1.0 - p),
        1e-10,
    );
}

#[test]
fn pair_proposal_ties_are_stable_and_the_cap_counts_unique_ordered_pairs() {
    let mut head = scalar_head(0.0);
    let pair = head.pair.as_mut().unwrap();
    pair.shortlist = 3;
    pair.max_pairs = 3;
    let prefix = toy_keys(&head);
    let pairs = propose(&prefix, &[0.0], head.pair.as_ref().unwrap()).unwrap();
    assert_eq!(pairs, [(0, 1), (1, 0), (0, 2)]);
}

#[test]
fn malformed_inputs_and_shapes_are_rejected_before_forward() {
    let model = fixed(2, scalar_head(TOY_WRITE_DELTA));
    assert_eq!(
        model.forward(&[&[valid(0, &[1.0])]]),
        Err(Error::Shape("normalized activation"))
    );
    assert_eq!(
        model.forward(&[&[valid(0, &[1.0, f64::NAN, 0.0])]]),
        Err(Error::NonFinite("normalized activation"))
    );
    let mut malformed = scalar_head(1.0);
    malformed.state_query = zeros(1, 2);
    assert!(matches!(
        FixedLayer::new(
            FixedConfig {
                rounds: 2,
                rope_base: None
            },
            vec![malformed],
            zeros(3, 1)
        ),
        Err(Error::Shape("state query"))
    ));
}
