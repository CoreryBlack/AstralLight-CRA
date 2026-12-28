//! Scalar f64 fixed-pool selector contract; not a full CRA block or cache oracle.

pub type Pair = (usize, usize);

pub struct Selection {
    pub pairs: Vec<Pair>,
    pub weights: Vec<f64>,
    pub output: Vec<f64>,
}

pub fn pair_pool(left: &[f64], right: &[f64], shortlist: usize) -> Vec<Pair> {
    assert_eq!(left.len(), right.len());
    fn ranked(scores: &[f64], count: usize) -> Vec<usize> {
        assert!(scores.iter().all(|x| x.is_finite()));
        let mut order: Vec<_> = (0..scores.len()).collect();
        order.sort_by(|&a, &b| scores[b].partial_cmp(&scores[a]).unwrap());
        order.truncate(count);
        order
    }
    let a = ranked(left, shortlist);
    let b = ranked(right, shortlist);
    let mut ranked_pairs = Vec::new();
    for (i, &position_a) in a.iter().enumerate() {
        for (j, &position_b) in b.iter().enumerate() {
            if position_a != position_b {
                ranked_pairs.push((i + j, i, (position_a, position_b)));
            }
        }
    }
    ranked_pairs.sort_unstable();
    ranked_pairs.into_iter().map(|(_, _, pair)| pair).collect()
}

pub fn select(
    pairs: &[Pair],
    proposal: &[f64],
    read: &[f64],
    values: &[Vec<f64>],
    width: usize,
    count: usize,
    strength: f64,
) -> Selection {
    assert!(strength.is_finite() && strength >= 0.0);
    assert!(
        pairs
            .iter()
            .copied()
            .collect::<std::collections::BTreeSet<_>>()
            .len()
            == pairs.len()
    );
    assert!(pairs.iter().all(|&(i, j)| i != j));
    assert_eq!(pairs.len(), proposal.len());
    assert_eq!(pairs.len(), read.len());
    assert_eq!(pairs.len(), values.len());
    assert!(proposal.iter().chain(read).all(|x| x.is_finite()));
    assert!(values.iter().all(|row| row.len() == width));
    let order: Vec<usize> = (0..count.min(pairs.len())).collect();
    let logits: Vec<_> = order
        .iter()
        .map(|&i| read[i] + strength * proposal[i])
        .collect();
    let peak = logits.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let masses: Vec<_> = logits.iter().map(|z| (z - peak).exp()).collect();
    let mass_sum: f64 = masses.iter().sum();
    let weights: Vec<_> = masses.iter().map(|mass| mass / mass_sum).collect();
    let mut output = vec![0.0; width];
    for (&i, &w) in order.iter().zip(&weights) {
        for (out, value) in output.iter_mut().zip(&values[i]) {
            *out += w * value;
        }
    }
    Selection {
        pairs: order.iter().map(|&i| pairs[i]).collect(),
        weights,
        output,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn analytic_fixed_pool_fixture() {
        let pairs = [(0, 1), (0, 2), (1, 2)];
        let p = [2_f64.ln(), 0.0, -3.0];
        let reads = [0.0; 3];
        let values = [vec![3.0, 0.0], vec![0.0, 3.0], vec![7.0, 7.0]];
        let observed = select(&pairs, &p, &reads, &values, 2, 2, 1.0);
        assert_eq!(observed.pairs, pairs[..2]);
        assert!((observed.weights[0] - 2.0 / 3.0).abs() < 1e-15);
        assert_eq!(observed.output, [2.0, 1.0]);
        assert_eq!(
            select(&pairs, &p, &reads, &values, 2, 2, 0.0).output,
            [1.5; 2]
        );
        assert_eq!(
            select(&pairs, &p, &reads, &values, 2, 0, 1.0).output,
            [0.0; 2]
        );
    }

    #[test]
    fn exact_ties_keep_lexicographic_endpoint_order() {
        assert_eq!(
            pair_pool(&[-0.0, 0.0, 0.0], &[0.0; 3], 3),
            [(0, 1), (1, 0), (0, 2), (2, 0), (1, 2), (2, 1)]
        );
        assert!(pair_pool(&[0.0], &[0.0], 3).is_empty());
    }

    #[test]
    fn continuous_score_never_reorders_hard_support() {
        let pairs = pair_pool(&[3.0, 2.0, 1.0], &[3.0, 2.0, 1.0], 3);
        let values = vec![vec![1.0]; pairs.len()];
        let selected = select(
            &pairs,
            &[0.0, 0.0, 10.0, 20.0, 35.0, 50.0],
            &[0.0; 6],
            &values,
            1,
            2,
            1.0,
        );
        assert_eq!(selected.pairs, [(0, 1), (1, 0)]);
    }
}
