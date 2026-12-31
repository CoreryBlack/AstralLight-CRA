//! Shared metrics for every architecture, with no task-specific output head.
use std::collections::{BTreeMap, BTreeSet};

use serde_json::{Value, json};

use super::data::{Example, LOGITS_POSITION, TARGET_POSITION, VALUE_BASE, VOCAB_SIZE};

pub fn evaluate(
    examples: &[Example],
    mut logits: impl FnMut(&Example) -> Result<Vec<f64>, String>,
) -> Result<Value, String> {
    if examples.is_empty() {
        return Err("evaluation split is empty".into());
    }
    let mut full_correct = 0usize;
    let mut conditional_correct = 0usize;
    let mut ce_sum = 0.0;
    let mut correct_probability_sum = 0.0;
    let mut groups = BTreeMap::<(usize, u8), (BTreeSet<u8>, bool)>::new();
    let mut predictions = Vec::with_capacity(examples.len());
    for example in examples {
        let row = logits(example)?;
        if row.len() != VOCAB_SIZE || row.iter().any(|x| !x.is_finite()) {
            return Err("evaluation logits are nonfinite or vocabulary shape is wrong".into());
        }
        let target = example.tokens[TARGET_POSITION] as usize;
        let full_best = (0..VOCAB_SIZE)
            .max_by(|a, b| row[*a].total_cmp(&row[*b]).then_with(|| b.cmp(a)))
            .unwrap();
        let value_best = (VALUE_BASE as usize..VALUE_BASE as usize + 4)
            .max_by(|a, b| row[*a].total_cmp(&row[*b]).then_with(|| b.cmp(a)))
            .unwrap();
        let max = row.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let partition = row.iter().map(|x| (x - max).exp()).sum::<f64>();
        let logp = row[target] - max - partition.ln();
        let correct = full_best == target;
        full_correct += usize::from(correct);
        conditional_correct += usize::from(value_best == target);
        ce_sum -= logp;
        correct_probability_sum += logp.exp();
        let group = groups
            .entry((example.mapping_id, example.cycle_order))
            .or_insert((BTreeSet::new(), true));
        if !group.0.insert(example.query_object) {
            return Err("duplicate query in mapping/order evaluation group".into());
        }
        group.1 &= correct;
        predictions.push(json!({"mapping_id":example.mapping_id,"fact_order_id":example.cycle_order,"query_object":example.query_object,"target_token":target,"predicted_token":full_best,"conditional_value_prediction":value_best,"correct_probability":logp.exp()}));
    }
    if groups.values().any(|(queries, _)| queries.len() != 4) {
        return Err("mapping/order group does not contain each query once".into());
    }
    let exact = groups.values().filter(|(_, good)| *good).count();
    let count = examples.len() as f64;
    Ok(
        json!({"sample_count":examples.len(),"full_vocabulary_top1":full_correct as f64/count,"conditional_four_values_top1":conditional_correct as f64/count,"mean_correct_probability":correct_probability_sum/count,"answer_cross_entropy":ce_sum/count,"mapping_order_groups":groups.len(),"all_four_queries_correct_fraction":exact as f64/groups.len() as f64,"prediction_position":LOGITS_POSITION,"target_position":TARGET_POSITION,"predictions":predictions}),
    )
}

/// Find two matched public prefixes differing only in two swapped value tokens.
pub fn swapped_worlds<'a>(
    train: &'a [Example],
    heldout: &'a [Example],
) -> Result<(&'a Example, &'a Example), String> {
    for a in train {
        for b in heldout {
            if a.query_object != b.query_object {
                continue;
            }
            if [1, 3, 5, 7].iter().any(|&p| a.tokens[p] != b.tokens[p]) {
                continue;
            }
            let differences: Vec<_> = [2, 4, 6, 8]
                .into_iter()
                .filter(|&p| a.tokens[p] != b.tokens[p])
                .collect();
            if differences.len() != 2 || a.tokens[TARGET_POSITION] == b.tokens[TARGET_POSITION] {
                continue;
            }
            let (i, j) = (differences[0], differences[1]);
            if a.tokens[i] == b.tokens[j] && a.tokens[j] == b.tokens[i] {
                return Ok((a, b));
            }
        }
    }
    Err("no matched opposite-target, swapped-value diagnostic pair found".into())
}

pub fn jacobian_pair(
    a: &BTreeMap<String, Vec<f64>>,
    b: &BTreeMap<String, Vec<f64>>,
) -> Result<Value, String> {
    if a.keys().ne(b.keys()) {
        return Err("Jacobian parameter maps differ".into());
    }
    let (mut aa, mut bb, mut dot, mut common, mut diff) = (0.0, 0.0, 0.0, 0.0, 0.0);
    for (name, x) in a {
        let y = &b[name];
        if x.len() != y.len() {
            return Err(format!("Jacobian length mismatch: {name}"));
        }
        for (&u, &v) in x.iter().zip(y) {
            if !u.is_finite() || !v.is_finite() {
                return Err(format!("nonfinite Jacobian: {name}"));
            }
            aa += u * u;
            bb += v * v;
            dot += u * v;
            common += ((u + v) * 0.5).powi(2);
            diff += (u - v).powi(2);
        }
    }
    let (aa, bb, common, diff) = (aa.sqrt(), bb.sqrt(), common.sqrt(), diff.sqrt());
    Ok(
        json!({"j_first_l2":aa,"j_second_l2":bb,"cosine":if aa>0.0&&bb>0.0 {Some(dot/(aa*bb))} else {None},"common_mean_l2":common,"difference_l2":diff,"difference_over_common":if common>0.0 {Some(diff/common)} else {None},"interpretation":"local parameter-space diagnostic; ratios are not invariant under model reparameterization"}),
    )
}

#[cfg(test)]
mod tests {
    use super::super::data::{Dataset, Split};
    use super::*;

    #[test]
    fn shared_metrics_and_swapped_pair_preserve_label_boundaries() {
        let data = Dataset::new();
        data.validate().unwrap();
        let uniform =
            evaluate(data.examples(Split::Holdout), |_| Ok(vec![0.0; VOCAB_SIZE])).unwrap();
        assert_eq!(uniform["full_vocabulary_top1"], 0.0);
        assert_eq!(uniform["conditional_four_values_top1"], 0.25);
        let oracle = evaluate(data.examples(Split::Holdout), |e| {
            let mut row = vec![-10.0; VOCAB_SIZE];
            row[e.tokens[TARGET_POSITION] as usize] = 10.0;
            Ok(row)
        })
        .unwrap();
        assert_eq!(oracle["full_vocabulary_top1"], 1.0);
        assert_eq!(oracle["all_four_queries_correct_fraction"], 1.0);
        let (a, b) =
            swapped_worlds(data.examples(Split::Train), data.examples(Split::Holdout)).unwrap();
        assert_ne!(a.tokens[TARGET_POSITION], b.tokens[TARGET_POSITION]);
        assert_eq!(a.tokens[LOGITS_POSITION], b.tokens[LOGITS_POSITION]);
    }
}
