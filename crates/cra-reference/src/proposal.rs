use crate::math::{dot, finite};
use crate::{Error, Matrix};

#[derive(Clone, Debug)]
pub struct PairWeights {
    pub left: Matrix,
    pub right: Matrix,
    pub query: Matrix,
    pub value: Matrix,
    pub gate: Matrix,
    pub gate_bias: f64,
    pub shortlist: usize,
    pub max_pairs: usize,
}

#[derive(Debug)]
pub(crate) struct ProjectedToken {
    pub index: usize,
    pub key: Vec<f64>,
    pub value: Vec<f64>,
    pub left: Vec<f64>,
    pub right: Vec<f64>,
}

/// Reference proposal: retrieve each role separately, then rank the crossed
/// shortlist by the two ranks. Only the already-legal prefix is accessible.
pub(crate) fn propose(
    prefix: &[ProjectedToken],
    query: &[f64],
    weights: &PairWeights,
) -> Result<Vec<(usize, usize)>, Error> {
    let left = ranked_role(prefix, query, weights.shortlist, |token| &token.left)?;
    let right = ranked_role(prefix, query, weights.shortlist, |token| &token.right)?;
    let mut pairs = Vec::new();
    // Increasing rank sum, then left rank. Unique endpoints within each list
    // make ordered pairs unique. Self-pairs are excluded in this proposal.
    for rank_sum in 0..left.len().saturating_add(right.len()).saturating_sub(1) {
        let first = (rank_sum + 1).saturating_sub(right.len());
        let last = left.len().min(rank_sum + 1);
        for left_rank in first..last {
            let i = left[left_rank];
            let j = right[rank_sum - left_rank];
            if i != j {
                pairs.push((i, j));
                if pairs.len() == weights.max_pairs {
                    return Ok(pairs);
                }
            }
        }
    }
    Ok(pairs)
}

fn ranked_role(
    prefix: &[ProjectedToken],
    query: &[f64],
    limit: usize,
    endpoint: impl Fn(&ProjectedToken) -> &[f64],
) -> Result<Vec<usize>, Error> {
    let mut scores = prefix
        .iter()
        .enumerate()
        .map(|(ordinal, token)| (ordinal, dot(query, endpoint(token))))
        .collect::<Vec<_>>();
    for &(_, score) in &scores {
        finite(&[score], "endpoint proposal score")?;
    }
    scores.sort_unstable_by(
        |(i, a), (j, b)| {
            if a == b { i.cmp(j) } else { b.total_cmp(a) }
        },
    );
    Ok(scores.into_iter().take(limit).map(|(i, _)| i).collect())
}
