//! Turn observed failures of an effect prediction into a narrower domain
//! of application. No task identifier, target, or proof result enters here.
use super::{End, Mechanism};
use serde::{Deserialize, Serialize};
use std::collections::BTreeSet;

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Evidence {
    pub recipe: usize,
    pub patterns: BTreeSet<u16>,
    pub executed: usize,
    pub outcome: End,
}

impl Mechanism {
    pub(super) fn repair(&self, evidence: &[Evidence]) -> Self {
        let mut result = self.clone();
        let mut kept = vec![];
        for (i, mut recipe) in result.recipes.into_iter().enumerate() {
            let mut good = vec![];
            let mut bad = vec![];
            let mut vocabulary = BTreeSet::new();
            for e in evidence.iter().filter(|e| e.recipe == i) {
                match e.outcome {
                    End::Completed => good.push(&e.patterns),
                    End::PredictionFailed => bad.push(&e.patterns),
                    // Budget and invalidated plans are censored observations.
                    End::Interrupted | End::Stale => continue,
                }
                vocabulary.extend(e.patterns.iter().copied());
                recipe.matched_steps +=
                    e.executed - usize::from(e.outcome == End::PredictionFailed);
            }
            if good.is_empty() {
                continue;
            }
            recipe.prediction_errors = bad.len();
            // Find an invariant of the successes that explains as many
            // remaining failures as possible. Stop on indistinguishable cases.
            while !bad.is_empty() {
                let mut best = None;
                let mut covered = 0;
                for &p in &vocabulary {
                    let present = good[0].contains(&p);
                    if good.iter().any(|s| s.contains(&p) != present) {
                        continue;
                    }
                    let n = bad.iter().filter(|s| s.contains(&p) != present).count();
                    if n > covered {
                        best = Some((p, present));
                        covered = n;
                    }
                }
                let Some((p, present)) = best else { break };
                if present {
                    recipe.require.insert(p);
                } else {
                    recipe.exclude.insert(p);
                }
                bad.retain(|s| s.contains(&p) == present);
            }
            recipe.unexplained = bad.len();
            kept.push(recipe);
        }
        result.recipes = kept;
        result
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::discovery::operations::Recipe;
    #[test]
    fn learn_both_polarities_and_keep_conflicts_visible() {
        let m = Mechanism {
            criterion: Default::default(),
            recipes: vec![Recipe::default()],
        };
        let observation = |patterns: &[u16], outcome| Evidence {
            recipe: 0,
            patterns: patterns.iter().copied().collect(),
            executed: 2,
            outcome,
        };
        use End::*;
        let evidence = [
            observation(&[2, 5], Completed),
            observation(&[2], Completed),
            observation(&[2, 4], PredictionFailed),
            observation(&[5], PredictionFailed),
            observation(&[2], PredictionFailed),
            observation(&[4], Interrupted),
        ];
        assert!(m.repair(&evidence[2..]).recipes.is_empty());
        let r = &m.repair(&evidence).recipes[0];
        assert_eq!(r.require, BTreeSet::from([2]));
        assert_eq!(r.exclude, BTreeSet::from([4]));
        assert_eq!(
            (r.prediction_errors, r.unexplained, r.matched_steps),
            (3, 1, 7)
        );
    }
}
