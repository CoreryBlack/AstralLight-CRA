//! A bounded, discrete proposal and verification layer over the learned
//! relation reader. Public examples describe the goal in separate worlds.
//! No query answer or ordered operation list enters search.
use super::Knowledge;
use crate::{
    Error, Result, Tensor,
    relation::{CompiledReader, RelationBatch},
};
use std::collections::BTreeMap;

/// One public demonstration. Fact keys [F,V+R], values [F,V]. The start
/// and end states are public, the intermediate steps are not.
pub struct Example {
    pub keys: Tensor,
    pub values: Tensor,
    pub start: usize,
    pub end: usize,
}

#[derive(Clone, Copy, Debug)]
pub struct Budget {
    pub trials: usize,
    /// Total relation hops on public examples. Executing an accepted plan
    /// on the actual query is accounted for separately.
    pub hops: usize,
}

#[derive(Clone, Copy, Debug)]
pub enum Search {
    /// First verified hypothesis in order of learned compatibility.
    Ranked(Budget),
    /// Generate only assignments tied for maximum cue support. An unknown
    /// cue allows any primitive, including identity. Never relax a learned
    /// preference just to force a path through failed checks.
    Plausible(Budget),
    /// Start with the tied proposals. If these fail, relax the cue
    /// preferences in descending score order, without retrying rejected plans.
    Recover(Budget),
    /// Same checks and limits, shortest path first without learned priors.
    Shortest(Budget),
    /// Uniform random order without replacement, for matched-budget controls.
    Random(Budget, u64),
    /// Check every candidate and retain the highest-ranked passing one.
    Exhaustive,
}

#[derive(Default, Debug)]
pub struct Report {
    /// None means abstention. Some(empty) is a verified identity operation.
    pub plan: Option<Plan>,
    pub proposals: usize,
    pub trials: usize,
    pub checks: usize,
    pub hops: usize,
    pub exhausted: bool,
    pub widened: bool,
}

#[derive(Debug)]
pub struct Plan {
    relations: Vec<usize>,
    steps: Vec<Tensor>,
}
impl Plan {
    pub fn relations(&self) -> &[usize] {
        &self.relations
    }
    /// Merge a single most likely starting state into the byte distribution.
    /// Identity is a strict no-op. Returns actual final reader hops.
    pub fn merge(
        &self,
        reader: &CompiledReader,
        alphabet: &[u8],
        keys: &Tensor,
        values: &Tensor,
        logits: &mut [f64],
    ) -> Result<usize> {
        if self.steps.is_empty() {
            return Ok(0);
        }
        let bank = Knowledge {
            reader,
            alphabet,
            keys,
            values,
            steps: &self.steps,
        };
        // There are at most 256 distinct byte states.
        bank.merge(logits, 1. / 256.)?;
        Ok(self.steps.len())
    }
}

struct Candidate {
    plan: Plan,
    // Unique assignments of unordered cues to operations, including no-op.
    assignments: Vec<Vec<usize>>,
}

/// One cue can denote one relation or identity. The learned compatibility
/// scores come from final-state correctness on single-cue training tasks.
/// Composition is tested without any multi-step training targets.
pub struct Planner<'a> {
    reader: &'a CompiledReader,
    width: usize,
    candidates: Vec<Candidate>,
    scores: BTreeMap<u8, Vec<i64>>,
}

impl<'a> Planner<'a> {
    pub fn new(reader: &'a CompiledReader, width: usize) -> Result<Self> {
        let (_, r, _) = reader.dimensions();
        // Bound proposal work independently of the budget on verification.
        if !(1..=4).contains(&width) || (r + 1).checked_pow(width as u32).is_none_or(|n| n > 4096) {
            return Err(Error::Config(
                "goal width or proposal space exceeds planner limits".into(),
            ));
        }
        let mut candidates = Vec::new();
        for depth in 0..=width {
            for mut code in 0..r.pow(depth as u32) {
                let mut relations = vec![0; depth];
                let mut steps = Vec::new();
                for a in relations.iter_mut().rev() {
                    *a = code % r;
                    code /= r;
                }
                for &a in &relations {
                    let mut row = Tensor::zeros(vec![r])?;
                    row.data_mut()[a] = 1.;
                    steps.push(row);
                }
                let mut padded = relations.clone();
                padded.resize(width, r);
                padded.sort_unstable();
                let mut assignments = Vec::new();
                permutations(&mut padded, 0, &mut assignments);
                candidates.push(Candidate {
                    plan: Plan { relations, steps },
                    assignments,
                });
            }
        }
        Ok(Self {
            reader,
            width,
            candidates,
            scores: BTreeMap::new(),
        })
    }

    fn validate(&self, e: &Example) -> Result<()> {
        let (v, r, limit) = self.reader.dimensions();
        let &[f, k] = e.keys.shape() else {
            return Err(Error::Shape("expected a fact matrix".into()));
        };
        if f == 0
            || f > limit
            || k != v + r
            || e.values.shape() != [f, v]
            || e.start >= v
            || e.end >= v
        {
            return Err(Error::Shape("invalid public example".into()));
        }
        if !e.keys.is_finite() || !e.values.is_finite() {
            return Err(Error::NonFinite("public example".into()));
        }
        Ok(())
    }

    fn matches(&self, plan: &Plan, e: &Example) -> Result<bool> {
        if plan.steps.is_empty() {
            return Ok(e.start == e.end);
        }
        let (v, r, _) = self.reader.dimensions();
        let f = e.keys.shape()[0];
        let mut start = Tensor::zeros(vec![1, v])?;
        start.data_mut()[e.start] = 1.;
        let result = self.reader.logits(&RelationBatch {
            keys: Tensor::from_vec(vec![1, f, v + r], e.keys.data().to_vec())?,
            values: Tensor::from_vec(vec![1, f, v], e.values.data().to_vec())?,
            start,
            steps: plan
                .steps
                .iter()
                .map(|x| Tensor::from_vec(vec![1, r], x.data().to_vec()))
                .collect::<Result<_>>()?,
        })?;
        let row = result.data();
        Ok(row
            .iter()
            .enumerate()
            .all(|(i, &x)| i == e.end || x < row[e.end]))
    }

    /// Update the categorical likelihood with one observed outcome. Equal
    /// error odds for every action make the number of hits a sufficient
    /// ranking statistic. Evaluate every primitive, never use a path label.
    pub fn observe(&mut self, cue: u8, e: &Example) -> Result<()> {
        self.validate(e)?;
        let (_, r, _) = self.reader.dimensions();
        let mut hits = self
            .scores
            .get(&cue)
            .cloned()
            .unwrap_or_else(|| vec![0; r + 1]);
        for (a, count) in hits.iter_mut().enumerate() {
            let candidate = if a == r { 0 } else { a + 1 };
            *count += i64::from(self.matches(&self.candidates[candidate].plan, e)?);
        }
        self.scores.insert(cue, hits);
        Ok(())
    }

    fn rank(&self, cues: &[u8]) -> Vec<usize> {
        let mut cues = cues.to_vec();
        cues.sort_unstable();
        let scores: Vec<_> = cues.iter().map(|c| self.scores.get(c)).collect();
        let mut ranking: Vec<_> = self
            .candidates
            .iter()
            .enumerate()
            .map(|(index, c)| {
                let best = c
                    .assignments
                    .iter()
                    .map(|actions| {
                        scores
                            .iter()
                            .zip(actions)
                            .map(|(s, &a)| s.map_or(0, |weights| weights[a]))
                            .sum::<i64>()
                    })
                    .max()
                    .unwrap();
                (std::cmp::Reverse(best), index)
            })
            .collect();
        ranking.sort_unstable();
        ranking.into_iter().map(|(_, i)| i).collect()
    }

    // Generate from the cartesian product of ties, rather than assigning
    // scores to the full catalog. This is equivalent to taking the first
    // score group from rank(). An identity action contributes no step.
    fn plausible(&self, cues: &[u8]) -> Vec<usize> {
        let (_, r, _) = self.reader.dimensions();
        let mut sets = vec![Vec::with_capacity(self.width)];
        for cue in cues {
            let scores = self.scores.get(cue);
            let peak = scores.and_then(|w| w.iter().max()).copied().unwrap_or(0);
            let mut next = Vec::new();
            for assignment in sets {
                for a in 0..=r {
                    if scores.is_some_and(|w| w[a] < peak) {
                        continue;
                    }
                    let mut path = assignment.clone();
                    if a != r {
                        path.push(a);
                        path.sort_unstable();
                    }
                    next.push(path);
                }
            }
            next.sort_unstable();
            next.dedup();
            sets = next;
        }
        let mut indices = Vec::new();
        for mut set in sets {
            let mut orders = Vec::new();
            permutations(&mut set, 0, &mut orders);
            for path in orders {
                // Breadth-first catalog index, with identity at index 0.
                indices.push(path.into_iter().fold(0, |id, a| id * r + 1 + a));
            }
        }
        indices.sort_unstable();
        indices
    }

    pub fn catalog_size(&self) -> usize {
        self.candidates.len()
    }

    /// Unverified ablation. This proposal has no permission to write back.
    pub fn first_proposal(&self, cues: &[u8]) -> Result<&[usize]> {
        if cues.len() != self.width {
            return Err(Error::Shape("wrong goal width".into()));
        }
        Ok(self.candidates[self.rank(cues)[0]].plan.relations())
    }

    pub fn search(&self, cues: &[u8], examples: &[Example], mode: Search) -> Result<Report> {
        if cues.len() != self.width || examples.is_empty() {
            return Err(Error::Shape(
                "expected goal cues and public examples".into(),
            ));
        }
        for e in examples {
            self.validate(e)?;
        }
        let limit = match mode {
            Search::Ranked(b)
            | Search::Plausible(b)
            | Search::Recover(b)
            | Search::Shortest(b)
            | Search::Random(b, _) => b,
            Search::Exhaustive => Budget {
                trials: usize::MAX,
                hops: usize::MAX,
            },
        };
        if limit.trials == 0 {
            return Ok(Report {
                exhausted: true,
                ..Report::default()
            });
        }
        let mut order = match mode {
            Search::Plausible(_) | Search::Recover(_) => self.plausible(cues),
            Search::Shortest(_) => (0..self.candidates.len()).collect(),
            Search::Random(_, seed) => {
                let mut rng = crate::rng::SplitMix64::new(seed);
                let mut ids: Vec<_> = (0..self.candidates.len()).collect();
                for i in (1..ids.len()).rev() {
                    ids.swap(i, (rng.next_u64() % (i as u64 + 1)) as usize);
                }
                ids
            }
            _ => self.rank(cues),
        };
        let mut report = Report {
            proposals: order.len(),
            ..Report::default()
        };
        let mut cursor = 0;
        'candidate: loop {
            if cursor == order.len() {
                if !matches!(mode, Search::Recover(_))
                    || report.widened
                    || order.len() == self.catalog_size()
                {
                    break;
                }
                if report.trials >= limit.trials {
                    report.exhausted = true;
                    break;
                }
                // The first phase is exactly the maximum-score tie group,
                // ordered by catalog index. Skip that same prefix in rank().
                let ranked = self.rank(cues);
                debug_assert_eq!(order, ranked[..cursor]);
                order = ranked;
                report.proposals = order.len();
                report.widened = true;
            }
            let index = order[cursor];
            cursor += 1;
            if report.trials >= limit.trials {
                report.exhausted = true;
                break;
            }
            let plan = &self.candidates[index].plan;
            let depth = plan.steps.len();
            if depth > limit.hops - report.hops {
                report.exhausted = true;
                continue;
            }
            report.trials += 1;
            for e in examples {
                if depth > limit.hops - report.hops {
                    report.exhausted = true;
                    continue 'candidate;
                }
                report.checks += 1;
                report.hops += depth;
                if !self.matches(plan, e)? {
                    continue 'candidate;
                }
            }
            if report.plan.is_none() {
                report.plan = Some(Plan {
                    relations: plan.relations.clone(),
                    steps: plan.steps.clone(),
                });
                if !matches!(mode, Search::Exhaustive) {
                    break;
                }
            }
        }
        Ok(report)
    }
}

fn permutations(actions: &mut [usize], start: usize, out: &mut Vec<Vec<usize>>) {
    if start == actions.len() {
        out.push(actions.to_vec());
        return;
    }
    for i in start..actions.len() {
        if actions[start..i].contains(&actions[i]) {
            continue;
        }
        actions.swap(start, i);
        permutations(actions, start + 1, out);
        actions.swap(start, i);
    }
}

#[cfg(test)]
mod tests;
