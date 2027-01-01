//! Outcome-conditioned action learning from partially observed episodes.
//! All streams pass through the existing causal CRA cell and language head.
//! No new matrices. Only the individual's own motor responses can be targets.
use crate::{
    Error, Result,
    core::evolution::ReadMode,
    lm::{
        GeneralCraLm, TokenBatch,
        working::{EventBatch, WorkingMode},
    },
    rng::SplitMix64,
    train::Trainer,
};

#[derive(Clone, Debug)]
pub struct Attempt {
    pub view: Vec<u32>,
    pub action: u32,
}
#[derive(Clone, Debug)]
pub struct Recollection {
    pub attempt: Attempt,
    pub outcome: u32,
    pub distance: usize,
}

/// Bind actual terminal feedback after the episode. No intermediate goal,
/// hidden event, causal mask, or target motion is supplied.
pub fn remember(history: Vec<Attempt>, outcome: u32) -> Vec<Recollection> {
    let n = history.len();
    history
        .into_iter()
        .enumerate()
        .map(|(i, attempt)| Recollection {
            attempt,
            outcome,
            distance: n - i,
        })
        .collect()
}
fn streams(m: &GeneralCraLm, views: &[(&[u32], u32)]) -> Result<EventBatch> {
    let n = m.config().vocab_size;
    let width = views
        .first()
        .ok_or_else(|| Error::Value("empty observation batch".into()))?
        .0
        .len();
    if width == 0
        || views.iter().any(|(v, y)| {
            v.len() != width || *y as usize >= n || v.iter().any(|&t| t as usize >= n)
        })
    {
        return Err(Error::Value("invalid event observation or outcome".into()));
    }
    let mut steps = (0..width)
        .map(|i| views.iter().map(|(v, _)| v[i]).collect())
        .collect::<Vec<_>>();
    steps.push(views.iter().map(|(_, y)| *y).collect());
    Ok(EventBatch {
        events: TokenBatch::from_i64(vec![n, 1], (0..n as i64).collect(), None)?,
        steps,
    })
}
impl GeneralCraLm {
    /// Scores restricted only to the physical motor alphabet. No knowledge
    /// of which actions are appropriate or which transitions are feasible.
    pub fn motor_logits(&self, views: &[(&[u32], u32)], alphabet: &[u32]) -> Result<Vec<Vec<f64>>> {
        let n = self.config().vocab_size;
        if alphabet.is_empty()
            || alphabet
                .iter()
                .enumerate()
                .any(|(i, a)| *a as usize >= n || alphabet[..i].contains(a))
        {
            return Err(Error::Value("invalid motor alphabet".into()));
        }
        let f =
            self.forward_events(&streams(self, views)?, ReadMode::Full, WorkingMode::Learned)?;
        Ok(f.logits()
            .data()
            .chunks_exact(n)
            .map(|row| alphabet.iter().map(|&a| row[a as usize]).collect())
            .collect())
    }
}
impl Trainer {
    pub fn rehearse_attempts(&mut self, rows: &[&Recollection], rate: f64) -> Result<f64> {
        let views = rows
            .iter()
            .map(|r| (r.attempt.view.as_slice(), r.outcome))
            .collect::<Vec<_>>();
        let y = rows
            .iter()
            .map(|r| r.attempt.action as i64)
            .collect::<Vec<_>>();
        let b = streams(self.model(), &views)?;
        Ok(self
            .train_events(&[], &b, &y, WorkingMode::Learned, rate)?
            .loss)
    }
}

/// Scale-invariant sampling for an inherited head. No action sequence, visitation
/// priority, novelty bonus, exclusion list or knowledge of world semantics.
pub fn sample(scores: &[f64], r: &mut SplitMix64) -> Result<usize> {
    if scores.is_empty() || !scores.iter().all(|x| x.is_finite()) {
        return Err(Error::Value("invalid motor scores".into()));
    }
    let avg = scores.iter().sum::<f64>() / scores.len() as f64;
    let scale = (scores.iter().map(|x| (x - avg).powi(2)).sum::<f64>() / scores.len() as f64)
        .sqrt()
        .max(1.);
    let p = scores
        .iter()
        .map(|v| ((v - avg) / scale).exp())
        .collect::<Vec<_>>();
    let mut u = r.unit() * p.iter().sum::<f64>();
    for (i, x) in p.iter().enumerate() {
        u -= x;
        if u <= 0. {
            return Ok(i);
        }
    }
    Ok(p.len() - 1)
}

/// Keep shortest *executed* successful suffixes per percept. Never splice
/// trajectories, invent missing actions, or accept a demonstration as success.
/// Different successful first actions remain alternatives until a shorter
/// actual attempt displaces them.
#[derive(Default)]
pub struct Methods {
    keys: std::collections::BTreeMap<(Vec<u32>, u32), usize>,
    rows: Vec<Vec<Recollection>>,
    improved: usize,
}
impl Methods {
    pub fn confirm(&mut self, row: Recollection) {
        let next = self.rows.len();
        let id = *self
            .keys
            .entry((row.attempt.view.clone(), row.outcome))
            .or_insert(next);
        if next == id {
            self.rows.push(vec![row]);
            return;
        }
        let group = &mut self.rows[id];
        if row.distance < group[0].distance {
            self.improved += 1;
            group.clear();
        } else if row.distance > group[0].distance
            || group.iter().any(|a| a.attempt.action == row.attempt.action)
        {
            return;
        }
        group.push(row);
    }
    pub fn counts(&self) -> [usize; 3] {
        [
            self.rows.len(),
            self.improved,
            self.rows.iter().filter(|x| x.len() > 1).count(),
        ]
    }
    pub fn draw(&self, r: &mut SplitMix64) -> Option<&Recollection> {
        if self.rows.is_empty() {
            return None;
        }
        let group = &self.rows[r.next_u64() as usize % self.rows.len()];
        Some(&group[r.next_u64() as usize % group.len()])
    }
}

use crate::cognition::neural::Decision;
/// Learn associations from co-observed fields. The same coordinate can
/// be ambiguous in the presence of one cue and stable in another. Targets
/// are sensory symbols, never the agent's desired actions.
pub struct JointView {
    pub cues: Vec<u32>,
    pub observed: Vec<u32>,
}
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum Addressing {
    Single,
    Repeated,
}
fn key(cue: u32, col: usize, mode: Addressing) -> [u32; 5] {
    match mode {
        Addressing::Single => [24, 28, col as u32, cue, 26],
        Addressing::Repeated => [23, cue, col as u32, cue, col as u32],
    }
}
const UNCERTAIN: i64 = 29;
pub fn association_targets(samples: &[JointView], mode: Addressing) -> Result<Vec<Decision>> {
    let mut values = std::collections::BTreeMap::new();
    let width = samples
        .first()
        .ok_or_else(|| Error::Value("empty association course".into()))?
        .observed
        .len();
    for s in samples {
        if s.cues.is_empty()
            || s.observed.len() != width
            || !(1..=30).contains(&width)
            || s.observed.iter().any(|&x| x >= 29)
            || s.cues.iter().any(|&x| x >= 30)
        {
            return Err(Error::Value("invalid paired observations".into()));
        }
        for &cue in &s.cues {
            for (i, &symbol) in s.observed.iter().enumerate() {
                let x = values.entry(key(cue, i, mode)).or_insert(symbol as i64);
                if *x != symbol as i64 {
                    *x = UNCERTAIN;
                }
            }
        }
    }
    Ok(values
        .into_iter()
        .map(|(cue, token)| Decision { cue, token })
        .collect())
}
impl GeneralCraLm {
    /// Use only predictions that agree. An uncertain channel casts no vote.
    /// Recall is read-only and never becomes an actual environment event.
    pub fn recall_view(
        &self,
        cues: &[u32],
        width: usize,
        blank: u32,
        mode: Addressing,
    ) -> Result<Vec<u32>> {
        if cues.is_empty()
            || cues.iter().any(|&x| x >= 30)
            || !(1..=30).contains(&width)
            || blank >= 29
        {
            return Err(Error::Value("invalid recall query".into()));
        }
        let keys = (0..width)
            .flat_map(|i| cues.iter().map(move |&x| key(x, i, mode)))
            .collect::<Vec<_>>();
        let tokens = self.cognitive_tokens(&keys)?;
        Ok(tokens
            .chunks_exact(cues.len())
            .map(|ys| {
                let mut live = ys.iter().copied().filter(|&y| y != UNCERTAIN);
                match live.next() {
                    Some(v) if live.all(|a| a == v) => v as u32,
                    _ => blank,
                }
            })
            .collect())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn credit_never_crosses_episodes() {
        let trial = |a| Attempt {
            view: vec![1, 2],
            action: a,
        };
        let rows = remember(vec![trial(3), trial(1), trial(2)], 9);
        assert_eq!(
            rows.iter().map(|r| r.distance).collect::<Vec<_>>(),
            [3, 2, 1]
        );
        let mut stored = Methods::default();
        for r in rows {
            stored.confirm(r);
        }
        assert_eq!(stored.counts(), [1, 2, 0]);
        let mut rng = SplitMix64::new(99);
        assert_eq!(stored.draw(&mut rng).unwrap().attempt.action, 2);
        stored.confirm(remember(vec![trial(3)], 9).remove(0));
        assert_eq!(stored.counts(), [1, 2, 1]);
        stored.confirm(remember(vec![trial(3)], 8).remove(0));
        assert_eq!(stored.counts(), [2, 2, 1]);
    }
    #[test]
    fn conflicting_views_abstain_independently() {
        let samples = [
            JointView {
                cues: vec![1, 2],
                observed: vec![3, 4],
            },
            JointView {
                cues: vec![1, 6],
                observed: vec![3, 5],
            },
        ];
        for mode in [Addressing::Single, Addressing::Repeated] {
            let rows = association_targets(&samples, mode).unwrap();
            let get = |c, i| {
                rows.iter()
                    .find(|d| d.cue == key(c, i, mode))
                    .unwrap()
                    .token
            };
            assert_eq!(get(1, 0), 3);
            assert_eq!(get(1, 1), UNCERTAIN);
            assert_eq!(get(6, 1), 5);
        }
    }
    #[test]
    fn motor_interface_has_no_target_or_availability_mask() {
        let m = GeneralCraLm::fresh(30, 8, 32, 80).unwrap();
        let q = &[(&[5u32, 1, 4][..], 29u32)];
        let a = m.motor_logits(q, &[7, 8]).unwrap();
        let b = m.motor_logits(q, &[8, 7]).unwrap();
        assert_eq!(a[0], [b[0][1], b[0][0]]);
        assert!(m.motor_logits(q, &[7, 7]).is_err());
        assert!(m.motor_logits(q, &[30]).is_err());
        let mut rng = SplitMix64::new(1);
        assert!(sample(&[], &mut rng).is_err());
        assert!(sample(&[f64::NAN], &mut rng).is_err());
    }
}
