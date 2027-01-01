//! Online evaluation of a *difference* between two possible continuations.
//! Keeps only measured experience. Coefficients are reconstituted from that
//! individual's past. The evaluator is not part of a deployed prediction.
use serde::{Deserialize, Serialize};

pub type Cues = [f64; 5];
pub type Effect = [f64; 4];
pub type View = [Cues; 3];

#[derive(Copy, Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
pub enum Policy {
    First,
    Rolling,
    Residual,
    Hold,
    Free,
    Coin,
    Quick,
    Post,
    Freeze,
    Reverse,
    Early,
    Late,
    Hindsight,
    Cold,
    Temporal,
    Reversed,
    NoLater,
    Still,
    Alone,
    FixedAfterTwo,
    Calibrated,
    NoFuture,
    Negated,
    Frozen,
    Recent,
    Delayed,
    DelayFrozen,
    DelayNegated,
    DelayShuffled,
}
impl Policy {
    fn calibrated(self) -> bool {
        matches!(
            self,
            Self::Calibrated
                | Self::NoFuture
                | Self::Negated
                | Self::Frozen
                | Self::Recent
                | Self::Delayed
                | Self::DelayFrozen
                | Self::DelayNegated
                | Self::DelayShuffled
        )
    }
    pub fn temporal(self) -> bool {
        self.calibrated()
            || matches!(
                self,
                Self::Temporal
                    | Self::Reversed
                    | Self::NoLater
                    | Self::Still
                    | Self::Alone
                    | Self::FixedAfterTwo
            )
    }
    pub fn forks(self) -> bool {
        self != Self::Free
    }
}

#[derive(Debug, Default, Clone, Serialize, Deserialize)]
pub struct Journal {
    pub experiences: Vec<Experience>,
}
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Experience {
    pub signals: View,
    pub delayed: Effect,
    pub accepted: bool,
}
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Decision {
    pub observed: View,
    pub forecast: Effect,
    pub weights: Vec<f64>,
    pub loadings: View,
    pub change: bool,
    pub votes: [bool; 5],
    pub scores: [f64; 5],
    pub history: usize,
}

pub fn delta<const N: usize>(a: [f64; N], b: [f64; N]) -> [f64; N] {
    std::array::from_fn(|i| a[i] - b[i])
}
pub fn outcome(x: Cues) -> Effect {
    [x[0], x[2], x[3], x[4]]
}
pub fn sum(y: Effect) -> f64 {
    y.iter().sum()
}
fn kernel(a: &View, b: &View) -> f64 {
    let u = a.iter().flatten();
    let v = b.iter().flatten();
    u.zip(v).map(|(x, y)| x * y).sum()
}

// Solve a positive-definite linear system in the number of earlier real
// decisions, not in the number of model parameters. No global learned prior.
fn coefficients(x: &View, data: &[Experience]) -> Vec<f64> {
    let n = data.len();
    let mut rows: Vec<_> = data
        .iter()
        .enumerate()
        .map(|(i, p)| {
            let mut row: Vec<_> = data
                .iter()
                .map(|q| kernel(&p.signals, &q.signals))
                .collect();
            row[i] += 1.;
            row.push(kernel(x, &p.signals));
            row
        })
        .collect();
    for k in 0..n {
        let d = rows[k][k];
        assert!(d > 0.);
        for j in k..=n {
            rows[k][j] /= d;
        }
        for i in 0..n {
            if i == k {
                continue;
            }
            let scale = rows[i][k];
            for j in k..=n {
                rows[i][j] -= scale * rows[k][j];
            }
        }
    }
    rows.iter().map(|r| r[n]).collect()
}
// A past intervention yields three supervised transitions, ending with a
// *different* prediction set after additional learning. At selection time
// the current pair can contribute its two completed transitions only.
fn lag(x: View, t: usize) -> View {
    [x[t], delta(x[t], x[t.saturating_sub(1)]), delta(x[t], x[0])]
}
fn trajectory(data: &[Experience], x: View, mode: Policy) -> Vec<Experience> {
    let mut rows = vec![];
    let mut push = |signals: View, delayed: Effect| {
        rows.push(Experience {
            signals,
            delayed,
            accepted: false,
        })
    };
    for (v, label) in data
        .iter()
        .map(|e| (e.signals, Some(e.delayed)))
        .chain(std::iter::once((x, None)))
    {
        if !matches!(
            mode,
            Policy::Delayed | Policy::DelayFrozen | Policy::DelayNegated | Policy::DelayShuffled
        ) {
            push(lag(v, 0), outcome(v[1]));
            push(lag(v, 1), outcome(v[2]));
        }
        if let Some(y) = label {
            match mode {
                Policy::NoLater | Policy::NoFuture => (),
                Policy::Still => push(lag(v, 2), outcome(v[2])),
                Policy::Reversed | Policy::Negated | Policy::DelayNegated => {
                    push(lag(v, 2), y.map(|a| -a))
                }
                _ => push(lag(v, 2), y),
            }
        }
    }
    if mode == Policy::DelayShuffled && rows.len() > 1 {
        // Preserve the observed outcomes but break the association with
        // the decision that produced each of them. No fixed point.
        let mut targets: Vec<_> = rows.iter().map(|r| r.delayed).collect();
        targets.rotate_left(1);
        for (x, y) in rows.iter_mut().zip(targets) {
            x.delayed = y;
        }
    }
    rows
}
impl Journal {
    pub fn decide(&self, x: View, policy: Policy, coin: bool) -> Decision {
        let latest = outcome(x[2]);
        let row;
        let (u, samples) = if policy.temporal() {
            row = trajectory(&self.experiences, x, policy);
            (lag(x, 2), row.as_slice())
        } else {
            (x, self.experiences.as_slice())
        };
        let w = coefficients(&u, samples);
        let mut loadings = [[0.; 5]; 3];
        // With few personal trials, shrink the forecast towards the latest
        // measured effect. Learn how *that* comparison typically changes,
        // rather than shrinking every branch towards equivalence. The
        // non-calibrated arms and raw latest arm have the same input.
        let prior = if policy.calibrated() {
            Some(0)
        } else if policy == Policy::Residual {
            Some(2)
        } else {
            None
        };
        let mut y = if prior.is_some() { latest } else { [0.; 4] };
        for (weight, d) in w.iter().zip(samples) {
            let target = match policy {
                Policy::Reverse => d.delayed.map(|v| -v),
                Policy::Early => outcome(d.signals[0]),
                Policy::Late => outcome(d.signals[2]),
                _ => d.delayed,
            };
            let target = if let Some(k) = prior {
                delta(target, outcome(d.signals[k]))
            } else {
                target
            };
            for (q, value) in y.iter_mut().zip(target) {
                *q += weight * value;
            }
        }
        let z: Vec<_> = samples
            .iter()
            .map(|e| {
                sum(match policy {
                    Policy::Reverse => e.delayed.map(|a| -a),
                    Policy::Early => outcome(e.signals[0]),
                    Policy::Late => outcome(e.signals[2]),
                    _ if prior.is_some() => delta(e.delayed, outcome(e.signals[prior.unwrap()])),
                    _ => e.delayed,
                })
            })
            .collect();
        for i in 0..3 {
            for j in 0..5 {
                let mut unit = [[0.; 5]; 3];
                unit[i][j] = 1.;
                loadings[i][j] = coefficients(&unit, samples)
                    .iter()
                    .zip(&z)
                    .map(|(a, b)| a * b)
                    .sum::<f64>();
                if prior == Some(i) && j != 1 {
                    loadings[i][j] += 1.;
                }
            }
        }
        assert!((kernel(&loadings, &u) - sum(y)).abs() < 1e-9);
        // Each strategy sees the same bill. Quick's first tie-breaker is
        // whole-answer accuracy. Cold starts without using any earlier signal.
        let fast = if x[0][1] == 0. { x[0][0] } else { x[0][1] };
        let scores = [
            fast,
            sum(outcome(x[1])),
            sum(latest),
            sum(y),
            sum(outcome(x[0])),
        ];
        let votes = scores.map(|v| v > 0.);
        let change = match policy {
            Policy::First => self.experiences.is_empty(),
            Policy::Quick => votes[0],
            Policy::Post => votes[2],
            Policy::Coin => coin,
            Policy::Free | Policy::Hold | Policy::Cold => false,
            _ => votes[3],
        };
        Decision {
            observed: x,
            forecast: y,
            weights: w,
            loadings,
            change,
            votes,
            scores,
            history: self.experiences.len(),
        }
    }
    pub fn remember(&mut self, d: &Decision, observed: Effect, policy: Policy) {
        if matches!(policy, Policy::Cold | Policy::Alone | Policy::Recent)
            || matches!(
                policy,
                Policy::Freeze | Policy::FixedAfterTwo | Policy::Frozen | Policy::DelayFrozen
            ) && self.experiences.len() >= 2
        {
            return;
        }
        self.experiences.push(Experience {
            signals: d.observed,
            delayed: observed,
            accepted: d.change,
        });
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn online_and_reversible() {
        let mut j = Journal::default();
        let x = [[0.5; 5]; 3];
        let d = j.decide(x, Policy::Rolling, false);
        assert_eq!(d.history, 0);
        assert!(!d.change);
        j.remember(&d, [-0.5; 4], Policy::Rolling);
        let b = j.decide(x, Policy::Rolling, false);
        assert!(b.votes[0] && !b.change);
        assert!(j.decide(x, Policy::Reverse, false).change);
        assert!(j.decide([[-0.5; 5]; 3], Policy::Rolling, false).change);
        j.remember(&b, [1.; 4], Policy::Rolling);
        assert!(j.decide(x, Policy::Rolling, false).change);
        assert_eq!(d.history, 0);
        assert!(!j.decide([[0.; 5]; 3], Policy::Rolling, false).change);
    }
}

#[cfg(test)]
mod causal_tests {
    use super::*;
    #[test]
    fn delayed_evidence_changes_next_choice_only() {
        let mut a = Journal::default();
        let x = [[0.75; 5]; 3];
        let first = a.decide(x, Policy::Delayed, false);
        assert!(first.change && first.history == 0 && first.weights.is_empty());
        assert_eq!(first.forecast, [0.75; 4]);
        a.remember(&first, [-0.8; 4], Policy::Delayed);
        assert!(!a.decide(x, Policy::Delayed, false).change);
        assert!(a.decide(x, Policy::DelayNegated, false).change);
        assert!(a.decide(x, Policy::Post, false).change);
        assert!(first.change);
    }
    #[test]
    fn reversing_branch_order_reverses_prediction() {
        let mut a = Journal::default();
        let x = [[0.2; 5], [0.1; 5], [-0.2; 5]];
        let first = a.decide(x, Policy::Delayed, false);
        a.remember(&first, [0.9, -0.5, -0.4, 0.7], Policy::Delayed);
        let plus = a.decide(x, Policy::Delayed, false);
        let minus = a.decide(x.map(|v| v.map(|u| -u)), Policy::Delayed, false);
        assert_eq!(plus.forecast.map(|v| -v), minus.forecast);
        assert_ne!(plus.change, minus.change);
        assert_eq!(plus.loadings, minus.loadings);
    }
    #[test]
    fn data_free_ties_are_not_claimed_as_improvements() {
        let j = Journal::default();
        for p in [Policy::Delayed, Policy::Temporal, Policy::Calibrated] {
            let r = j.decide([[0.; 5]; 3], p, true);
            assert_eq!(r.forecast, [0.; 4]);
            assert!(!r.change);
        }
    }
}
