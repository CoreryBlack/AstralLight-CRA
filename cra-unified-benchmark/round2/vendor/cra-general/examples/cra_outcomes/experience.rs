//! Instance-based decisions. No action value, cutoff, patience,
//! utility weights, look-ahead label, correct answer or fitted parameter.
use super::{SplitMix64, pick, walk::RunLog};
use serde::{Deserialize, Serialize};

#[derive(Clone, Copy, Debug, Serialize, Deserialize, PartialEq, Eq)]
pub enum Act {
    Follow,
    Switch,
    Submit,
}
pub const ACTS: [Act; 3] = [Act::Follow, Act::Switch, Act::Submit];

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Policy {
    Recall,
    Blind,
    Shuffle,
    Random,
    Follow,
    Switch,
    Submit,
}
/// Monetary observations, time and activation trace. None specifies a
/// direction of preference. The last four are masked in the blind control.
#[derive(Debug, Copy, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct View(pub [u16; 10]);
impl View {
    fn distance(self, b: Self, blind: bool) -> u32 {
        let n = if blind { 6 } else { 10 };
        self.0[..n]
            .iter()
            .zip(&b.0)
            .map(|(x, &y)| u32::from(x.abs_diff(y)))
            .sum()
    }
}
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
pub struct Event {
    pub view: View,
    pub action: Act,
    /// Index + 1 of the actual earlier exposure sampled for each action.
    pub cases: [usize; 3],
}
struct Past {
    stress: bool,
    steps: Vec<Event>,
    invoice: u16,
}
#[derive(Default)]
pub struct Bank {
    items: Vec<Past>,
}
impl Bank {
    pub fn remember(&mut self, run: &RunLog) {
        self.items.push(Past {
            stress: run.stress,
            steps: run.events.clone(),
            invoice: run.invoice,
        });
    }
    pub fn decide(
        &self,
        v: View,
        valid: [bool; 3],
        stress: bool,
        policy: Policy,
        seed: u64,
    ) -> Event {
        let mut rng = SplitMix64::new(seed);
        let mut cases = [0; 3];
        let mut ids = vec![];
        for (i, &ok) in valid.iter().enumerate() {
            if ok {
                ids.push(i);
            }
        }
        let mut choose = |set: &[usize]| set[pick(&mut rng, set.len())];
        let idx = match policy {
            Policy::Submit => 2,
            Policy::Follow | Policy::Switch => {
                let first = usize::from(policy == Policy::Switch);
                if valid[first] {
                    first
                } else if valid[1 - first] {
                    1 - first
                } else {
                    2
                }
            }
            Policy::Random => choose(&ids),
            _ => {
                let mut sets: [Vec<(u32, u64, usize)>; 3] = Default::default();
                let mut available = vec![];
                for (i, case) in self.items.iter().enumerate() {
                    if case.stress != stress {
                        continue;
                    }
                    available.push(i);
                    // One vote per completed task per action, even if a long
                    // chain repeated the same act many times.
                    let mut nearest = [u32::MAX; 3];
                    for old in &case.steps {
                        let k = old.action as usize;
                        nearest[k] = nearest[k].min(v.distance(old.view, policy == Policy::Blind));
                    }
                    for &k in &ids {
                        if nearest[k] != u32::MAX {
                            sets[k].push((nearest[k], rng.next_u64(), i));
                        }
                    }
                }
                if ids.iter().any(|&k| sets[k].is_empty()) {
                    ids[pick(&mut rng, ids.len())]
                } else {
                    let mut fees = [u16::MAX; 3];
                    for &k in &ids {
                        let set = &mut sets[k];
                        let n = set.len().isqrt();
                        set.select_nth_unstable(n - 1);
                        let j = set[pick(&mut rng, n)].2;
                        cases[k] = j + 1;
                        fees[k] = self.items[j].invoice;
                    }
                    if policy == Policy::Shuffle {
                        // Shuffle only previously realised receipts from the
                        // same environment, leaving the stored actions intact.
                        let mut alt = available.clone();
                        super::shuffle(&mut alt, &mut SplitMix64::new(seed ^ 0x709ab));
                        for &k in &ids {
                            let j = available.binary_search(&(cases[k] - 1)).unwrap();
                            fees[k] = self.items[alt[j]].invoice;
                        }
                    }
                    // Use the external order of actual invoices verbatim.
                    let cheapest = *fees.iter().min().unwrap();
                    ids.retain(|&k| fees[k] == cheapest);
                    ids[pick(&mut rng, ids.len())]
                }
            }
        };
        Event {
            view: v,
            action: ACTS[idx],
            cases,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    fn sample(action: Act, invoice: u16, stress: bool) -> Past {
        Past {
            stress,
            invoice,
            steps: vec![Event {
                view: View([0; 10]),
                action,
                cases: [0; 3],
            }],
        }
    }
    #[test]
    fn only_observed_invoices_change_which_action_is_recalled() {
        let mut b = Bank {
            items: vec![
                sample(Act::Follow, 8, false),
                sample(Act::Switch, 2, false),
                sample(Act::Submit, 7, false),
                sample(Act::Follow, 0, true),
            ],
        };
        let query = |b: &Bank| b.decide(View([0; 10]), [true; 3], false, Policy::Recall, 17);
        let a = query(&b);
        assert_eq!(a.cases, [1, 2, 3]);
        assert_eq!(a.action, Act::Switch);
        b.items[2].invoice = 1;
        assert_eq!(query(&b).action, Act::Submit);
        b.items[0].invoice = 0;
        assert_eq!(query(&b).action, Act::Follow);
    }
    #[test]
    fn active_features_are_not_a_bonus() {
        let x = View([0; 10]);
        let mut y = x;
        y.0[6..].fill(10);
        assert_eq!(x.distance(y, true), 0);
        assert!(x.distance(y, false) > 0);
        assert_eq!(x.distance(y, false), y.distance(x, false));
    }
    #[test]
    fn unavailable_actions_cannot_be_taken() {
        for k in 0..64 {
            assert_eq!(
                Bank::default()
                    .decide(
                        View([0; 10]),
                        [false, false, true],
                        false,
                        Policy::Recall,
                        k
                    )
                    .action,
                Act::Submit
            );
        }
    }
}
