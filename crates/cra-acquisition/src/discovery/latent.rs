//! Infer an unlabelled intermediate variable. Rows are pairs of inputs,
//! columns are contexts. Two rows can share a state only while they agree
//! everywhere both have been observed. Search the smallest feasible number
//! of states, with no target classes supplied by the examiner.
use super::{
    library::Feature,
    space::{Fit, View},
};
use crate::language::digits;
use std::{array, borrow::Cow, cmp::Reverse, collections::BTreeMap};

const LIMIT: usize = 32;
type Row = [Option<u8>; 4];

struct Search {
    data: [Row; 16],
    order: [usize; 16],
    assignments: [u8; 16],
    results: Vec<[u8; 16]>,
    visits: usize,
}

impl Search {
    fn new(data: [Row; 16]) -> Self {
        let mut order = array::from_fn(|i| i);
        order.sort_by_key(|&i| Reverse(data[i].iter().flatten().count()));
        Self {
            data,
            order,
            assignments: [0; 16],
            results: vec![],
            visits: 0,
        }
    }

    // Restricted growth order visits each partition once, modulo relabelling.
    fn enumerate(&mut self, depth: usize, used: usize, states: &mut [Row]) {
        self.visits += 1;
        if depth == 16 {
            if used == states.len() {
                self.results.push(self.assignments)
            }
            return;
        }
        let i = self.order[depth];
        for id in 0..(used + 1).min(states.len()) {
            if self.results.len() > LIMIT {
                return;
            }
            let previous = states[id];
            if previous
                .iter()
                .zip(self.data[i])
                .any(|(&a, b)| a.is_some() && b.is_some() && a != b)
            {
                continue;
            }
            self.assignments[i] = id as u8;
            states[id] = array::from_fn(|k| previous[k].or(self.data[i][k]));
            self.enumerate(depth + 1, used.max(id + 1), states);
            states[id] = previous;
        }
    }
}

#[derive(Default)]
pub(super) struct Work {
    pub visits: usize,
    pub sampled: bool,
}

pub(super) fn invent(
    samples: &BTreeMap<u8, [u8; 3]>,
    axis: usize,
    work: &mut Work,
) -> Vec<Fit<'static>> {
    let mut fits = vec![];
    // Try every choice of context. The other two coordinates are unordered.
    let mut cuts = vec![];
    for k in 0..3 {
        let i = (k + 1) % 3;
        let j = (k + 2) % 3;
        let mut data = [[None; 4]; 16];
        for (&x, y) in samples {
            let d = digits(x);
            data[(d[i] * 4 + d[j]) as usize][d[k] as usize] = Some(y[axis]);
        }
        cuts.push(([i, j, k], Search::new(data)));
    }
    for width in 2..=4 {
        let mut sampled = false;
        for ([i, j, k], search) in &mut cuts {
            let (i, j, k) = (*i, *j, *k);
            search.enumerate(0, 0, &mut vec![[None; 4]; width]);
            work.visits += search.visits;
            search.visits = 0;
            sampled |= search.results.len() > LIMIT;
            for groups in search.results.drain(..).take(LIMIT) {
                let index = array::from_fn(|x| {
                    let d = digits(x as u8);
                    groups[(4 * d[i] + d[j]) as usize] * 4 + d[k]
                });
                let mut outputs = [None; 16];
                for (&x, y) in samples {
                    outputs[index[x as usize] as usize] = Some(y[axis]);
                }
                let view = View {
                    args: vec![
                        Feature::Axis(i as u8),
                        Feature::Axis(j as u8),
                        Feature::Axis(k as u8),
                    ],
                    latent: Some(groups),
                    shape: vec![width as u8, 4],
                    index,
                    cells: width * 4,
                    cost: 16 + 4 * width + 4,
                };
                fits.push(Fit {
                    view: Cow::Owned(view),
                    outputs,
                });
            }
        }
        work.sampled |= sampled;
        // A smaller explanation may predict every remaining public input
        // while still having a hole on the private domain. Look for a
        // counterexample predicted by a wider partition before giving up.
        if let Some(first) = fits.first() {
            let can_test = (0..64).filter(|&x| super::public(x)).any(|x| {
                let y = first.predict(x);
                y.is_none() || fits.iter().any(|f| f.predict(x) != y)
            });
            if sampled || can_test || fits.iter().all(|f| f.complete().is_some()) {
                break;
            }
        }
    }
    fits
}
