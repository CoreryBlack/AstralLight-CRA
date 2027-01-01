use super::{Fault, Outcome};
use serde::{Deserialize, Serialize};

/// Each link appends a new slot. A link can read two earlier slots in either
/// role. Sources are addressed by position, never by their current values.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
pub struct Link {
    pub unit: usize,
    pub port: usize,
    pub left: usize,
    pub right: usize,
}

#[derive(Clone, Debug, PartialEq)]
pub struct Agenda {
    mass: Vec<f64>,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Execution<V> {
    /// Canonical placement, independent of the legal schedule actually used.
    pub slots: Vec<V>,
    /// Zero-based link IDs, in actual execution order.
    pub order: Vec<usize>,
    pub choices: usize,
}

impl Agenda {
    pub fn serial(n: usize) -> Self {
        Self { mass: vec![0.; n] }
    }
    /// One nonnegative priority per input role, independent of its value.
    pub fn new(mass: Vec<f64>) -> Outcome<Self> {
        if mass.iter().any(|x| !x.is_finite() || *x < 0.) {
            return Err(Fault::Invalid);
        }
        Ok(Self { mass })
    }
    pub fn weights(&self) -> &[f64] {
        &self.mass
    }

    /// Plan before executing. Only ready operations compete. Max pooling
    /// propagates source priority without rewarding a repeated operand.
    /// Equal priorities retain the original topological order.
    pub fn plan(&self, links: &[Link]) -> Outcome<(Vec<usize>, usize)> {
        let n = self.mass.len();
        let mut weights = self.mass.clone();
        let mut waiting = vec![0usize; links.len()];
        let mut next = vec![Vec::new(); links.len()];
        let mut ready = Vec::new();
        for (i, link) in links.iter().enumerate() {
            for slot in [link.left, link.right] {
                if slot >= n + i {
                    return Err(Fault::Invalid);
                }
                if slot >= n {
                    waiting[i] += 1;
                    next[slot - n].push(i);
                }
            }
            weights.push(weights[link.left].max(weights[link.right]));
            if waiting[i] == 0 {
                ready.push(i);
            }
        }
        let mut order = Vec::with_capacity(links.len());
        let mut choices = 0;
        while !ready.is_empty() {
            choices += usize::from(ready.len() > 1);
            let preferred = (1..ready.len()).fold(0, |x, y| {
                let (a, b) = (ready[x], ready[y]);
                if weights[n + b] > weights[n + a] || (weights[n + a] == weights[n + b] && b < a) {
                    y
                } else {
                    x
                }
            });
            let k = ready.swap_remove(preferred);
            order.push(k);
            for &child in &next[k] {
                waiting[child] -= 1;
                if waiting[child] == 0 {
                    ready.push(child);
                }
            }
        }
        Ok((order, choices))
    }

    pub fn execute<V: Copy>(
        &self,
        sources: &[V],
        links: &[Link],
        mut apply: impl FnMut(Link, [V; 2]) -> Outcome<V>,
    ) -> Outcome<Execution<V>> {
        if sources.len() != self.mass.len() {
            return Err(Fault::Invalid);
        }
        let (order, choices) = self.plan(links)?;
        let mut out: Vec<Option<V>> = sources.iter().copied().map(Some).collect();
        out.resize(sources.len() + links.len(), None);
        for &i in &order {
            let link = links[i];
            let args = [
                out[link.left].ok_or(Fault::Invalid)?,
                out[link.right].ok_or(Fault::Invalid)?,
            ];
            out[sources.len() + i] = Some(apply(link, args)?);
        }
        Ok(Execution {
            slots: out
                .into_iter()
                .collect::<Option<_>>()
                .ok_or(Fault::Invalid)?,
            order,
            choices,
        })
    }
}
