use super::*;
use std::cmp::Ordering;

// Node identity is the original operator occurrence, never its dispatch time.
// Inputs are 1..=n, operator i writes n+i.
#[derive(Clone, Debug, Serialize, PartialEq, Eq)]
pub struct Graph {
    pub edges: BTreeMap<usize, [usize; 2]>,
    pub root: usize,
}
#[derive(Serialize, Debug)]
pub struct Run {
    pub graph: Graph,
    pub inputs: Vec<Number>,
    pub writes: Vec<(usize, Number)>,
    pub answer: Number,
}
impl Graph {
    pub(super) fn from_order(e: &Expression, order: &[usize]) -> Result<Self> {
        let n = e.values.len();
        let mut live = (1..=n).collect::<Vec<_>>();
        let mut ops = (1..n).collect::<Vec<_>>();
        let mut edges = BTreeMap::new();
        for &i in order {
            let j = ops
                .iter()
                .position(|p| *p == i)
                .context("invalid reduction")?;
            ops.remove(j);
            edges.insert(n + i, [live[j], live.remove(j + 1)]);
            live[j] = n + i;
        }
        ensure!(ops.is_empty(), "incomplete graph");
        Ok(Self {
            edges,
            root: live[0],
        })
    }
    pub(super) fn run(self, e: &Expression, force: Option<Clamp>) -> Result<Run> {
        let n = e.values.len();
        let mut values = e.values.iter().copied().map(Some).collect::<Vec<_>>();
        values.resize(n + e.ops.len(), None);
        let mut writes = vec![];
        while writes.len() < self.edges.len() {
            let start = writes.len();
            for (&id, &[l, r]) in &self.edges {
                if values[id - 1].is_some() {
                    continue;
                }
                if let (Some(x), Some(y)) = (values[l - 1], values[r - 1]) {
                    let pos = id - n;
                    let value = match force {
                        Some(c) if c.position == pos => Number::integer(c.value),
                        _ => x.apply(e.ops[pos - 1], y)?,
                    };
                    values[id - 1] = Some(value);
                    writes.push((id, value));
                }
            }
            ensure!(writes.len() > start, "stalled graph");
        }
        Ok(Run {
            answer: values[self.root - 1].context("missing output")?,
            inputs: e.values.clone(),
            graph: self,
            writes,
        })
    }
}
#[derive(Clone, Copy, Debug, Ord, PartialOrd, PartialEq, Eq, Serialize)]
pub(super) struct ContextKey {
    pub left: char,
    pub right: char,
    pub depth: i8,
}
impl ContextKey {
    pub fn of(e: &Expression, i: usize, j: usize) -> Self {
        Self {
            left: OPS[e.ops[i]],
            right: OPS[e.ops[j]],
            depth: match e.depths[i].cmp(&e.depths[j]) {
                Ordering::Less => -1,
                Ordering::Equal => 0,
                Ordering::Greater => 1,
            },
        }
    }
}
#[derive(Clone, Debug, Default)]
pub struct Controller {
    pub(super) decisions: BTreeMap<ContextKey, bool>,
    pub(super) programs: Vec<u8>,
}
impl Controller {
    pub(super) fn graph(&self, e: &Expression, program: u8) -> Result<Graph> {
        let mut live = (0..e.ops.len()).collect::<Vec<_>>();
        let mut order = vec![];
        while !live.is_empty() {
            let mut pick = 0;
            for next in 1..live.len() {
                let key = ContextKey::of(e, live[pick], live[next]);
                let left = *self
                    .decisions
                    .get(&key)
                    .context("unknown local dependency")?;
                if !left {
                    pick = next
                } else if program & (1 << e.ops[live[pick]]) == 0 {
                    break;
                }
            }
            order.push(live.remove(pick) + 1);
        }
        Graph::from_order(e, &order)
    }
    pub fn solve(&self, q: &str) -> Result<Run> {
        let e = Expression::parse(q)?;
        let (first, rest) = self.programs.split_first().context("no program")?;
        let g = self.graph(&e, *first)?;
        for &p in rest {
            ensure!(self.graph(&e, p)? == g, "unresolved scheduling conflict");
        }
        g.run(&e, None)
    }
}
