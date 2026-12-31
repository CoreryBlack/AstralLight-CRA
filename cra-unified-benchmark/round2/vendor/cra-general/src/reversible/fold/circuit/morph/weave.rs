//! A bounded workspace of competing channel activations. The gate never
//! receives object names, target graph edges, or operator labels.
pub mod plastic;
pub mod recall;
pub mod relay;
use super::*;
const S: usize = 64;
type Signal = [f64; S];
fn dot(x: &Signal, y: &Signal) -> f64 {
    x.iter().zip(y).map(|(a, b)| a * b).sum()
}
fn remove(x: &mut Signal, u: &Signal) {
    let scale = dot(x, u) / dot(u, u).max(1e-15);
    for (a, b) in x.iter_mut().zip(u) {
        *a -= scale * b
    }
}
#[derive(Default, Debug, Serialize)]
pub struct Structure {
    pub nodes: usize,
    pub inputs: usize,
    pub hidden: usize,
}
impl Graph {
    /// Count fan-out only in the live subgraph, never across historical roots.
    pub fn structure(&self) -> Structure {
        let mut uses = vec![0usize; self.width + self.nodes.len()];
        let mut shape = Structure::default();
        let Some(root) = self.root else { return shape };
        if root >= uses.len() {
            return shape;
        }
        uses[root] = 1;
        for (i, &Node(_, a, b)) in self.nodes.iter().enumerate().rev() {
            let j = self.width + i;
            if uses[j] == 0 || a >= j || b >= j {
                continue;
            }
            shape.nodes += 1;
            shape.hidden += usize::from(uses[j] > 1);
            uses[a] += 1;
            if b != a {
                uses[b] += 1
            }
        }
        shape.inputs = uses[..self.width].iter().filter(|&&k| k > 1).count();
        shape
    }
    // Drop speculative nodes even when another branch was successful.
    fn copy_root(&mut self, source: &Graph, id: usize) -> usize {
        if id < self.width {
            return id;
        }
        let Node(k, a, b) = source.nodes[id - self.width];
        let u = self.copy_root(source, a);
        let v = self.copy_root(source, b);
        self.intern(Node(k, u, v))
    }
}
#[derive(Clone, Copy, Debug)]
pub enum Mode {
    Learned,
    Consume,
    Keep,
    Flat,
}
#[derive(Default, Debug, Serialize)]
pub struct Trace {
    pub attempts: usize,
    pub kept: usize,
    pub dropped: usize,
    pub proposals: usize,
    pub rounds: usize,
}
pub(super) struct Search {
    mode: Mode,
    w: [f64; 4],
    trace: Trace,
    recall: Option<recall::Policy>,
    relay: Option<relay::Policy>,
    plastic: Option<plastic::Policy>,
}
impl Morph {
    /// The first two slots encode the frozen I ranking. The four formerly
    /// zero coordinates are used only by the open workspace.
    pub fn revise(
        &self,
        net: &Reader,
        g: &mut Graph,
        rng: &mut SplitMix64,
        x: &[f64],
        out: f64,
        mut act: impl FnMut(&[f64]) -> f64,
        mode: Mode,
    ) -> Result<(Report, Trace)> {
        let mut base = self.clone();
        base.w[2..].fill(0.);
        let mut search = Search {
            mode,
            w: self.w[2..].try_into().unwrap(),
            trace: Trace::default(),
            recall: None,
            relay: None,
            plastic: None,
        };
        let report = base.measure(net, g, rng, x, out, &mut act, Some(&mut search))?;
        Ok((report, search.trace))
    }
}
struct Cell {
    id: usize,
    signal: Signal,
    live: bool,
}
struct Proposal {
    i: usize,
    j: usize,
    k: usize,
    v: Signal,
    norm: f64,
    error: f64,
}
impl Search {
    pub(super) fn explore(
        &mut self,
        net: &Reader,
        base: &Graph,
        axes: &[Axis],
        rng: &mut SplitMix64,
        act: &mut impl FnMut(&[f64]) -> f64,
        r: &mut Report,
    ) -> Option<Graph> {
        if axes.is_empty() {
            return None;
        }
        if let Some(policy) = self.plastic.as_mut() {
            return policy.search(net, base, axes, rng, act, r);
        }
        if let Some(policy) = self.relay.as_mut() {
            return policy.search(net, base, axes, rng, act, r);
        }
        if let Some(policy) = self.recall.as_mut() {
            return policy.search(net, base, axes, rng, act, r);
        }
        self.trace.attempts += 1;
        let mut h = base.clone();
        let mut cells: Vec<_> = axes
            .iter()
            .map(|a| Cell {
                id: a.id,
                signal: [0.; S],
                live: true,
            })
            .collect();
        let mut target = [0.; S];
        for (t, y) in target.iter_mut().enumerate() {
            let q: Vec<_> = (0..base.width)
                .map(|_| (rng.next_u64() % 5) as f64 - 2.)
                .collect();
            *y = act(&q);
            r.calls += 1;
            for a in &mut cells {
                a.signal[t] = q[a.id]
            }
        }
        let power = dot(&target, &target).max(1e-12);
        let mut residual = target;
        let mut basis: Vec<Signal> = vec![];
        let mut pool = Vec::<Proposal>::new();
        let mut start = 0;
        for _ in 0..14 {
            self.trace.rounds += 1;
            // A node enters the pool once. Old unselected proposals compete again
            // only while both sources are still accessible.
            for (i, a) in cells.iter().enumerate().filter(|(_, a)| a.live) {
                for (j, b) in cells.iter().enumerate().filter(|(_, b)| b.live) {
                    if i.max(j) < start {
                        continue;
                    }
                    'channel: for k in 0..4 {
                        self.trace.proposals += 1;
                        let mut v = [0.; S];
                        for (t, x) in v.iter_mut().enumerate() {
                            let Some(value) = run(net, k, a.signal[t], b.signal[t]) else {
                                continue 'channel;
                            };
                            *x = value;
                        }
                        if v == target {
                            let id = h.intern(Node(k, a.id, b.id));
                            let mut done = base.clone();
                            done.root = Some(done.copy_root(&h, id));
                            return Some(done);
                        }
                        let norm = dot(&v, &v);
                        if norm == 0. || cells.iter().any(|c| c.signal == v) {
                            continue;
                        }
                        let error = (power + norm - 2. * dot(&target, &v)) / power;
                        pool.push(Proposal {
                            i,
                            j,
                            k,
                            v,
                            norm,
                            error,
                        });
                    }
                }
            }
            let energy = dot(&residual, &residual);
            let mut best = f64::NEG_INFINITY;
            let mut index = None;
            for (m, p) in pool.iter().enumerate() {
                let projection = if energy < 1e-10 {
                    0.
                } else {
                    dot(&p.v, &residual).abs() / (energy * p.norm).sqrt()
                };
                let score = if matches!(self.mode, Mode::Flat) {
                    0.
                } else {
                    self.w[0] * projection + self.w[1] * p.error / (1. + p.error)
                };
                if score > best {
                    best = score;
                    index = Some(m)
                }
            }
            let win = pool.swap_remove(index?);
            let id = h.intern(Node(win.k, cells[win.i].id, cells[win.j].id));
            let mut direction = win.v;
            for u in &basis {
                remove(&mut direction, u)
            }
            if dot(&direction, &direction) > 1e-10 {
                remove(&mut residual, &direction);
                basis.push(direction)
            }
            // Evaluate remaining response at the measured coordinates. The gate
            // learns whether to retire a used address. Nothing is cloned.
            let mut mass = [0.; 2];
            let mut discrepancy = [0.; 2];
            let keys = [id, cells[win.i].id, cells[win.j].id];
            for t in 0..N {
                let mut q = vec![0.; base.width];
                for a in axes {
                    q[a.id] = a.x[t]
                }
                let mut eval = |q: &[f64]| {
                    keys.map(|key| {
                        h.root = Some(key);
                        h.predict(net, q)
                    })
                };
                let pre = eval(&q);
                for axis in axes {
                    q[axis.id] += 1.;
                    let post = eval(&q);
                    q[axis.id] -= 1.;
                    let delta = post[0]? - pre[0]?;
                    for b in 0..2 {
                        let influence = (post[b + 1]? - pre[b + 1]?).abs();
                        mass[b] += influence;
                        discrepancy[b] += influence * (axis.d[t] - delta).abs();
                    }
                }
            }
            for (b, i) in [win.i, win.j].into_iter().enumerate() {
                let mass = mass[b];
                let discrepancy = discrepancy[b];
                let keep = match self.mode {
                    Mode::Consume => false,
                    Mode::Keep => true,
                    _ => self.w[2] + self.w[3] * discrepancy / (mass + discrepancy + 1e-12) > 0.,
                };
                cells[i].live = keep;
                if keep {
                    self.trace.kept += 1
                } else {
                    self.trace.dropped += 1
                }
                if win.i == win.j {
                    break;
                }
            }
            start = cells.len();
            cells.push(Cell {
                id,
                signal: win.v,
                live: true,
            });
            pool.retain(|p| cells[p.i].live && cells[p.j].live && p.v != win.v);
        }
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn live_sharing_excludes_archive_and_double_port() {
        let mut g = Graph {
            width: 3,
            ..Graph::default()
        };
        let a = g.intern(Node(2, 0, 1));
        let b = g.intern(Node(0, a, 2));
        let c = g.intern(Node(1, a, 0));
        let d = g.intern(Node(0, b, c));
        g.root = Some(d);
        assert_eq!(
            (
                g.structure().nodes,
                g.structure().inputs,
                g.structure().hidden
            ),
            (4, 1, 1)
        );
        g.root = Some(g.intern(Node(2, a, a)));
        assert_eq!(
            (
                g.structure().nodes,
                g.structure().inputs,
                g.structure().hidden
            ),
            (2, 0, 0)
        );
        let mut saved = Graph {
            width: 3,
            ..Graph::default()
        };
        saved.root = Some(saved.copy_root(&g, d));
        assert_eq!(saved.nodes.len(), 4);
        assert_eq!(saved.structure().hidden, 1)
    }
    #[test]
    fn projection_tracks_unexplained_signal() {
        let mut y = [3.; S];
        let x = std::array::from_fn(|i| if i % 2 == 0 { 1. } else { -1. });
        remove(&mut y, &x);
        assert_eq!(y, [3.; S]);
        remove(&mut y, &[1.; S]);
        assert_eq!(y, [0.; S]);
    }
}
