//! Bounded recurrent graph over the checkpoint's shared bilinear channels.
//! Source 0 is the previous state, 1 and 2 are the current sensory ports.
//! Further sources reference earlier activations of the current tick.
pub mod address;
pub mod flux;
pub mod inquiry;
pub mod meta;
pub mod morph;
use super::*;
use crate::rng::SplitMix64;
use serde::Serialize;

const ROOTS: usize = 3;
const CELLS: usize = 6;
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
pub enum Arm {
    A,
    B,
    C,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Serialize)]
struct Gate {
    channel: usize,
    left: usize,
    right: usize,
}
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct Circuit {
    paths: [Vec<Gate>; ROOTS],
}
#[derive(Clone, Copy)]
pub struct Receipt {
    pub input: [Point; 3],
    pub observed: Point,
}
#[derive(Serialize)]
pub struct Update {
    pub predicted: Option<Point>,
    pub calls: usize,
    pub proposals: usize,
    pub correct_before: usize,
    pub correct_after: usize,
    pub changed: bool,
    pub lengths: [usize; ROOTS],
}
fn invalid() -> Error {
    Error::Value("invalid recurrent routing".into())
}
fn valid(p: Point) -> bool {
    p[1] != 0.
        && p.iter()
            .all(|v| v.is_finite() && v.abs() <= 9007199254740991.)
}
impl Reader {
    fn activate(&self, gate: Gate, state: &[Point], mode: Control) -> Option<Point> {
        let addr = if matches!(mode, Control::Identity) {
            gate.channel
        } else {
            *self.route.get(gate.channel)?
        } ^ usize::from(matches!(mode, Control::Permute));
        let p = apply(
            self.weights.get(8 * addr..8 * addr + 8)?,
            *state.get(gate.left)?,
            *state.get(gate.right)?,
        );
        valid(p).then_some(p)
    }
    pub(super) fn primitive(&self, k: usize, x: Point, y: Point, mode: Control) -> Option<Point> {
        self.activate(
            Gate {
                channel: k,
                left: 0,
                right: 1,
            },
            &[x, y],
            mode,
        )
    }
    fn propagate(&self, path: &[Gate], input: [Point; 3]) -> Option<Point> {
        let mut h = [[0.; 2]; 3 + CELLS];
        h[..3].copy_from_slice(&input);
        for (j, &gate) in path.iter().enumerate() {
            h[3 + j] = self.activate(gate, &h[..3 + j], Control::Full)?;
        }
        Some(h[2 + path.len()])
    }
}
impl Circuit {
    pub fn new() -> Self {
        Self {
            paths: std::array::from_fn(|i| {
                vec![Gate {
                    channel: i,
                    left: 0,
                    right: 1,
                }]
            }),
        }
    }
    pub fn lengths(&self) -> [usize; ROOTS] {
        self.paths.each_ref().map(Vec::len)
    }
    pub fn tick(&self, net: &Reader, cue: usize, input: [Point; 3]) -> Option<Point> {
        if !input.iter().all(|&p| valid(p)) {
            return None;
        }
        net.propagate(self.paths.get(cue)?, input)
    }
    /// Retrieve a route only if every calibration outcome agrees and
    /// precisely one route survives. No tuning or state writes here.
    pub fn identify(&self, net: &Reader, examples: &[Receipt]) -> Option<usize> {
        let mut candidates = (0..ROOTS).filter(|&cue| {
            examples.iter().all(|e| {
                valid(e.observed) && matches_output(self.tick(net, cue, e.input), e.observed)
            })
        });
        let first = candidates.next()?;
        candidates.next().is_none().then_some(first)
    }
    pub fn stream(
        &self,
        net: &Reader,
        mut h: Point,
        events: &[(usize, Point, Point)],
    ) -> Vec<Point> {
        let mut out = Vec::with_capacity(events.len());
        for &(cue, a, b) in events {
            let Some(next) = self.tick(net, cue, [h, a, b]) else {
                break;
            };
            h = next;
            out.push(h);
        }
        out
    }
    /// Convert 24 route logits to six hard choices. Their 18 free coordinates
    /// store up to six learned triples. The chain boundaries follow from source
    /// indices, so no task programs or auxiliary tables are saved.
    pub fn pack(&self, layout: &Fold, model: &GeneralCraLm) -> Result<GeneralCraLm> {
        layout.prior.check(model)?;
        let mut m = model.clone();
        let offset = 2 * m.config().width;
        let routes = layout.prior.routes(&m)?;
        let mut v = layout.prior.bank(&m);
        let dst = &mut v[offset..offset + 24];
        dst.fill(-1.);
        for (s, k) in dst.iter_mut().zip(routes) {
            *s = k as f64;
        }
        for (triple, g) in dst[6..]
            .chunks_exact_mut(3)
            .zip(self.paths.iter().flatten())
        {
            triple.copy_from_slice(&[g.channel as f64, g.left as f64, g.right as f64]);
        }
        layout.prior.commit(&mut m, &v)?;
        Ok(m)
    }
    pub fn unpack(layout: &Fold, model: &GeneralCraLm) -> Result<(Self, GeneralCraLm)> {
        layout.prior.check(model)?;
        let mut m = model.clone();
        let offset = 2 * m.config().width;
        let mut v = layout.prior.bank(&m);
        let src = v[offset..offset + 24].to_vec();
        let mut paths: Vec<Vec<Gate>> = vec![];
        let mut padding = false;
        for t in src[6..].chunks_exact(3) {
            if t == [-1.; 3] {
                padding = true;
                continue;
            }
            if padding
                || t.iter()
                    .any(|x| !x.is_finite() || x.fract() != 0. || *x < 0.)
                || t[0] >= CHANNELS as f64
            {
                return Err(invalid());
            }
            let gate = Gate {
                channel: t[0] as usize,
                left: t[1] as usize,
                right: t[2] as usize,
            };
            let high = gate.left.max(gate.right);
            if high < 3 {
                paths.push(vec![])
            }
            let p = paths.last_mut().ok_or_else(invalid)?;
            if !p.is_empty() && high != 2 + p.len() {
                return Err(invalid());
            }
            p.push(gate);
        }
        for (i, &id) in src[..6].iter().enumerate() {
            if !(0.0..4.0).contains(&id) || id.fract() != 0. {
                return Err(invalid());
            }
            let row = &mut v[offset + i * 4..offset + i * 4 + 4];
            row.fill(0.);
            row[id as usize] = 1.;
        }
        layout.prior.commit(&mut m, &v)?;
        Ok((
            Self {
                paths: paths.try_into().map_err(|_| invalid())?,
            },
            m,
        ))
    }
}
impl Default for Circuit {
    fn default() -> Self {
        Self::new()
    }
}

pub struct Learner {
    pub circuit: Circuit,
    arm: Arm,
    history: [Vec<Receipt>; ROOTS],
    // Training-only cursors. Discard before evaluation.
    seed: u64,
    progress: [[usize; CELLS]; ROOTS],
    fixed: [usize; ROOTS],
}
fn matches_output(pred: Option<Point>, y: Point) -> bool {
    pred.is_some_and(|p| p[0] * y[1] == p[1] * y[0])
}
impl Learner {
    pub fn new(arm: Arm, seed: u64) -> Self {
        Self {
            circuit: Circuit::new(),
            arm,
            history: Default::default(),
            seed,
            fixed: [CELLS / ROOTS; ROOTS],
            progress: [[0; CELLS]; ROOTS],
        }
    }
    pub fn fixed(seed: u64, limits: [usize; ROOTS]) -> Result<Self> {
        if limits.iter().any(|&x| x == 0 || x > CELLS) || limits.iter().sum::<usize>() != CELLS {
            return Err(invalid());
        }
        let mut learner = Self::new(Arm::B, seed);
        learner.fixed = limits;
        Ok(learner)
    }
    /// Discrete optimization on past receipts, without path labels. Budget is
    /// measured in channel activations, charging the entire proposed path even
    /// on invalid outputs. All variants see the same external interactions.
    pub fn observe(
        &mut self,
        net: &Reader,
        cue: usize,
        r: Receipt,
        budget: usize,
    ) -> Result<Update> {
        if cue >= ROOTS || !valid(r.observed) || !r.input.iter().all(|&p| valid(p)) {
            return Err(invalid());
        }
        let pred = self.circuit.tick(net, cue, r.input);
        let history = &mut self.history[cue];
        history.push(r);
        let old = &self.circuit.paths[cue];
        let mut best = old.clone();
        let before = history
            .iter()
            .filter(|e| matches_output(net.propagate(old, e.input), e.observed))
            .count();
        let mut hits = before;
        let mut calls = 0;
        let mut proposals = 0;
        let max = match self.arm {
            Arm::A => 1,
            Arm::B => self.fixed[cue],
            Arm::C => CELLS - self.circuit.lengths().iter().sum::<usize>() + old.len(),
        };
        if before != history.len() {
            // Mixed-radix routing: two free sources at the head. Later gates
            // must consume the previous activation, plus any visible source.
            let mut count = 1;
            'growth: for len in 1..=max {
                count *= if len == 1 {
                    CHANNELS * 9
                } else {
                    CHANNELS * (2 * (len + 2) + 1)
                };
                let mut rng =
                    SplitMix64::new(self.seed ^ ((cue * CELLS + len) as u64).wrapping_mul(100003));
                let start = rng.next_u64() as usize % count;
                let mut stride = rng.next_u64() as usize % count;
                while gcd(stride, count) != 1 {
                    stride = (stride + 1) % count;
                }
                // With a deterministic environment, one contradiction eliminates
                // a proposal for the rest of this stationary stream.
                let cursor = &mut self.progress[cue][len - 1];
                for trial in *cursor..count {
                    let mut code =
                        ((start as u128 + trial as u128 * stride as u128) % count as u128) as usize;
                    let mut proposal = Vec::with_capacity(len);
                    for j in 0..len {
                        let channel = code % CHANNELS;
                        code /= CHANNELS;
                        let last = 2 + j;
                        let (left, right) = if j == 0 {
                            let q = code % 9;
                            code /= 9;
                            (q / 3, q % 3)
                        } else {
                            let k = code % (2 * last + 1);
                            code /= 2 * last + 1;
                            if k <= last {
                                (last, k)
                            } else {
                                (k - last - 1, last)
                            }
                        };
                        proposal.push(Gate {
                            channel,
                            left,
                            right,
                        });
                    }
                    proposals += 1;
                    let mut consistent = true;
                    for ex in history.iter().rev() {
                        if calls + len > budget {
                            break 'growth;
                        }
                        calls += len;
                        if !matches_output(net.propagate(&proposal, ex.input), ex.observed) {
                            consistent = false;
                            break;
                        }
                    }
                    *cursor = trial + 1;
                    if consistent {
                        best = proposal;
                        hits = history.len();
                        break 'growth;
                    }
                }
            }
        }
        let changed = &best != old;
        self.circuit.paths[cue] = best;
        Ok(Update {
            predicted: pred,
            calls,
            proposals,
            correct_before: before,
            correct_after: hits,
            changed,
            lengths: self.circuit.lengths(),
        })
    }
}
fn gcd(mut a: usize, mut b: usize) -> usize {
    while b != 0 {
        (a, b) = (b, a % b)
    }
    a
}

#[cfg(test)]
mod tests {
    use super::*;
    fn reader() -> Reader {
        // Four distinguishable two-coordinate test channels.
        let mut w = vec![0.; 40];
        for (k, v) in [
            [0., 1., 1., 0.],
            [0., 1., -1., 0.],
            [1., 0., 0., 0.],
            [0., 0., 0., 1.],
        ]
        .iter()
        .enumerate()
        {
            w[8 * k..8 * k + 4].copy_from_slice(v);
            w[8 * k + 7] = 1.;
        }
        Reader {
            weights: w,
            route: [0, 1, 2, 3],
            votes: vec![],
        }
    }
    fn receipt(x: f64, y: f64, z: f64, t: f64) -> Receipt {
        Receipt {
            input: [[x, 1.], [y, 1.], [z, 1.]],
            observed: [t, 1.],
        }
    }
    #[test]
    fn no_receipt_or_no_budget_cannot_grow() {
        let mut l = Learner::new(Arm::C, 29);
        let before = l.circuit.clone();
        let r = receipt(3., 4., 2., 11.);
        let m = reader();
        let u = l.observe(&m, 1, r, 0).unwrap();
        assert_eq!(u.calls, 0);
        assert_eq!(before, l.circuit);
        assert!(l.observe(&m, 3, r, 12).is_err());
        assert!(
            l.observe(
                &m,
                1,
                Receipt {
                    observed: [1., 0.],
                    ..r
                },
                12
            )
            .is_err()
        );
        assert!(Learner::fixed(1, [3, 2, 2]).is_err());
    }
    #[test]
    fn unique_identification_and_recurrent_state() {
        let m = reader();
        let c = Circuit::new();
        assert_eq!(c.identify(&m, &[]), None);
        assert_eq!(c.identify(&m, &[receipt(2., 2., 1., 4.)]), None);
        assert_eq!(c.identify(&m, &[receipt(3., 4., 0., 12.)]), Some(2));
        assert_eq!(
            c.stream(
                &m,
                [2., 1.],
                &[(0, [3., 1.], [0., 1.]), (2, [4., 1.], [0., 1.])]
            ),
            vec![[5., 1.], [20., 1.]]
        );
    }
    #[test]
    fn feedback_can_replace_a_spurious_short_path() {
        let m = reader();
        let mut l = Learner::new(Arm::C, 313);
        let unchanged = l.circuit.paths[0].clone();
        for i in 1..10 {
            let v = i as f64;
            let x = if i <= 2 { 1. } else { v + 1. };
            let r = receipt(v, x, 2. * v + 1., v + x * (v + 1.));
            let u = l.observe(&m, 2, r, 120000).unwrap();
            assert!(u.calls <= 120000);
            assert!(u.lengths.iter().sum::<usize>() <= CELLS);
        }
        // b=2h+1 in all nine observations. A route can fit every row
        // without learning the off-manifold effect of changing b.
        let ambiguous = l.circuit.clone();
        assert!(
            l.history[2]
                .iter()
                .all(|e| matches_output(ambiguous.tick(&m, 2, e.input), e.observed))
        );
        eprintln!(
            "before {:?} prediction {:?}",
            ambiguous,
            ambiguous.tick(&m, 2, [[11., 1.], [5., 1.], [8., 1.]])
        );
        for r in [
            receipt(3., 2., -1., -5.),
            receipt(-2., 3., 4., 16.),
            receipt(2., -1., 5., -1.),
        ] {
            l.observe(&m, 2, r, 160000).unwrap();
        }
        eprintln!("after {:?}", l.circuit);
        assert_ne!(ambiguous, l.circuit);
        assert_eq!(l.circuit.paths[0], unchanged);
        assert_eq!(l.circuit.lengths()[2], 3);
        assert!(matches_output(
            l.circuit.tick(&m, 2, [[11., 1.], [5., 1.], [8., 1.]]),
            [-4., 1.]
        ));
    }
}
