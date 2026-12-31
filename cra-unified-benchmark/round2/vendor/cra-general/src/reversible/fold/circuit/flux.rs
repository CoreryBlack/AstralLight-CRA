//! Outcome-driven controller with soft evidence and a shared three-port
//! association tensor. No calls to the previous inquiry or renewal protocol.
use super::{address::Binding, *};
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct Flux {
    circuit: Circuit,
    pub w: [f64; 16],
}
#[derive(Clone, Copy, PartialEq, Debug)]
pub enum Mode {
    Full,
    Hold,
    Always,
    RandomInput,
    FlatEvidence,
    EqualTrust,
    RandomCue,
    IgnoreTrace,
}
#[derive(Clone, Copy, Debug, PartialEq, Serialize, serde::Deserialize)]
struct Link {
    ports: [usize; 3],
    methods: [usize; 3],
}
#[derive(Default, Debug, Serialize)]
pub struct Action {
    pub queries: usize,
    pub opened: bool,
    pub changed: bool,
    pub confidence: f64,
    pub internal: usize,
}
/// Session storage contains no examples, answer cache or reference feedback.
/// Restoration seeds a new exploration stream without changing the binding.
#[derive(Serialize, serde::Deserialize)]
pub struct Memory {
    n: usize,
    link: Option<Link>,
    trace: f64,
}
pub struct Mind {
    n: usize,
    rng: SplitMix64,
    link: Option<Link>,
    trace: f64,
}
struct Evidence {
    n: usize,
    logits: Vec<[[f64; 3]; 3]>,
    counts: [usize; 3],
    margin: [f64; 3],
    focus: Vec<f64>,
    guess: Option<Link>,
    confidence: f64,
}
fn saturate(x: f64) -> f64 {
    x / (1. + x)
}
fn noise(r: &mut SplitMix64) -> f64 {
    2. * (r.next_u64() >> 11) as f64 / 9007199254740992. - 1.
}
fn top(scores: [f64; 3]) -> (usize, f64, f64) {
    let mut best = 0;
    for i in 1..3 {
        if scores[i] > scores[best] {
            best = i
        }
    }
    let next = scores[(best + 1) % 3].max(scores[(best + 2) % 3]);
    (best, scores[best], scores[best] - next)
}
impl Flux {
    pub fn new(c: Circuit) -> Self {
        Self {
            circuit: c,
            w: [0.; 16],
        }
    }
    pub fn pack(&self, f: &Fold, m: &GeneralCraLm) -> Result<GeneralCraLm> {
        let mut out = self.circuit.pack(f, m)?;
        let mut v = f.prior.bank(&out);
        let o = 2 * out.config().width;
        let old = v[o..o + 24].to_vec();
        for i in 0..2 {
            let a = &old[3 * i..];
            v[o + i] = -100. - a[0] - 4. * a[1] - 16. * a[2];
        }
        for (i, t) in old[6..].chunks_exact(3).enumerate() {
            v[o + 2 + i] = if t[0] < 0. {
                -1.
            } else {
                t[0] + 4. * t[1] + 32. * t[2]
            };
        }
        v[o + 8..o + 24].copy_from_slice(&self.w);
        f.prior.commit(&mut out, &v)?;
        Ok(out)
    }
    pub fn unpack(f: &Fold, m: &GeneralCraLm) -> Result<(Self, GeneralCraLm)> {
        f.prior.check(m)?;
        let mut out = m.clone();
        let mut v = f.prior.bank(&out);
        let o = 2 * m.config().width;
        let src = v[o..o + 24].to_vec();
        for (i, &a) in src[..8].iter().enumerate() {
            let x = if i < 2 { -100. - a } else { a };
            if x.fract() != 0. || !(if i < 2 { 0.0..64. } else { -1.0..256. }).contains(&x) {
                return Err(invalid());
            }
            let k = x as usize;
            let t = if i < 2 {
                [(k % 4) as f64, (k / 4 % 4) as f64, (k / 16) as f64]
            } else if x < 0. {
                [-1.; 3]
            } else {
                [(k % 4) as f64, (k / 4 % 8) as f64, (k / 32) as f64]
            };
            v[o + 3 * i..o + 3 * i + 3].copy_from_slice(&t);
        }
        f.prior.commit(&mut out, &v)?;
        let (circuit, old) = Circuit::unpack(f, &out)?;
        Ok((
            Self {
                circuit,
                w: src[8..].try_into().map_err(|_| invalid())?,
            },
            old,
        ))
    }
    pub fn start(&self, n: usize, seed: u64) -> Result<Mind> {
        if !(3..=32).contains(&n) {
            return Err(invalid());
        }
        Ok(Mind {
            n,
            rng: SplitMix64::new(seed),
            link: None,
            trace: 0.,
        })
    }
    pub fn tick(
        &self,
        net: &Reader,
        b: &Binding,
        cue: usize,
        x: &[Option<Point>],
    ) -> Option<Point> {
        let m = (*b.methods.get(cue)?)?;
        let mut input = [[0., 1.]; 3];
        for g in self.circuit.paths.get(m)? {
            for i in [g.left, g.right] {
                if i < 3 {
                    input[i] = (*x.get(b.objects[i]?)?)?
                }
            }
        }
        self.circuit.tick(net, m, input)
    }
    pub fn observe(
        &self,
        net: &Reader,
        mind: &mut Mind,
        cue: usize,
        x: &[f64],
        y: f64,
        mode: Mode,
        mut act: impl FnMut(usize, &[f64]) -> f64,
    ) -> Result<Action> {
        if cue >= 3 || x.len() != mind.n || !y.is_finite() || x.iter().any(|u| !u.is_finite()) {
            return Err(invalid());
        }
        let mut a = Action::default();
        let pred = mind.link.and_then(|l| {
            self.circuit
                .tick(net, l.methods[cue], l.ports.map(|j| [x[j], 1.]))
        });
        let d = pred.map_or(0., |[u, v]| saturate((u / v - y).abs()));
        let w = self.w;
        let gate = w[0] + w[1] * d + w[2] * mind.trace + w[3] * f64::from(pred.is_none());
        mind.trace = if mode == Mode::IgnoreTrace {
            0.
        } else {
            0.5 * mind.trace + d
        };
        if (mode == Mode::Hold && mind.link.is_some()) || (mode != Mode::Always && gate <= 0.) {
            return Ok(a);
        }
        a.opened = true;
        let mut e = Evidence::new(mind.n);
        let mut previous = vec![0.; mind.n];
        // The first receipt and all subsequent interventions use the same
        // representation. No row is filtered or replaced with a teacher label.
        // The relative gain on a passive receipt is learned. An active
        // measurement and the original observation need not be equally useful.
        let gain = if mode == Mode::EqualTrust {
            1.
        } else {
            2. / (1. + (-w[14]).exp())
        };
        e.absorb(self, net, cue, x, y, mode, gain)?;
        loop {
            a.internal += 3 * e.logits.len();
            a.confidence = e.confidence;
            if w[6] + w[7] * e.confidence + w[8] * a.queries as f64 / 12. <= 0. || a.queries == 12 {
                break;
            }
            let c = (0..3)
                .max_by(|&i, &j| {
                    let score = |k: usize| w[9] * e.margin[k] + w[10] * e.counts[k] as f64;
                    score(i).total_cmp(&score(j))
                })
                .unwrap();
            let c = if mode == Mode::RandomCue {
                (mind.rng.next_u64() % 3) as usize
            } else {
                c
            };
            for (j, z) in previous.iter_mut().enumerate() {
                let r = noise(&mut mind.rng);
                let u = if mode == Mode::RandomInput {
                    r
                } else {
                    w[11]
                        + w[12] * r
                        + w[13] * (2. * j as f64 / (mind.n - 1) as f64 - 1.)
                        + w[15] * e.focus[j]
                };
                *z = (32. * u / (1. + u.abs())).round();
            }
            let out = act(c, &previous);
            if !out.is_finite() {
                return Err(invalid());
            }
            e.absorb(self, net, c, &previous, out, mode, 1.)?;
            a.queries += 1;
        }
        if let Some(new) = e.guess {
            a.changed = mind.link != Some(new);
            mind.link = Some(new);
        }
        Ok(a)
    }
}
impl Mind {
    pub fn memory(&self) -> Memory {
        Memory {
            n: self.n,
            link: self.link,
            trace: self.trace,
        }
    }
    pub fn restore(&mut self, saved: Memory) -> Result<()> {
        if saved.n != self.n
            || !(0.0..=2.).contains(&saved.trace)
            || saved.link.is_some_and(|l| {
                l.ports.iter().any(|&i| i >= self.n) || l.methods.iter().any(|&i| i >= ROOTS)
            })
        {
            return Err(invalid());
        }
        self.trace = saved.trace;
        self.link = saved.link;
        Ok(())
    }
    pub fn binding(&self) -> Binding {
        Binding {
            objects: std::array::from_fn(|j| self.link.map(|l| l.ports[j])),
            methods: std::array::from_fn(|j| self.link.map(|l| l.methods[j])),
        }
    }
}
impl Evidence {
    fn new(n: usize) -> Self {
        Self {
            n,
            logits: vec![[[0.; 3]; 3]; n * n * n],
            counts: [0; 3],
            margin: [0.; 3],
            focus: vec![0.; n],
            guess: None,
            confidence: 0.,
        }
    }
    fn absorb(
        &mut self,
        model: &Flux,
        net: &Reader,
        c: usize,
        x: &[f64],
        y: f64,
        mode: Mode,
        gain: f64,
    ) -> Result<()> {
        let n = self.n;
        self.counts[c] += 1;
        let mut best = f64::NEG_INFINITY;
        let mut runner = best;
        let mut current = None;
        let mut margins = [0.; 3];
        let mut scores = Vec::with_capacity(self.logits.len());
        for (idx, l) in self.logits.iter_mut().enumerate() {
            let ports = [idx % n, (idx / n) % n, idx / (n * n)];
            let input = ports.map(|j| [x[j], 1.]);
            for (m, v) in l[c].iter_mut().enumerate() {
                let [u, t] = model.circuit.tick(net, m, input).ok_or_else(invalid)?;
                let delta = (u / t - y).abs();
                if mode != Mode::FlatEvidence {
                    *v += gain * (model.w[4] * saturate(delta) + model.w[5] * delta.ln_1p());
                }
            }
            let top3 = l.map(top);
            let score = top3.iter().map(|r| r.1).sum::<f64>();
            scores.push(score);
            if score > best {
                runner = best;
                best = score;
                current = Some(Link {
                    ports,
                    methods: top3.map(|z| z.0),
                });
                margins = top3.map(|z| saturate(z.2));
            } else if score > runner {
                runner = score
            }
        }
        self.margin = margins;
        self.confidence = margins.into_iter().fold(saturate(best - runner), f64::min);
        self.guess = current.filter(|_| self.confidence > 0.);
        self.focus.fill(0.);
        let mut den = 0.;
        for (idx, s) in scores.into_iter().enumerate() {
            let p = (s - best).exp();
            den += p;
            for i in [idx % n, idx / n % n, idx / (n * n)] {
                self.focus[i] += p
            }
        }
        for z in &mut self.focus {
            *z /= den;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn snapshot_does_not_accept_stale_shape_or_bad_indices() {
        let a = Flux::new(Circuit::new());
        let mut m = a.start(4, 1).unwrap();
        let mut other = a.start(5, 1).unwrap();
        assert!(other.restore(m.memory()).is_err());
        m.link = Some(Link {
            ports: [2, 1, 3],
            methods: [2, 1, 0],
        });
        let bytes = serde_json::to_vec(&m.memory()).unwrap();
        let mut restored = a.start(4, 2).unwrap();
        restored
            .restore(serde_json::from_slice(&bytes).unwrap())
            .unwrap();
        assert_eq!(restored.link, m.link);
        let mut bad = m.memory();
        bad.link.as_mut().unwrap().ports[0] = 4;
        assert!(restored.restore(bad).is_err());
        assert_eq!(restored.link, m.link);
    }
    #[test]
    fn ties_are_not_evidence_for_one_method() {
        assert_eq!(top([4., 4., 0.]).2, 0.);
        assert_eq!(top([2., 4., -3.]), (1, 4., 2.));
    }
    #[test]
    fn bounded_workspace_and_cold_state() {
        let a = Flux::new(Circuit::new());
        for n in [0, 2, 33, usize::MAX] {
            assert!(a.start(n, 1).is_err());
        }
        let m = a.start(8, 1).unwrap();
        assert!(m.binding().methods.iter().all(Option::is_none));
        assert!(m.binding().objects.iter().all(Option::is_none));
    }
}
