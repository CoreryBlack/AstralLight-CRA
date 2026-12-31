//! A learned gate estimates whether an inherited route will predict another
//! outcome. Only the first receipt can trigger release; credit arrives later.
use super::*;

#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct Persistent {
    pub state: State,
    weights: [f64; 3],
}
impl Persistent {
    // Six four-way selectors fit in three base-16 addresses. Negative codes
    // distinguish this format from the original D bank.
    pub fn pack(&self, f: &Fold, model: &GeneralCraLm) -> Result<GeneralCraLm> {
        let mut m = self.state.pack(f, model)?;
        let mut v = f.prior.bank(&m);
        let o = 2 * m.config().width;
        for i in 0..3 {
            v[o + i] = -1. - v[o + 2 * i] - 4. * v[o + 2 * i + 1];
        }
        v[o + 3..o + 6].copy_from_slice(&self.weights);
        f.prior.commit(&mut m, &v)?;
        Ok(m)
    }
    pub fn unpack(f: &Fold, model: &GeneralCraLm) -> Result<(Self, GeneralCraLm)> {
        f.prior.check(model)?;
        let mut m = model.clone();
        let mut v = f.prior.bank(&m);
        let o = 2 * m.config().width;
        let weights: [f64; 3] = v[o + 3..o + 6].try_into().map_err(|_| invalid())?;
        if !weights.iter().all(|x| x.is_finite()) {
            return Err(invalid());
        }
        for i in (0..3).rev() {
            let code = -1. - v[o + i];
            if !(0.0..16.).contains(&code) || code.fract() != 0. {
                return Err(invalid());
            }
            v[o + 2 * i] = code % 4.;
            v[o + 2 * i + 1] = (code / 4.).floor();
        }
        f.prior.commit(&mut m, &v)?;
        let (state, old) = State::unpack(f, &m)?;
        Ok((Self { state, weights }, old))
    }
}
#[derive(Clone, Copy, PartialEq)]
pub enum Retention {
    Keep,
    Reset,
    Learned,
    OnError,
    Inverted,
    Zero,
    Recall,
    RecallReset,
    RecallKeep,
    RecallError,
}
struct Probe {
    path: Path,
    features: [f64; 3],
    probability: f64,
    kept: bool,
}
impl Probe {
    fn train(self, weights: &mut [f64; 3], hit: bool) {
        let residual = f64::from(hit) - self.probability;
        for (w, x) in weights.iter_mut().zip(self.features) {
            *w += residual * x;
        }
    }
}
#[derive(Default, Serialize)]
pub struct Stats {
    pub kept: usize,
    pub dropped: usize,
    pub released_cells: usize,
    pub verified: usize,
    pub useful_kept: usize,
    pub useful_dropped: usize,
    pub blocked: usize,
}
pub struct Session {
    pub agent: Agent,
    pub stats: Stats,
    weights: [f64; 3],
    rule: Retention,
    pending: [Option<Probe>; ROOTS],
    inherited: bool,
}
impl Session {
    pub fn new(seed: u64, cap: usize, rule: Retention, prior: Option<Persistent>) -> Self {
        let mut agent = Agent::new(seed, Mode::Full, cap);
        let mut weights = [0.; 3];
        let inherited = prior.is_some();
        if let Some(p) = prior {
            weights = p.weights;
            if matches!(
                rule,
                Retention::Recall
                    | Retention::RecallReset
                    | Retention::RecallKeep
                    | Retention::RecallError
            ) {
                for path in &p.state.circuit.paths {
                    for i in 0..3 {
                        for j in 0..3 {
                            if i == j {
                                continue;
                            }
                            let ports = [i, j, 3 - i - j];
                            let bind = |k: usize| ports.get(k).copied().unwrap_or(k);
                            let candidate = path
                                .iter()
                                .map(|g| Gate {
                                    channel: g.channel,
                                    left: bind(g.left),
                                    right: bind(g.right),
                                })
                                .collect();
                            if !agent.recall.contains(&candidate) {
                                agent.recall.push(candidate)
                            }
                        }
                    }
                }
                agent.recall.sort_by_key(Vec::len);
            }
            if matches!(rule, Retention::Reset | Retention::RecallReset) {
                agent.inherit_policy(&p.state)
            } else {
                agent.state = p.state
            }
        }
        Self {
            agent,
            stats: Stats::default(),
            weights,
            rule,
            pending: Default::default(),
            inherited,
        }
    }
    pub fn snapshot(&self) -> Persistent {
        Persistent {
            state: self.agent.state.clone(),
            weights: self.weights,
        }
    }
    pub fn observe(&mut self, net: &Reader, cue: usize, r: Receipt) -> Result<Option<Point>> {
        if cue >= ROOTS || !valid(r.observed) || !r.input.iter().copied().all(valid) {
            return Err(invalid());
        }
        let a = &mut self.agent;
        let mut first_prediction = None;
        if self.inherited
            && !matches!(
                self.rule,
                Retention::Keep | Retention::Reset | Retention::RecallKeep | Retention::RecallReset
            )
        {
            if a.memory[cue].rows.is_empty() {
                let path = a.state.circuit.paths[cue].clone();
                if !a.room(path.len() * 2 + 1) {
                    return Ok(None);
                }
                let pred = net.propagate(&path, r.input);
                first_prediction = Some(pred);
                a.cost.channel += path.len();
                a.cost.rank += 1;
                let hit = matches_output(pred, r.observed);
                let features = [1., if hit { 1. } else { -1. }, (path.len() - 1) as f64 / 3.];
                let logit: f64 = features.iter().zip(self.weights).map(|(x, w)| x * w).sum();
                let probability = 1. / (1. + (-logit).exp());
                let kept = match self.rule {
                    Retention::OnError | Retention::RecallError => hit,
                    Retention::Inverted => probability < 0.5,
                    _ => probability >= 0.5,
                };
                if kept {
                    self.stats.kept += 1
                } else {
                    self.stats.dropped += 1;
                    self.stats.released_cells += path.len() - 1;
                    a.state.circuit.paths[cue] = Circuit::new().paths[cue].clone()
                }
                self.pending[cue] = Some(Probe {
                    path,
                    features,
                    probability,
                    kept,
                });
            } else if let Some(probe) = self.pending[cue].take() {
                if a.room(probe.path.len() + 3 + a.state.circuit.paths[cue].len()) {
                    let hit = matches_output(net.propagate(&probe.path, r.input), r.observed);
                    a.cost.channel += probe.path.len();
                    a.cost.gradient += 3;
                    self.stats.verified += 1;
                    if hit && probe.kept {
                        self.stats.useful_kept += 1
                    }
                    if hit && !probe.kept {
                        self.stats.useful_dropped += 1
                    }
                    if self.rule != Retention::Zero {
                        probe.train(&mut self.weights, hit)
                    }
                }
            }
        }
        let prediction = a.observe(net, cue, r)?;
        // Diagnostic only: a supported parent cannot fit because another
        // unconfirmed inherited path still occupies more than one cell.
        let lens = a.state.circuit.lengths();
        let free = CELLS - lens.iter().sum::<usize>() + lens[cue];
        if !a.memory[cue].consistent
            && (0..ROOTS).any(|k| {
                k != cue && a.memory[k].consistent && a.memory[k].rows.len() >= 2 && lens[k] >= free
            })
            && (0..ROOTS).any(|k| k != cue && !a.memory[k].consistent && lens[k] > 1)
        {
            self.stats.blocked += 1
        }
        Ok(first_prediction.unwrap_or(prediction))
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn delayed_outcome_changes_sign() {
        let mut w = [0.; 3];
        for hit in [false, true, true] {
            Probe {
                path: vec![],
                features: [1., -1., 0.],
                probability: 0.5,
                kept: false,
            }
            .train(&mut w, hit);
        }
        assert_eq!(w, [0.5, -0.5, 0.]);
    }

    #[test]
    fn released_bindings_preserve_only_valid_local_references() {
        let mut prior = Session::new(4, 0, Retention::Keep, None).snapshot();
        prior.state.circuit.paths[0].push(Gate {
            channel: 2,
            left: 3,
            right: 2,
        });
        let session = Session::new(5, 0, Retention::RecallReset, Some(prior));
        assert_eq!(session.agent.state.circuit, Circuit::new());
        let pairs: Vec<_> = session
            .agent
            .recall
            .iter()
            .filter(|p| p.len() == 2)
            .collect();
        assert_eq!(pairs.len(), 6);
        for p in pairs {
            assert_eq!(p[1].left, 3);
            assert_eq!(coverage(p), 3);
        }
        assert_eq!(session.agent.cost.total(), 0);
    }
}
