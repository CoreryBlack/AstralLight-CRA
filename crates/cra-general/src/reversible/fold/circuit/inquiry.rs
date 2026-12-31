//! Active observation of opaque objects. The agent owns the query, the
//! environment only returns an outcome. No equation or named operation here.
use super::{
    address::{Address, Binding},
    *,
};
type Features = [f64; 4];
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct Initiative {
    pub model: Address,
    pub weights: Features,
}
#[derive(Clone, Copy, PartialEq)]
pub enum Choice {
    Learned,
    Random,
    Disagreement,
    Reverse,
}
#[derive(Clone, Serialize)]
pub struct Query {
    pub cue: usize,
    pub input: Vec<f64>,
    pub value: f64,
}
#[derive(Clone, Copy)]
struct Action {
    cue: usize,
    bit: usize,
    level: usize,
}
type Table = [[f64; 8]; ROOTS];
struct Trial {
    action: Action,
    features: Features,
}
pub struct Session {
    n: usize,
    levels: Vec<[f64; 2]>,
    forecasts: Vec<Table>,
    methods: [u8; ROOTS],
    groups: Vec<u8>,
    trials: Vec<(Action, f64)>,
    pending: Option<Trial>,
    rng: SplitMix64,
    weights: Features,
    limit: usize,
    pub evaluated: usize,
    pub expanded: bool,
}
fn single(mask: u8) -> Option<usize> {
    (mask.count_ones() == 1).then(|| mask.trailing_zeros() as usize)
}
fn value(w: Features, f: Features) -> f64 {
    w.into_iter().zip(f).map(|(a, b)| a * b).sum()
}
impl Initiative {
    // The old six integer codes use 12 + 3*17 bits. Store them in two
    // exactly representable integers, keeping all continuous parameters.
    pub fn pack(&self, f: &Fold, m: &GeneralCraLm) -> Result<GeneralCraLm> {
        let mut out = self.model.pack(f, m)?;
        let mut v = f.prior.bank(&out);
        let o = 2 * out.config().width;
        let mut lo = 0u64;
        for i in 0..3 {
            lo |= ((-v[o + i] - 1.) as u64) << (4 * i);
        }
        lo |= ((-v[o + 6] - 2.) as u64) << 12;
        let hi = (-v[o + 7] - 2.) as u64 | (((-v[o + 8] - 2.) as u64) << 17);
        v[o] = -32. - lo as f64;
        v[o + 1] = hi as f64;
        for (i, w) in [2, 6, 7, 8].into_iter().zip(self.weights) {
            v[o + i] = w;
        }
        f.prior.commit(&mut out, &v)?;
        Ok(out)
    }
    pub fn unpack(f: &Fold, m: &GeneralCraLm) -> Result<(Self, GeneralCraLm)> {
        f.prior.check(m)?;
        let mut out = m.clone();
        let mut v = f.prior.bank(&out);
        let o = 2 * out.config().width;
        let (l, h) = (-v[o] - 32., v[o + 1]);
        if l.fract() != 0.
            || h.fract() != 0.
            || !(0.0..536870912.).contains(&l)
            || !(0.0..17179869184.).contains(&h)
        {
            return Err(invalid());
        }
        let weights = [2, 6, 7, 8].map(|i| v[o + i]);
        if weights.iter().any(|x| !x.is_finite()) {
            return Err(invalid());
        }
        let (lo, hi) = (l as u64, h as u64);
        for i in 0..3 {
            v[o + i] = -1. - ((lo >> (4 * i)) & 15) as f64;
        }
        for (i, k) in [lo >> 12, hi & 131071, hi >> 17].into_iter().enumerate() {
            v[o + 6 + i] = -2. - k as f64;
        }
        f.prior.commit(&mut out, &v)?;
        let (model, old) = Address::unpack(f, &out)?;
        Ok((Self { model, weights }, old))
    }
    /// Persist one familiar context. The high bits of existing discrete
    /// registers are used only for addresses, never for example answers.
    pub fn consolidate(
        &self,
        f: &Fold,
        m: &GeneralCraLm,
        session: &Session,
    ) -> Result<GeneralCraLm> {
        if session.n > 32 || session.pending.is_some() {
            return Err(invalid());
        }
        let b = session.binding();
        let mut code = 1u64;
        for id in b.methods {
            code = code * 4 + id.ok_or_else(invalid)? as u64;
        }
        for id in b.objects {
            code = code * 32 + id.ok_or_else(invalid)? as u64;
        }
        let mut out = self.pack(f, m)?;
        let mut v = f.prior.bank(&out);
        let o = 2 * out.config().width;
        v[o] -= (code << 29) as f64;
        v[o + 1] += ((session.n as u64) << 34) as f64;
        f.prior.commit(&mut out, &v)?;
        Ok(out)
    }
    pub fn recall(f: &Fold, m: &GeneralCraLm, n: usize) -> Result<(Self, GeneralCraLm, Binding)> {
        f.prior.check(m)?;
        let mut out = m.clone();
        let mut v = f.prior.bank(&out);
        let o = 2 * out.config().width;
        let raw = -v[o] - 32.;
        let hi = v[o + 1];
        if !(2..=32).contains(&n)
            || raw.fract() != 0.
            || hi.fract() != 0.
            || hi < 0.
            || raw < 0.
            || ((hi as u64) >> 34) != n as u64
        {
            return Err(invalid());
        }
        let mut code = (raw as u64) >> 29;
        let mut b = Binding {
            methods: [None; 3],
            objects: [None; 3],
        };
        for id in b.objects.iter_mut().rev() {
            let i = (code % 32) as usize;
            if i >= n {
                return Err(invalid());
            }
            *id = Some(i);
            code /= 32;
        }
        for id in b.methods.iter_mut().rev() {
            let i = (code % 4) as usize;
            if i >= ROOTS {
                return Err(invalid());
            }
            *id = Some(i);
            code /= 4;
        }
        if code != 1 {
            return Err(invalid());
        }
        v[o] = -32. - ((raw as u64) & ((1 << 29) - 1)) as f64;
        v[o + 1] = ((hi as u64) & ((1 << 34) - 1)) as f64;
        f.prior.commit(&mut out, &v)?;
        let (model, old) = Self::unpack(f, &out)?;
        Ok((model, old, b))
    }
    pub fn start(&self, net: &Reader, n: usize, seed: u64, limit: usize) -> Result<Session> {
        if !(2..=1024).contains(&n) {
            return Err(invalid());
        }
        let mut rng = SplitMix64::new(seed);
        let mut levels: Vec<[f64; 2]> = vec![];
        let mut forecasts = vec![];
        // A small action space of two-level group interventions. Generate
        // different levels each episode, never enumerate object assignments.
        let mut pool: Vec<_> = (-4..=4).map(f64::from).collect();
        for k in 0..5 {
            // Cache one cross-pair forecast as a reserve, at the same cost
            // for every arm. Only offer it if current actions stall.
            let pair = if k == 4 {
                [levels[0][0], levels[1][0]]
            } else {
                std::array::from_fn(|_| pool.swap_remove(rng.next_u64() as usize % pool.len()))
            };
            let mut table = [[0.; 8]; ROOTS];
            for (m, row) in table.iter_mut().enumerate() {
                for (mask, y) in row.iter_mut().enumerate() {
                    let x = std::array::from_fn(|j| [pair[(mask >> j) & 1], 1.]);
                    let [u, v] = self
                        .model
                        .bank
                        .state
                        .circuit
                        .tick(net, m, x)
                        .ok_or_else(invalid)?;
                    *y = u / v;
                }
            }
            levels.push(pair);
            forecasts.push(table);
        }
        let bits = (n - 1).ilog2() as usize + 1;
        Ok(Session {
            n,
            levels,
            forecasts,
            methods: [7; ROOTS],
            groups: vec![255; bits],
            trials: vec![],
            pending: None,
            rng,
            weights: self.weights,
            limit,
            evaluated: 0,
            expanded: false,
        })
    }
}
impl Session {
    fn options(&self, a: Action) -> impl Iterator<Item = (usize, usize, f64)> + '_ {
        (0..ROOTS)
            .filter(move |m| self.methods[a.cue] & (1 << m) != 0)
            .flat_map(move |m| {
                (0..8)
                    .filter(move |b| self.groups[a.bit] & (1 << b) != 0)
                    .map(move |b| (m, b, self.forecasts[a.level][m][b]))
            })
    }
    fn forecast(&self, a: Action) -> Trial {
        let mut counts: Vec<(f64, usize)> = vec![];
        let mut n = 0.;
        let mut sum = 0.;
        let mut square = 0.;
        for (_, _, y) in self.options(a) {
            if let Some((_, k)) = counts.iter_mut().find(|(v, _)| *v == y) {
                *k += 1
            } else {
                counts.push((y, 1))
            }
            n += 1.;
            sum += y;
            square += y * y;
        }
        let var = (square / n - (sum / n).powi(2)).max(0.);
        let features = [
            1.,
            1. - counts.iter().map(|x| (x.1 as f64 / n).powi(2)).sum::<f64>(),
            (counts.len() - 1) as f64 / 8.,
            var / (1. + var),
        ];
        Trial {
            action: a,
            features,
        }
    }
    pub fn ask(&mut self, mode: Choice) -> Result<Option<Query>> {
        if self.pending.is_some() {
            return Err(invalid());
        }
        if self.trials.len() >= self.limit || self.groups.contains(&0) || self.methods.contains(&0)
        {
            return Ok(None);
        }
        let mut best = f64::NEG_INFINITY;
        let mut pick = None;
        for cue in 0..ROOTS {
            for bit in 0..self.groups.len() {
                for level in 0..if self.expanded {
                    self.levels.len()
                } else {
                    self.levels.len().min(4)
                } {
                    let a = Action { cue, bit, level };
                    if self
                        .trials
                        .iter()
                        .any(|(q, _)| q.cue == cue && q.bit == bit && q.level == level)
                    {
                        continue;
                    }
                    self.evaluated += 1;
                    let t = self.forecast(a);
                    let score = match mode {
                        Choice::Learned => value(self.weights, t.features),
                        Choice::Disagreement => t.features[1],
                        Choice::Reverse => -value(self.weights, t.features),
                        Choice::Random => self.rng.next_u64() as f64,
                    };
                    if score > best {
                        best = score;
                        pick = Some(t)
                    }
                }
            }
        }
        if matches!(mode, Choice::Learned | Choice::Disagreement) && best <= 0. {
            if !self.expanded
                && self.levels.len() > 4
                && self
                    .groups
                    .iter()
                    .chain(&self.methods)
                    .any(|v| v.count_ones() > 1)
            {
                self.expanded = true;
                return self.ask(mode);
            }
            return Ok(None);
        }
        let Some(t) = pick else { return Ok(None) };
        let a = t.action;
        let input = (0..self.n)
            .map(|i| self.levels[a.level][(i >> a.bit) & 1])
            .collect();
        self.pending = Some(t);
        Ok(Some(Query {
            cue: a.cue,
            input,
            value: best,
        }))
    }
    pub fn observe(&mut self, y: f64) -> Result<()> {
        if !y.is_finite() {
            return Err(invalid());
        }
        let t = self.pending.take().ok_or_else(invalid)?;
        self.trials.push((t.action, y));
        // Local consistency between the possible methods and three active
        // input bits. Revisit old observations when new evidence arrives.
        loop {
            let mut changed = false;
            for &(a, out) in &self.trials {
                let (mut ms, mut gs) = (0, 0);
                for (m, b, v) in self.options(a) {
                    if v == out {
                        ms |= 1 << m;
                        gs |= 1 << b;
                    }
                }
                changed |= self.methods[a.cue] != ms || self.groups[a.bit] != gs;
                self.methods[a.cue] = ms;
                self.groups[a.bit] = gs;
            }
            if !changed {
                break;
            }
        }
        Ok(())
    }
    pub fn binding(&self) -> Binding {
        let objects = std::array::from_fn(|i| {
            let mut id = 0;
            for (j, &mask) in self.groups.iter().enumerate() {
                let mut bits = 0u8;
                for b in 0..8 {
                    if mask & (1 << b) != 0 {
                        bits |= 1 << ((b >> i) & 1);
                    }
                }
                id |= single(bits)? << j;
            }
            (id < self.n).then_some(id)
        });
        Binding {
            methods: self.methods.map(single),
            objects,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    fn example() -> Session {
        Session {
            n: 4,
            levels: vec![[0., 1.]],
            forecasts: vec![[[0.; 8]; 3]],
            methods: [7; 3],
            groups: vec![255; 2],
            trials: vec![],
            pending: None,
            rng: SplitMix64::new(1),
            weights: [-1., 1., 0., 0.],
            limit: 2,
            evaluated: 0,
            expanded: false,
        }
    }
    #[test]
    fn insufficient_evidence_stops_without_fabricating_a_role() {
        let mut s = example();
        assert!(s.ask(Choice::Learned).unwrap().is_none());
        assert!(s.binding().objects.iter().all(Option::is_none));
        assert!(s.observe(1.).is_err());
    }
    #[test]
    fn invalid_feedback_never_creates_a_binding() {
        let mut s = example();
        s.ask(Choice::Random).unwrap().unwrap();
        assert!(s.ask(Choice::Random).is_err());
        assert!(s.observe(f64::NAN).is_err());
        s.observe(999.).unwrap();
        assert!(s.ask(Choice::Random).unwrap().is_none());
        assert!(s.binding().objects.iter().all(Option::is_none));
    }
}
