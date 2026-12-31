//! Recurrent reduction over opaque symbols and two-coordinate values.
//! A learned event address selects a small bilinear map. No callback to a host.
use super::*;
pub mod circuit;
use crate::cognition::neural::dependency;
use std::collections::BTreeSet;
pub type Point = [f64; 2];
pub type Demo = [Point; 3];
const CHANNELS: usize = 4;
const SIZE: usize = CHANNELS * 8 + 3 + 1 + 3 + 1;

fn outer([a, b]: Point, [c, d]: Point) -> [f64; 4] {
    [a * c, a * d, b * c, b * d]
}
fn apply(w: &[f64], x: Point, y: Point) -> Point {
    let h = outer(x, y);
    std::array::from_fn(|i| w[4 * i..4 * i + 4].iter().zip(h).map(|(v, u)| v * u).sum())
}
fn residual([a, b]: Point, [c, d]: Point) -> f64 {
    (a * d - b * c).abs() / (a.hypot(b) * c.hypot(d))
}
// Cyclic normalized gradient steps on the projective residual. The scale
// of a target is unobserved. Ternary quantization happens once at training.
fn fit(rows: &[Demo]) -> Result<[f64; 8]> {
    let err = || Error::Value("unidentified two-coordinate relation".into());
    let mut basis = Vec::<[f64; 8]>::new();
    // Equilibrate rows and columns before projection. Some transitions
    // span over thirty orders of magnitude in the same outer product.
    let mut matrix = vec![];
    for &[x, y, [a, b]] in rows {
        let h = outer(x, y);
        let z: [f64; 8] = std::array::from_fn(|i| h[i % 4] * [b, -a][i / 4]);
        matrix.push(z);
    }
    let mut scale_col = [1.; 8];
    for _ in 0..8 {
        for z in &mut matrix {
            let l = z.iter().map(|x| x.abs()).fold(0., f64::max);
            if !l.is_finite() || l == 0. {
                return Err(err());
            }
            for v in z {
                *v /= l;
            }
        }
        for i in 0..8 {
            let l = matrix.iter().map(|z| z[i].abs()).fold(0., f64::max);
            if l > 0. {
                scale_col[i] /= l;
                for z in &mut matrix {
                    z[i] /= l;
                }
            }
        }
    }
    for mut z in matrix {
        let norm = |v: &[f64; 8]| v.iter().map(|x| x * x).sum::<f64>().sqrt();
        let l = norm(&z);
        if !l.is_finite() || l == 0. {
            return Err(err());
        }
        for v in &mut z {
            *v /= l
        }
        for u in basis.iter().chain(&basis) {
            let delta: f64 = z.iter().zip(u).map(|(a, b)| a * b).sum();
            for (v, r) in z.iter_mut().zip(u) {
                *v -= delta * r;
            }
        }
        let n = norm(&z);
        if n > 1e-8 {
            basis.push(z.map(|x| x / n));
        }
    }
    if basis.len() != 7 {
        return Err(err());
    }
    let mut w = [0.; 8];
    for (i, x) in w.iter_mut().enumerate() {
        *x = (i as f64 + 1.).sin();
    }
    for _ in 0..3 {
        for u in &basis {
            let g: f64 = w.iter().zip(u).map(|(a, b)| a * b).sum();
            for (v, x) in w.iter_mut().zip(u) {
                *v -= g * x;
            }
        }
    }
    for (x, s) in w.iter_mut().zip(scale_col) {
        *x *= s;
    }
    let scale = w.iter().map(|a| a.abs()).fold(0., f64::max);
    if scale < 1e-10 {
        return Err(err());
    }
    w = w.map(|v| (v / scale).round());
    if rows
        .iter()
        .all(|&[x, y, t]| residual(apply(&w, x, y), t) < 1e-9)
    {
        Ok(w)
    } else {
        Err(err())
    }
}

#[derive(serde::Serialize, serde::Deserialize)]
pub struct Fold {
    pub prior: Unit,
    ties: Vec<(String, usize, usize)>,
}
fn routes(m: &GeneralCraLm) -> Result<[usize; 4]> {
    let cues: Vec<_> = (10..14).map(|a| [26, 28, 23, a, 25]).collect();
    let v = m.cognitive_tokens(&cues)?;
    let sorted: BTreeSet<_> = v.iter().collect();
    if sorted.len() != 4 {
        return Err(Error::Value("aliased neural address".into()));
    }
    Ok(std::array::from_fn(|i| {
        sorted.iter().position(|&&x| x == v[i]).unwrap()
    }))
}
impl Fold {
    pub fn train(
        prior: Unit,
        packed: &mut GeneralCraLm,
        rows: &[Vec<Demo>; 5],
        gap: &[Demo],
        wrapper: [u32; 2],
        preference: &[Vec<bool>; 5],
    ) -> Result<Self> {
        let ties = Unit::reserve(packed, &prior.ties, SIZE);
        let layout = Self { prior, ties };
        let base = layout.restore(packed)?;
        let route = routes(&layout.prior.shared(&base)?)?;
        let mut bank = [0.; SIZE];
        // Try the same fit for every observed symbol. Only one extra
        // temporal relation fits in this checkpoint. Never route by glyph.
        let mut missing = None;
        let mut direct = 0;
        for (id, examples) in rows.iter().enumerate() {
            match fit(examples) {
                Ok(w) if direct < CHANNELS => {
                    let start = 8 * route[direct];
                    bank[start..start + 8].copy_from_slice(&w);
                    direct += 1;
                }
                Err(_) if missing.is_none() => missing = Some(id),
                _ => return Err(Error::Value("relation bank capacity".into())),
            }
        }
        let id = missing.ok_or_else(|| Error::Value("no residual series".into()))?;
        bank[39] = id as f64;
        let priority = &preference[id];
        let mut series = vec![];
        for &[x, t, y] in &rows[id] {
            if [x, t, y]
                .iter()
                .any(|p| p[1] != 1. || p[0].fract() != 0. || p[0].abs() > 9007199254740991.)
            {
                return Err(Error::Value("expected discrete series".into()));
            }
            series.push((x[0] as i64, t[0] as i64, y[0] as i64));
        }
        let series = series.as_slice();
        // Identify an unmarked contact from observed adjacent values.
        let matches: Vec<_> = (0..4)
            .filter(|&i| {
                gap.iter()
                    .all(|&[x, y, t]| residual(apply(&bank[8 * route[i]..], x, y), t) < 1e-9)
            })
            .collect();
        if matches.len() != 1 {
            return Err(Error::Value("ambiguous contact".into()));
        }
        bank[32] = matches[0] as f64;
        bank[33] = wrapper[0] as f64;
        bank[34] = wrapper[1] as f64;
        // An extra relation has trajectories indexed by a discrete second
        // coordinate. Learn the shared transition from consecutive observations.
        let table: std::collections::BTreeMap<_, _> =
            series.iter().map(|&(x, t, v)| ((x, t), v)).collect();
        let start = series
            .iter()
            .map(|v| v.1)
            .min()
            .ok_or_else(|| Error::Value("empty series".into()))?;
        let stop = series.iter().map(|v| v.1).max().unwrap();
        let mut pairs = vec![];
        for &(x, t, v) in series {
            if let Some(&next) = table.get(&(x, t + 1)) {
                pairs.push([[x as f64, 1.], [v as f64, 1.], [next as f64, 1.]]);
            }
        }
        pairs.sort_by_key(|r| r[0][0].abs() as u64);
        let transition = fit(&pairs)?;
        if priority.is_empty() || start > stop || stop - start > 64 {
            return Err(Error::Value("invalid series".into()));
        }
        for &(x, t, v) in series {
            let x = [x as f64, 1.];
            let mut h = x;
            for _ in start..=t {
                h = apply(&transition, x, h);
            }
            if !(residual(h, [v as f64, 1.]) < 1e-9) {
                return Err(Error::Value("series validation failed".into()));
            }
        }
        // Reuse an existing map only if it agrees on every observed
        // transition. Reject ambiguity and do not store the scratch matrix.
        let agreeing: Vec<_> = (0..CHANNELS)
            .filter(|&i| {
                pairs
                    .iter()
                    .all(|&[x, h, y]| residual(apply(&bank[8 * route[i]..], x, h), y) < 1e-9)
            })
            .collect();
        if agreeing.len() != 1 {
            return Err(Error::Value("unresolved recurrent address".into()));
        }
        bank[35] = agreeing[0] as f64;
        bank[36] = start as f64;
        bank[37] = stop as f64;
        bank[38] = priority
            .iter()
            .map(|&v| if v { 1. } else { -1. })
            .sum::<f64>()
            .signum();
        for ((k, _, j), x) in layout.ties.iter().zip(bank) {
            packed.weights_mut().tensor_mut(k).unwrap().data_mut()[*j] = x;
        }
        Ok(layout)
    }
    /// Materialize the previous packed view, retaining the reversible bank.
    pub fn restore(&self, m: &GeneralCraLm) -> Result<GeneralCraLm> {
        self.prior.check(m)?;
        let mut old = m.clone();
        let mut used = BTreeSet::new();
        for (k, i, j) in self.prior.ties.iter().chain(&self.ties) {
            if !used.insert((k, i)) || !used.insert((k, j)) {
                return Err(Error::Shape("overlapping fold ties".into()));
            }
        }
        if self.ties.len() != SIZE {
            return Err(Error::Shape("fold layout".into()));
        }
        for (k, i, j) in &self.ties {
            let row = old
                .weights_mut()
                .tensor_mut(k)
                .ok_or_else(|| Error::Shape("missing fold tensor".into()))?
                .data_mut();
            if (*i).max(*j) >= row.len() {
                return Err(Error::Shape("invalid fold address".into()));
            }
            row[*j] = row[*i];
        }
        Ok(old)
    }
    pub fn compile(&self, m: &GeneralCraLm) -> Result<Reader> {
        let base = self.prior.shared(&self.restore(m)?)?;
        let w: Vec<_> = self
            .ties
            .iter()
            .map(|(k, _, j)| m.weights().tensor(k).unwrap().data()[*j])
            .collect();
        let mut keys = vec![];
        for world in 22..25 {
            for a in 10..14 {
                for b in 10..14 {
                    keys.push(dependency(world, a, b, std::cmp::Ordering::Equal));
                }
            }
        }
        let votes = base.cognitive_tokens(&keys)?;
        let route = routes(&base)?;
        if w[39] as usize > CHANNELS || [32, 35].iter().any(|&i| w[i] as usize >= CHANNELS) {
            return Err(Error::Value("invalid contact".into()));
        }
        Ok(Reader {
            votes,
            route,
            weights: w,
        })
    }
}

#[derive(Clone, Copy, Debug)]
pub enum Event {
    Value(Point),
    Mark(u32),
}
#[derive(Clone, Copy, Debug)]
pub enum Control {
    Full,
    Serial,
    Permute,
    NoWrap,
    NoContact,
    NoSeries,
    NoTransition,
    Identity,
}
pub struct Reader {
    votes: Vec<i64>,
    route: [usize; 4],
    weights: Vec<f64>,
}
#[derive(serde::Serialize, Debug, Default)]
pub struct Trace {
    pub steps: Vec<(usize, Point)>,
    pub answer: Option<Point>,
}
#[derive(Clone, Copy)]
enum Item {
    Input(Point),
    Edge(usize, usize),
    Open,
    Close,
}
impl Reader {
    fn before(&self, world: usize, a: usize, b: usize, mode: Control) -> Option<bool> {
        if matches!(mode, Control::Serial) {
            return Some(true);
        }
        if a == CHANNELS || b == CHANNELS {
            // Cross-channel preference supplies no within-channel tie break.
            if a == b || self.weights[38] == 0. {
                return None;
            }
            return Some((a == CHANNELS) == (self.weights[38] > 0.));
        }
        match self.votes[16 * world + 4 * a + b] {
            20 => Some(true),
            21 => Some(false),
            _ => None,
        }
    }
    fn update(&self, k: usize, x: Point, y: Point, mode: Control) -> Option<Point> {
        if k < CHANNELS {
            return self.primitive(k, x, y, mode);
        }
        let t = y[0] / y[1];
        if !t.is_finite()
            || t.fract() != 0.
            || t < self.weights[36]
            || t > self.weights[37]
            || self.weights[37] - self.weights[36] > 64.
        {
            return None;
        }
        let mut h = x;
        for _ in self.weights[36] as i64..=t as i64 {
            if !matches!(mode, Control::NoTransition) {
                h = self.primitive(self.weights[35] as usize, x, h, Control::Full)?;
            }
        }
        Some(h)
    }
    /// Rewrite local windows directly. No parse tree, depth counter, answer
    /// candidates or simulated branches. A blocked neighborhood stays pending.
    pub fn run(&self, world: usize, events: &[Event], mode: Control) -> Trace {
        use Item::*;
        let mut trace = Trace::default();
        if world >= 3 || events.is_empty() || events.len() > 512 {
            return trace;
        }
        let mut tape = vec![];
        let mut id = 0;
        for &e in events {
            let item = match e {
                Event::Value(p)
                    if p[1] != 0.
                        && p.iter().all(|x| {
                            x.is_finite() && x.fract() == 0. && x.abs() <= 9007199254740991.
                        }) =>
                {
                    Input(p)
                }
                Event::Mark(k)
                    if k == self.weights[33] as u32 && !matches!(mode, Control::NoWrap) =>
                {
                    Open
                }
                Event::Mark(k)
                    if k == self.weights[34] as u32 && !matches!(mode, Control::NoWrap) =>
                {
                    Close
                }
                Event::Mark(k) if k <= CHANNELS as u32 => {
                    let key = k as usize;
                    let temporal = self.weights[39] as usize;
                    let k = if key == temporal {
                        if matches!(mode, Control::NoSeries) {
                            return trace;
                        }
                        CHANNELS
                    } else {
                        key - usize::from(key > temporal)
                    };
                    id += 1;
                    Edge(k, id - 1)
                }
                _ => return trace,
            };
            if matches!(tape.last(), Some(Input(_) | Close)) && matches!(item, Input(_) | Open) {
                if matches!(mode, Control::NoContact) {
                    return trace;
                }
                tape.push(Edge(self.weights[32] as usize, id));
                id += 1;
            }
            tape.push(item);
        }
        while tape.len() >= 3 {
            let mut edit = None;
            for (i, window) in tape.windows(3).enumerate() {
                match *window {
                    [Open, Input(x), Close] => {
                        edit = Some((i, x));
                        break;
                    }
                    [Input(x), Edge(k, j), Input(y)] => {
                        if let Some(Edge(prev, _)) = i.checked_sub(1).and_then(|pos| tape.get(pos))
                        {
                            if self.before(world, *prev, k, mode) != Some(false) {
                                continue;
                            }
                        }
                        if let Some(Edge(next, _)) = tape.get(i + 3) {
                            if self.before(world, k, *next, mode) != Some(true) {
                                continue;
                            }
                        }
                        let Some(p) = self.update(k, x, y, mode) else {
                            return trace;
                        };
                        trace.steps.push((j, p));
                        edit = Some((i, p));
                        break;
                    }
                    _ => {}
                }
            }
            let Some((i, p)) = edit else { return trace };
            tape.splice(i..i + 3, [Input(p)]);
        }
        if let [Input(p)] = tape[..] {
            trace.answer = Some(p)
        }
        trace
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn no_invented_order() {
        let mut weights = vec![0.; SIZE];
        weights[38] = 1.;
        let r = Reader {
            weights,
            votes: vec![20; 48],
            route: [0, 1, 2, 3],
        };
        assert_eq!(r.before(0, CHANNELS, 0, Control::Full), Some(true));
        assert_eq!(r.before(0, CHANNELS, CHANNELS, Control::Full), None);
    }
    #[test]
    fn insufficient_or_contradictory() {
        let mut rows = vec![[[1., 1.]; 3]; 12];
        assert!(fit(&rows).is_err());
        rows.clear();
        for a in 1..6 {
            for b in 2..7 {
                rows.push([[a as f64, 1.], [b as f64, 1.], [(a + b) as f64, 1.]]);
            }
        }
        assert!(fit(&rows).is_ok());
        rows[0][2] = [42., 1.];
        assert!(fit(&rows).is_err());
    }
}

// N only executes the four primitive channels. Export them in logical
// order, eliminating the need to retain another copy of the parent model.
impl Reader {
    pub(crate) fn primitive_bank(&self) -> [f64; 32] {
        std::array::from_fn(|i| self.weights[self.route[i / 8] * 8 + i % 8])
    }
    pub(crate) fn from_primitive_bank(bank: &[f64]) -> Self {
        Self {
            votes: vec![],
            route: [0, 1, 2, 3],
            weights: bank.to_vec(),
        }
    }
}
