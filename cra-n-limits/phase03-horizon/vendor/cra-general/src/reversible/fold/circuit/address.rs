//! Feedback-conditioned attention over opaque objects. No assignment table.
//! Compare real and imagined responses, then execute on hard addresses.
use super::{meta::retain::Persistent, *};

#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct Address {
    pub bank: Persistent,
    pub weights: [f64; 3],
}
#[derive(Clone)]
pub struct Episode {
    // For each cue: two common backgrounds and single-object changes.
    seen: [Vec<[f64; 2]>; ROOTS],
    imagined: [Vec<[f64; 2]>; ROOTS],
}
#[derive(Debug, Serialize)]
pub struct Binding {
    pub methods: [Option<usize>; ROOTS],
    pub objects: [Option<usize>; 3],
}
struct Soft {
    methods: [Vec<f64>; ROOTS],
    objects: [Vec<f64>; 3],
}
fn softmax(mut v: Vec<f64>) -> Vec<f64> {
    let max = v.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    for x in &mut v {
        *x = (*x - max).exp()
    }
    let sum = v.iter().sum::<f64>();
    for x in &mut v {
        *x /= sum
    }
    v
}
fn unique(v: &[f64]) -> Option<usize> {
    let i = (0..v.len()).max_by(|&i, &j| v[i].total_cmp(&v[j]))?;
    (v[i].is_finite() && v.iter().filter(|&&x| x == v[i]).count() == 1).then_some(i)
}
fn signature(n: usize, mut eval: impl FnMut(&[f64]) -> Option<f64>) -> Result<Vec<[f64; 2]>> {
    let mut out = vec![[0.; 2]; n + 1];
    for (b, t) in [-2., 2.].into_iter().enumerate() {
        let mut input = vec![t; n];
        out[0][b] = eval(&input).filter(|x| x.is_finite()).ok_or_else(invalid)?;
        for j in 0..n {
            input[j] += 1.;
            out[1 + j][b] = eval(&input).filter(|x| x.is_finite()).ok_or_else(invalid)? - out[0][b];
            input[j] = t;
        }
    }
    Ok(out)
}
fn score(w: [f64; 3], x: [f64; 2], y: [f64; 2]) -> f64 {
    x.into_iter()
        .zip(y)
        .map(|(a, b)| w[0] * a * b + w[1] * a * a + w[2] * b * b)
        .sum()
}
impl Episode {
    fn attend(&self, w: [f64; 3]) -> Soft {
        let methods = std::array::from_fn(|c| {
            softmax(
                self.imagined
                    .iter()
                    .map(|m| score(w, self.seen[c][0], m[0]))
                    .collect(),
            )
        });
        let objects = std::array::from_fn(|i| {
            softmax(
                (1..self.seen[0].len())
                    .map(|j| {
                        (0..ROOTS)
                            .map(|c| {
                                (0..ROOTS)
                                    .map(|m| {
                                        methods[c][m]
                                            * score(w, self.seen[c][j], self.imagined[m][i + 1])
                                    })
                                    .sum::<f64>()
                            })
                            .sum()
                    })
                    .collect(),
            )
        });
        Soft { methods, objects }
    }
}
impl Address {
    pub fn new(bank: Persistent) -> Self {
        Self {
            bank,
            weights: [0.; 3],
        }
    }
    // Two discrete gate codes per coordinate, including padding. Preserve
    // every old routing, ranking and retention choice on round trip.
    pub fn pack(&self, f: &Fold, model: &GeneralCraLm) -> Result<GeneralCraLm> {
        let mut m = self.bank.pack(f, model)?;
        let mut v = f.prior.bank(&m);
        let o = 2 * m.config().width + 6;
        for i in 0..3 {
            v[o + i] = -2. - (v[o + 2 * i] + 1.) - 257. * (v[o + 2 * i + 1] + 1.);
        }
        v[o + 3..o + 6].copy_from_slice(&self.weights);
        f.prior.commit(&mut m, &v)?;
        Ok(m)
    }
    pub fn unpack(f: &Fold, model: &GeneralCraLm) -> Result<(Self, GeneralCraLm)> {
        f.prior.check(model)?;
        let mut m = model.clone();
        let mut v = f.prior.bank(&m);
        let o = 2 * m.config().width + 6;
        let weights: [f64; 3] = v[o + 3..o + 6].try_into().map_err(|_| invalid())?;
        if weights.iter().any(|x| !x.is_finite()) {
            return Err(invalid());
        }
        for i in (0..3).rev() {
            let code = -2. - v[o + i];
            if !(0.0..66049.).contains(&code) || code.fract() != 0. {
                return Err(invalid());
            }
            v[o + 2 * i] = code % 257. - 1.;
            v[o + 2 * i + 1] = (code / 257.).floor() - 1.;
        }
        f.prior.commit(&mut m, &v)?;
        let (bank, old) = Persistent::unpack(f, &m)?;
        Ok((Self { bank, weights }, old))
    }
    pub fn probe(
        &self,
        net: &Reader,
        n: usize,
        mut world: impl FnMut(usize, &[f64]) -> f64,
    ) -> Result<Episode> {
        if n == 0 || n > 1024 {
            return Err(invalid());
        }
        let mut seen: [Vec<[f64; 2]>; ROOTS] = Default::default();
        let mut imagined: [Vec<[f64; 2]>; ROOTS] = Default::default();
        for c in 0..ROOTS {
            seen[c] = signature(n, |x| Some(world(c, x)))?;
            imagined[c] = signature(3, |x| {
                let [u, v] =
                    self.bank
                        .state
                        .circuit
                        .tick(net, c, std::array::from_fn(|j| [x[j], 1.]))?;
                Some(u / v)
            })?;
        }
        Ok(Episode { seen, imagined })
    }
    pub fn bind(&self, e: &Episode) -> Binding {
        let a = e.attend(self.weights);
        Binding {
            methods: a.methods.each_ref().map(|v| unique(v)),
            objects: a.objects.each_ref().map(|v| unique(v)),
        }
    }
    pub fn tick(
        &self,
        net: &Reader,
        b: &Binding,
        cue: usize,
        input: &[Option<Point>],
    ) -> Option<Point> {
        let method = (*b.methods.get(cue)?)?;
        let path = self.bank.state.circuit.paths.get(method)?;
        let mut ports = [[0., 1.]; 3];
        for g in path {
            for i in [g.left, g.right] {
                if i < 3 {
                    ports[i] = (*input.get(b.objects[i]?)?)?;
                }
            }
        }
        self.bank.state.circuit.tick(net, method, ports)
    }
    /// Central difference of end-to-end output loss through both attention
    /// stages and the frozen bilinear reader. No binding labels.
    pub fn train(
        &mut self,
        net: &Reader,
        e: &Episode,
        rows: &[(usize, Vec<f64>, f64)],
    ) -> Result<f64> {
        if rows.is_empty()
            || rows.iter().any(|(k, x, y)| {
                *k >= ROOTS
                    || x.len() + 1 != e.seen[0].len()
                    || !y.is_finite()
                    || x.iter().any(|v| !v.is_finite())
            })
        {
            return Err(invalid());
        }
        let loss = |w| -> Result<f64> {
            let a = e.attend(w);
            let mut total = 0.;
            for (k, x, y) in rows {
                let inputs = std::array::from_fn(|i| {
                    [a.objects[i].iter().zip(x).map(|(p, v)| p * v).sum(), 1.]
                });
                let mut pred = 0.;
                for m in 0..ROOTS {
                    let [u, v] = self
                        .bank
                        .state
                        .circuit
                        .tick(net, m, inputs)
                        .ok_or_else(invalid)?;
                    pred += a.methods[*k][m] * u / v;
                }
                total += (pred - y).powi(2);
            }
            Ok(total / rows.len() as f64)
        };
        let before = loss(self.weights)?;
        let mut g = [0.; 3];
        for (i, d) in g.iter_mut().enumerate() {
            let mut w = self.weights;
            w[i] += 1e-5;
            let hi = loss(w)?;
            w[i] -= 2e-5;
            *d = (hi - loss(w)?) / 2e-5;
        }
        let norm = g.iter().map(|x| x * x).sum::<f64>().sqrt().max(1.);
        if !norm.is_finite() {
            return Err(invalid());
        }
        for (w, d) in self.weights.iter_mut().zip(g) {
            *w -= 0.08 * d / norm;
        }
        Ok(before)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn tied_evidence_cannot_select_an_object() {
        assert_eq!(unique(&softmax(vec![1., 3., 3.])), None);
        assert_eq!(unique(&softmax(vec![1., 3., 2.])), Some(1));
    }
    #[test]
    fn linear_probe_cost_and_bad_response() {
        let mut count = 0;
        let trace = signature(8, |x| {
            count += 1;
            Some(x[5])
        })
        .unwrap();
        assert_eq!(count, 18);
        assert_eq!(trace[6], [1.; 2]);
        assert_eq!(trace[2], [0.; 2]);
        assert!(signature(3, |_| Some(f64::NAN)).is_err());
    }
}
