use crate::Error;
use crate::math::{finite, sigmoid};

#[derive(Clone, Copy)]
pub(super) struct Id(usize);

enum Edge {
    Leaf,
    Unary(Id, f64),
    Binary(Id, f64, Id, f64),
}

#[derive(Default)]
pub(super) struct Tape(Vec<(f64, Edge)>);

impl Tape {
    fn push(&mut self, value: f64, edge: Edge) -> Id {
        let id = Id(self.0.len());
        self.0.push((value, edge));
        id
    }

    pub fn leaf(&mut self, value: f64) -> Id {
        self.push(value, Edge::Leaf)
    }

    pub fn get(&self, id: Id) -> f64 {
        self.0[id.0].0
    }

    pub fn add(&mut self, x: Id, y: Id) -> Id {
        self.push(self.get(x) + self.get(y), Edge::Binary(x, 1.0, y, 1.0))
    }

    pub fn mul(&mut self, x: Id, y: Id) -> Id {
        let (a, b) = (self.get(x), self.get(y));
        self.push(a * b, Edge::Binary(x, b, y, a))
    }

    pub fn scale(&mut self, x: Id, k: f64) -> Id {
        self.push(self.get(x) * k, Edge::Unary(x, k))
    }

    pub fn tanh(&mut self, x: Id) -> Id {
        let v = self.get(x).tanh();
        self.push(v, Edge::Unary(x, 1.0 - v * v))
    }

    pub fn sigmoid(&mut self, x: Id) -> Id {
        let v = sigmoid(self.get(x));
        self.push(v, Edge::Unary(x, v * (1.0 - v)))
    }

    pub fn dot(&mut self, x: &[Id], y: &[Id]) -> Id {
        debug_assert_eq!(x.len(), y.len());
        let mut total = self.leaf(0.0);
        for (&a, &b) in x.iter().zip(y) {
            let p = self.mul(a, b);
            total = self.add(total, p);
        }
        total
    }

    pub fn softmax(&mut self, scores: Vec<Id>) -> Vec<Id> {
        let max = scores
            .iter()
            .map(|&x| self.get(x))
            .fold(f64::NEG_INFINITY, f64::max);
        // The common shift cancels exactly in the normalized derivative.
        let mut sum = self.leaf(0.0);
        let weights: Vec<_> = scores
            .into_iter()
            .map(|score| {
                let value = (self.get(score) - max).exp();
                let exp = self.push(value, Edge::Unary(score, value));
                sum = self.add(sum, exp);
                exp
            })
            .collect();
        let scale = self.get(sum).recip();
        let inverse = self.push(scale, Edge::Unary(sum, -scale * scale));
        weights
            .into_iter()
            .map(|weight| self.mul(weight, inverse))
            .collect()
    }

    pub fn weighted(&mut self, weights: &[Id], rows: &[Vec<Id>]) -> Vec<Id> {
        debug_assert_eq!(weights.len(), rows.len());
        let mut acc = vec![self.leaf(0.0); rows[0].len()];
        for (&weight, row) in weights.iter().zip(rows) {
            for (out, &value) in acc.iter_mut().zip(row) {
                let term = self.mul(weight, value);
                *out = self.add(*out, term);
            }
        }
        acc
    }

    pub fn rope(&mut self, x: &mut [Id], ordinal: usize, base: Option<f64>) {
        let Some(base) = base else { return };
        let width = x.len() as f64;
        for (pair, xy) in x.chunks_exact_mut(2).enumerate() {
            let angle = ordinal as f64 / base.powf(2.0 * pair as f64 / width);
            let (s, c) = angle.sin_cos();
            let (a, b) = (xy[0], xy[1]);
            let (u, v) = (self.get(a), self.get(b));
            xy[0] = self.push(u * c - v * s, Edge::Binary(a, c, b, -s));
            xy[1] = self.push(u * s + v * c, Edge::Binary(a, s, b, c));
        }
    }

    pub fn backward(self, seeds: &[(Id, f64)]) -> Result<Vec<f64>, Error> {
        let mut adjoints = vec![0.0; self.0.len()];
        for &(id, value) in seeds {
            adjoints[id.0] += value;
        }
        for (index, (value, edge)) in self.0.into_iter().enumerate().rev() {
            if !value.is_finite() {
                return Err(Error::NonFinite("VJP tape value"));
            }
            let delta = adjoints[index];
            if delta == 0.0 {
                continue;
            }
            match edge {
                Edge::Leaf => {}
                Edge::Unary(id, p) => adjoints[id.0] += delta * p,
                Edge::Binary(a, p, b, q) => {
                    adjoints[a.0] += delta * p;
                    adjoints[b.0] += delta * q;
                }
            }
        }
        finite(&adjoints, "VJP adjoints")?;
        Ok(adjoints)
    }
}

impl Id {
    pub fn grad(self, adjoints: &[f64]) -> f64 {
        adjoints[self.0]
    }
}
