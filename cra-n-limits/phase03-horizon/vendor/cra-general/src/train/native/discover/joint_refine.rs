//! Optional offline refinement in the common parameter space. Minimize
//! squared error of a frozen interface trace with bounded-memory L-BFGS.
//! No graph output, answer label, or held-out query enters this routine.
use super::joint::JointFile;
use super::*;
use crate::{Error, Result, core::evolution::ReadMode};
use std::collections::VecDeque;
type Point = Vec<f64>;
const HISTORY: usize = 8;
fn dot(x: &[f64], y: &[f64]) -> f64 {
    x.iter().zip(y).map(|(p, q)| p * q).sum()
}
fn axpy(x: &mut [f64], y: &[f64], a: f64) {
    for (p, q) in x.iter_mut().zip(y) {
        *p += a * q
    }
}
fn difference(a: &[f64], b: &[f64]) -> Point {
    a.iter().zip(b).map(|(p, q)| p - q).collect()
}
struct Secant {
    dx: Point,
    dg: Point,
    den: f64,
}
fn direction(buf: &VecDeque<Secant>, g: &[f64]) -> Point {
    let mut p = g.to_vec();
    let mut coeff = [0.; HISTORY];
    for (j, u) in buf.iter().enumerate().rev() {
        coeff[j] = dot(&p, &u.dx) / u.den;
        axpy(&mut p, &u.dg, -coeff[j]);
    }
    let gain = buf.back().map_or(1., |u| u.den / dot(&u.dg, &u.dg));
    p.iter_mut().for_each(|x| *x *= gain);
    for (j, u) in buf.iter().enumerate() {
        let c = coeff[j] - dot(&u.dg, &p) / u.den;
        axpy(&mut p, &u.dx, c);
    }
    p
}
#[derive(Serialize, Deserialize, Debug)]
pub struct Refinement {
    pub residuals: Vec<f64>,
    pub evaluations: usize,
    pub history_bytes: usize,
    pub best_norm: f64,
}
impl JointFile {
    pub fn refine_trace(&mut self, trace: &[f64], iterations: usize) -> Result<Refinement> {
        if trace.len() != signal::N * signal::Z * V
            || !trace.iter().all(|v| v.is_finite())
            || !matches!(self.family, Family::Prior | Family::Heads)
            || self.sizes()[0] != 2175
            || iterations > 4096
        {
            return Err(Error::Value("invalid trace refinement".into()));
        }
        let obs = signal::events(&signal::atoms())?;
        let mode = self.family.mode(self.key);
        let mut lm = GeneralCraLm::fresh(V, W, 5, 0)?;
        let keys: Vec<_> = self.weights.keys().cloned().collect();
        if keys.len() != lm.weights().iter().count() {
            return Err(Error::Shape("invalid trace model".into()));
        }
        let mut x: Point = self.weights.values().flatten().copied().collect();
        let mut evaluate = |params: &[f64]| -> Result<(f64, Point)> {
            let mut off = 0;
            for name in &keys {
                let dest = lm
                    .weights_mut()
                    .tensor_mut(name)
                    .ok_or_else(|| Error::Shape(name.clone()))?
                    .data_mut();
                if dest.len() != self.weights[name].len() {
                    return Err(Error::Shape(name.clone()));
                }
                dest.copy_from_slice(&params[off..off + dest.len()]);
                off += dest.len();
            }
            let f = lm.forward_events(&obs, ReadMode::Full, mode)?;
            let mut err = difference(f.logits().data(), trace);
            let loss = 0.5 * dot(&err, &err) / err.len() as f64;
            let scale = 1. / err.len() as f64;
            err.iter_mut().for_each(|e| *e *= scale);
            let grad = f.action_gradient(err)?;
            let mut g = Vec::with_capacity(params.len());
            for name in &keys {
                g.extend_from_slice(&grad[name]);
            }
            if !loss.is_finite() || !g.iter().all(|v| v.is_finite()) {
                return Err(Error::Value("invalid refinement gradient".into()));
            }
            Ok((loss, g))
        };
        let (mut loss, mut g) = evaluate(&x)?;
        let mut residuals = vec![(2. * loss).sqrt()];
        let mut buf = VecDeque::new();
        let mut evaluations = 1;
        for _ in 0..iterations {
            if loss < 1e-20 {
                break;
            }
            let p = direction(&buf, &g);
            let slope = dot(&g, &p);
            if slope <= 0. || !slope.is_finite() {
                break;
            }
            let mut rate = 1.;
            let mut next = None;
            for _ in 0..20 {
                let mut v = x.clone();
                axpy(&mut v, &p, -rate);
                let (value, q) = evaluate(&v)?;
                evaluations += 1;
                if value <= loss - 1e-4 * rate * slope {
                    next = Some((v, q, value));
                    break;
                }
                rate *= 0.5;
            }
            let Some((v, q, value)) = next else { break };
            let dx = difference(&v, &x);
            let dg = difference(&q, &g);
            let den = dot(&dx, &dg);
            if den > 1e-28 {
                if buf.len() == HISTORY {
                    buf.pop_front();
                }
                buf.push_back(Secant { dx, dg, den });
            }
            x = v;
            g = q;
            loss = value;
            residuals.push((2. * loss).sqrt());
        }
        let mut off = 0;
        for v in self.weights.values_mut() {
            let end = off + v.len();
            v.copy_from_slice(&x[off..end]);
            off = end;
        }
        Ok(Refinement {
            residuals,
            evaluations,
            history_bytes: buf.len() * 2 * x.len() * 8,
            best_norm: (2. * loss).sqrt(),
        })
    }
}
