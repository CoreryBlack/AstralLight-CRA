//! Content addressing by signed contrasts between past activations.
//!
//! For sources X and a query x the read is a(x) = 1/n + C(x - mean(X)).
//! Rows of C come entirely from source geometry. Projected outcomes are
//! separate values, never inputs to the construction of C. Unlike softmax,
//! signed attention can extrapolate along an observed direction.

use super::memory::Trace;

pub(super) fn dot(a: &[f64], b: &[f64]) -> f64 {
    debug_assert_eq!(a.len(), b.len());
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

pub(super) fn distance(a: &[f64], b: &[f64]) -> f64 {
    debug_assert_eq!(a.len(), b.len());
    a.iter().zip(b).map(|(x, y)| (x - y).powi(2)).sum()
}

fn axpy(y: &mut [f64], scale: f64, x: &[f64]) {
    for (a, b) in y.iter_mut().zip(x) {
        *a += scale * b;
    }
}

// Maximum independent differences retained in one receptive field.
const RANK: usize = 8;

#[derive(Clone, Debug)]
pub(super) struct Span {
    center: Vec<f64>,
    axes: Vec<Vec<f64>>,
    energy: f64,
}

impl Span {
    pub fn rank(&self) -> usize {
        self.axes.len()
    }

    // Orthogonal distance to the observed affine span. Common changes of
    // scale and orthogonal rotations of the latent coordinates preserve it.
    pub fn mismatch(&self, x: &[f64]) -> f64 {
        self.relative_error(x, self.energy + dot(x, x))
    }

    // Repeated activity has a large constant component. Only the observed
    // variation can support transferring a difference between two outcomes.
    pub fn variation_mismatch(&self, x: &[f64]) -> f64 {
        let variance = (self.energy - dot(&self.center, &self.center)).max(0.);
        self.relative_error(x, variance + distance(x, &self.center))
    }

    fn relative_error(&self, x: &[f64], scale: f64) -> f64 {
        let mut error = distance(x, &self.center);
        for q in &self.axes {
            let projection = dot(x, q) - dot(&self.center, q);
            error -= projection * projection;
        }
        if scale == 0. {
            return 0.;
        }
        let relative = error / scale;
        if relative <= 64. * f64::EPSILON {
            0.
        } else {
            relative
        }
    }

    pub(super) fn from_rows(rows: &[&[f64]]) -> (Self, Vec<Vec<f64>>) {
        let n = rows.len();
        let mut center = vec![0.; rows[0].len()];
        let mut energy = 0.;
        for x in rows {
            axpy(&mut center, 1. / n as f64, x);
            energy += dot(x, x) / n as f64;
        }
        let mut axes: Vec<Vec<f64>> = Vec::new();
        let mut contrasts: Vec<Vec<f64>> = Vec::new();
        let mut residual = rows
            .iter()
            .map(|x| {
                let mut v = x.to_vec();
                axpy(&mut v, -1., &center);
                v
            })
            .collect::<Vec<_>>();
        while axes.len() < RANK.min(n - 1).min(center.len()) {
            let mut pivot = 0;
            let mut longest = 0.;
            for (i, v) in residual.iter().enumerate() {
                let len = dot(v, v);
                if len > longest {
                    longest = len;
                    pivot = i;
                }
            }
            if longest <= (energy * 1e-12).max(f64::MIN_POSITIVE) {
                break;
            }
            // Carry the same row operations on barycentric coordinates as
            // on the address differences. No target value enters this loop.
            let mut q = residual[pivot].clone();
            let mut coeff = vec![-1. / n as f64; n];
            coeff[pivot] += 1.;
            for (axis, weights) in axes.iter().zip(&contrasts) {
                let gain = dot(rows[pivot], axis) - dot(&center, axis);
                axpy(&mut coeff, -gain, weights);
            }
            let norm = longest.sqrt();
            for x in q.iter_mut().chain(&mut coeff) {
                *x /= norm;
            }
            for v in &mut residual {
                let gain = dot(v, &q);
                axpy(v, -gain, &q);
            }
            axes.push(q);
            contrasts.push(coeff);
        }
        (
            Self {
                center,
                axes,
                energy,
            },
            contrasts,
        )
    }
}

#[derive(Debug, Clone)]
pub(super) struct Read {
    /// Ordered indices in the original sensory trace, after pruning.
    pub roles: Vec<usize>,
    pub ports: Vec<Span>,
    /// Variation shown to be dispensable, kept only for scope checks.
    pub ignored: Vec<Span>,
    pub joint: Span,
    pub rank: usize,
    pub uses_pair: bool,
    /// Row-major signed attention projection, one output per witness.
    pub contrast: Vec<f64>,
    pub bias: Vec<f64>,
    pub surprise: f64,
}

impl Read {
    pub fn query(&self, t: &Trace) -> Vec<f64> {
        let mut x = t.select(&self.roles);
        if self.uses_pair {
            x.extend_from_slice(&t.pair);
        }
        x
    }

    pub fn linear(rows: &[Trace], roles: Vec<usize>) -> Self {
        Self::measure(rows, roles, false)
    }

    fn measure(rows: &[Trace], roles: Vec<usize>, uses_pair: bool) -> Self {
        let mut keys = rows.iter().map(|t| t.select(&roles)).collect::<Vec<_>>();
        if uses_pair {
            for (k, t) in keys.iter_mut().zip(rows) {
                k.extend_from_slice(&t.pair);
            }
        }
        let (joint, coeff) = Span::from_rows(&keys.iter().map(Vec::as_slice).collect::<Vec<_>>());
        let n = rows.len();
        let width = keys[0].len();
        let mut contrast = vec![0.; n * width];
        for (axis, weights) in joint.axes.iter().zip(&coeff) {
            for (r, w) in contrast.chunks_exact_mut(width).zip(weights) {
                axpy(r, *w, axis);
            }
        }
        let bias = contrast
            .chunks_exact(width)
            .map(|r| 1. / n as f64 - dot(r, &joint.center))
            .collect::<Vec<_>>();
        let mut errors = 0.;
        let mut total = 0.;
        for (key, event) in keys.iter().zip(rows) {
            let mut value = vec![0.; event.effect.len()];
            for ((r, &b), witness) in contrast.chunks_exact(width).zip(&bias).zip(rows) {
                axpy(&mut value, dot(r, key) + b, &witness.effect);
            }
            errors += distance(&value, &event.effect);
            total += dot(&event.effect, &event.effect);
        }
        let surprise = errors / total.max(f64::MIN_POSITIVE);
        let rank = joint.rank();
        // Routing is still tested on the sensory ports. A nonlinear
        // interaction can affect a read only after those ports are bound.
        let joint = if uses_pair {
            Span::from_rows(&rows.iter().map(|x| x.keys.as_slice()).collect::<Vec<_>>()).0
        } else {
            joint
        };
        Self {
            rank,
            uses_pair,
            ports: vec![],
            ignored: vec![],
            roles,
            joint,
            contrast,
            bias,
            surprise,
        }
    }

    /// One unit plus its independent directions consume storage. Prediction
    /// scatter charges for unresolved variation. This is a design prior.
    pub fn complexity(&self) -> f64 {
        1. + 0.5 * self.rank as f64
    }
    pub fn cost(&self) -> f64 {
        self.complexity() + self.bias.len() as f64 * self.surprise
    }

    pub fn from_traces(rows: &[Trace]) -> Self {
        let arity = rows[0].arity();
        let ports = (0..arity)
            .map(|i| {
                let values = rows.iter().map(|x| x.part(i)).collect::<Vec<_>>();
                Span::from_rows(&values).0
            })
            .collect::<Vec<_>>();
        let mut read = Self::linear(rows, (0..arity).collect());
        // Pair values come from the original frozen neural operator. Their
        // extra directions pay the same complexity cost as any other input.
        if arity == 2 && read.surprise > 1e-10 {
            let paired = Self::measure(rows, read.roles.clone(), true);
            if paired.cost() + 1e-9 < read.cost() {
                read = paired;
            }
        }
        // A constant input is a potential context cue. It has never been
        // varied, so there is no evidence that it is dispensable.
        loop {
            let mut better = None;
            let mut best = read.cost();
            for &omit in &read.roles {
                if read.roles.len() == 1 || ports[omit].rank() == 0 {
                    continue;
                }
                let sub = read.roles.iter().copied().filter(|&r| r != omit).collect();
                let candidate = Self::linear(rows, sub);
                if candidate.cost() + 1e-9 < best && candidate.surprise <= read.surprise + 1e-9 {
                    best = candidate.cost();
                    better = Some(candidate);
                }
            }
            if let Some(next) = better {
                read = next;
            } else {
                break;
            }
        }
        for (i, span) in ports.into_iter().enumerate() {
            if read.roles.contains(&i) {
                read.ports.push(span);
            } else {
                read.ignored.push(span);
            }
        }
        read
    }
}
