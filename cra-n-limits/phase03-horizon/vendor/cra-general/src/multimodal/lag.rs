//! Query-dependent relative offsets with per-source salience. The score
//! for lag j=1..W is Q(current)[head,j-1] + K(source)[head]. Keys use
//! one scalar per head, and values are read strictly before writing.
use crate::{Error, Result, math};

pub(super) struct Past<'a> {
    pub keys: &'a [f64],
    pub values: &'a [f64],
    /// Next write index. A training batch indexes contiguous rows, while
    /// a stream wraps around after the last cached row.
    pub next: usize,
    pub available: usize,
}

impl Past<'_> {
    fn source(&self, j: usize, window: usize) -> usize {
        if self.next > j {
            self.next - 1 - j
        } else {
            self.next + window - 1 - j
        }
    }
    pub(super) fn read(
        &self,
        q: &[f64],
        out: &mut [f64],
        heads: usize,
        trace: &mut [f64],
    ) -> Result<()> {
        let window = q.len() / heads;
        let d = out.len();
        let width = d / heads;
        if self.available == 0 {
            return Ok(());
        }
        for h in 0..heads {
            let base = h * window;
            let probs = &mut trace[base..base + self.available];
            let mut max = f64::NEG_INFINITY;
            for (j, p) in probs.iter_mut().enumerate() {
                *p = q[base + j] + self.keys[self.source(j, window) * heads + h];
                max = max.max(*p);
            }
            let mut denom = 0.;
            for p in probs.iter_mut() {
                *p = (*p - max).exp();
                denom += *p;
            }
            if !denom.is_finite() {
                return Err(Error::NonFinite("lag softmax".into()));
            }
            let dest = &mut out[h * width..(h + 1) * width];
            for (j, p) in probs.iter_mut().enumerate() {
                *p /= denom;
                let a = self.source(j, window) * d + h * width;
                for (y, &v) in dest.iter_mut().zip(&self.values[a..a + width]) {
                    *y += *p * v;
                }
            }
        }
        Ok(())
    }
}

pub(super) struct Cache {
    window: usize,
    heads: usize,
    next: usize,
    keys: Vec<f64>,
    values: Vec<f64>,
    scratch: Vec<f64>,
}

impl Cache {
    pub(super) fn new(window: usize, heads: usize) -> Self {
        Self {
            window,
            heads,
            next: 0,
            keys: Vec::new(),
            values: Vec::new(),
            scratch: vec![0.; window * heads],
        }
    }
    pub(super) fn reset(&mut self) {
        self.keys.clear();
        self.values.clear();
        self.next = 0;
    }
    pub(super) fn scalars(&self) -> usize {
        self.keys.len() + self.values.len()
    }
    pub(super) fn step(&mut self, q: &[f64], k: &[f64], v: &[f64], out: &mut [f64]) -> Result<()> {
        if !math::all_finite(q) {
            return Err(Error::NonFinite("lag query".into()));
        }
        let available = self.keys.len() / self.heads;
        Past {
            keys: &self.keys,
            values: &self.values,
            next: self.next,
            available,
        }
        .read(q, out, self.heads, &mut self.scratch)?;
        self.append(k, v);
        Ok(())
    }
    pub(super) fn append(&mut self, k: &[f64], v: &[f64]) {
        if self.keys.len() / self.heads < self.window {
            self.keys.extend_from_slice(k);
            self.values.extend_from_slice(v);
        } else {
            let a = self.next * self.heads;
            self.keys[a..a + self.heads].copy_from_slice(k);
            let a = self.next * v.len();
            self.values[a..a + v.len()].copy_from_slice(v);
        }
        self.next = (self.next + 1) % self.window;
    }
}
