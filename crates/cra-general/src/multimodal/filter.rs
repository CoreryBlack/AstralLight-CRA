//! Depthwise causal convolution in parallel with the two running states.
//! By default tap one reads the previous input. There is no current
//! token or look-ahead. Coefficients start at zero so the initial function
//! and every shared parameter are identical to Carry for a given seed.

mod prune;

impl super::Config {
    pub fn validate_filter_lags(&self, lags: &[usize]) -> crate::Result<()> {
        if !lags.is_empty()
            && (self.mixer.filter_window() != Some(lags.len())
                || lags[0] == 0
                || lags.last().copied().unwrap() >= self.context
                || lags.windows(2).any(|p| p[0] >= p[1]))
        {
            return Err(crate::Error::Config(
                "expected one strictly increasing, positive, in-context lag per filter row".into(),
            ));
        }
        Ok(())
    }
}
impl super::Decoder {
    /// Choose sparse, causal delays without increasing the number of
    /// channel coefficients. An empty list means 1..=window. The maximum
    /// delay, not the number of taps, bounds the required streaming ring.
    pub fn with_filter_lags(mut self, lags: Vec<usize>) -> crate::Result<Self> {
        self.config.validate_filter_lags(&lags)?;
        self.filter_lags = lags;
        Ok(self)
    }
    pub fn filter_lags(&self) -> &[usize] {
        &self.filter_lags
    }
}

#[inline]
fn delay(lags: &[usize], i: usize) -> usize {
    if lags.is_empty() { i + 1 } else { lags[i] }
}

#[inline]
fn add(out: &mut [f64], coeff: &[f64], row: &[f64]) {
    for ((y, k), v) in out.iter_mut().zip(coeff).zip(row) {
        *y += k * v;
    }
}

pub(super) fn forward(
    time: usize,
    d: usize,
    lags: &[usize],
    weights: &[f64],
    input: &[f64],
    out: &mut [f64],
) {
    for (x, y) in input
        .chunks_exact(time * d)
        .zip(out.chunks_exact_mut(time * d))
    {
        for (lag, k) in weights.chunks_exact(d).take(time - 1).enumerate() {
            let skip = delay(lags, lag);
            if skip >= time {
                break;
            }
            let start = skip * d;
            for (output, source) in y[start..].chunks_exact_mut(d).zip(x.chunks_exact(d)) {
                add(output, k, source);
            }
        }
    }
}

pub(super) fn backward(
    time: usize,
    d: usize,
    lags: &[usize],
    weights: &[f64],
    input: &[f64],
    delta: &[f64],
    dv: &mut [f64],
) -> Vec<f64> {
    let mut dw = vec![0.; weights.len()];
    for ((x, y), dx) in input
        .chunks_exact(time * d)
        .zip(delta.chunks_exact(time * d))
        .zip(dv.chunks_exact_mut(time * d))
    {
        for (lag, (k, dk)) in weights
            .chunks_exact(d)
            .zip(dw.chunks_exact_mut(d))
            .take(time - 1)
            .enumerate()
        {
            let skip = delay(lags, lag);
            if skip >= time {
                break;
            }
            let start = skip * d;
            for ((dy, source), ds) in y[start..]
                .chunks_exact(d)
                .zip(x.chunks_exact(d))
                .zip(dx.chunks_exact_mut(d))
            {
                add(ds, k, dy);
                add(dk, source, dy);
            }
        }
    }
    dw
}

pub(super) struct Ring<'a> {
    weights: &'a [f64],
    products: &'a [f64],
    lags: &'a [usize],
    prior: Vec<f64>,
    next: usize,
}
impl<'a> Ring<'a> {
    pub(super) fn new(weights: &'a [f64], kernel_len: usize, lags: &'a [usize]) -> Self {
        let (weights, products) = weights.split_at(kernel_len);
        Self {
            weights,
            products,
            lags,
            prior: Vec::new(),
            next: 0,
        }
    }
    pub(super) fn reset(&mut self) {
        self.prior.clear();
        self.next = 0;
    }
    pub(super) fn scalars(&self) -> usize {
        self.prior.len()
    }
    fn apply(&self, out: &mut [f64]) {
        let d = out.len();
        if self.lags.is_empty() {
            let (first, last) = self.prior.split_at(self.next);
            let newest = first.rchunks_exact(d).chain(last.rchunks_exact(d));
            for (row, k) in newest.zip(self.weights.chunks_exact(d)) {
                add(out, k, row);
            }
        } else {
            let n = self.prior.len();
            for (&lag, k) in self.lags.iter().zip(self.weights.chunks_exact(d)) {
                if lag > n / d {
                    break;
                }
                let back = lag * d;
                let i = if self.next >= back {
                    self.next - back
                } else {
                    n - (back - self.next)
                };
                add(out, k, &self.prior[i..i + d]);
            }
        }
    }
    pub(super) fn step(&mut self, v: &[f64], out: Option<&mut [f64]>, scratch: &mut Vec<f64>) {
        let d = v.len();
        if let Some(y) = out {
            if self.products.is_empty() {
                self.apply(y)
            } else {
                scratch.clear();
                scratch.resize(d, 0.);
                self.apply(scratch);
                super::bilinear::combine(y, scratch, v, self.products);
            }
        }
        let capacity = self.lags.last().map_or(self.weights.len(), |lag| lag * d);
        if self.prior.len() < capacity {
            self.prior.extend_from_slice(v);
        } else {
            self.prior[self.next..self.next + d].copy_from_slice(v);
        }
        self.next += d;
        if self.next == capacity {
            self.next = 0;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn ring_matches_multiple_isolated_batches_including_wraps_and_skip() {
        for (window, lags) in [
            (1, &[][..]),
            (2, &[]),
            (7, &[]),
            (16, &[]),
            (4, &[1, 3, 6, 8]),
            (3, &[2, 4, 18]),
        ] {
            let mut scratch = Vec::new();
            let x: Vec<_> = (0..3 * 13 * 4).map(|i| (i as f64).sin()).collect();
            let k: Vec<_> = (0..4 * window).map(|i| (i as f64).cos()).collect();
            let mut out = vec![0.; x.len()];
            forward(13, 4, lags, &k, &x, &mut out);
            let mut ring = Ring::new(&k, k.len(), lags);
            for (i, (row, target)) in x.chunks_exact(4).zip(out.chunks_exact(4)).enumerate() {
                if i % 13 == 0 {
                    ring.reset();
                }
                assert_eq!(
                    ring.scalars(),
                    4 * lags.last().copied().unwrap_or(window).min(i % 13)
                );
                if i % 5 == 3 {
                    ring.step(row, None, &mut scratch);
                } else {
                    let mut y = [0.; 4];
                    ring.step(row, Some(&mut y), &mut scratch);
                    assert_eq!(&y, target);
                }
            }
        }
    }
}
