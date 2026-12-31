//! Subject-level waveform metrics. Each 52 ms result uses a prefix of
//! the very same 25-sample forecast. No refits or teacher forcing.
use cra_general::multimodal::waveform::{HORIZON, PREFIX};
use serde::Serialize;

#[derive(Default, Clone, Copy)]
struct Sums {
    n: usize,
    x: f64,
    y: f64,
    xx: f64,
    yy: f64,
    xy: f64,
    l1: f64,
    l2: f64,
}
impl Sums {
    fn push(&mut self, x: f64, y: f64) {
        self.n += 1;
        self.x += x;
        self.xx += x * x;
        self.y += y;
        self.yy += y * y;
        self.xy += x * y;
        self.l1 += (x - y).abs();
        self.l2 += (x - y) * (x - y);
    }
    fn add(&mut self, b: &Self) {
        self.n += b.n;
        self.x += b.x;
        self.xx += b.xx;
        self.y += b.y;
        self.yy += b.yy;
        self.xy += b.xy;
        self.l1 += b.l1;
        self.l2 += b.l2;
    }
    fn correlation(&self) -> Option<(f64, f64)> {
        let n = self.n as f64;
        let vx = self.xx - self.x * self.x / n;
        let vy = self.yy - self.y * self.y / n;
        let cov = self.xy - self.x * self.y / n;
        let denominator = vx + vy + (self.x - self.y).powi(2) / n;
        if vx <= 1e-14 * self.xx || vy <= 1e-14 * self.yy || self.n < 2 {
            return None;
        }
        Some((
            (cov / (vx * vy).sqrt()).clamp(-1., 1.),
            (2. * cov / denominator).clamp(-1., 1.),
        ))
    }
}

#[derive(Default, Clone)]
struct Accumulator {
    sums: Sums,
    traces: usize,
    valid: usize,
    pcc: f64,
    ccc: f64,
    windows: usize,
    window_pcc: f64,
    valid_windows: usize,
}
#[derive(Serialize, Debug)]
pub struct Scores {
    pub n: usize,
    pub pcc: f64,
    pub ccc: f64,
    pub mae: f64,
    pub rmse: f64,
    pub trace_pcc: Option<f64>,
    pub trace_ccc: Option<f64>,
    pub missing_traces: usize,
    pub window_pcc: Option<f64>,
    pub missing_windows: usize,
}
impl Accumulator {
    fn measure(&mut self, x: &[f64], y: &[f64], length: usize) {
        let mut window = Sums::default();
        for (a, b) in x.chunks_exact(HORIZON).zip(y.chunks_exact(HORIZON)) {
            let mut row = Sums::default();
            for (&u, &v) in a[..length].iter().zip(b) {
                row.push(u, v);
            }
            if let Some((p, c)) = row.correlation() {
                self.pcc += p;
                self.ccc += c;
                self.valid += 1;
            }
            self.traces += 1;
            window.add(&row);
        }
        if let Some((p, _)) = window.correlation() {
            self.window_pcc += p;
            self.valid_windows += 1;
        }
        self.windows += 1;
        self.sums.add(&window);
    }
    fn scores(&self) -> super::Any<Scores> {
        let (pcc, ccc) = self
            .sums
            .correlation()
            .ok_or("undefined subject correlation")?;
        let n = self.sums.n as f64;
        if ![pcc, ccc, self.sums.l1, self.sums.l2]
            .iter()
            .all(|x| x.is_finite())
        {
            return Err("non-finite metric".into());
        }
        Ok(Scores {
            n: self.windows,
            pcc,
            ccc,
            mae: self.sums.l1 / n,
            rmse: (self.sums.l2 / n).sqrt(),
            trace_pcc: (self.valid > 0).then(|| self.pcc / self.valid as f64),
            trace_ccc: (self.valid > 0).then(|| self.ccc / self.valid as f64),
            missing_traces: self.traces - self.valid,
            window_pcc: (self.valid_windows > 0)
                .then(|| self.window_pcc / self.valid_windows as f64),
            missing_windows: self.windows - self.valid_windows,
        })
    }
}
#[derive(Default, Clone)]
pub struct Pair {
    short: Accumulator,
    long: Accumulator,
}
impl Pair {
    pub fn update(&mut self, pred: &[f64], truth: &[f64]) {
        assert_eq!(pred.len(), truth.len());
        assert_eq!(pred.len() % HORIZON, 0);
        self.short.measure(pred, truth, PREFIX);
        self.long.measure(pred, truth, HORIZON);
    }
    pub fn scores(&self) -> super::Any<[Scores; 2]> {
        Ok([self.short.scores()?, self.long.scores()?])
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn prefix_uses_both_rows_not_first_26_points() {
        let a: Vec<_> = (0..HORIZON * 2).map(|i| i as f64).collect();
        let mut b = a.clone();
        for row in b.chunks_exact_mut(HORIZON) {
            row[PREFIX..].fill(30.);
        }
        let mut p = Pair::default();
        p.update(&a, &b);
        let [short, long] = p.scores().unwrap();
        assert_eq!(short.pcc, 1.);
        assert_eq!(short.ccc, 1.);
        assert_eq!(short.mae, 0.);
        assert!(long.pcc < 1.);
        assert!(long.rmse > 0.);
        assert!(long.trace_pcc.unwrap() < 1.);
    }
}
