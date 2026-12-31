//! Finite-window Hilbert analysis of recorded or already predicted samples.
//! This module reports aggregate offline scores only. No device API.
use super::*;
use std::f64::consts::{PI, TAU};

pub(super) const CONTEXT: usize = 300;
pub const HORIZONS_MS: [usize; 7] = [20, 32, 40, 52, 64, 76, 88];
const END: usize = 21;
const OZ: usize = 7;

/// The DFT multiplier of the Hilbert transform is -i for each
/// positive-frequency bin, +i at its conjugate and 0 at DC/Nyquist.
/// Retain just the required columns of the corresponding circulant.
struct Kernel {
    total: usize,
    at: usize,
    len: usize,
    basis: Vec<f64>,
}
impl Kernel {
    fn new(total: usize, at: usize, len: usize) -> Self {
        let h = (0..total)
            .map(|d| {
                (1..=(total - 1) / 2)
                    .map(|k| (TAU * (k * d) as f64 / total as f64).sin())
                    .sum::<f64>()
                    * 2.
                    / total as f64
            })
            .collect::<Vec<_>>();
        let mut basis = Vec::with_capacity(len * total);
        for t in 0..total {
            for k in at..at + len {
                basis.push(h[(k + total - t) % total]);
            }
        }
        Self {
            total,
            at,
            len,
            basis,
        }
    }
    fn phases(&self, x: &[f64]) -> Vec<f64> {
        let mut y = linalg::mm(x, &self.basis, self.total);
        for (imag, real) in y.chunks_exact_mut(self.len).zip(x.chunks_exact(self.total)) {
            for (q, &p) in imag.iter_mut().zip(&real[self.at..]) {
                *q = q.atan2(p);
            }
        }
        y
    }
}
fn wrapped(x: f64) -> f64 {
    (x + PI).rem_euclid(TAU) - PI
}
#[derive(Default, Clone, Copy)]
struct Circular {
    n: usize,
    cos: f64,
    sin: f64,
    mae: f64,
    hits: usize,
}
#[derive(Serialize, Debug)]
pub struct PhaseScore {
    pub n: usize,
    pub plv: f64,
    pub cmae_deg: f64,
    pub bias_deg: f64,
    pub hit30: f64,
}
impl Circular {
    fn sample(&mut self, delta: f64) {
        let d = wrapped(delta);
        let (s, c) = d.sin_cos();
        self.n += 1;
        self.cos += c;
        self.sin += s;
        self.mae += d.abs();
        self.hits += usize::from(d.abs() <= PI / 6.);
    }
    fn scores(&self) -> Option<PhaseScore> {
        if self.n == 0 {
            return None;
        }
        let n = self.n as f64;
        Some(PhaseScore {
            n: self.n,
            plv: (self.cos.hypot(self.sin) / n).min(1.),
            cmae_deg: (self.mae / n).to_degrees(),
            bias_deg: self.sin.atan2(self.cos).to_degrees(),
            hit30: self.hits as f64 / n,
        })
    }
}

#[derive(Default, Clone, Copy)]
struct Events {
    phase: Circular,
    voltage: f64,
    cosine: f64,
}
#[derive(Serialize, Debug)]
pub struct EventScore {
    pub fraction: f64,
    pub phase: Option<PhaseScore>,
    pub mean_uv: Option<f64>,
    pub mean_cos: Option<f64>,
}
impl Events {
    fn record(&mut self, pred: &[f64], truth: &[f64], volts: &[f64], start: usize, target: f64) {
        // One first upward circular crossing per trace and window.
        // The reported phase and voltage are offline measured values at
        // that sample. A wrap in the negative direction is not an event.
        for k in start..=END {
            let a = wrapped(pred[k - 1] - target);
            let b = wrapped(pred[k] - target);
            if a < 0. && b >= 0. && b - a < PI {
                self.phase.sample(truth[k] - target);
                self.voltage += volts[k];
                self.cosine += truth[k].cos();
                break;
            }
        }
    }
    fn result(&self, traces: usize) -> EventScore {
        let n = self.phase.n;
        EventScore {
            fraction: n as f64 / traces as f64,
            phase: self.phase.scores(),
            mean_uv: (n > 0).then(|| self.voltage / n as f64),
            mean_cos: (n > 0).then(|| self.cosine / n as f64),
        }
    }
}

#[derive(Default)]
struct Scores {
    all: [Circular; 7],
    oz: [Circular; 7],
    events: [[Events; 2]; 2],
}
#[derive(Serialize, Debug)]
pub struct EventWindow {
    pub start_ms: usize,
    pub end_ms: usize,
    pub peak: EventScore,
    pub trough: EventScore,
    pub separation_uv: Option<f64>,
}
#[derive(Serialize, Debug)]
pub struct PhaseSummary {
    pub method: &'static str,
    pub all: [Option<PhaseScore>; 7],
    pub oz: [Option<PhaseScore>; 7],
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub crossings: Vec<EventWindow>,
}
impl Scores {
    fn row(&mut self, channel: usize, pred: &[f64], truth: &[f64], volts: &[f64], events: bool) {
        for (j, ms) in HORIZONS_MS.into_iter().enumerate() {
            let k = ms / 4 - 1;
            self.all[j].sample(pred[k] - truth[k]);
            if channel == OZ {
                self.oz[j].sample(pred[k] - truth[k]);
            }
        }
        if events {
            for (i, start) in [4, 9].into_iter().enumerate() {
                self.events[i][0].record(pred, truth, volts, start, 0.);
                self.events[i][1].record(pred, truth, volts, start, PI);
            }
        }
    }
    fn result(self, method: &'static str, events: bool) -> PhaseSummary {
        let mut crossings = vec![];
        if events {
            for (i, start_ms) in [20, 40].into_iter().enumerate() {
                let peak = self.events[i][0].result(self.all[0].n);
                let trough = self.events[i][1].result(self.all[0].n);
                let separation_uv = peak.mean_uv.zip(trough.mean_uv).map(|(x, y)| x - y);
                crossings.push(EventWindow {
                    start_ms,
                    end_ms: 88,
                    peak,
                    trough,
                    separation_uv,
                });
            }
        }
        PhaseSummary {
            method,
            all: self.all.map(|c| c.scores()),
            oz: self.oz.map(|c| c.scores()),
            crossings,
        }
    }
}

pub(super) struct Evaluator {
    full: Kernel,
    extension: Kernel,
    past: Kernel,
    scores: [Scores; 4],
    band: Band,
}
impl Evaluator {
    pub(super) fn new(band: Band, total: usize, at: usize) -> Self {
        Self {
            full: Kernel::new(total, at, HORIZON),
            extension: Kernel::new(CONTEXT + HORIZON, CONTEXT, HORIZON),
            past: Kernel::new(CONTEXT, CONTEXT - HISTORY, HISTORY),
            scores: Default::default(),
            band,
        }
    }
    pub(super) fn add(&mut self, measured: &[f64], forecast: &[f64]) -> Result<()> {
        let at = self.full.at;
        let mut past = Vec::with_capacity(CHANNELS * CONTEXT);
        let mut measured_extension = Vec::with_capacity(CHANNELS * (CONTEXT + HORIZON));
        let mut predicted_extension = Vec::with_capacity(CHANNELS * (CONTEXT + HORIZON));
        for (row, p) in measured
            .chunks_exact(self.full.total)
            .zip(forecast.chunks_exact(HORIZON))
        {
            past.extend_from_slice(&row[at - CONTEXT..at]);
            predicted_extension.extend_from_slice(&row[at - CONTEXT..at]);
            predicted_extension.extend_from_slice(p);
            measured_extension.extend_from_slice(&row[at - CONTEXT..at + HORIZON]);
        }
        let context = self.past.phases(&past);
        let pred = self.extension.phases(&predicted_extension);
        let oracle = self.extension.phases(&measured_extension);
        let truth = self.full.phases(measured);
        check(&truth, CHANNELS * HORIZON, "phase truth")?;
        check(&context, CHANNELS * HISTORY, "phase history")?;
        check(&pred, CHANNELS * HORIZON, "phase forecast")?;
        check(&oracle, CHANNELS * HORIZON, "phase upper bound")?;
        for c in 0..CHANNELS {
            let hist = &context[c * HISTORY..(c + 1) * HISTORY];
            let hold = [hist[HISTORY - 1]; HORIZON];
            let linear = extrapolate(hist);
            let range = c * HORIZON..(c + 1) * HORIZON;
            let voltage = &measured[c * self.full.total + at..][..HORIZON];
            for (score, guess) in self.scores.iter_mut().zip([
                &pred[range.clone()],
                &oracle[range.clone()],
                &hold,
                &linear,
            ]) {
                score.row(
                    c,
                    guess,
                    &truth[range.clone()],
                    voltage,
                    self.band == Band::B1,
                );
            }
        }
        Ok(())
    }
    pub(super) fn finish(self) -> Vec<PhaseSummary> {
        self.scores
            .into_iter()
            .zip(["pred", "oracle25", "hold", "linear"])
            .map(|(s, k)| s.result(k, self.band == Band::B1))
            .collect()
    }
}

fn extrapolate(phase: &[f64]) -> [f64; HORIZON] {
    let mut v = phase[0];
    let center = (phase.len() - 1) as f64 / 2.;
    let (mut sum, mut cov, mut variance) = (0., 0., 0.);
    for (i, &p) in phase.iter().enumerate() {
        if i != 0 {
            v += wrapped(p - phase[i - 1]);
        }
        let x = i as f64 - center;
        sum += v;
        cov += v * x;
        variance += x * x;
    }
    std::array::from_fn(|i| sum / phase.len() as f64 + (center + 1. + i as f64) * cov / variance)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn hilbert_matches_on_grid_cosine_odd_and_even() {
        for n in [300, 325, 500, 750, 1250] {
            let k = Kernel::new(n, n - 25, 25);
            let phi = |i| TAU * 13. * i as f64 / n as f64 + 0.37;
            let x = (0..n).map(|i| phi(i).cos()).collect::<Vec<_>>();
            let y = k.phases(&x);
            for (i, q) in y.iter().enumerate() {
                assert!(wrapped(q - phi(i + n - 25)).abs() < 1e-10);
            }
        }
    }
    #[test]
    fn registered_crossing_and_eventless_rows() {
        let mut s = Events::default();
        s.record(&[1.; 25], &[0.; 25], &[9.; 25], 4, 0.);
        let out = s.result(1);
        assert!(out.phase.is_none() && out.mean_uv.is_none());
        let pred = (0..25)
            .map(|i| wrapped((i as f64 - 4.) * 0.5))
            .collect::<Vec<_>>();
        s.record(&pred, &pred, &[3.; 25], 4, 0.);
        let out = s.result(2);
        assert_eq!(out.fraction, 0.5);
        assert_eq!(out.phase.unwrap().cmae_deg, 0.);
    }
    #[test]
    fn unwrap_regression_and_circular_wrap() {
        let phase = (0..50)
            .map(|i| wrapped(i as f64 * 0.25 + 3.))
            .collect::<Vec<_>>();
        assert!((extrapolate(&phase)[12] - (3. + 62. * 0.25)).abs() < 1e-10);
        let mut s = Circular::default();
        s.sample(PI + 0.01);
        s.sample(-PI - 0.01);
        let r = s.scores().unwrap();
        assert!(r.plv > 0.999 && r.cmae_deg > 179. && r.hit30 == 0.);
    }
}
