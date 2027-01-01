//! Native continuous input and output for short-horizon waveform prediction.
//!
//! The public inference boundary is exactly nine rows of 50 observed scalar
//! samples. No tokenization, subject ID, class, calibration data or future
//! padding. Filtering for targets is an independent offline operation.
//! All matrices, including multi-electrode recordings, are row-major.
mod coefficients;
mod coordinates;
pub use coordinates::Space;
mod eager;
mod filter;
mod frequency;
#[cfg(all(feature = "accelerate", target_os = "macos"))]
mod gaussian;
mod model;
mod network;
pub mod offline;
pub use model::{
    Calibration, Decision, Example, Forecast, ForecastBank, Forecaster, GateTarget, Route,
    WaveTrainer,
};
pub use network::{Encoder, Interaction, NetworkConfig};
mod linalg;
mod loss;
pub use loss::Loss;
mod linear;
pub use linear::{Input, Temporal};
mod response;
mod source;
mod window;
pub use filter::{Band, CausalFilter, History, Reference, Trial};
pub use source::{Projection, Source, SubjectStatistics};
pub use window::HistoryBuffer;

use crate::{Error, Result, math};
use serde::{Deserialize, Serialize};

pub const CHANNELS: usize = 9;
pub const COORDINATES: usize = 40;
pub const HISTORY: usize = 50;
pub const HORIZON: usize = 25;
pub const PREFIX: usize = 13;
pub const WARMUP: usize = 500;
pub const SAMPLE_RATE: usize = 250;
pub const ELECTRODES: [&str; CHANNELS] =
    ["Pz", "PO5", "PO3", "POz", "PO4", "PO6", "O1", "Oz", "O2"];

fn check(data: &[f64], len: usize, name: &str) -> Result<()> {
    if data.len() != len {
        return Err(Error::Shape(format!("{name} needs {len} values")));
    }
    if !math::all_finite(data) {
        return Err(Error::NonFinite(name.into()));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    pub(super) fn calibration() -> (SubjectStatistics, History, Reference) {
        calibrated(false)
    }
    fn calibrated(spatial: bool) -> (SubjectStatistics, History, Reference) {
        let mut rng = crate::rng::SplitMix64::new(23);
        let raw = (0..COORDINATES * 2 * CHANNELS * (WARMUP + HORIZON))
            .map(|_| (rng.next_u64() >> 11) as f64 / 4503599627370496. - 1.)
            .collect::<Vec<_>>();
        let trials: Vec<_> = raw
            .chunks_exact(CHANNELS * (WARMUP + HORIZON))
            .map(|x| Trial::new(x).unwrap())
            .collect();
        let src = Source::new(&trials, &[WARMUP]).unwrap();
        (
            if spatial {
                src.spatial_statistics(Band::B1)
            } else {
                src.statistics(Band::B1)
            }
            .unwrap(),
            trials[0].history(WARMUP).unwrap(),
            trials[0].target(Band::B1, WARMUP).unwrap(),
        )
    }
    #[test]
    fn spatial_fit_keeps_constant_and_contrast_modes_separate() {
        let (basic, _, _) = calibration();
        assert!(Temporal::fit(&[&basic], Input::RawSpatial, 1e-3).is_err());
        let (s, h, _) = calibrated(true);
        for input in [Input::RawSpatial, Input::FilteredSpatial] {
            let t = Temporal::fit(&[&s], input, 1e-3).unwrap();
            assert_eq!(t.parameters(), 2500);
            let x = linear::means(h.samples(), HISTORY);
            let common = History::new(&x.repeat(CHANNELS)).unwrap();
            let delta = History::new(
                &h.samples()
                    .iter()
                    .zip(common.samples())
                    .map(|(&a, b)| a - b)
                    .collect::<Vec<_>>(),
            )
            .unwrap();
            let a = t.predict(&h).unwrap();
            let b = t.predict(&common).unwrap();
            let c = t.predict(&delta).unwrap();
            for ((x, y), z) in a.iter().zip(&b).zip(&c) {
                assert!((x - y - z).abs() < 1e-11);
            }
            for row in b.chunks_exact(HORIZON) {
                assert_eq!(row, &b[..HORIZON]);
            }
            for x in linear::means(&c, HORIZON) {
                assert!(x.abs() < 1e-11);
            }
            let mut v = h.samples().to_vec();
            v.rotate_right(HISTORY);
            let mut a = a;
            a.rotate_right(HORIZON);
            for (x, y) in a.iter().zip(t.predict(&History::new(&v).unwrap()).unwrap()) {
                assert!((x - y).abs() < 1e-11);
            }
        }
    }
    #[test]
    fn full_rank_and_two_temporal_controls() {
        let (s, h, y) = calibration();
        let p = Projection::fit(&[&s]).unwrap();
        let projected = p.target(&y).unwrap();
        assert_eq!(p.input(&h).unwrap().len(), 2000);
        for (a, b) in p.reconstruct(&projected).unwrap().iter().zip(y.samples()) {
            assert!((a - b).abs() < 1e-10);
        }
        for input in [Input::Filtered, Input::Raw] {
            let t = Temporal::fit(&[&s], input, 1e-5).unwrap();
            let pred = t.predict(&h).unwrap();
            assert!(pred.iter().any(|v| v.abs() > 0.01));
        }
        let mut other = s.clone();
        other.band = Band::B2;
        assert!(Projection::fit(&[&s, &other]).is_err());
        assert!(Temporal::fit(&[&s, &other], Input::Filtered, 1e-4).is_err());
    }
}
