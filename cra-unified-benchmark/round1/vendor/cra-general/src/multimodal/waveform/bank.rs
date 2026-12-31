//! Inference on the five sub-bands of one raw history. All mutable
//! features have the lifetime of this call, never of the model or trial.
use super::*;
use crate::multimodal::waveform::coefficients::SOS;

type Frames = [[f64; CHANNELS]; HISTORY];

/// Process independent electrodes at the same time index. Each channel
/// starts with zero delays, just like a separate call to `Band::filter`.
fn section(frames: &mut Frames, [a, b, c, d, e]: [f64; 5]) {
    let mut s = [0.; CHANNELS];
    let mut t = [0.; CHANNELS];
    for values in frames {
        for i in 0..CHANNELS {
            let x = values[i];
            let y = a * x + s[i];
            s[i] = b * x - d * y + t[i];
            t[i] = c * x - e * y;
            values[i] = y;
        }
    }
}

fn first_section(h: &History) -> Frames {
    let mut frames = std::array::from_fn(|i| std::array::from_fn(|c| h.samples()[c * HISTORY + i]));
    section(&mut frames, SOS[0][0]);
    frames
}

fn finish_filter(notched: &Frames, band: Band) -> Result<[f64; CHANNELS * HISTORY]> {
    let mut frames = *notched;
    for &coefficients in &SOS[band as usize][1..] {
        section(&mut frames, coefficients);
    }
    let values = std::array::from_fn(|i| frames[i % HISTORY][i / HISTORY]);
    check(&values, values.len(), "filtered history")?;
    Ok(values)
}

/// An immutable, ordered five-band view. Construct once after loading a
/// bundle. Different output coefficients, thresholds and opening decisions
/// are retained for each band. Incompatible input transforms fall back to
/// independent features, even when the networks have the same shapes.
pub struct ForecastBank<'a> {
    models: &'a [Forecaster],
    shared: Option<&'a response::Response>,
}

impl<'a> ForecastBank<'a> {
    pub fn new(models: &'a [Forecaster]) -> Result<Self> {
        if models.iter().map(|m| m.projection().band()).ne(Band::ALL) {
            return Err(Error::Config(
                "expected one forecaster per band in B1..B5 order".into(),
            ));
        }
        if SOS.iter().any(|coeff| coeff[0] != SOS[0][0]) {
            return Err(Error::Config("inconsistent filter bank notch".into()));
        }
        let shared = models[0].temporal().response().filter(|basis| {
            models[1..]
                .iter()
                .all(|m| m.temporal().response().is_some_and(|r| r.same_basis(basis)))
        });
        Ok(Self { models, shared })
    }

    /// True if the non-linear temporal responses can share their input
    /// features. The linear route never computes these features.
    pub fn shares_response(&self) -> bool {
        self.shared.is_some()
    }

    /// Ordered, physical and standardized forecasts. The only observed
    /// data are the 50 raw samples of each of the nine electrodes.
    pub fn predict(&self, history: &History, route: Route) -> Result<Vec<Forecast>> {
        let linear = route == Route::Linear;
        let features = self
            .shared
            .filter(|_| !linear)
            .map(|r| r.prepare(history.samples()));
        let notched = first_section(history);
        self.models
            .iter()
            .map(|m| {
                let filtered = finish_filter(&notched, m.projection().band())?;
                let core = m.core_from(history, filtered, linear, features.as_ref())?;
                m.combine(core, route)
            })
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn channel_parallel_filter_is_bit_exact_and_resets() -> Result<()> {
        let mut rng = crate::rng::SplitMix64::new(61);
        for scale in [1., 1e6, 0., 1e-8, -0., 3.] {
            let x: Vec<_> = (0..CHANNELS * HISTORY)
                .map(|_| scale * ((rng.next_u64() >> 11) as f64 / 4503599627370496. - 1.))
                .collect();
            let history = History::new(&x)?;
            let first = first_section(&history);
            for band in Band::ALL {
                assert_eq!(
                    finish_filter(&first, band)?.map(f64::to_bits),
                    band.filter(&history)?.map(f64::to_bits)
                );
            }
        }
        Ok(())
    }

    fn synthetic() -> Result<Vec<Forecaster>> {
        let mut rng = crate::rng::SplitMix64::new(499);
        let n = CHANNELS * (WARMUP + HORIZON);
        let raw: Vec<_> = (0..2 * COORDINATES * n)
            .map(|_| (rng.next_u64() >> 11) as f64 / 4503599627370496. - 1.)
            .collect();
        let trials: Vec<_> = raw.chunks_exact(n).map(Trial::new).collect::<Result<_>>()?;
        let source = Source::new(&trials, &[WARMUP])?;
        let mut models = Vec::new();
        for band in Band::ALL {
            let s = source.spatial_statistics(band)?;
            let samples: Vec<_> = trials
                .iter()
                .map(|&t| {
                    Ok(Example {
                        history: t.history(WARMUP)?,
                        reference: t.target(band, WARMUP)?,
                    })
                })
                .collect::<Result<_>>()?;
            let prior = Temporal::fit_response(&[&s], 0.001, &samples, 2.)?;
            let model = Forecaster::new(
                Projection::fit(&[&s])?,
                prior,
                NetworkConfig {
                    encoder: Encoder::Compact,
                    interaction: Interaction::Cra { slots: 4 },
                    width: 4,
                    phase: true,
                    space: Space::Electrode,
                },
                band as u64,
            )?;
            models.push(model);
        }
        Ok(models)
    }

    fn check_bank(models: &[Forecaster], shared: bool) -> Result<()> {
        let bank = ForecastBank::new(models)?;
        assert_eq!(bank.shares_response(), shared);
        let x: Vec<_> = (0..CHANNELS * HISTORY)
            .map(|i| (i as f64 * 0.3).sin())
            .collect();
        let h = History::new(&x)?;
        for route in [Route::Linear, Route::Main, Route::Always, Route::Auto] {
            let results = bank.predict(&h, route)?;
            assert_eq!(results.len(), 5);
            for (m, y) in models.iter().zip(results) {
                let r = m.predict(&h, route)?;
                assert_eq!(y.physical(), r.physical());
                assert_eq!(y.standardized(), r.standardized());
                assert_eq!(y.decision, r.decision);
            }
        }
        Ok(())
    }

    #[test]
    fn identical_bases_reuse_only_current_input_and_mixed_bases_fall_back() -> Result<()> {
        let mut models = synthetic()?;
        assert!(ForecastBank::new(&models[1..]).is_err());
        models.swap(0, 4);
        assert!(ForecastBank::new(&models).is_err());
        models.swap(0, 4);
        check_bank(&models, true)?;
        // A valid but different fitted scale precludes sharing the features.
        let mut json: serde_json::Value = serde_json::from_str(&models[4].to_json()?).unwrap();
        json["temporal"]["response"]["scale"][3] = serde_json::json!(1.23456);
        models[4] = Forecaster::from_json(&json.to_string())?;
        check_bank(&models, false)?;
        Ok(())
    }
}
