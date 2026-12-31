//! Offline validation on complete public recordings. The data-flow
//! boundary here is deliberate. `Forecaster` consumes only `History`.
//! Measured extensions are used separately for scoring and for fitting
//! target-side linear decoders, never as input to the waveform model.
use super::*;
mod decoder;
mod phase;
pub use decoder::{Accuracy, Decoding, bits_per_minute};
pub use phase::{EventScore, EventWindow, HORIZONS_MS, PhaseScore, PhaseSummary};

#[derive(Clone, Copy, Serialize, Debug)]
#[serde(rename_all = "snake_case")]
pub enum Cohort {
    Benchmark,
    Beta,
}
impl Cohort {
    fn origin(self) -> usize {
        match self {
            Self::Benchmark => 500,
            Self::Beta => 450,
        }
    }
    fn blocks(self) -> usize {
        match self {
            Self::Benchmark => 6,
            Self::Beta => 4,
        }
    }
    fn valid(self, n: usize) -> bool {
        match self {
            Self::Benchmark => n == 1250,
            Self::Beta => matches!(n, 500 | 750),
        }
    }
}

#[derive(Serialize, Debug)]
pub struct BandScores {
    pub band: Band,
    pub opened: usize,
    pub max_prefix_error: f64,
    pub phase: Vec<PhaseSummary>,
}
#[derive(Serialize, Debug)]
pub struct Evaluation {
    pub cohort: Cohort,
    pub origin: usize,
    pub trials: usize,
    pub route: Route,
    pub horizons_ms: [usize; 7],
    pub bands: Vec<BandScores>,
    pub decoding: Vec<Decoding>,
}

struct Observation {
    full: Vec<f64>,
    measured: Vec<f64>,
    predicted: Vec<f64>,
    prefix_error: f64,
}

fn observation(
    trial: Trial<'_>,
    at: usize,
    band: Band,
    forecast: &Forecast,
) -> Result<Observation> {
    let mut measured = Vec::with_capacity(CHANNELS * (HISTORY + HORIZON));
    let mut predicted = Vec::with_capacity(measured.capacity());
    let mut full = trial.data.to_vec();
    let mut error = 0f64;
    for (channel, row) in full.chunks_exact_mut(trial.n).enumerate() {
        // Construct the causal side first. The phase scorer independently
        // filters the entire measured row and we compare every past sample.
        let mut prefix = row[..at].to_vec();
        CausalFilter::new(band).apply(&mut prefix);
        predicted.extend_from_slice(&prefix[at - HISTORY..]);
        predicted
            .extend_from_slice(&forecast.physical()[channel * HORIZON..(channel + 1) * HORIZON]);
        CausalFilter::new(band).apply(row);
        for (u, &v) in prefix.iter().zip(row.iter()) {
            error = error.max((u - v).abs());
        }
        measured.extend_from_slice(&row[at - HISTORY..at + HORIZON]);
    }
    check(&full, CHANNELS * trial.n, "measured trial")?;
    if error != 0. {
        return Err(Error::Value(
            "continuous filtering changed a past sample".into(),
        ));
    }
    Ok(Observation {
        full,
        measured,
        predicted,
        prefix_error: error,
    })
}

/// `trials` must be class-major in the native order, block-minor.
/// Stage 2 has access to other target blocks for its own closed-form
/// estimates, so its accuracy is not calibration-free recognition.
pub fn evaluate(
    models: &[Forecaster],
    trials: &[Trial<'_>],
    cohort: Cohort,
    route: Route,
) -> Result<Evaluation> {
    if models.iter().map(|m| m.projection().band()).ne(Band::ALL)
        || trials.len() != COORDINATES * cohort.blocks()
        || !cohort.valid(trials[0].n)
        || trials.iter().any(|x| x.n != trials[0].n)
    {
        return Err(Error::Shape(
            "require five ordered frozen bands and one complete cohort subject".into(),
        ));
    }
    let origin = cohort.origin();
    let mut labels = decoder::Decoder::new(cohort)?;
    let mut bands = vec![];
    for model in models {
        let band = model.projection().band();
        let mut phase = phase::Evaluator::new(band, trials[0].n, origin);
        let (mut opened, mut max_prefix_error) = (0, 0f64);
        let mut templates = Vec::with_capacity(trials.len());
        let mut queries = Vec::with_capacity(trials.len());
        for &trial in trials {
            let forecast = model.predict(&trial.history(origin)?, route)?;
            opened += usize::from(forecast.decision.opened);
            let obs = observation(trial, origin, band, &forecast)?;
            max_prefix_error = max_prefix_error.max(obs.prefix_error);
            phase.add(&obs.full, forecast.physical())?;
            templates.push(obs.measured);
            queries.push(obs.predicted);
        }
        labels.update(band, &templates, &queries)?;
        bands.push(BandScores {
            band,
            opened,
            max_prefix_error,
            phase: phase.finish(),
        });
    }
    Ok(Evaluation {
        cohort,
        origin,
        trials: trials.len(),
        route,
        horizons_ms: HORIZONS_MS,
        bands,
        decoding: labels.finish()?,
    })
}
