use super::*;
use coefficients::SOS;

/// The order is fixed for checkpoints, scores and the five-band API.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Band {
    B1,
    B2,
    B3,
    B4,
    B5,
}

impl Band {
    pub const ALL: [Band; 5] = [Self::B1, Self::B2, Self::B3, Self::B4, Self::B5];
    pub const fn hz(self) -> (usize, usize) {
        [(6, 18), (14, 34), (22, 50), (30, 66), (38, 82)][self as usize]
    }

    /// Each history starts at zero, even in a continuous recording.
    pub fn filter(self, history: &History) -> Result<[f64; CHANNELS * HISTORY]> {
        let mut x = history.0;
        for channel in x.chunks_exact_mut(HISTORY) {
            CausalFilter::new(self).apply(channel);
        }
        check(&x, x.len(), "filtered history")?;
        Ok(x)
    }
}

/// Forward-only transposed direct form II. A state belongs to one channel
/// of one trial. Keep it across chunks only for the continuous scoring path.
#[derive(Clone)]
pub struct CausalFilter {
    band: Band,
    delays: [[f64; 2]; 5],
}
impl CausalFilter {
    pub fn new(band: Band) -> Self {
        Self {
            band,
            delays: [[0.; 2]; 5],
        }
    }
    pub fn apply(&mut self, data: &mut [f64]) {
        for (z, &[a, b, c, d, e]) in self.delays.iter_mut().zip(&SOS[self.band as usize]) {
            let [mut s, mut t] = *z;
            for x in data.iter_mut() {
                let y = a * *x + s;
                s = b * *x - d * y + t;
                t = c * *x - e * y;
                *x = y;
            }
            *z = [s, t];
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct History(pub(super) [f64; CHANNELS * HISTORY]);
impl History {
    pub fn new(values: &[f64]) -> Result<Self> {
        check(values, CHANNELS * HISTORY, "raw waveform history")?;
        Ok(Self(values.try_into().unwrap()))
    }
    pub fn samples(&self) -> &[f64] {
        &self.0
    }
}

/// Label type deliberately differs from the forecast input type.
#[derive(Clone, Debug, PartialEq)]
pub struct Reference {
    pub(super) band: Band,
    pub(super) values: [f64; CHANNELS * HORIZON],
}
impl Reference {
    pub fn samples(&self) -> &[f64] {
        &self.values
    }
    pub fn band(&self) -> Band {
        self.band
    }
}

/// Offline crop helper. The view starts at stimulus onset. Constructing
/// it checks shape only, so even non-finite values outside the requested
/// interval cannot affect a forecast input.
#[derive(Clone, Copy)]
pub struct Trial<'a> {
    pub(super) data: &'a [f64],
    pub(super) n: usize,
}
impl<'a> Trial<'a> {
    pub fn new(onset_relative: &'a [f64]) -> Result<Self> {
        let n = onset_relative.len() / CHANNELS;
        if n < HISTORY || n * CHANNELS != onset_relative.len() {
            return Err(Error::Shape(
                "expected nine complete waveform channels".into(),
            ));
        }
        Ok(Self {
            data: onset_relative,
            n,
        })
    }
    pub fn history(self, at: usize) -> Result<History> {
        if !(HISTORY..=self.n).contains(&at) {
            return Err(Error::Index("waveform origin outside history".into()));
        }
        let mut values = [0.; CHANNELS * HISTORY];
        for (x, row) in values
            .chunks_exact_mut(HISTORY)
            .zip(self.data.chunks_exact(self.n))
        {
            x.copy_from_slice(&row[at - HISTORY..at]);
        }
        History::new(&values)
    }
    /// Offline scoring or source supervision. Warm up from at most 2 s
    /// before the origin. No state is shared with `Band::filter`.
    pub fn target(self, band: Band, at: usize) -> Result<Reference> {
        if at < HISTORY || at > self.n - HORIZON {
            return Err(Error::Index("incomplete waveform target".into()));
        }
        let start = at.saturating_sub(WARMUP);
        let mut values = [0.; CHANNELS * HORIZON];
        let mut buf = [0.; WARMUP + HORIZON];
        for (y, row) in values
            .chunks_exact_mut(HORIZON)
            .zip(self.data.chunks_exact(self.n))
        {
            let x = &mut buf[..at - start + HORIZON];
            x.copy_from_slice(&row[start..at + HORIZON]);
            CausalFilter::new(band).apply(x);
            y.copy_from_slice(&x[at - start..]);
        }
        check(&values, values.len(), "waveform target")?;
        Ok(Reference { band, values })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn five_causal_filters_match_scipy_across_chunks() {
        for (band, want) in Band::ALL.into_iter().zip(coefficients::EXPECTED) {
            let raw: Vec<_> = (0..525).map(|i| (i % 11) as f64 - 5.).collect();
            let mut x = raw.clone();
            let mut filter = CausalFilter::new(band);
            for chunk in x.chunks_mut(17) {
                filter.apply(chunk)
            }
            for (i, y) in [0, 49, 499, 500, 512, 524].into_iter().zip(want) {
                assert!((x[i] - y).abs() < 1e-11);
            }
            let data = raw.repeat(CHANNELS);
            let y = Trial::new(&data).unwrap().target(band, 500).unwrap();
            assert_eq!(y.samples(), x[500..].repeat(CHANNELS));
        }
    }
    #[test]
    fn stateless_inputs_ignore_warmup_future_and_other_channels() {
        let n = 525;
        let mut data = vec![0.; CHANNELS * n];
        data[449] = f64::NAN;
        data[500] = f64::NAN;
        data[450] = 1.;
        let t = Trial::new(&data).unwrap();
        let h = t.history(500).unwrap();
        assert!(t.target(Band::B2, 500).is_err());
        assert!(t.history(49).is_err());
        assert!(t.history(usize::MAX).is_err());
        assert!(t.target(Band::B2, 501).is_err());
        assert!(History::new(&data).is_err());
        assert!(
            Band::B2.filter(&h).unwrap()[HISTORY..]
                .iter()
                .all(|&v| v == 0.)
        );
        data[449] = 3.;
        data[500] = 7.;
        assert_eq!(Trial::new(&data).unwrap().history(500).unwrap(), h);
    }
}
