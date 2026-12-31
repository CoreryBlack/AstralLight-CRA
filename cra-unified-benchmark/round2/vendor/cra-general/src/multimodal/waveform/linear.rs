//! A shared linear temporal reference learned from source-only sufficient
//! statistics. It also provides a cheap main path for conditional residuals.
//! Unfiltered history is an explicit control, using the same 50 observations.
use super::*;
use linalg::{mm, transpose, whitening};
const L: usize = HISTORY;
const H: usize = HORIZON;

#[derive(Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Moments {
    xx: Vec<f64>,
    yx: Vec<f64>,
}
impl Moments {
    pub(super) fn new(x: &[f64], y: &[f64]) -> Self {
        let n = x.len() / L;
        let xx = mm(&transpose(x, L), x, n);
        let yx = mm(&transpose(y, H), x, n);
        Self { xx, yx }
    }
    pub(super) fn validate(&self) -> Result<()> {
        check(&self.xx, L * L, "source history Gram")?;
        check(&self.yx, H * L, "source cross moment")
    }
}

#[derive(Clone, Copy, Debug, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum Input {
    Filtered,
    Raw,
    /// Fit a second shared map to the channel mean. No new input samples.
    FilteredSpatial,
    RawSpatial,
    /// No fitted temporal shortcut. The trainable four-stream path owns A.
    Neural,
}
impl Input {
    pub fn spatial(self) -> bool {
        matches!(self, Self::RawSpatial | Self::FilteredSpatial)
    }
    pub fn filtered(self) -> bool {
        matches!(self, Self::Filtered | Self::FilteredSpatial | Self::Neural)
    }
}

/// Average across the electrode axis, keeping each window separate.
pub(super) fn means(x: &[f64], width: usize) -> Vec<f64> {
    let mut avg = vec![0.; x.len() / CHANNELS];
    for (window, mean) in x
        .chunks_exact(CHANNELS * width)
        .zip(avg.chunks_exact_mut(width))
    {
        for row in window.chunks_exact(width) {
            for (m, &v) in mean.iter_mut().zip(row) {
                *m += v;
            }
        }
        for m in mean {
            *m /= CHANNELS as f64;
        }
    }
    avg
}

struct Pooled {
    g: Vec<f64>,
    p: Vec<f64>,
}
impl Pooled {
    fn new() -> Self {
        Self {
            g: vec![0.; L * L],
            p: vec![0.; H * L],
        }
    }
    /// Centering each window subtracts C times the outer product
    /// of the channel means from each uncentered cross moment.
    fn add(&mut self, all: &Moments, subtract: Option<&Moments>, n: usize) -> Result<()> {
        let centered = |x: f64, m: Option<f64>| x - CHANNELS as f64 * m.unwrap_or(0.);
        let scale = (0..L)
            .map(|i| {
                let j = i * L + i;
                centered(all.xx[j], subtract.map(|m| m.xx[j]))
            })
            .sum::<f64>()
            / L as f64;
        if !scale.is_finite() || scale <= 0. {
            return Err(Error::Value("zero source energy".into()));
        }
        for (i, x) in self.g.iter_mut().enumerate() {
            *x += centered(all.xx[i], subtract.map(|m| m.xx[i])) / scale / n as f64;
        }
        for (i, x) in self.p.iter_mut().enumerate() {
            *x += centered(all.yx[i], subtract.map(|m| m.yx[i])) / scale / n as f64;
        }
        Ok(())
    }
    fn solve(mut self, ridge: f64) -> Result<(Vec<f64>, Vec<f64>)> {
        for i in 0..L {
            self.g[i * L + i] += ridge;
        }
        let w = whitening(&self.g, L)?;
        Ok((mm(&mm(&self.p, &transpose(&w, L), L), &w, L), w))
    }
}

#[derive(Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Temporal {
    band: Band,
    input: Input,
    ridge: f64,
    weights: Vec<f64>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    mean_delta: Vec<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    response: Option<response::Response>,
}
impl Temporal {
    pub fn fit(subjects: &[&SubjectStatistics], input: Input, ridge: f64) -> Result<Self> {
        Self::fit_inner(subjects, input, ridge, None)
    }
    /// Use raw common and contrast maps plus a source-only bilinear
    /// response estimated on the indicated subset of their examples.
    pub fn fit_response(
        subjects: &[&SubjectStatistics],
        ridge: f64,
        examples: &[Example],
        response_ridge: f64,
    ) -> Result<Self> {
        Self::fit_inner(
            subjects,
            Input::RawSpatial,
            ridge,
            Some((examples, response_ridge)),
        )
    }
    fn fit_inner(
        subjects: &[&SubjectStatistics],
        input: Input,
        ridge: f64,
        response: Option<(&[Example], f64)>,
    ) -> Result<Self> {
        let band = subjects
            .first()
            .ok_or_else(|| Error::Config("missing temporal sources".into()))?
            .band;
        if input == Input::Neural {
            if ridge != 0. || response.is_some() {
                return Err(Error::Config("neural path has no ridge fit".into()));
            }
            for s in subjects {
                s.validate()?;
                if s.band != band {
                    return Err(Error::Config("mixed temporal bands".into()));
                }
            }
            return Ok(Self {
                band,
                input,
                ridge,
                weights: vec![],
                mean_delta: vec![],
                response: None,
            });
        }
        if !ridge.is_finite() || ridge <= 0. {
            return Err(Error::Config("positive regularization required".into()));
        }
        let mut base = Pooled::new();
        let mut common = Pooled::new();
        for &s in subjects {
            s.validate()?;
            if s.band != band {
                return Err(Error::Config("mixed temporal bands".into()));
            }
            let m = if input.filtered() {
                &s.filtered
            } else {
                &s.raw
            };
            let mean = if input.spatial() {
                let parts = s
                    .spatial
                    .as_ref()
                    .ok_or_else(|| Error::Config("missing common-mode moments".into()))?;
                let v = &parts[usize::from(input.filtered())];
                common.add(v, None, subjects.len())?;
                Some(v)
            } else {
                None
            };
            base.add(m, mean, subjects.len())?;
        }
        let (weights, wd) = base.solve(ridge)?;
        let mut wm = vec![];
        let mut mean_delta = vec![];
        if input.spatial() {
            (mean_delta, wm) = common.solve(ridge)?;
            for (m, x) in mean_delta.iter_mut().zip(&weights) {
                *m -= x;
            }
        }
        let mut model = Self {
            band,
            input,
            ridge,
            weights,
            mean_delta,
            response: None,
        };
        if let Some((examples, reg)) = response {
            model.response = Some(response::Response::fit(&model, &wm, &wd, examples, reg)?);
        }
        model.validate()?;
        Ok(model)
    }
    pub fn validate(&self) -> Result<()> {
        if self.input == Input::Neural {
            if self.ridge != 0.
                || !self.weights.is_empty()
                || !self.mean_delta.is_empty()
                || self.response.is_some()
            {
                return Err(Error::Config("unexpected prior on neural path".into()));
            }
            return Ok(());
        }
        if !self.ridge.is_finite() || self.ridge <= 0. {
            return Err(Error::Config("invalid temporal regularization".into()));
        }
        check(
            &self.mean_delta,
            if self.input.spatial() { H * L } else { 0 },
            "common-mode delta",
        )?;
        if let Some(r) = &self.response {
            if self.input != Input::RawSpatial {
                return Err(Error::Config("incompatible response inputs".into()));
            }
            r.validate()?;
        }
        check(&self.weights, H * L, "temporal matrix")
    }
    pub fn response_ridge(&self) -> Option<f64> {
        self.response.as_ref().map(|r| r.ridge)
    }
    pub fn response_parameters(&self) -> usize {
        self.response
            .as_ref()
            .map_or(0, response::Response::parameters)
    }
    pub fn parameters(&self) -> usize {
        self.weights.len() + self.mean_delta.len()
    }
    pub fn band(&self) -> Band {
        self.band
    }
    pub fn input(&self) -> Input {
        self.input
    }
    pub fn ridge(&self) -> f64 {
        self.ridge
    }
    pub(super) fn response(&self) -> Option<&response::Response> {
        self.response.as_ref()
    }
    pub(super) fn apply(&self, x: &[f64]) -> Vec<f64> {
        self.apply_with(x, None)
    }
    pub(super) fn apply_with(&self, x: &[f64], shared: Option<&response::Features>) -> Vec<f64> {
        let Some(response) = &self.response else {
            return self.linear(x);
        };
        let own;
        let features = if let Some(shared) = shared {
            shared
        } else {
            own = response.prepare(x);
            &own
        };
        let mut y = self.map(x, Some(&features.mean));
        response.add(features, &mut y);
        y
    }
    pub(super) fn linear(&self, x: &[f64]) -> Vec<f64> {
        let mean = self.input.spatial().then(|| means(x, L));
        self.map(x, mean.as_deref())
    }
    fn map(&self, x: &[f64], mean: Option<&[f64]>) -> Vec<f64> {
        let mut y = linalg::mm_t(x, &self.weights, L);
        if let Some(mean) = mean {
            // Equivalent to W_d(x_i - m) + W_m m. Only one extra row.
            for (m, window) in mean.chunks_exact(L).zip(y.chunks_exact_mut(CHANNELS * H)) {
                for (t, w) in self.mean_delta.chunks_exact(L).enumerate() {
                    let v = linalg::dot(w, m);
                    for row in window.chunks_exact_mut(H) {
                        row[t] += v;
                    }
                }
            }
        }
        y
    }
    pub fn predict(&self, h: &History) -> Result<Vec<f64>> {
        self.validate()?;
        if self.input == Input::Neural {
            return Err(Error::Config(
                "neural prediction requires the full forecaster".into(),
            ));
        }
        let y = if self.input.filtered() {
            self.apply(&self.band.filter(h)?)
        } else {
            self.apply(h.samples())
        };
        check(&y, CHANNELS * H, "temporal reference forecast")?;
        Ok(y)
    }
}
