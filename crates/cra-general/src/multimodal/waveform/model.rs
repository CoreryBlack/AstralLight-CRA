//! Per-band model, training and optional source-calibrated routing.
//! The compact model can skip its complete neural branch on a closed
//! route. MultiStream always evaluates its temporal and phase proposal,
//! then decides whether the interaction branch should run.
use super::*;
use crate::optim::{AdamW, AdamWConfig};
use linalg::dot;
use network::{Network, Values};
#[path = "bank.rs"]
mod bank;
pub use bank::ForecastBank;

const Z: usize = COORDINATES;
const H: usize = HORIZON;
#[derive(Clone, Copy, Debug, Default, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum GateTarget {
    #[default]
    Projection,
    Physical,
    Dual,
}
impl GateTarget {
    pub fn projected(&self) -> bool {
        *self == Self::Projection
    }
}

#[derive(Clone, Copy, Default, Debug, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum Route {
    /// Without source evidence the default falls back to the temporal branch.
    #[default]
    Auto,
    /// Only shared linear maps, skipping even the optional response.
    Linear,
    Main,
    Always,
}

#[derive(Clone, Debug, Serialize, Deserialize, Default)]
#[serde(deny_unknown_fields)]
pub struct Calibration {
    #[serde(default, skip_serializing_if = "GateTarget::projected")]
    target: GateTarget,
    cost: f64,
    groups: Vec<Group>,
}
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Group {
    upper: f64,
    count: usize,
    gain: f64,
    weight: f64,
}
#[derive(Debug, Serialize, Clone, Copy, PartialEq)]
pub struct Decision {
    pub score: f64,
    pub gain: Option<f64>,
    pub weight: f64,
    pub slots: usize,
    pub opened: bool,
}

impl Calibration {
    pub fn target(&self) -> GateTarget {
        self.target
    }
    pub fn cost(&self) -> f64 {
        self.cost
    }
    fn validate(&self) -> Result<()> {
        if !(0.0..=1.).contains(&self.cost)
            || self.groups.len() > 4
            || self.groups.windows(2).any(|w| w[0].upper > w[1].upper)
            || self.groups.iter().any(|g| {
                g.count < 16
                    || !g.upper.is_finite()
                    || g.upper < 0.
                    || !(0.0..=1.).contains(&g.weight)
                    || !(0.0..=1.).contains(&g.gain)
            })
        {
            return Err(Error::Config("invalid source gain calibration".into()));
        }
        Ok(())
    }
    fn choose(&self, score: f64, route: Route, kind: Interaction) -> Decision {
        let known = self
            .groups
            .iter()
            .find(|g| score <= g.upper)
            .or_else(|| self.groups.last());
        let weight = match route {
            Route::Auto => known
                .filter(|g| g.gain > self.cost)
                .map_or(0., |g| g.weight),
            Route::Always => 1.,
            Route::Main | Route::Linear => 0.,
        };
        let opened = weight > 0.;
        let slots = match kind {
            Interaction::Cra { slots } if opened => slots,
            _ => 0,
        };
        Decision {
            score,
            gain: known.map(|g| g.gain),
            weight,
            slots,
            opened,
        }
    }
    fn fit(mut items: Vec<(f64, [f64; 3])>, cost: f64) -> Result<Self> {
        if items.len() < 64 {
            return Err(Error::Config("need 64 source examples for routing".into()));
        }
        items.sort_by(|a, b| a.0.total_cmp(&b.0));
        let mut groups = Vec::new();
        for i in 0..4 {
            let block = &items[i * items.len() / 4..(i + 1) * items.len() / 4];
            let [mut e, mut xy, mut yy] = [0.; 3];
            for (_, v) in block {
                e += v[0];
                xy += v[1];
                yy += v[2];
            }
            // In each source quartile the bounded least-squares read
            // minimizes ||target - main - weight * correction||^2.
            let weight = if yy > 1e-14 {
                (xy / yy).clamp(0., 1.)
            } else {
                0.
            };
            let gain = if e > 1e-14 {
                (weight * (2. * xy - weight * yy) / e).clamp(0., 1.)
            } else {
                0.
            };
            groups.push(Group {
                upper: block.last().unwrap().0,
                count: block.len(),
                gain,
                weight,
            });
        }
        let c = Self {
            cost,
            groups,
            target: GateTarget::Projection,
        };
        c.validate()?;
        Ok(c)
    }
}

#[derive(Clone)]
pub struct Forecaster {
    projection: Projection,
    temporal: Temporal,
    network: Network,
    calibration: Calibration,
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Snapshot {
    version: u32,
    projection: Projection,
    temporal: Temporal,
    config: NetworkConfig,
    weights: Values,
    calibration: Calibration,
}

/// Both horizons are views of one forecast. Samples have unit stride
/// inside each channel, with row stride 25 even for the short prefix.
pub struct Forecast {
    physical: Vec<f64>,
    standardized: Vec<f64>,
    pub decision: Decision,
}
impl Forecast {
    pub fn physical(&self) -> &[f64] {
        &self.physical
    }
    pub fn standardized(&self) -> &[f64] {
        &self.standardized
    }
    pub fn prefix(&self) -> impl ExactSizeIterator<Item = &[f64]> {
        self.physical.chunks_exact(H).map(|row| &row[..PREFIX])
    }
}
#[derive(Clone)]
pub struct Example {
    pub history: History,
    pub reference: Reference,
}
pub struct WaveTrainer {
    model: Forecaster,
    optimizer: AdamW,
}

struct Main {
    filtered: [f64; CHANNELS * HISTORY],
    tokens: Option<Vec<f64>>,
    y: Vec<f64>,
    score: f64,
}
impl Forecaster {
    pub fn new(
        projection: Projection,
        temporal: Temporal,
        config: NetworkConfig,
        seed: u64,
    ) -> Result<Self> {
        let m = Self {
            projection,
            temporal,
            network: Network::new(config, seed)?,
            calibration: Calibration::default(),
        };
        m.validate()?;
        Ok(m)
    }
    fn validate(&self) -> Result<()> {
        self.projection.validate()?;
        self.temporal.validate()?;
        if self.projection.band() != self.temporal.band() {
            return Err(Error::Config("inconsistent forecast bands".into()));
        }
        if self.temporal.input().eq(&Input::Neural) == self.config().encoder.compact() {
            return Err(Error::Config("temporal prior and encoder mismatch".into()));
        }
        self.calibration.validate()
    }
    pub fn projection(&self) -> &Projection {
        &self.projection
    }
    pub fn temporal(&self) -> &Temporal {
        &self.temporal
    }
    pub fn config(&self) -> NetworkConfig {
        self.network.config
    }
    pub fn calibration(&self) -> &Calibration {
        &self.calibration
    }
    /// Each closed-form temporal map adds 25 × 50 fitted coefficients.
    /// The spatial map, inverse and source moments are separate statistics.
    pub fn neural_parameters(&self) -> usize {
        self.network.weights.iter().map(|(_, t)| t.numel()).sum()
    }
    pub fn trainer(mut self, config: AdamWConfig) -> Result<WaveTrainer> {
        self.calibration = Calibration::default();
        let optimizer = AdamW::new_linked(config, &self.network.weights)?;
        Ok(WaveTrainer {
            model: self,
            optimizer,
        })
    }
    pub fn to_json(&self) -> Result<String> {
        let snap = Snapshot {
            version: self.version(),
            projection: self.projection.clone(),
            temporal: self.temporal.clone(),
            config: self.network.config,
            weights: self.network.export(),
            calibration: self.calibration.clone(),
        };
        serde_json::to_string(&snap).map_err(|e| Error::Value(e.to_string()))
    }
    pub fn from_json(data: &str) -> Result<Self> {
        let s: Snapshot = serde_json::from_str(data).map_err(|e| Error::Value(e.to_string()))?;
        let m = Self {
            projection: s.projection,
            temporal: s.temporal,
            network: Network::restore(s.config, s.weights)?,
            calibration: s.calibration,
        };
        if s.version != m.version() {
            return Err(Error::Config("unknown waveform version".into()));
        }
        m.validate()?;
        Ok(m)
    }
    fn version(&self) -> u32 {
        if !self.config().encoder.compact() {
            5
        } else if self.temporal.response_ridge().is_some() {
            4
        } else if self.temporal.input().spatial() {
            3
        } else if self.config().space.projected() && self.calibration.target.projected() {
            1
        } else {
            2
        }
    }
    // A zero standardized sensor prediction denotes the source mean.
    fn origin(&self) -> Vec<f64> {
        if self.config().space.projected() {
            return vec![0.; Z * H];
        }
        let v = self
            .projection
            .sensor_mean
            .iter()
            .flat_map(|&u| [u; H])
            .collect::<Vec<_>>();
        self.projection.project(&v, H)
    }
    fn main(&self, history: &History) -> Result<Main> {
        self.core(history, false)
    }
    fn core(&self, history: &History, linear_only: bool) -> Result<Main> {
        let filtered = self.projection.band().filter(history)?;
        self.core_from(history, filtered, linear_only, None)
    }
    fn core_from(
        &self,
        history: &History,
        filtered: [f64; CHANNELS * HISTORY],
        linear_only: bool,
        shared: Option<&response::Features>,
    ) -> Result<Main> {
        let (p, y, tokens) = if self.temporal.input() == Input::Neural {
            if linear_only {
                return Err(Error::Config("model has no linear prior".into()));
            }
            let space = self.config().space;
            let x = self.projection.observations(space, &filtered);
            let (pred, keys) = self.network.primary(&x)?;
            let y = if space.projected() {
                pred
            } else {
                let mut y = self.origin();
                for (a, v) in y.iter_mut().zip(self.projection.correction(space, &pred)) {
                    *a += v;
                }
                y
            };
            (self.projection.decode(&y), y, Some(keys))
        } else {
            let input = if self.temporal.input().filtered() {
                &filtered
            } else {
                history.samples()
            };
            let p = if linear_only {
                self.temporal.linear(input)
            } else {
                self.temporal.apply_with(input, shared)
            };
            let y = self.projection.project(&p, H);
            (p, y, None)
        };
        check(&y, Z * H, "main forecast")?;
        // Relative predicted energy. The source table learns, independently
        // in each bin, whether an extra read improves this kind of window.
        let score = 2. * dot(&p, &p) / (dot(&filtered, &filtered) + 1e-12);
        if !score.is_finite() {
            return Err(Error::NonFinite("wave route score".into()));
        }
        Ok(Main {
            filtered,
            y,
            score,
            tokens,
        })
    }
    fn correction(&self, m: &Main) -> Result<Vec<f64>> {
        let space = self.config().space;
        let mut update = if let Some(tokens) = &m.tokens {
            self.network.interaction(tokens.clone())?
        } else {
            let x = self.projection.observations(space, &m.filtered);
            let a = if space.projected() {
                m.y.clone()
            } else {
                vec![0.; space.rows() * H]
            };
            let mut values = self.network.infer(&x, a)?;
            if space.projected() {
                for (u, v) in values.iter_mut().zip(&m.y) {
                    *u -= v;
                }
            }
            values
        };
        if !space.projected() {
            update = self.projection.correction(space, &update);
        }
        check(&update, Z * H, "neural residual")?;
        Ok(update)
    }
    fn output(
        &self,
        mut y: Vec<f64>,
        decision: Decision,
        correction: Option<&[f64]>,
    ) -> Result<Forecast> {
        if decision.opened {
            let dx = correction.ok_or_else(|| Error::Config("missing neural read".into()))?;
            for (u, v) in y.iter_mut().zip(dx) {
                *u += decision.weight * v;
            }
        }
        let physical = self.projection.decode(&y);
        check(&physical, CHANNELS * H, "electrode forecast")?;
        Ok(Forecast {
            physical,
            standardized: y,
            decision,
        })
    }
    fn combine(&self, m: Main, route: Route) -> Result<Forecast> {
        let decision = self
            .calibration
            .choose(m.score, route, self.config().interaction);
        let correction = decision.opened.then(|| self.correction(&m)).transpose()?;
        self.output(m.y, decision, correction.as_deref())
    }
    /// No mutable state, metadata, labels, target statistics or optimizer
    /// are available during prediction.
    pub fn predict(&self, history: &History, route: Route) -> Result<Forecast> {
        self.combine(self.core(history, matches!(route, Route::Linear))?, route)
    }
    /// Offline ablation, in Main, Always, Auto order. Reuse the very
    /// same candidate read, even when the automatic route would skip it.
    /// This path must never be used to time single-route inference.
    pub fn ablate(&self, h: &History) -> Result<[Forecast; 3]> {
        let m = self.main(h)?;
        let dx = self.correction(&m)?;
        let score = m.score;
        let make = |y, r| {
            self.output(
                y,
                self.calibration.choose(score, r, self.config().interaction),
                Some(&dx),
            )
        };
        Ok([
            make(m.y.clone(), Route::Main)?,
            make(m.y.clone(), Route::Always)?,
            make(m.y, Route::Auto)?,
        ])
    }
    fn supervision(&self, r: &Reference) -> Result<Vec<f64>> {
        if self.projection.band() != r.band() {
            return Err(Error::Config("mixed reference bands".into()));
        }
        Ok(self.projection.project(r.samples(), H))
    }
    /// Fit only on reserved source examples, after the last weight update.
    /// A nonzero cost is a minimum relative projection MSE improvement.
    pub fn calibrate(&mut self, source: &[Example], cost: f64) -> Result<()> {
        self.calibrate_for(source, cost, GateTarget::Projection)
    }
    /// Evaluate the same candidate on held-out source examples. Physical
    /// and dual calibration explicitly penalize errors after inversion.
    pub fn calibrate_for(
        &mut self,
        source: &[Example],
        cost: f64,
        criterion: GateTarget,
    ) -> Result<()> {
        let mut data = Vec::with_capacity(source.len());
        for item in source {
            let target = self.supervision(&item.reference)?;
            let m = self.main(&item.history)?;
            let score = m.score;
            let main = m.y.clone();
            let forced = self.combine(m, Route::Always)?;
            let mut s = [0.; 3];
            let mut collect = |t: f64, a: f64, b: f64, w: f64| {
                let (e, d) = (t - a, b - a);
                s[0] += w * e * e;
                s[1] += w * e * d;
                s[2] += w * d * d;
            };
            if criterion != GateTarget::Physical {
                for ((&t, &a), &b) in target.iter().zip(&main).zip(&forced.standardized) {
                    collect(t, a, b, 1.);
                }
            }
            if criterion != GateTarget::Projection {
                let v = self.projection.decode(&main);
                for (i, ((&t, &a), &b)) in item
                    .reference
                    .samples()
                    .iter()
                    .zip(&v)
                    .zip(&forced.physical)
                    .enumerate()
                {
                    let w = if criterion == GateTarget::Physical {
                        1.
                    } else {
                        0.25 * Z as f64
                            / (CHANNELS as f64 * self.projection.sensor_scale[i / H].powi(2))
                    };
                    collect(t, a, b, w);
                }
            }
            check(&s, 3, "calibration moments")?;
            data.push((score, s));
        }
        self.calibration = Calibration::fit(data, cost)?;
        self.calibration.target = criterion;
        Ok(())
    }
}

impl WaveTrainer {
    pub fn model(&self) -> &Forecaster {
        &self.model
    }
    pub fn steps(&self) -> u64 {
        self.optimizer.step_count()
    }
    /// One AdamW step. All four streams, the slot/attention read and the
    /// bounded complex gain are jointly supervised in the two spaces.
    pub fn train(&mut self, batch: &[Example], lr: f64, epoch: f64) -> Result<Loss> {
        if !(1..=512).contains(&batch.len()) || !epoch.is_finite() || epoch < 0. {
            return Err(Error::Config(
                "invalid waveform training batch or epoch".into(),
            ));
        }
        let n = batch.len();
        let space = self.model.config().space;
        let mut x = Vec::with_capacity(n * space.rows() * HISTORY);
        let mut a = Vec::with_capacity(n * Z * H);
        let mut y = Vec::with_capacity(n * Z * H);
        for item in batch {
            y.extend(self.model.supervision(&item.reference)?);
            let filtered = if self.model.temporal.input() == Input::Neural {
                a.extend(self.model.origin());
                self.model.projection.band().filter(&item.history)?
            } else {
                let m = self.model.main(&item.history)?;
                a.extend(m.y);
                m.filtered
            };
            x.extend(self.model.projection.observations(space, &filtered));
        }
        let base = if space.projected() {
            std::mem::take(&mut a)
        } else {
            vec![0.; n * space.rows() * H]
        };
        let g = self.model.network.graph(&x, base)?;
        let mut report = Loss::default();
        let mut gradient = Vec::with_capacity(n * Z * H);
        let scale = 1. / n as f64;
        for (i, (pred, tgt)) in g
            .outputs()
            .chunks_exact(space.rows() * H)
            .zip(y.chunks_exact(Z * H))
            .enumerate()
        {
            let mut reconstructed;
            let pred = if space.projected() {
                pred
            } else {
                reconstructed = self.model.projection.correction(space, pred);
                for (u, v) in reconstructed.iter_mut().zip(&a[i * Z * H..]) {
                    *u += v;
                }
                &reconstructed
            };
            let (loss, dx) = self.model.projection.loss(pred, tgt, epoch)?;
            gradient.extend(
                self.model
                    .projection
                    .pullback(space, dx)
                    .into_iter()
                    .map(|v| v * scale),
            );
            report.mse += loss.mse * scale;
            report.amplitude += loss.amplitude * scale;
            report.structure += loss.structure * scale;
            report.total += loss.total * scale;
        }
        let gradients = g.gradients(gradient)?;
        self.model.network.encoding.take();
        #[cfg(all(feature = "accelerate", target_os = "macos"))]
        self.optimizer
            .step_linked_vectorized(lr, &gradients, &mut self.model.network.weights)?;
        #[cfg(not(all(feature = "accelerate", target_os = "macos")))]
        self.optimizer
            .step_linked(lr, &gradients, &mut self.model.network.weights)?;
        Ok(report)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn calibrated_groups_open_only_for_demonstrated_gains() {
        let examples = (0..64)
            .map(|i| (i as f64, [4., if i < 32 { -2. } else { 1. }, 2.]))
            .collect();
        let c = Calibration::fit(examples, 0.01).unwrap();
        let arm = Interaction::Cra { slots: 4 };
        let a = c.choose(3., Route::Auto, arm);
        let b = c.choose(63., Route::Auto, arm);
        assert_eq!((a.opened, a.slots), (false, 0));
        assert_eq!((b.opened, b.slots, b.weight), (true, 4, 0.5));
        assert_eq!(b.gain, Some(0.125));
        assert_eq!(c.choose(10., Route::Always, arm).weight, 1.);
        assert!(!c.choose(99., Route::Main, arm).opened);
    }

    #[test]
    fn one_step_snapshot_prefix_and_target_isolation() {
        let (s, h, y) = super::super::tests::calibration();
        let mut m = Forecaster::new(
            Projection::fit(&[&s]).unwrap(),
            Temporal::fit(&[&s], Input::Filtered, 1e-6).unwrap(),
            NetworkConfig {
                encoder: Encoder::Compact,
                interaction: Interaction::Cra { slots: 4 },
                width: 8,
                phase: true,
                space: Space::Projection,
            },
            1,
        )
        .unwrap();
        for (candidate, r) in
            m.ablate(&h)
                .unwrap()
                .iter()
                .zip([Route::Main, Route::Always, Route::Auto])
        {
            let actual = m.predict(&h, r).unwrap();
            assert_eq!(actual.decision, candidate.decision);
            assert_eq!(actual.standardized(), candidate.standardized());
            assert_eq!(actual.physical(), candidate.physical());
        }
        let plain = m.predict(&h, Route::Main).unwrap();
        assert_eq!(
            plain.physical(),
            m.predict(&h, Route::Auto).unwrap().physical()
        );
        let before = m.predict(&h, Route::Always).unwrap();
        assert_ne!(plain.physical(), before.physical());
        let mut trainer = m
            .trainer(AdamWConfig::new(0.9, 0.999, 1e-8, 1e-4, 1.).unwrap())
            .unwrap();
        let item = Example {
            history: h.clone(),
            reference: y,
        };
        trainer
            .train(std::slice::from_ref(&item), 1e-3, 20.)
            .unwrap();
        assert_eq!(trainer.steps(), 1);
        let mut wrong = item.clone();
        wrong.reference.band = Band::B2;
        assert!(trainer.train(&[wrong], 1e-3, 20.).is_err());
        assert_eq!(trainer.steps(), 1);
        m = trainer.model().clone();
        m.calibrate(&vec![item; 64], 0.).unwrap();
        let after = m.predict(&h, Route::Always).unwrap();
        assert_ne!(after.physical(), before.physical());
        assert_eq!(
            plain.physical(),
            m.predict(&h, Route::Main).unwrap().physical()
        );
        let json = m.to_json().unwrap();
        let frozen = Forecaster::from_json(&json).unwrap();
        let restored = frozen.predict(&h, Route::Always).unwrap();
        assert_eq!(restored.physical(), after.physical());
        assert_eq!(restored.standardized(), after.standardized());
        for (row, prefix) in after.physical().chunks_exact(H).zip(after.prefix()) {
            assert_eq!(&row[..PREFIX], prefix)
        }
        let wrong = json.replacen("\"version\":1", "\"version\":0", 1);
        assert!(Forecaster::from_json(&wrong).is_err());
        let wrong = json.replacen("\"band\":\"b1\"", "\"band\":\"b2\"", 1);
        assert!(Forecaster::from_json(&wrong).is_err());
    }
}
