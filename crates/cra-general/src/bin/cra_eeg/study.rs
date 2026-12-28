//! One seed, one trained model per band. Development, fitting, gate
//! calibration, validation and scoring roles are explicit and disjoint.
use super::*;
use crate::recording::{ORIGINS, check_unique, write_new};
use cra_general::multimodal::waveform::*;
use cra_general::optim::AdamWConfig;
use cra_general::rng::SplitMix64;
use serde::{Deserialize, Serialize};
use serde_json::json;
use std::{fs, time::Instant};

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Study {
    pub id: String,
    pub sources: Vec<usize>,
    pub calibration: Vec<usize>,
    pub validation: Vec<usize>,
    pub seed: u64,
    pub network: NetworkConfig,
    pub input: Input,
    pub ridge: f64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub response_ridge: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub response_windows: Option<usize>,
    pub cost: f64,
    #[serde(default, skip_serializing_if = "GateTarget::projected")]
    pub gate_target: GateTarget,
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub select_physical: bool,
    pub train_windows: usize,
    pub calibration_windows: usize,
    pub validation_windows: usize,
    pub batch: usize,
    pub epochs: usize,
    pub minimum_epochs: usize,
    pub patience: usize,
    pub warmup: usize,
    pub lr: f64,
    pub min_lr: f64,
    pub spectral: bool,
}
impl Study {
    pub fn validate(&self) -> Any<()> {
        let mut list = Vec::new();
        for (ids, n) in [
            (&self.sources, self.train_windows),
            (&self.calibration, self.calibration_windows),
            (&self.validation, self.validation_windows),
        ] {
            if ids.is_empty() || n == 0 || n > ids.len() * 40 * 6 * 13 {
                return Err("empty or excessive sample budget".into());
            }
            list.extend_from_slice(ids);
        }
        check_unique(&list, 35)?;
        if self.id.is_empty()
            || self.calibration_windows < 64
            || !match (self.response_ridge, self.response_windows) {
                (None, None) => true,
                (Some(r), Some(n)) => {
                    r.is_finite()
                        && r > 0.
                        && self.input == Input::RawSpatial
                        && n >= self.train_windows.max(64)
                        && n <= self.sources.len() * 40 * 6 * 13
                }
                _ => false,
            }
            || !(1..=512).contains(&self.batch)
            || self.train_windows % self.batch != 0
            || !(1..=5000).contains(&self.epochs)
            || !(1..=self.epochs).contains(&self.minimum_epochs)
            || self.patience == 0
            || self.warmup > self.epochs
            || !(0.0..=1.).contains(&self.cost)
            || !(self.lr > 0. && self.min_lr > 0. && self.min_lr <= self.lr && self.lr.is_finite())
            || (self.input == Input::Neural) != (!self.network.encoder.compact())
            || if self.input == Input::Neural {
                self.ridge != 0.
            } else {
                !(self.ridge > 0. && self.ridge.is_finite())
            }
        {
            return Err("invalid waveform study".into());
        }
        Ok(())
    }
    pub fn check_test(&self, ids: &[usize], beta: bool) -> Any<()> {
        self.validate()?;
        check_unique(ids, if beta { 70 } else { 35 })?;
        if !beta
            && self
                .sources
                .iter()
                .chain(&self.validation)
                .chain(&self.calibration)
                .any(|i| ids.contains(i))
        {
            return Err("held-out subject present in training protocol".into());
        }
        Ok(())
    }
    fn rate(&self, step: usize) -> f64 {
        let batches = self.train_windows / self.batch;
        let warm = batches * self.warmup;
        if step < warm {
            return self.lr * (step + 1) as f64 / warm as f64;
        }
        let end = batches * self.epochs;
        let u = (step - warm) as f64 / ((end - warm).saturating_sub(1)).max(1) as f64;
        self.min_lr + 0.5 * (self.lr - self.min_lr) * (1. + (std::f64::consts::PI * u).cos())
    }
}

fn shuffle<T>(x: &mut [T], rng: &mut SplitMix64) {
    for i in (1..x.len()).rev() {
        x.swap(i, (rng.next_u64() % (i + 1) as u64) as usize);
    }
}

type Draw = (usize, usize, usize);
/// Choose complete windows once, then reshuffle exactly this pool per epoch.
/// Each band and arm uses the same trials and origins for a given seed.
fn draw(ids: &[usize], n: usize, seed: u64) -> Vec<Draw> {
    let mut v = vec![];
    for &p in ids {
        for trial in 0..40 * 6 {
            for at in ORIGINS {
                v.push((p, trial, at))
            }
        }
    }
    shuffle(&mut v, &mut SplitMix64::new(seed));
    v.truncate(n);
    v.sort_unstable();
    v
}
fn examples(c: &Catalog, draws: &[Draw], band: Band) -> Any<Vec<Example>> {
    let mut samples = Vec::with_capacity(draws.len());
    for batch in draws.chunk_by(|a, b| a.0 == b.0) {
        let r = c.load(batch[0].0, false)?;
        let trials = r.trials();
        for &(_, t, at) in batch {
            samples.push(Example {
                history: trials[t].history(at)?,
                reference: trials[t].target(band, at)?,
            });
        }
    }
    Ok(samples)
}

pub fn validate(
    model: &Forecaster,
    val: &[Example],
    route: Route,
    physical: bool,
) -> Any<(f64, usize)> {
    let mut mse = 0.;
    let mut opens = 0;
    for item in val {
        let p = model.predict(&item.history, route)?;
        opens += usize::from(p.decision.opened);
        if physical {
            mse += p
                .physical()
                .iter()
                .zip(item.reference.samples())
                .map(|(u, v)| (u - v).powi(2))
                .sum::<f64>();
            continue;
        }
        let y = model.projection().target(&item.reference)?;
        mse += p
            .standardized()
            .iter()
            .zip(&y)
            .map(|(u, v)| (u - v).powi(2))
            .sum::<f64>();
    }
    Ok((
        mse / (val.len() * if physical { CHANNELS } else { COORDINATES } * HORIZON) as f64,
        opens,
    ))
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Header {
    pub version: u32,
    pub spec: Study,
    pub source_sha256: String,
    pub draw_sha256: String,
    pub bands: Vec<String>,
}
pub struct Frozen {
    pub header: Header,
    pub sha256: String,
    pub models: Vec<Forecaster>,
}
impl Frozen {
    pub fn open(folder: &Path) -> Any<Self> {
        let bytes = fs::read(folder.join("index.json"))?;
        let header: Header = serde_json::from_slice(&bytes)?;
        let spec = &header.spec;
        spec.validate()?;
        if header.version != 1 || header.bands.len() != 5 {
            return Err("invalid frozen waveform model".into());
        }
        let mut models = vec![];
        for band in Band::ALL {
            let bytes = fs::read(folder.join(format!("{}.json", band as usize + 1)))?;
            if digest(&bytes) != header.bands[band as usize] {
                return Err("frozen model checksum mismatch".into());
            }
            let m = Forecaster::from_json(std::str::from_utf8(&bytes)?)?;
            if m.projection().band() != band
                || m.config() != spec.network
                || m.temporal().input() != spec.input
                || m.temporal().ridge() != spec.ridge
                || m.temporal().response_ridge() != spec.response_ridge
                || m.calibration().cost() != spec.cost
                || m.calibration().target() != spec.gate_target
            {
                return Err("band configuration mismatch".into());
            }
            models.push(m);
        }
        Ok(Self {
            header,
            sha256: digest(&bytes),
            models,
        })
    }
}

pub fn train(dir: &Path, config: &Path, folder: &Path) -> Any<()> {
    let spec: Study = serde_json::from_slice(&fs::read(config)?)?;
    spec.validate()?;
    let now = Instant::now();
    let c = Catalog::new(dir)?;
    let src = c.sources(&spec.sources, spec.input.spatial())?;
    let draws = [
        draw(&spec.sources, spec.train_windows, spec.seed ^ 0x31),
        draw(
            &spec.calibration,
            spec.calibration_windows,
            spec.seed ^ 0x53,
        ),
        draw(&spec.validation, spec.validation_windows, spec.seed ^ 0x87),
    ];
    let response = spec
        .response_windows
        .map(|n| draw(&spec.sources, n, spec.seed ^ 0x31));
    let hash = if let Some(ref extra) = response {
        digest(&serde_json::to_vec(&(&draws, extra))?)
    } else {
        digest(&serde_json::to_vec(&draws)?)
    };
    fs::create_dir(folder)?;
    println!(
        "{}",
        json!({"spec":spec,"draw_sha256":hash,"source_sha256":src.hash,
        "windows_for_moments_per_band":spec.sources.len()*40*6*13,
        "accelerate":cfg!(all(feature="accelerate",target_os="macos"))})
    );
    let mut bands = vec![];
    for band in Band::ALL {
        let before = Instant::now();
        let parts = src.for_band(band);
        let p = Projection::fit(&parts)?;
        let response_start = Instant::now();
        let a = if let (Some(r), Some(extra)) = (spec.response_ridge, &response) {
            Temporal::fit_response(&parts, spec.ridge, &examples(&c, extra, band)?, r)?
        } else {
            Temporal::fit(&parts, spec.input, spec.ridge)?
        };
        let temporal_seconds = response_start.elapsed().as_secs_f64();
        let m = Forecaster::new(p, a, spec.network, spec.seed)?;
        let mut trainer = m.trainer(AdamWConfig::new(0.9, 0.999, 1e-8, 1e-4, 1.)?)?;
        let mut samples = examples(&c, &draws[0], band)?;
        let val = examples(&c, &draws[2], band)?;
        let mut shuf = SplitMix64::new(spec.seed ^ 0x2e1);
        let main = validate(trainer.model(), &val, Route::Main, spec.select_physical)?.0;
        let mut best = f64::INFINITY;
        let mut best_epoch = 0;
        let mut best_model = None;
        let mut train_s = 0.;
        for epoch in 1..=spec.epochs {
            let tick = Instant::now();
            shuffle(&mut samples, &mut shuf);
            let (mut mse, mut total) = (0., 0.);
            for batch in samples.chunks_exact(spec.batch) {
                let step = trainer.steps() as usize;
                let e = if spec.spectral {
                    step as f64 * spec.batch as f64 / spec.train_windows as f64
                } else {
                    0.
                };
                let report = trainer.train(batch, spec.rate(step), e)?;
                mse += report.mse;
                total += report.total;
            }
            train_s += tick.elapsed().as_secs_f64();
            let valid = validate(trainer.model(), &val, Route::Always, spec.select_physical)?.0;
            let n = (samples.len() / spec.batch) as f64;
            println!(
                "{}",
                json!({"band":band,"epoch":epoch,"step":trainer.steps(),"train_seconds":train_s,
                "loss":total/n,"dual_mse":mse/n,"validation_mse":valid,"main_mse":main})
            );
            if valid < 0.999 * best {
                best = valid;
                best_epoch = epoch;
                best_model = Some(trainer.model().clone());
            }
            if epoch >= spec.minimum_epochs && epoch - best_epoch >= spec.patience {
                break;
            }
        }
        let mut model = best_model.ok_or("no finite checkpoint")?;
        let held = examples(&c, &draws[1], band)?;
        model.calibrate_for(&held, spec.cost, spec.gate_target)?;
        let (routed, opens) = validate(&model, &val, Route::Auto, spec.select_physical)?;
        let bytes = model.to_json()?;
        let restored = Forecaster::from_json(&bytes)?;
        for route in [Route::Always, Route::Auto, Route::Main] {
            let h = &held[0].history;
            if model.predict(h, route)?.physical() != restored.predict(h, route)?.physical() {
                return Err("reloaded forecast changed".into());
            }
        }
        write_new(
            &folder.join(format!("{}.json", band as usize + 1)),
            bytes.as_bytes(),
        )?;
        let sha = digest(bytes.as_bytes());
        println!(
            "{}",
            json!({"band":band,"neural_parameters":model.neural_parameters(),"linear_parameters":model.temporal().parameters(),
            "response_parameters":model.temporal().response_parameters(),"temporal_seconds":temporal_seconds,
            "best_epoch":best_epoch,"main_mse":main,"always_mse":best,"auto_mse":routed,
            "auto_opens":opens,"router":model.calibration(),"train_seconds":train_s,
            "elapsed_seconds":before.elapsed().as_secs_f64(),"checkpoint_sha256":sha})
        );
        bands.push(sha);
    }
    let index = Header {
        version: 1,
        spec,
        source_sha256: src.hash,
        draw_sha256: hash,
        bands,
    };
    write_new(&folder.join("index.json"), &serde_json::to_vec(&index)?)?;
    let frozen = Frozen::open(folder)?;
    println!(
        "{}",
        json!({"bundle_sha256":frozen.sha256,"seconds":now.elapsed().as_secs_f64()})
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn draw_is_paired_across_modes_and_no_window_is_duplicated() {
        let rows = draw(&[1, 3], 512, 7);
        assert_eq!(rows, draw(&[1, 3], 512, 7));
        assert_ne!(rows, draw(&[1, 3], 512, 8));
        assert!(rows.windows(2).all(|w| w[0] < w[1]));
    }
}

/// Matched replay: only recompute the four source calibration groups.
/// The original sealed checkpoint and all optimizer weights stay untouched.
pub fn calibrate(root: &Path, old: &Path, dst: &Path, criterion: &str, cost: f64) -> Any<()> {
    let criterion = match criterion {
        "projection" => GateTarget::Projection,
        "dual" => GateTarget::Dual,
        "physical" => GateTarget::Physical,
        _ => return Err("invalid gate objective".into()),
    };
    let mut frozen = Frozen::open(old)?;
    let spec = &mut frozen.header.spec;
    spec.cost = cost;
    spec.gate_target = criterion;
    spec.validate()?;
    let c = Catalog::new(root)?;
    if c.sources(&spec.sources, spec.input.spatial())?.hash != frozen.header.source_sha256 {
        return Err("source mismatch".into());
    }
    let selected = draw(
        &spec.calibration,
        spec.calibration_windows,
        spec.seed ^ 0x53,
    );
    fs::create_dir(dst)?;
    println!(
        "{}",
        json!({"mode":"calibrate","parent_sha256":frozen.sha256,"spec":spec})
    );
    for model in &mut frozen.models {
        let b = model.projection().band();
        let held = examples(&c, &selected, b)?;
        let main = model.predict(&held[0].history, Route::Main)?;
        let always = model.predict(&held[0].history, Route::Always)?;
        model.calibrate_for(&held, cost, criterion)?;
        if model.predict(&held[0].history, Route::Main)?.physical() != main.physical()
            || model.predict(&held[0].history, Route::Always)?.physical() != always.physical()
        {
            return Err("recalibration altered underlying model".into());
        }
        let raw = model.to_json()?;
        write_new(
            &dst.join(format!("{}.json", b as usize + 1)),
            raw.as_bytes(),
        )?;
        let sha = digest(raw.as_bytes());
        println!(
            "{}",
            json!({"band":b,"router":model.calibration(),"checkpoint_sha256":sha})
        );
        frozen.header.bands[b as usize] = sha;
    }
    write_new(
        &dst.join("index.json"),
        &serde_json::to_vec(&frozen.header)?,
    )?;
    println!("{}", json!({"bundle_sha256":Frozen::open(dst)?.sha256}));
    Ok(())
}
