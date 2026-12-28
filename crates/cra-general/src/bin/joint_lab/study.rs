use super::{
    Any,
    data::{Data, Kind, PATCH, Split, World},
};
use cra_general::{
    multimodal::{
        Activation, Batch, Config, Decoder, InverseMode, InverseRead, Mixer, PairLoss, Policy,
        Trainer, Utility, WriteRule,
    },
    optim::AdamWConfig,
    rng::SplitMix64,
};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use std::{
    collections::{BTreeMap, BTreeSet},
    fs,
    io::Write,
    path::Path,
    time::Instant,
};

#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Prune {
    after: usize,
    keep: usize,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct Arm {
    pub name: String,
    pub mixer: Mixer,
    pub activation: Activation,
    pub tied_embeddings: bool,
    pub random_pool: bool,
    pub width: usize,
    pub ff: usize,
    pub layers: usize,
    pub context: usize,
    pub lr: f64,
    pub warmup: usize,
    pub end_ratio: f64,
    pub wd: f64,
    pub beta2: f64,
    pub clip: f64,
    pub probe_every: usize,
    pub probe_backoff: usize,
    pub probe_min_accuracy: f64,
    pub dense_probe_every: Option<usize>,
    pub coverage_guard: bool,
    pub context_router: bool,
    pub compact: bool,
    pub concept_query: bool,
    /// Enable the concept view only in forward evaluation and export.
    pub concept_after_training: bool,
    pub query_blend: f64,
    pub text_evidence: bool,
    pub evidence_router: bool,
    pub recomposition: usize,
    pub group_spans: bool,
    pub role_writes: bool,
    pub adaptive_reads: bool,
    pub flexible_spans: bool,
    pub role_prior: bool,
    pub supported_routes: bool,
    pub role_renaming: bool,
    pub anonymous_chains: bool,
    pub continuation: bool,
    /// On reliable recurrent roles, retain one dual-exit comparison per
    /// block and take candidate-only steps in between. One disables this.
    pub compare_every: usize,
    pub suffix_window: usize,
    pub suffix_concentration: bool,
    pub suffix_counts: bool,
    pub salient_groups: usize,
    pub ordered_writes: bool,
    pub inverse_mode: Option<InverseMode>,
    pub filter_lags: Vec<usize>,
    pub prune: Option<Prune>,
    pub reads: usize,
    pub write_rule: WriteRule,
    pub utility: Utility,
    pub route_cost: Option<f64>,
    pub agreement: f64,
    pub contrast: f64,
    pub position_scale: f64,
    pub residual_scale: f64,
}
impl Default for Arm {
    fn default() -> Self {
        Self {
            name: String::new(),
            mixer: Mixer::Slots(4),
            activation: Activation::Gelu,
            tied_embeddings: false,
            random_pool: false,
            width: 24,
            ff: 48,
            layers: 2,
            context: 128,
            lr: 0.003,
            warmup: 0,
            end_ratio: 1.,
            wd: 0.01,
            beta2: 0.98,
            clip: 1.,
            probe_every: 1,
            probe_backoff: 1,
            probe_min_accuracy: 0.,
            dense_probe_every: None,
            coverage_guard: false,
            context_router: false,
            compact: false,
            concept_query: false,
            concept_after_training: false,
            query_blend: 0.,
            text_evidence: false,
            evidence_router: false,
            recomposition: 1,
            group_spans: false,
            role_writes: false,
            adaptive_reads: false,
            flexible_spans: false,
            role_prior: false,
            supported_routes: false,
            role_renaming: false,
            anonymous_chains: false,
            continuation: false,
            compare_every: 1,
            suffix_window: 0,
            suffix_concentration: false,
            suffix_counts: false,
            salient_groups: 0,
            ordered_writes: false,
            inverse_mode: None,
            filter_lags: vec![],
            prune: None,
            reads: 1,
            write_rule: WriteRule::Gated,
            utility: Utility::Accuracy,
            route_cost: None,
            agreement: 0.,
            contrast: 0.,
            position_scale: 1.,
            residual_scale: 1.,
        }
    }
}
impl Arm {
    fn probe(&self, kind: Kind, batch: usize, input: &Batch) -> Option<Utility> {
        self.mixer.workspace()?;
        if self.coverage_guard
            && self
                .config()
                .local_radius()
                .is_some_and(|r| input.positions.iter().all(|&p| p <= r))
        {
            return None;
        }
        let period = if kind.raster()
            || (input.patches.is_none() && input.positions.len() == input.text.len() / input.size)
        {
            self.dense_probe_every.unwrap_or(self.probe_every)
        } else {
            self.probe_every
        };
        // Exactly one counterfactual per block of this task. Randomize
        // the offset so an epoch or periodic curriculum cannot alias it.
        let block = batch / period;
        let mut rng = SplitMix64::new(0xadda ^ (kind as u64) << 40 ^ block as u64);
        (batch % period == rng.next_u64() as usize % period).then_some(self.utility)
    }
    fn config(&self) -> Config {
        Config {
            mixer: self.mixer,
            width: self.width,
            ff: self.ff,
            layers: self.layers,
            context: self.context,
            patch_width: PATCH,
        }
    }
    fn lr(&self, step: usize, total: usize) -> f64 {
        if step < self.warmup {
            return self.lr * (step + 1) as f64 / self.warmup as f64;
        }
        let t = (step - self.warmup) as f64 / (total - self.warmup - 1).max(1) as f64;
        self.lr
            * (self.end_ratio
                + (1. - self.end_ratio) * 0.5 * (1. + (t * std::f64::consts::PI).cos()))
    }
}

#[derive(Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct Study {
    id: String,
    split: Split,
    seeds: Vec<u64>,
    arms: Vec<Arm>,
    world: World,
    cycles: usize,
    /// Replay a prefix of a longer schedule without changing the
    /// learning rate at any included step.
    #[serde(default)]
    schedule_cycles: Option<usize>,
    #[serde(default)]
    checkpoints: Vec<usize>,
    #[serde(default)]
    audit_routes: bool,
}

fn valid_id(s: &str) -> bool {
    !s.is_empty()
        && s.len() <= 80
        && s.bytes()
            .all(|b| b.is_ascii_alphanumeric() || b == b'-' || b == b'_')
}
impl Study {
    fn validate(&self) -> Any<()> {
        self.world.validate()?;
        let n = self
            .schedule_cycles
            .unwrap_or(self.cycles)
            .checked_mul(self.world.tasks.len())
            .ok_or("too many updates")?;
        if !valid_id(&self.id)
            || self.arms.is_empty()
            || self.seeds.is_empty()
            || self.cycles == 0
            || self
                .schedule_cycles
                .is_some_and(|total| total < self.cycles)
            || self.checkpoints.iter().collect::<BTreeSet<_>>().len() != self.checkpoints.len()
            || self.checkpoints.iter().any(|&i| i == 0 || i > self.cycles)
            || self.seeds.iter().collect::<BTreeSet<_>>().len() != self.seeds.len()
        {
            return Err("invalid experiment identifier, seed list, or cycles".into());
        }
        let mut ids = BTreeSet::new();
        for a in &self.arms {
            if !valid_id(&a.name)
                || !ids.insert(&a.name)
                || self.world.max_len() > a.context
                || !(a.end_ratio > 0. && a.end_ratio <= 1.)
                || a.warmup >= n
                || a.lr <= 0.
                || a.position_scale < 0.
                || a.residual_scale <= 0.
                || !a.contrast.is_finite()
                || a.contrast < 0.
                || !a.agreement.is_finite()
                || a.agreement < 0.
                || (a.agreement > 0. && self.world.pair_view == super::data::PairView::Independent)
                || !(1..=128).contains(&a.reads)
                || ((a.reads > 1 || a.write_rule != WriteRule::Gated)
                    && a.mixer.workspace().is_none())
                || a.probe_every == 0
                || !(1..=1024).contains(&a.probe_backoff)
                || !(0.0..=1.0).contains(&a.probe_min_accuracy)
                || (a.probe_min_accuracy > 0. && a.probe_backoff == 1)
                || (a.probe_backoff > 1 && a.mixer.workspace().is_none())
                || a.dense_probe_every == Some(0)
                || (a.random_pool && self.world.patch_samples == 0)
                || ((a.compact || a.concept_query) && a.write_rule != WriteRule::Linked)
                || (a.concept_after_training && !a.concept_query)
                || !(0.0..=1.0).contains(&a.query_blend)
                || ((a.query_blend > 0. || a.text_evidence) && a.write_rule != WriteRule::Linked)
                || (a.context_router && a.mixer.workspace().is_none())
                || ((a.group_spans || a.role_writes) && a.recomposition <= 1)
                || ((a.suffix_counts || a.suffix_concentration) && a.suffix_window == 0)
                || (a.suffix_window != 0 && !(3..=a.context.min(4096)).contains(&a.suffix_window))
                || !(1..=128).contains(&a.compare_every)
                || (a.compare_every > 1 && (!a.role_prior || a.route_cost.is_none()))
                || (a.role_prior && !a.flexible_spans)
                || ((a.supported_routes || a.role_renaming) && !a.role_prior)
                || (a.anonymous_chains && !a.role_renaming)
                || (a.flexible_spans && !(a.group_spans && a.role_writes))
                || (a.adaptive_reads && (a.recomposition <= 1 || a.reads < 2))
                || !(1..=8).contains(&a.recomposition)
                || (a.recomposition > 1 && (!a.evidence_router || a.query_blend != 1.))
                || (a.evidence_router && (!a.text_evidence || a.context_router))
                || (a.dense_probe_every.is_some() && a.mixer.workspace().is_none())
                || (a.coverage_guard
                    && (a.mixer.workspace().is_none() || a.config().local_radius().is_none()))
                || a.route_cost.is_some_and(|v| v < 0. || !v.is_finite())
                || (a.mixer.workspace().is_none() && (a.route_cost.is_some() || a.probe_every != 1))
            {
                return Err(format!("invalid arm, context or lr schedule: {}", a.name).into());
            }
            a.config().validate()?;
            a.config().validate_filter_lags(&a.filter_lags)?;
            if let Some(p) = a.prune {
                if p.after == 0 || p.after >= self.cycles {
                    return Err("filter selection must precede the last cycle".into());
                }
                a.config().resized_filter(p.keep)?;
            }
            let slow = match a.mixer {
                Mixer::Dual { groups, .. }
                | Mixer::Carry { groups, .. }
                | Mixer::Filtered { groups, .. }
                | Mixer::Selective { groups, .. }
                | Mixer::Bilinear { groups, .. } => groups,
                _ => 0,
            };
            if a.salient_groups > slow || (a.ordered_writes && a.salient_groups == 0) {
                return Err("invalid slow group count".into());
            }
            AdamWConfig::new(0.9, a.beta2, 1e-8, a.wd, a.clip)?;
        }
        Ok(())
    }
}

struct Cursor {
    ids: Vec<usize>,
    i: usize,
    sampler: SplitMix64,
    augment: SplitMix64,
    seen: BTreeSet<usize>,
    examples: usize,
    targets: usize,
    rows: usize,
    encode_s: f64,
}
impl Cursor {
    fn new(k: Kind) -> Self {
        Self {
            ids: vec![],
            i: 0,
            sampler: SplitMix64::new(492 + k as u64),
            augment: SplitMix64::new(112 + k as u64),
            seen: BTreeSet::new(),
            examples: 0,
            targets: 0,
            rows: 0,
            encode_s: 0.,
        }
    }
    fn next(&mut self, k: Kind, d: &Data) -> Any<(Batch, Vec<u8>)> {
        let now = Instant::now();
        let n = d.world.batch_size(k);
        let mut ids = Vec::with_capacity(n);
        while ids.len() < n {
            if self.i == self.ids.len() {
                self.ids = d.pool(k, None, &mut self.sampler);
                self.i = 0;
            }
            let taken = (n - ids.len()).min(self.ids.len() - self.i);
            if taken == 0 {
                return Err("empty training pool".into());
            }
            ids.extend_from_slice(&self.ids[self.i..self.i + taken]);
            self.i += taken;
        }
        self.seen.extend(&ids);
        let (batch, y) = d.batch(k, &ids, None, &mut self.augment)?;
        self.examples += n;
        self.targets += y.len();
        self.rows += batch.text.len()
            + batch
                .patches
                .as_ref()
                .map_or(0, |p| p.shape()[0] * p.shape()[1]);
        self.encode_s += now.elapsed().as_secs_f64();
        Ok((batch, y))
    }
}

fn winner(row: &[f64]) -> u8 {
    (0..256).max_by(|&a, &b| row[a].total_cmp(&row[b])).unwrap() as u8
}

/// The explicit baseline is told the dictionary boundaries. It may
/// run one fresh model call per image query or complete 20-byte table.
/// Direct inference never calls this helper.
fn stages<'a>(
    patches: &'a [f64],
    evidence: &'a [u8],
) -> (impl Iterator<Item = (&'a [f64], &'a [u8])>, &'a [u8]) {
    const TABLE: usize = crate::binding::LEN - 1;
    let (prior, last) = evidence.split_at(evidence.len() - TABLE);
    let visual = (!patches.is_empty()).then_some((patches, &[][..]));
    (
        visual
            .into_iter()
            .chain(prior.chunks_exact(TABLE).map(|row| (&[][..], row))),
        last,
    )
}
#[path = "evaluation.rs"]
mod evaluation;
use evaluation::{eval_threads, evaluate};

fn opposing_questions(k: Kind, targets: &[u8]) -> Vec<(usize, usize)> {
    if !k.paired() {
        return vec![];
    }
    let width = k.outputs();
    targets
        .chunks_exact(2 * width)
        .enumerate()
        .filter_map(|(i, answers)| {
            let (left, right) = answers.split_at(width);
            let j = left.iter().zip(right).position(|(a, b)| a != b)?;
            let a = i * 2 * width + j;
            Some((a, a + width))
        })
        .collect()
}

fn data_budget(data: &Data, cursors: &BTreeMap<Kind, Cursor>) -> Value {
    let mut fashion = BTreeSet::new();
    let mut weather = BTreeSet::new();
    let mut text = json!({});
    let mut targets = 0;
    let mut rows = 0;
    for (&kind, cursor) in cursors {
        match kind.source() {
            Kind::Fashion
            | Kind::Pair
            | Kind::Bind
            | Kind::PairBind
            | Kind::Draw
            | Kind::Locate => fashion.extend(cursor.seen.iter().copied()),
            Kind::Weather | Kind::WeatherBind | Kind::Sky => {
                weather.extend(cursor.seen.iter().copied())
            }
            Kind::Lookup
            | Kind::Compose
            | Kind::Code
            | Kind::Legend
            | Kind::CodeChain
            | Kind::Spell => {}
            _ => {
                text[kind.name()] = json!({"distinct_target_offsets":data.world.text_span*cursor.seen.len(),
                "source_bytes":data.unique_bytes(kind,&cursor.seen)})
            }
        }
        targets += cursor.targets;
        rows += cursor.rows;
    }
    json!({"fashion_images":fashion.len(),"weather_images":weather.len(),"text":text,
           "target_exposures":targets,"input_rows":rows})
}

// A training-only decision made before seeing the labels of this batch.
// Share history by (input length, supervised positions) across tasks. After
// the initial 96 trials, explore once per block when the recent average
// improvement is small. A useful probe can restore full frequency.
#[derive(Default)]
struct ProbeHistory {
    visits: usize,
    offers: usize,
    observed: usize,
    mean: f64,
    accuracy: f64,
}
impl ProbeHistory {
    fn sample(&mut self, period: usize, min_accuracy: f64) -> bool {
        let i = self.visits;
        self.visits += 1;
        if period == 1 || self.observed < 96 || self.mean > 0.02 || self.accuracy < min_accuracy {
            return true;
        }
        let mut rng = SplitMix64::new(0x701ae ^ (i / period) as u64);
        i % period == rng.next_u64() as usize % period
    }
    fn compare(&mut self, period: usize) -> bool {
        let i = self.offers;
        self.offers += 1;
        let mut rng = SplitMix64::new(0x103ae ^ (i / period) as u64);
        i % period == rng.next_u64() as usize % period
    }
    fn record(&mut self, gain: f64, accuracy: f64) {
        self.observed += 1;
        self.accuracy += (accuracy - self.accuracy) / self.observed.min(24) as f64;
        self.mean += (gain - self.mean) / self.observed.min(24) as f64;
    }
}

struct Instance {
    trainer: Trainer,
    pruning: Option<Value>,
    losses: BTreeMap<Kind, f64>,
    times: BTreeMap<Kind, f64>,
    probes: BTreeMap<Kind, usize>,
    probe_rows: BTreeMap<Kind, usize>,
    role_rows: BTreeMap<Kind, [usize; 2]>,
    hops: BTreeMap<Kind, usize>,
    direct: BTreeMap<Kind, [usize; 3]>,
    history: BTreeMap<(usize, usize), ProbeHistory>,
}

fn train(study: &Study, data: &Data, seed: u64, ordinal: usize, save: Option<&Path>) -> Any<()> {
    let arms = &study.arms;
    let mut models = Vec::new();
    for arm in arms {
        let mut model =
            Decoder::initialized(arm.config(), seed, arm.position_scale, arm.residual_scale)?
                .with_activation(arm.activation)
                .with_salient_groups(arm.salient_groups)?
                .with_ordered_writes(arm.ordered_writes)?
                .with_inverse_read(arm.inverse_mode)
                .with_filter_lags(arm.filter_lags.clone())?
                .with_reconstruction_reads(arm.reads)?
                .with_write_rule(arm.write_rule)?
                .with_query_blend(arm.query_blend)?
                .with_text_evidence(arm.text_evidence)?
                .with_coverage_guard(arm.coverage_guard)?
                .with_context_router(arm.context_router)?
                .with_evidence_router(arm.evidence_router)?
                .with_recomposition(arm.recomposition)?
                .with_span_grouping(arm.group_spans)?
                .with_role_writes(arm.role_writes)?
                .with_adaptive_reads(arm.adaptive_reads)?
                .with_flexible_spans(arm.flexible_spans)?
                .with_role_prior(arm.role_prior)?
                .with_supported_routes(arm.supported_routes)?
                .with_role_renaming(arm.role_renaming)?
                .with_anonymous_chains(arm.anonymous_chains)?
                .with_continuation(arm.continuation)
                .with_suffix_window(arm.suffix_window)?
                .with_suffix_concentration(arm.suffix_concentration)?
                .with_suffix_counts(arm.suffix_counts)?
                .with_concept_query(arm.concept_query && !arm.concept_after_training)?;
        if data.world.patch_samples > 0 {
            model =
                model.with_patch_pool(data.world.patch_samples, arm.random_pool.then_some(seed))?;
        }
        if arm.compact {
            model = model.compact_readout()?;
        }
        if arm.tied_embeddings {
            model = model.tie_embeddings();
        }
        if let Some(cost) = arm.route_cost {
            model = model.with_route_cost(cost)?;
        }
        let trainer = model.trainer(AdamWConfig::new(0.9, arm.beta2, 1e-8, arm.wd, arm.clip)?)?;
        models.push(Instance {
            trainer,
            pruning: None,
            losses: BTreeMap::new(),
            times: BTreeMap::new(),
            probes: BTreeMap::new(),
            probe_rows: BTreeMap::new(),
            role_rows: BTreeMap::new(),
            hops: BTreeMap::new(),
            direct: BTreeMap::new(),
            history: BTreeMap::new(),
        });
    }
    let mut cursors = BTreeMap::new();
    let mut step = 0;
    let total = study.schedule_cycles.unwrap_or(study.cycles) * data.world.tasks.len();
    let mut digest = Sha256::new();
    for cycle in 1..=study.cycles {
        for (idx, &k) in data.world.tasks.iter().enumerate() {
            let (b, targets) = cursors
                .entry(k)
                .or_insert_with(|| Cursor::new(k))
                .next(k, data)?;
            digest.update([k as u8]);
            digest.update(&b.text);
            if let Some(x) = &b.patches {
                for v in x.data() {
                    digest.update(v.to_le_bytes());
                }
            }
            digest.update(&targets);
            let links = data.world.pair_view.links(k, b.size);
            let different = opposing_questions(k, &targets);
            for j in 0..models.len() {
                let a = (j + ordinal + cycle + idx) % models.len();
                let model = &mut models[a];
                let now = Instant::now();
                let lr = arms[a].lr(step, total);
                let t = b.text.len() / b.size + b.patches.as_ref().map_or(0, |x| x.shape()[1]);
                let shape = (t, b.positions.len());
                let probe = arms[a]
                    .probe(k, cursors[&k].examples / b.size - 1, &b)
                    .filter(|_| {
                        t == b.positions.len()
                            || arms[a].probe_backoff == 1
                            || model
                                .history
                                .entry(shape)
                                .or_default()
                                .sample(arms[a].probe_backoff, arms[a].probe_min_accuracy)
                    });
                let selected = model.trainer.decoder().selected_links(&b);
                let depth = model.trainer.decoder().probe_depth(&b);
                let objective = PairLoss {
                    same: &links,
                    different: &different,
                    agreement: arms[a].agreement,
                    contrast: arms[a].contrast,
                };
                let direct = if arms[a].compare_every > 1
                    && selected.is_some()
                    && probe.is_some()
                    && !model
                        .history
                        .entry(shape)
                        .or_default()
                        .compare(arms[a].compare_every)
                {
                    model
                        .trainer
                        .try_train_reconstruction(&b, &targets, lr, objective)?
                } else {
                    None
                };
                let loss = if let Some(update) = direct {
                    let v = model.direct.entry(k).or_default();
                    v[0] += b.size;
                    v[1] += update.links;
                    v[2] += update.reads;
                    update.loss
                } else {
                    model
                        .trainer
                        .train_paired(&b, &targets, lr, probe, objective)?
                };
                if let Some(stats) = model.trainer.last_probe() {
                    if let Some(n) = selected {
                        let counts = model.role_rows.entry(k).or_default();
                        counts[0] += b.size;
                        counts[1] += b.size * n;
                    }
                    *model.hops.entry(k).or_default() += depth * targets.len();
                    *model.probes.entry(k).or_default() += targets.len();
                    *model.probe_rows.entry(k).or_default() += b.size * t;
                    if t != b.positions.len() && arms[a].probe_backoff > 1 {
                        model
                            .history
                            .entry(shape)
                            .or_default()
                            .record(stats.mean_gain, stats.primary_accuracy);
                    }
                }
                *model.times.entry(k).or_default() += now.elapsed().as_secs_f64();
                *model.losses.entry(k).or_default() += loss;
            }
            step += 1;
        }
        for (a, model) in arms.iter().zip(&mut models) {
            if let Some(p) = a.prune.filter(|p| p.after == cycle) {
                let started = Instant::now();
                let importance = model.trainer.prune_filter(p.keep)?;
                let seconds = started.elapsed().as_secs_f64();
                // The selection is part of training, charged once. The
                // extra record separates its timing from the task total.
                *model
                    .times
                    .entry(*data.world.tasks.last().unwrap())
                    .or_default() += seconds;
                model.pruning = Some(json!({"seconds":seconds,"importance":importance,
                    "retained":model.trainer.decoder().filter_lags(),"after":cycle,
                    "direct":model.direct,"probes":model.probes}));
            }
        }
        if cycle == study.cycles || study.checkpoints.contains(&cycle) {
            let budget = data_budget(data, &cursors);
            let mut exposure = json!({});
            for (k, cursor) in &cursors {
                exposure[k.name()] = json!({"unique_examples_or_windows":cursor.seen.len(),"targets":cursor.targets,"examples":cursor.examples,"input_rows":cursor.rows,"encode_s":cursor.encode_s});
            }
            for j in 0..models.len() {
                let a = (j + ordinal + cycle) % models.len();
                let instance = &models[a];
                let training_model = instance.trainer.decoder();
                let frozen;
                let model = if arms[a].concept_after_training {
                    frozen = training_model.clone().with_concept_query(true)?;
                    &frozen
                } else {
                    training_model
                };
                let eval = evaluate(model, data, study.audit_routes && cycle == study.cycles)?;
                let mut record = json!({"study":study.id,"arm":arms[a].name,"seed":seed,"step":step,"cycle":cycle,"params":model.parameters(),
                    "exposure":exposure,"data_budget":budget,"probe_targets":instance.probes,"probe_rows":instance.probe_rows,"train_s":instance.times,"loss_sum":instance.losses,
                    "training_sha256":format!("{:x}",digest.clone().finalize()),"eval":eval});
                if let Some(info) = &instance.pruning {
                    record["pruning"] = info.clone();
                }
                if model.inverse_mode().is_some() {
                    record["inverse_json_bytes"] = json!(model.inverse_profile_json_bytes());
                    let (size, products) = model.inverse_readout_size();
                    if size > 0 {
                        record["inverse_params"] = json!(size);
                        record["inverse_products"] = json!(products);
                    }
                }
                if model.continuation_enabled() {
                    record["continuation_starts"] = json!(model.continuation_starts());
                    record["continuation_json_bytes"] = json!(model.continuation_profile_bytes());
                }
                if model.suffix_window() > 0 {
                    record["suffix_json_bytes"] = json!(model.suffix_profile_bytes());
                }
                if arms[a].compare_every > 1 {
                    record["direct_rows"] = json!(instance.direct);
                }
                if model.adaptive_reads() {
                    record["probe_hops"] = json!(instance.hops);
                }
                if model.role_writes() {
                    record["role_rows"] = json!(instance.role_rows);
                }
                if model.recomposition() > 1 {
                    record["profile_json_bytes"] = json!(model.profile_bytes());
                }
                if let Some(dir) = save.filter(|_| cycle == study.cycles) {
                    let stem = format!("{}-{}-{seed}", study.id, arms[a].name);
                    let snap = model.to_json()?;
                    let restored = Decoder::from_json(&snap)?;
                    let k = data.world.tasks[0];
                    let mut rng = SplitMix64::new(10001);
                    let ids = data.pool(k, Some(false), &mut rng);
                    let group = if k.four() { 4 } else { 2 };
                    let (b, _) =
                        data.batch(k, &ids[..ids.len().min(group)], Some(false), &mut rng)?;
                    if model.logits(&b)? != restored.logits(&b)? {
                        return Err("checkpoint replay mismatch".into());
                    }
                    fs::File::create_new(dir.join(format!("{stem}.json")))?
                        .write_all(snap.as_bytes())?;
                    record["checkpoint_sha256"] =
                        json!(format!("{:x}", Sha256::digest(snap.as_bytes())));
                }
                println!("{record}");
            }
        }
    }
    Ok(())
}

fn load_studies(spec: &Path) -> Any<Vec<Study>> {
    let studies: Vec<Study> = serde_json::from_slice(&fs::read(spec)?)?;
    if studies.is_empty() {
        return Err("no studies".into());
    }
    let mut ids = BTreeSet::new();
    for s in &studies {
        s.validate()?;
        if !ids.insert(&s.id) {
            return Err("duplicate study name".into());
        }
    }
    Ok(studies)
}

fn backend() -> &'static str {
    if cfg!(all(feature = "accelerate", target_os = "macos")) {
        "accelerate-f64"
    } else {
        "portable-f64"
    }
}

#[derive(Default, Serialize)]
struct InverseStats {
    attempted: usize,
    #[serde(skip_serializing_if = "is_zero")]
    cached: usize,
    #[serde(skip_serializing_if = "is_zero")]
    readout_products: usize,
    merged: usize,
    changed: usize,
    patch_rows: usize,
    projections: usize,
    peak_branch_bytes: usize,
}
fn is_zero(x: &usize) -> bool {
    *x == 0
}
impl InverseStats {
    fn record(&mut self, r: InverseRead) {
        self.attempted += 1;
        self.cached += usize::from(r.cached);
        self.readout_products += r.readout_products;
        self.merged += usize::from(r.merged);
        self.changed += usize::from(r.changed);
        self.patch_rows += r.patch_rows;
        self.projections += r.projections;
        self.peak_branch_bytes = self.peak_branch_bytes.max(r.peak_branch_bytes);
    }
}

#[path = "completion.rs"]
mod completion;
pub use completion::complete;
#[path = "bench.rs"]
mod bench;
pub use bench::bench;
#[path = "gallery.rs"]
mod gallery;
pub use gallery::gallery;
#[path = "sky_gallery.rs"]
mod sky_gallery;
pub use sky_gallery::sky_gallery;
#[path = "infer.rs"]
mod infer;
pub use infer::infer;
fn restore(s: &Study, arm: &Arm, seed: u64, dir: &Path) -> Any<(Decoder, String)> {
    let path = dir.join(format!("{}-{}-{seed}.json", s.id, arm.name));
    let snap = fs::read_to_string(path)?;
    let model = Decoder::from_json(&snap)?;
    let config = model.config();
    let mut expected = Config {
        patch_width: s.world.patch_width(),
        ..arm.config()
    };
    let lag_mismatch = if let Some(p) = arm.prune {
        expected = expected.resized_filter(p.keep)?;
        model.filter_lags().len() != p.keep
            || model.filter_lags().iter().any(|x| {
                if arm.filter_lags.is_empty() {
                    *x > arm.config().filter_size().unwrap()
                } else {
                    !arm.filter_lags.contains(x)
                }
            })
    } else {
        model.filter_lags() != arm.filter_lags
    };
    if serde_json::to_value(config)? != serde_json::to_value(expected)?
        || model.patch_samples() != s.world.patch_samples
        || model.activation() != arm.activation
        || model.tied_embeddings() != arm.tied_embeddings
        || model.query_blend() != arm.query_blend
        || model.text_evidence() != arm.text_evidence
        || model.evidence_router() != arm.evidence_router
        || model.recomposition() != arm.recomposition
        || model.span_grouping() != arm.group_spans
        || model.role_writes() != arm.role_writes
        || model.role_prior() != arm.role_prior
        || model.supported_routes() != arm.supported_routes
        || model.role_renaming() != arm.role_renaming
        || model.anonymous_chains() != arm.anonymous_chains
        || model.continuation_enabled() != arm.continuation
        || model.flexible_spans() != arm.flexible_spans
        || model.adaptive_reads() != arm.adaptive_reads
        || model.suffix_window() != arm.suffix_window
        || model.suffix_concentration() != arm.suffix_concentration
        || model.suffix_counts() != arm.suffix_counts
        || model.salient_groups() != arm.salient_groups
        || model.ordered_writes() != arm.ordered_writes
        || model.inverse_mode() != arm.inverse_mode
        || lag_mismatch
        || model.reconstruction_reads() != arm.reads
        || model.write_rule() != arm.write_rule
        || model.coverage_guard() != arm.coverage_guard
        || model.context_router() != arm.context_router
        || model.is_compact() != arm.compact
        || model.concept_query() != arm.concept_query
        || model.route_cost() != arm.route_cost
    {
        return Err("arm and checkpoint do not match".into());
    }
    Ok((model, format!("{:x}", Sha256::digest(snap.as_bytes()))))
}

pub fn replay(spec: &Path, cache: &Path, dir: &Path, intervention: Option<&str>) -> Any<()> {
    let (mode, cost_suffix) = match intervention.and_then(|s| s.split_once(",cost=")) {
        Some((m, n)) => (Some(m), Some(n.parse::<f64>()?)),
        None => (intervention, None),
    };
    let (override_concept, override_cost) = match mode {
        Some("concept-on") => (Some(true), None),
        Some("concept-off") => (Some(false), None),
        Some(s) if s.starts_with("cost=") => {
            let cost = s[5..].parse::<f64>()?;
            if !cost.is_finite() || cost < 0. {
                return Err("invalid route cost".into());
            }
            (None, Some(cost))
        }
        None
        | Some(
            "inverse-cache" | "inverse-cascade" | "inverse-mix" | "inverse-mix-full"
            | "inverse-full" | "inverse-off" | "inverse-always" | "counts-off" | "suffix-off"
            | "spans-off" | "groups-off" | "roles-off" | "full-depth" | "flex-on" | "flex-off"
            | "prior-on" | "prior-off" | "supported-on" | "supported-off",
        ) => (None, None),
        _ => return Err("invalid replay intervention".into()),
    };
    if cost_suffix.is_some_and(|c| !c.is_finite() || c < 0. || override_cost.is_some()) {
        return Err("invalid route cost override".into());
    }
    let override_cost = cost_suffix.or(override_cost);
    for s in load_studies(spec)? {
        let data = Data::load(cache, s.world.clone(), s.split)?;
        println!(
            "{}",
            json!({"spec":s,"backend":backend(),"eval_threads":eval_threads()?,"mode":"replay","intervention":intervention,"override_concept_query":override_concept,"override_route_cost":override_cost})
        );
        for &seed in &s.seeds {
            for arm in &s.arms {
                let (mut model, hash) = restore(&s, arm, seed, dir)?;
                // Override only after checking the original snapshot against its arm.
                // Report the original checkpoint hash alongside the intervention.
                if let Some(enabled) = override_concept {
                    model = model.with_concept_query(enabled)?;
                }
                if let Some(cost) = override_cost {
                    model = model.with_route_cost(cost)?;
                }
                model = match mode {
                    Some("inverse-off") => model.with_inverse_read(None),
                    Some(
                        "inverse-mix" | "inverse-mix-full" | "inverse-full" | "inverse-always",
                    ) if model.inverse_mode().is_none() => {
                        return Err("no inverse statistics in checkpoint".into());
                    }
                    Some("inverse-cache" | "inverse-cascade")
                        if model.inverse_readout_size().0 == 0 =>
                    {
                        return Err("checkpoint lacks learned association vectors".into());
                    }
                    Some("inverse-cache") => {
                        model.with_inverse_read(Some(InverseMode::Associative))
                    }
                    Some("inverse-cascade") => model.with_inverse_read(Some(InverseMode::Cascade)),
                    Some("inverse-mix") => model.with_inverse_read(Some(InverseMode::Mixture)),
                    Some("inverse-mix-full") => {
                        model.with_inverse_read(Some(InverseMode::MixtureFull))
                    }
                    Some("inverse-full") => model.with_inverse_read(Some(InverseMode::Full)),
                    Some("inverse-always") => model.with_inverse_read(Some(InverseMode::Always)),
                    Some("suffix-off") => model.with_suffix_window(0)?,
                    Some("counts-off") => model.with_suffix_counts(false)?,
                    Some("spans-off") => model.with_recomposition(1)?,
                    Some("groups-off") => model.with_span_grouping(false)?,
                    Some("prior-on") => model.with_flexible_spans(true)?.with_role_prior(true)?,
                    Some("prior-off") => model.with_role_prior(false)?,
                    Some("supported-on") => model.with_supported_routes(true)?,
                    Some("supported-off") => model.with_supported_routes(false)?,
                    Some("flex-on") => model.with_flexible_spans(true)?,
                    Some("flex-off") => model.with_flexible_spans(false)?,
                    Some("roles-off") => model.with_role_writes(false)?,
                    Some("full-depth") => model.with_adaptive_reads(false)?,
                    _ => model,
                };
                let eval = evaluate(&model, &data, s.audit_routes)?;
                println!(
                    "{}",
                    json!({"study":s.id,"seed":seed,"arm":arm.name,"cycle":s.cycles,
                "checkpoint_sha256":hash,"suffix_counts":model.suffix_counts(),"suffix_window":model.suffix_window(),"recomposition":model.recomposition(),
                "inverse_mode":model.inverse_mode(),"supported_routes":model.supported_routes(),"role_prior":model.role_prior(),"flexible_spans":model.flexible_spans(),"group_spans":model.span_grouping(),"role_writes":model.role_writes(),"adaptive_reads":model.adaptive_reads(),"concept_query":model.concept_query(),"route_cost":model.route_cost(),"params":model.parameters(),"eval":eval})
                );
            }
        }
    }
    Ok(())
}

pub fn run(spec: &Path, cache: &Path, save: Option<&Path>) -> Any<()> {
    let studies = load_studies(spec)?;
    if let Some(dir) = save {
        fs::create_dir(dir)?
    }
    for s in &studies {
        let data = Data::load(cache, s.world.clone(), s.split)?;
        println!(
            "{}",
            json!({"spec":s,"backend":backend(),"eval_threads":eval_threads()?})
        );
        for (i, &seed) in s.seeds.iter().enumerate() {
            train(s, &data, seed, i, save)?;
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn probes_explore_and_recover_from_a_change_in_value() {
        let mut hard = ProbeHistory::default();
        for _ in 0..192 {
            assert!(hard.sample(8, 0.5));
            hard.record(0., 0.1);
        }
        let mut h = ProbeHistory::default();
        for _ in 0..96 {
            assert!(h.sample(8, 0.5));
            h.record(0., 0.9);
        }
        for _ in 0..8 {
            let mut count = 0;
            for _ in 0..8 {
                if h.sample(8, 0.5) {
                    count += 1;
                    h.record(0., 0.9);
                }
            }
            assert_eq!(count, 1);
        }
        for _ in 0..8 {
            if h.sample(8, 0.5) {
                h.record(0.9, 0.8);
                break;
            }
        }
        for _ in 0..16 {
            assert!(h.sample(8, 0.5));
            h.record(0.8, 0.8);
        }
    }
    #[test]
    fn reject_invalid_settings_before_loading_data() {
        let mut study: Study = serde_json::from_value(json!({
            "id":"unit","seeds":[1],"split":"dev","cycles":32,"world":{},
            "arms":[{"name":"cra","warmup":2,"end_ratio":0.1}]}))
        .unwrap();
        study.validate().unwrap();
        let arm = &study.arms[0];
        assert_eq!(arm.lr(0, 96), arm.lr / 2.);
        assert_eq!(arm.lr(1, 96), arm.lr);
        assert!((arm.lr(95, 96) - arm.lr * 0.1).abs() < 1e-16);
        study.world.batch = 3;
        assert!(study.validate().is_err());
        study.world.batch = 2;
        study.seeds.push(1);
        assert!(study.validate().is_err());
        study.seeds.pop();
        study.arms[0].context = 2;
        assert!(study.validate().is_err());
        study.arms[0].context = 128;
        study.id = "../other".into();
        assert!(study.validate().is_err());
        assert!(serde_json::from_value::<World>(json!({"wrong":2})).is_err());
    }
}
