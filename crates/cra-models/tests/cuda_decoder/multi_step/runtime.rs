//! FP32 AdamW, sampler and the typed optimizer-boundary checkpoint.

use super::{Backend, CONFIG, Case, Input, ROWS, assert_bits, digest};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::{collections::BTreeMap, ops::Range};

pub(super) const MAX_STEPS: u32 = 100;
pub(super) const MAX_CHECKPOINT: usize = 1024 * 1024;
pub(super) const DATA_VERSION: &str = "packed-decoder-vocab-shifts-v1";
const ORDINARY_ABI: &str = "decoder-fixture-ordinary-text-v1";
const TRACE_ABI: &str = "decoder-fixture-trace-v1";
// v2 requires FP32 clipping arithmetic; an older optimizer cannot resume here.
const MAGIC: &[u8] = b"CRA-DECODER-TRAIN\x02";
const SEED: u64 = 0x0123_4567_89AB_CDEF;
const RNG_GAMMA: u64 = 0x9E37_79B9_7F4A_7C15;
const REMAPS: [usize; 3] = [1, 3, 7];
pub(super) const MAX_GRAD_NORM: f64 = 1000.0;
const POLICY: AdamPolicy = AdamPolicy {
    beta1: 0.9,
    beta2: 0.95,
    eps: 1e-8,
    matrix_decay: 0.1,
    clip: 1.0,
    peak_lr: 0.004,
    warmup_steps: 4,
    decay_end: MAX_STEPS,
    end_fraction: 0.25,
};

#[derive(Clone, Copy, Debug, Deserialize, PartialEq, Serialize)]
#[serde(deny_unknown_fields)]
struct AdamPolicy {
    beta1: f32,
    beta2: f32,
    eps: f32,
    matrix_decay: f32,
    clip: f32,
    peak_lr: f32,
    warmup_steps: u32,
    decay_end: u32,
    end_fraction: f32,
}

fn learning_rate(step: u32) -> f32 {
    if step <= POLICY.warmup_steps {
        POLICY.peak_lr * (step as f32 / POLICY.warmup_steps as f32)
    } else {
        let progress =
            (step - POLICY.warmup_steps) as f32 / (POLICY.decay_end - POLICY.warmup_steps) as f32;
        POLICY.peak_lr * (1.0 - progress * (1.0 - POLICY.end_fraction))
    }
}

#[derive(Clone, Copy, Debug, Deserialize, PartialEq, Serialize)]
#[serde(deny_unknown_fields)]
struct Sampler {
    cursor: u32,
    rng: u64,
}

impl Sampler {
    fn for_step(step: u32) -> Self {
        Self {
            cursor: step,
            rng: SEED.wrapping_add(RNG_GAMMA.wrapping_mul(u64::from(step))),
        }
    }

    fn next(self) -> (Self, usize) {
        let rng = self.rng.wrapping_add(RNG_GAMMA);
        let mut z = rng;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^= z >> 31;
        // Every fourth batch is the fixed in-sample anchor. Draws still advance
        // the RNG on those steps; a restart must restore the whole sampler.
        let shift = if self.cursor % 4 == 0 {
            0
        } else {
            REMAPS[(z % REMAPS.len() as u64) as usize]
        };
        (
            Self {
                cursor: self.cursor + 1,
                rng,
            },
            shift,
        )
    }
}

#[derive(Clone, Debug, Deserialize, PartialEq, Serialize)]
#[serde(deny_unknown_fields)]
struct TensorSpec {
    name: String,
    shape: Vec<usize>,
}

#[derive(Clone, Debug, Deserialize, PartialEq, Serialize)]
#[serde(untagged)]
enum ConfigField {
    Size(usize),
    Selected([usize; 3]),
}

#[derive(Clone, Debug, Deserialize, PartialEq, Serialize)]
#[serde(deny_unknown_fields)]
struct ModelSpec {
    arm: String,
    case_id: usize,
    fixture_sha256: String,
    config: BTreeMap<String, ConfigField>,
    tensors: Vec<TensorSpec>,
}

pub(super) struct Layout {
    model: ModelSpec,
    decay: Vec<f32>,
    modules: BTreeMap<String, Vec<Range<usize>>>,
}

impl Layout {
    pub(super) fn module_ranges(&self) -> &BTreeMap<String, Vec<Range<usize>>> {
        &self.modules
    }
}

pub(super) fn layout(case: &Case, input: &Input) -> Layout {
    #[derive(Deserialize)]
    struct ArchivedConfig {
        config: BTreeMap<String, ConfigField>,
    }
    assert_eq!(input.arm, case.arm);
    assert_eq!(input.config, CONFIG);
    assert_eq!(input.leaves.len(), case.tensors);
    assert_eq!(input.batch.each_ref().map(Vec::len), ROWS);
    let config = serde_json::from_str::<ArchivedConfig>(case.input_json)
        .unwrap()
        .config;
    let mut decay = Vec::with_capacity(case.scalars);
    let mut modules = BTreeMap::<_, Vec<_>>::new();
    let tensors = input
        .leaves
        .iter()
        .map(|(name, leaf)| {
            let count = leaf
                .shape
                .iter()
                .try_fold(1_usize, |n, &d| n.checked_mul(d))
                .unwrap();
            assert!(
                (1..=2).contains(&leaf.shape.len()) && count > 0,
                "{name}: shape"
            );
            assert_eq!(count, leaf.values.len(), "{name}: dimensions");
            let start = decay.len();
            let end = start.checked_add(count).unwrap();
            assert!(end <= case.scalars, "{name}: fixture scalar cap");
            decay.resize(
                end,
                if leaf.shape.len() == 2 {
                    POLICY.matrix_decay
                } else {
                    0.0
                },
            );
            let name_parts: Vec<_> = name.split('.').collect();
            let module = match name_parts.as_slice() {
                ["block", n, family, ..] => format!("block.{n}.{family}"),
                [family, ..] => (*family).to_owned(),
                [] => unreachable!(),
            };
            modules.entry(module).or_default().push(start..end);
            TensorSpec {
                name: name.clone(),
                shape: leaf.shape.clone(),
            }
        })
        .collect();
    assert_eq!(decay.len(), case.scalars);
    Layout {
        model: ModelSpec {
            arm: case.arm.into(),
            case_id: case.id,
            fixture_sha256: digest(case.input_json.as_bytes()),
            config,
            tensors,
        },
        decay,
        modules,
    }
}

#[derive(Clone, Debug, Deserialize, PartialEq, Serialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Contract {
    data_version: String,
    source_sha256: String,
    runner_abi: String,
    backend: Backend,
    model: ModelSpec,
    optimizer: AdamPolicy,
    total_steps: u32,
}

impl Contract {
    pub(super) fn new(
        source: &str,
        backend: &Backend,
        layout: &Layout,
        total_steps: u32,
        traced: bool,
    ) -> Self {
        Self {
            data_version: DATA_VERSION.into(),
            source_sha256: source.into(),
            runner_abi: if traced { TRACE_ABI } else { ORDINARY_ABI }.into(),
            backend: backend.clone(),
            model: layout.model.clone(),
            optimizer: POLICY,
            total_steps,
        }
    }
}

#[derive(Clone, Copy, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct Schedule {
    step: u32,
    last_lr: f32,
}

#[derive(Clone, Copy, Debug, Deserialize, PartialEq, Serialize)]
#[serde(rename_all = "kebab-case")]
enum Boundary {
    AfterOptimizer,
}

#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub(super) struct State {
    boundary: Boundary,
    grad_accumulation: u32,
    step: u32,
    sampler: Sampler,
    schedule: Schedule,
    weights: Vec<f32>,
    m: Vec<f32>,
    v: Vec<f32>,
}

type Checked<T> = Result<T, &'static str>;

impl State {
    pub(super) fn initial(input: &Input, count: usize) -> Self {
        let state = Self {
            boundary: Boundary::AfterOptimizer,
            grad_accumulation: 0,
            step: 0,
            sampler: Sampler::for_step(0),
            schedule: Schedule {
                step: 0,
                last_lr: 0.0,
            },
            weights: input
                .leaves
                .values()
                .flat_map(|leaf| leaf.values.iter().map(|&w| w as f32))
                .collect(),
            m: vec![0.0; count],
            v: vec![0.0; count],
        };
        state.validate(count, MAX_STEPS).unwrap();
        state
    }

    fn validate(&self, count: usize, limit: u32) -> Checked<()> {
        if self.boundary != Boundary::AfterOptimizer || self.grad_accumulation != 0 {
            return Err("not an optimizer boundary");
        }
        if self.step > limit
            || limit > MAX_STEPS
            || self.schedule.step != self.step
            || self.schedule.last_lr.to_bits() != learning_rate(self.step).to_bits()
            || self.sampler != Sampler::for_step(self.step)
        {
            return Err("invalid step, sampler or scheduler state");
        }
        if [self.weights.len(), self.m.len(), self.v.len()] != [count; 3] {
            return Err("invalid optimizer dimensions");
        }
        if self
            .weights
            .iter()
            .chain(&self.m)
            .chain(&self.v)
            .any(|x| !x.is_finite())
            || self.v.iter().any(|&x| x < 0.0)
        {
            return Err("invalid FP32 optimizer values");
        }
        Ok(())
    }

    pub(super) fn step(&self) -> u32 {
        self.step
    }
    pub(super) fn last_lr(&self) -> f32 {
        self.schedule.last_lr
    }
    pub(super) fn next_shift(&self) -> usize {
        self.sampler.next().1
    }
    pub(super) fn weights(&self) -> &[f32] {
        &self.weights
    }
    pub(super) fn moments(&self) -> (&[f32], &[f32]) {
        (&self.m, &self.v)
    }

    pub(super) fn update(
        &mut self,
        gradients: &[f64],
        layout: &Layout,
        limit: u32,
    ) -> Checked<Update> {
        let decay = &layout.decay;
        self.validate(decay.len(), limit)?;
        if self.step == limit || gradients.len() != decay.len() {
            return Err("step cap or gradient dimensions");
        }
        let g: Vec<_> = gradients.iter().map(|&x| x as f32).collect();
        // Clip in FP32, including the sum of squares and sqrt. The separate
        // f64 norm is for diagnostics and the stability gate, not the scale.
        let clip_norm = g.iter().map(|&x| x * x).sum::<f32>().sqrt();
        let norm = l2(g.iter().map(|&x| f64::from(x)));
        if !(0.0 < clip_norm
            && clip_norm < MAX_GRAD_NORM as f32
            && 0.0 < norm
            && norm < MAX_GRAD_NORM)
        {
            return Err("zero, nonfinite or exploding global FP32 gradient");
        }
        let clip = (POLICY.clip / clip_norm).min(1.0);
        let step = self.step + 1;
        let lr = learning_rate(step);
        let bias_m = 1.0 - POLICY.beta1.powi(step as i32);
        let bias_v = 1.0 - POLICY.beta2.powi(step as i32);
        let mut next = self.clone();
        next.step = step;
        next.sampler = self.sampler.next().0;
        next.schedule = Schedule { step, last_lr: lr };
        for (i, (&grad, &wd)) in g.iter().zip(decay).enumerate() {
            let grad = grad * clip;
            let m = POLICY.beta1 * self.m[i] + (1.0 - POLICY.beta1) * grad;
            let v = POLICY.beta2 * self.v[i] + ((1.0 - POLICY.beta2) * grad) * grad;
            next.m[i] = m;
            next.v[i] = v;
            next.weights[i] = self.weights[i] * (1.0 - lr * wd)
                - lr * (m / bias_m) / ((v / bias_v).sqrt() + POLICY.eps);
        }
        next.validate(decay.len(), limit)?;
        let update_l2 = l2(next
            .weights
            .iter()
            .zip(&self.weights)
            .map(|(&a, &b)| f64::from(a) - f64::from(b)));
        if !update_l2.is_finite() || update_l2 <= 0.0 {
            return Err("zero or nonfinite FP32 update");
        }
        *self = next;
        Ok(Update {
            norm,
            clip_norm,
            clip,
            update_l2,
        })
    }
}

pub(super) struct Update {
    pub(super) norm: f64,
    clip_norm: f32,
    pub(super) clip: f32,
    pub(super) update_l2: f64,
}

impl Update {
    pub(super) fn assert_exact(&self, expected: &Self, label: &str) {
        assert_eq!(
            self.norm.to_bits(),
            expected.norm.to_bits(),
            "{label}: gradient norm"
        );
        assert_eq!(
            self.clip_norm.to_bits(),
            expected.clip_norm.to_bits(),
            "{label}: FP32 clipping norm"
        );
        assert_eq!(
            self.clip.to_bits(),
            expected.clip.to_bits(),
            "{label}: clip"
        );
        assert_eq!(
            self.update_l2.to_bits(),
            expected.update_l2.to_bits(),
            "{label}: update L2"
        );
    }
}

#[derive(Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct Checkpoint<C, S> {
    contract: C,
    state: S,
}

pub(super) fn checkpoint(contract: &Contract, state: &State) -> Vec<u8> {
    let mut bytes = MAGIC.to_vec();
    serde_json::to_writer(&mut bytes, &Checkpoint { contract, state }).unwrap();
    let checksum = Sha256::digest(&bytes);
    bytes.extend_from_slice(&checksum);
    assert!(
        bytes.len() <= MAX_CHECKPOINT,
        "checkpoint exceeds fixture bound"
    );
    bytes
}

fn restore(bytes: &[u8], expected: &Contract, count: usize) -> Checked<State> {
    if bytes.len() <= MAGIC.len() + 32 || bytes.len() > MAX_CHECKPOINT || !bytes.starts_with(MAGIC)
    {
        return Err("invalid checkpoint header/size");
    }
    let (payload, checksum) = bytes.split_at(bytes.len() - 32);
    if Sha256::digest(payload)[..] != *checksum {
        return Err("checkpoint checksum mismatch");
    }
    let Checkpoint { contract, state }: Checkpoint<Contract, State> =
        serde_json::from_slice(&payload[MAGIC.len()..]).map_err(|_| "invalid checkpoint fields")?;
    if &contract != expected {
        return Err("checkpoint contract mismatch");
    }
    state.validate(count, expected.total_steps)?;
    Ok(state)
}

pub(super) fn checked_restore(
    bytes: &[u8],
    contract: &Contract,
    other: &Contract,
    state: &State,
) -> State {
    let count = state.weights.len();
    assert!(matches!(
        restore(bytes, other, count),
        Err("checkpoint contract mismatch")
    ));
    let bad_sha = if contract.source_sha256 == "f".repeat(64) {
        "e"
    } else {
        "f"
    };
    for wrong in [
        Contract {
            source_sha256: bad_sha.repeat(64),
            ..contract.clone()
        },
        Contract {
            data_version: "other".into(),
            ..contract.clone()
        },
        Contract {
            runner_abi: "other".into(),
            ..contract.clone()
        },
        Contract {
            model: ModelSpec {
                arm: "other".into(),
                ..contract.model.clone()
            },
            ..contract.clone()
        },
        Contract {
            model: ModelSpec {
                config: BTreeMap::new(),
                ..contract.model.clone()
            },
            ..contract.clone()
        },
    ] {
        assert!(matches!(
            restore(bytes, &wrong, count),
            Err("checkpoint contract mismatch")
        ));
    }
    let mut corrupt = bytes.to_vec();
    corrupt[MAGIC.len()] ^= 1;
    assert!(matches!(
        restore(&corrupt, contract, count),
        Err("checkpoint checksum mismatch")
    ));
    assert!(restore(&bytes[..bytes.len() - 1], contract, count).is_err());
    // Checksum validity is not sufficient to accept structurally invalid state.
    for invalid in [
        State {
            grad_accumulation: 1,
            ..state.clone()
        },
        State {
            sampler: Sampler {
                rng: state.sampler.rng ^ 1,
                ..state.sampler
            },
            ..state.clone()
        },
        State {
            schedule: Schedule {
                last_lr: 0.0,
                ..state.schedule
            },
            ..state.clone()
        },
        State {
            m: Vec::new(),
            ..state.clone()
        },
        State {
            v: vec![-1.0; count],
            ..state.clone()
        },
    ] {
        assert!(restore(&checkpoint(contract, &invalid), contract, count).is_err());
    }
    let restored =
        restore(bytes, contract, count).expect("restore disk checkpoint into fresh state");
    assert_eq!(
        checkpoint(contract, &restored),
        bytes,
        "checkpoint round trip"
    );
    assert_state(&restored, state, "disk checkpoint optimizer boundary");
    restored
}

pub(super) fn assert_state(actual: &State, expected: &State, label: &str) {
    assert_eq!(actual.step, expected.step, "{label}: optimizer step");
    assert_eq!(actual.sampler, expected.sampler, "{label}: sampler");
    assert_eq!(
        actual.schedule.step, expected.schedule.step,
        "{label}: schedule step"
    );
    assert_eq!(
        actual.schedule.last_lr.to_bits(),
        expected.schedule.last_lr.to_bits(),
        "{label}: LR"
    );
    assert_eq!(actual.boundary, expected.boundary, "{label}: boundary");
    assert_eq!(
        actual.grad_accumulation, expected.grad_accumulation,
        "{label}: accumulation"
    );
    for (kind, a, b) in [
        ("weights", &actual.weights, &expected.weights),
        ("m", &actual.m, &expected.m),
        ("v", &actual.v, &expected.v),
    ] {
        assert_bits(
            a.iter().map(|x| x.to_bits()),
            b.iter().map(|x| x.to_bits()),
            &format!("{label}: {kind}"),
        );
    }
}

pub(super) fn check_atomic_update(state: &State, layout: &Layout, contract: &Contract) {
    let mut state = state.clone();
    let before = checkpoint(contract, &state);
    let count = layout.decay.len();
    for gradients in [
        vec![1.0; count - 1],
        vec![0.0; count],
        vec![MAX_GRAD_NORM; count],
    ] {
        assert!(
            state
                .update(&gradients, layout, contract.total_steps)
                .is_err()
        );
        assert_eq!(checkpoint(contract, &state), before);
    }
    let mut gradients = vec![0.01; count];
    for bad in [f64::NAN, f64::MAX] {
        gradients[count - 1] = bad;
        assert!(
            state
                .update(&gradients, layout, contract.total_steps)
                .is_err()
        );
        assert_eq!(checkpoint(contract, &state), before);
    }
    // Tiny squares after the leading 4 disappear in FP32 accumulation, but
    // survive f64 summation even after rounding the f64 sqrt back to FP32.
    let mut gradients = vec![1e-4; count];
    gradients[0] = 2.0;
    let step = state
        .update(&gradients, layout, contract.total_steps)
        .unwrap();
    assert_eq!(step.clip_norm.to_bits(), 2.0_f32.to_bits());
    assert_eq!(step.clip.to_bits(), 0.5_f32.to_bits());
    assert_ne!(step.clip.to_bits(), (1.0 / step.norm as f32).to_bits());
}

pub(super) fn l2(values: impl Iterator<Item = f64>) -> f64 {
    values.map(|x| x * x).sum::<f64>().sqrt()
}
