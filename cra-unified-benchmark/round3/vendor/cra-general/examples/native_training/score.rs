//! Score final checkpoints on new permutations and paired interventions.
//! No observations on queries, gradients, or model selection.
use super::{
    AnyResult, SEEDS, STEPS, fresh,
    world::{self, Episode, V},
};
use cra_general::{
    Result,
    core::evolution::{ReadMode, Transfer},
    lm::{GeneralCraLm, loss::terminal_loss},
    train::Trainer,
};
use serde::Serialize;
use serde_json::{Value, json};
use std::{collections::BTreeMap, path::Path};

const TEST_START: u64 = 0x2001_0000;
const MATH_START: u64 = 0x3001_0000;
const WORLDS: u64 = 24;

#[derive(Default, Serialize)]
struct Counts {
    n: usize,
    correct: usize,
    nll_sum: f64,
    gained: usize,
    lost: usize,
    exact_motor: usize,
    final_emissions: usize,
    prefix_motor: usize,
    local: usize,
    excluded: usize,
    changed_pairs: usize,
    both_changed_correct: usize,
    stable_pairs: usize,
    both_stable_correct: usize,
}

fn replay(model: &GeneralCraLm, w: &Episode) -> Result<GeneralCraLm> {
    let mut live = model.clone();
    assert_eq!(live.evolution().observations(), 0);
    for (x, y) in &w.support {
        live.observe(live.forward_low_memory(x)?, *y)?;
    }
    assert_eq!(live.evolution().observations(), w.support.len() as u64);
    Ok(live)
}

impl Counts {
    fn read(
        &mut self,
        m: &GeneralCraLm,
        w: &Episode,
        mode: ReadMode,
        baseline: &[bool],
    ) -> Result<Vec<bool>> {
        let f = m.forward_controlled(&w.queries, mode)?;
        let loss = terminal_loss(f.logits(), &w.queries.valid, &w.labels)?;
        self.n += loss.supervised;
        self.nll_sum += loss.mean * loss.supervised as f64;
        let mut hits = vec![];
        let t = w.queries.token_count();
        let d = m.config().width;
        let motor = m.weights().tensor("lm_head.weight").unwrap().data();
        assert!(w.queries.valid.data().iter().all(|&x| x));
        for (i, &y) in w.labels.iter().enumerate() {
            let k = (i + 1) * t - 1;
            let z = &f.logits().data()[k * V..(k + 1) * V];
            let pred = (0..V).max_by(|&a, &b| z[a].total_cmp(&z[b])).unwrap();
            let hit = pred as i64 == y;
            self.correct += hit as usize;
            if !baseline.is_empty() {
                self.gained += usize::from(hit && !baseline[i]);
                self.lost += usize::from(!hit && baseline[i]);
            }
            self.final_emissions += usize::from(f.circuit(i, t - 1).is_some());
            if let Some(v) = f.value("core.population_value") {
                let target = &motor[y as usize * d..(y as usize + 1) * d];
                let exact = |j: usize| {
                    v.data()[j * d..(j + 1) * d]
                        .iter()
                        .zip(target)
                        .all(|(a, b)| (a - b).abs() < 1e-7)
                };
                self.exact_motor += usize::from(exact(k));
                self.prefix_motor += usize::from(exact(i * t + 3));
            }
            let transfer = f
                .circuit(i, t - 1)
                .and_then(|c| c.survey.as_ref())
                .and_then(|s| s.transfer);
            self.local += usize::from(transfer == Some(Transfer::Local));
            self.excluded += usize::from(transfer == Some(Transfer::Excluded));
            hits.push(hit);
        }
        Ok(hits)
    }

    fn pairs(&mut self, a: &[bool], b: &[bool], w: &Episode, other: &Episode) {
        assert_eq!(w.queries, other.queries);
        for i in 0..a.len() {
            let both = usize::from(a[i] && b[i]);
            if w.labels[i] == other.labels[i] {
                self.stable_pairs += 1;
                self.both_stable_correct += both;
            } else {
                self.changed_pairs += 1;
                self.both_changed_correct += both;
            }
        }
    }
}

fn load(dir: &Path, seed: u64, arm: &str) -> Result<GeneralCraLm> {
    let t = Trainer::load_checkpoint(dir.join(format!("{arm}-{seed}.ckpt")))?;
    assert_eq!(
        t.step_count(),
        if arm == "extended" {
            super::EXTENDED
        } else {
            STEPS
        }
    );
    Ok(t.model().clone())
}

// Replace a parameter group before rebuilding experience: no mixed geometries.
fn swap(a: &GeneralCraLm, b: &GeneralCraLm, prefix: &str) -> GeneralCraLm {
    let mut m = a.clone();
    let mut n = 0;
    for (k, t) in b.weights().iter().filter(|(k, _)| k.starts_with(prefix)) {
        *m.weights_mut().tensor_mut(k).unwrap() = t.clone();
        n += 1;
    }
    assert!(n > 0);
    m
}

fn score_seed(dir: &Path, seed: u64) -> AnyResult<Value> {
    let init = fresh(seed)?;
    let trained = load(dir, seed, "episode")?;
    let cold = load(dir, seed, "no_support")?;
    let address = load(dir, seed, "address")?;
    let delay = load(dir, seed, "delay")?;
    let long = load(dir, seed, "extended")?;
    let long_reset = swap(&long, &init, "core.");
    let delay_reset_core = swap(&delay, &init, "core.");
    let address_head = swap(&init, &address, "lm_head.");
    let address_reset_core = swap(&address, &init, "core.");
    let head = swap(&init, &trained, "lm_head.");
    let reset_head = swap(&trained, &init, "lm_head.");
    let reset_core = swap(&trained, &init, "core.");
    let movement: BTreeMap<_, _> = init
        .weights()
        .iter()
        .map(|(k, a)| {
            let delta = |b: &cra_general::Tensor| {
                a.data()
                    .iter()
                    .zip(b.data())
                    .map(|(x, y)| (x - y).powi(2))
                    .sum::<f64>()
                    .sqrt()
            };
            (
                k,
                json!({"n":a.numel(),"delta_l2":delta(trained.weights().tensor(k).unwrap()),
                "address_delta_l2":delta(address.weights().tensor(k).unwrap()),
                "delay_delta_l2":delta(delay.weights().tensor(k).unwrap()),
                "extended_delta_l2":delta(long.weights().tensor(k).unwrap())}),
            )
        })
        .collect();
    let mut scores: BTreeMap<&str, Counts> = BTreeMap::new();
    let mut arithmetic: BTreeMap<&str, Counts> = BTreeMap::new();
    let mut pauses: [BTreeMap<&str, Counts>; 2] = Default::default();
    for key in 0..WORLDS {
        let w = world::world(TEST_START + key, false, false)?;
        let other = world::world(TEST_START + key, false, true)?;
        let math = world::arithmetic(MATH_START + key)?;
        let delayed = |n| -> Result<_> {
            let k = TEST_START + key;
            Ok((
                world::world(k, false, false)?.delayed(k, n)?,
                world::world(k, false, true)?.delayed(k, n)?,
            ))
        };
        let tests = [delayed(1)?, delayed(2)?];
        let mut ordinary = vec![];
        let mut changed = vec![];
        let mut simple = vec![];
        use ReadMode::{AddressOnly, Full, Off, Pairwise, ValueOnly};
        type Arm<'a> = (&'a GeneralCraLm, &'a [(&'a str, ReadMode)]);
        let arms: [Arm; 13] = [
            (
                &init,
                &[
                    ("init", Full),
                    ("init_address", AddressOnly),
                    ("init_off", Off),
                ],
            ),
            (
                &cold,
                &[("no_support", Full), ("no_support_address", AddressOnly)],
            ),
            (
                &trained,
                &[
                    ("episode", Full),
                    ("off", Off),
                    ("pairwise", Pairwise),
                    ("address_only", AddressOnly),
                    ("value_only", ValueOnly),
                ],
            ),
            (&head, &[("transplant_head", Full)]),
            (&reset_head, &[("reset_head", Full)]),
            (&reset_core, &[("reset_core", Full)]),
            (
                &address,
                &[
                    ("address_trained", AddressOnly),
                    ("address_full", Full),
                    ("address_off", Off),
                    ("address_value", ValueOnly),
                ],
            ),
            (&address_head, &[("address_transplant_head", AddressOnly)]),
            (&address_reset_core, &[("address_reset_core", AddressOnly)]),
            (
                &delay,
                &[
                    ("delay", Full),
                    ("delay_no_injection", ValueOnly),
                    ("delay_no_write", AddressOnly),
                ],
            ),
            (&delay_reset_core, &[("delay_reset_core", Full)]),
            (
                &long,
                &[
                    ("extended", Full),
                    ("extended_no_injection", ValueOnly),
                    ("extended_no_write", AddressOnly),
                ],
            ),
            (&long_reset, &[("extended_reset_core", Full)]),
        ];
        for (m, modes) in arms {
            let live = replay(m, &w)?;
            let alternate = replay(m, &other)?;
            let math_live = replay(m, &math)?;
            let before = live.snapshot()?;
            for &(k, mode) in modes {
                let s = scores.entry(k).or_default();
                let a = s.read(&live, &w, mode, &ordinary)?;
                let b = s.read(&alternate, &other, mode, &changed)?;
                s.pairs(&a, &b, &w, &other);
                let c = arithmetic
                    .entry(k)
                    .or_default()
                    .read(&math_live, &math, mode, &simple)?;
                if matches!(
                    k,
                    "init"
                        | "episode"
                        | "address_trained"
                        | "delay"
                        | "delay_no_injection"
                        | "delay_no_write"
                        | "delay_reset_core"
                        | "extended"
                        | "extended_no_injection"
                        | "extended_no_write"
                        | "extended_reset_core"
                ) {
                    for (out, (x, y)) in pauses.iter_mut().zip(&tests) {
                        let s = out.entry(k).or_default();
                        let l = s.read(&live, x, mode, &[])?;
                        let r = s.read(&alternate, y, mode, &[])?;
                        s.pairs(&l, &r, x, y);
                    }
                }
                if k == "init" {
                    ordinary = a;
                    changed = b;
                    simple = c;
                }
            }
            assert_eq!(live.snapshot()?, before);
        }
    }
    Ok(
        json!({"seed":seed,"weights":movement,"orders":scores,"arithmetic":arithmetic,"pause1":pauses[0],"pause2":pauses[1]}),
    )
}

pub fn score(dir: &Path) -> AnyResult<()> {
    let rows = SEEDS
        .into_iter()
        .map(|s| score_seed(dir, s))
        .collect::<AnyResult<Vec<_>>>()?;
    println!(
        "{}",
        serde_json::to_string_pretty(&json!({"test_start":TEST_START,"math_start":MATH_START,
        "worlds":WORLDS,"seeds":rows}))?
    );
    Ok(())
}
