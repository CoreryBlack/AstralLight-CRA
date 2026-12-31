//! The same input stream with two possible histories of actual consequences.
//! The model receives no labels identifying the branches or the change point.
use super::Events;
use cra_general::{
    Result, Tensor,
    core::{Batch, GeneralCra},
};
use serde_json::{Value, json};

fn input(t: f64, side: usize) -> Result<Batch> {
    let mut data = vec![1., t, 0., 0., 0., 0., 0., 0.];
    data[6 + side] = 1.;
    Ok(Batch::new(Tensor::from_vec(vec![1, 2, 4], data)?, None))
}
fn outcome(t: f64, side: usize, shared: bool) -> [f64; 4] {
    [0., 0., 1., if shared || side == 0 { t } else { -t }]
}
fn present(m: &mut GeneralCra, shared: bool, rounds: std::ops::Range<usize>) -> Result<Value> {
    let mut events = Events::default();
    let mut refreshed = 0;
    for j in rounds {
        let t = (j % 7) as f64 / 3. - 1.;
        for side in 0..2 {
            let p = m.forward(&input(t, side)?, true)?;
            let event = m.observe(p, &outcome(t, side, shared))?;
            refreshed += usize::from(event.refreshed_direct);
            events.count(event);
        }
    }
    let mut max_error = 0f64;
    let mut correct = 0;
    for t in [-0.81, 0.24, 0.76] {
        for side in 0..2 {
            let p = m.forward(&input(t, side)?, true)?;
            let y = outcome(t, side, shared);
            let error = p.output().data()[4..]
                .iter()
                .zip(y)
                .map(|(a, b)| (a - b).abs())
                .fold(0f64, f64::max);
            max_error = max_error.max(error);
            correct += usize::from(error < 0.02);
        }
    }
    Ok(
        json!({"changes":events,"refreshed":refreshed,"units":m.evolution().units().len(),
        "probes":6,"correct":correct,"max_component_error":max_error}),
    )
}
pub fn run(seed: u64) -> Result<Value> {
    let mut m = GeneralCra::fresh(4, 12, 8, seed)?;
    let start = present(&mut m, false, 0..20)?;
    let mut stable = m.clone();
    let changed = present(&mut m, true, 0..20)?;
    let continued = present(&mut m, true, 20..48)?;
    let control = present(&mut stable, false, 0..20)?;
    let control_late = present(&mut stable, false, 20..48)?;
    assert_eq!(m.weights(), stable.weights());
    Ok(
        json!({"seed":seed,"start":start,"changed":changed,"changed_late":continued,
        "stable":control,"stable_late":control_late}),
    )
}
