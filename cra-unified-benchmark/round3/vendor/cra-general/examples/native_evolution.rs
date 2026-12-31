//! Frozen-parameter audit. The world supplies outcomes only to observe().
//! No evaluator, task identifier or program is passed into the forward.
#[path = "native_evolution/drift.rs"]
mod drift;
#[path = "native_evolution/language.rs"]
mod language;
#[path = "native_evolution/vectors.rs"]
mod vectors;

use cra_general::{
    core::evolution::{Change, Evolution, Report},
    rng::SplitMix64,
};
use serde::Serialize;
use serde_json::{Value, json};

fn shuffle<T>(xs: &mut [T], rng: &mut SplitMix64) {
    for i in (1..xs.len()).rev() {
        xs.swap(i, rng.next_u64() as usize % (i + 1));
    }
}

#[derive(Default, Serialize)]
struct Events {
    born: usize,
    split: usize,
    merged: usize,
    expired: usize,
    formed: usize,
    lost: usize,
}

impl Events {
    fn count(&mut self, report: Report) {
        for change in report.changes {
            match change {
                Change::Born(_) => self.born += 1,
                Change::Split { .. } => self.split += 1,
                Change::Merged { .. } => self.merged += 1,
                Change::Expired(_) => self.expired += 1,
            }
        }
        self.formed += report.formed.len();
        self.lost += report.lost.len();
    }
}

fn structure(state: &Evolution) -> Value {
    let links = state
        .edges()
        .map(|e| (e, state.credit(e).unwrap()))
        .collect::<Vec<_>>();
    json!({"events":state.observations(),"witness_scalars":state.retained_scalars(),
        "units":state.units(),"links":links})
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let dev = match std::env::args().nth(1).as_deref() {
        None => false,
        Some("--dev") => true,
        _ => return Err("usage: native_evolution [--dev]".into()),
    };
    let seeds: &[u64] = if dev {
        &[73, 11]
    } else {
        &[101, 211, 307, 401, 503]
    };
    let mut runs = vec![];
    let mut drift = vec![];
    for &seed in seeds {
        eprintln!("continuous {seed}");
        runs.push(vectors::run(seed)?);
        drift.push(drift::run(seed)?);
    }
    let mut tokens = vec![];
    for &seed in seeds {
        eprintln!("fresh LM {seed}");
        for world in 0..if dev { 2 } else { 16 } {
            tokens.push(language::run(seed, world)?);
        }
    }
    let data = json!({"schema":"cra-native-evolution-v2","development":dev,
        "initialization":"fresh","fixed_slots":0,"core_tensors":cra_general::DYNAMIC_PARAM_ORDER,
        "drift":drift,"vectors":runs,"token_probes":tokens});
    serde_json::to_writer_pretty(std::io::stdout().lock(), &data)?;
    println!();
    Ok(())
}
