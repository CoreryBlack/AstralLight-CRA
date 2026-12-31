//! A V5.3 follow-up. Prior records and actual measurements are the only
//! messages accepted by the learner. Labels exist in the simulator and scorer.
use super::*;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::io::{BufRead, BufReader, BufWriter, Write};
#[path = "experience/doubt.rs"]
mod doubt;
#[path = "experience/learn.rs"]
mod learn;
#[path = "experience/report.rs"]
mod report;
#[path = "experience/state.rs"]
mod state;
#[path = "experience/world.rs"]
mod world;

type Row = [f64; 32];
type Slots = [Row; 4];
const PHASE: usize = 96;
const WAVES: [u64; 2] = [5308801, 5308802];
const ARMS: [&str; 9] = [
    "learned",
    "early",
    "shuffled",
    "prior_only",
    "random1",
    "random2",
    "random3",
    "random4",
    "random5",
];
#[derive(Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Prior {
    key: [i64; 3],
    read: Slots,
    change: Slots,
    base: f64,
    then: f64,
    feedback: i64,
}
#[derive(Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Observation {
    id: usize,
    delta: Slots,
    raw: f64,
    emitted: Option<i64>,
    feedback: i64,
}
#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Start {
    ids: Vec<usize>,
    initial: [Observation; 2],
    lottery: u64,
}
#[derive(Serialize, Deserialize)]
struct Level {
    ranking: Vec<usize>,
    lead: f64,
    predicted_value: f64,
    reliability: f64,
    chosen: Option<usize>,
    expected_gain: Option<f64>,
}
#[derive(Serialize, Deserialize)]
struct Prediction {
    levels: Vec<Level>,
    enough: bool,
}
#[derive(Serialize, Deserialize)]
struct Commit {
    lottery: u64,
    ids: Vec<usize>,
    choices: Vec<Prediction>,
    outcomes: Vec<Observation>,
}
#[derive(Serialize, Deserialize)]
struct Key {
    digest: String,
    seed: u64,
    block: usize,
    wave: usize,
    branch: String,
    condition: String,
    row: usize,
    hard: bool,
    growth: bool,
    silent: bool,
}
fn hash(b: &[u8]) -> String {
    format!("{:x}", Sha256::digest(b))
}
fn send(w: &mut impl Write, value: &impl Serialize) -> Fallible<()> {
    serde_json::to_writer(&mut *w, value)?;
    w.write_all(b"\n")?;
    w.flush()?;
    Ok(())
}
fn receive<T: serde::de::DeserializeOwned>(r: &mut impl BufRead) -> Fallible<T> {
    let mut s = String::new();
    if r.read_line(&mut s)? == 0 {
        return Err("missing reply".into());
    }
    Ok(serde_json::from_str(&s)?)
}
pub(super) fn run(args: &[String]) -> Fallible<()> {
    match args {
        [op, rest @ ..] if op == "doubt" => doubt::run(rest),
        [op, dir] if op == "margins" => report::audit::margins(Path::new(dir)),
        [op, dir] if op == "verdicts" => report::contrast::decide(Path::new(dir)),
        [op, dir] if op == "compare" => report::contrast::check(Path::new(dir)),
        [op, dir] if op == "criteria" => report::contrast::criteria(Path::new(dir)),
        [op, root, dir, seed] => {
            let waves = match op.as_str() {
                "simulate" => WAVES,
                "confirm" => [5308813, 5308814],
                "audit" => [5308831, 5308832],
                _ => return Err("expected simulate, confirm or audit".into()),
            };
            world::run(Path::new(root), Path::new(dir), seed.parse()?, waves)
        }
        [op] if op == "stream" => learn::stream(),
        [op, dir] if op == "score" => report::score(Path::new(dir)),
        [op, dir] if op == "verify" => learn::verify(Path::new(dir)),
        _ => Err(concat!(
            "experience criteria|verdicts|verify SEED_DIR | compare|margins|score RUN | ",
            "simulate|confirm|audit ROOT NEW SEED | stream"
        )
        .into()),
    }
}

#[cfg(test)]
#[path = "experience/tests.rs"]
mod tests;
