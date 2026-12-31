//! V5.2. Only the producer can load weights. The blind reader takes stdin.
//! Class names and the correspondence between clusters and causes are confined
//! to the experimental environment and the scorer.
use super::*;
#[path = "blind/observer.rs"]
mod observer;
#[path = "blind/score.rs"]
mod score;
#[path = "blind/world.rs"]
mod world;

const WINDOW: usize = 8;
const SEEDS: [u64; 3] = [11, 23, 37];
const K: usize = 5;
const BLOCKS_PER_SEED: usize = 2 * 2 * 4 * 8;
const ROWS: usize = BLOCKS_PER_SEED * K;

#[derive(Serialize, Deserialize, Clone, Debug, PartialEq)]
#[serde(deny_unknown_fields)]
struct Write {
    scale: f32,
    codes: [i8; 32],
}
#[derive(Serialize, Deserialize, Clone, Debug, PartialEq)]
#[serde(deny_unknown_fields)]
struct Observation {
    raw: f64,
    emitted: Option<i64>,
    observed: i64,
    write: Write,
    probes: [Write; 3],
}
#[derive(Serialize, Deserialize, Clone, Debug)]
#[serde(deny_unknown_fields)]
struct Window {
    pairs: [[Observation; 2]; WINDOW],
}

#[derive(Serialize, Deserialize, Clone)]
struct Truth {
    digest: String,
    block: usize,
    seed: u64,
    branch: String,
    domain: String,
    condition: String,
    inputs: Vec<Key>,
    intervention: serde_json::Value,
    correct: [usize; 2],
    modified_answers: usize,
    changed_receipts: usize,
}
pub(super) fn run(args: &[String]) -> Fallible<()> {
    match args {
        [c, root, snaps, new] if c == "make" => {
            world::generate(Path::new(root), Path::new(snaps), Path::new(new), 0)
        }
        [c, root, snaps, new, n] if c == "panel" => world::generate(
            Path::new(root),
            Path::new(snaps),
            Path::new(new),
            n.parse()?,
        ),
        [c] if c == "infer" || c == "infer-own" => observer::run(c == "infer-own"),
        [c, dir, pred] if c == "score" || c == "score-own" => {
            score::run(Path::new(dir), Path::new(pred), c == "score-own", None)
        }
        [c, dir, pred, source, prior, n] if c == "compare" || c == "compare-own" => score::run(
            Path::new(dir),
            Path::new(pred),
            c == "compare-own",
            Some((Path::new(source), Path::new(prior), n.parse()?)),
        ),
        _ => Err(concat!(
            "trace blind make BASELINE V51_SNAPSHOTS NEW | ",
            "panel BASELINE V51_SNAPSHOTS NEW SMALL | infer[-own] < observations | ",
            "score[-own] TRIAL PREDICTIONS | compare[-own] PANEL PREDICTIONS TRIAL ORIGINAL SMALL"
        )
        .into()),
    }
}
