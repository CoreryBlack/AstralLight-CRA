//! Counterevidence under a fixed observation budget. Truth never enters the observer.
use super::*;
use state::State;
use std::collections::BTreeSet;
use views::{Reading, View};
#[path = "doubt/arbitrate.rs"]
mod arbitrate;
#[path = "doubt/environment.rs"]
mod environment;
#[path = "doubt/inspect.rs"]
mod inspect;
#[path = "doubt/probe.rs"]
mod probe;
#[path = "doubt/recall.rs"]
mod recall;
#[path = "doubt/score.rs"]
mod score;
#[path = "doubt/study.rs"]
mod study;
#[cfg(test)]
#[path = "doubt/tests.rs"]
mod tests;
#[path = "doubt/trial.rs"]
mod trial;
#[path = "doubt/views.rs"]
mod views;

fn lines<T: serde::de::DeserializeOwned>(file: &Path) -> Fallible<Vec<T>> {
    BufReader::new(fs::File::open(file)?)
        .lines()
        .map(|l| Ok(serde_json::from_str(&l?)?))
        .collect()
}
fn save(path: &Path, data: &impl Serialize) -> Fallible<()> {
    let mut file = fs::File::create_new(path)?;
    send(&mut file, data)
}
pub(super) fn run(args: &[String]) -> Fallible<()> {
    match args {
        [cmd, rest @ ..] if cmd == "recall" => recall::run(rest),
        [cmd, base, root, seed] if cmd == "fresh" || cmd == "confirm-memory" => {
            environment::generate(
                Path::new(base),
                Path::new(root),
                seed,
                false,
                if cmd == "fresh" { 1 } else { 2 },
            )
        }
        [cmd, root] if cmd == "inspect" => inspect::inspect(Path::new(root)),
        [cmd, root] if cmd == "score" || cmd == "review" => {
            score::score(Path::new(root), cmd == "review")
        }
        [cmd, root, seed] if cmd == "schedule" => arbitrate::run(Path::new(root), seed),
        [cmd] if cmd == "stream" => trial::stream(),
        [cmd, root, seed] if cmd == "verify" || cmd == "recheck" => {
            trial::verify(Path::new(root), seed, cmd == "recheck")
        }
        [cmd, base, root, seed] if cmd == "simulate" || cmd == "repeat" => {
            environment::run(Path::new(base), Path::new(root), seed, cmd == "repeat")
        }
        [cmd, folder] if cmd == "pilot" => views::pilot(Path::new(folder)),
        [cmd, source, out] if cmd == "study" => study::run(Path::new(source), Path::new(out)),
        _ => Err(concat!(
            "doubt pilot PREVIOUS | study HISTORY NEW | simulate|repeat BASE ROOT SEED | ",
            "schedule|verify|recheck ROOT SEED | score|review|inspect ROOT"
        )
        .into()),
    }
}
