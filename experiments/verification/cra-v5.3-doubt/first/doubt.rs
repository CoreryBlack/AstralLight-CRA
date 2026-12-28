//! Counterevidence under a fixed observation budget. Truth never enters the observer.
use super::*;
use state::State;
use std::collections::BTreeSet;
use views::{Reading, View};
#[path = "doubt/environment.rs"]
mod environment;
#[path = "doubt/probe.rs"]
mod probe;
#[path = "doubt/score.rs"]
mod score;
#[path = "doubt/study.rs"]
mod study;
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
        [cmd,root] if cmd=="score"=>score::score(Path::new(root)),
        [cmd] if cmd == "stream" => trial::stream(),
        [cmd, root, seed] if cmd == "verify" => trial::verify(Path::new(root), seed),
        [cmd, base, root, seed] if cmd == "simulate" => {
            environment::run(Path::new(base), Path::new(root), seed)
        }
        [cmd, folder] if cmd == "pilot" => views::pilot(Path::new(folder)),
        [cmd, source, out] if cmd == "study" => study::run(Path::new(source), Path::new(out)),
        _ => Err("doubt pilot PREVIOUS | study HISTORY NEW | simulate BASE ROOT SEED | verify ROOT SEED | score ROOT".into()),
    }
}
