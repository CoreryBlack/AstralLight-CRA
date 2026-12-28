//! Run with cargo run -p cra-acquisition --example within_ten
//! The examiner supplies unit transitions. The host supplies repetition.
use anyhow::{Result, ensure};
use cra_acquisition::{
    Executor,
    discovery::{Library, Oracle, Policy, public},
};
use serde_json::json;
use std::collections::BTreeSet;

#[derive(Default)]
struct Examiner {
    asked: BTreeSet<(u8, u8)>,
    sealed: BTreeSet<u8>,
}

// The high digit is irrelevant, so every pair of low digits has public
// witnesses. Scored paths always stay in 0..=10, away from wraparound.
fn label(op: u8, x: u8) -> u8 {
    (x + if op == 1 { 1 } else { 15 }) % 16
}
impl Oracle for Examiner {
    fn symbols(&self) -> Vec<u8> {
        vec![1, 2]
    }
    fn ask(&mut self, op: u8, x: u8) -> Result<u8> {
        ensure!(
            self.symbols().contains(&op)
                && public(x)
                && !self.sealed.contains(&op)
                && self.asked.insert((op, x))
        );
        Ok(label(op, x))
    }
    fn certify(&mut self, op: u8, p: &[u8; 64]) -> Result<bool> {
        ensure!(self.symbols().contains(&op) && self.sealed.insert(op));
        Ok((0..64).all(|x| p[x as usize] == label(op, x)))
    }
}

fn main() -> Result<()> {
    let mut lib = Library::default();
    let log = lib.discover(&mut Examiner::default(), 96, Policy::Active)?;
    ensure!(lib.symbols(0)? == [1, 2], "{:?}", log.decisions);
    let lib = Library::decode(&lib.encode()?)?;
    let reader = Executor::frozen()?;
    let mut paths = vec![];
    for op in [1, 2] {
        for start in 0..=10u8 {
            let limit = if op == 1 { 10 - start } else { start };
            let mut path = vec![start];
            for n in 1..=limit {
                let ops = vec![op; n as usize];
                let expected = if op == 1 { start + n } else { start - n };
                let symbolic = lib.infer(0, start, &ops, None)?;
                let frozen = lib.infer(0, start, &ops, Some(&reader))?;
                ensure!(symbolic == Some(expected) && frozen == symbolic);
                path.push(frozen.unwrap());
            }
            paths.push(path);
        }
    }
    println!(
        "{}",
        json!({"paths":paths,"questions":log.probes.len(),"decisions":log.decisions,"optimizer_steps":0})
    );
    Ok(())
}
