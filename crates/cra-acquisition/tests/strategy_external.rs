//! A separate teacher with no built-in task identifier or predefined seeds.
use anyhow::{Result, ensure};
use cra_acquisition::discovery::{
    Library, Oracle, Policy, Status,
    strategy::{Experience, Method},
};
use std::collections::BTreeSet;

#[derive(Clone)]
struct Teacher {
    symbols: Vec<u8>,
    rotation: u8,
    exception: Option<(u8, u8)>,
    asked: Vec<(u8, u8)>,
    first_seal: Option<usize>,
    sealed: BTreeSet<u8>,
}

impl Teacher {
    fn new(symbols: &[u8], rotation: u8) -> Self {
        Self {
            symbols: symbols.to_vec(),
            rotation,
            exception: None,
            asked: vec![],
            first_seal: None,
            sealed: BTreeSet::new(),
        }
    }
    fn answer(&self, op: u8, x: u8) -> u8 {
        let d = [x / 16, x / 4 % 4, x % 4];
        let [a, b, c] = std::array::from_fn(|i| d[(i + self.rotation as usize) % 3]);
        let value = if op == self.symbols[0] {
            16 * (3 - a) + 4 * b + a
        } else {
            16 * ((a + b) % 4) + 4 * ((c + a) % 4) + (b + c) % 4
        };
        value ^ u8::from(self.exception == Some((op, x)))
    }
}

impl Oracle for Teacher {
    fn symbols(&self) -> Vec<u8> {
        self.symbols.clone()
    }
    fn ask(&mut self, op: u8, x: u8) -> Result<u8> {
        ensure!(self.symbols.contains(&op) && !self.sealed.contains(&op));
        ensure!(x < 64 && (x / 16 + x / 4 % 4 + x % 4) % 4 != 0);
        ensure!(!self.asked.contains(&(op, x)));
        self.asked.push((op, x));
        Ok(self.answer(op, x))
    }
    fn certify(&mut self, op: u8, proposal: &[u8; 64]) -> Result<bool> {
        ensure!(self.symbols.contains(&op) && self.sealed.insert(op));
        self.first_seal.get_or_insert(self.asked.len());
        Ok((0..64).all(|x| proposal[x as usize] == self.answer(op, x)))
    }
}

#[test]
fn empty_history_preserves_v2_and_short_runs_supply_no_completion_order() -> Result<()> {
    let default = Method::default();
    let method = default.propose(&[])?.method;
    assert_eq!(method, default);
    let mut teacher = Teacher::new(&[7, 94], 0);
    let mut other = teacher.clone();
    let base = Library::default().discover(&mut teacher, 5, Policy::Active)?;
    let (report, history) = Library::default().study(&mut other, 5, &method)?;
    assert_eq!(base.proof_calls, 0);
    assert_eq!(teacher.asked, other.asked);
    assert_eq!(serde_json::to_value(base)?, serde_json::to_value(report)?);
    assert_eq!(history.overridden, 0);
    assert_eq!(history.censored, 2);
    assert_eq!(history.comparisons()[0], 0);
    Ok(())
}

fn external_schedule() -> Result<Method> {
    let default = Method::default();
    let mut episodes: Vec<Experience> = vec![];
    for (ids, rotation) in [([7, 94], 0), ([211, 0], 1)] {
        let mut teacher = Teacher::new(&ids, rotation);
        let (report, e) = Library::default().study(&mut teacher, 96, &default)?;
        assert!(
            report
                .decisions
                .iter()
                .all(|d| d.status == Status::Verified)
        );
        assert!(e.comparisons()[0] > 0);
        episodes.push(e);
    }
    let schedule = default.propose(&episodes)?.method.without_probe();
    assert_ne!(schedule, default);
    Ok(schedule)
}

#[test]
fn an_external_schedule_changes_live_actions_on_new_labels_and_coordinates() -> Result<()> {
    let schedule = external_schedule()?;
    let mut teacher = Teacher::new(&[255, 1], 2);
    let mut baseline = teacher.clone();
    let mut new_knowledge = Library::default();
    let mut old = Library::default();
    old.discover(&mut baseline, 20, Policy::Active)?;
    let (_, e) = new_knowledge.study(&mut teacher, 20, &schedule)?;
    assert_eq!(teacher.asked.len(), baseline.asked.len());
    assert_ne!(teacher.asked, baseline.asked);
    assert!(e.overridden > 0);
    assert!(old.symbols(0)?.is_empty());
    assert_eq!(new_knowledge.symbols(0)?, [255]);
    for x in 0..64 {
        assert_eq!(
            new_knowledge.infer(0, x, &[255], None)?,
            Some(teacher.answer(255, x))
        );
    }
    Ok(())
}

#[test]
fn future_answers_and_hidden_verdicts_cannot_reorder_past_questions() -> Result<()> {
    let method = external_schedule()?;
    let original = Teacher::new(&[222, 4], 2);
    // After a real verdict, subsequent questions are allowed to differ.
    // Stop both comparisons at the first submitted prediction.
    let mut reference = original.clone();
    Library::default().study(&mut reference, 20, &method)?;
    let budget = reference.first_seal.expect("first certificate");
    let mut ordinary = original.clone();
    let (report, first) = Library::default().study(&mut ordinary, budget, &method)?;
    assert!(first.overridden > 0);
    assert_eq!(report.decisions[0].status, Status::Verified);
    let mut changed = original.clone();
    let k = ordinary.asked.len() - 1;
    changed.exception = Some(ordinary.asked[k]);
    Library::default().study(&mut changed, budget, &method)?;
    assert_eq!(changed.asked[..=k], ordinary.asked);
    let mut hidden = original;
    hidden.exception = Some((222, 0));
    let mut lib = Library::default();
    let (denied, second) = lib.study(&mut hidden, budget, &method)?;
    assert_eq!(ordinary.asked, hidden.asked);
    assert_eq!(first.transcript_sha256, second.transcript_sha256);
    assert_eq!(denied.decisions[0].status, Status::Rejected);
    assert_eq!(denied.proof_calls, 1);
    assert!(lib.symbols(0)?.is_empty());
    Ok(())
}
