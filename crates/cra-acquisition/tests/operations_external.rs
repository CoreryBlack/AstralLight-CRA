//! Independent V4 examiner. Only one opaque symbol is available, so a change
//! in live questions cannot be explained by V3 choosing a different symbol.
use anyhow::{Result, ensure};
use cra_acquisition::discovery::{
    Library, Oracle, Status,
    operations::{Archive, End},
    strategy::Book,
};
use std::path::Path;

const SYMBOL: u8 = 243;
const BUDGET: usize = 48;

#[derive(Default)]
struct Examiner {
    exception: bool,
    transcript: Vec<(u8, u8)>,
    submitted: Option<[u8; 64]>,
}

impl Examiner {
    fn answer(&self, x: u8) -> u8 {
        let (a, b, c) = (x / 16, x / 4 % 4, x % 4);
        // Each coordinate depends on a different pair of inputs.
        let result = 16 * ((a + b) % 4) + 4 * ((b + 4 - c) % 4) + (a ^ c);
        result ^ u8::from(self.exception && x == 0)
    }
}

impl Oracle for Examiner {
    fn symbols(&self) -> Vec<u8> {
        vec![SYMBOL]
    }

    fn ask(&mut self, op: u8, x: u8) -> Result<u8> {
        ensure!(op == SYMBOL && self.submitted.is_none());
        ensure!(x < 64 && (x / 16 + x / 4 % 4 + x % 4) % 4 != 0);
        ensure!(self.transcript.len() < BUDGET);
        ensure!(self.transcript.iter().all(|&(old, _)| x != old));
        let answer = self.answer(x);
        self.transcript.push((x, answer));
        Ok(answer)
    }

    fn certify(&mut self, op: u8, proposal: &[u8; 64]) -> Result<bool> {
        ensure!(op == SYMBOL && self.submitted.is_none());
        self.submitted = Some(*proposal);
        Ok((0..64).all(|x| self.answer(x) == proposal[x as usize]))
    }
}

fn archives() -> Result<(Book, Archive)> {
    let book = Book::decode(include_bytes!(
        "../../../experiments/verification/cra-math-strategy-v3/methods.json"
    ))?;
    let path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../experiments/verification/cra-math-operations-v4/operations.json");
    Ok((book, Archive::load(&path)?))
}

#[test]
fn a_completed_plan_changes_live_questions_and_revocation_restores_v3() -> Result<()> {
    let (book, mut archive) = archives()?;
    let mut control = Examiner::default();
    let mut old = Library::default();
    let (baseline, _) = old.study(&mut control, BUDGET, &book.current())?;
    let mut teacher = Examiner::default();
    let mut lib = Library::default();
    let (report, audit) = lib.experiment(&mut teacher, BUDGET, &book, &archive)?;
    assert_eq!(report.decisions[0].status, Status::Verified);
    assert_eq!(report.proof_calls, 1);
    assert_eq!(report.probes.len(), teacher.transcript.len());
    assert!(audit.counts.changed > 0 && audit.counts.completed > 0);
    assert_ne!(teacher.transcript, control.transcript);
    let actual: Vec<_> = teacher.transcript.iter().map(|&(x, _)| x).collect();
    let completed = audit
        .attempts
        .iter()
        .find(|a| a.outcome == End::Completed)
        .unwrap();
    assert_eq!(completed.symbol, SYMBOL);
    assert_eq!(completed.executed, completed.inputs.len());
    assert_eq!(
        &actual[completed.start..][..completed.executed],
        completed.inputs.as_slice()
    );
    for x in 0..64 {
        assert_eq!(lib.infer(0, x, &[SYMBOL], None)?, Some(teacher.answer(x)));
    }

    archive.revoke()?;
    let mut restored = Library::default();
    let mut replay = Examiner::default();
    let (rolled_back, disabled) = restored.experiment(&mut replay, BUDGET, &book, &archive)?;
    assert!(disabled.attempts.is_empty());
    assert_eq!(disabled.counts.actions, 0);
    assert_eq!(replay.transcript, control.transcript);
    assert_eq!(replay.submitted, control.submitted);
    assert_eq!(
        serde_json::to_value(rolled_back)?,
        serde_json::to_value(baseline)?
    );
    assert_eq!(restored, old);
    Ok(())
}

#[test]
fn hidden_exception_does_not_change_public_plan_or_publish_a_binding() -> Result<()> {
    let (book, archive) = archives()?;
    let mut normal = Examiner::default();
    let mut trap = Examiner {
        exception: true,
        ..Default::default()
    };
    let (ok, plan) = Library::default().experiment(&mut normal, BUDGET, &book, &archive)?;
    let mut rejected = Library::default();
    let (failed, same_plan) = rejected.experiment(&mut trap, BUDGET, &book, &archive)?;
    assert_eq!(ok.decisions[0].status, Status::Verified);
    assert_eq!(normal.transcript, trap.transcript);
    assert_eq!(normal.submitted, trap.submitted);
    assert_eq!(
        serde_json::to_value(plan)?,
        serde_json::to_value(same_plan)?
    );
    assert_eq!(failed.proof_calls, 1);
    assert_eq!(failed.decisions[0].status, Status::Rejected);
    assert!(rejected.symbols(0)?.is_empty());
    assert_eq!(rejected.concept_count(), 0);
    assert_eq!(rejected.infer(0, 0, &[SYMBOL], None)?, None);
    Ok(())
}
