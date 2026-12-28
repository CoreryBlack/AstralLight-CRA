//! Symbolic metacognition only. Every branch starts with empty concept memory.
use anyhow::Result;
use cra_acquisition::discovery::{
    Library,
    strategy::{self, Book, Method},
};
use serde_json::Value;
const PUBLISHED: &[u8] =
    include_bytes!("../../../experiments/verification/cra-math-strategy-v3/methods.json");
const PANEL: &str =
    include_str!("../../../experiments/verification/cra-math-strategy-v3/fixture.json");

#[test]
fn audit_and_rollback_restore_methods_without_erasing_evidence() -> Result<()> {
    let fixture: Value = serde_json::from_str(PANEL)?;
    let mut book = Book::decode(PUBLISHED)?;
    book.audit()?;
    assert_eq!(book.cycles(), 3);
    assert_eq!(book.reviews(), 5);
    assert_eq!(book.current().fingerprint()?, fixture["final_sha256"]);
    assert!(book.current().applies(4, 68));
    assert!(!book.current().applies(4, 72));
    let (mut lib, log) = strategy::apply(&book, "mixed", 60, 72)?;
    assert_eq!(log["result"]["overrides"], 0);
    assert_eq!(lib.symbols(0)?.len(), 4);
    let old = lib.encode()?;
    book.rollback()?;
    book = Book::decode(&book.encode()?)?;
    assert_eq!(book.current().fingerprint()?, fixture["frozen_sha256"]);
    let (_, undo) = strategy::apply(&book, "mixed", 60, 72)?;
    assert_ne!(log["result"]["transcript"], undo["result"]["transcript"]);
    book.rollback()?;
    assert_eq!(
        book.current().fingerprint()?,
        fixture["cycles"][0]["method_sha256"]
    );
    book.rollback()?;
    assert!(book.rollback().is_err());
    assert_eq!(book.current(), Method::default());
    assert_eq!(book.reviews(), 5);
    assert_eq!(lib.encode()?, old);
    assert!(strategy::study_prior(&book, &mut lib, "bad", 0, 2).is_err());
    assert_eq!(lib.encode()?, old);
    Ok(())
}

#[test]
fn invalid_books_and_overlong_programs_are_refused() -> Result<()> {
    let mut data: Value = serde_json::from_slice(PUBLISHED)?;
    data["events"][0]["Reviewed"]["accepted"] = true.into();
    assert!(Book::decode(&serde_json::to_vec(&data)?).is_err());
    assert!(Book::decode(&PUBLISHED[..1000]).is_err());
    let mut program = serde_json::to_value(Book::decode(PUBLISHED)?.current())?;
    let rule = program["focus"][0].clone();
    program["focus"] = serde_json::to_value(vec![rule; 5])?;
    let bad: Method = serde_json::from_value(program)?;
    assert!(bad.propose(&[]).is_err());
    Ok(())
}

#[test]
fn frozen_program_works_on_existing_v2_concepts() -> Result<()> {
    let book = Book::decode(PUBLISHED)?;
    let mut lib = Library::default();
    let first = strategy::study_prior(&book, &mut lib, "isolated", 29, 48)?;
    assert_eq!(first["journal"]["decisions"][0]["status"], "Verified");
    let mut combined = Library::decode(&lib.encode()?)?;
    let transfer = strategy::study_prior(&book, &mut combined, "transfer", 29, 36)?;
    assert!(transfer["overrides"].as_u64().unwrap() > 0);
    assert_eq!(combined.symbols(1)?.len(), 3);
    let reader = cra_acquisition::Executor::frozen()?;
    for (chapter, ops, target) in [(0, [207, 207, 207], 11), (1, [207, 12, 138], 21)] {
        assert_eq!(combined.infer(chapter, 39, &ops, None)?, Some(target));
        assert_eq!(
            combined.infer(chapter, 39, &ops, Some(&reader))?,
            Some(target)
        );
    }
    assert_eq!(book.encode()?, PUBLISHED);
    Ok(())
}

#[test]
fn regenerate_programs_and_all_fresh_rollouts() -> Result<()> {
    let expected: Value = serde_json::from_str(PANEL)?;
    let reproduced = strategy::fixture()?;
    assert!(
        expected == reproduced,
        "reproduce strategy-fixture and compare JSON"
    );
    Ok(())
}
