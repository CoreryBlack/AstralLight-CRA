use super::*;

#[test]
fn blind_transfer_and_reference_order() -> Result<()> {
    let v = fixture()?;
    for (k, answer, n) in [("A", "26", 9), ("B", "70", 9), ("C", "46", 1)] {
        let row = &v["unseen"][k];
        assert_eq!(row["verified"], 128);
        assert_eq!(row["matched_plan"], 128);
        assert_eq!(row["remaining"], n);
        assert_eq!(row["diagnostic"]["execution"]["answer"], answer);
    }
    let e = &v["unseen"]["A"]["example"]["execution"];
    assert_eq!(e["writes"], serde_json::json!(["5", "15", "17"]));
    for (i, (l, r)) in [(3, 4), (2, 5), (1, 6)].into_iter().enumerate() {
        assert_eq!(e["plan"][i]["left"], l);
        assert_eq!(e["plan"][i]["right"], r);
        assert_eq!(e["plan"][i]["dest"], 5 + i);
    }
    Ok(())
}
#[test]
fn guards_and_exact_arithmetic() -> Result<()> {
    for q in [
        "",
        "()",
        "1 2",
        "2(3)",
        "(3+1",
        "3++2",
        "1000000",
        "5/0",
        &"(".repeat(33),
    ] {
        assert!(World::A.answer(q).is_err());
    }
    assert_eq!(World::A.answer("(1-2)÷3")?, Number::ratio(-1, 3)?);
    Ok(())
}
#[test]
fn failed_validation_and_no_drift_preserve_controller() -> Result<()> {
    struct Incorrect;
    impl Teacher for Incorrect {
        fn answer(&mut self, q: &str) -> Result<Number> {
            if CHECKS.contains(&q) {
                return Ok(Number::integer(99999));
            }
            World::B.answer(q)
        }
    }
    let mut m = Memory::default();
    assert!(m.study("x", &mut World::A, 0)?.exhausted);
    assert!(m.solve("x", "1+2").is_err());
    assert!(m.study("x", &mut World::A, 16)?.approved);
    let mut bytes = m.encode()?;
    for result in [
        revise(&mut m, "x", &mut World::A)?,
        revise(&mut m, "x", &mut Incorrect)?,
    ] {
        assert_eq!(result["changed"], false);
    }
    assert_eq!(m.encode()?, bytes);
    bytes[20] ^= 1;
    assert!(Memory::decode(&bytes).is_err());
    Ok(())
}
#[test]
fn alternative_convention() -> Result<()> {
    struct Flat;
    impl Teacher for Flat {
        fn answer(&mut self, q: &str) -> Result<Number> {
            World::A.answer(&q.replace(['(', ')'], ""))
        }
    }
    let mut m = Memory::default();
    assert!(m.study("A", &mut Flat, 16)?.approved);
    let s = m.solve("A", "(3+4)*5")?;
    assert!(!s.representative.respect_groups);
    assert_eq!(s.execution.answer, Number::integer(23));
    Ok(())
}
