//! An external examiner using only the public discovery API. Neither table is
//! a permutation. In particular, the three-valued binary table is asymmetric.
use anyhow::{Result, ensure};
use cra_acquisition::{
    Executor,
    discovery::{Library, Oracle, Policy},
};

const PAIRS: [[u8; 4]; 4] = [[0, 1, 0, 2], [2, 1, 2, 0], [0, 2, 1, 0], [1, 0, 2, 1]];
const SINGLE: [u8; 4] = [3, 1, 1, 0];

fn first(x: u8) -> u8 {
    let (a, b, c) = (x as usize / 16, x as usize / 4 % 4, x as usize % 4);
    PAIRS[a][b] * 16 + SINGLE[c] * 4 + b as u8
}

fn second(x: u8) -> u8 {
    let (a, b, c) = (x as usize / 16, x as usize / 4 % 4, x as usize % 4);
    let renamed = [3, 0, 2][PAIRS[c][b] as usize];
    (3 - SINGLE[a]) * 16 + c as u8 * 4 + renamed
}

struct Outside {
    symbol: u8,
    rule: fn(u8) -> u8,
    asked: u64,
    submitted: bool,
}

impl Oracle for Outside {
    fn symbols(&self) -> Vec<u8> {
        vec![self.symbol]
    }

    fn ask(&mut self, op: u8, x: u8) -> Result<u8> {
        ensure!(!self.submitted && op == self.symbol && x < 64);
        ensure!((x / 16 + x / 4 % 4 + x % 4) % 4 != 0, "held-out query");
        ensure!(self.asked & (1_u64 << x) == 0, "duplicate query");
        self.asked |= 1_u64 << x;
        Ok((self.rule)(x))
    }

    fn certify(&mut self, op: u8, prediction: &[u8; 64]) -> Result<bool> {
        ensure!(!self.submitted && op == self.symbol);
        self.submitted = true;
        Ok((0..64).all(|x| prediction[x as usize] == (self.rule)(x)))
    }
}

fn acquire(library: &mut Library, symbol: u8, rule: fn(u8) -> u8) -> Result<()> {
    let mut examiner = Outside {
        symbol,
        rule,
        asked: 0,
        submitted: false,
    };
    let chapter = library.chapters();
    library.discover(&mut examiner, 48, Policy::Active)?;
    assert!(examiner.submitted && examiner.asked != 0);
    assert_eq!(library.symbols(chapter)?, [symbol]);
    Ok(())
}

#[test]
fn irregular_partitions_survive_argument_and_label_changes() -> Result<()> {
    let mut initial = Library::default();
    acquire(&mut initial, 255, first)?;
    let concepts = initial.concept_count();
    assert!(concepts > 0);
    let mut resumed = Library::decode(&initial.encode()?)?;
    acquire(&mut resumed, 0, second)?;
    assert_eq!(resumed.concept_count(), concepts);

    let loaded = Library::decode(&resumed.encode()?)?;
    let reader = Executor::frozen()?;
    for (chapter, op, rule) in [(0, 255, first as fn(u8) -> u8), (1, 0, second)] {
        for x in 0..64 {
            for engine in [None, Some(&reader)] {
                assert_eq!(loaded.infer(chapter, x, &[op], engine)?, Some(rule(x)));
                assert_eq!(
                    loaded.infer(chapter, x, &[op, op], engine)?,
                    Some(rule(rule(x)))
                );
            }
        }
        assert_eq!(loaded.infer(1 - chapter, 9, &[op], None)?, None);
    }
    Ok(())
}

// The examiner alone knows the arithmetic. b is added to the two-digit
// base-four number (c,a), wrapping at 16. There is no carry label.
fn register(x: u8) -> u8 {
    let (a, b, c) = (x / 16, x / 4 % 4, x % 4);
    b * 16 + (4 * c + a + b) % 16
}

fn expose_carry(x: u8) -> u8 {
    let (a, b, c) = (x / 16, x / 4 % 4, x % 4);
    c * 16 + a + b
}

fn subtract(x: u8) -> u8 {
    let (a, b, c) = (x / 16, x / 4 % 4, x % 4);
    b * 16 + (4 * c + a + 16 - b) % 16
}
fn expose_borrow(x: u8) -> u8 {
    let (a, b, c) = (x / 16, x / 4 % 4, x % 4);
    c * 16 + 4 * u8::from(a < b) + (a + 4 - b) % 4
}
fn product(x: u8) -> u8 {
    let (a, b, c) = (x / 16, x / 4 % 4, x % 4);
    b * 16 + (4 * c + a * b) % 16
}
fn expose_product(x: u8) -> u8 {
    let (a, b, c) = (x / 16, x / 4 % 4, x % 4);
    c * 16 + a * b
}

fn arithmetic(first: fn(u8) -> u8, second: fn(u8) -> u8) -> Result<()> {
    let mut lib = Library::default();
    for (symbol, rule) in [(97, first), (18, second)] {
        let mut exam = Outside {
            symbol,
            rule,
            asked: 0,
            submitted: false,
        };
        let mut roots = lib.clone();
        let mut control = Outside {
            symbol,
            rule,
            asked: 0,
            submitted: false,
        };
        let r = lib.discover(&mut exam, 48, Policy::Active)?;
        println!("active {:?}", r.decisions);
        assert_eq!(lib.symbols(r.chapter)?, [symbol]);
        if r.chapter == 0 {
            assert_eq!(r.decisions[0].latent_outputs, 1)
        } else {
            let counter = roots.discover(&mut control, r.probes.len(), Policy::Roots)?;
            println!("roots {:?}", counter.decisions);
            assert!(roots.symbols(1)?.is_empty());
            assert!(r.decisions[0].reused_outputs >= 2);
            assert_eq!(r.decisions[0].new_concepts, 0);
        }
        lib = Library::decode(&lib.encode()?)?;
    }
    let reader = Executor::frozen()?;
    let mut internal = vec![];
    for x in 0..64 {
        let trace = lib.intermediates(0, 97, 1, x)?;
        assert_eq!(trace.len(), 1);
        internal.push(trace[0]);
        assert_eq!(lib.infer(0, x, &[97], Some(&reader))?, Some(first(x)));
        assert_eq!(lib.infer(1, x, &[18], Some(&reader))?, Some(second(x)));
    }
    for x in 0..64 {
        for y in 0..64 {
            assert_eq!(
                internal[x as usize] == internal[y as usize],
                second(x) / 4 % 4 == second(y) / 4 % 4
            );
        }
    }
    Ok(())
}

#[test]
fn unlabelled_carry_is_reusable_as_a_result() -> Result<()> {
    arithmetic(register, expose_carry)
}
#[test]
fn unlabelled_borrow_is_reusable_as_a_result() -> Result<()> {
    arithmetic(subtract, expose_borrow)
}
#[test]
fn a_single_unobservable_product_cell_blocks_consolidation() -> Result<()> {
    // (3,3) is the only pair producing a high digit of two. Its column
    // context c=2 is excluded by the public mask, so two possible worlds
    // differ there without changing a single accessible observation.
    fn other(x: u8) -> u8 {
        if x == 62 { product(x) ^ 4 } else { product(x) }
    }
    let mut lib = Library::default();
    let mut exam = Outside {
        symbol: 97,
        rule: product,
        asked: 0,
        submitted: false,
    };
    let report = lib.discover(&mut exam, 48, Policy::Active)?;
    println!("unresolved {:?}", report.decisions);
    assert_eq!(report.probes.len(), 48);
    assert!(report.probes.iter().all(|p| other(p.input) == p.output));
    assert_ne!(other(62), product(62));
    assert_eq!(report.decisions[0].unresolved_private_inputs[1], [62]);
    assert_eq!(report.proof_calls, 0);
    assert_eq!(lib.concept_count(), 0);
    assert!(lib.symbols(0)?.is_empty());
    // A different task exposing the ordinary single-digit product is
    // identifiable. This must not silently backfill the unknown chapter.
    acquire(&mut lib, 18, expose_product)?;
    for x in 0..64 {
        assert_eq!(lib.infer(1, x, &[18], None)?, Some(expose_product(x)));
        assert_eq!(lib.infer(0, x, &[97], None)?, None);
    }
    Ok(())
}
