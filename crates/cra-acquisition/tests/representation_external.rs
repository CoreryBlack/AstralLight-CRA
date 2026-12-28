//! Independent examiner with two noncontiguous input groups. No built-in
//! generator or knowledge of a task's latent digits is available to History.
use anyhow::{Result, ensure};
use cra_acquisition::{
    Executor,
    discovery::{
        Oracle,
        representation::{History, Memory, Status},
        strategy::Environment,
    },
};
use sha2::{Digest, Sha256};
use std::array;

const SYMBOL: u8 = 239;
const BUDGET: usize = 6;

// An arbitrary permutation for each (b,c). The final output-channel
// rotation further changes the names. These maps stay fixed across tasks.
const MAPS: [[u8; 4]; 16] = [
    [3, 2, 0, 1],
    [2, 3, 1, 0],
    [3, 1, 0, 2],
    [0, 2, 1, 3],
    [2, 3, 1, 0],
    [3, 0, 2, 1],
    [0, 2, 1, 3],
    [1, 3, 0, 2],
    [2, 1, 3, 0],
    [1, 0, 3, 2],
    [3, 0, 1, 2],
    [1, 0, 2, 3],
    [3, 0, 1, 2],
    [2, 0, 3, 1],
    [1, 2, 3, 0],
    [2, 0, 3, 1],
];

#[derive(Clone)]
struct Examiner {
    table: [u8; 64],
    budget: usize,
    seen: u64,
    verdict: Option<bool>,
}

impl Examiner {
    fn new(seed: usize, budget: usize) -> Self {
        // An odd multiplier permutes all 4^6 assignments. None of these
        // six digits is supplied to the learner as an observation.
        let code = (1499 * seed + 2994) % 4096;
        let roots: [usize; 6] = array::from_fn(|i| (code >> (2 * i)) & 3);
        let table = array::from_fn(|x| {
            let group = (x / 16) % 2;
            let row = MAPS[x % 16];
            (0..3).fold(0u8, |acc, i| {
                let value = row[roots[3 * group + i]];
                4 * acc + (value + i as u8) % 4
            })
        });
        Self {
            table,
            budget,
            seen: 0,
            verdict: None,
        }
    }
}

impl Oracle for Examiner {
    fn symbols(&self) -> Vec<u8> {
        vec![SYMBOL]
    }
    fn ask(&mut self, op: u8, x: u8) -> Result<u8> {
        ensure!(op == SYMBOL && self.verdict.is_none());
        ensure!(x < 64 && (x / 16 + x / 4 % 4 + x % 4) % 4 != 0);
        ensure!(self.seen & (1u64 << x) == 0 && self.counts().0 < self.budget);
        self.seen |= 1u64 << x;
        Ok(self.table[x as usize])
    }
    fn certify(&mut self, op: u8, prediction: &[u8; 64]) -> Result<bool> {
        ensure!(op == SYMBOL && self.verdict.is_none());
        let correct = *prediction == self.table;
        self.verdict = Some(correct);
        Ok(correct)
    }
}

impl Environment for Examiner {
    fn components(&self) -> Vec<String> {
        vec![self.identity()]
    }
    fn identity(&self) -> String {
        format!("{:x}", Sha256::digest(self.table))
    }
    fn counts(&self) -> (usize, usize) {
        (
            self.seen.count_ones() as usize,
            usize::from(self.verdict.is_some()),
        )
    }
}

#[test]
fn parity_partition_transfers_to_a_fresh_six_digit_assignment() -> Result<()> {
    let mut history = History::new()?;
    let mut defects = 0;
    for seed in 0..40 {
        let mut task = Examiner::new(seed, 48);
        defects += usize::from(history.record(&mut task)?);
    }
    assert!(defects > 20);
    let rep = history.propose().expect("supported by public observations");
    assert_eq!(rep.slots(), 6);
    let validation: Vec<_> = (40..52)
        .map(|seed| (Examiner::new(seed, BUDGET), BUDGET))
        .collect();
    let archive = history.review(&validation)?;
    assert_eq!(archive.active().map(|model| model.slots()), Some(6));

    let mut task = Examiner::new(52, BUDGET);
    let mut m = Memory::default();
    let short = m.acquire(&mut task.clone(), BUDGET - 1, &archive)?;
    assert_eq!(short.status, Status::Budget);
    assert_eq!(short.submissions, 0);
    assert_eq!(m.chapters(), 0);
    let report = m.acquire(&mut task, BUDGET, &archive)?;
    assert_eq!(report.status, Status::Verified);
    assert_eq!(report.initialized, 6);
    assert_eq!(report.challenges, 4);
    assert_eq!(report.commitment, short.commitment);
    assert!(report.commitment.is_some());
    for (i, probe) in report.probes.iter().enumerate() {
        assert_eq!(probe.challenge, i >= 2);
        if probe.challenge {
            let y = probe.observed;
            assert_eq!(probe.before, [Some(y / 16), Some(y / 4 % 4), Some(y % 4)]);
        }
    }
    assert_eq!(task.counts(), (6, 1));
    assert_eq!(task.verdict, Some(true));
    let m = Memory::decode(&m.encode()?)?;
    let reader = Executor::frozen()?;
    for x in 0..64 {
        let expected = Some(task.table[x as usize]);
        assert_eq!(m.infer(0, x, None)?, expected);
        assert_eq!(m.infer(0, x, Some(&reader))?, expected);
    }
    Ok(())
}
