//! Matched Rust neural controls. The same accepted transcript feeds ICL, retrieval
//! and one-pass continual fine-tuning. The latter needs an explicit permit.
//! Questions and retrieval keys contain no target or access to the hidden world.

use anyhow::{Result, ensure};
use serde::{Deserialize, Serialize};
use std::collections::BTreeSet;

use crate::neural::{CraBaseline, TrainingPermit};

pub const VOCAB: usize = 96;
pub const CONTEXT: usize = 192;
const BOS: u32 = 1;
const QUESTION: u32 = 2;
const ANSWER: u32 = 3;
const WORLD: u32 = 4;
const OP: u32 = 8;
const STATE: u32 = 16;
const BOOK: usize = 5;
const MAX_ROWS: usize = BOOK + 16;
const RETRIEVE: usize = 5;
const EXAMPLE_LEN: usize = 6;

#[derive(Serialize, Deserialize, Clone, Copy, Debug, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub struct Exposure {
    pub world: u8,
    pub op: u8,
    pub input: u8,
    pub output: u8,
}

/// Only complete, single-world transcripts are accepted. Each exposure counts
/// once, including rows later omitted from a retrieval prompt.
fn validate(rows: &[Exposure]) -> Result<usize> {
    ensure!(
        (BOOK..=MAX_ROWS).contains(&rows.len()),
        "expected 5..=21 observations"
    );
    let world = rows[0].world;
    ensure!(world < 2, "unknown world");
    let mut keys = BTreeSet::new();
    for (i, row) in rows.iter().enumerate() {
        ensure!(row.world == world, "mixed worlds");
        ensure!(
            row.op < 5 && row.input < 64 && row.output < 64,
            "invalid observation"
        );
        ensure!(
            i >= BOOK || row.op as usize == i,
            "expected five ordered textbook examples"
        );
        ensure!(row.input % 4 != 3, "held-out state in observations");
        ensure!(keys.insert((row.op, row.input)), "duplicate observation");
    }
    Ok(world as usize)
}

fn check_model(model: &CraBaseline) -> Result<()> {
    ensure!(
        model.vocab() == VOCAB && model.context() == CONTEXT,
        "wrong baseline profile"
    );
    Ok(())
}

fn append_question(dst: &mut Vec<u32>, world: u8, input: u8, path: &[u8]) {
    dst.extend([QUESTION, WORLD + u32::from(world), STATE + u32::from(input)]);
    dst.extend(path.iter().map(|&op| OP + u32::from(op)));
    dst.push(ANSWER);
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub enum Arm {
    Icl,
    Rag,
    /// No visible examples. Used before contact, after reset and for the
    /// weight-only readout of a fine-tuned model.
    Bare,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub struct Prediction {
    pub token: u32,
    /// None records an invalid full-vocabulary prediction. Never resample it.
    pub state: Option<u8>,
    pub prompt_tokens: usize,
    pub examples: usize,
}

fn decode(token: u32) -> Option<u8> {
    (STATE..STATE + 64)
        .contains(&token)
        .then(|| (token - STATE) as u8)
}

#[derive(Debug, Default, Clone, PartialEq, Eq, Serialize)]
pub struct Counts {
    pub cases: usize,
    pub correct: usize,
    pub invalid: usize,
    pub prompt_tokens: usize,
    pub examples: usize,
}

impl Counts {
    /// Only the scorer sees the target. Invalid tokens remain in the denominator.
    pub fn record(&mut self, prediction: &Prediction, expected: u8) -> Result<()> {
        ensure!(
            expected < 64 && prediction.token < VOCAB as u32,
            "invalid scoring input"
        );
        ensure!(
            prediction.state == decode(prediction.token),
            "token and decoded state differ"
        );
        self.cases += 1;
        self.correct += usize::from(prediction.state == Some(expected));
        self.invalid += usize::from(prediction.state.is_none());
        self.prompt_tokens += prediction.prompt_tokens;
        self.examples += prediction.examples;
        Ok(())
    }
}

/// Rank public keys only. Prefer operations in execution order, then smaller
/// Hamming distance on the three base-four coordinates, then exposure order.
fn rank(op: u8, input: u8, query: u8, path: &[u8]) -> (usize, u32) {
    let order = path
        .iter()
        .position(|&symbol| symbol == op)
        .unwrap_or(path.len());
    let mismatch = input ^ query;
    let distance = [0, 2, 4]
        .into_iter()
        .map(|i| u32::from((mismatch >> i) & 3 != 0))
        .sum();
    (order, distance)
}

#[derive(Default)]
pub struct Memory {
    context: [Vec<Exposure>; 2],
    retrieval: [Vec<Exposure>; 2],
    seen: [bool; 2],
}

impl Memory {
    /// Load the same complete observation sequence into both controls. Clearing
    /// either store does not grant another exposure budget for that world.
    pub fn ingest(&mut self, rows: &[Exposure]) -> Result<()> {
        let w = validate(rows)?;
        ensure!(!self.seen[w], "world already exposed");
        self.context[w].extend_from_slice(rows);
        self.retrieval[w].extend_from_slice(rows);
        self.seen[w] = true;
        Ok(())
    }

    pub fn clear_context(&mut self) {
        self.context = Default::default();
    }

    pub fn erase_retrieval(&mut self) {
        self.retrieval = Default::default();
    }

    /// BOS (question world input op answer output)* question world input op+ answer.
    pub fn prompt(&self, arm: Arm, world: u8, input: u8, path: &[u8]) -> Result<Vec<u32>> {
        ensure!(world < 2 && input < 64, "invalid query state");
        ensure!(
            (1..=8).contains(&path.len()) && path.iter().all(|&op| op < 5),
            "invalid query path"
        );
        let index = world as usize;
        let mut selected: Vec<&Exposure> = match arm {
            Arm::Icl => self.context[index].iter().collect(),
            Arm::Rag => self.retrieval[index].iter().collect(),
            Arm::Bare => Vec::new(),
        };
        if arm == Arm::Rag {
            selected.sort_by_key(|row| rank(row.op, row.input, input, path));
            selected.truncate(RETRIEVE);
        }
        let mut tokens = vec![BOS];
        for row in selected {
            append_question(&mut tokens, world, row.input, &[row.op]);
            tokens.push(STATE + u32::from(row.output));
        }
        append_question(&mut tokens, world, input, path);
        ensure!(tokens.len() < CONTEXT, "no room for the answer");
        Ok(tokens)
    }

    pub fn predict(
        &self,
        model: &CraBaseline,
        arm: Arm,
        world: u8,
        input: u8,
        path: &[u8],
    ) -> Result<Prediction> {
        check_model(model)?;
        let prompt = self.prompt(arm, world, input, path)?;
        let token = model.predict(&prompt)?;
        Ok(Prediction {
            token,
            state: decode(token),
            prompt_tokens: prompt.len(),
            examples: (prompt.len() - 5 - path.len()) / EXAMPLE_LEN,
        })
    }
}

/// One A transcript followed by one B transcript on the same model. The caller
/// may measure A between calls. There is no automatic replay or extra epoch.
#[derive(Default)]
pub struct Continual {
    permit: TrainingPermit,
    lr: f64,
    next_world: usize,
    previous: Option<(u64, String)>,
    failed: bool,
}

impl Continual {
    pub fn new(enabled: bool, max_steps: usize, lr: f64) -> Result<Self> {
        if !enabled {
            return Ok(Self::default());
        }
        ensure!(
            (1..=2 * MAX_ROWS).contains(&max_steps),
            "step budget outside 1..=42"
        );
        ensure!(lr.is_finite() && lr > 0., "invalid learning rate");
        Ok(Self {
            permit: TrainingPermit::new(true, max_steps as u64, max_steps)?,
            lr,
            ..Self::default()
        })
    }

    fn preflight(&self, model: &CraBaseline, rows: &[Exposure]) -> Result<()> {
        ensure!(!self.failed, "discard interrupted fine-tuning run");
        let world = validate(rows)?;
        ensure!(world == self.next_world, "expected A then B exactly once");
        let (steps, targets) = self.permit.remaining();
        ensure!(
            rows.len() <= targets && rows.len() as u64 <= steps,
            "training disabled or budget exceeded"
        );
        check_model(model)?;
        ensure!(
            model.steps().checked_add(rows.len() as u64).is_some(),
            "step count overflow"
        );
        if let Some((step, fingerprint)) = &self.previous {
            ensure!(
                model.steps() == *step && model.fingerprint() == *fingerprint,
                "model changed between worlds"
            );
        }
        Ok(())
    }

    /// One supervised answer token per observation. Preflight covers every row
    /// before any update. A backend error invalidates the run and model; callers
    /// must discard them rather than treating a partial run as a completed arm.
    pub fn apply(&mut self, model: &mut CraBaseline, rows: &[Exposure]) -> Result<usize> {
        self.preflight(model, rows)?;
        self.failed = true;
        for row in rows {
            let mut prompt = vec![BOS];
            append_question(&mut prompt, row.world, row.input, &[row.op]);
            let answer = [STATE + u32::from(row.output)];
            let expected = model.steps() + 1;
            let update = model.train_step(&mut self.permit, &prompt, &answer, self.lr)?;
            ensure!(
                update.step == expected && update.target_tokens == 1,
                "unexpected update ledger"
            );
        }
        self.previous = Some((model.steps(), model.fingerprint()));
        self.next_world += 1;
        self.failed = false;
        Ok(rows.len())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn transcript(world: u8) -> Vec<Exposure> {
        (0..21)
            .map(|i| Exposure {
                world,
                op: i % 5,
                input: i / 3 * 4 + i % 3,
                output: 63 - i - world,
            })
            .collect()
    }

    #[test]
    fn equal_visibility_distinct_reset_and_world_isolation() -> Result<()> {
        let mut memory = Memory::default();
        let a = transcript(0);
        let b = transcript(1);
        let path = [2, 4, 2, 0, 3, 1, 1, 4];
        let bare = memory.prompt(Arm::Bare, 0, 63, &path)?;
        assert_eq!(bare, [1, 2, 4, 79, 10, 12, 10, 8, 11, 9, 9, 12, 3]);
        memory.ingest(&a)?;
        let icl = memory.prompt(Arm::Icl, 0, 63, &path)?;
        let rag = memory.prompt(Arm::Rag, 0, 63, &path)?;
        assert_eq!(icl.len(), 139);
        assert_eq!(rag.len(), 43);
        assert_eq!(&icl[..7], &[1, 2, 4, 16, 8, 3, 79]);
        assert!(icl.ends_with(&bare[1..]) && rag.ends_with(&bare[1..]));
        assert_eq!(memory.prompt(Arm::Rag, 1, 63, &path)?.len(), bare.len());
        memory.ingest(&b)?;
        assert_eq!(icl, memory.prompt(Arm::Icl, 0, 63, &path)?);
        assert_eq!(rag, memory.prompt(Arm::Rag, 0, 63, &path)?);
        memory.clear_context();
        assert_eq!(bare, memory.prompt(Arm::Icl, 0, 63, &path)?);
        assert_eq!(rag, memory.prompt(Arm::Rag, 0, 63, &path)?);
        memory.erase_retrieval();
        assert_eq!(bare, memory.prompt(Arm::Rag, 0, 63, &path)?);
        assert!(memory.ingest(&a).is_err());
        Ok(())
    }

    #[test]
    fn retrieval_does_not_rank_by_output() -> Result<()> {
        let mut rows = transcript(1);
        let mut memory = Memory::default();
        memory.ingest(&rows)?;
        let one = memory.prompt(Arm::Rag, 1, 3, &[4, 2])?;
        for row in &mut rows {
            row.output = 63 - row.output;
        }
        let mut other = Memory::default();
        other.ingest(&rows)?;
        let two = other.prompt(Arm::Rag, 1, 3, &[4, 2])?;
        for i in 0..RETRIEVE {
            let start = 1 + i * EXAMPLE_LEN;
            assert_eq!(one[start..start + 5], two[start..start + 5]);
            assert_ne!(one[start + 5], two[start + 5]);
        }
        assert_eq!(one[4], OP + 4);
        assert!(rank(4, 2, 3, &[4]) < rank(4, 4, 3, &[4]));
        Ok(())
    }

    #[test]
    fn invalid_observations_leave_no_partial_memory() -> Result<()> {
        let mut memory = Memory::default();
        let a = transcript(0);
        for (index, replacement) in [
            (0, a[1]),
            (20, Exposure { world: 1, ..a[20] }),
            (20, Exposure { input: 63, ..a[20] }),
            (
                20,
                Exposure {
                    output: 64,
                    ..a[20]
                },
            ),
            (20, Exposure { op: 5, ..a[20] }),
            (20, a[0]),
        ] {
            let mut bad = a.clone();
            bad[index] = replacement;
            assert!(memory.ingest(&bad).is_err());
            for arm in [Arm::Icl, Arm::Rag] {
                assert_eq!(memory.prompt(arm, 0, 7, &[1])?.len(), 6);
            }
        }
        assert!(memory.ingest(&[]).is_err());
        assert!(memory.ingest(&a[..4]).is_err());
        assert!(memory.ingest(&[a.clone(), vec![a[0]]].concat()).is_err());
        memory.ingest(&a)?;
        for (world, state, path) in [
            (2, 1, vec![0]),
            (1, 64, vec![0]),
            (0, 1, vec![]),
            (0, 1, vec![5]),
            (0, 1, vec![0; 9]),
        ] {
            assert!(memory.prompt(Arm::Icl, world, state, &path).is_err());
        }
        Ok(())
    }

    #[test]
    fn invalid_outputs_stay_in_denominator() -> Result<()> {
        let mut counts = Counts::default();
        for token in 0..VOCAB as u32 {
            counts.record(
                &Prediction {
                    token,
                    state: decode(token),
                    prompt_tokens: 6,
                    examples: 0,
                },
                63,
            )?;
        }
        assert_eq!((counts.cases, counts.invalid, counts.correct), (96, 32, 1));
        Ok(())
    }

    #[test]
    fn read_only_forward_and_preflight_never_apply_updates() -> Result<()> {
        let model = CraBaseline::new(VOCAB, CONTEXT, 31)?;
        let before = model.fingerprint();
        let mut memory = Memory::default();
        let rows = transcript(0);
        memory.ingest(&rows[..BOOK])?;
        for arm in [Arm::Bare, Arm::Icl, Arm::Rag] {
            let raw = model.predict(&memory.prompt(arm, 0, 7, &[0, 3])?)?;
            let y = memory.predict(&model, arm, 0, 7, &[0, 3])?;
            assert_eq!((y.token, y.state), (raw, decode(raw)));
            assert_eq!(y.examples, if arm == Arm::Bare { 0 } else { BOOK });
        }
        assert!(Continual::default().preflight(&model, &rows).is_err());
        assert!(
            Continual::new(false, 42, 0.001)?
                .preflight(&model, &rows)
                .is_err()
        );
        assert!(Continual::new(true, 43, 0.001).is_err());
        assert!(Continual::new(true, 42, f64::NAN).is_err());
        assert!(
            Continual::new(true, 20, 0.001)?
                .preflight(&model, &rows)
                .is_err()
        );
        let controls = Continual::new(true, 42, 0.001)?;
        assert!(controls.preflight(&model, &transcript(1)).is_err());
        controls.preflight(&model, &rows)?;
        assert_eq!(model.steps(), 0);
        assert_eq!(model.fingerprint(), before);
        Ok(())
    }
}
