//! Reference semantics live on the examiner side. No hypothesis evaluator or
//! model is used to produce the book, feedback, certificates or exam answers.
use crate::baselines::Exposure;
use anyhow::{Result, ensure};
use cra_general::rng::SplitMix64;

type Table = [u8; 64];

/// The learning algorithm only gets these events. In particular, it receives
/// neither the generator seed nor a function for answering arbitrary words.
pub(crate) trait Dialogue {
    fn audit(&mut self, op: u8, previous: &Table) -> Result<bool>;
    fn examples(&self) -> [Exposure; 5];
    fn ask(&mut self, op: u8, input: u8) -> Result<Exposure>;
    fn check(&mut self, op: u8, claim: &Table) -> Result<bool>;
}

pub struct World {
    id: u8,
    tables: [Table; 5],
    derived: [[usize; 2]; 2],
}

impl World {
    /// Deliberately constructed transfer control, separate from the seed panel.
    /// B repackages the level transformation of A's first theorem under an
    /// unknown coordinate permutation. The learner receives neither this code
    /// nor the index of the target primitive.
    pub(crate) fn transfer_pair() -> Result<[World; 2]> {
        let mut a = Self::new(0, 17)?;
        for (i, map) in [[1, 0, 2, 3], [0, 2, 1, 3]].into_iter().enumerate() {
            a.tables[i] =
                std::array::from_fn(|x| map[x >> 4] * 16 + map[(x >> 2) & 3] * 4 + map[x & 3]);
        }
        a.derived = [[0, 1], [3, 2]];
        a.propagate();
        let mut b = Self::new(1, 29)?;
        b.tables[0] = std::array::from_fn(|x| {
            let y = a.tables[3][x];
            (y % 4) * 16 + y / 4
        });
        b.derived = [[0, 1], [3, 0]];
        b.propagate();
        Ok([a, b])
    }
    pub fn new(id: u8, seed: u64) -> Result<Self> {
        ensure!(id < 2, "unknown world");
        let mut rng = SplitMix64::new(seed);
        // Construct by moving each source to its destination. The candidate
        // evaluator instead selects a source for each output coordinate.
        const LEVELS: [[u8; 4]; 7] = [
            [0, 1, 2, 3],
            [3, 2, 1, 0],
            [1, 0, 2, 3],
            [0, 2, 1, 3],
            [0, 1, 3, 2],
            [1, 2, 3, 3],
            [0, 0, 1, 2],
        ];
        let mut tables = [[0; 64]; 5];
        for slot in 0..3 {
            loop {
                let mut place = [1, 4, 16];
                place.swap(2, (rng.next_u64() % 3) as usize);
                place.swap(1, (rng.next_u64() % 2) as usize);
                let map = LEVELS[(rng.next_u64() % 7) as usize];
                let table = std::array::from_fn(|x| {
                    map[x >> 4] * place[0] + map[(x >> 2) & 3] * place[1] + map[x & 3] * place[2]
                });
                if !tables[..slot].contains(&table) && (0..64).any(|i| table[i] != i as u8) {
                    tables[slot] = table;
                    break;
                }
            }
        }
        let mut pair = [rng.next_u64() as usize % 3, 0];
        pair[1] = (pair[0] + 1 + rng.next_u64() as usize % 2) % 3;
        let mut nested = [3, rng.next_u64() as usize % 3];
        if rng.next_u64() % 2 == 1 {
            nested.swap(0, 1);
        }
        let mut this = Self {
            id,
            tables,
            derived: [pair, nested],
        };
        this.propagate();
        Ok(this)
    }

    fn propagate(&mut self) {
        for (i, [a, b]) in self.derived.into_iter().enumerate() {
            self.tables[i + 3] =
                std::array::from_fn(|x| self.tables[b][self.tables[a][x] as usize]);
        }
    }
    pub fn id(&self) -> u8 {
        self.id
    }
    /// Intervention with the same namespace. A changed parent should retire
    /// its dependent theorems even when their old examples still agree.
    pub fn revised(&self) -> Self {
        let mut updated = Self {
            id: self.id,
            tables: self.tables,
            derived: self.derived,
        };
        let i = self.derived[0][0];
        let identity = std::array::from_fn(|x| x as u8);
        updated.tables[i] = if self.tables[i] == identity {
            std::array::from_fn(|x| 63 - x as u8)
        } else {
            identity
        };
        updated.propagate();
        updated
    }
    /// Negative control outside the learner's rule language.
    pub fn nonlocal(&self) -> Self {
        let mut other = Self {
            id: self.id,
            tables: self.tables,
            derived: self.derived,
        };
        other.tables[0] = std::array::from_fn(|x| ((x & 60) + (x >> 4)) as u8);
        other.propagate();
        other
    }
    /// Counterfactual twin: every accessible observation is unchanged but the
    /// outermost macro behaves differently off the public part of the domain.
    /// A sound proof gate must refuse the seemingly unique in-family solution.
    pub fn hidden_exception(&self) -> Self {
        let mut other = Self {
            id: self.id,
            tables: self.tables,
            derived: self.derived,
        };
        for x in (3..64).step_by(4) {
            other.tables[4][x] ^= 1;
        }
        other
    }
    pub(crate) fn answer(&self, x: u8, path: &[u8]) -> u8 {
        path.iter()
            .fold(x, |v, &i| self.tables[i as usize][v as usize])
    }
    pub(crate) fn dialogue(&self, budget: u8) -> Lesson<'_> {
        let mut lesson = Lesson {
            world: self,
            remaining: budget,
            seen: [[false; 64]; 5],
            checked: [false; 5],
            audited: [false; 5],
        };
        for example in lesson.examples() {
            lesson.seen[example.op as usize][example.input as usize] = true;
        }
        lesson
    }
}

pub(crate) struct Lesson<'a> {
    world: &'a World,
    remaining: u8,
    seen: [[bool; 64]; 5],
    checked: [bool; 5],
    audited: [bool; 5],
}
impl Lesson<'_> {
    fn observed(&self, op: u8, input: u8) -> Exposure {
        Exposure {
            world: self.world.id,
            op,
            input,
            output: self.world.tables[op as usize][input as usize],
        }
    }
}
impl Dialogue for Lesson<'_> {
    fn audit(&mut self, op: u8, previous: &Table) -> Result<bool> {
        ensure!(
            op < 5 && !self.audited[op as usize] && !self.checked[op as usize],
            "one prior audit before certification"
        );
        self.audited[op as usize] = true;
        Ok(self.world.tables[op as usize] == *previous)
    }
    fn examples(&self) -> [Exposure; 5] {
        // Equal coordinates conceal the permutation. These are deliberately ambiguous.
        std::array::from_fn(|i| self.observed(i as u8, [0, 21, 42, 21, 0][i]))
    }
    fn ask(&mut self, op: u8, input: u8) -> Result<Exposure> {
        ensure!(
            op < 5 && input < 64 && input % 4 != 3,
            "private or malformed query"
        );
        ensure!(
            self.remaining > 0 && !self.seen[op as usize][input as usize],
            "duplicate or exhausted"
        );
        self.remaining -= 1;
        self.seen[op as usize][input as usize] = true;
        Ok(self.observed(op, input))
    }
    fn check(&mut self, op: u8, claim: &Table) -> Result<bool> {
        ensure!(
            op < 5 && !self.checked[op as usize],
            "one certification per symbol"
        );
        self.checked[op as usize] = true;
        Ok(self.world.tables[op as usize] == *claim)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn tightly_bounded_feedback() -> Result<()> {
        let exam = World::new(0, 19)?;
        let mut lesson = exam.dialogue(1);
        assert!(lesson.ask(0, 0).is_err());
        assert!(lesson.ask(0, 3).is_err());
        assert!(lesson.ask(5, 4).is_err());
        lesson.ask(1, 2)?;
        assert!(lesson.ask(2, 4).is_err());
        assert!(!lesson.check(1, &[0; 64])?);
        assert!(lesson.check(1, &[0; 64]).is_err());
        Ok(())
    }
}

#[cfg(test)]
mod tests_of_intervention {
    use super::*;
    #[test]
    fn cross_check_conjectures_against_examiner_not_learner() -> Result<()> {
        let world = World::new(0, 17)?;
        let mut m = crate::Archive::default();
        m.inspect(&world, crate::Strategy::Disagreement, 16)?;
        let d = m.discover(0)?;
        for eq in d.identities {
            assert!((0..64).all(|x| world.answer(x, &eq.left) == world.answer(x, &eq.right)));
        }
        for (eq, x) in d.refutations {
            assert_ne!(world.answer(x, &eq.left), world.answer(x, &eq.right));
        }
        Ok(())
    }
    #[test]
    fn exceptional_world_has_identical_public_evidence() -> Result<()> {
        let a = World::new(0, 17)?;
        let b = a.hidden_exception();
        for x in 0..64 {
            for symbol in 0..5 {
                assert_eq!(
                    a.answer(x, &[symbol]) != b.answer(x, &[symbol]),
                    symbol == 4 && x % 4 == 3
                );
            }
        }
        Ok(())
    }
}
