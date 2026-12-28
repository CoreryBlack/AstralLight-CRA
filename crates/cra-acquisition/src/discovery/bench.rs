//! Finite examiner. Only the harness may call `answer`. The search sees
//! opaque labels and a budgeted Oracle, with no seed or reference programs.
use super::Oracle;
use anyhow::{Context, Result, ensure};
use cra_general::rng::SplitMix64;

pub(super) struct Bench {
    only: Option<u8>,
    symbols: [u8; 3],
    tables: [[u8; 64]; 3],
    budget: usize,
    asked: usize,
    seen: [[bool; 64]; 3],
    sealed: [bool; 3],
}

fn shuffle<T>(rng: &mut SplitMix64, a: &mut [T]) {
    for i in (1..a.len()).rev() {
        a.swap(i, (rng.next_u64() % (i as u64 + 1)) as usize);
    }
}

fn cycle(rng: &mut SplitMix64) -> [u8; 4] {
    let mut path = [0, 1, 2, 3];
    shuffle(rng, &mut path[1..]);
    let mut map = [0; 4];
    for i in 0..4 {
        map[path[i] as usize] = path[(i + 1) % 4];
    }
    map
}

fn public(x: u8) -> bool {
    (x / 16 + x / 4 % 4 + x % 4) % 4 != 0
}

impl Bench {
    pub(super) fn new(kind: &str, seed: u64, budget: usize) -> Result<Self> {
        ensure!(
            matches!(
                kind,
                "source" | "transfer" | "shift" | "hidden" | "triple" | "nested" | "isolated"
            ),
            "unknown discovery fixture"
        );
        let mut rng = SplitMix64::new(seed);
        let mut labels = [0_u8; 3];
        for (i, id) in labels.iter_mut().enumerate() {
            *id = (12 + 80 * i + (rng.next_u64() % 70) as usize) as u8;
        }
        let mut roles = [0, 1, 2];
        shuffle(&mut rng, &mut roles);
        let rotation = 1 + (rng.next_u64() % 2) as usize;
        if kind != "source" {
            roles.rotate_left(rotation);
        }
        let p = cycle(&mut rng);
        let t = cycle(&mut rng);
        let k = (rng.next_u64() % 4) as u8;
        let mut r = [0, 1, 2, 3];
        shuffle(&mut rng, &mut r[1..]);
        // R(0)=0 makes F(x,0)=P(x). Exclude R(y)=-y so that each
        // F-class admits multiple values of (x+y) mod 4, and hence every
        // pair (F(x,y), z) remains observable despite the held-out mask.
        if r == [0, 3, 2, 1] {
            r.swap(1, 2);
        }
        let f = |x: usize, y: usize| p[(x + 4 - r[y]) % 4];
        let renamed = |x, y| t[f(x, y) as usize];
        let tables = roles.map(|role| {
            std::array::from_fn(|x| {
                let (a, b, c) = (x / 16, x / 4 % 4, x % 4);
                let [hi, mid, lo] = match (kind, role) {
                    ("source", 0) => [a as u8, b as u8, a as u8],
                    ("source", 1) => [f(a, b), p[c], k],
                    ("source", _) => [p[a], f(c, a), b as u8],
                    (_, 0) => [c as u8, c as u8, a as u8],
                    (_, 1) => {
                        let challenge = match kind {
                            "shift" if b == 0 => renamed(b, c) ^ 1,
                            "hidden" if x == 0 => renamed(b, c) ^ 1,
                            "triple" => ((a + b + c) % 4) as u8,
                            "nested" | "isolated" => (f(b, c) + a as u8) % 4,
                            _ => renamed(b, c),
                        };
                        [k, challenge, p[a]]
                    }
                    _ => [b as u8, p[c], renamed(a, c)],
                };
                16 * hi + 4 * mid + lo
            })
        });
        Ok(Self {
            only: (kind == "isolated").then(|| labels[roles.iter().position(|&r| r == 1).unwrap()]),
            symbols: labels,
            tables,
            budget,
            asked: 0,
            seen: [[false; 64]; 3],
            sealed: [false; 3],
        })
    }

    fn index(&self, op: u8) -> Result<usize> {
        ensure!(self.only.is_none_or(|id| id == op), "unavailable symbol");
        self.symbols
            .iter()
            .position(|&s| s == op)
            .context("unknown symbol")
    }

    pub(super) fn answer(&self, x: u8, path: &[u8]) -> Result<u8> {
        ensure!(x < 64, "bad input");
        path.iter()
            .try_fold(x, |v, &op| Ok(self.tables[self.index(op)?][v as usize]))
    }

    pub(super) fn counts(&self) -> (usize, usize) {
        (self.asked, self.sealed.iter().filter(|&&done| done).count())
    }
}

impl Oracle for Bench {
    fn symbols(&self) -> Vec<u8> {
        if let Some(id) = self.only {
            return vec![id];
        }
        self.symbols.to_vec()
    }

    fn ask(&mut self, op: u8, x: u8) -> Result<u8> {
        let i = self.index(op)?;
        ensure!(x < 64 && public(x), "unavailable input");
        ensure!(!self.sealed[i], "symbol already submitted");
        ensure!(!self.seen[i][x as usize], "repeated question");
        ensure!(self.asked < self.budget, "question limit");
        self.seen[i][x as usize] = true;
        self.asked += 1;
        Ok(self.tables[i][x as usize])
    }

    fn certify(&mut self, op: u8, prediction: &[u8; 64]) -> Result<bool> {
        let i = self.index(op)?;
        ensure!(!self.sealed[i], "one submission per symbol");
        self.sealed[i] = true;
        Ok(self.tables[i] == *prediction)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn feedback_limits_apply_even_after_a_wrong_answer() -> Result<()> {
        let mut w = Bench::new("source", 17, 2)?;
        let [a, b, c] = w.symbols;
        assert!(w.ask(a, 0).is_err());
        assert!(w.ask(a, 64).is_err());
        assert!(w.ask(0, 1).is_err());
        assert!(w.answer(64, &[]).is_err());
        assert!(w.answer(1, &[a, 0]).is_err());
        assert_eq!(w.ask(a, 1)?, w.answer(1, &[a])?);
        assert!(w.ask(a, 1).is_err());
        assert!(!w.certify(a, &[0; 64])?);
        assert!(w.ask(a, 2).is_err());
        assert!(w.certify(a, &[0; 64]).is_err());
        let claim = w.tables[1];
        w.ask(b, 1)?;
        assert!(w.certify(b, &claim)?);
        assert!(w.ask(c, 1).is_err());
        assert_eq!(w.counts(), (2, 2));
        Ok(())
    }

    #[test]
    fn private_exception_and_public_shift_have_exact_support() -> Result<()> {
        let mut base = Bench::new("transfer", 29, 144)?;
        let mut hidden = Bench::new("hidden", 29, 144)?;
        let shift = Bench::new("shift", 29, 144)?;
        let mut changes = [0, 0, 0];
        for (i, op) in base.symbols().into_iter().enumerate() {
            for x in 0..64 {
                if public(x) {
                    assert_eq!(base.ask(op, x)?, hidden.ask(op, x)?);
                    changes[0] += usize::from(base.answer(x, &[op])? != shift.answer(x, &[op])?);
                } else {
                    assert!(base.ask(op, x).is_err());
                    let changed = base.answer(x, &[op])? != hidden.answer(x, &[op])?;
                    assert!(!changed || x == 0);
                    changes[1] += usize::from(changed);
                }
            }
            changes[2] += usize::from(!hidden.certify(op, &base.tables[i])?);
        }
        assert_eq!(base.counts(), (144, 0));
        assert_eq!(changes, [12, 1, 1]);
        Ok(())
    }

    #[test]
    fn public_nested_inputs_cover_all_pairs_from_source() -> Result<()> {
        for seed in 0..32 {
            let src = Bench::new("source", seed, 0)?;
            let nested = Bench::new("nested", seed, 0)?;
            assert_eq!(src.symbols, nested.symbols);
            let f = src
                .tables
                .iter()
                .find(|t| t.iter().all(|y| y % 4 == t[0] % 4))
                .unwrap();
            let h = nested
                .tables
                .iter()
                .find(|t| t.iter().all(|y| y / 16 == t[0] / 16))
                .unwrap();
            let mut seen = [[false; 4]; 4];
            for x in (0..64).filter(|&x| public(x)) {
                let a = x / 16;
                let class = f[usize::from(x % 16) * 4] / 16;
                seen[class as usize][a as usize] = true;
                assert_eq!(h[x as usize] / 4 % 4, (class + a) % 4);
            }
            assert_eq!(seen, [[true; 4]; 4]);
        }
        Ok(())
    }
}
