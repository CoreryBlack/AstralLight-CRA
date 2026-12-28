//! Syntax without precedence. The policy selects the cut at each interval.
//! Plans contain only dependencies. Arithmetic is invoked after planning.
use anyhow::{Context, Result, bail, ensure};
use serde::Serialize;

pub(super) const OPS: [char; 4] = ['+', '-', '*', '/'];

#[derive(Clone, Copy, Debug, Eq, PartialEq, Ord, PartialOrd)]
pub struct Number(i128, i128);
impl Number {
    pub fn integer(n: i64) -> Self {
        Self(n.into(), 1)
    }
    pub fn ratio(n: i64, d: i64) -> Result<Self> {
        Self::reduce(n.into(), d.into())
    }
    fn reduce(n: i128, d: i128) -> Result<Self> {
        ensure!(d != 0, "division by zero");
        let (mut a, mut b) = (
            n.checked_abs().context("overflow")?,
            d.checked_abs().context("overflow")?,
        );
        while b != 0 {
            (a, b) = (b, a % b)
        }
        Ok(Self(n / a * d.signum(), d / a * d.signum()))
    }
    pub(super) fn apply(self, op: usize, r: Self) -> Result<Self> {
        let Self(a, b) = self;
        let Self(c, d) = r;
        let mul = |x: i128, y| x.checked_mul(y).context("arithmetic overflow");
        let (n, d) = match op {
            0 | 1 => {
                let (l, h) = (mul(a, d)?, mul(c, b)?);
                let n = if op == 0 {
                    l.checked_add(h)
                } else {
                    l.checked_sub(h)
                };
                (n.context("arithmetic overflow")?, mul(b, d)?)
            }
            2 => (mul(a, c)?, mul(b, d)?),
            3 => (mul(a, d)?, mul(b, c)?),
            _ => bail!("unknown operation"),
        };
        Self::reduce(n, d)
    }
}
impl std::fmt::Display for Number {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}", self.0)?;
        if self.1 != 1 {
            write!(f, "/{}", self.1)?;
        }
        Ok(())
    }
}
impl Serialize for Number {
    fn serialize<S: serde::Serializer>(&self, s: S) -> Result<S::Ok, S::Error> {
        s.collect_str(self)
    }
}

#[derive(Clone, Debug)]
pub(super) struct Expression {
    pub values: Vec<Number>,
    pub ops: Vec<usize>,
    pub depths: Vec<usize>,
}
impl Expression {
    pub fn parse(input: &str) -> Result<Self> {
        ensure!(input.len() <= 1024, "expression too long");
        let mut values = vec![];
        let mut ops = vec![];
        let mut depths = vec![];
        let mut depth = 0;
        let mut next_value = true;
        let mut it = input.chars().peekable();
        while let Some(c) = it.next() {
            let c = match c {
                '＋' => '+',
                '−' | '－' => '-',
                '×' | '＊' => '*',
                '÷' | '／' => '/',
                '（' => '(',
                '）' => ')',
                c => c,
            };
            match c {
                c if c.is_whitespace() => {}
                '(' if next_value => {
                    depth += 1;
                    ensure!(depth <= 32, "too deeply nested");
                }
                ')' if !next_value && depth > 0 => depth -= 1,
                '0'..='9' if next_value => {
                    let mut v = c as i64 - 48;
                    while let Some(&digit) = it.peek().filter(|d| d.is_ascii_digit()) {
                        it.next();
                        v = v * 10 + (digit as i64 - 48);
                        ensure!(v <= 999999, "literal too large");
                    }
                    ensure!(values.len() < 64, "too many operands");
                    values.push(Number::integer(v));
                    next_value = false;
                }
                c if !next_value && OPS.contains(&c) => {
                    ops.push(OPS.iter().position(|&op| op == c).unwrap());
                    depths.push(depth);
                    next_value = true;
                }
                _ => bail!("expected nonnegative integers, parentheses and binary operators"),
            }
        }
        ensure!(!next_value && depth == 0, "incomplete expression");
        Ok(Self {
            values,
            ops,
            depths,
        })
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
pub struct Rule {
    pub rank: [u8; 4],
    pub right_associative: [bool; 4],
    pub respect_groups: bool,
}
pub(super) fn hypotheses() -> Vec<Rule> {
    let mut rules = vec![];
    // All ordered partitions of the operators, no gaps in tier numbers.
    for code in 0u16..256 {
        let rank = std::array::from_fn(|i| ((code >> (2 * i)) & 3) as u8);
        let levels = 1 + rank.iter().max().unwrap();
        if !(0..levels).all(|r| rank.contains(&r)) {
            continue;
        }
        for flags in 0..1u16 << levels {
            for respect_groups in [false, true] {
                rules.push(Rule {
                    rank,
                    right_associative: rank.map(|r| flags & (1 << r) != 0),
                    respect_groups,
                });
            }
        }
    }
    // Stable preference for fewer tiers only when displaying an example.
    rules.sort_by_key(|r| *r.rank.iter().max().unwrap());
    rules
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct Action {
    pub position: usize,
    pub op: char,
    pub left: usize,
    pub right: usize,
    pub dest: usize,
}
#[derive(Debug, Serialize)]
pub struct Execution {
    pub inputs: Vec<Number>,
    pub plan: Vec<Action>,
    pub writes: Vec<Number>,
    pub answer: Number,
}
impl Rule {
    pub(super) fn plan(&self, e: &Expression) -> Vec<Action> {
        fn build(r: &Rule, e: &Expression, lo: usize, hi: usize, out: &mut Vec<Action>) -> usize {
            if lo == hi {
                return lo + 1;
            }
            // The weakest link becomes the root and must execute last.
            let cut = (lo..hi)
                .min_by_key(|&i| {
                    let op = e.ops[i];
                    (
                        if r.respect_groups { e.depths[i] } else { 0 },
                        r.rank[op],
                        if r.right_associative[op] { i } else { hi - i },
                    )
                })
                .unwrap();
            let left = build(r, e, lo, cut, out);
            let right = build(r, e, cut + 1, hi, out);
            let dest = e.values.len() + out.len() + 1;
            out.push(Action {
                position: cut + 1,
                op: OPS[e.ops[cut]],
                left,
                right,
                dest,
            });
            dest
        }
        let mut out = vec![];
        build(self, e, 0, e.ops.len(), &mut out);
        out
    }
    pub(super) fn execute(&self, e: &Expression) -> Result<Execution> {
        let plan = self.plan(e);
        let mut memory = e.values.clone();
        for a in &plan {
            let value = memory[a.left - 1].apply(e.ops[a.position - 1], memory[a.right - 1])?;
            memory.push(value);
        }
        Ok(Execution {
            answer: *memory.last().unwrap(),
            writes: memory.split_off(e.values.len()),
            inputs: memory,
            plan,
        })
    }
}
