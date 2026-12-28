//! Public hypothesis language. Symbol IDs carry no world-specific semantics.
use anyhow::{Context, Result, ensure};
use serde::{Deserialize, Serialize};

pub const SYMBOLS: [&str; 5] = ["◇", "⟡", "⊛", "⋈", "⟐"];
pub(crate) const ORDERS: [[u8; 3]; 6] = [
    [0, 1, 2],
    [0, 2, 1],
    [1, 0, 2],
    [1, 2, 0],
    [2, 0, 1],
    [2, 1, 0],
];

pub(crate) fn digits(x: u8) -> [u8; 3] {
    [x / 16, (x / 4) % 4, x % 4]
}
pub(crate) fn pack(q: [u8; 3]) -> u8 {
    q[0] * 16 + q[1] * 4 + q[2]
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum Level {
    Keep,
    Mirror,
    ExchangeLow,
    ExchangeMiddle,
    ExchangeHigh,
    Raise,
    Lower,
    /// Composed level maps carry a local copy of both instructions.
    Pair([u8; 2]),
}

impl Level {
    pub(crate) const ALLOWED: [Self; 7] = [
        Self::Keep,
        Self::Mirror,
        Self::ExchangeLow,
        Self::ExchangeMiddle,
        Self::ExchangeHigh,
        Self::Raise,
        Self::Lower,
    ];
    pub(crate) fn apply(self, v: u8) -> u8 {
        match self {
            Self::Keep => v,
            Self::Mirror => 3 - v,
            Self::ExchangeLow if v < 2 => 1 - v,
            Self::ExchangeMiddle if v == 1 || v == 2 => 3 - v,
            Self::ExchangeHigh if v > 1 => 5 - v,
            Self::Raise => (v + 1).min(3),
            Self::Lower => v.saturating_sub(1),
            Self::Pair([a, b]) => {
                Self::ALLOWED[b as usize].apply(Self::ALLOWED[a as usize].apply(v))
            }
            _ => v,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Transform {
    pub sources: [u8; 3],
    pub level: Level,
}

impl Transform {
    pub(crate) fn apply(self, x: u8) -> u8 {
        let old = digits(x);
        pack(self.sources.map(|i| self.level.apply(old[i as usize])))
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case", deny_unknown_fields)]
pub enum Rule {
    Primitive(Transform),
    /// Execute left then right. References must already have been established.
    Compose([u8; 2]),
}

pub(crate) fn candidates(op: u8) -> Vec<Rule> {
    match op {
        0..=2 => ORDERS
            .iter()
            .flat_map(|&sources| {
                Level::ALLOWED.map(|level| Rule::Primitive(Transform { sources, level }))
            })
            .collect(),
        3 => (0..3)
            .flat_map(|a| {
                (0..3)
                    .filter(move |b| a != *b)
                    .map(move |b| Rule::Compose([a, b]))
            })
            .collect(),
        4 => (0..3)
            .flat_map(|a| [Rule::Compose([3, a]), Rule::Compose([a, 3])])
            .collect(),
        _ => Vec::new(),
    }
}

/// Acyclic definitions only. Persistent archives accept verified rules.
#[derive(Clone, PartialEq, Eq, Default, Debug, Serialize, Deserialize)]
#[serde(transparent)]
pub(crate) struct Chapter(pub(crate) [Option<Rule>; 5]);

impl Chapter {
    pub(crate) fn expand(&self, op: u8, out: &mut Vec<u8>) -> Option<()> {
        match self.0.get(op as usize).copied().flatten()? {
            Rule::Primitive(_) => out.push(op),
            Rule::Compose([a, b]) => {
                self.expand(a, out)?;
                self.expand(b, out)?;
            }
        }
        Some(())
    }
    pub(crate) fn predict(&self, rule: Rule, input: u8) -> Option<u8> {
        match rule {
            Rule::Primitive(t) => Some(t.apply(input)),
            Rule::Compose([a, b]) => {
                let v = self.predict(self.0[a as usize]?, input)?;
                self.predict(self.0[b as usize]?, v)
            }
        }
    }
    pub(crate) fn validate(&self) -> Result<()> {
        for (i, r) in self.0.iter().enumerate() {
            if let Some(rule) = r {
                ensure!(
                    match rule {
                        Rule::Primitive(Transform {
                            sources,
                            level: Level::Pair([a, b]),
                        }) => i < 3 && ORDERS.contains(sources) && *a < 7 && *b < 7,
                        _ => candidates(i as u8).contains(rule),
                    },
                    "invalid or cyclic definition at {i}"
                );
                self.expand(i as u8, &mut vec![])
                    .context("dangling parent")?;
            }
        }
        Ok(())
    }
    /// A stale parent makes its whole transitive closure ineligible.
    pub(crate) fn revoke(&mut self, op: u8) -> Vec<u8> {
        let mut removed = vec![];
        for i in op..5 {
            let dependent = match self.0[i as usize] {
                Some(Rule::Compose([a, b])) => removed.contains(&a) || removed.contains(&b),
                _ => false,
            };
            if (i == op || dependent) && self.0[i as usize].take().is_some() {
                removed.push(i);
            }
        }
        removed
    }
}
