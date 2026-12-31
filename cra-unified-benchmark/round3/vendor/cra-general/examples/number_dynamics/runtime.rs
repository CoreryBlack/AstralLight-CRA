//! Model-only protocol. Both control and value decisions are next-token queries
//! against the same checkpoint. No demonstration, rule or grade files here.
use super::{
    GeneralCraLm, R, WorkingMode, association,
    edit::Sample,
    protocol::{self, Code, Route, Scheme},
};
use std::collections::BTreeMap;
pub const MARKS: &[u8] = b"+-*/";
pub fn codes() -> Vec<Code> {
    let mut keys = vec![];
    for &op in MARKS {
        for a in [false, true] {
            for b in [false, true] {
                for c in [false, true] {
                    keys.push((op, a, b, c));
                }
            }
        }
    }
    keys
}
fn header(key: Code, k: u32) -> Vec<u32> {
    vec![
        28,
        21 + key.1 as u32,
        21 + key.2 as u32,
        10 + MARKS.iter().position(|&v| v == key.0).unwrap() as u32,
        21 + key.3 as u32,
        k,
    ]
}
pub fn teach(s: &Scheme) -> Vec<Sample> {
    let mut rows = vec![];
    for key in codes() {
        let r = s.routes.iter().find(|r| r.key == key);
        let (id, flags) = if let Some(r) = r {
            let mask = r.ends.iter().fold(0, |m, &z| m | (1i64 << z));
            (
                r.channel as i64,
                4 * (mask - 1) + 2 * r.reverse as i64 + r.swap as i64,
            )
        } else {
            (29, 29)
        };
        rows.push((header(key, 26), id));
        rows.push((header(key, 25), flags));
    }
    rows
}
pub fn decode(m: &GeneralCraLm) -> R<Scheme> {
    let inputs = codes()
        .into_iter()
        .flat_map(|key| [header(key, 26), header(key, 25)])
        .collect::<Vec<_>>();
    let y = next(m, &inputs)?;
    let mut routes = vec![];
    for (key, tokens) in codes().into_iter().zip(y.chunks_exact(2)) {
        if tokens[0] >= 10 || tokens[1] >= 28 {
            continue;
        }
        let mask = tokens[1] / 4 + 1;
        let ends = (0..3).filter(|k| mask & (1 << k) != 0).collect();
        routes.push(Route {
            key,
            channel: tokens[0] as u8,
            reverse: tokens[1] & 2 != 0,
            swap: tokens[1] & 1 != 0,
            ends,
        });
    }
    let n = routes
        .iter()
        .map(|r| r.channel as usize + 1)
        .max()
        .unwrap_or(0);
    Ok(Scheme {
        routes,
        sizes: vec![3; n],
    })
}
pub type Address = (u8, u8, u8, u8);
pub struct Runtime {
    pub scheme: Scheme,
    // This transient cache is rebuilt via forward_events on every model load.
    choices: BTreeMap<Address, u8>,
    pub reset: bool,
}
impl Runtime {
    pub fn online(m: &GeneralCraLm) -> R<Self> {
        Ok(Self {
            scheme: decode(m)?,
            choices: BTreeMap::new(),
            reset: false,
        })
    }
    // The standalone CLI makes a separate forward call for every visited
    // address. The benchmark may batch identical weight queries for speed.
    pub fn emit(&self, m: &GeneralCraLm, x: &str, op: u8, y: &str) -> R<Option<String>> {
        if !self.choices.is_empty() {
            return Ok(self.predict(x, op, y, |_, _| {}));
        }
        let mut error = None;
        let result = protocol::solve(&self.scheme, x, op, y, |id, s, a, b| {
            match next(m, &[probe(id, s, a, b)]) {
                Ok(tokens) => {
                    let v = tokens[0] as u8;
                    Some((v % 10, v / 10))
                }
                Err(e) => {
                    error = Some(e);
                    None
                }
            }
        });
        if let Some(e) = error {
            return Err(e);
        }
        Ok(result)
    }
    pub fn verify(&self, m: &GeneralCraLm) -> R<()> {
        for (&(id, state, a, b), &v) in &self.choices {
            if next(m, &[probe(id, state, a, b)])?[0] != v as i64 {
                return Err("cached prediction differs".into());
            }
        }
        Ok(())
    }
    pub fn load(m: &GeneralCraLm, scheme: Scheme) -> R<Self> {
        let mut addresses = vec![];
        let mut rows = vec![];
        for (k, &size) in scheme.sizes.iter().enumerate() {
            for s in 0..size {
                for a in 0..10 {
                    for b in 0..10 {
                        rows.push(probe(k as u8, s, a, b));
                        addresses.push((k as u8, s, a, b));
                    }
                }
            }
        }
        let choices = addresses
            .into_iter()
            .zip(next(m, &rows)?.into_iter().map(|x| x as u8))
            .collect();
        Ok(Self {
            scheme,
            choices,
            reset: false,
        })
    }
    pub fn output(&self, key: Address) -> Option<u8> {
        self.choices.get(&key).copied()
    }
    pub fn predict(
        &self,
        a: &str,
        op: u8,
        b: &str,
        mut observe: impl FnMut(Address, u8),
    ) -> Option<String> {
        protocol::solve(&self.scheme, a, op, b, |id, s, x, y| {
            let key = (id, if self.reset { 0 } else { s }, x, y);
            let v = self.output(key)?;
            observe(key, v);
            Some((v % 10, v / 10))
        })
    }
}

use cra_general::core::evolution::ReadMode;
pub fn probe(channel: u8, state: u8, x: u8, y: u8) -> Vec<u32> {
    vec![
        29,
        20 + channel as u32,
        24 + state as u32,
        x as u32,
        y as u32,
        27,
    ]
}
pub fn next(m: &GeneralCraLm, seq: &[Vec<u32>]) -> R<Vec<i64>> {
    let mut out = vec![];
    for chunk in seq.chunks(96) {
        let f = m.forward_events(
            &association::batch(&chunk.iter().map(Vec::as_slice).collect::<Vec<_>>())?,
            ReadMode::Full,
            WorkingMode::Learned,
        )?;
        for row in f.logits().data().chunks_exact(30) {
            out.push((0..30).max_by(|&i, &j| row[i].total_cmp(&row[j])).unwrap() as i64);
        }
    }
    Ok(out)
}
