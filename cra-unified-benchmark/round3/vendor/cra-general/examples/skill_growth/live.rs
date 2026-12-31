//! Runtime boundary. Every leaf response comes from the same model which
//! emitted the unit definitions. The stream is a signed binary representation.
use super::{
    GeneralCraLm, R,
    runtime::{self, MARKS, Runtime},
};
use cra_general::cognition::{Effect, Fault, Host, Outcome};
use std::collections::BTreeMap;
pub struct Bridge {
    pub old: Runtime,
    pub marks: Vec<u8>,
    pub blocked: Option<usize>,
    pub budget: usize,
    pub uses: [usize; 12],
    pub shared: usize,
    trace: Option<Vec<serde_json::Value>>,
    memo: BTreeMap<(usize, [i64; 2]), i64>,
}
impl Bridge {
    pub fn load(m: &GeneralCraLm) -> R<Self> {
        let old = Runtime::load(m, runtime::decode(m)?)?;
        let marks = MARKS
            .iter()
            .copied()
            .filter(|k| old.scheme.routes.iter().any(|r| r.key.0 == *k))
            .collect::<Vec<_>>();
        Ok(Self {
            old,
            marks,
            blocked: None,
            budget: 50000000,
            uses: [0; 12],
            shared: 0,
            trace: None,
            memo: BTreeMap::new(),
        })
    }
}
impl Host<i64> for Bridge {
    fn enter(&mut self, id: usize, _: [i64; 2]) -> Outcome<()> {
        if self.blocked == Some(id) {
            return Err(Fault::Unavailable(id));
        }
        self.budget = self.budget.checked_sub(1).ok_or(Fault::Exhausted)?;
        *self.uses.get_mut(id).ok_or(Fault::Invalid)? += 1;
        Ok(())
    }
    fn leaf(&mut self, id: usize, x: [i64; 2]) -> Outcome<i64> {
        if self.blocked == Some(id) {
            return Err(Fault::Unavailable(id));
        }
        if let Some(&v) = self.memo.get(&(id, x)) {
            return Ok(v);
        }
        let op = *self.marks.get(id).ok_or(Fault::Invalid)?;
        let v = self
            .old
            .predict(&x[0].to_string(), op, &x[1].to_string(), |_, _| {})
            .and_then(|s| s.parse().ok())
            .ok_or(Fault::Unavailable(id))?;
        if self.memo.len() < 32768 {
            self.memo.insert((id, x), v);
        }
        Ok(v)
    }
    fn stream(&self, mut x: i64) -> Outcome<(bool, Vec<i64>)> {
        let mut seq = vec![];
        while x != 0 && x != -1 {
            seq.push(x & 1);
            x >>= 1;
        }
        seq.reverse();
        Ok((x < 0, seq))
    }
    fn test(&mut self, x: i64, y: i64) -> bool {
        x < y
    }
    fn effect(&mut self, id: usize, input: [i64; 2], e: Effect<i64>) -> Outcome<()> {
        if let (Some(log), Effect::Transition { item, old, new }) = (&mut self.trace, &e) {
            log.push(super::json!({"source":id,"input":input,"symbol":item,"old":old,"new":new}));
        }
        if let Effect::Shared(id) = e {
            if self.blocked == Some(id) {
                return Err(Fault::Unavailable(id));
            }
            self.shared += 1;
        }
        Ok(())
    }
}
pub fn tag(mark: u8) -> u32 {
    10 + MARKS.iter().position(|&x| x == mark).unwrap() as u32
}
pub fn binding(mark: u8, sign: usize) -> [u32; 5] {
    [26, 28, 21 + sign as u32, tag(mark), 25]
}

use super::{Trainer, engine, run::Input};
use cra_general::cognition::{Catalog, Link, neural};
use serde::Serialize;
#[derive(Serialize, Default, Debug)]
pub struct Response {
    pub answer: Option<String>,
    pub steps: Vec<(usize, i64)>,
    pub links: Vec<Link>,
    pub plan: Vec<usize>,
}
pub struct Individual {
    pub host: Bridge,
    pub catalog: Catalog<i64>,
    pub(super) policy: BTreeMap<[u32; 5], i64>,
    pub invert: bool,
}
impl Individual {
    pub fn load(m: &GeneralCraLm) -> R<Self> {
        let host = Bridge::load(m)?;
        let catalog = m.recall_catalog(host.marks.len())?;
        let mut keys = vec![];
        for &a in MARKS {
            for s in 0..3 {
                keys.push(binding(a, s));
            }
            for &b in MARKS {
                for mode in 21..=24 {
                    for k in 0..3 {
                        keys.push(neural::dependency(mode, tag(a), tag(b), k.cmp(&1)));
                    }
                }
            }
        }
        let policy = keys
            .iter()
            .copied()
            .zip(m.cognitive_tokens(&keys)?)
            .collect();
        Ok(Self {
            host,
            catalog,
            policy,
            invert: false,
        })
    }
    fn resolve(&self, op: u8, x: [i64; 2]) -> Option<usize> {
        if !MARKS.contains(&op) {
            return None;
        }
        let id = *self
            .policy
            .get(&binding(op, (1 + x[1].signum()) as usize))? as usize;
        self.catalog.has_port(id, 0).then_some(id)
    }
    pub fn pair(&mut self, q: &str) -> Option<String> {
        self.host.budget = 50000;
        let (a, op, b) = engine::pair(q)?;
        let x = [a.parse().ok()?, b.parse().ok()?];
        let id = self.resolve(op, x)?;
        let [v, w] = self.catalog.run(&mut self.host, id, x).ok()?;
        Some(if w == 0 {
            v.to_string()
        } else {
            format!("{v}/{w}")
        })
    }
    pub fn solve(&mut self, input: &Input) -> Response {
        let q = input.words.concat();
        let adjacent = input
            .words
            .windows(2)
            .any(|pair| pair.iter().all(|v| v.parse::<i64>().is_ok()));
        if !adjacent && engine::pair(&q).is_some() {
            Response {
                answer: self.pair(&q),
                ..Response::default()
            }
        } else {
            self.expression(input)
        }
    }
    fn expression(&mut self, input: &Input) -> Response {
        let mut out = Response::default();
        self.host.budget = 100000;
        let Some((mut slots, ops)) = syntax(&input.words) else {
            return out;
        };
        let plan = neural::connect(
            &ops,
            |a, b| {
                let key =
                    neural::dependency(input.mode, ops[a].0, ops[b].0, ops[a].1.cmp(&ops[b].1));
                match self.policy.get(&key) {
                    Some(20) => Ok(!self.invert),
                    Some(21) => Ok(self.invert),
                    _ => Err(Fault::Invalid),
                }
            },
            |k| Ok(k as usize),
        );
        let Ok((links, order)) = plan else {
            return out;
        };

        out.plan = order;
        for (i, &k) in out.plan.iter().enumerate() {
            let mut link = links[i];
            let x = [slots[link.left], slots[link.right]];
            let op = MARKS[link.unit - 10];
            let Some(id) = self.resolve(op, x) else {
                return out;
            };
            link.unit = id;
            out.links.push(link);
            let Ok([z, 0]) = self.catalog.run(&mut self.host, id, x) else {
                return out;
            };
            slots.push(z);
            out.steps.push((k, z));
        }
        out.answer = slots.last().map(ToString::to_string);
        out
    }
}
type Parsed = (Vec<i64>, Vec<(u32, usize)>);
fn syntax(words: &[String]) -> Option<Parsed> {
    let (mut slots, mut ops) = (vec![], vec![]);
    let mut depth = 0usize;
    let mut need = true;
    for w in words {
        match w.as_str() {
            "(" if need => depth += 1,
            ")" if !need => depth = depth.checked_sub(1)?,
            _ if need => {
                slots.push(w.parse().ok()?);
                need = false;
            }
            _ if w.len() == 1 && MARKS.contains(&w.as_bytes()[0]) => {
                ops.push((tag(w.as_bytes()[0]), depth));
                need = true;
            }
            _ => return None,
        }
    }
    (!need && depth == 0 && !ops.is_empty()).then_some((slots, ops))
}
pub fn ask(path: &std::path::Path, mode: &str, q: &str) -> R<()> {
    let t = Trainer::load_checkpoint(path)?;
    let mut net = Individual::load(t.model())?;
    let mut input = Input::plain(q);
    input.mode = if mode == "stream" {
        21
    } else {
        super::context::mode(mode)?
    };
    net.host.trace = Some(vec![]);
    let response = net.solve(&input);
    println!(
        "{}",
        super::json!({"trace":response,"unit_calls":net.host.uses,"shared":net.host.shared,"transitions":net.host.trace})
    );
    Ok(())
}
