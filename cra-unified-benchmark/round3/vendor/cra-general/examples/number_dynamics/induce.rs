//! Training-only induction from black-box string pairs. Determine which
//! histories are distinguishable by what the *next* observation elicits.
use super::{
    R,
    protocol::{Code, Route, Scheme, align, mag, solve},
};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::collections::{BTreeMap, BTreeSet};
pub type Edge = (u8, u8, u8, u8, u8);
#[derive(Clone, Debug)]
pub struct Episode {
    pub a: String,
    pub b: String,
    pub op: u8,
    pub y: String,
}
impl Episode {
    pub fn new(a: String, op: u8, b: String, y: String) -> Self {
        Self { a, b, op, y }
    }
    pub fn prompt(&self) -> String {
        format!("{}{}{}", self.a, self.op as char, self.b)
    }
    pub fn code(&self) -> Code {
        (
            self.op,
            self.a.starts_with('-'),
            self.b.starts_with('-'),
            self.y.starts_with('-'),
        )
    }
}
#[derive(Serialize, Deserialize, Debug)]
pub struct Lesson {
    pub scheme: Scheme,
    pub targets: Vec<Vec<Edge>>,
}
type State = Option<(u8, u8, u8)>;
type Hist = BTreeMap<(u8, u8), u8>;
#[derive(PartialEq, Eq, Debug)]
pub struct Machine {
    pub edges: Vec<Edge>,
    pub terminal: Vec<u8>,
    pub size: u8,
}
fn consistent(a: &Hist, b: &Hist) -> bool {
    a.iter().all(|(k, v)| b.get(k).is_none_or(|z| z == v))
}

pub fn infer(episodes: &[&Episode], reverse: bool, swap: bool) -> Result<Machine, &'static str> {
    let mut observed = BTreeMap::<State, Hist>::new();
    let mut ends = BTreeSet::new();
    for e in episodes {
        let n = mag(&e.a).len().max(mag(&e.b).len()) + 1;
        let a = align(&e.a, n, reverse).ok_or("format")?;
        let b = align(&e.b, n, reverse).ok_or("format")?;
        let y = align(&e.y, n, reverse).ok_or("unaligned output")?;
        let mut prev = None;
        for i in 0..n {
            let (x, z) = if swap { (b[i], a[i]) } else { (a[i], b[i]) };
            if observed
                .entry(prev)
                .or_default()
                .insert((x, z), y[i])
                .is_some_and(|old| old != y[i])
            {
                return Err("inconsistent continuations");
            }
            prev = Some((x, z, y[i]));
        }
        ends.insert(prev);
    }
    // Greedy state merging. No fixed number or meaning of states. Require
    // complete future coverage before admitting a transducer to the curriculum.
    let mut groups: Vec<Hist> = vec![];
    let mut cluster = BTreeMap::new();
    let mut rows = observed.into_iter().collect::<Vec<_>>();
    rows.sort_by_key(|(k, h)| (k.is_some(), std::cmp::Reverse(h.len())));
    for (state, h) in rows {
        let id = groups
            .iter()
            .position(|g| consistent(&h, g))
            .unwrap_or(groups.len());
        if id == groups.len() {
            groups.push(Hist::new());
        }
        groups[id].extend(h);
        cluster.insert(state, id);
    }
    if groups.len() > 3 {
        return Err("exceeds joint output vocabulary");
    }
    if groups.iter().any(|h| h.len() != 100) {
        return Err("missing local evidence");
    }
    // Canonicalize by reachability, so different histories can share a channel.
    let mut order = vec![cluster[&None]];
    let mut i = 0;
    let mut edges = vec![];
    while i < order.len() {
        for (&(a, b), &y) in &groups[order[i]] {
            let next = *cluster
                .get(&Some((a, b, y)))
                .ok_or("incomplete successor")?;
            if !order.contains(&next) {
                order.push(next);
            }
            let j = order.iter().position(|&x| x == next).unwrap();
            edges.push((i as u8, a, b, y, j as u8));
        }
        i += 1;
    }
    let mut terminal = BTreeSet::new();
    for end in ends {
        let k = cluster.get(&end).ok_or("unknown terminal")?;
        terminal.insert(order.iter().position(|x| x == k).ok_or("inaccessible")? as u8);
    }
    Ok(Machine {
        edges,
        terminal: terminal.into_iter().collect(),
        size: i as u8,
    })
}

impl Lesson {
    pub fn predict(&self, e: &Episode, reset: bool) -> Option<String> {
        solve(&self.scheme, &e.a, e.op, &e.b, |id, s, a, b| {
            let k = if reset { 0 } else { s };
            let &(src, x, z, y, t) =
                self.targets[id as usize].get(k as usize * 100 + a as usize * 10 + b as usize)?;
            assert_eq!((src, x, z), (k, a, b));
            Some((y, t))
        })
    }
}
pub fn derive(fit: &[Episode], hold: &[Episode]) -> R<(Lesson, Value)> {
    let mut by = BTreeMap::<Code, Vec<&Episode>>::new();
    for e in fit {
        by.entry(e.code()).or_default().push(e);
    }
    let mut found: Vec<Machine> = vec![];
    let mut routes = vec![];
    let mut audit = vec![];
    for (key, rows) in by {
        let mut attempts = vec![];
        let mut choices = vec![];
        for reverse in [false, true] {
            for swap in [false, true] {
                match infer(&rows, reverse, swap) {
                    Err(reason) => attempts.push(json!([reverse, swap, reason])),
                    Ok(m) => {
                        let prior = found.iter().position(|x| *x == m);
                        attempts.push(json!([reverse, swap, m.size, prior]));
                        choices.push((prior.unwrap_or(found.len()), reverse, swap, m));
                    }
                }
            }
        }
        choices.sort_by_key(|(id, _, _, m)| (m.size, *id));
        if let Some((channel, reverse, swap, m)) = choices.into_iter().next() {
            routes.push(Route {
                key,
                channel: channel as u8,
                reverse,
                swap,
                ends: m.terminal.clone(),
            });
            if channel == found.len() {
                found.push(m);
            }
        }
        audit.push(json!({"key":key,"n":rows.len(),"attempts":attempts}));
    }
    let mut lesson = Lesson {
        scheme: Scheme {
            routes,
            sizes: found.iter().map(|m| m.size).collect(),
        },
        targets: found.into_iter().map(|m| m.edges).collect(),
    };
    // For each observed sign context, evaluate entire strings without giving the
    // result or its sign. Do not deploy a route that failed this independent check.
    let mut counts = BTreeMap::new();
    for e in hold {
        let k = e.code();
        let c = counts.entry((k.0, k.1, k.2)).or_insert([0usize; 3]);
        c[0] += 1;
        c[1] += usize::from(lesson.predict(e, false).as_ref() == Some(&e.y));
        c[2] += usize::from(lesson.predict(e, true).as_ref() == Some(&e.y));
    }
    lesson.scheme.routes.retain(|r| {
        let v = counts[&(r.key.0, r.key.1, r.key.2)];
        v[0] == v[1]
    });
    if lesson.scheme.routes.is_empty() {
        return Err("no validated routes".into());
    }
    Ok((
        lesson,
        json!({"fit":fit.len(),"hold":hold.len(),"attempts":audit,"holdout":counts.iter().collect::<Vec<_>>()}),
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn an_unknown_marker_can_need_only_one_state() {
        let mut fit = vec![];
        for a in 0..10 {
            for b in 0..10 {
                fit.push(Episode::new(
                    a.to_string(),
                    b'@',
                    b.to_string(),
                    a.to_string(),
                ));
            }
        }
        let hold = [Episode::new("705".into(), b'@', "31".into(), "705".into())];
        let (x, _) = derive(&fit, &hold).unwrap();
        assert_eq!(x.scheme.sizes, [1]);
        assert_eq!(x.predict(&hold[0], false).unwrap(), "705");
        let mut false_hold = hold.clone();
        false_hold[0].y = "31".into();
        assert!(derive(&fit, &false_hold).is_err());
    }
    #[test]
    fn incomplete_or_contradictory_evidence_blocks_induction() {
        let x = Episode::new("1".into(), b'@', "1".into(), "1".into());
        let mut y = x.clone();
        y.y = "7".into();
        assert_eq!(infer(&[&x], true, false), Err("missing local evidence"));
        assert_eq!(
            infer(&[&x, &y], true, false),
            Err("inconsistent continuations")
        );
    }
    #[test]
    fn no_sign_is_given_and_conflicting_completions_abstain() {
        let mut r = Route {
            key: (b'@', false, false, true),
            channel: 0,
            reverse: true,
            swap: false,
            ends: vec![0],
        };
        let mut s = Scheme {
            routes: vec![r.clone()],
            sizes: vec![1],
        };
        r.key.3 = false;
        s.routes.push(r);
        assert_eq!(solve(&s, "1", b'@', "2", |_, _, a, _| Some((a, 0))), None);
        assert_eq!(
            solve(&s, "0", b'@', "2", |_, _, a, _| Some((a, 0))),
            Some("0".into())
        );
        assert_eq!(solve(&s, "1", b'@', "2", |_, _, _, _| None), None);
    }
}
