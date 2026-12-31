//! Operation-blind binding of roles across witnessed events. No operator
//! values or equations are used to construct or score a link.
use super::*;
use serde::Deserialize;
use std::collections::{BTreeMap, BTreeSet};

#[derive(Clone, Copy, Serialize, Deserialize, Debug, PartialEq, Eq, Ord, PartialOrd)]
pub struct Link {
    pub from: usize,
    pub to: usize,
    pub order: [usize; 3],
}
#[derive(Clone, Copy, Serialize, Debug)]
pub struct Event {
    pub op: usize,
    pub v: [i64; 3],
}
pub type Graph = Vec<Link>;
impl Link {
    fn apply(&self, x: [i64; 3]) -> [i64; 3] {
        self.order.map(|i| x[i])
    }
}
impl Event {
    fn key(self) -> [i64; 3] {
        let mut a = self.v;
        a.sort();
        a
    }
    fn confirmation(self) -> bool {
        let [a, b, c] = self.key();
        (a * 41 + b * 17 + c * 13 + a * a * 7 + b * b * 3) % 5 < 2
    }
}
pub fn discover(events: &[Event]) -> (Graph, serde_json::Value) {
    let mut family = BTreeMap::<[i64; 3], Vec<Event>>::new();
    let mut known = BTreeMap::new();
    for &e in events {
        known.insert((e.op, e.v[0], e.v[1]), e.v[2]);
        let key = e.key();
        if key[0] != key[1] && key[1] != key[2] {
            family.entry(key).or_default().push(e);
        }
    }
    let mut candidates = BTreeSet::new();
    for group in family.values() {
        if group[0].confirmation() {
            continue;
        }
        for a in group {
            for b in group {
                if a.op == b.op && a.v == b.v {
                    continue;
                }
                let order = b.v.map(|n| a.v.iter().position(|&x| x == n).unwrap());
                candidates.insert(Link {
                    from: a.op,
                    to: b.op,
                    order,
                });
            }
        }
    }
    let mut graph = vec![];
    let mut log = vec![];
    for link in candidates {
        let mut support = [BTreeSet::new(), BTreeSet::new()];
        let mut counter = vec![];
        for &e in events.iter().filter(|e| e.op == link.from) {
            let [a, b, z] = link.apply(e.v);
            if let Some(&other) = known.get(&(link.to, a, b)) {
                if z != other {
                    counter.push((e, a, b, z, other));
                } else {
                    let key = e.key();
                    if key[0] != key[1] && key[1] != key[2] {
                        support[e.confirmation() as usize].insert(key);
                    }
                }
            }
        }
        let keep = counter.is_empty() && support.iter().all(|s| s.len() >= 2);
        if keep {
            graph.push(link);
        }
        log.push(json!({"link":link,"discovery":support[0],"confirmation":support[1],"counterexamples":counter,"kept":keep}));
    }
    (graph, json!(log))
}
pub fn learn(m: &GeneralCraLm, ds: &[Item]) -> Fallible<(Graph, serde_json::Value)> {
    let mut events = vec![];
    let mut attempts = vec![];
    for x in ds {
        let q = Task::from(x);
        let first = revise(0, delta(m, q, 0)?);
        let ok = first == Some(x.answer);
        attempts.push(json!([q.op, q.a, q.b, first, ok]));
        if let Some(y) = first.filter(|_| ok) {
            events.push(Event {
                op: q.op,
                v: [q.a, q.b, y],
            });
        }
    }
    let (rules, candidates) = discover(&events);
    let perm = [2, 0, 3, 1];
    let renamed = events
        .iter()
        .map(|e| Event {
            op: perm[e.op],
            ..*e
        })
        .collect::<Vec<_>>();
    let mut expected = rules
        .iter()
        .map(|r| Link {
            from: perm[r.from],
            to: perm[r.to],
            order: r.order,
        })
        .collect::<Graph>();
    expected.sort();
    if expected != discover(&renamed).0 {
        return Err("rule induction depends on the operator IDs".into());
    }
    let mut control = vec![];
    let mut rng = SplitMix64::new(677);
    for _ in 0..24 {
        let mut corrupt = events.clone();
        for op in 0..OPS.len() {
            let mut outputs: Vec<_> = events
                .iter()
                .filter(|e| e.op == op)
                .map(|e| e.v[2])
                .collect();
            shuffle(&mut outputs, &mut rng);
            for e in corrupt.iter_mut().filter(|e| e.op == op) {
                e.v[2] = outputs.pop().unwrap();
            }
        }
        control.push(discover(&corrupt).0.len());
    }
    Ok((
        rules.clone(),
        json!({"attempts":attempts,"positive":events.len(),"graph":rules,"candidates":candidates,"renaming_equivariant":true,"shuffled_counts":control}),
    ))
}
#[derive(Serialize)]
pub struct Check {
    pub link: Link,
    pub input: [i64; 2],
    pub expected: i64,
    pub prediction: f64,
}
#[derive(Serialize)]
pub struct Evidence {
    pub checks: Vec<Check>,
    pub conflict: bool,
    pub discrepancy: f64,
    pub intrinsic: f64,
}
pub fn inspect(m: &GeneralCraLm, graph: &Graph, q: Task, z: i64) -> Fallible<Evidence> {
    let mut checks = vec![];
    let mut conflict = false;
    let intrinsic = delta(m, q, z)?;
    let mut discrepancy = 0.;
    for r in graph.iter().filter(|r| r.from == q.op) {
        let [a, b, expected] = r.apply([q.a, q.b, z]);
        // Query domain check only. The arithmetic environment cannot return a value here.
        if parse_task(&a.to_string(), OPS[r.to], &b.to_string()).is_err() {
            continue;
        }
        let prediction = delta(m, Task { a, b, op: r.to }, 0)?;
        let error = (prediction - expected as f64).abs();
        discrepancy += error;
        conflict |= prediction.round() != expected as f64;
        checks.push(Check {
            link: *r,
            input: [a, b],
            expected,
            prediction,
        });
    }
    discrepancy /= checks.len().max(1) as f64;
    Ok(Evidence {
        checks,
        conflict,
        discrepancy,
        intrinsic,
    })
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn unrelated_opaque_symbols_can_link_and_be_refuted() {
        let mut stream = vec![];
        for i in 1..31 {
            let v = [i, 51, 99 - i];
            stream.push(Event { op: 41, v });
            stream.push(Event {
                op: 72,
                v: [v[2], v[0], v[1]],
            });
        }
        let r = Link {
            from: 41,
            to: 72,
            order: [2, 0, 1],
        };
        assert!(discover(&stream).0.contains(&r));
        stream.last_mut().unwrap().v[2] = 6;
        assert!(!discover(&stream).0.contains(&r));
    }
    #[test]
    fn no_binding_from_ambiguous_or_missing_events() {
        let mut v = vec![];
        for i in 1..20 {
            v.push(Event {
                op: 5,
                v: [i, i, 98],
            });
            v.push(Event {
                op: 8,
                v: [i, 98, i],
            });
        }
        assert!(discover(&v).0.is_empty());
    }
}
