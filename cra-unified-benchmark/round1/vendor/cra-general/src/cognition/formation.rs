//! Propose and challenge vector transitions over opaque, previously learned leaves.
//! A stream is a representation chosen by the host. The learner sees examples
//! with whole outputs, never desired intermediate states or meaningful unit IDs.
use super::{Body, Catalog, Fault, Host, Outcome, Term};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Observation {
    pub input: [i64; 2],
    pub output: Vec<i64>,
}
type Expr = Term<i64>;
type Rows = Vec<(Vec<i64>, Vec<i64>)>;

struct Column {
    term: Expr,
    cost: usize,
    values: Vec<i64>,
}
fn insert(cols: &mut Vec<Column>, seen: &mut BTreeSet<Vec<i64>>, col: Column) {
    if seen.insert(col.values.clone()) {
        cols.push(col);
    }
}
// Collapse expressions only on construction data. Validation always executes
// the chosen body on the original whole inputs, including unseen stream lengths.
fn columns(
    h: &mut impl Host<i64>,
    rows: &Rows,
    leaves: &[usize],
    limit: usize,
) -> Outcome<Vec<Column>> {
    let mut cols = vec![];
    let mut seen = BTreeSet::new();
    for i in 0..rows[0].0.len() {
        insert(
            &mut cols,
            &mut seen,
            Column {
                term: Term::Slot(i),
                cost: 0,
                values: rows.iter().map(|v| v.0[i]).collect(),
            },
        );
    }
    for x in [0, 1, -1] {
        insert(
            &mut cols,
            &mut seen,
            Column {
                term: Term::Literal(x),
                cost: 0,
                values: vec![x; rows.len()],
            },
        );
    }
    let mut cache = BTreeMap::new();
    for cost in 1..=limit {
        let n = cols.len();
        for i in 0..n {
            for j in 0..n {
                if cols[i].cost + cols[j].cost + 1 != cost {
                    continue;
                }
                for &unit in leaves {
                    let mut values = Vec::with_capacity(rows.len());
                    for (&x, &y) in cols[i].values.iter().zip(&cols[j].values) {
                        let v = cache
                            .entry((unit, x, y))
                            .or_insert_with(|| h.leaf(unit, [x, y]));
                        match *v {
                            Ok(z) => values.push(z),
                            Err(Fault::Unavailable(_)) => break,
                            Err(e) => return Err(e),
                        }
                    }
                    if values.len() != rows.len() {
                        continue;
                    }
                    let term = Term::Call {
                        unit,
                        port: 0,
                        args: [
                            Box::new(cols[i].term.clone()),
                            Box::new(cols[j].term.clone()),
                        ],
                    };
                    insert(&mut cols, &mut seen, Column { term, cost, values });
                    if cols.len() > 4096 {
                        return Err(Fault::Exhausted);
                    }
                }
            }
        }
    }
    Ok(cols)
}

fn fit(h: &mut impl Host<i64>, rows: &Rows, leaves: &[usize], depth: usize) -> Outcome<Vec<Expr>> {
    if rows.len() < 3 {
        return Err(Fault::Stalled);
    }
    let width = rows[0].1.len();
    let cols = columns(h, rows, leaves, depth)?;
    let mut matches = vec![vec![]; width];
    let mut full = vec![];
    for (k, options) in matches.iter_mut().enumerate() {
        let mut seen = BTreeSet::new();
        for (id, col) in cols.iter().enumerate() {
            let mask = col
                .values
                .iter()
                .zip(rows)
                .map(|(v, r)| *v == r.1[k])
                .collect::<Vec<_>>();
            if mask.iter().all(|&x| x) {
                full.push(col.term.clone());
            }
            if mask.contains(&true) && seen.insert(mask.clone()) {
                options.push((id, mask));
            }
        }
    }
    if full.len() == width {
        return Ok(full);
    }
    // One predicate can control multiple outputs. Fit each branch to all
    // observations on that side. No arithmetic predicates or update templates.
    let mut best = None;
    let mut tested = BTreeSet::new();
    for a in &cols {
        for b in &cols {
            let mut cost = a.cost + b.cost;
            if cost > depth {
                break;
            }
            let test = a
                .values
                .iter()
                .zip(&b.values)
                .map(|(&x, &y)| h.test(x, y))
                .collect::<Vec<_>>();
            if !test.contains(&false) || !test.contains(&true) || !tested.insert(test.clone()) {
                continue;
            }
            let mut out = vec![];
            for group in &matches {
                let find = |side| {
                    group
                        .iter()
                        .find(|(_, mask)| {
                            mask.iter()
                                .zip(&test)
                                .all(|(&hit, &cond)| cond != side || hit)
                        })
                        .map(|(i, _)| &cols[*i])
                };
                let (Some(yes), Some(no)) = (find(true), find(false)) else {
                    break;
                };
                if yes.term == no.term {
                    out.push(yes.term.clone());
                    cost += yes.cost;
                } else {
                    out.push(Term::Select {
                        test: [Box::new(a.term.clone()), Box::new(b.term.clone())],
                        yes: Box::new(yes.term.clone()),
                        no: Box::new(no.term.clone()),
                    });
                    cost += 1 + yes.cost + no.cost;
                }
            }
            if out.len() == width && best.as_ref().is_none_or(|(score, _)| cost < *score) {
                best = Some((cost, out));
            }
        }
    }
    best.map(|(_, terms)| terms).ok_or(Fault::Stalled)
}

fn rows(h: &impl Host<i64>, data: &[Observation], axis: usize) -> Outcome<[Rows; 3]> {
    let mut starts = [vec![], vec![], vec![]];
    let mut known = BTreeMap::new();
    let width = data.first().ok_or(Fault::Stalled)?.output.len();
    if !(1..=2).contains(&width) {
        return Err(Fault::Invalid);
    }
    for item in data {
        let (boundary, seq) = h.stream(item.input[axis])?;
        let other = item.input[1 - axis];
        if item.output.len() != width {
            return Err(Fault::Invalid);
        }
        if let Some(y) = known.insert((boundary, seq, other), &item.output)
            && *y != item.output
        {
            return Err(Fault::Invalid);
        }
    }
    for ((boundary, seq, x), out) in &known {
        let Some((&last, prior)) = seq.split_last() else {
            starts[usize::from(*boundary)].push((vec![*x], (*out).clone()));
            continue;
        };
        if let Some(prev) = known.get(&(*boundary, prior.to_vec(), *x)) {
            let mut input = vec![*x, last];
            input.extend_from_slice(prev);
            starts[2].push((input, (*out).clone()));
        }
    }
    Ok(starts)
}

pub fn agrees(
    h: &mut impl Host<i64>,
    catalog: &Catalog<i64>,
    id: usize,
    data: &[Observation],
) -> bool {
    !data.is_empty()
        && data.iter().all(|e| {
            !e.output.is_empty()
                && e.output.len() <= 2
                && catalog.has_port(id, e.output.len() - 1)
                && !catalog.has_port(id, e.output.len())
                && catalog
                    .run(h, id, e.input)
                    .is_ok_and(|v| v[..e.output.len()] == e.output)
        })
}

/// Try reuse before synthesis. The prior supplies a preference over leaf IDs
/// from the current network. It cannot overrule any contrary experience.
pub fn propose(
    h: &mut impl Host<i64>,
    prior: &Catalog<i64>,
    data: &[Observation],
    leaves: &[usize],
) -> Outcome<Body<i64>> {
    if leaves.is_empty()
        || leaves
            .iter()
            .any(|&i| !matches!(prior.bodies().get(i), Some(Body::Leaf)))
    {
        return Err(Fault::Invalid);
    }
    let verify = |h: &mut _, candidate: &Body<i64>| {
        let mut bodies = prior.bodies().to_vec();
        let id = bodies.len();
        bodies.push(candidate.clone());
        Catalog::new(bodies).is_ok_and(|c| agrees(h, &c, id, data))
    };
    for axis in 0..2 {
        let [pos, neg, trans] = rows(h, data, axis)?;
        if pos.is_empty() {
            continue;
        }
        let alternate = if neg.is_empty() {
            None
        } else {
            match fit(h, &neg, leaves, 1) {
                Ok(y) => Some(y),
                Err(Fault::Stalled) => continue,
                Err(e) => return Err(e),
            }
        };
        for (id, body) in prior.bodies().iter().enumerate() {
            if matches!(body, Body::Scan { .. }) {
                let alias = Body::Share {
                    source: id,
                    axis,
                    alternate: alternate.clone(),
                };
                if verify(h, &alias) {
                    return Ok(alias);
                }
            }
        }
        if trans.len() < 8 {
            continue;
        }
        let start = match fit(h, &pos, leaves, 1) {
            Ok(y) => y,
            Err(Fault::Stalled) => continue,
            Err(e) => return Err(e),
        };
        for depth in 0..=3 {
            match fit(h, &trans, leaves, depth) {
                Ok(step) => {
                    let body = Body::Scan {
                        axis,
                        start: start.clone(),
                        alternate: alternate.clone(),
                        step,
                    };
                    if verify(h, &body) {
                        return Ok(body);
                    }
                }
                Err(Fault::Stalled) => (),
                Err(e) => return Err(e),
            }
        }
    }
    Err(Fault::Stalled)
}

/// The validation examples cannot influence the choice of program. A failed
/// review never mutates the old catalog. Reject repeated evidence across sets.
pub fn acquire(
    h: &mut impl Host<i64>,
    prior: &Catalog<i64>,
    examples: &[Observation],
    checks: &[Observation],
    leaves: &[usize],
) -> Outcome<Catalog<i64>> {
    let mut seen = BTreeSet::new();
    if examples.iter().chain(checks).any(|x| !seen.insert(x.input)) {
        return Err(Fault::Invalid);
    }
    let mut gate = super::Evidence::new(examples.len(), checks.len())?;
    for event in examples {
        gate.receive::<Fault>(
            event.clone(),
            |records| propose(h, prior, records, leaves),
            |_, _, _| Err(Fault::Invalid),
        )?;
    }
    for event in checks {
        gate.receive::<Fault>(
            event.clone(),
            |_| Err(Fault::Invalid),
            |_, body, review| {
                let mut bodies = prior.bodies().to_vec();
                let id = bodies.len();
                bodies.push(body.clone());
                Ok(agrees(h, &Catalog::new(bodies)?, id, review))
            },
        )?;
    }
    if gate.phase() != super::Phase::Accepted {
        return Err(Fault::Stalled);
    }
    let mut bodies = prior.bodies().to_vec();
    bodies.push(gate.candidate().ok_or(Fault::Stalled)?.clone());
    Catalog::new(bodies)
}

#[cfg(test)]
mod tests {
    use super::*;
    struct Tape;
    impl Host<i64> for Tape {
        fn enter(&mut self, _: usize, _: [i64; 2]) -> Outcome<()> {
            Ok(())
        }
        fn leaf(&mut self, _: usize, [a, b]: [i64; 2]) -> Outcome<i64> {
            Ok(a ^ b)
        }
        fn test(&mut self, a: i64, b: i64) -> bool {
            a == b
        }
        fn stream(&self, x: i64) -> Outcome<(bool, Vec<i64>)> {
            Ok((
                false,
                (0..(64 - x.leading_zeros()))
                    .rev()
                    .map(|i| (x >> i) & 1)
                    .collect(),
            ))
        }
    }
    fn examples(n: std::ops::Range<i64>) -> Vec<Observation> {
        n.flat_map(|x| {
            [6, 7, 8].map(|context| Observation {
                input: [x, context],
                output: vec![i64::from(x.count_ones() % 2)],
            })
        })
        .collect()
    }
    #[test]
    fn anonymous_parity_and_reuse_without_arithmetic_leaves() {
        let old = Catalog::new(vec![Body::Leaf]).unwrap();
        let data = examples(0..22);
        let test = examples(43..57);
        let c = acquire(&mut Tape, &old, &data, &test, &[0]).unwrap();
        assert!(agrees(&mut Tape, &c, 1, &examples(325..373)));
        let alias = acquire(&mut Tape, &c, &data, &test, &[0]).unwrap();
        assert!(matches!(&alias.bodies()[2], Body::Share { source: 1, .. }));
        assert_eq!(old.bodies(), &[Body::Leaf]);
    }
    #[test]
    fn corrupted_review_and_repeated_evidence_never_promote() {
        let old = Catalog::new(vec![Body::Leaf]).unwrap();
        let data = examples(0..22);
        let mut test = examples(44..47);
        test[0].output[0] ^= 1;
        assert_eq!(
            acquire(&mut Tape, &old, &data, &test, &[0]),
            Err(Fault::Stalled)
        );
        assert_eq!(
            acquire(&mut Tape, &old, &data, &data[..1], &[0]),
            Err(Fault::Invalid)
        );
        assert_eq!(old.bodies().len(), 1);
    }
}
