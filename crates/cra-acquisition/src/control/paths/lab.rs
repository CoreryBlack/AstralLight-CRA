//! Examiner, independent of the discovered controller. Only observe() is
//! exposed to discovery. Direct edges are reserved for evaluation.
use super::*;
use serde_json::{Value, json};

#[derive(Clone, Copy)]
pub enum Lab {
    Standard(World),
    Cycle,
    Contest,
    Hybrid,
}
impl Lab {
    pub fn named(key: &str) -> Result<Self> {
        Ok(match key {
            "D" => Self::Cycle,
            "E" => Self::Contest,
            "F" => Self::Hybrid,
            _ => Self::Standard(World::named(key)?),
        })
    }
    fn order(self, q: &str, e: &Expression) -> Result<Vec<usize>> {
        if let Self::Standard(w) = self {
            return Ok(w.evaluate(q)?.1);
        }
        let beats = |i: usize, j: usize| {
            let (a, b) = (e.ops[i], e.ops[j]);
            if e.depths[i] != e.depths[j] {
                return e.depths[i] > e.depths[j];
            }
            a == b || b == 3 || matches!((a, b), (0, 1) | (1, 2) | (2, 0))
        };
        let mut order = vec![];
        if matches!(self, Self::Cycle) {
            let mut stack = vec![];
            for i in 0..e.ops.len() {
                while let Some(&j) = stack.last() {
                    if !beats(j, i) {
                        break;
                    }
                    stack.pop();
                    order.push(j + 1);
                }
                stack.push(i)
            }
            order.extend(stack.into_iter().rev().map(|i| i + 1));
        } else {
            // Winner of a full left fold among unconsumed occurrences.
            let mut pending = (0..e.ops.len()).collect::<std::collections::BTreeSet<_>>();
            while let Some(&start) = pending.first() {
                let mut w = start;
                for &candidate in pending.iter().skip(1) {
                    if !beats(w, candidate) {
                        w = candidate
                    } else if matches!(self, Self::Hybrid) && e.ops[w] != 0 {
                        break;
                    }
                }
                pending.remove(&w);
                order.push(w + 1);
            }
        }
        Ok(order)
    }
    pub(super) fn evaluate(self, q: &str, c: Option<Clamp>) -> Result<(Number, Graph)> {
        let e = Expression::parse(q)?;
        let n = e.values.len();
        if let Some(x) = c {
            ensure!((1..n).contains(&x.position), "invalid occurrence")
        }
        // Interval endpoints identify operands without using Graph::run.
        let mut ends = (0..n)
            .map(|i| (i, (i + 1, e.values[i])))
            .collect::<BTreeMap<_, _>>();
        let mut edges = BTreeMap::new();
        for i in self.order(q, &e)? {
            let (l, x) = ends.remove(&(i - 1)).context("missing left")?;
            let (&end, &(r, y)) = ends.range(i..).next().context("missing right")?;
            let value = match c {
                Some(x) if x.position == i => Number::integer(x.value),
                _ => x.apply(e.ops[i - 1], y)?,
            };
            edges.insert(n + i, [l, r]);
            ends.insert(end, (n + i, value));
        }
        let (root, value) = ends[&(n - 1)];
        Ok((value, Graph { root, edges }))
    }
}
impl Environment for Lab {
    fn observe(&mut self, q: &str, c: Option<Clamp>) -> Result<Number> {
        Ok(self.evaluate(q, c)?.0)
    }
}

fn legacy(mut rules: Vec<Rule>, lesson: &Lesson) -> Result<Value> {
    let mut first = None;
    let mut after_values = rules.clone();
    for o in &lesson.evidence {
        let e = Expression::parse(&o.question)?;
        if o.force.is_none() {
            after_values.retain(|r| {
                r.execute(&e)
                    .is_ok_and(|x| x.answer.to_string() == o.observed)
            })
        }
        let mut groups = BTreeMap::new();
        rules.retain(|r| {
            let order = r.plan(&e).iter().map(|a| a.position).collect::<Vec<_>>();
            let Ok(run) = Graph::from_order(&e, &order).and_then(|g| g.run(&e, o.force)) else {
                return false;
            };
            *groups.entry(run.answer.to_string()).or_insert(0usize) += 1;
            run.answer.to_string() == o.observed
        });
        if o.force.is_some() && groups.len() > 1 && first.is_none() {
            first = Some(json!({"probe":o,"votes":groups}))
        }
    }
    Ok(json!({"values_only":after_values.len(),"including_clamps":rules.len(),"first_split":first}))
}
pub fn fixture() -> Result<Value> {
    let (old, _) = cycle()?;
    let mut out = BTreeMap::new();
    for key in ["A", "B", "C", "D", "E", "F"] {
        let mut lab = Lab::named(key)?;
        let dry = discover(&mut lab, SEED, 128, false)?;
        let lesson = discover(&mut lab, SEED, 128, true)?;
        let c = lesson.controller()?;
        let (mut total, mut exact, mut edges, mut perturbed, mut interventions) = (0, 0, 0, 0, 0);
        for a in OPS {
            for b in OPS {
                for d in OPS {
                    for q in [
                        format!("37{a}13{b}7{d}3"),
                        format!("(37{a}13){b}(7{d}3)"),
                        format!("37{a}(13{b}(7{d}3))"),
                        format!("37{a}13{b}7{d}3+19*2"),
                    ] {
                        ensure!(
                            !lesson.evidence.iter().any(|o| o.question == q),
                            "test contamination"
                        );
                        let (y, target) = lab.evaluate(&q, None)?;
                        let run = c.solve(&q)?;
                        total += 1;
                        exact += usize::from(y == run.answer);
                        edges += usize::from(target == run.graph);
                        let e = Expression::parse(&q)?;
                        for position in 1..e.values.len() {
                            let force = Some(Clamp {
                                position,
                                value: 31,
                            });
                            let expected = lab.observe(&q, force)?;
                            interventions += 1;
                            perturbed +=
                                usize::from(run.graph.clone().run(&e, force)?.answer == expected);
                        }
                    }
                }
            }
        }
        let prior = old.rules.get(key).cloned().unwrap_or_else(hypotheses);
        let targeted = if old.rules.contains_key(key) {
            Some(audit(&old, key, &mut lab, 128)?)
        } else {
            None
        };
        out.insert(key,json!({"targeted":targeted,"v6_initial":prior.len(),"v6":legacy(prior,&lesson)?,
            "values_only_unresolved":dry.unresolved,"values_only_calls":dry.evidence.len(),
            "calls":lesson.evidence.len(),"lesson":lesson,
            "holdout":{"total":total,"answers":exact,"graphs":edges,"clamps":interventions,"verified_clamps":perturbed},
            "example":c.solve("2+3×(4+1)")?,"same_value":c.solve("2+3+4")?,"cycle_case":c.solve("8+5-3*2")?}));
    }
    Ok(json!({"worlds":out,"optimizer_steps":0}))
}
