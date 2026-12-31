//! Reuse the language model's existing event scan and output vocabulary to
//! propose, consolidate and recall executable bodies and input dependencies.
//! No additional weights or lookup file. Bad or ungrounded decodes fail closed.
use super::{Body, Catalog, Fault, Link, Outcome, Term};
use crate::{
    core::evolution::ReadMode,
    lm::{
        GeneralCraLm, TokenBatch,
        working::{EventBatch, WorkingMode},
    },
    train::Trainer,
};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Decision {
    pub cue: [u32; 5],
    pub token: i64,
}
fn batch(cues: &[[u32; 5]]) -> crate::Result<EventBatch> {
    let events = TokenBatch::from_i64(vec![30, 1], (0..30).collect(), None)?;
    let steps = (0..5)
        .map(|j| cues.iter().map(|x| x[j]).collect())
        .collect();
    Ok(EventBatch { events, steps })
}
fn address(id: usize, i: usize) -> [u32; 5] {
    [26, 16 + id as u32, (i / 10) as u32, (i % 10) as u32, 25]
}

pub fn dependency(context: u32, a: u32, b: u32, rank: std::cmp::Ordering) -> [u32; 5] {
    [
        27,
        context,
        a,
        b,
        match rank {
            std::cmp::Ordering::Less => 15,
            std::cmp::Ordering::Equal => 16,
            std::cmp::Ordering::Greater => 17,
        },
    ]
}
impl GeneralCraLm {
    pub fn cognitive_tokens(&self, keys: &[[u32; 5]]) -> crate::Result<Vec<i64>> {
        if self.config().vocab_size != 30 {
            return Err(crate::Error::Config(
                "cognitive code requires 30 event symbols".into(),
            ));
        }
        let mut out = vec![];
        for cues in keys.chunks(128) {
            let z = self.forward_events(&batch(cues)?, ReadMode::Full, WorkingMode::Learned)?;
            for row in z.logits().data().chunks_exact(30) {
                out.push((0..30).max_by(|&i, &j| row[i].total_cmp(&row[j])).unwrap() as i64);
            }
        }
        Ok(out)
    }
    pub fn propose_order(&self, id: usize, options: &[usize]) -> crate::Result<Vec<usize>> {
        if id >= 12 || options.iter().any(|&x| x > 10) || self.config().vocab_size != 30 {
            return Err(crate::Error::Config(
                "outside cognitive address space".into(),
            ));
        }
        let z = self.forward_events(
            &batch(&[address(id, 1)])?,
            ReadMode::Full,
            WorkingMode::Learned,
        )?;
        let scores = z.logits().data();
        let mut order = options.to_vec();
        order.sort_by(|i, j| {
            scores
                .get(8 + 2 * j)
                .unwrap_or(&f64::NEG_INFINITY)
                .total_cmp(scores.get(8 + 2 * i).unwrap_or(&f64::NEG_INFINITY))
        });
        Ok(order)
    }
    /// The network ranks existing leaves, the constructor tests combinations
    /// and freezes one before seeing the review data. A failed review adds nothing.
    pub fn form_unit(
        &self,
        host: &mut impl super::Host<i64>,
        prior: &Catalog<i64>,
        fit: &[super::formation::Observation],
        review: &[super::formation::Observation],
    ) -> Outcome<(Catalog<i64>, Vec<usize>)> {
        let leaves = prior
            .bodies()
            .iter()
            .enumerate()
            .filter_map(|(i, b)| matches!(b, Body::Leaf).then_some(i))
            .collect::<Vec<_>>();
        let rank = self
            .propose_order(prior.bodies().len(), &leaves)
            .map_err(|_| Fault::Invalid)?;
        let next = super::formation::acquire(host, prior, fit, review, &rank)?;
        Ok((next, rank))
    }
    /// Decode a self-delimiting tree per unit, then check references including
    /// unexecuted branches. The support text and verified training trees are gone.
    pub fn recall_catalog(&self, leaf_count: usize) -> Outcome<Catalog<i64>> {
        let n = *self
            .cognitive_tokens(&[address(0, 0)])
            .map_err(|_| Fault::Invalid)?
            .first()
            .ok_or(Fault::Invalid)? as usize;
        if n < leaf_count || n > 12 || leaf_count == 0 {
            return Err(Fault::Invalid);
        }
        let mut bodies = vec![Body::Leaf; leaf_count];
        for id in leaf_count..n {
            let keys = (0..100).map(|j| address(id, j)).collect::<Vec<_>>();
            let tokens = self.cognitive_tokens(&keys).map_err(|_| Fault::Invalid)?;
            bodies.push(decode(&tokens)?);
        }
        Catalog::new(bodies)
    }
}
impl Trainer {
    pub fn rehearse_cognition(&mut self, rows: &[Decision], lr: f64) -> crate::Result<f64> {
        if rows.is_empty()
            || self.model().config().vocab_size != 30
            || rows.iter().any(|r| !(0..30).contains(&r.token))
        {
            return Err(crate::Error::Value(
                "invalid cognitive rehearsal batch".into(),
            ));
        }
        let b = batch(&rows.iter().map(|x| x.cue).collect::<Vec<_>>())?;
        let y = rows.iter().map(|x| x.token).collect::<Vec<_>>();
        Ok(self
            .train_events(&[], &b, &y, WorkingMode::Learned, lr)?
            .loss)
    }
}
fn encode(t: &Term<i64>, tokens: &mut Vec<i64>) -> Outcome<()> {
    match t {
        Term::Slot(i) if *i < 4 => tokens.push(*i as i64),
        Term::Literal(v @ (-1..=1)) => tokens.push(5 + v),
        Term::Call { unit, port, args } if *unit <= 10 && *port < 2 => {
            tokens.push((8 + unit * 2 + port) as i64);
            for a in args {
                encode(a, tokens)?;
            }
        }
        Term::Select { test, yes, no } => {
            tokens.push(7);
            for a in [&test[0], &test[1], yes, no] {
                encode(a, tokens)?;
            }
        }
        _ => return Err(Fault::Invalid),
    }
    Ok(())
}
fn decode(tokens: &[i64]) -> Outcome<Body<i64>> {
    fn read(t: &mut std::slice::Iter<'_, i64>, depth: usize) -> Outcome<Term<i64>> {
        if depth > 12 {
            return Err(Fault::Invalid);
        }
        let k = *t.next().ok_or(Fault::Invalid)?;
        let mut sub = || read(t, depth + 1).map(Box::new);
        Ok(match k {
            0..=3 => Term::Slot(k as usize),
            4..=6 => Term::Literal(k - 5),
            7 => Term::Select {
                test: [sub()?, sub()?],
                yes: sub()?,
                no: sub()?,
            },
            8..=29 => Term::Call {
                unit: (k as usize - 8) / 2,
                port: k as usize % 2,
                args: [sub()?, sub()?],
            },
            _ => return Err(Fault::Invalid),
        })
    }
    let mut t = tokens.iter();
    let header = *t.next().ok_or(Fault::Invalid)? as usize;
    if header >= 28 {
        return Err(Fault::Invalid);
    }
    let mut take = |n| (0..n).map(|_| read(&mut t, 0)).collect::<Outcome<Vec<_>>>();
    let axis = header % 2;
    let n = 1 + ((header >> 1) & 1);
    if header < 8 {
        Ok(Body::Scan {
            axis,
            start: take(n)?,
            alternate: if header & 4 != 0 {
                Some(take(n)?)
            } else {
                None
            },
            step: take(n)?,
        })
    } else {
        Ok(Body::Share {
            source: (header - 8) / 4,
            axis,
            alternate: if header & 2 != 0 {
                Some(take(1)?)
            } else {
                None
            },
        })
    }
}
pub fn consolidate(c: &Catalog<i64>) -> Outcome<Vec<Decision>> {
    let mut out = vec![Decision {
        cue: address(0, 0),
        token: c.bodies().len() as i64,
    }];
    if c.bodies().len() > 12 || !matches!(c.bodies().first(), Some(Body::Leaf)) {
        return Err(Fault::Invalid);
    }
    let mut composed = false;
    for (id, b) in c.bodies().iter().enumerate() {
        let mut tokens = vec![];
        match b {
            Body::Leaf if !composed => continue,
            Body::Scan {
                axis,
                start,
                alternate,
                step,
            } => {
                tokens.push(
                    (axis + 2 * (step.len() - 1) + 4 * usize::from(alternate.is_some())) as i64,
                );
                for t in start.iter().chain(alternate.iter().flatten()).chain(step) {
                    encode(t, &mut tokens)?;
                }
            }
            Body::Share {
                source,
                axis,
                alternate,
            } if *source < 5 => {
                tokens.push((8 + 4 * source + axis + 2 * usize::from(alternate.is_some())) as i64);
                for t in alternate.iter().flatten() {
                    encode(t, &mut tokens)?;
                }
            }
            _ => return Err(Fault::Invalid),
        }
        composed = true;
        if tokens.len() > 100 || decode(&tokens)? != *b {
            return Err(Fault::Invalid);
        }
        for (i, token) in tokens.into_iter().enumerate() {
            out.push(Decision {
                cue: address(id, i),
                token,
            });
        }
    }
    Ok(out)
}

/// Convert opaque binary links to a dependency graph. Grouping depth is visible.
/// Neither left-to-right order nor a precedence table is built into this walk.
pub fn connect(
    ops: &[(u32, usize)],
    mut decide: impl FnMut(usize, usize) -> Outcome<bool>,
    mut resolve: impl FnMut(u32) -> Outcome<usize>,
) -> Outcome<(Vec<Link>, Vec<usize>)> {
    let n = ops.len() + 1;
    let mut stack = Vec::new();
    let mut slots = vec![0];
    let mut links = vec![];
    let mut order = vec![];
    let mut reduce = |i: usize, s: &mut Vec<usize>| -> Outcome<()> {
        let right = s.pop().ok_or(Fault::Invalid)?;
        let left = s.pop().ok_or(Fault::Invalid)?;
        s.push(n + links.len());
        links.push(Link {
            unit: resolve(ops[i].0)?,
            port: 0,
            left,
            right,
        });
        order.push(i);
        Ok(())
    };
    for i in 0..ops.len() {
        while let Some(&top) = stack.last() {
            if !decide(top, i)? {
                break;
            }
            stack.pop();
            reduce(top, &mut slots)?;
        }
        stack.push(i);
        slots.push(i + 1);
    }
    while let Some(i) = stack.pop() {
        reduce(i, &mut slots)?;
    }
    Ok((links, order))
}

/// Two possible reductions of three operands. Prefer experiments that separate
/// the outcomes. Ask for the intermediate only if the endpoints are tied.
/// A single example cannot confirm a decision and inconsistent feedback fails.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Trial {
    pub input: [i64; 3],
    pub predictions: [[i64; 2]; 2],
    pub end: i64,
    pub hint: Option<i64>,
    pub choice: usize,
}
pub fn infer_dependency(
    cue: [u32; 5],
    inputs: impl IntoIterator<Item = [i64; 3]>,
    mut predict: impl FnMut(usize, [i64; 2]) -> Option<i64>,
    mut feedback: impl FnMut([i64; 3], bool) -> Option<(i64, Option<i64>)>,
) -> Outcome<(Decision, Vec<Trial>)> {
    let mut picks = vec![];
    let mut seen = std::collections::BTreeSet::new();
    for v @ [a, b, c] in inputs {
        if !seen.insert(v) {
            continue;
        }
        let (Some(x), Some(y)) = (predict(0, [a, b]), predict(1, [b, c])) else {
            continue;
        };
        let (Some(f), Some(g)) = (predict(1, [x, c]), predict(0, [a, y])) else {
            continue;
        };
        if [x, f] == [y, g] {
            continue;
        }
        picks.push((f == g, v, [[x, f], [y, g]]));
        if picks.iter().filter(|v| !v.0).count() >= 2 {
            break;
        }
    }
    picks.sort_by_key(|p| p.0);
    if picks.len() < 2 {
        return Err(Fault::Stalled);
    }
    let mut trials = vec![];
    for (ask, input, predictions) in picks.into_iter().take(2) {
        let (end, hint) = feedback(input, ask).ok_or(Fault::Stalled)?;
        if ask != hint.is_some() {
            return Err(Fault::Stalled);
        }
        let choice = predictions
            .iter()
            .position(|p| p[1] == end && hint.is_none_or(|z| p[0] == z))
            .ok_or(Fault::Stalled)?;
        trials.push(Trial {
            input,
            predictions,
            end,
            hint,
            choice,
        });
    }
    if trials[0].choice != trials[1].choice {
        return Err(Fault::Stalled);
    }
    Ok((
        Decision {
            cue,
            token: trials[0].choice as i64 + 20,
        },
        trials,
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn codec_checks_branches_and_forward_references() {
        let b = Body::Scan {
            axis: 1,
            start: vec![Term::Literal(0)],
            alternate: Some(vec![Term::Literal(-1)]),
            step: vec![Term::Select {
                test: [Box::new(Term::Slot(1)), Box::new(Term::Slot(2))],
                yes: Box::new(Term::Call {
                    unit: 0,
                    port: 0,
                    args: [Box::new(Term::Slot(2)), Box::new(Term::Slot(0))],
                }),
                no: Box::new(Term::Slot(2)),
            }],
        };
        let cat = Catalog::new(vec![Body::Leaf, b.clone()]).unwrap();
        let tokens = consolidate(&cat)
            .unwrap()
            .into_iter()
            .skip(1)
            .map(|d| d.token)
            .collect::<Vec<_>>();
        assert_eq!(decode(&tokens), Ok(b));
        for i in 0..tokens.len() {
            assert_eq!(decode(&tokens[..i]), Err(Fault::Invalid));
        }
        assert_eq!(decode(&[29]), Err(Fault::Invalid));
        assert_eq!(
            Catalog::new(vec![Body::Leaf, decode(&[0, 5, 10, 1, 2]).unwrap()]),
            Err(Fault::Invalid)
        );
    }
    #[test]
    fn changing_the_decision_changes_dependencies() {
        let ops = [(11, 0), (11, 0)];
        let (l, p) = connect(&ops, |_, _| Ok(true), |_| Ok(0)).unwrap();
        let (r, q) = connect(&ops, |_, _| Ok(false), |_| Ok(0)).unwrap();
        assert_eq!((p, q), (vec![0, 1], vec![1, 0]));
        assert_eq!((l[1].left, l[1].right), (3, 2));
        assert_eq!((r[1].left, r[1].right), (0, 3));
        assert_eq!(
            connect(&ops, |_, _| Err(Fault::Stalled), |_| Ok(0)),
            Err(Fault::Stalled)
        );
    }
    #[test]
    fn a_tied_result_requires_distinguishing_evidence() {
        let p = [[1, 2, 3], [5, 7, 4]];
        let run = |_: usize, [a, b]: [i64; 2]| Some(a ^ b);
        let cue = [0; 5];
        let q = infer_dependency(cue, p, run, |[a, b, c], _| Some((a ^ b ^ c, None)));
        assert_eq!(q, Err(Fault::Stalled));
        let (d, v) = infer_dependency(cue, p, run, |[a, b, c], ask| {
            Some((a ^ b ^ c, ask.then_some(b ^ c)))
        })
        .unwrap();
        assert_eq!(d.token, 21);
        assert!(v.iter().all(|t| t.hint.is_some()));
        let inconsistent = infer_dependency(cue, p, run, |[a, b, c], _| {
            Some((a ^ b ^ c, Some(if a == 1 { a ^ b } else { b ^ c })))
        });
        assert_eq!(inconsistent, Err(Fault::Stalled));
        assert_eq!(
            infer_dependency(cue, [p[0]; 2], run, |_, _| unreachable!()),
            Err(Fault::Stalled)
        );
    }
    #[test]
    fn incompatible_neural_vocabulary_is_rejected() {
        let m = GeneralCraLm::fresh(31, 8, 32, 101).unwrap();
        assert!(m.cognitive_tokens(&[[1; 5]]).is_err());
        assert_eq!(m.recall_catalog(1), Err(Fault::Invalid));
    }
}
