//! Additional prospective checks. An evaluator may decode the returned
//! question only *after* the model has sealed the two forecasts.
use super::*;
use std::collections::BTreeSet;
fn identify(w: &World, b: &Batch) -> (Layout, usize) {
    for (j, (x, v)) in MATERIAL.into_iter().enumerate() {
        let rows = w.query(x, v);
        let ids =
            b.x.data()
                .chunks_exact(D)
                .map(|r| rows.iter().position(|s| s == r))
                .collect::<Option<Vec<_>>>();
        if let Some(ids) = ids {
            return (ids.try_into().unwrap(), j);
        }
    }
    panic!("unrecognized challenge");
}

pub(super) fn run(
    w: &World,
    m: &GeneralCra,
    scale: f64,
    novel: &[Layout],
    applies: impl Fn(Layout) -> bool,
) -> Result<Value> {
    let pool = MATERIAL.map(|(x, v)| input(w, ORIG, x, v));
    let mut active = m.clone();
    let mut random = m.clone();
    let mut asked = vec![];
    let mut seen = BTreeSet::new();
    let mut pairs = vec![];
    // Same feedback and same materials. Randomly assign a shuffled unused
    // presentation to each distinct query, repeating it for confirmation.
    let mut other = novel.iter();
    for _ in 0..4 {
        let before = active.snapshot()?;
        let Some(q) = active.challenge(&pool, pool.len())? else {
            break;
        };
        assert_eq!(active.snapshot()?, before);
        let (p, j) = identify(w, &q.input);
        assert!(novel.contains(&p) || p == SWAP);
        let (x, v) = MATERIAL[j];
        let r = active.settle(q.pending, &answer(w, applies(p), x, v, scale))?;
        let control = match pairs.iter().find(|&&(a, _)| a == p) {
            Some(&(_, b)) => b,
            None => {
                let b = *other.next().unwrap();
                pairs.push((p, b));
                b
            }
        };
        seen.extend([p, control]);
        let alt = random.defer(random.forward(&input(w, control, x, v), true)?)?;
        let rr = random.settle(alt, &answer(w, applies(control), x, v, scale))?;
        asked.push(
            json!({"layout":p,"control":control,"material":j,"probes":q.probes,
            "finding":r.finding,"control_finding":rr.finding}),
        );
    }
    if asked.is_empty() {
        return Ok(Value::Null);
    }
    // Score only the common unseen set, with identical inputs across all arms.
    let mut hits = [0usize; 3];
    let mut wrong = [0usize; 3];
    let mut n = 0;
    for (j, p) in novel.iter().copied().chain([SWAP]).enumerate() {
        if seen.contains(&p) {
            continue;
        }
        n += 1;
        let (x, v) = super::point(j);
        let q = input(w, p, x, v);
        let good = applies(p);
        let y = answer(w, good, x, v, scale);
        for (k, arm) in [m, &active, &random].into_iter().enumerate() {
            let f = arm.forward(&q, true)?;
            hits[k] += usize::from(correct(&f.output().data()[5 * D..], &y));
            let used = f
                .circuit(0, 5)
                .and_then(|c| c.survey.as_ref())
                .is_some_and(|s| s.applied);
            wrong[k] += usize::from(used && !good);
        }
    }
    Ok(json!({"asked":asked,"n":n,"hits":hits,"false_transfer":wrong}))
}
