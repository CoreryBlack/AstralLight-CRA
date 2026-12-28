//! Read-only post-hoc diagnostics. No optimizer or test-time feedback.
use super::*;

struct Pullback {
    slots: Vec<f64>,
    params: Vec<f64>,
}
fn pullback(m: &GeneralCraLm, q: Task, z: i64, gold: i64) -> Fallible<Pullback> {
    let f = trace(m, &[(q, z)])?;
    let e = score(f.logits().data()) - (gold - z) as f64 / SCALE;
    let mut seed = vec![0.; 3 * V];
    seed[2 * V + 10] = e;
    seed[2 * V + 11] = -e;
    let g = f.backward(&Tensor::from_vec(vec![1, 3, V], seed)?)?;
    let read = g.node("core.read").ok_or("missing read")?;
    assert_eq!(read.len(), 3 * 4 * WIDTH);
    let slots = read[2 * 4 * WIDTH..]
        .chunks_exact(WIDTH)
        .map(|x| dot(x, x).sqrt())
        .collect();
    let params = g
        .params()
        .iter()
        .filter(|(name, _)| name.starts_with("core."))
        .flat_map(|(_, v)| v.iter().copied())
        .collect();
    Ok(Pullback { slots, params })
}
fn swaps(m: &GeneralCraLm, part: &str) -> Fallible<serde_json::Value> {
    let mut pairs = vec![];
    let mut same_first = 0;
    let mut same_last = 0;
    let mut both = 0;
    let mut changed_gate = 0;
    for x in split(part)? {
        if x.op % 2 != 0 || x.a == x.b || (part == "test" && x.a > x.b) {
            continue;
        }
        let left = answer(m, Task::from(&x), true)?;
        let right = answer(
            m,
            Task {
                a: x.b,
                b: x.a,
                op: x.op,
            },
            true,
        )?;
        same_first += usize::from(left.first.is_some() && left.first == right.first);
        same_last += usize::from(left.last.is_some() && left.last == right.last);
        both += usize::from(left.last == Some(x.answer) && right.last == Some(x.answer));
        changed_gate += usize::from(left.rejected != right.rejected);
        pairs.push(json!({"item":x,"forward":left,"reverse":right}));
    }
    Ok(
        json!({"n":pairs.len(),"same_valid_first":same_first,"same_valid_last":same_last,"both_last_correct":both,"different_rejection":changed_gate,"pairs":pairs}),
    )
}
pub(super) fn run(t: &Trainer) -> Fallible<()> {
    let fp = fingerprint(t);
    let m = t.model();
    let mut rows = vec![];
    let mut aligned = 0;
    let mut opposed = 0;
    let mut nonzero = 0;
    for x in subset("train") {
        let q = Task::from(&x);
        let Some(z) = revise(0, delta(m, q, 0)?) else {
            continue;
        };
        if z == x.answer {
            continue;
        }
        let a = pullback(m, q, 0, x.answer)?;
        let b = pullback(m, q, z, x.answer)?;
        let norm = |v: &[f64]| dot(v, v).sqrt();
        let scale = norm(&a.params) * norm(&b.params);
        let cosine = if scale > 0. {
            dot(&a.params, &b.params) / scale
        } else {
            0.
        };
        nonzero += usize::from(a.slots.iter().chain(&b.slots).all(|&n| n > 0.));
        aligned += usize::from(cosine > 0.);
        opposed += usize::from(cosine < 0.);
        rows.push(
            json!({"item":x,"first":z,"generation":a.slots,"review":b.slots,"core_cosine":cosine}),
        );
    }
    let result = json!({"checkpoint":fp,"valid_training_mistakes":rows.len(),"nonzero_all_slots":nonzero,"aligned":aligned,"opposed":opposed,"gradients":rows,"test":swaps(m,"test")?,"sealed":swaps(m,"sealed")?});
    assert_eq!(fp, fingerprint(t));
    println!("{result}");
    Ok(())
}
