//! A second protocol: use exactly the same native logit contrast to answer
//! (start at zero) and review (start at own answer). No teacher or extra head.
use super::*;
#[path = "residual/audit.rs"]
mod audit;
#[path = "residual/gate.rs"]
mod gate;
#[path = "residual/paths.rs"]
mod paths;
use std::collections::VecDeque;

const STEPS: usize = 150;
const BLOCKS: usize = 4;
type Query = (Task, i64);
type Sample = (Query, i64);

fn trace(m: &GeneralCraLm, qs: &[Query]) -> CraResult<LmForward> {
    let mut ids = Vec::with_capacity(3 * qs.len());
    let mut features = vec![0.; 3 * V * qs.len()];
    for ((q, z), chunk) in qs.iter().zip(features.chunks_exact_mut(3 * V)) {
        ids.extend([0, 1, 10 + q.op as i64]);
        chunk[0] = q.a as f64 / 20.;
        chunk[V + 1] = q.b as f64 / 10.;
        chunk[2 * V + 2] = *z as f64 / 20.;
        chunk[2 * V + 10 + q.op] = 1.;
    }
    let b = TokenBatch::from_i64(vec![qs.len(), 3], ids, None)?;
    m.forward_continuous_low_memory(&b, &Tensor::from_vec(vec![qs.len(), 3, V], features)?)
}
fn score(s: &[f64]) -> f64 {
    s[2 * V + 10] - s[2 * V + 11]
}
fn delta(m: &GeneralCraLm, q: Task, z: i64) -> Fallible<f64> {
    let forward = trace(m, &[(q, z)])?;
    let y = SCALE * score(forward.logits().data());
    if !y.is_finite() {
        return Err("nonfinite residual".into());
    }
    paths::history::number(&forward, q, z, y);
    Ok(y)
}
fn revise(z: i64, change: f64) -> Option<i64> {
    let corrected = z as f64 + change.round();
    (0.0..=99.).contains(&corrected).then_some(corrected as i64)
}
fn dataset(
    m: &GeneralCraLm,
    live: bool,
    block: usize,
) -> Fallible<(Vec<Sample>, Vec<serde_json::Value>)> {
    let mut ds = vec![];
    let mut audit = vec![];
    for (j, x) in subset("train").iter().enumerate() {
        let q = Task::from(x);
        let first = revise(0, delta(m, q, 0)?);
        let alt = near(x.answer, (j + block) % 2 == 0);
        let own = first.filter(|&z| z != x.answer && live);
        let start = own.unwrap_or(alt);
        audit.push(json!({"item":x,"first":first,"used_own":own.is_some(),"start":start,"alternative":alt}));
        for z in [0, x.answer, start] {
            ds.push(((q, z), x.answer));
        }
    }
    Ok((ds, audit))
}
fn flatten(m: &GeneralCraLm) -> Vec<f64> {
    m.weights()
        .iter()
        .flat_map(|(_, w)| w.data().iter().copied())
        .collect()
}
fn restore(m: &mut GeneralCraLm, params: &[f64]) {
    let names: Vec<_> = m.weights().iter().map(|(n, _)| n.clone()).collect();
    let mut i = 0;
    for name in names {
        let v = m.weights_mut().tensor_mut(&name).unwrap().data_mut();
        v.copy_from_slice(&params[i..i + v.len()]);
        i += v.len();
    }
    assert_eq!(i, params.len());
}
struct Objective {
    loss: f64,
    grad: Vec<f64>,
}
fn objective(m: &GeneralCraLm, ds: &[Sample]) -> Fallible<Objective> {
    let mut grad = vec![0.; m.weights().iter().map(|(_, t)| t.numel()).sum()];
    let mut loss = 0.;
    for chunk in ds.chunks(96) {
        let qs: Vec<_> = chunk.iter().map(|x| x.0).collect();
        let f = trace(m, &qs)?;
        let mut cot = vec![0.; f.logits().numel()];
        for ((((_, z), gold), s), d) in chunk
            .iter()
            .zip(f.logits().data().chunks_exact(3 * V))
            .zip(cot.chunks_exact_mut(3 * V))
        {
            let e = score(s) - (*gold - *z) as f64 / SCALE;
            loss += 0.5 * e * e;
            d[2 * V + 10] = e / ds.len() as f64;
            d[2 * V + 11] = -d[2 * V + 10];
        }
        let g = f.backward(&Tensor::from_vec(vec![chunk.len(), 3, V], cot)?)?;
        let mut i = 0;
        for (name, w) in m.weights().iter() {
            let values = g.param(name).ok_or("missing gradient")?;
            assert_eq!(values.len(), w.numel());
            for &v in values {
                grad[i] += v;
                i += 1;
            }
        }
    }
    if !loss.is_finite() || grad.iter().any(|v| !v.is_finite()) {
        return Err("invalid loss/gradient".into());
    }
    Ok(Objective {
        loss: loss / ds.len() as f64,
        grad,
    })
}
fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}
fn add(a: &mut [f64], s: f64, b: &[f64]) {
    for (x, y) in a.iter_mut().zip(b) {
        *x += s * y;
    }
}
struct Pair {
    s: Vec<f64>,
    y: Vec<f64>,
    rho: f64,
}
fn direction(g: &[f64], hist: &VecDeque<Pair>) -> Vec<f64> {
    let mut d = g.to_vec();
    let mut alpha = vec![0.; hist.len()];
    for (p, a) in hist.iter().zip(&mut alpha).rev() {
        *a = p.rho * dot(&p.s, &d);
        add(&mut d, -*a, &p.y);
    }
    let scale = hist.back().map_or_else(
        || 0.05 / dot(g, g).sqrt().max(1e-10),
        |p| 1. / (p.rho * dot(&p.y, &p.y)),
    );
    for v in &mut d {
        *v *= scale;
    }
    for (p, a) in hist.iter().zip(alpha) {
        let beta = p.rho * dot(&p.y, &d);
        add(&mut d, a - beta, &p.s);
    }
    for v in &mut d {
        *v = -*v;
    }
    d
}
fn optimize(m: &mut GeneralCraLm, ds: &[Sample], block: usize) -> Fallible<()> {
    let mut hist = VecDeque::new();
    let mut cur = objective(m, ds)?;
    let mut params = flatten(m);
    let mut calls = 1;
    for step in 1..=STEPS {
        let mut s = direction(&cur.grad, &hist);
        if dot(&s, &cur.grad) >= 0. {
            return Err("non-descent direction".into());
        }
        let mut accepted = None;
        for _ in 0..24 {
            let mut trial = params.clone();
            add(&mut trial, 1., &s);
            restore(m, &trial);
            let new = objective(m, ds)?;
            calls += 1;
            if new.loss <= cur.loss + 0.0001 * dot(&s, &cur.grad) {
                accepted = Some((trial, new));
                break;
            }
            for v in &mut s {
                *v *= 0.5;
            }
        }
        let Some((next, updated)) = accepted else {
            restore(m, &params);
            return Err("line search failed".into());
        };
        let mut y = updated.grad.clone();
        add(&mut y, -1., &cur.grad);
        let sy = dot(&s, &y);
        if sy > 1e-14 {
            if hist.len() == 20 {
                hist.pop_front();
            }
            hist.push_back(Pair { s, y, rho: 1. / sy });
        }
        params = next;
        cur = updated;
        if step == 1 || step % 25 == 0 {
            println!(
                "{}",
                json!({"block":block,"step":step,"evaluations":calls,"loss":cur.loss,"grad_norm":dot(&cur.grad,&cur.grad).sqrt()})
            );
        }
    }
    Ok(())
}
fn fit(src: &str, dir: &Path, live: bool, resume: bool) -> Fallible<()> {
    let t = load(src)?;
    if t.step_count() != if resume { 0 } else { 3150 } {
        return Err("unexpected AdamW step for phase".into());
    }
    let mut m = t.model().clone();
    fs::create_dir(dir)?;
    println!(
        "{}",
        json!({"parent":fingerprint(&t),"live":live,"steps_per_block":STEPS,"blocks":BLOCKS})
    );
    let offset = if resume { BLOCKS } else { 0 };
    for block in offset + 1..=offset + BLOCKS {
        let (data, receipts) = dataset(&m, live, block)?;
        fs::write(
            dir.join(format!("actions-{block}.json")),
            serde_json::to_vec(&receipts)?,
        )?;
        optimize(&mut m, &data, block)?;
    }
    let out = Trainer::new(m, *t.config())?;
    save(&out, &dir.join("model.ckpt"))?;
    println!("{}", json!({"final":fingerprint(&out),"adamw":"reset"}));
    Ok(())
}
pub(super) fn run(args: &[String]) -> Fallible<()> {
    match args {
        [cmd, rest @ ..] if cmd == "paths" => paths::run(rest),
        [cmd, src] if cmd == "audit" => audit::run(&load(src)?),
        [cmd, src, dir, arm] if cmd == "train" && matches!(arm.as_str(), "live" | "near") => {
            fit(src, Path::new(dir), arm == "live", false)
        }
        [cmd, src, dir] if cmd == "continue" => fit(src, Path::new(dir), true, true),
        [cmd, src, dir, seed] if cmd == "fit-gate" => gate::train(src, Path::new(dir), seed.parse()?),
        [cmd, src, part] if cmd == "eval" || cmd == "eval-gate" => {
            evaluate(&load(src)?, part, cmd == "eval-gate")
        }
        [cmd, src, a, op, b] if cmd == "ask" || cmd == "ask-gate" => {
            let t = load(src)?;
            let result = answer(t.model(), parse_task(a, op, b)?, cmd == "ask-gate")?;
            println!("{}", serde_json::to_string(&result)?);
            Ok(())
        }
        _ => Err(concat!(
            "residual train GUIDED DIR live|near | continue LIVE DIR | fit-gate CONTINUED DIR SEED | ",
            "eval[-gate] CKPT PART | ask[-gate] CKPT A OP B | audit GATE"
        ).into()),
    }
}

#[derive(Serialize)]
struct Decision {
    prediction: f64,
    first: Option<i64>,
    change: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    margin: Option<f64>,
    rejected: bool,
    last: Option<i64>,
}
fn answer(m: &GeneralCraLm, q: Task, learned: bool) -> Fallible<Decision> {
    let prediction = delta(m, q, 0)?;
    let first = revise(0, prediction);
    let change = first.map(|z| delta(m, q, z)).transpose()?;
    let margin = if learned {
        change.map(|d| gate::margin(m, d)).transpose()?
    } else {
        None
    };
    let rejected = margin.map_or_else(|| change.is_some_and(|d| d.round() != 0.), |s| s < 0.);
    let last = match (first, change) {
        (Some(z), Some(d)) if rejected => revise(z, d),
        _ => first,
    };
    Ok(Decision {
        prediction,
        first,
        change,
        margin,
        rejected,
        last,
    })
}
#[derive(Default, Serialize)]
struct Totals {
    n: usize,
    first: usize,
    invalid: usize,
    last: usize,
    rejected_right: usize,
    rejected_wrong: usize,
    fixed: usize,
    harmed: usize,
    accepted_gold: usize,
    rejected_foil: usize,
    both: usize,
    direction: usize,
    swapped: usize,
    swapped_different: usize,
    wrong_op: usize,
    no_core: usize,
}
fn evaluate(t: &Trainer, part: &str, learned: bool) -> Fallible<()> {
    let fp = fingerprint(t);
    let m = t.model();
    let items = split(part)?;
    let all = items
        .iter()
        .map(|x| answer(m, Task::from(x), learned))
        .collect::<Fallible<Vec<_>>>()?;
    let mut cut = m.clone();
    cut.weights_mut()
        .tensor_mut("core.output.weight")
        .unwrap()
        .data_mut()
        .fill(0.);
    let mut records = vec![];
    let mut counts: [Totals; 5] = Default::default();
    for (j, (x, a)) in items.iter().zip(&all).enumerate() {
        let q = Task::from(x);
        let target = Some(x.answer);
        let donor = (1..items.len())
            .map(|i| (j + i) % items.len())
            .find(|&k| items[k].op == x.op && all[k].first != a.first && all[k].first.is_some());
        let other = donor.and_then(|k| all[k].first).unwrap_or(0);
        let swapped = revise(other, delta(m, q, other)?);
        let no_core = revise(0, delta(&cut, q, 0)?);
        let wrong_op = revise(
            0,
            delta(
                m,
                Task {
                    op: (q.op + 1) % 4,
                    ..q
                },
                0,
            )?,
        );
        let gold = delta(m, q, x.answer)?;
        let foil = near(x.answer, j % 2 == 0);
        let foil_change = delta(m, q, foil)?;
        let ok = if learned {
            gate::margin(m, gold)? >= 0.
        } else {
            gold.round() == 0.
        };
        let reject = if learned {
            gate::margin(m, foil_change)? < 0.
        } else {
            foil_change.round() != 0.
        };
        for k in [x.op, 4] {
            let b = &mut counts[k];
            b.n += 1;
            b.first += usize::from(a.first == target);
            b.invalid += usize::from(a.first.is_none());
            b.last += usize::from(a.last == target);
            b.rejected_right += usize::from(a.first == target && a.rejected);
            b.rejected_wrong += usize::from(a.first != target && a.rejected);
            b.fixed += usize::from(a.first != target && a.last == target);
            b.harmed += usize::from(a.first == target && a.last != target);
            b.accepted_gold += usize::from(ok);
            b.rejected_foil += usize::from(reject);
            b.both += usize::from(ok && reject);
            b.direction += usize::from(reject && (x.answer - foil) as f64 * foil_change > 0.);
            b.swapped += usize::from(swapped == target);
            b.swapped_different += usize::from(donor.is_some());
            b.no_core += usize::from(no_core == target);
            b.wrong_op += usize::from(wrong_op == target);
        }
        records.push(json!({"item":x,"attempt":a,"gold_change":gold,"accepted_gold":ok,"foil":foil,"foil_change":foil_change,"rejected_foil":reject,"wrong_op":wrong_op,"donor":donor,"start":other,"swapped":swapped,"no_core":no_core}));
    }
    assert_eq!(fp, fingerprint(t));
    println!(
        "{}",
        json!({"checkpoint":fp,"part":part,"order":["+","-","×","÷","all"],"counts":counts,"records":records})
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn check_residual_gradient_and_optimizer() -> Fallible<()> {
        let cfg = LmConfig::new(V, 32, 4, 4, 7)?;
        let mut m = GeneralCraLm::new(cfg, init_lm(&cfg, 17))?;
        let ds = [
            ((parse_task("7", "+", "2")?, 8), 9),
            ((parse_task("3", "×", "4")?, 0), 12),
        ];
        let x = flatten(&m);
        let loss = objective(&m, &ds)?;
        let d = direction(&loss.grad, &VecDeque::new());
        let deriv = dot(&d, &loss.grad);
        assert!(deriv < 0.);
        let mut values = vec![];
        let eps = 1e-5;
        for step in [-eps, eps] {
            let mut trial = x.clone();
            add(&mut trial, step, &d);
            restore(&mut m, &trial);
            values.push(objective(&m, &ds)?.loss);
        }
        assert!(((values[1] - values[0]) / (2. * eps) - deriv).abs() < 1e-7);
        restore(&mut m, &x);
        assert_eq!(x, flatten(&m));
        assert_eq!(revise(1, -1.), Some(0));
        assert_eq!(revise(99, 0.5), None);
        assert_eq!(revise(40, -0.49), Some(40));
        Ok(())
    }
}
