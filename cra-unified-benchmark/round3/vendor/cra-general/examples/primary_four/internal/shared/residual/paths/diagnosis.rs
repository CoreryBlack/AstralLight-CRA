//! Post-hoc blind localization. A trial never sees the pre-damage weights
//! or the damaged row index. The two conditions differ only in memory precision.
use super::*;
use engine::{P, Row, adjusted};

type Vector = [f64; 32];
fn regress(jac: &[Vec<f64>], errors: &[f64], c: usize) -> Fallible<Vector> {
    let mut a = [[0.; 32]; 32];
    let mut rhs = [0.; 32];
    for (j, &e) in jac.iter().zip(errors) {
        let v = &j[c * 32..c * 32 + 32];
        for i in 0..32 {
            rhs[i] -= e * v[i];
            for k in 0..=i {
                a[i][k] += v[i] * v[k];
            }
        }
    }
    let ridge = (0..32).map(|i| a[i][i]).sum::<f64>() * 1e-6 / 32. + 1e-12;
    for i in 0..32 {
        a[i][i] += ridge;
        for k in 0..=i {
            let val = a[i][k] - dot(&a[i][..k], &a[k][..k]);
            if i == k {
                if val <= 0. {
                    return Err("singular channel solve".into());
                }
                a[i][i] = val.sqrt();
            } else {
                a[i][k] = val / a[k][k];
            }
        }
        rhs[i] = (rhs[i] - dot(&a[i][..i], &rhs[..i])) / a[i][i];
    }
    for i in (0..32).rev() {
        rhs[i] = (rhs[i] - (i + 1..32).map(|k| a[k][i] * rhs[k]).sum::<f64>()) / a[i][i];
    }
    Ok(rhs)
}
fn residual_and_jacobian(row: &Row) -> (f64, Vec<f64>) {
    // For loss .5*e², gradients at e+1 and e differ by exactly de/dW.
    let mut one = *row;
    one[393] = 1.;
    let zero = engine::cpu(&[one], &[0.; P]);
    one[392] += 1.;
    let mut plus = engine::cpu(&[one], &[0.; P]);
    add(&mut plus.grad, -1., &zero.grad);
    (plus.loss - zero.loss - 0.5, plus.grad)
}
#[derive(Serialize)]
struct Diagnosis {
    row: Option<usize>,
    validation_before: f64,
    validation_after: f64,
    #[serde(skip)]
    update: Vec<f64>,
}
fn identify(fit: &[Row], check: &[Row]) -> Fallible<Diagnosis> {
    let (errors, jac): (Vec<_>, Vec<_>) = fit.iter().map(residual_and_jacobian).unzip();
    let before = engine::cpu(check, &[0.; P]).loss;
    let mut best = Diagnosis {
        row: None,
        validation_before: before,
        validation_after: before,
        update: vec![0.; P],
    };
    for c in 0..32 {
        let v = regress(&jac, &errors, c)?;
        let mut step = vec![0.; P];
        step[c * 32..c * 32 + 32].copy_from_slice(&v);
        let loss = engine::cpu(check, &step).loss;
        if loss + 1e-18 < best.validation_after {
            best.validation_after = loss;
            best.row = Some(c);
            best.update = step;
        }
    }
    Ok(best)
}
fn first(m: &GeneralCraLm, items: &[Item]) -> Fallible<Vec<f64>> {
    let mut v = vec![];
    for chunk in items.chunks(64) {
        let qs: Vec<_> = chunk.iter().map(|x| (Task::from(x), 0)).collect();
        let f = trace(m, &qs)?;
        v.extend(
            f.logits()
                .data()
                .chunks_exact(V * 3)
                .map(|r| score(r) * SCALE),
        );
    }
    Ok(v)
}
fn hits(m: &GeneralCraLm, items: &[Item]) -> Fallible<Vec<bool>> {
    Ok(first(m, items)?
        .iter()
        .zip(items)
        .map(|(&a, x)| revise(0, a) == Some(x.answer))
        .collect())
}
pub fn audit(src: &str, seed: u64) -> Fallible<()> {
    let t = load(src)?;
    let m = t.model();
    let train = subset("train");
    let mut memory = vec![];
    let mut offsets = vec![];
    let mut check = vec![];
    for (item, y) in train.iter().zip(first(m, &train)?) {
        if revise(0, y) == Some(item.answer) {
            memory.push(((Task::from(item), 0), item.answer));
            offsets.push((item.answer as f64 - y) / SCALE);
            let (_, a, b) = item.group;
            check.push((a + 3 * b) % 4 == 0);
        }
    }
    // Group identifiers are only used to split measurement and validation.
    let test = subset("test");
    let baseline = hits(m, &test)?;
    let mut rng = SplitMix64::new(seed + 12293);
    let mut log = vec![];
    for trial in 0..=32 {
        let mut drift = vec![0.; P];
        if trial < 32 {
            for w in &mut drift[32 * trial..32 * trial + 32] {
                *w = (rng.unit() * 2. - 1.) * 0.18;
            }
        }
        let damaged = adjusted(m, &drift);
        let old = hits(&damaged, &test)?;
        let cache = engine::cache(&damaged, &memory)?;
        for retain in [false, true] {
            let mut a = vec![];
            let mut b = vec![];
            for (k, &row) in cache.iter().enumerate() {
                let mut r = row;
                if retain {
                    r[392] += offsets[k];
                }
                if check[k] {
                    b.push(r);
                } else {
                    a.push(r);
                }
            }
            let repair = identify(&a, &b)?;
            let new = hits(&adjusted(&damaged, &repair.update), &test)?;
            let count = |v: &[bool]| v.iter().filter(|x| **x).count();
            let mut lost = 0;
            let mut recovered = 0;
            let mut harmed = 0;
            for ((&p, &d), &r) in baseline.iter().zip(&old).zip(&new) {
                lost += usize::from(p && !d);
                recovered += usize::from(p && !d && r);
                harmed += usize::from(d && !r);
            }
            log.push(
                json!({"damage":(trial<32).then_some(trial),"retain_trace":retain,"repair":repair,
                "baseline":count(&baseline),"damaged":count(&old),"post":count(&new),
                "lost":lost,"recovered":recovered,"harmed":harmed}),
            );
        }
    }
    println!(
        "{}",
        json!({"parent":fingerprint(&t),"n":memory.len(),"check":check.iter().filter(|v|**v).count(),"records":log})
    );
    Ok(())
}
