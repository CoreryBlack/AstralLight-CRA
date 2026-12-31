//! Reuse one frozen CRA state for a learned accept/reject decision.
//! Only the two existing LM head rows for YES and NO are fitted here.
use super::*;
const D: usize = WIDTH + 1;
type Row = [f64; D];

fn inspect(m: &GeneralCraLm, d: f64) -> CraResult<LmForward> {
    let ids = TokenBatch::from_i64(vec![1, 3], vec![3, 4, YES], None)?;
    let mut v = vec![0.; 3 * V];
    v[3] = d;
    v[V + 4] = 1.;
    v[2 * V + NO as usize] = 1.;
    v[2 * V + YES as usize] = 1.;
    m.forward_continuous_low_memory(&ids, &Tensor::from_vec(vec![1, 3, V], v)?)
}
pub(super) fn margin(m: &GeneralCraLm, d: f64) -> Fallible<f64> {
    let f = inspect(m, d)?;
    let v = &f.logits().data()[2 * V..];
    let s = v[YES as usize] - v[NO as usize];
    if !s.is_finite() {
        return Err("nonfinite gate".into());
    }
    paths::history::judgment(&f, d, s);
    Ok(s)
}
fn hidden(m: &GeneralCraLm, d: f64) -> Fallible<Row> {
    let f = inspect(m, d)?;
    let h = f.value("core.output").ok_or("missing CRA output")?;
    let mut row = [1.; D];
    row[..WIDTH].copy_from_slice(&h.data()[2 * WIDTH..]);
    Ok(row)
}
// Regularized least squares by Cholesky. No learned tensors outside the LM.
fn fit(rows: &[Row], labels: &[bool]) -> Fallible<Row> {
    let mut a = [[0.; D]; D];
    let mut rhs = [0.; D];
    for (x, &ok) in rows.iter().zip(labels) {
        for i in 0..D {
            rhs[i] += if ok { x[i] } else { -x[i] };
            for j in 0..=i {
                a[i][j] += x[i] * x[j];
            }
        }
    }
    for i in 0..D {
        a[i][i] += 1e-4;
        for j in 0..=i {
            let v = a[i][j] - dot(&a[i][..j], &a[j][..j]);
            if i == j {
                if !v.is_finite() || v <= 0. {
                    return Err("ill-conditioned judge fit".into());
                }
                a[i][j] = v.sqrt();
            } else {
                a[i][j] = v / a[j][j];
            }
        }
        rhs[i] = (rhs[i] - dot(&a[i][..i], &rhs[..i])) / a[i][i];
    }
    for i in (0..D).rev() {
        rhs[i] = (rhs[i] - (i + 1..D).map(|j| a[j][i] * rhs[j]).sum::<f64>()) / a[i][i];
    }
    Ok(rhs)
}
fn write_rows(m: &mut GeneralCraLm, w: &Row) {
    for (token, sign) in [(YES as usize, 0.5), (NO as usize, -0.5)] {
        let head = m.weights_mut().tensor_mut("lm_head.weight").unwrap();
        assert_eq!(head.shape(), [V, WIDTH]);
        for (v, x) in head.data_mut()[token * WIDTH..(token + 1) * WIDTH]
            .iter_mut()
            .zip(w)
        {
            *v = sign * x;
        }
        m.weights_mut()
            .tensor_mut("lm_head.bias")
            .unwrap()
            .data_mut()[token] = sign * w[WIDTH];
    }
}
pub(super) fn train(src: &str, dir: &Path, seed: u64) -> Fallible<()> {
    let t = load(src)?;
    let m = t.model();
    let mut rows = vec![];
    let mut labels = vec![];
    let mut changes = vec![];
    for (j, x) in subset("train").iter().enumerate() {
        let q = Task::from(x);
        let first = revise(0, delta(m, q, 0)?);
        for z in [
            Some(x.answer),
            Some(near(x.answer, (j + seed as usize) % 2 == 0)),
            first,
        ]
        .into_iter()
        .flatten()
        {
            let d = delta(m, q, z)?;
            rows.push(hidden(m, d)?);
            changes.push(d);
            labels.push(z == x.answer);
        }
    }
    fs::create_dir(dir)?;
    let mut scrambled = labels.clone();
    shuffle(&mut scrambled, &mut SplitMix64::new(seed + 712));
    for (arm, targets) in [("gate", &labels), ("shuffled", &scrambled)] {
        let mut model = m.clone();
        let w = fit(&rows, targets)?;
        write_rows(&mut model, &w);
        for (row, &d) in rows.iter().zip(&changes) {
            assert!((margin(&model, d)? - dot(row, &w)).abs() < 1e-7);
        }
        let out = Trainer::new(model, *t.config())?;
        save(&out, &dir.join(format!("{arm}.ckpt")))?;
        println!(
            "{}",
            json!({"arm":arm,"parent":fingerprint(&t),"checkpoint":fingerprint(&out),"n":rows.len(),"positive":targets.iter().filter(|v|**v).count(),"labels":targets,"changes":changes})
        );
    }
    Ok(())
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn learning_gate_cannot_change_residual() -> Fallible<()> {
        let cfg = LmConfig::new(V, 32, 4, 4, 7)?;
        let mut m = GeneralCraLm::new(cfg, init_lm(&cfg, 11))?;
        let q = parse_task("8", "-", "2")?;
        let before = delta(&m, q, 3)?;
        let rows = [hidden(&m, 0.)?, hidden(&m, 2.)?];
        let w = fit(&rows, &[true, false])?;
        write_rows(&mut m, &w);
        assert_eq!(before, delta(&m, q, 3)?);
        assert!(margin(&m, 0.)? > margin(&m, 2.)?);
        Ok(())
    }
}
