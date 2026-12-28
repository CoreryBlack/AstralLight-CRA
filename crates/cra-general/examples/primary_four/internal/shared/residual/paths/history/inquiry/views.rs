//! Matched observation ablation. No access to the fault key and no re-selection.
use super::*;
type Row = [f64; 32];
type Slots = [Row; 4];
struct Frame {
    read: Slots,
    gated: Slots,
    delta: Slots,
    mean: Row,
    packed: Row,
}
fn activation(m: &GeneralCraLm, k: Key, r: &Reading) -> Fallible<Frame> {
    let q = Task {
        a: k[0],
        op: k[1] as usize,
        b: k[2],
    };
    let f = trace(m, &[(q, 0)])?;
    if (score(f.logits().data()) * SCALE).to_bits() != r.raw.to_bits() {
        return Err("different prompt or output".into());
    }
    let slots = |name: &str| -> Fallible<Slots> {
        let v = f
            .value(name)
            .ok_or_else(|| format!("missing node {name}"))?
            .data();
        let tail = &v[v.len() - 128..];
        Ok(std::array::from_fn(|s| {
            std::array::from_fn(|i| tail[32 * s + i])
        }))
    };
    let read = slots("core.read")?;
    let delta = slots("core.write_projection")?;
    let pre = slots("core.slot_state")?;
    let post = slots("core.candidate_state")?;
    let gated: Slots = std::array::from_fn(|s| std::array::from_fn(|i| post[s][i] - pre[s][i]));
    let mean: Row = std::array::from_fn(|i| gated.iter().map(|a| a[i]).sum::<f64>() / 4.);
    if Packed::compress(&mean)
        .values()
        .zip(r.write)
        .any(|(x, y)| x as f32 != y)
    {
        return Err("different writes".into());
    }
    Ok(Frame {
        read,
        delta,
        gated,
        mean,
        packed: r.write.map(f64::from),
    })
}
fn diff(x: &Row, y: &Row) -> Row {
    std::array::from_fn(|j| x[j] - y[j])
}
fn energy(v: &[Row]) -> f64 {
    v.iter().map(|x| dot(x, x)).sum::<f64>()
}
#[derive(Default)]
struct Sample {
    r: Vec<Row>,
    h: Vec<Row>,
    x: Vec<Row>,
}
impl Sample {
    fn append(&mut self, v: usize, f: &[Frame; 3]) -> Fallible<()> {
        if f[0].read != f[1].read || f[0].read != f[2].read {
            return Err("read changed between versions".into());
        }
        let mut push = |r: Row, a: &Row, b: &Row, c: &Row| {
            self.r.push(r);
            self.h.push(diff(b, a));
            self.x.push(diff(c, a));
        };
        if v < 2 {
            let r = std::array::from_fn(|i| f[0].read.iter().map(|x| x[i]).sum::<f64>() / 4.);
            let [a, b, c] = f
                .each_ref()
                .map(|s| if v == 0 { &s.packed } else { &s.mean });
            push(r, a, b, c);
        } else {
            for j in 0..4 {
                let [a, b, c] = f
                    .each_ref()
                    .map(|s| if v == 2 { &s.gated[j] } else { &s.delta[j] });
                push(f[0].read[j], a, b, c);
            }
        }
        Ok(())
    }
    fn likelihood(&self, extra: f64) -> Fallible<Row> {
        self.factor(extra, false)
    }
    fn factor(&self, extra: f64, peers: bool) -> Fallible<Row> {
        let mut l = [[0.; 32]; 32];
        let mut z = [[0.; 32]; 32];
        let n = self.h.len();
        let norm = energy(&self.h).max(1e-20) / 32.;
        let rho = norm / energy(&self.r).max(1e-20);
        let mut logp = [0.; 32];
        for i in 0..n {
            for j in 0..=i {
                let a = dot(&self.h[i], &self.h[j]) / 32.
                    + rho * extra * dot(&self.r[i], &self.r[j])
                    - dot(&l[i][..j], &l[j][..j]);
                let a = if peers {
                    a + dot(&self.x[i], &self.x[j]) / 32.
                } else {
                    a
                };
                l[i][j] = if j == i {
                    (a + norm * (if peers { 1e-9 } else { 1e-6 }) / n as f64).sqrt()
                } else {
                    a / l[j][j]
                };
            }
            if !l[i][i].is_finite() || l[i][i] <= 0. {
                return Err("invalid covariance".into());
            }
            for (j, p) in logp.iter_mut().enumerate() {
                let a = (0..i).map(|s| l[i][s] * z[s][j]).sum::<f64>();
                z[i][j] = (self.x[i][j] - a) / l[i][i];
                if peers {
                    *p += z[i][j].powi(2) / 32.;
                } else {
                    *p -= l[i][i].ln() + 0.5 * z[i][j].powi(2);
                }
            }
        }
        // x' (M - xx'/32)^-1 x / 32 = h / (1-h).
        if peers {
            return Ok(logp.map(|h| h / (1. - h).max(1e-12)));
        }
        Ok(logp)
    }
}
#[derive(Serialize, Deserialize)]
pub(super) struct Extra {
    pub digest: String,
    pub evidence: Vec<Vec<Vec<Row>>>,
}
pub(super) fn collect(t: &Trial, models: [&GeneralCraLm; 3], digest: String) -> Fallible<Extra> {
    let mut cache = BTreeMap::new();
    let mut evidence = vec![];
    for (steps, receipts) in t.methods.iter().zip(&t.responses) {
        let mut stack: [Sample; 4] = Default::default();
        let mut levels = vec![];
        let mut pair = [0, 1];
        let mut reply = &t.start.initial;
        for (at, step) in steps.iter().enumerate() {
            for (id, c) in pair.into_iter().zip(reply) {
                if let std::collections::btree_map::Entry::Vacant(e) = cache.entry(id) {
                    let v = &t.start.memory[id];
                    e.insert([
                        activation(models[0], v.input, &v.past)?,
                        activation(models[1], v.input, &v.other)?,
                        activation(models[2], v.input, c)?,
                    ]);
                }
                for (v, s) in stack.iter_mut().enumerate() {
                    s.append(v, &cache[&id])?;
                }
            }
            let mut variants = vec![];
            for s in &stack {
                variants.push(diff(&s.likelihood(1.01)?, &s.likelihood(0.01)?));
            }
            let isolated = stack[3].factor(0.001, true)?;
            let total = isolated.iter().sum::<f64>().max(1e-20);
            variants.push(isolated);
            variants.push(isolated.map(|x| x / total));
            levels.push(variants);
            if let Some(d) = &step.next {
                pair = d.pair;
                reply = &receipts[at];
            }
        }
        evidence.push(levels);
    }
    Ok(Extra { digest, evidence })
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn leave_out_excludes_the_scored_column() {
        let mut h = [0.; 32];
        h[0] = 1.;
        let mut x = [0.; 32];
        x[0] = 3.;
        x[1] = 2.;
        let s = Sample {
            r: vec![h],
            h: vec![h],
            x: vec![x],
        };
        let v = s.factor(0.001, true).unwrap();
        assert!((v[0] - 9. / (1. + 4. + 0.001 + 1e-9)).abs() < 1e-10);
        assert!((v[1] - 4. / (1. + 9. + 0.001 + 1e-9)).abs() < 1e-10);
        assert_eq!(v[2], 0.);
    }
    #[test]
    fn diagonal_matches_scalar_density() {
        let mut s = Sample::default();
        for j in 0..2 {
            let mut a = [0.; 32];
            a[j] = 1.;
            s.r.push(a);
            s.h.push(a);
            s.x.push(a);
        }
        let score = s.likelihood(1.).unwrap();
        let v: f64 = (2. + 1e-6) / 32.;
        assert!((score[0] + v.ln() + 0.5 / v).abs() < 1e-10);
        assert!((score[9] + v.ln()).abs() < 1e-10);
    }
}
