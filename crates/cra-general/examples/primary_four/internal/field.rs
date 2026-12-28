//! Implicit numerical slot adapter. No digit search, product features,
//! operation-specific equations, precomputed inverse pairs or arithmetic oracle.
use super::*;
use serde::Deserialize;
const H: usize = 6;
const P: usize = 4 + 5 * H;
type Vector = [f64; P];
const SCALE: f64 = 10.0;

#[derive(Serialize, Deserialize)]
struct Cell {
    weights: Vec<f64>,
    hidden: bool,
}
#[derive(Serialize, Deserialize)]
pub(super) struct Field {
    cells: Vec<Cell>,
    parent: String,
    setting: String,
}

#[derive(Copy, Clone)]
struct Datum {
    input: [f64; 3],
    valid: bool,
    demo: bool,
    offset: Option<f64>,
}
fn values(a: i64, b: i64, z: i64) -> [f64; 3] {
    [a, b, z].map(|v| v as f64 / SCALE)
}
struct Value {
    f: f64,
    g: f64,
    df: Vector,
    dg: Vector,
}

impl Cell {
    fn new(r: &mut SplitMix64, hidden: bool) -> Self {
        let mut weights = (0..P).map(|_| r.uniform(0.18)).collect::<Vec<_>>();
        weights[3] = 1.;
        Self { weights, hidden }
    }
    // g differentiates f w.r.t. the proposed number (in normalized coordinates).
    // df and dg are parameter derivatives used by the fitting procedure only.
    fn value(&self, x: [f64; 3]) -> Value {
        let mut df = [0.; P];
        let mut dg = [0.; P];
        let u = [1., x[0], x[1], x[2]];
        df[..4].copy_from_slice(&u);
        dg[3] = 1.;
        let w = &self.weights;
        let mut f = dot(&w[..4], &u);
        let mut g = w[3];
        if self.hidden {
            for j in 0..H {
                let i = 4 + 5 * j;
                let t = dot(&w[i..i + 4], &u).tanh();
                let d = 1. - t * t;
                let v = w[i + 4];
                f += v * t;
                g += v * d * w[i + 3];
                for k in 0..4 {
                    df[i + k] = v * d * u[k];
                    dg[i + k] = -2. * t * d * v * w[i + 3] * u[k];
                }
                dg[i + 3] += v * d;
                df[i + 4] = t;
                dg[i + 4] = d * w[i + 3];
            }
        }
        Value { f, g, df, dg }
    }
    fn system(&self, data: &[Datum]) -> System {
        let mut s = System::default();
        let mut avg = [0.; P];
        let mut grad = 0.;
        let mut n = 0.;
        for rec in data {
            let v = self.value(rec.input);
            if rec.demo {
                grad += v.g;
                n += 1.;
                for (a, b) in avg.iter_mut().zip(v.dg) {
                    *a += b;
                }
            }
            if let Some(offset) = rec.offset {
                let jac = std::array::from_fn(|i| v.df[i] - offset * v.dg[i]);
                s.add(v.f - offset * v.g, &jac)
            } else if rec.valid {
                s.add(v.f, &v.df)
            } else {
                // The examiner only supplies a bit. No direction or true magnitude.
                let gap = 0.5 / SCALE;
                if v.f.abs() < gap {
                    s.add(v.f - gap.copysign(v.f), &v.df);
                }
            }
        }
        for x in &mut avg {
            *x /= n;
        }
        s.add((grad - n) / n, &avg);
        for (j, w) in self.weights.iter().enumerate() {
            let ridge = 1e-10;
            s.cost += ridge * w * w;
            s.h[j][j] += ridge;
            s.rhs[j] -= ridge * w;
        }
        s
    }
    fn fit(&mut self, data: &[Datum]) -> usize {
        let mut s = self.system(data);
        let mut damping = 1e-3;
        let mut accepted = 0;
        for _ in 0..400 {
            let Some(step) = s.solve(damping) else {
                break;
            };
            let next = Self {
                weights: self.weights.iter().zip(step).map(|(x, d)| x + d).collect(),
                hidden: self.hidden,
            };
            let t = next.system(data);
            if t.cost < s.cost {
                *self = next;
                s = t;
                accepted += 1;
                damping = (damping * 0.4).max(1e-12);
            } else {
                damping *= 4.;
                if damping > 1e10 {
                    break;
                }
            }
        }
        accepted
    }
}
fn dot(x: &[f64], y: &[f64]) -> f64 {
    x.iter().zip(y).map(|(a, b)| a * b).sum()
}

// Damped Gauss-Newton, with the lower triangle of J^T J stored explicitly.
struct System {
    cost: f64,
    h: [Vector; P],
    rhs: Vector,
}
impl Default for System {
    fn default() -> Self {
        Self {
            cost: 0.,
            h: [[0.; P]; P],
            rhs: [0.; P],
        }
    }
}
impl System {
    fn add(&mut self, res: f64, d: &Vector) {
        self.cost += res * res;
        for i in 0..P {
            self.rhs[i] -= res * d[i];
            for (a, b) in self.h[i][..=i].iter_mut().zip(d) {
                *a += d[i] * b;
            }
        }
    }
    fn solve(&self, damping: f64) -> Option<Vector> {
        let mut l = self.h;
        let mut b = self.rhs;
        for i in 0..P {
            l[i][i] += damping;
            for j in 0..=i {
                let v = l[i][j] - dot(&l[i][..j], &l[j][..j]);
                if i == j {
                    if v <= 0. || !v.is_finite() {
                        return None;
                    }
                    l[i][j] = v.sqrt();
                } else {
                    l[i][j] = v / l[j][j];
                }
            }
            b[i] = (b[i] - dot(&l[i][..i], &b[..i])) / l[i][i];
        }
        for i in (0..P).rev() {
            for j in i + 1..P {
                b[i] -= l[j][i] * b[j];
            }
            b[i] /= l[i][i];
        }
        Some(b)
    }
}
impl Field {
    pub(super) fn infer(&self, a: i64, op: usize, b: i64, z: i64) -> Option<i64> {
        let v = self.cells[op].value(values(a, b, z));
        if v.g.abs() < 1e-8 {
            return None;
        }
        let y = (z as f64 - SCALE * v.f / v.g).round();
        (0.0..=99.0).contains(&y).then_some(y as i64)
    }
    // Post-hoc diagnostic at a supplied triple. Never used by infer().
    fn slopes(&self, a: i64, k: usize, b: i64, z: i64) -> Option<[f64; 2]> {
        let x = values(a, b, z);
        let cell = &self.cells[k];
        let g = cell.value(x).g;
        if g.abs() < 1e-8 {
            return None;
        }
        let mut out = [0.; 2];
        for i in 0..2 {
            let mut left = x;
            let mut right = x;
            let h = 1e-5;
            left[i] -= h;
            right[i] += h;
            out[i] = (cell.value(left).f - cell.value(right).f) / (2. * h * g);
        }
        Some(out)
    }
    pub(super) fn load_checked(path: &str, t: &Trainer) -> Fallible<Self> {
        let field: Self = serde_json::from_slice(&fs::read(path)?)?;
        if field.parent != fingerprint(t)
            || field.cells.len() != 4
            || field
                .cells
                .iter()
                .any(|c| c.weights.len() != P || c.weights.iter().any(|w| !w.is_finite()))
        {
            return Err("wrong adapter or parent".into());
        }
        Ok(field)
    }
}
pub(super) fn fit(t: &Trainer, dir: &Path, seed: u64, starts: usize) -> Fallible<()> {
    fs::create_dir(dir)?;
    let mut stats = Vec::new();
    let mut demos: [Vec<Datum>; 4] = Default::default();
    let mut receipts: [Vec<Datum>; 4] = Default::default();
    let mut log = vec![];
    for x in subset("train") {
        let (a, k, b) = (x.a, x.op, x.b);
        let y = predict(t.model(), a, k, b)?;
        let z = number(y).ok_or("non-numeric training attempt")?;
        demos[k].push(Datum {
            input: values(a, b, x.answer),
            valid: true,
            demo: true,
            offset: None,
        });
        receipts[k].push(Datum {
            input: values(a, b, z),
            valid: x.answer == z,
            demo: false,
            offset: None,
        });
        log.push(json!([k, a, b, z, x.answer == z]));
    }
    fs::write(dir.join("attempts.json"), serde_json::to_vec(&log)?)?;
    for setting in [
        "affine", "demos", "feedback", "shuffled", "receipts", "guided",
    ] {
        let mut r = SplitMix64::new(seed + 812);
        let mut perm = SplitMix64::new(seed + 993);
        let mut cells = vec![];
        for op in 0..4 {
            let mut data = demos[op].clone();
            if setting == "feedback" || setting == "shuffled" {
                let mut records = receipts[op].clone();
                if setting == "shuffled" {
                    let mut bits: Vec<_> = records.iter().map(|d| d.valid).collect();
                    shuffle(&mut bits, &mut perm);
                    for (row, b) in records.iter_mut().zip(bits) {
                        row.valid = b;
                    }
                }
                data.extend(records);
            }
            if setting == "guided" {
                // Requires the demonstration; strictly more than binary feedback.
                for (&attempt, demo) in receipts[op].iter().zip(&demos[op]) {
                    let offset = attempt.input[2] - demo.input[2];
                    data.push(Datum {
                        offset: Some(offset),
                        ..attempt
                    });
                }
            }
            if setting == "receipts" {
                data = receipts[op].clone();
                for d in &mut data {
                    d.demo = d.valid;
                }
                if !data.iter().any(|d| d.valid) {
                    return Err("no successful attempts for normalization".into());
                }
            }
            let mut best = None;
            let mut best_loss = f64::INFINITY;
            for attempt in 0..starts {
                let mut alt = SplitMix64::new(seed + 9953 * attempt as u64 + op as u64 * 1013);
                let mut cell = Cell::new(
                    if attempt == 0 { &mut r } else { &mut alt },
                    setting != "affine",
                );
                let accepted = cell.fit(&data);
                let loss = cell.system(&data).cost;
                stats.push(json!({"setting":setting,"op":op,"start":attempt,"updates":accepted,"loss":loss}));
                if loss < best_loss {
                    best = Some(cell);
                    best_loss = loss;
                }
            }
            cells.push(best.ok_or("invalid fit")?)
        }
        let f = Field {
            cells,
            parent: fingerprint(t),
            setting: setting.into(),
        };
        fs::write(
            dir.join(format!("{setting}.json")),
            serde_json::to_vec_pretty(&f)?,
        )?;
    }
    fs::write(dir.join("fit.json"), serde_json::to_vec_pretty(&stats)?)?;
    Ok(())
}
pub(super) fn evaluate(t: &Trainer, path: &str, part: &str) -> Fallible<()> {
    let f = Field::load_checked(path, t)?;
    let mut data = vec![];
    for (j, x) in rows(part)?.into_iter().enumerate() {
        let (a, k, b) = (x.a, x.op, x.b);
        let raw = number(predict(t.model(), a, k, b)?);
        let final_value = raw.and_then(|z| f.infer(a, k, b, z));
        let cold = f.infer(a, k, b, 0);
        let foil = near(x.answer, j % 2 == 0);
        let good = f.infer(a, k, b, x.answer) == Some(x.answer);
        let bad = f.infer(a, k, b, foil) == Some(foil);
        data.push(json!({"item":x,"initial":raw,"prediction":final_value,"zero":cold,"diagnostic_slopes":f.slopes(a,k,b,x.answer),"accept_true":good,"accept_foil":bad,"foil":foil}));
    }
    println!(
        "{}",
        json!({"part":part,"setting":f.setting,"parent":f.parent,"rows":data})
    );
    Ok(())
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn local_derivatives_are_consistent() {
        let mut r = SplitMix64::new(241);
        for hidden in [false, true] {
            let mut c = Cell::new(&mut r, hidden);
            let x = values(17, 5, 43);
            let v = c.value(x);
            let eps = 1e-5;
            let mut p = x;
            let mut m = x;
            p[2] += eps;
            m[2] -= eps;
            assert!(((c.value(p).f - c.value(m).f) / (2. * eps) - v.g).abs() < 1e-7);
            for i in 0..P {
                let saved = c.weights[i];
                c.weights[i] = saved + eps;
                let plus = c.value(x);
                c.weights[i] = saved - eps;
                let minus = c.value(x);
                c.weights[i] = saved;
                assert!(((plus.f - minus.f) / (2. * eps) - v.df[i]).abs() < 1e-7);
                assert!(((plus.g - minus.g) / (2. * eps) - v.dg[i]).abs() < 1e-7);
            }
        }
    }
    #[test]
    fn synthetic_relation_follows_learned_weights() {
        let cell = || Cell {
            hidden: false,
            weights: vec![0.; P],
        };
        let mut f = Field {
            parent: String::new(),
            setting: String::new(),
            cells: vec![cell(), cell(), cell(), cell()],
        };
        assert!(f.infer(2, 0, 4, 0).is_none());
        f.cells[0].weights[..4].copy_from_slice(&[-0.1, -2., -3., 1.]);
        for z in [0, 7, 99] {
            assert_eq!(f.infer(2, 0, 4, z), Some(17));
        }
        f.cells[0].weights[1] = 1.;
        assert_eq!(f.infer(2, 0, 4, 0), Some(11));
    }
}
