//! Cohesion alone permits a few distant classes to hide overlapping ones.
//! A differentiable, within-context Fisher contrast between observed classes.
//! The alphabet is opaque. No readout weights or alternative answers are added.
use super::*;
impl Graph {
    pub(super) fn separation(
        &self,
        rows: &[Transition],
        t: &[Frame],
        p: &Port,
        centers: &[[f64; WIDTH]; K],
        seen: &[usize; K],
        s: f64,
        dy: &mut [State],
    ) -> f64 {
        let mut variance = [0.; K];
        let mut dv = [0.; K];
        let mut dc = [[0.; WIDTH]; K];
        let mut loss = 0.;
        let dim = self.spec.width[p.target] as usize;
        let mask = if self.spec.rule[p.target] == Objective::Local {
            self.mixed()
        } else {
            [true; Z]
        };
        let id = |r: &Transition| r[0] as usize * N + r[4 + p.target] as usize;
        for (r, f) in rows.iter().zip(t) {
            let c = r[0] as usize;
            if !mask[c] {
                continue;
            }
            let a = id(r);
            for j in 0..dim {
                variance[a] += (f.last(p)[j] - centers[a][j]).powi(2);
            }
        }
        for i in 0..K {
            variance[i] /= seen[i].max(1) as f64;
        }
        for c in 0..Z {
            if !mask[c] {
                continue;
            }
            let start = c * N;
            let count = seen[start..start + N].iter().filter(|&&n| n > 0).count();
            if count < 2 {
                continue;
            }
            let n = seen[start..start + N].iter().sum::<usize>();
            let weight = s * n as f64 / rows.len() as f64 * 2. / (count * (count - 1)) as f64;
            for i in start..start + N {
                if seen[i] == 0 {
                    continue;
                }
                for j in start..i {
                    if seen[j] == 0 {
                        continue;
                    }
                    let d = 1e-6
                        + (0..dim)
                            .map(|k| (centers[i][k] - centers[j][k]).powi(2))
                            .sum::<f64>();
                    let v = variance[i] + variance[j];
                    loss += weight * (v / d).ln_1p();
                    let g = weight / (v + d);
                    dv[i] += g;
                    dv[j] += g;
                    for k in 0..dim {
                        let z = -2. * g * (v / d) * (centers[i][k] - centers[j][k]);
                        dc[i][k] += z;
                        dc[j][k] -= z;
                    }
                }
            }
        }
        for ((r, f), y) in rows.iter().zip(t).zip(dy) {
            let a = id(r);
            if !mask[r[0] as usize] {
                continue;
            }
            for j in 0..dim {
                y[j] += (2. * dv[a] * (f.last(p)[j] - centers[a][j]) + dc[a][j]) / seen[a] as f64;
            }
        }
        loss
    }
}
