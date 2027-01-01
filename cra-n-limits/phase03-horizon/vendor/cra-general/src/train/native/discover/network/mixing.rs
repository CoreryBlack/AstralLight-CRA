//! Optional second-order interactions between *learned messages*. No new
//! scalar parameters. Which sources exist, which parameters they use and
//! how the hidden coordinates are read out are unchanged. The gate can
//! be proposed and evaluated for each observed context separately.
use super::*;
const MAX: usize = 5;
fn blocks(p: &Port) -> usize {
    p.feeds.len() + usize::from(p.latent != 0)
}
fn keys(p: &Port, i: usize) -> std::ops::Range<usize> {
    i * FEAT..if i < p.feeds.len() {
        (i + 1) * FEAT
    } else {
        p.layers[0].n
    }
}
fn messages(p: &Port, w: &[f64], x: &State, out: usize) -> (usize, [f64; MAX], f64, f64) {
    let op = &p.layers[0];
    let start = op.start + out * (op.n + 1);
    let count = blocks(p);
    let mut v = [0.; MAX];
    let mut total = 0.;
    let mut cross = 0.;
    for i in 0..count {
        for j in keys(p, i) {
            v[i] += x[j] * w[start + 1 + j];
        }
        cross += total * v[i];
        total += v[i];
    }
    (start, v, total, w[start] + total + cross)
}
pub(super) fn eval(p: &Port, w: &[f64], x: &State) -> State {
    let a = &p.layers[0];
    let mut h = [0.; STACK];
    for (j, y) in h[..a.m].iter_mut().enumerate() {
        *y = a.activation.forward(messages(p, w, x, j).3)
    }
    h
}
pub(super) fn reverse(
    p: &Port,
    w: &[f64],
    x: &State,
    y: &State,
    dy: &State,
    g: &mut [f64],
) -> State {
    let op = &p.layers[0];
    let mut dx = [0.; STACK];
    for o in 0..op.m {
        let (start, v, total, _) = messages(p, w, x, o);
        let d = dy[o] * op.activation.slope(y[o]);
        g[start] += d;
        for (i, &a) in v.iter().enumerate().take(blocks(p)) {
            let dz = d * (1. + total - a);
            for j in keys(p, i) {
                g[start + 1 + j] += dz * x[j];
                dx[j] += dz * w[start + 1 + j];
            }
        }
    }
    dx
}
impl Graph {
    pub fn mixed(&self) -> [bool; Z] {
        match self.residual {
            Residual::Interactions(v) => v,
            _ => [false; Z],
        }
    }
    pub fn flip_interaction(&mut self, c: usize) {
        assert!(matches!(
            self.residual,
            Residual::Off | Residual::Interactions(_)
        ));
        let mut v = self.mixed();
        v[c] = !v[c];
        self.residual = if v.iter().any(|x| *x) {
            Residual::Interactions(v)
        } else {
            Residual::Off
        };
    }
    pub(super) fn shears(&self) -> bool {
        !matches!(self.residual, Residual::Off | Residual::Interactions(_))
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn two_contexts_no_extra_weight_or_label() {
        for rule in [Objective::Cohesion, Objective::Contrast, Objective::Local] {
            let mut shape = super::super::super::policy::Arm::Locked.anchor().unwrap();
            shape.rule[0] = rule;
            let mut g = Graph::new(shape, 29);
            let mut r = SplitMix64::new(8);
            let mut x = (0..K * V).map(|_| r.uniform(1.)).collect::<Vec<_>>();
            let rows: Vec<Transition> = (0..2)
                .flat_map(|c| {
                    (0..60).map(move |j| {
                        [
                            c,
                            j % 10,
                            (j * 3 + 2) % 10,
                            j / 20,
                            (j / 2) % 10,
                            (j / 10) % 2,
                        ]
                    })
                })
                .collect();
            let old = g.objective(&rows, &x);
            let before = g.traces(&rows, &x);
            let n = g.params.clone();
            g.flip_interaction(1);
            let after = g.traces(&rows, &x);
            assert_eq!(n, g.params);
            assert_eq!(before[0][1].local, after[0][1].local);
            assert_ne!(before[0][61].local, after[0][61].local);
            let (_, dx, dw) = g.objective(&rows, &x);
            for (i, d) in dw.iter().enumerate() {
                let h = 1e-6;
                let v = g.params[i];
                g.params[i] = v + h;
                let a = g.objective(&rows, &x).0;
                g.params[i] = v - h;
                let b = g.objective(&rows, &x).0;
                g.params[i] = v;
                assert!((d - (a - b) / (2. * h)).abs() < 2e-6, "edge {i}");
            }
            for (i, d) in dx.iter().enumerate() {
                let h = 1e-6;
                let v = x[i];
                x[i] = v + h;
                let a = g.objective(&rows, &x).0;
                x[i] = v - h;
                let b = g.objective(&rows, &x).0;
                x[i] = v;
                assert!((d - (a - b) / (2. * h)).abs() < 2e-6, "signal {i}");
            }
            g.flip_interaction(1);
            assert_eq!(g.objective(&rows, &x), old);
        }
    }
}
