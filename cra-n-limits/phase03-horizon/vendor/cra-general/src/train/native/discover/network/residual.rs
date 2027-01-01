//! A reversible residual over *existing* messages. Every source contribution
//! uses its own learned block of the first affine operation. No new graph edge
//! to an input that the chosen topology did not expose. A hidden predecessor
//! is one source regardless of its width.
//!
//! For fixed inputs and weights, split the activation into y=(a,b).
//! q=tanh(a), (k_i,v_i)=W_i x_i. Add tanh(sum_i (p_i-1/n) v_i) to b,
//! where p=softmax(K q / sqrt(d)). Subtract the same term to invert.
//! This property applies to the coupling, not the optimizer or graph search.
use super::*;
const SOURCES: usize = 5;
const HALF: usize = WIDTH / 2;

#[derive(Clone, Copy, Default, Debug, Serialize, Deserialize, PartialEq, Eq)]
pub enum Residual {
    #[default]
    Off,
    Content,
    Fixed,
    Random(u64),
    Interactions([bool;Z]),
}
#[derive(Clone, Default, Debug)]
pub(super) struct Read {
    pub weights: [f64; SOURCES],
    pub change: [f64; HALF],
    query: [f64; HALF],
    message: [[f64; WIDTH]; SOURCES],
    pub count: usize,
}
fn group(p: &Port, i: usize) -> std::ops::Range<usize> {
    if i < p.feeds.len() {
        i * FEAT..(i + 1) * FEAT
    } else {
        p.feeds.len() * FEAT..p.layers[0].n
    }
}
impl Read {
    pub(super) fn new(route: Residual, p: &Port, params: &[f64], x: &State, y: &State) -> Self {
        let op = &p.layers[0];
        let h = op.m / 2;
        let count = p.feeds.len() + usize::from(p.latent > 0);
        assert!(op.m % 2 == 0 && h > 0 && count <= SOURCES);
        let mut s = Self {
            count,
            ..Default::default()
        };
        let mut rng = if let Residual::Random(seed) = route {
            Some(SplitMix64::new(seed ^ (op.start as u64)))
        } else {
            None
        };
        for j in 0..h {
            s.query[j] = y[j].tanh();
        }
        let mut top = f64::NEG_INFINITY;
        for i in 0..count {
            let part = &mut s.message[i];
            for j in 0..op.m {
                let off = op.start + j * (op.n + 1) + 1;
                for k in group(p, i) {
                    part[j] += x[k] * params[off + k];
                }
            }
            s.weights[i] = match route {
                Residual::Content => {
                    part[..h]
                        .iter()
                        .zip(&s.query)
                        .map(|(a, b)| a * b)
                        .sum::<f64>()
                        / (h as f64).sqrt()
                }
                Residual::Fixed => (2. * i as f64 + 1.) / count as f64 - 1.,
                Residual::Random(_) => rng.as_mut().unwrap().uniform(1.),
                Residual::Off | Residual::Interactions(_) => 0.,
            };
            top = top.max(s.weights[i]);
        }
        let mut norm = 0.;
        for v in &mut s.weights[..count] {
            *v = (*v - top).exp();
            norm += *v;
        }
        for i in 0..count {
            s.weights[i] /= norm;
            let alpha = s.weights[i] - 1. / count as f64;
            for j in 0..h {
                s.change[j] += alpha * s.message[i][j + h];
            }
        }
        for x in &mut s.change[..h] {
            *x = x.tanh();
        }
        s
    }
    pub(super) fn apply(&self, y: &mut State, width: usize, sign: f64) {
        let h = width / 2;
        for j in 0..h {
            y[j + h] += sign * self.change[j];
        }
    }
    /// dL/dV, dL/dK, and dL/dq all feed the original optimizer.
    fn back(
        &self,
        route: Residual,
        p: &Port,
        w: &[f64],
        x: &State,
        dy: &mut State,
        g: &mut [f64],
    ) -> State {
        let op = &p.layers[0];
        let h = op.m / 2;
        let mut dv = [0.; HALF];
        let mut da = [0.; SOURCES];
        let mut mean = 0.;
        for j in 0..h {
            dv[j] = dy[j + h] * (1. - self.change[j] * self.change[j]);
        }
        for i in 0..self.count {
            for j in 0..h {
                da[i] += dv[j] * self.message[i][h + j];
            }
            mean += self.weights[i] * da[i];
        }
        let mut dx = [0.; STACK];
        for i in 0..self.count {
            let ds = if route == Residual::Content {
                self.weights[i] * (da[i] - mean) / (h as f64).sqrt()
            } else {
                0.
            };
            for j in 0..h {
                dy[j] += ds * self.message[i][j] * (1. - self.query[j] * self.query[j]);
                let dk = ds * self.query[j];
                let value = (self.weights[i] - 1. / self.count as f64) * dv[j];
                let ko = op.start + j * (op.n + 1) + 1;
                let vo = ko + h * (op.n + 1);
                for k in group(p, i) {
                    g[ko + k] += dk * x[k];
                    g[vo + k] += value * x[k];
                    dx[k] += w[ko + k] * dk + w[vo + k] * value;
                }
            }
        }
        dx
    }
}
impl Graph {
    /// Same reverse path for the induced transition objective and BPTT.
    pub(super) fn back_port(
        &self,
        p: &Port,
        frame: &Frame,
        mut d: State,
        grad: &mut [f64],
    ) -> State {
        for (index, op) in p.layers.iter().enumerate().rev() {
            let x = &frame.local[index];
            let y = &frame.local[index + 1];
            if index==0 && frame.mixed{
                d=mixing::reverse(p,&self.params,x,y,&d,grad);
            }else if index==0 && self.shears(){
                let aux = Read::new(self.residual, p, &self.params, x, y);
                let mut base = *y;
                aux.apply(&mut base, op.m, -1.);
                let dx = aux.back(self.residual, p, &self.params, x, &mut d, grad);
                d = op.reverse(&self.params, x, &base, &d, grad);
                for i in 0..op.n {
                    d[i] += dx[i];
                }
            } else {
                d = op.reverse(&self.params, x, y, &d, grad);
            }
        }
        d
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    fn signal() -> Vec<f64> {
        let mut r = SplitMix64::new(1);
        (0..K * V).map(|_| r.uniform(1.)).collect()
    }
    #[test]
    fn shear_is_locally_reversible_and_respects_cuts() {
        let tokens = signal();
        for width in [2, 4, 6] {
            let mut s = Shape::fixed(true);
            s.link = Link::Both;
            s.width = [width; 2];
            let mut g = Graph::new(s, 53);
            g.residual = Residual::Content;
            let p = &g.nodes[1];
            let mut a = [0.; STACK];
            a[..width as usize].fill(0.21);
            let mut b = a;
            b[0] += 0.5;
            let r = [0, 2, 3, 1, 4, 1];
            let f = g.forward(p, &tokens, r, &a, false, 0);
            let mut y = f.local[1];
            let x = &f.local[0];
            let op = &p.layers[0];
            let read = Read::new(g.residual, p, &g.params, x, &y);
            assert!(read.change.iter().any(|v| v.abs() > 1e-8));
            read.apply(&mut y, op.m, -1.);
            let orig = op.eval(&g.params, x);
            for (z, v) in y.iter().zip(orig) {
                assert!((z - v).abs() < 1e-12);
            }
            let m = g.forward(p, &tokens, r, &a, true, 0);
            let n = g.forward(p, &tokens, [0, 2, 3, 1, 7, 1], &b, true, 0);
            assert_eq!(m.last(p), n.last(p));
            let m = g.forward(p, &tokens, r, &a, false, 1);
            let n = g.forward(p, &tokens, [0, 7, 3, 1, 4, 1], &a, false, 1);
            assert_eq!(m.last(p), n.last(p));
        }
    }
    #[test]
    fn coupled_graph_vjp_matches_every_weight_and_input() {
        for (cont, style, route) in [
            (false, Objective::Category, Residual::Content),
            (false, Objective::Cohesion, Residual::Content),
            (false, Objective::Category, Residual::Random(427)),
            (false, Objective::Category, Residual::Fixed),
            (true, Objective::Category, Residual::Content),
        ] {
            let mut s = Shape::fixed(!cont);
            s.link = if cont { Link::None } else { Link::Both };
            s.continuous = cont;
            s.width = [4, 6];
            s.rule = [style, Objective::Category];
            s.depth = [1, 2];
            s.shared = true;
            let mut g = Graph::new(s, 447);
            g.residual = route;
            let rows = [
                [0, 1, 2, 0, 2, 1],
                [0, 4, 3, 1, 1, 0],
                [0, 1, 5, 1, 1, 0],
                [0, 8, 6, 0, 2, 1],
                [1, 3, 2, 0, 4, 0],
                [1, 2, 1, 1, 4, 1],
                [1, 1, 1, 1, 5, 1],
            ];
            let seq = vec![super::super::super::Episode {
                query: super::super::super::Query {
                    context: 0,
                    frames: vec![[1, 2], [3, 4], [2, 1]],
                },
                observed: vec![0, 1, 2],
            }];
            let obj = |m: &Graph, v: &[f64]| {
                if cont {
                    m.bptt(&seq, v)
                } else {
                    m.objective(&rows, v)
                }
            };
            let mut w = signal();
            let (_, gw, gp) = obj(&g, &w);
            for (i, d) in gp.iter().enumerate() {
                let save = g.params[i];
                g.params[i] = save + 1e-5;
                let a = obj(&g, &w).0;
                g.params[i] = save - 1e-5;
                let b = obj(&g, &w).0;
                g.params[i] = save;
                assert!(
                    ((a - b) / 2e-5 - d).abs() < 1e-6,
                    "{i}: {} vs {d}",
                    (a - b) / 2e-5
                );
            }
            for (i, d) in gw.iter().enumerate() {
                let save = w[i];
                w[i] = save + 1e-5;
                let a = obj(&g, &w).0;
                w[i] = save - 1e-5;
                let b = obj(&g, &w).0;
                w[i] = save;
                assert!(
                    ((a - b) / 2e-5 - d).abs() < 1e-6,
                    "{i}: {} vs {d}",
                    (a - b) / 2e-5
                );
            }
        }
    }
}
