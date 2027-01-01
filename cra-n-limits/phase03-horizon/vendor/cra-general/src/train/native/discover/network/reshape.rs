//! Coordinate transfer across sparse changes of the native port graph.
//! Coordinates identify sources, not their flattened positions. New edges
//! start silent. Dormant coordinates are discarded, including Adam moments.
use super::*;

fn sources(p: &Port) -> Vec<(usize, usize, usize)> {
    let mut ids = Vec::new();
    for &(col, addr) in &p.feeds {
        ids.extend((0..FEAT).map(|k| (col, addr, k)));
    }
    ids.extend((0..p.latent).map(|k| (usize::MAX, 0, k)));
    ids
}

impl Shape {
    /// Size the active graph without allocating any over-budget candidate.
    pub(crate) fn count_scalars(&self) -> usize {
        let s = self.canonical();
        assert!(!s.continuous);
        (0..s.ports())
            .map(|i| {
                let t = i ^ s.first as usize;
                let w = s.width[t] as usize;
                let n = FEAT
                    * (s.inputs[t].count_ones() as usize + usize::from(i > 0 && s.link.class()))
                    + usize::from(i > 0 && s.link.hidden()) * s.width[s.first as usize] as usize;
                w * (1 + n)
                    + (s.depth[t] as usize - 1) * w * (w + 1)
                    + usize::from(s.rule[t] == Objective::Category) * N * Z * (w + 1)
            })
            .sum()
    }
}
impl Graph {
    /// Identity-preserving map for coordinates with the same two endpoints.
    pub(crate) fn reshape(
        &self,
        spec: Shape,
        m: &[f64],
        v: &[f64],
    ) -> (Self, Vec<f64>, Vec<f64>, usize) {
        assert_eq!(m.len(), self.params.len());
        assert_eq!(v.len(), m.len());
        assert_eq!(self.spec.depth, [1, 1]);
        assert_eq!(spec.depth, self.spec.depth);
        assert_eq!(spec.rule, self.spec.rule);
        assert!(spec.memory && !spec.continuous);
        assert_eq!(spec.first, self.spec.first);
        let mut out = Graph::new(spec, 0);
        out.residual = self.residual;
        let n = out.params.len();
        let mut first = vec![0.; n];
        let mut second = vec![0.; n];
        let mut kept = 0;
        let initialized = out.params.clone();
        out.params.fill(0.);
        // Leave incoming weights of entirely new hidden neurons initialized.
        // Their outgoing edges start at zero, preserving the previous output
        // without stranding both sides of a neuron at zero gradient.
        for (new, old) in out.nodes.iter().zip(&self.nodes) {
            let a = &new.layers[0];
            let b = &old.layers[0];
            if a.m > b.m {
                let r = a.start + b.m * (a.n + 1)..a.start + a.m * (a.n + 1);
                out.params[r.clone()].copy_from_slice(&initialized[r]);
            }
        }
        let mut copy = |dst: usize, src: usize| {
            out.params[dst] = self.params[src];
            first[dst] = m[src];
            second[dst] = v[src];
            kept += 1;
        };
        for (new, old) in out.nodes.iter().zip(&self.nodes) {
            assert_eq!(new.target, old.target);
            let before = sources(old);
            let after = sources(new);
            for (idx, (a, b)) in new
                .layers
                .iter()
                .chain(&new.head)
                .zip(old.layers.iter().chain(&old.head))
                .enumerate()
            {
                for row in 0..a.m.min(b.m) {
                    let dst = a.start + row * (a.n + 1);
                    let src = b.start + row * (b.n + 1);
                    copy(dst, src);
                    if idx == 0 {
                        for (k, item) in after.iter().enumerate() {
                            if let Some(j) = before.iter().position(|x| x == item) {
                                copy(dst + 1 + k, src + 1 + j);
                            }
                        }
                    } else {
                        for j in 1..=a.n.min(b.n) {
                            copy(dst + j, src + j);
                        }
                    }
                }
            }
        }
        (out, first, second, kept)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::train::native::discover::policy::Arm;
    #[test]
    fn removing_then_reinserting_a_source_does_not_move_unrelated_coordinates() {
        let a = Arm::Locked.anchor().unwrap();
        let g = Graph::new(a, 321);
        let m: Vec<_> = (0..g.params.len()).map(|x| (x + 1) as f64).collect();
        let v: Vec<_> = m.iter().map(|x| x * x).collect();
        let mut b = a;
        b.inputs[1] &= !2;
        let (r, mm, vv, k) = g.reshape(b, &m, &v);
        assert_eq!(k, g.params.len() - 18);
        let (z, mo, vo, retained) = r.reshape(a, &mm, &vv);
        assert_eq!(retained, k);
        assert_eq!(mo.iter().filter(|v| **v == 0.).count(), 18);
        for i in 0..mo.len() {
            let on = mo[i] != 0.;
            assert_eq!(mo[i], if on { m[i] } else { 0. });
            assert_eq!(vo[i], if on { v[i] } else { 0. });
            assert_eq!(z.params[i], if on { g.params[i] } else { 0. });
        }
        assert_eq!(z.params[1 + 3], 0.);
        assert_eq!(z.params[1 + 6], g.params[1 + 6]);
    }
    #[test]
    fn widened_neurons_are_silent_but_not_disconnected() {
        let mut a = Arm::Locked.anchor().unwrap();
        a.width[1] = 2;
        let g = Graph::new(a, 9);
        let mut b = a;
        b.width[1] = 4;
        let z = vec![0.; g.params.len()];
        let (new, m, v, k) = g.reshape(b, &z, &z);
        assert_eq!(k, g.params.len());
        assert!(
            new.params.iter().filter(|x| **x != 0.).count()
                > g.params.iter().filter(|x| **x != 0.).count()
        );
        let (old, _, _, _) = new.reshape(a, &m, &v);
        assert_eq!(old.params, g.params);
    }
}
