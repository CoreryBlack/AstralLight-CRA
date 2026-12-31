//! Sparse response coordinates and shared-channel graph growth.
pub mod novelty;
pub mod weave;
use super::*;
use flux::Flux;
use serde::Deserialize;
const N: usize = 6;
#[derive(Clone)]
pub struct Morph {
    pub old: Flux,
    pub w: [f64; 6],
}
#[derive(Clone, Copy, Debug, Serialize, Deserialize, PartialEq)]
struct Node(usize, usize, usize);
#[derive(Clone, Default, Debug, Serialize, Deserialize, PartialEq)]
pub struct Graph {
    width: usize,
    nodes: Vec<Node>,
    root: Option<usize>,
}
#[derive(Default, Debug, Serialize)]
pub struct Report {
    pub opened: bool,
    pub accepted: bool,
    pub calls: usize,
    pub pairs: usize,
    pub expanded: usize,
    pub active: usize,
    pub reused: usize,
    pub created: usize,
}
#[derive(Clone, Copy)]
struct Axis {
    id: usize,
    x: [f64; N],
    d: [f64; N],
}
pub(crate) fn run(net: &Reader, k: usize, x: f64, y: f64) -> Option<f64> {
    let [u, v] = net.primitive(k, [x, 1.], [y, 1.], Control::Full)?;
    Some(u / v)
}
impl Graph {
    pub fn predict(&self, net: &Reader, x: &[f64]) -> Option<f64> {
        if x.len() != self.width {
            return None;
        }
        fn read(
            g: &Graph,
            net: &Reader,
            x: &[f64],
            i: usize,
            cache: &mut [Option<f64>],
        ) -> Option<f64> {
            if i < x.len() {
                return Some(x[i]);
            }
            let key = i - x.len();
            if let Some(v) = *cache.get(key)? {
                return Some(v);
            }
            let Node(k, a, b) = *g.nodes.get(key)?;
            if a >= i || b >= i {
                return None;
            }
            let v = run(
                net,
                k,
                read(g, net, x, a, cache)?,
                read(g, net, x, b, cache)?,
            )?;
            cache[key] = Some(v);
            Some(v)
        }
        read(self, net, x, self.root?, &mut vec![None; self.nodes.len()])
    }
    fn intern(&mut self, node: Node) -> usize {
        let j = self
            .nodes
            .iter()
            .position(|&z| z == node)
            .unwrap_or_else(|| {
                self.nodes.push(node);
                self.nodes.len() - 1
            });
        self.width + j
    }
}
fn draw(r: &mut SplitMix64, n: usize) -> Vec<f64> {
    (0..n).map(|_| (r.next_u64() % 10) as f64 - 4.).collect()
}
impl Morph {
    // Encode eight discrete addresses losslessly in two f64 integer slots.
    pub fn pack(&self, f: &Fold, m: &GeneralCraLm) -> Result<GeneralCraLm> {
        let mut out = self.old.pack(f, m)?;
        let mut v = f.prior.bank(&out);
        let o = 2 * m.config().width;
        for i in 0..2 {
            let mut code = -100. - v[o + i];
            for j in 0..3 {
                code = 257. * code + (v[o + 2 + i * 3 + j] + 1.)
            }
            v[o + i] = -500. - code
        }
        v[o + 2..o + 8].copy_from_slice(&self.w);
        f.prior.commit(&mut out, &v)?;
        Ok(out)
    }
    pub fn unpack(f: &Fold, m: &GeneralCraLm) -> Result<(Self, GeneralCraLm)> {
        f.prior.check(m)?;
        let mut out = m.clone();
        let mut v = f.prior.bank(m);
        let o = 2 * m.config().width;
        let w: [f64; 6] = v[o + 2..o + 8].try_into().unwrap();
        if w.iter().any(|x| !x.is_finite()) {
            return Err(invalid());
        }
        for i in 0..2 {
            let mut code = -500. - v[o + i];
            if code.fract() != 0. || !(0.0..64. * 257f64.powi(3)).contains(&code) {
                return Err(invalid());
            }
            for j in (0..3).rev() {
                v[o + 2 + i * 3 + j] = code % 257. - 1.;
                code = (code / 257.).floor()
            }
            v[o + i] = -100. - code
        }
        f.prior.commit(&mut out, &v)?;
        let (old, m) = Flux::unpack(f, &out)?;
        Ok((Self { old, w }, m))
    }
    // Fit a shared upstream response for two local sensitivities. The ranker
    // learns which deviations matter from the consequences of complete paths.
    fn proposal(&self, net: &Reader, k: usize, a: Axis, b: Axis) -> Option<(f64, Axis)> {
        let mut c = Axis {
            id: 0,
            x: [0.; N],
            d: [0.; N],
        };
        let mut f = [0.; 6];
        for t in 0..N {
            let (x, z) = (a.x[t], b.x[t]);
            let g = run(net, k, x, z)?;
            let u = run(net, k, x + 1., z)? - g;
            let v = run(net, k, x, z + 1.)? - g;
            let (p, q) = (a.d[t], b.d[t]);
            let s = (p * u + q * v) / (u * u + v * v).max(1e-15);
            let e = (p - u * s).powi(2) + (q - v * s).powi(2);
            c.x[t] = g;
            c.d[t] = s;
            let r = e / (1. + p * p + q * q);
            f[0] += r;
            f[1] += r.sqrt();
            f[2] += e / (1. + e);
            f[3] += g.abs() / (1. + g.abs());
            f[4] += s.abs() / (1. + s.abs());
            f[5] += s / (1. + s.abs());
        }
        Some((self.w.iter().zip(f).map(|(w, x)| w * x).sum(), c))
    }
    fn grow(
        &self,
        net: &Reader,
        g: &Graph,
        axes: &[Axis],
        y: &[f64; N],
        r: &mut Report,
    ) -> Option<Graph> {
        // Keep alternative latent orientations alive until later measurements
        // resolve them. States are equivalent here only on the observed probes.
        let mut beam = vec![(0., g.clone(), axes.to_vec())];
        while !beam.is_empty() {
            let mut pool = vec![];
            for (prior, h, axes) in beam {
                if axes.len() == 1 {
                    if axes[0].x == *y {
                        return Some(Graph {
                            root: Some(axes[0].id),
                            ..h
                        });
                    }
                    continue;
                }
                if axes.is_empty() || r.expanded >= 24 {
                    continue;
                }
                r.expanded += 1;
                for (i, &a) in axes.iter().enumerate() {
                    for (j, &b) in axes.iter().enumerate() {
                        if i == j {
                            continue;
                        }
                        for k in 0..4 {
                            r.pairs += 1;
                            if let Some((score, mut c)) = self.proposal(net, k, a, b) {
                                if axes.len() == 2 && c.x != *y {
                                    continue;
                                }
                                let mut child = h.clone();
                                c.id = child.intern(Node(k, a.id, b.id));
                                let mut next = axes.clone();
                                next[i.min(j)] = c;
                                next.remove(i.max(j));
                                pool.push((score + prior, child, next))
                            }
                        }
                    }
                }
            }
            pool.sort_by(|a, b| b.0.total_cmp(&a.0));
            beam = vec![];
            let mut seen = vec![];
            for item in pool {
                let key = item.2.iter().map(|a| (a.x, a.d)).collect::<Vec<_>>();
                if seen.contains(&key) {
                    continue;
                }
                seen.push(key);
                beam.push(item);
                if beam.len() == 4 {
                    break;
                }
            }
        }
        None
    }
    pub fn observe(
        &self,
        net: &Reader,
        g: &mut Graph,
        rng: &mut SplitMix64,
        x: &[f64],
        out: f64,
        mut act: impl FnMut(&[f64]) -> f64,
    ) -> Result<Report> {
        self.measure(net, g, rng, x, out, &mut act, None)
    }
    fn measure(
        &self,
        net: &Reader,
        g: &mut Graph,
        rng: &mut SplitMix64,
        x: &[f64],
        out: f64,
        act: &mut impl FnMut(&[f64]) -> f64,
        mut extension: Option<&mut weave::Search>,
    ) -> Result<Report> {
        let n = x.len();
        if !(1..=256).contains(&n)
            || g.width != 0 && g.width != n
            || !out.is_finite()
            || x.iter().any(|a| !a.is_finite())
        {
            return Err(invalid());
        }
        let mut r = Report::default();
        let w = self.old.w;
        let gate = w[0]
            + g.predict(net, x).map_or(w[3], |p| {
                let d = (p - out).abs();
                w[1] * d / (1. + d)
            });
        if gate <= 0. {
            return Ok(r);
        }
        r.opened = true;
        let mut axes: Vec<_> = (0..n)
            .map(|id| Axis {
                id,
                x: [0.; N],
                d: [0.; N],
            })
            .collect();
        let mut y = [0.; N];
        for t in 0..N {
            let mut q = draw(rng, n);
            y[t] = act(&q);
            r.calls += 1;
            for a in &mut axes {
                let i = a.id;
                a.x[t] = q[i];
                q[i] += 1.;
                a.d[t] = act(&q) - y[t];
                q[i] -= 1.;
                r.calls += 1
            }
        }
        axes.retain(|a| a.d.iter().any(|&v| v != 0.));
        r.active = axes.len();
        if axes.len() > 8 {
            return Ok(r);
        }
        let base = Graph {
            width: n,
            ..g.clone()
        };
        let mut candidate = self.grow(net, &base, &axes, &y, &mut r);
        if candidate.is_none()
            && let Some(search) = extension.as_deref_mut()
        {
            candidate = search.explore(net, &base, &axes, rng, act, &mut r);
        }
        if let Some(h) = candidate {
            if h.predict(net, x) != Some(out) {
                return Ok(r);
            }
            for _ in 0..6 {
                let q = draw(rng, n);
                r.calls += 1;
                if h.predict(net, &q) != Some(act(&q)) {
                    return Ok(r);
                }
            }
            r.created = h.nodes.len() - g.nodes.len();
            r.reused = h.structure().nodes - r.created;
            r.accepted = true;
            *g = h
        }
        Ok(r)
    }
}
