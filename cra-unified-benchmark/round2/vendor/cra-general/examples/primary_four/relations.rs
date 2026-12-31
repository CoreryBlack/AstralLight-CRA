//! Independent, deliberately structured control. Learn the span of observed
//! triples per operator, with the same features for all operators. The label
//! is NOT supplied to inference. It tests up to 100 candidate values.
use super::*;
use serde::Deserialize;
use std::io::Write;
type Vec7 = [f64; 7];

#[derive(Serialize, Deserialize, Default)]
pub(super) struct Memory {
    pairs: bool,
    basis: [Vec<Vec7>; 4],
}

fn feature(a: i64, b: i64, z: i64, pairs: bool) -> Vec7 {
    let [x, y, v] = [a, b, z].map(|i| i as f64 / 10.);
    let mut f = [1., x, y, v, 0., 0., 0.];
    if pairs {
        f[4..].copy_from_slice(&[x * y, x * v, y * v]);
    }
    f
}
fn length(f: &Vec7) -> f64 {
    f.iter().map(|v| v * v).sum::<f64>().sqrt()
}

impl Memory {
    /// V2 positive control only. Project once along the answer coordinate
    /// instead of enumerating values. Still uses V1 hand-built features.
    pub(super) fn direct_control(&self, a: i64, op: usize, b: i64) -> Option<i64> {
        let u = self.residual(op, feature(a, b, 0, self.pairs));
        let v = self.residual(op, feature(a, b, 10, self.pairs));
        let d: Vec7 = std::array::from_fn(|j| v[j] - u[j]);
        let denom = d.iter().map(|t| t * t).sum::<f64>();
        if denom < 1e-16 {
            return None;
        }
        let z = (-10. * d.iter().zip(u).map(|(x, y)| x * y).sum::<f64>() / denom).round();
        if !(0.0..=99.0).contains(&z) {
            return None;
        }
        let y = z as i64;
        let f = feature(a, b, y, self.pairs);
        (length(&self.residual(op, f)) <= 1e-8 * length(&f)).then_some(y)
    }
    fn residual(&self, op: usize, mut f: Vec7) -> Vec7 {
        // Two passes of modified Gram-Schmidt limit drift after reloading.
        for _ in 0..2 {
            for u in &self.basis[op] {
                let dot: f64 = f.iter().zip(u).map(|(x, y)| x * y).sum();
                for (x, y) in f.iter_mut().zip(u) {
                    *x -= dot * y;
                }
            }
        }
        f
    }
    pub(super) fn learn(rows: &[Item], pairs: bool) -> Self {
        let mut m = Self {
            pairs,
            ..Default::default()
        };
        for x in rows {
            assert_eq!(x.part, "train");
            let v = m.residual(x.op, feature(x.a, x.b, x.answer, pairs));
            let n = length(&v);
            if n > 1e-9 {
                m.basis[x.op].push(v.map(|y| y / n));
            }
        }
        m
    }
    // Only the public prompt and a candidate set enter the comparison.
    pub(super) fn choose(
        &self,
        a: i64,
        op: usize,
        b: i64,
        choices: impl IntoIterator<Item = i64>,
    ) -> Option<i64> {
        let mut matches = choices.into_iter().filter(|&z| {
            let f = feature(a, b, z, self.pairs);
            length(&self.residual(op, f)) <= 1e-8 * length(&f)
        });
        let first = matches.next()?;
        matches.next().is_none().then_some(first)
    }
}

#[derive(Serialize, Deserialize)]
struct Controls {
    full: Memory,
    linear: Memory,
    permuted: Memory,
}
pub(super) fn fit(path: &str) -> Fallible<()> {
    let mut ds = subset("train");
    let full = Memory::learn(&ds, true);
    let linear = Memory::learn(&ds, false);
    let mut r = SplitMix64::new(9001);
    for op in 0..4 {
        let mut labels = ds
            .iter()
            .filter(|x| x.op == op)
            .map(|x| x.answer)
            .collect::<Vec<_>>();
        shuffle(&mut labels, &mut r);
        for x in ds.iter_mut().filter(|x| x.op == op) {
            x.answer = labels.pop().unwrap();
        }
    }
    let permuted = Memory::learn(&ds, true);
    println!(
        "{}",
        json!({"full":full.basis.each_ref().map(Vec::len),"linear":linear.basis.each_ref().map(Vec::len),"permuted":permuted.basis.each_ref().map(Vec::len)})
    );
    let mut fp = fs::File::create_new(path)?;
    fp.write_all(&serde_json::to_vec_pretty(&Controls {
        full,
        linear,
        permuted,
    })?)?;
    Ok(())
}

// Rank numeric strings by both autoregressive probabilities. This is more
// expensive than greedy decoding. All logits use the original full support.
fn top_five(m: &GeneralCraLm, a: i64, op: usize, b: i64) -> Fallible<Vec<i64>> {
    let mut prefix = prompt(a, op, b);
    let first = logits(m, &prefix)?;
    let mut ordered = Vec::new();
    for i in 0..10 {
        prefix.push(i);
        let second = logits(m, &prefix)?;
        prefix.pop();
        for j in 0..10 {
            let score = masked_log_probability(&first, &vocab(), i, 1.)?
                + masked_log_probability(&second, &vocab(), j, 1.)?;
            ordered.push((10 * i + j, score));
        }
    }
    ordered.sort_by(|a, b| b.1.total_cmp(&a.1));
    Ok(ordered.into_iter().take(5).map(|row| row.0).collect())
}
pub(super) fn solve(t: &Trainer, memory: &str, a: i64, op: usize, b: i64) -> Fallible<()> {
    let c: Controls = serde_json::from_slice(&fs::read(memory)?)?;
    let options = top_five(t.model(), a, op, b)?;
    println!(
        "{}",
        json!({"expression":format!("{a} {} {b}",OPS[op]),"greedy":number(predict(t.model(),a,op,b)?),"top5":options,"verified_top5":c.full.choose(a,op,b,options.iter().copied()),"relation_only":c.full.choose(a,op,b,0..100)})
    );
    Ok(())
}
pub(super) fn review(t: &Trainer, path: &str, part: &str) -> Fallible<()> {
    let c: Controls = serde_json::from_slice(&fs::read(path)?)?;
    let fp = fingerprint(t);
    let mut results = Vec::new();
    for x in subset(part) {
        let (a, k, b) = (x.a, x.op, x.b);
        let options = top_five(t.model(), a, k, b)?;
        let verified = c.full.choose(a, k, b, options.iter().copied());
        results.push(json!({"item":x,"top5":options,"verified_top5":verified,
      "relation_only":c.full.choose(a,k,b,0..100),"linear":c.linear.choose(a,k,b,0..100),
      "permuted":c.permuted.choose(a,k,b,0..100)}));
    }
    assert_eq!(fp, fingerprint(t));
    println!(
        "{}",
        json!({"part":part,"fingerprint":fp,"examples":results})
    );
    Ok(())
}
