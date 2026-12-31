use super::{Events, shuffle, structure};
use cra_general::{
    Result, Tensor,
    core::{
        Batch, Forward, GeneralCra,
        evolution::{Circuit, ReadMode, Source},
    },
    rng::SplitMix64,
};
use serde_json::{Value, json};
use std::collections::BTreeMap;

const D: usize = 20;
const PROBES: usize = 24;
type X = [f64; D];
type Episode = (Vec<X>, X);

/// The same dense basis encodes sensory input and actually observed output.
/// No part of it, including the scalar decoder, is given to the model.
struct World {
    seed: u64,
    basis: [X; D],
}
impl World {
    fn new(seed: u64) -> Self {
        let mut rng = SplitMix64::new(seed ^ 0xb5ac_1158);
        let mut basis = [[0.; D]; D];
        for i in 0..D {
            let mut x: X = std::array::from_fn(|_| rng.uniform(1.));
            for a in &basis[..i] {
                let p: f64 = a.iter().zip(x).map(|(a, b)| a * b).sum();
                for (v, u) in x.iter_mut().zip(a) {
                    *v -= p * u;
                }
            }
            let len = x.iter().map(|v| v * v).sum::<f64>().sqrt();
            basis[i] = x.map(|x| x / len);
        }
        Self { seed, basis }
    }
    fn s(&self, i: usize, t: f64) -> X {
        std::array::from_fn(|k| self.basis[i][k] + t * self.basis[i + 1][k])
    }
    fn cue(&self, i: usize) -> X {
        self.basis[12 + i]
    }
    fn individual(&self) -> Result<GeneralCra> {
        GeneralCra::fresh(D, 24, 16, self.seed)
    }
    fn queries(&self, mut task: impl FnMut(f64, f64) -> Episode) -> Vec<Episode> {
        let mut rng = SplitMix64::new(self.seed ^ 0x483d_cc7f);
        (0..PROBES)
            .map(|j| {
                let t = (j as f64 - 11.5) / 7. + 0.0031;
                let v = ((j * 11 % PROBES) as f64 - 11.5) / 7. - 0.0053;
                let (mut xs, y) = task(t, v);
                shuffle(&mut xs, &mut rng);
                (xs, y)
            })
            .collect()
    }
    fn confirm(&self, m: &GeneralCra, q: &[Episode]) -> Result<usize> {
        let frozen = self.individual()?;
        assert_eq!(m.weights(), frozen.weights());
        let mut restored = frozen;
        let bytes = m.snapshot()?;
        restored.restore(&bytes)?;
        assert_eq!(bytes, restored.snapshot()?);
        for (xs, _) in q {
            let a = m.forward(&batch(xs), true)?;
            let b = restored.forward_low_memory(&batch(xs), true)?;
            assert_eq!(a.output(), b.output());
            assert_eq!(a.circuit(0, xs.len() - 1), b.circuit(0, xs.len() - 1));
        }
        Ok(bytes.len())
    }
}

fn batch(xs: &[X]) -> Batch {
    Batch::new(
        Tensor::from_vec(vec![1, xs.len(), D], xs.concat()).unwrap(),
        None,
    )
}

fn witness(m: &mut GeneralCra, stream: &[Episode]) -> Result<Events> {
    let mut events = Events::default();
    for (xs, y) in stream {
        let p = m.forward(&batch(xs), true)?;
        events.count(m.observe(p, y)?);
    }
    Ok(events)
}

fn scramble(stream: &[Episode], classes: usize, seed: u64) -> Vec<Episode> {
    let mut rng = SplitMix64::new(seed ^ 0xa293_babe);
    let mut shuffled = stream.to_vec();
    for k in 0..classes {
        let mut ys = stream
            .iter()
            .skip(k)
            .step_by(classes)
            .map(|x| x.1)
            .collect::<Vec<_>>();
        shuffle(&mut ys, &mut rng);
        for (e, y) in shuffled.iter_mut().skip(k).step_by(classes).zip(ys) {
            e.1 = y;
        }
    }
    shuffled
}

fn depth(path: &Circuit) -> usize {
    let mut levels = vec![];
    for f in &path.firings {
        let h = f
            .inputs
            .iter()
            .map(|(_, s)| match s {
                Source::Input(_) => 0,
                Source::Internal(i) => levels[*i],
            })
            .max()
            .unwrap_or_default();
        levels.push(h + 1);
    }
    levels.last().copied().unwrap_or_default()
}

#[derive(Default)]
struct Score {
    n: usize,
    hits: usize,
    rss: f64,
    scale: f64,
    depths: [usize; 5],
    ambiguous: usize,
    truncated: usize,
    parallel: usize,
}
impl Score {
    fn push(&mut self, p: &Forward, t: usize, y: &X) {
        let actual = &p.output().data()[t * D..(t + 1) * D];
        let err: f64 = actual.iter().zip(y).map(|(x, y)| (x - y).powi(2)).sum();
        let norm: f64 = y.iter().map(|x| x * x).sum();
        self.n += 1;
        self.hits += usize::from(err <= 0.01 * norm);
        self.rss += err;
        self.scale += norm;
        let path = p.circuit(0, t);
        self.depths[path.map_or(0, depth).min(4)] += 1;
        if let Some(c) = path {
            self.ambiguous += usize::from(c.competing > 1);
            self.truncated += usize::from(c.truncated);
            self.parallel += usize::from(c.firings.iter().any(|f| {
                f.inputs
                    .iter()
                    .filter(|(_, s)| matches!(s, Source::Internal(_)))
                    .count()
                    > 1
            }));
        }
    }
    fn summary(self) -> Value {
        json!({"correct":self.hits,"n":self.n,"nrmse":(self.rss/self.scale).sqrt(),
            "depth_0_1_2_3_4plus":self.depths,"multiple":self.ambiguous,"join":self.parallel,"cap":self.truncated})
    }
}

const ABLATIONS: &[(&str, ReadMode)] = &[
    ("linear_only", ReadMode::LinearOnly),
    ("off", ReadMode::Off),
    ("isolated", ReadMode::NoLinks),
    ("neutral", ReadMode::NeutralLinks),
    ("address_only", ReadMode::AddressOnly),
    ("value_only", ReadMode::ValueOnly),
];

fn probe(m: &GeneralCra, qs: &[Episode], ablate: bool) -> Result<Value> {
    let stamp = m.snapshot()?;
    let mut results: BTreeMap<&str, Score> = BTreeMap::new();
    let mut first = Value::Null;
    for (xs, y) in qs {
        let t = xs.len() - 1;
        let x = batch(xs);
        let p = m.forward(&x, true)?;
        results.entry("full").or_default().push(&p, t, y);
        if !ablate {
            continue;
        }
        if first.is_null() {
            first = json!({"path":p.circuit(0,t),
                "gate":p.value("population_gate").and_then(|a|a.data().last())});
        }
        let mut controls = ABLATIONS.to_vec();
        if let Some(c) = p.circuit(0, t) {
            let edges = c.edges();
            if let Some(&e) = edges.first() {
                controls.push(("cut_used", ReadMode::WithoutEdge(e)));
                controls.push(("drop_source", ReadMode::WithoutUnit(e.from)));
                if let Some(other) = m.evolution().edges().find(|e| !edges.contains(e)) {
                    controls.push(("cut_unused", ReadMode::WithoutEdge(other)));
                }
            }
        }
        for (key, mode) in controls {
            let f = m.forward_controlled(&x, true, mode)?;
            results.entry(key).or_default().push(&f, t, y);
        }
    }
    assert_eq!(stamp, m.snapshot()?);
    let mut out = json!({});
    for (key, s) in results {
        out[key] = s.summary();
    }
    if ablate {
        out["example"] = first;
    }
    Ok(out)
}

fn seen(j: usize) -> f64 {
    ((j * 7) % 20) as f64 / 6. - 1.6
}

fn serial(w: &World) -> Result<Value> {
    let mut m = w.individual()?;
    let a = w.cue(0);
    let b = w.cue(1);
    let c = w.cue(2);
    let d = w.cue(3);
    let e = w.cue(4);
    let f = |x| 0.65 * x + 0.14;
    let g = |y| 0.27 - 0.83 * y;
    let h = |z| 0.72 * z - 0.38;
    let p = |x| 0.75 * x + 0.45;
    let mut stream = vec![];
    for j in 0..20 {
        let x = seen(j);
        stream.push((vec![w.s(0, x), a], w.s(2, f(x))));
        stream.push((vec![w.s(2, x), b, c], w.s(4, g(x))));
        stream.push((
            vec![w.s(4, x), d, e, w.s(10, seen((j * 3 + 5) % 20))],
            w.s(6, h(x)),
        ));
    }
    let events = witness(&mut m, &stream)?;
    let before = structure(m.evolution());
    let mut bogus = w.individual()?;
    witness(&mut bogus, &scramble(&stream, 3, w.seed))?;
    let one = w.queries(|x, _| (vec![w.s(0, x), a], w.s(2, f(x))));
    let two = w.queries(|x, _| (vec![w.s(0, x), a, b, c], w.s(4, g(f(x)))));
    let three = w.queries(|x, _| (vec![w.s(0, x), a, b, c, d, e], w.s(6, h(g(f(x))))));
    let other = w.queries(|x, _| (vec![w.s(2, x), b, c, d, e], w.s(6, h(g(x)))));
    let shifted = w.queries(|x, _| (vec![w.s(0, x), a, d, e], w.s(6, h(p(x)))));
    let baseline = json!({"observed":events,"structure":before,"direct":probe(&m,&one,false)?,
        "two":probe(&m,&two,true)?,"three":probe(&m,&three,true)?,
        "shuffled":probe(&bogus,&three,false)?,"pre_shift":probe(&m,&shifted,false)?,
        "retention":probe(&m,&other,false)?,"snapshot_bytes":w.confirm(&m,&three)?});
    // Continuous interference fork: new and established inputs have the same
    // length. Preserve both scores, even if the new episodes erase the old.
    let mut growing = m.clone();
    let extra = witness(&mut growing, &examples(w, true))?;
    let challenge = w.queries(|x, v| (vec![w.s(0, x), w.s(6, v)], w.s(4, x * v)));
    let mixed = json!({"events":extra,"state":structure(growing.evolution()),"retained":probe(&growing,&three,false)?,
        "new":probe(&growing,&challenge,false)?,"snapshot_bytes":w.confirm(&growing,&three)?});
    let new = (0..26)
        .map(|j| (vec![w.s(0, seen(j)), a], w.s(4, p(seen(j)))))
        .collect::<Vec<_>>();
    let changed = witness(&mut m, &new)?;
    Ok(
        json!({"before":baseline,"interleaved":mixed,"after":{"changes":changed,"structure":structure(m.evolution()),
        "shifted":probe(&m,&shifted,true)?,"retention":probe(&m,&other,false)?,"snapshot_bytes":w.confirm(&m,&shifted)?}}),
    )
}

fn order(w: &World) -> Result<Value> {
    let mut m = w.individual()?;
    let (a, b) = (w.cue(0), w.cue(1));
    let f = |x| 0.85 * x + 0.65;
    let g = |x| 0.2 - 0.85 * x;
    let mut stream = vec![];
    for j in 0..20 {
        let t = seen(j);
        for (op, y) in [(a, f(t)), (b, g(t))] {
            stream.push((vec![w.s(0, t), op], w.s(0, y)));
        }
    }
    let initial = witness(&mut m, &stream)?;
    let original = structure(m.evolution());
    let mut directions = vec![];
    for forward in [true, false] {
        let mut branch = m.clone();
        let composite = |x, first| if first { g(f(x)) } else { f(g(x)) };
        let target = |x, first| (vec![w.s(0, x), a, b], w.s(0, composite(x, first)));
        let queries = w.queries(|x, _| target(x, forward));
        let before = probe(&branch, &queries, false)?;
        let examples = [-0.75, 0.23, 1.08].map(|t| target(t, forward));
        let changes = witness(&mut branch, &examples)?;
        let unchanged = branch.evolution().units() == m.evolution().units();
        let after = json!({"score":probe(&branch,&queries,true)?,"same_units":unchanged,
            "events":changes,"snapshot_bytes":w.confirm(&branch,&queries)?,"state":structure(branch.evolution())});
        let reversal = (0..9)
            .map(|j| target(seen(j), !forward))
            .collect::<Vec<_>>();
        witness(&mut branch, &reversal)?;
        let reversed = w.queries(|x, _| target(x, !forward));
        directions.push(json!({"f_then_g":forward,"before":before,"after":after,
            "reversed":probe(&branch,&reversed,false)?,
            "reversal_same_units":branch.evolution().units()==m.evolution().units()}));
    }
    let shared = (0..28)
        .flat_map(|j| [a, b].map(|cue| (vec![w.s(0, seen(j)), cue], w.s(0, f(seen(j))))))
        .collect::<Vec<_>>();
    let changed = witness(&mut m, &shared)?;
    let mut merged = vec![];
    for cue in [a, b] {
        merged.push(probe(
            &m,
            &w.queries(|x, _| (vec![w.s(0, x), cue], w.s(0, f(x)))),
            false,
        )?);
    }
    Ok(
        json!({"initial":initial,"state":original,"directions":directions,
        "shared":{"events":changed,"state":structure(m.evolution()),"outputs":merged}}),
    )
}

fn branch(w: &World, equal_length: bool) -> Result<Value> {
    let mut m = w.individual()?;
    let (a, b, c) = (w.cue(0), w.cue(1), w.cue(2));
    let f = |x| 0.8 * x - 0.4;
    let g = |x| 0.15 - 0.6 * x;
    let h = |x, y| 0.65 * x - 0.72 * y + 0.25;
    let include = |mut items: Vec<X>| {
        if !equal_length {
            items.push(c);
        }
        items
    };
    let mut stream = vec![];
    for j in 0..20 {
        let x = seen(j);
        let v = seen((j * 3 + 2) % 20);
        stream.push((vec![w.s(0, x), a], w.s(2, f(x))));
        stream.push((vec![w.s(6, v), b], w.s(8, g(v))));
        stream.push((include(vec![w.s(2, x), w.s(8, v)]), w.s(4, h(x, v))));
    }
    let events = witness(&mut m, &stream)?;
    let probe_set = w.queries(|x, v| {
        (
            include(vec![w.s(0, x), w.s(6, v), a, b]),
            w.s(4, h(f(x), g(v))),
        )
    });
    Ok(
        json!({"observed":events,"structure":structure(m.evolution()),"score":probe(&m,&probe_set,true)?,
        "snapshot_bytes":w.confirm(&m,&probe_set)?}),
    )
}

fn examples(w: &World, typed: bool) -> Vec<Episode> {
    let mut result = vec![];
    for j in 0..6 {
        for k in 0..6 {
            let (x, v) = (j as f64 * 0.6 - 1.5, k as f64 * 0.6 - 1.5);
            result.push((
                vec![w.s(0, x), w.s(if typed { 6 } else { 0 }, v)],
                w.s(if typed { 4 } else { 0 }, x * v),
            ));
        }
    }
    result
}

/// Score an independent final answer; a close vector is not an exact integer.
fn integers(w: &World, m: &GeneralCra, start: i32) -> Result<Value> {
    let mut hits = 0;
    let mut total = 0;
    let mut abs = 0.;
    let mut sample = Value::Null;
    for i in start..start + 9 {
        for j in start..start + 9 {
            let x = batch(&[w.s(0, i as f64), w.s(0, j as f64)]);
            let p = m.forward(&x, true)?;
            let v: f64 = p.output().data()[D..]
                .iter()
                .zip(w.basis[1])
                .map(|(a, b)| a * b)
                .sum();
            let target = (i * j) as f64;
            if i == 7 && j == 9 {
                sample = json!({"actual":v,"expected":target});
            }
            hits += usize::from(v.round() == target);
            abs += (v - target).abs();
            total += 1;
        }
    }
    Ok(json!({"correct":hits,"n":total,"mae":abs/total as f64,"seven_by_nine":sample}))
}

fn nonlinear(w: &World) -> Result<Value> {
    let mut m = w.individual()?;
    let stream = examples(w, true);
    let events = witness(&mut m, &stream)?;
    let queries = w.queries(|x, v| (vec![w.s(0, x), w.s(6, v)], w.s(4, x * v)));
    let mut result = json!({"observed":events,"structure":structure(m.evolution()),"score":probe(&m,&queries,true)?,
        "snapshot_bytes":w.confirm(&m,&queries)?});
    let (f, g) = (|x| 0.64 * x + 0.25, |y| 0.12 - 0.7 * y);
    let (a, b, c, d, e) = (w.cue(0), w.cue(1), w.cue(2), w.cue(3), w.cue(4));
    let mut second = vec![];
    for j in 0..20 {
        let x = seen(j);
        second.push((vec![w.s(2, x), a, b], w.s(0, f(x))));
        second.push((vec![w.s(8, x), c, d, e], w.s(6, g(x))));
    }
    let changes = witness(&mut m, &second)?;
    let q = w.queries(|x, v| {
        (
            vec![w.s(2, x), w.s(8, v), a, b, c, d, e],
            w.s(4, f(x) * g(v)),
        )
    });
    result["composed"] = json!({"changes":changes,"score":probe(&m,&q,true)?,"structure":structure(m.evolution()),"snapshot_bytes":w.confirm(&m,&q)?});

    let mut same = w.individual()?;
    let untyped = examples(w, false);
    let changed = witness(&mut same, &untyped)?;
    let qs = w.queries(|x, v| (vec![w.s(0, x), w.s(0, v)], w.s(0, x * v)));
    result["same_space"] = json!({"observed":changed,"structure":structure(same.evolution()),"score":probe(&same,&qs,true)?,
        "small":integers(w,&same,1)?,"far":integers(w,&same,10)?,"snapshot_bytes":w.confirm(&same,&qs)?});
    Ok(result)
}

pub fn run(seed: u64) -> Result<Value> {
    let w = World::new(seed);
    Ok(json!({"seed":seed,"serial":serial(&w)?,"order":order(&w)?,
        "join":branch(&w,false)?,"equal_arity":branch(&w,true)?,"product":nonlinear(&w)?}))
}
