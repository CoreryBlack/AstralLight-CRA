//! Native four-slot arithmetic. Scoring and teaching are outside the inference API.
use super::*;
#[path = "shared/report.rs"]
mod report;
#[path = "shared/residual.rs"]
mod residual;
use cra_general::{Result as CraResult, Tensor, lm::LmForward};
const NODE: &str = "core.pooled";
const WIDTH: usize = 32;
const SCALE: f64 = 10.0;
const EPOCHS: u64 = 60;
const LR: f64 = 0.0004;

#[derive(Clone, Copy, Debug)]
struct Task {
    a: i64,
    op: usize,
    b: i64,
}
impl From<&Item> for Task {
    fn from(x: &Item) -> Self {
        Self {
            a: x.a,
            op: x.op,
            b: x.b,
        }
    }
}
#[derive(Clone, Copy)]
enum Role {
    Start,
    Units(i64),
    Check(i64),
}

// The first five positions are identical for answering and checking. No
// cross-products, sums, differences, gold digits or operator-specific scales.
fn inputs(rows: &[(Task, Role)]) -> CraResult<(TokenBatch, Tensor)> {
    let n = rows.len();
    let len = if matches!(rows[0].1, Role::Start) {
        5
    } else {
        6
    };
    let mut ids = Vec::with_capacity(n * len);
    let mut data = vec![0.; n * len * V];
    for (i, &(q, role)) in rows.iter().enumerate() {
        let mut p = prompt(q.a, q.op, q.b);
        match role {
            Role::Start => (),
            Role::Units(t) => p.push(t),
            Role::Check(_) => p.push(NO),
        }
        assert_eq!(p.len(), len);
        let offset = i * len * V;
        for (j, &id) in p.iter().enumerate() {
            data[offset + j * V + id as usize] = 1.;
        }
        data[offset + 4 * V] += q.a as f64 / SCALE;
        data[offset + 4 * V + 1] += q.b as f64 / SCALE;
        if let Role::Check(z) = role {
            data[offset + 5 * V + 2] += z as f64 / SCALE;
            data[offset + 5 * V + YES as usize] += 1.;
        }
        ids.extend(p);
    }
    Ok((
        TokenBatch::from_i64(vec![n, len], ids, None)?,
        Tensor::from_vec(vec![n, len, V], data)?,
    ))
}
fn forward(m: &GeneralCraLm, rows: &[(Task, Role)]) -> CraResult<LmForward> {
    let (ids, features) = inputs(rows)?;
    m.forward_continuous_low_memory(&ids, &features)
}
// All our rows are unpadded and causal. Position zero has no source and
// is absent in the compact pool. The logits still include that position.
fn pool_at(at: usize) -> usize {
    assert_ne!(at % 6, 0);
    (at - at / 6 - 1) * WIDTH
}
fn pooled(f: &LmForward) -> CraResult<&Tensor> {
    let p = f
        .value(NODE)
        .ok_or_else(|| cra_general::Error::Value("missing active slot pool".into()))?;
    let shape = f.logits().shape();
    if p.shape() != [shape[0] * (shape[1] - 1), WIDTH] || !p.is_finite() || !f.logits().is_finite()
    {
        return Err(cra_general::Error::Value(format!(
            "expected dense finite pool, got {:?}",
            p.shape()
        )));
    }
    Ok(p)
}
fn generate(m: &GeneralCraLm, qs: &[Task]) -> CraResult<Vec<[i64; 2]>> {
    let mut ys = vec![[0; 2]; qs.len()];
    for d in 0..2 {
        let rows: Vec<_> = qs
            .iter()
            .zip(&ys)
            .map(|(&q, y)| {
                (
                    q,
                    if d == 0 {
                        Role::Start
                    } else {
                        Role::Units(y[0])
                    },
                )
            })
            .collect();
        let f = forward(m, &rows)?;
        for (y, logits) in ys
            .iter_mut()
            .zip(f.logits().data().chunks_exact((5 + d) * V))
        {
            let last = &logits[(4 + d) * V..];
            if !last.iter().all(|v| v.is_finite()) {
                return Err(cra_general::Error::NonFinite("decode".into()));
            }
            y[d] = (0..V).max_by(|&i, &j| last[i].total_cmp(&last[j])).unwrap() as i64;
        }
    }
    Ok(ys)
}

#[derive(Serialize, Debug, Clone, Copy)]
struct Review {
    start: i64,
    margin: f64,
    delta: f64,
    proposal: Option<i64>,
}
fn review(m: &GeneralCraLm, q: Task, z: i64) -> Fallible<Review> {
    let f = forward(m, &[(q, Role::Check(z))])?;
    let scores = &f.logits().data()[5 * V..];
    let delta = pooled(&f)?.data()[pool_at(5)] * SCALE;
    let next = (z as f64 + delta).round();
    Ok(Review {
        start: z,
        margin: scores[YES as usize] - scores[NO as usize],
        delta,
        proposal: (0.0..=99.).contains(&next).then_some(next as i64),
    })
}
#[derive(Serialize)]
struct Attempt {
    tokens: [i64; 2],
    first: Option<i64>,
    check: Review,
    rejected: bool,
    last: Option<i64>,
}
fn solve(m: &GeneralCraLm, q: Task) -> Fallible<Attempt> {
    let tokens = generate(m, &[q])?[0];
    let first = number(tokens);
    let check = review(m, q, first.unwrap_or(0))?;
    let rejected = first.is_none() || check.margin < 0.;
    let last = if rejected { check.proposal } else { first };
    Ok(Attempt {
        tokens,
        first,
        check,
        rejected,
        last,
    })
}

#[derive(Serialize, Clone, Debug)]
struct Experience {
    first: [i64; 2],
    truth: i64,
    negative: i64,
    hint: Option<i64>,
}
fn collect(
    t: &Trainer,
    batch: &[Item],
    ups: &[bool],
    teacher: Option<&field::Field>,
) -> Fallible<Vec<Experience>> {
    let qs: Vec<_> = batch.iter().map(Task::from).collect();
    let first = generate(t.model(), &qs)?;
    Ok(batch
        .iter()
        .zip(first)
        .zip(ups)
        .map(|((x, y), &up)| {
            let own = number(y);
            let negative = own
                .filter(|&n| n != x.answer)
                .unwrap_or_else(|| near(x.answer, up));
            let hint = teacher.and_then(|f| f.infer(x.a, x.op, x.b, own.unwrap_or(0)));
            Experience {
                first: y,
                truth: x.answer,
                negative,
                hint,
            }
        })
        .collect())
}
fn examples(batch: &[Item], obs: &[Experience]) -> CraResult<(TokenBatch, Tensor)> {
    let mut v = vec![];
    for (x, e) in batch.iter().zip(obs) {
        let q = Task::from(x);
        v.extend([
            (q, Role::Units(e.truth / 10)),
            (q, Role::Check(e.truth)),
            (q, Role::Check(e.negative)),
        ]);
    }
    inputs(&v)
}
fn guidance(epoch: u64) -> f64 {
    (41.0 - epoch as f64).clamp(0., 21.) / 21.
}
#[derive(Clone, Copy)]
enum Signal {
    Normal,
    Direct,
    Both,
}
fn seeds(
    f: &LmForward,
    obs: &[Experience],
    alpha: f64,
    signal: Signal,
) -> CraResult<(Tensor, Tensor)> {
    let p = pooled(f)?;
    let mut log = vec![0.; f.logits().numel()];
    let mut rel = vec![0.; p.numel()];
    let direct = !matches!(signal, Signal::Normal);
    let normal = !matches!(signal, Signal::Direct);
    let scale = 1. / obs.len() as f64;
    let all = vocab();
    for (i, e) in obs.iter().enumerate() {
        let truth = digits(e.truth);
        let err = (0..2).find(|&d| e.first[d] != truth[d]);
        // Only the relation target can use a temporary hint. The label for a
        // real action and both the next-token labels always use the demo.
        let y = e.truth as f64;
        let target = y + alpha * (e.hint.unwrap_or(e.truth) as f64 - y);
        let pos = i * 18;
        for (k, at) in [pos + 4, pos + 5, pos + 11, pos + 17]
            .into_iter()
            .enumerate()
        {
            let scores = &f.logits().data()[at * V..(at + 1) * V];
            let slot = &mut log[at * V..(at + 1) * V];
            let (ids, label, weight): (&[i64], i64, f64) = match k {
                0 | 1 => (&all, truth[k], 1.),
                2 => (&[NO, YES], YES, 0.5),
                _ => (&[NO, YES], NO, 0.5),
            };
            if normal {
                for (&id, prob) in ids.iter().zip(masked_probabilities(scores, ids, 1.)?) {
                    slot[id as usize] = scale * weight * (prob - f64::from(id == label));
                }
            }
            // d[-log(1-p_wrong)]/dlogit, evaluated stably. At the first
            // mistake the teacher prefix and the actual prefix still agree.
            if direct && err == Some(k) {
                let bad = e.first[k];
                let others: Vec<_> = all.iter().copied().filter(|&j| j != bad).collect();
                let g = 0.5 * scale * masked_probabilities(scores, &all, 1.)?[bad as usize];
                slot[bad as usize] += g;
                for (&j, prob) in others
                    .iter()
                    .zip(masked_probabilities(scores, &others, 1.)?)
                {
                    slot[j as usize] -= g * prob;
                }
            }
            if (k < 2 && direct) || (k >= 2 && normal) {
                let start = match k {
                    2 => e.truth,
                    3 => e.negative,
                    _ => 0,
                };
                // Huber loss, same coordinate on both sides of the LM.
                let diff = p.data()[pool_at(at)] - (target - start as f64) / SCALE;
                rel[pool_at(at)] = scale * 2. * diff.clamp(-1., 1.);
            }
        }
    }
    Ok((
        Tensor::from_vec(f.logits().shape().to_vec(), log)?,
        Tensor::from_vec(p.shape().to_vec(), rel)?,
    ))
}
fn update(
    t: &mut Trainer,
    batch: &[Item],
    obs: &[Experience],
    alpha: f64,
    signal: Signal,
) -> Fallible<f64> {
    let (ids, feat) = examples(batch, obs)?;
    let stats =
        t.train_continuous_with_auxiliary(&ids, &feat, LR, NODE, |f| seeds(f, obs, alpha, signal))?;
    Ok(stats.grad_norm)
}

fn train(src: &str, guide: &str, dir: &Path, seed: u64) -> Fallible<()> {
    let mut guided = load(src)?;
    let mut indirect = load(src)?;
    let mut solo = load(src)?;
    if guided.step_count() != 2250 {
        return Err("expected V2 joint, step 2250".into());
    }
    let mut teacher = Some(field::Field::load_checked(guide, &guided)?);
    let mut ds = subset("train");
    let mut order = SplitMix64::new(734);
    let mut r = SplitMix64::new(seed + 1357);
    fs::create_dir(dir)?;
    let mut history = BufWriter::new(fs::File::create_new(dir.join("actions.jsonl"))?);
    println!(
        "{}",
        json!({"parent":fingerprint(&guided),"seed":seed,"lr":LR,"epochs":EPOCHS})
    );
    for epoch in 1..=EPOCHS {
        let alpha = guidance(epoch);
        if alpha == 0. {
            teacher = None;
        }
        shuffle(&mut ds, &mut order);
        let mut hits = [0; 2];
        let mut calls = 0;
        let mut matches = 0;
        let mut norms = [0.0_f64; 3];
        for batch in ds.chunks(BATCH) {
            let ups: Vec<_> = batch.iter().map(|_| r.unit() < 0.5).collect();
            let g = collect(&guided, batch, &ups, teacher.as_ref())?;
            let s = collect(&solo, batch, &ups, None)?;
            for ((x, one), two) in batch.iter().zip(&g).zip(&s) {
                hits[0] += usize::from(number(one.first) == Some(x.answer));
                hits[1] += usize::from(number(two.first) == Some(x.answer));
                calls += usize::from(teacher.is_some());
                matches += usize::from(one.hint == Some(x.answer));
                writeln!(
                    history,
                    "{}",
                    json!([guided.step_count(), x.op, x.a, x.b, one, two])
                )?;
            }
            let grads = [
                update(&mut guided, batch, &g, alpha, Signal::Both)?,
                update(&mut indirect, batch, &g, alpha, Signal::Normal)?,
                update(&mut solo, batch, &s, 0., Signal::Both)?,
            ];
            for (a, b) in norms.iter_mut().zip(grads) {
                *a = a.max(b);
            }
        }
        println!(
            "{}",
            json!({"epoch":epoch,"step":guided.step_count(),"teacher_weight":alpha,"calls":calls,"exact_hints":matches,"correct_before_update_guided_solo":hits,"max_grad":norms,"guided":fingerprint(&guided),"indirect":fingerprint(&indirect),"solo":fingerprint(&solo)})
        );
        history.flush()?;
        if epoch == 20 || epoch == 40 {
            save(&guided, &dir.join(format!("guided-{epoch}.ckpt")))?;
        }
    }
    for (name, t) in [
        ("guided", &guided),
        ("indirect", &indirect),
        ("solo", &solo),
    ] {
        save(t, &dir.join(format!("{name}.ckpt")))?;
    }
    Ok(())
}
pub(super) fn run(args: &[String]) -> Fallible<()> {
    match args {
        [cmd, rest @ ..] if cmd == "residual" => residual::run(rest),
        [cmd, dir] if cmd == "report" => report::summarize(Path::new(dir)),
        [cmd, src, guide, dir, seed] if cmd == "train" => {
            train(src, guide, Path::new(dir), seed.parse()?)
        }
        [cmd, src, part] if cmd == "eval" => evaluate(&load(src)?, part),
        [cmd, src] if cmd == "credit" => credit(&load(src)?),
        [cmd, src, a, op, b] if cmd == "ask" => {
            let q = parse_task(a, op, b)?;
            println!("{}", serde_json::to_string(&solve(load(src)?.model(), q)?)?);
            Ok(())
        }
        _ => Err(concat!(
            "shared train V2 TEACHER DIR SEED | eval CKPT PART | credit CKPT | ",
            "ask CKPT A OP B | residual ... | report DIR"
        )
        .into()),
    }
}
fn parse_task(a: &str, op: &str, b: &str) -> Fallible<Task> {
    let op = OPS.iter().position(|s| *s == op).ok_or("use + - × ÷")?;
    let q = Task {
        a: a.parse()?,
        op,
        b: b.parse()?,
    };
    if !(0..=99).contains(&q.a) || !(0..=99).contains(&q.b) || (op == 3 && q.b == 0) {
        return Err("need two unsigned digits and nonzero divisor".into());
    }
    Ok(q)
}

fn split(part: &str) -> Fallible<Vec<Item>> {
    if part != "sealed" {
        return rows(part);
    }
    let mut out = vec![];
    for (a, b) in (6..=9).map(|b| (10, b)).chain((34..=49).map(|a| (a, 2))) {
        for (op, z) in [(0, a + b), (2, a * b)] {
            let group = ((op / 2) as u8, b, a);
            out.push(Item {
                a,
                b,
                op,
                group,
                part: "sealed",
                answer: z,
            });
            out.push(Item {
                a: z,
                b,
                op: op + 1,
                group,
                part: "sealed",
                answer: a,
            });
        }
    }
    Ok(out)
}
fn disconnect(m: &GeneralCraLm, channel: usize) -> GeneralCraLm {
    // The output projection is [output, input]. Remove only the link
    // from one pooled coordinate to the native logits, not the pool.
    let mut cut = m.clone();
    let w = cut.weights_mut().tensor_mut("core.output.weight").unwrap();
    assert_eq!(w.shape(), [WIDTH, WIDTH]);
    for row in w.data_mut().chunks_exact_mut(WIDTH) {
        row[channel] = 0.;
    }
    cut
}

fn credit(t: &Trainer) -> Fallible<()> {
    let m = t.model();
    let mut records = vec![];
    for x in subset("train") {
        let task = Task::from(&x);
        let e = collect(t, std::slice::from_ref(&x), &[false], None)?;
        let truth = digits(x.answer);
        let Some(d) = (0..2).find(|&d| e[0].first[d] != truth[d]) else {
            continue;
        };
        let row = [(task, Role::Units(truth[0]))];
        let pos = 4 + d;
        let mut audit = vec![];
        for source in ["digit", "suppression", "numeric"] {
            let f = forward(m, &row)?;
            let (b, features) = examples(std::slice::from_ref(&x), &e)?;
            let reference = m.forward_continuous_low_memory(&b, &features)?;
            let mode = if source == "digit" {
                Signal::Normal
            } else {
                Signal::Direct
            };
            let (log, pool) = seeds(&reference, &e, 0., mode)?;
            let mut l = vec![0.; 6 * V];
            let mut r = vec![0.; 5 * WIDTH];
            if source == "numeric" {
                r[pool_at(pos)] = pool.data()[pool_at(pos)];
            } else {
                l[pos * V..(pos + 1) * V].copy_from_slice(&log.data()[pos * V..(pos + 1) * V]);
            }
            let g = f.backward_with_named_cotangents(
                &Tensor::from_vec(vec![1, 6, V], l)?,
                &[(NODE, &Tensor::from_vec(vec![5, WIDTH], r)?)],
            )?;
            let read = g.node("core.read").ok_or("missing read gradient")?;
            assert_eq!(read.len(), 6 * 4 * WIDTH);
            let norm = |v: &[f64]| v.iter().map(|a| a * a).sum::<f64>().sqrt();
            let by_slot: Vec<_> = read[pos * 4 * WIDTH..(pos + 1) * 4 * WIDTH]
                .chunks_exact(WIDTH)
                .map(norm)
                .collect();
            let slot_ids = norm(g.param("core.slot_ids").ok_or("missing slot parameters")?);
            audit.push(json!({"source":source,"read_l2":by_slot,"pooled0":g.node(NODE).unwrap()[pool_at(pos)],"slot_ids_l2":slot_ids}));
        }
        records.push(json!({"item":x,"first":e[0].first,"digit":d,"gradients":audit}));
    }
    println!(
        "{}",
        json!({"checkpoint":fingerprint(t),"train_mistakes":records})
    );
    Ok(())
}

#[derive(Serialize, Default, Debug)]
struct Counts {
    n: usize,
    invalid: usize,
    first: usize,
    rejected_wrong: usize,
    rejected_right: usize,
    fixed: usize,
    harmed: usize,
    last: usize,
    accepted_gold: usize,
    rejected_foil: usize,
    both: usize,
    always: usize,
    zero: usize,
    swapped: usize,
    swapped_different: usize,
    cut0_changed: usize,
    cut0_hits: usize,
    cut1_changed: usize,
    cut1_hits: usize,
    margin_changed: usize,
    cut0_gate_changed: usize,
}
fn evaluate(t: &Trainer, part: &str) -> Fallible<()> {
    let fp = fingerprint(t);
    let m = t.model();
    let items = split(part)?;
    let cut = disconnect(m, 0);
    let placebo = disconnect(m, 1);
    // All live decisions have completed before interventions or gold probes.
    let all = items
        .iter()
        .map(|x| solve(m, Task::from(x)))
        .collect::<Fallible<Vec<_>>>()?;
    let mut records = vec![];
    let mut counts: [Counts; 5] = Default::default();
    for (j, (x, a)) in items.iter().zip(&all).enumerate() {
        let q = Task::from(x);
        let z = Some(x.answer);
        let donor = (1..items.len())
            .map(|i| (j + i) % items.len())
            .find(|&k| items[k].op == x.op && all[k].first != a.first && all[k].first.is_some());
        let swapped = review(m, q, donor.and_then(|k| all[k].first).unwrap_or(0))?;
        let zero = review(m, q, 0)?;
        let c0 = generate(&cut, &[q])?[0];
        let c1 = generate(&placebo, &[q])?[0];
        let cut_check = review(&cut, q, a.check.start)?;
        let gold = review(m, q, x.answer)?;
        let foil = review(m, q, near(x.answer, j % 2 == 0))?;
        for k in [x.op, 4] {
            let b = &mut counts[k];
            b.n += 1;
            b.invalid += usize::from(a.first.is_none());
            b.first += usize::from(a.first == z);
            b.rejected_wrong += usize::from(a.first != z && a.rejected);
            b.rejected_right += usize::from(a.first == z && a.rejected);
            b.last += usize::from(a.last == z);
            b.fixed += usize::from(a.first != z && a.last == z);
            b.harmed += usize::from(a.first == z && a.last != z);
            b.accepted_gold += usize::from(gold.margin >= 0.);
            b.rejected_foil += usize::from(foil.margin < 0.);
            b.both += usize::from(gold.margin >= 0. && foil.margin < 0.);
            b.always += usize::from(a.check.proposal == z);
            b.zero += usize::from(zero.proposal == z);
            b.swapped += usize::from(swapped.proposal == z);
            b.swapped_different += usize::from(donor.is_some());
            b.cut0_changed += usize::from(a.tokens != c0);
            b.cut0_hits += usize::from(number(c0) == z);
            b.cut1_changed += usize::from(a.tokens != c1);
            b.cut1_hits += usize::from(number(c1) == z);
            b.margin_changed += usize::from((a.check.margin - cut_check.margin).abs() > 1e-10);
            b.cut0_gate_changed += usize::from((a.check.margin < 0.) != (cut_check.margin < 0.));
        }
        records.push(json!({"item":x,"attempt":a,"zero":zero,"donor":donor,"swapped":swapped,"cut0":c0,"cut1":c1,"cut_check":cut_check,"gold":gold,"foil":foil}));
    }
    assert_eq!(fp, fingerprint(t));
    println!(
        "{}",
        json!({"checkpoint":fp,"step":t.step_count(),"part":part,"order":["+","-","×","÷","all"],"counts":counts,"records":records})
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::{BTreeMap, BTreeSet};
    fn trainer() -> Fallible<Trainer> {
        let cfg = LmConfig::new(V, 32, 4, 4, 7)?;
        Ok(Trainer::new(
            GeneralCraLm::new(cfg, init_lm(&cfg, 17))?,
            TrainConfig {
                lr: LR,
                beta1: 0.9,
                beta2: 0.999,
                epsilon: 1e-8,
                weight_decay: 0.01,
                max_grad_norm: 1.,
            },
        )?)
    }
    #[test]
    fn no_new_family_crosses_old_boundaries() -> Fallible<()> {
        let mut fam = BTreeMap::new();
        let mut seen = BTreeSet::new();
        for name in ["train", "dev", "test", "transfer", "fresh", "far", "sealed"] {
            let items = split(name)?;
            if name == "sealed" {
                assert_eq!(items.len(), 80);
            }
            for x in items {
                assert!(seen.insert((x.op, x.a, x.b)));
                let n = if x.op % 2 == 0 { x.a } else { x.answer };
                let key = ((x.op / 2) as u8, x.b.min(n), x.b.max(n));
                assert_eq!(key, x.group);
                assert_eq!(*fam.entry(key).or_insert(name), name);
                assert!(x.answer <= 99 && x.a <= 99);
                assert!(match x.op {
                    0 => x.a + x.b == x.answer,
                    1 => x.a - x.b == x.answer,
                    2 => x.a * x.b == x.answer,
                    3 => x.b * x.answer == x.a,
                    _ => false,
                });
            }
        }
        Ok(())
    }
    #[test]
    fn dense_logits_and_compact_pool_have_matching_prefixes() -> Fallible<()> {
        let t = trainer()?;
        let q = parse_task("7", "+", "2")?;
        let a = forward(t.model(), &[(q, Role::Start)])?;
        let b = forward(
            t.model(),
            &[
                (q, Role::Units(0)),
                (q, Role::Units(7)),
                (q, Role::Check(99)),
            ],
        )?;
        for i in 0..3 {
            let offset = pool_at(6 * i + 4);
            assert_eq!(
                &pooled(&a)?.data()[3 * WIDTH..],
                &pooled(&b)?.data()[offset..offset + WIDTH]
            );
            assert_eq!(
                &a.logits().data()[4 * V..],
                &b.logits().data()[(6 * i + 4) * V..(6 * i + 5) * V]
            );
        }
        assert_eq!(pool_at(17), 14 * WIDTH);
        Ok(())
    }
    #[test]
    fn direct_seed_suppresses_only_first_error_and_reaches_native_reads() -> Fallible<()> {
        let t = trainer()?;
        let batch = &subset("train")[..1];
        let e = [Experience {
            first: [1, 9],
            truth: 0,
            negative: 19,
            hint: Some(99),
        }];
        let (b, x) = examples(batch, &e)?;
        let f = t.model().forward_continuous_low_memory(&b, &x)?;
        let (log, pool) = seeds(&f, &e, 0., Signal::Direct)?;
        assert!(log.data()[4 * V + 1] > 0.);
        assert!(log.data()[5 * V..].iter().all(|&x| x == 0.));
        assert!(pool.data()[5 * WIDTH..].iter().all(|&x| x == 0.));
        let mut no_hint = e.clone();
        no_hint[0].hint = None;
        assert_eq!(
            seeds(&f, &no_hint, 0., Signal::Direct)?.1.data(),
            pool.data()
        );
        let grads = f.backward_with_named_cotangents(&log, &[(NODE, &pool)])?;
        assert!(
            grads.node("core.read").unwrap()[4 * 4 * WIDTH..5 * 4 * WIDTH]
                .iter()
                .any(|&x| x != 0.)
        );
        assert!(
            grads
                .param("core.slot_ids")
                .unwrap()
                .iter()
                .any(|&x| x != 0.)
        );
        assert_eq!(guidance(20), 1.);
        assert!(guidance(21) < 1. && guidance(40) > 0.);
        assert_eq!(guidance(41), 0.);
        assert_eq!(guidance(EPOCHS), 0.);
        Ok(())
    }
    #[test]
    fn rejected_seed_leaves_trainer_unchanged() -> Fallible<()> {
        let mut t = trainer()?;
        let fp = fingerprint(&t);
        let (ids, feat) = inputs(&[(parse_task("5", "×", "5")?, Role::Start)])?;
        let result = t.train_continuous_with_auxiliary(&ids, &feat, LR, NODE, |f| {
            Ok((
                Tensor::from_vec(f.logits().shape().to_vec(), vec![0.; 5 * V])?,
                Tensor::from_vec(vec![4, WIDTH], vec![f64::NAN; 4 * WIDTH])?,
            ))
        });
        assert!(result.is_err());
        assert_eq!(fp, fingerprint(&t));
        assert_eq!(t.step_count(), 0);
        Ok(())
    }
}
