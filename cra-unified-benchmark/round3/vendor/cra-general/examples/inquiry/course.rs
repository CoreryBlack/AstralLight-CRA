use super::{arena::*, *};
use cra_general::{
    cognitive_reward::outcomes::{Choice, Experience},
    multimodal::observation::{Addressing, Attempt, Recollection},
};
use sha2::{Digest, Sha256};
use std::collections::BTreeSet;

#[derive(Default)]
struct Course {
    history: Experience,
    buckets: [Vec<Choice>; 2],
    trials: usize,
    passed: usize,
    paid: usize,
    samples: Vec<Value>,
    cumulative: [Vec<f64>; 2],
    priority: Vec<Value>,
    sequence: Vec<u8>,
}
impl Course {
    fn interact(
        &mut self,
        m: &GeneralCraLm,
        bench: &Bench,
        r: &mut SplitMix64,
        stage: &str,
        drive: &mut SplitMix64,
    ) -> R<()> {
        let mut batch = (0..192)
            .map(|_| {
                let s = Scene::lesson(r, stage);
                (s.view(), s.target)
            })
            .collect::<Vec<_>>();
        if matches!(stage, "regret" | "uniform") {
            for (view, _) in &batch {
                self.sequence.extend(view.iter().map(|&x| x as u8));
            }
        }
        self.trials += batch.len();
        for step in 0..2 {
            if batch.is_empty() {
                break;
            }
            let inputs = batch.iter().map(|(v, _)| v.clone()).collect::<Vec<_>>();
            // In the controlled extension, variable-length motor histories
            // cannot move the external scene generator's random stream.
            let sampler = if matches!(stage, "uniform" | "regret") {
                &mut *drive
            } else {
                &mut *r
            };
            let actions = m.choose_events(&inputs, CUE, &ACT, Some(sampler))?;
            let mut pending = vec![];
            for ((v, target), a) in batch.into_iter().zip(actions) {
                let (reward, next) = match bench.apply(a, target) {
                    ResultOf::End(ok) => {
                        self.passed += usize::from(ok);
                        (f64::from(ok), None)
                    }
                    ResultOf::Reading(e) => {
                        self.paid += 1;
                        (-FEE, (step == 0).then(|| append(&v, a, e)))
                    }
                };
                // Later stages use integer units so equal expected returns remain tied.
                self.history.record(
                    &v,
                    a,
                    if stage != "train" {
                        5. * reward
                    } else {
                        reward
                    },
                    next.as_deref(),
                )?;
                if self.samples.len() < 300 {
                    self.samples.push(json!([v, a, reward, next]));
                }
                if let Some(x) = next {
                    pending.push((x, target));
                }
            }
            batch = pending;
        }
        Ok(())
    }
    fn refresh(&mut self) -> R<()> {
        let mut rows = self.history.replay()?;
        let start = rows.last().unwrap().input.len();
        self.buckets[0].clear();
        self.buckets[1].clear();
        for c in rows.drain(..) {
            self.buckets[usize::from(c.input.len() > start)].push(c);
        }
        Ok(())
    }
    // Compare the current greedy choice to measured returns on training
    // histories only. No task labels, costs or cue positions enter this scan.
    fn weigh(&mut self, m: &GeneralCraLm) -> R<()> {
        for (rows, cdf) in self.buckets.iter().zip(&mut self.cumulative) {
            cdf.clear();
            let mut sum = 0.;
            for batch in rows.chunks(128) {
                let views = batch.iter().map(|c| c.input.clone()).collect::<Vec<_>>();
                let actions = m.choose_events(&views, CUE, &ACT, None)?;
                for (c, a) in batch.iter().zip(actions) {
                    sum += c.regret(a).unwrap_or_default();
                    cdf.push(sum);
                }
            }
        }
        self.priority.push(json!([
            self.trials,
            self.cumulative
                .each_ref()
                .map(|x| x.last().copied().unwrap_or_default())
        ]));
        Ok(())
    }
    fn update(&self, t: &mut Trainer, r: &mut SplitMix64, lr: f64) -> R<f64> {
        let depth = pick(r, 2);
        let set = &self.buckets[depth];
        let cdf = &self.cumulative[depth];
        if set.is_empty() {
            return Ok(0.);
        }
        let b = (0..48)
            .map(|j| {
                let total = cdf.last().copied().unwrap_or_default();
                let index = if j < 16 && total > 0. {
                    let target = r.unit() * total;
                    cdf.partition_point(|&x| x <= target).min(set.len() - 1)
                } else {
                    pick(r, set.len())
                };
                &set[index]
            })
            .collect::<Vec<_>>();
        Ok(t.learn_choices(&b, CUE, r, lr)?)
    }
}
fn old_actions(m: &GeneralCraLm, seed: u64) -> R<Vec<Recollection>> {
    use machine::*;
    let w = Machine::new(seed);
    let mut xs = BTreeSet::new();
    for panel in 0..6 {
        for order in 0..6 {
            for lights in 0..8 {
                for noise in 0..2 {
                    let t = Task {
                        panel,
                        order,
                        lights,
                        noise,
                        phrasing: 0,
                    };
                    if Machine::held(t) {
                        continue;
                    }
                    for kind in ["both", "covered", "bare", "peer", "veil"] {
                        xs.insert(observe(t, &w.evidence(t, kind), kind == "bare"));
                    }
                }
            }
        }
    }
    let mut out = vec![];
    for part in xs.into_iter().collect::<Vec<_>>().chunks(128) {
        for (v, a) in part.iter().zip(m.choose_events(part, YES, &ACT, None)?) {
            out.push(Recollection {
                attempt: Attempt {
                    view: v.clone(),
                    action: a,
                },
                outcome: YES,
                distance: 1,
            });
        }
    }
    Ok(out)
}
fn close(t: &mut Trainer, g: &learn::Guard, r: &mut SplitMix64) -> R<Vec<Value>> {
    let mut log = vec![];
    for i in 0..=160 {
        let (a, b, c) = g.mistakes(t.model())?;
        log.push(json!([t.step_count(), a.len(), b.len(), c.len()]));
        if a.len() + b.len() + c.len() == 0 || i == 160 {
            break;
        }
        let pool = Pool::new(&c)?;
        for _ in 0..4 {
            let lr = 0.000015;
            if !c.is_empty() {
                pool.update(t, r, lr)?;
            }
            if !a.is_empty() {
                train::practice(t, &a, r, lr)?;
            }
            if !b.is_empty() {
                t.rehearse_cognition(&b, lr)?;
            }
        }
    }
    Ok(log)
}
pub fn run(stage: &str, src: &Path, out: &Path, seed: u64, n: usize) -> R<()> {
    let base = Trainer::load_checkpoint(inherited(seed))?;
    let mut t = Trainer::load_checkpoint(src.join(format!("grown-{seed}.ckpt")))?;
    let initial = t.step_count();
    assert_eq!(weights(&t), 8478);
    let w = Bench::new(seed);
    let mut g = learn::Guard::new(base.model())?;
    g.keys.extend(learn::pairs(seed, Addressing::Repeated)?);
    let mut review = learner::Review::measure(t.model(), &g.old)?.0;
    let prev = train::recent(seed)?;
    let recent = Pool::new(&prev)?;
    let old = old_actions(base.model(), seed)?;
    let (offset, rate, period, scale) = match stage {
        "train" => (0, 0.00039, 1, 1),
        "refine" => (0x100000, 0.00026, 3, 1),
        "expand" => (0x200000, 0.000235, 2, 3),
        "retain" => (0x300000, 0.00015, 5, 3),
        "regret" | "uniform" => (0x400000, 0.000137, 2, 3),
        _ => return Err("unknown stage".into()),
    };
    let mut r = SplitMix64::new(0x7181_0000 + offset + seed);
    let mut env = SplitMix64::new(0x7182_0000 + offset + seed);
    let mut drive = SplitMix64::new(0x7183_0000 + offset + seed);
    let mut course = Course::default();
    let rel = if stage == "train" {
        None
    } else {
        Some(archived(base.model(), &g.old)?)
    };
    let mut log = vec![];
    let mut loss = 0.;
    let mut bad = vec![];
    let mut missing = vec![];
    for i in 0..n {
        if i % 24 == 0 {
            for _ in 0..scale * if i == 0 { 24 } else { 1 } {
                course.interact(t.model(), &w, &mut env, stage, &mut drive)?;
            }
            course.refresh()?;
            if matches!(stage, "regret" | "uniform") {
                course.weigh(t.model())?;
                if stage == "uniform" {
                    course.cumulative.iter_mut().for_each(Vec::clear);
                }
            }
        }
        let lr = rate * (1. - 0.94 * (i as f64 / n as f64).powi(2));
        let conserve = matches!(stage, "retain" | "regret" | "uniform");
        if i % period == 0 {
            loss += course.update(&mut t, &mut r, lr)?;
        }
        if let Some(a) = rel.as_ref() {
            match i % 8 {
                1 | 5 => {
                    train::practice(&mut t, &g.cells, &mut r, lr)?;
                }
                2 | 6 => {
                    review.update(&mut t, &mut r, lr, i % 8 == 6)?;
                }
                3 => {
                    a.update(&mut t, &mut r, lr)?;
                }
                _ => (),
            }
        }
        match i % 12 {
            0 | 4 => {
                let cells = if i % 24 == 0 && !bad.is_empty() {
                    &bad
                } else {
                    &g.cells
                };
                train::practice(&mut t, cells, &mut r, lr)?;
            }
            1 | 5 | 9 => {
                let batch = (0..48)
                    .map(|j| {
                        let pool = if j < 6 && !missing.is_empty() {
                            &missing
                        } else {
                            &g.keys
                        };
                        pool[pick(&mut r, pool.len())]
                    })
                    .collect::<Vec<_>>();
                t.rehearse_cognition(&batch, lr)?;
            }
            2 | 6 | 10 => {
                review.update(&mut t, &mut r, lr, i % 12 == 2)?;
            }
            3 => {
                recent.update(&mut t, &mut r, lr)?;
            }
            _ => {
                let b = (0..40)
                    .map(|_| &old[pick(&mut r, old.len())])
                    .collect::<Vec<_>>();
                t.rehearse_attempts(&b, lr)?;
            }
        }
        if conserve || i % 4 == 3 {
            let key = 0xc362_0000 + offset + i as u64;
            if conserve && i % 4 != 3 {
                shorter(&mut t, key, lr)?;
            } else {
                practice::memory(&mut t, key, lr)?;
            }
        }
        if (i + 1) % 400 == 0 || i + 1 == n {
            let (a, b, c) = g.mistakes(t.model())?;
            log.push(json!([
                i + 1,
                t.step_count(),
                course.trials,
                course.passed,
                course.paid,
                loss,
                a.len(),
                b.len(),
                c.len(),
                course.buckets.each_ref().map(Vec::len)
            ]));
            eprintln!("{stage} {seed} {}", log.last().unwrap());
            (bad, missing) = (a, b);
            loss = 0.;
            review = learner::Review::measure(t.model(), &g.old)?.0;
        }
    }
    g.old.extend(prev);
    let last = close(&mut t, &g, &mut r)?;
    eprintln!("closed {seed} {:?}", last.last());
    assert_eq!(weights(&t), 8478);
    if !course.priority.is_empty() {
        save(
            &out.join(format!("priority-{seed}.json")),
            &json!({"visible_history":format!("{:x}",Sha256::digest(&course.sequence)),"trace":course.priority}),
        )?;
    }
    t.save_checkpoint(out.join(format!("grown-{seed}.ckpt")))?;
    save(
        &out.join(format!("learn-{seed}.json")),
        &json!({"seed":seed,"parameters":weights(&t),"stage":stage,"initial":initial,"steps":t.step_count(),"log":log,"close":last,"samples":course.samples}),
    )
}

// Same training distribution as the inherited short-delay task.
fn shorter(t: &mut Trainer, key: u64, lr: f64) -> R<()> {
    let (w, mut b, y) = earlier::train(key, 40, true)?;
    for col in 0..y.len() {
        let at = (0..3)
            .map(|j| 2 * j)
            .find(|&j| b.steps[j][col] == 10)
            .ok_or("missing third role")?;
        for j in at..4 {
            b.steps[j][col] = b.steps[j + 2][col];
        }
    }
    b.steps.drain(4..6);
    t.train_events(&w.support, &b, &y, WorkingMode::Learned, lr)?;
    Ok(())
}

fn archived(m: &GeneralCraLm, old: &[Example]) -> R<association::Trajectories> {
    let history = experience::Experience::collect(m, old)?;
    let mut supported = std::collections::BTreeSet::new();
    for x in read("lesson-a")?.iter().chain(&read("lesson-b")?) {
        let src = experience::Record::parse(&format!("{}{}", x.prompt, x.answer))?;
        for (p, _) in association::decode(m, &src)? {
            let (yes, no) = history.check(&src, &p);
            if yes >= 2 && no == 0 {
                supported.insert((src.prefix(), p));
            }
        }
        for (q, p) in &history.pairs {
            if *q == src.prefix() {
                let (yes, no) = history.check(&src, p);
                if yes >= 2 && no == 0 {
                    supported.insert((q.clone(), p.clone()));
                }
            }
        }
    }
    association::Trajectories::new(&supported.into_iter().collect::<Vec<_>>())
}
