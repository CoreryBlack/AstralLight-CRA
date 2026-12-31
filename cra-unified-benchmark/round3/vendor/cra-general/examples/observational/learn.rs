use super::{machine::*, *};
use cra_general::{
    cognition::neural::{self, Decision},
    multimodal::observation::{Attempt, Methods, Recollection, remember, sample},
};
use std::collections::VecDeque;
#[derive(Default)]
struct History {
    methods: Option<Methods>,
    hit: VecDeque<Recollection>,
    miss: VecDeque<Recollection>,
}
impl History {
    fn add(&mut self, path: Vec<Attempt>, ok: bool) {
        let dest = if ok { &mut self.hit } else { &mut self.miss };
        for row in remember(path, if ok { YES } else { NO }) {
            if ok && let Some(m) = self.methods.as_mut() {
                m.confirm(row.clone());
            }
            if dest.len() >= 24000 {
                dest.pop_front();
            }
            dest.push_back(row);
        }
    }
    fn step(&self, t: &mut Trainer, r: &mut SplitMix64, lr: f64) -> R<()> {
        let mut batch = vec![];
        for _ in 0..40 {
            if let Some(m) = self.methods.as_ref()
                && let Some(row) = m.draw(r)
            {
                batch.push(row);
                continue;
            }
            let src = if self.hit.is_empty() || (!self.miss.is_empty() && pick(r, 8) == 0) {
                &self.miss
            } else {
                &self.hit
            };
            // Discount long successful suffixes. No indication of which action was causal.
            let mut row = &src[pick(r, src.len())];
            for _ in 0..12 {
                if row.outcome == NO || r.unit() < 0.6f64.powi(row.distance as i32 - 1) {
                    break;
                }
                row = &src[pick(r, src.len())];
            }
            batch.push(row);
        }
        t.rehearse_attempts(&batch, lr)?;
        Ok(())
    }
}
#[derive(Default)]
struct Count {
    trials: usize,
    hits: usize,
    moves: usize,
}
fn interact(
    m: &GeneralCraLm,
    w: &Machine,
    r: &mut SplitMix64,
    h: &mut History,
    count: &mut Count,
) -> R<()> {
    let mut tasks = (0..48)
        .map(|_| {
            let t = Machine::draw(r);
            let kind = if h.methods.is_some() {
                [
                    "bare", "bare", "peer", "covered", "veil", "both", "bare", "words",
                ][pick(r, 8)]
            } else {
                VIEWS[pick(r, VIEWS.len())]
            };
            let shown = kind == "bare" || (h.methods.is_none() && pick(r, 3) == 0);
            (t, w.evidence(t, kind), shown, vec![])
        })
        .collect::<Vec<_>>();
    for step in 0..4 {
        let views = tasks
            .iter()
            .map(|(t, e, visible, _)| observe(*t, e, *visible))
            .collect::<Vec<_>>();
        let xs = views
            .iter()
            .map(|v| (v.as_slice(), YES))
            .collect::<Vec<_>>();
        let logits = m.motor_logits(&xs, &ACT)?;
        let mut pending = vec![];
        for (((mut t, e, visible, mut path), z), view) in tasks.into_iter().zip(logits).zip(views) {
            let action = ACT[sample(&z, r)?];
            path.push(Attempt { action, view });
            let done = w.attempt(&mut t, action);
            if done || step == 3 {
                count.trials += 1;
                count.hits += done as usize;
                count.moves += path.len();
                h.add(path, done);
            } else {
                pending.push((t, e, visible, path));
            }
        }
        if pending.is_empty() {
            break;
        }
        tasks = pending;
    }
    Ok(())
}

pub struct Guard {
    pub cells: Vec<edit::Sample>,
    pub keys: Vec<Decision>,
    pub old: Vec<Example>,
}
impl Guard {
    pub fn new(m: &GeneralCraLm) -> R<Self> {
        let cells = practice::anchors(m)?;
        let catalog = m.recall_catalog(live::Bridge::load(m)?.marks.len())?;
        let mut keys = neural::consolidate(&catalog)?;
        let mut cues = vec![];
        for &x in runtime::MARKS {
            for i in 0..3 {
                cues.push(live::binding(x, i));
            }
            for &y in runtime::MARKS {
                for mode in 21..=24 {
                    for i in 0..3 {
                        cues.push(neural::dependency(
                            mode,
                            live::tag(x),
                            live::tag(y),
                            i.cmp(&1),
                        ));
                    }
                }
            }
        }
        let ys = m.cognitive_tokens(&cues)?;
        keys.extend(
            cues.into_iter()
                .zip(ys)
                .map(|(cue, token)| Decision { cue, token }),
        );
        Ok(Self {
            cells,
            keys,
            old: read("history")?,
        })
    }
    pub fn mistakes(
        &self,
        m: &GeneralCraLm,
    ) -> R<(Vec<edit::Sample>, Vec<Decision>, Vec<Example>)> {
        let x = self.cells.iter().map(|x| x.0.clone()).collect::<Vec<_>>();
        let y = runtime::next(m, &x)?;
        let a = self
            .cells
            .iter()
            .zip(y)
            .filter(|(x, y)| x.1 != *y)
            .map(|(x, _)| x.clone())
            .collect();
        let y = m.cognitive_tokens(&self.keys.iter().map(|d| d.cue).collect::<Vec<_>>())?;
        let b = self
            .keys
            .iter()
            .zip(y)
            .filter(|(x, y)| x.token != *y)
            .map(|(x, _)| *x)
            .collect();
        let y = generate(
            m,
            &self
                .old
                .iter()
                .map(|q| q.prompt.as_str())
                .collect::<Vec<_>>(),
            WorkingMode::Learned,
        )?;
        let c = self
            .old
            .iter()
            .zip(y)
            .filter(|(x, y)| x.answer != *y)
            .map(|(x, _)| x.clone())
            .collect();
        Ok((a, b, c))
    }
}
pub fn run(out: &Path, seed: u64, n: usize) -> R<()> {
    let mut t = Trainer::load_checkpoint(parent(seed))?;
    assert_eq!(weights(&t), 8478);
    let w = Machine::new(seed);
    let guard = Guard::new(t.model())?;
    let recent = Pool::new(&train::recent(seed)?)?;
    let (mut review, _) = learner::Review::measure(t.model(), &guard.old)?;
    let mut h = History::default();
    let mut control = SplitMix64::new(0x7812_0000 + seed);
    let mut r = SplitMix64::new(0x7813_0000 + seed);
    let mut reuse = SplitMix64::new(0x7814_0000 + seed);
    let mut log = vec![];
    let mut count = Count::default();
    for i in 0..n {
        if i % 10 == 0 {
            interact(t.model(), &w, &mut control, &mut h, &mut count)?;
        }
        let lr = 0.00048 * (1. - 0.9 * (i as f64 / n as f64).powi(3));
        h.step(&mut t, &mut r, lr)?;
        match i % 8 {
            0 | 4 => {
                train::practice(&mut t, &guard.cells, &mut reuse, lr)?;
            }
            1 | 5 => {
                let b = (0..40)
                    .map(|_| guard.keys[pick(&mut reuse, guard.keys.len())])
                    .collect::<Vec<_>>();
                t.rehearse_cognition(&b, lr)?;
            }
            2 | 6 => {
                review.update(&mut t, &mut reuse, lr, i % 8 == 2)?;
            }
            3 => {
                recent.update(&mut t, &mut reuse, lr)?;
            }
            _ => practice::memory(&mut t, 0xB753_0000 + i as u64 / 8, lr)?,
        }
        if (i + 1) % 400 == 0 || i + 1 == n {
            let (a, b, c) = guard.mistakes(t.model())?;
            log.push(json!([
                i + 1,
                t.step_count(),
                count.hits,
                count.trials,
                count.moves,
                a.len(),
                b.len(),
                c.len()
            ]));
            eprintln!("{seed} {:?}", log.last().unwrap());
            count = Count::default();
            review = learner::Review::measure(t.model(), &guard.old)?.0;
        }
    }
    assert_eq!(weights(&t), 8478);
    t.save_checkpoint(out.join(format!("grown-{seed}.ckpt")))?;
    save(
        &out.join(format!("learn-{seed}.json")),
        &json!({"seed":seed,"parameters":weights(&t),"log":log,"steps":t.step_count()}),
    )
}

fn relations(m: &GeneralCraLm, old: &[Example]) -> R<association::Trajectories> {
    let history = experience::Experience::collect(m, old)?;
    let mut known = std::collections::BTreeSet::new();
    let mut pairs = vec![];
    for e in old {
        let s = experience::Record::parse(&format!("{}{}", e.prompt, e.answer))?;
        if !known.insert(s.prefix()) {
            continue;
        }
        for (p, _) in association::decode(m, &s)? {
            let (yes, no) = history.check(&s, &p);
            if yes >= 2 && no == 0 {
                pairs.push((s.prefix(), p));
            }
        }
    }
    association::Trajectories::new(&pairs)
}
pub fn refine(src: &Path, out: &Path, seed: u64, n: usize) -> R<()> {
    let base = Trainer::load_checkpoint(parent(seed))?;
    let mut t = Trainer::load_checkpoint(src.join(format!("grown-{seed}.ckpt")))?;
    let w = Machine::new(seed);
    let guard = Guard::new(base.model())?;
    let recent = Pool::new(&train::recent(seed)?)?;
    let rel = relations(base.model(), &guard.old)?;
    let (mut review, _) = learner::Review::measure(t.model(), &guard.old)?;
    let mut h = History {
        methods: Some(Methods::default()),
        ..History::default()
    };
    let mut control = SplitMix64::new(0x7822_0000 + seed);
    let mut r = SplitMix64::new(0x7823_0000 + seed);
    let mut reuse = SplitMix64::new(0x7824_0000 + seed);
    let mut log = vec![];
    let mut count = Count::default();
    for i in 0..n {
        if i % 5 == 0 {
            interact(t.model(), &w, &mut control, &mut h, &mut count)?;
        }
        let lr = 0.00045 * (1. - 0.92 * (i as f64 / n as f64).powi(3));
        h.step(&mut t, &mut r, lr)?;
        match i % 12 {
            0 | 4 | 8 => {
                train::practice(&mut t, &guard.cells, &mut reuse, lr)?;
            }
            1 | 5 => {
                let b = (0..40)
                    .map(|_| guard.keys[pick(&mut reuse, guard.keys.len())])
                    .collect::<Vec<_>>();
                t.rehearse_cognition(&b, lr)?;
            }
            2 | 6 | 10 => {
                review.update(&mut t, &mut reuse, lr, i % 12 == 2)?;
            }
            3 => {
                recent.update(&mut t, &mut reuse, lr)?;
            }
            7 | 9 => {
                rel.update(&mut t, &mut reuse, lr)?;
            }
            _ => practice::memory(&mut t, 0xB754_0000 + i as u64 / 12, lr)?,
        }
        if (i + 1) % 400 == 0 || i + 1 == n {
            let (a, b, c) = guard.mistakes(t.model())?;
            log.push(json!([
                i + 1,
                t.step_count(),
                count.hits,
                count.trials,
                count.moves,
                a.len(),
                b.len(),
                c.len(),
                h.methods.as_ref().unwrap().counts()
            ]));
            eprintln!("{seed} {:?}", log.last().unwrap());
            count = Count::default();
            review = learner::Review::measure(t.model(), &guard.old)?.0;
        }
    }
    assert_eq!(weights(&t), 8478);
    t.save_checkpoint(out.join(format!("grown-{seed}.ckpt")))?;
    save(
        &out.join(format!("refine-{seed}.json")),
        &json!({"seed":seed,"parameters":weights(&t),"log":log,"steps":t.step_count()}),
    )
}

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

fn recheck(t: &mut Trainer, g: &Guard, r: &mut SplitMix64) -> R<Vec<Value>> {
    let mut log = vec![];
    for i in 0..=240 {
        let (a, b, c) = g.mistakes(t.model())?;
        log.push(json!([t.step_count(), a.len(), b.len(), c.len()]));
        if a.len() + b.len() + c.len() == 0 || i == 240 {
            break;
        }
        let pool = Pool::new(&c)?;
        for _ in 0..4 {
            let rate = 0.000017;
            if !c.is_empty() {
                pool.update(t, r, rate)?;
            }
            if !a.is_empty() {
                train::practice(t, &a, r, rate)?;
            }
            if !b.is_empty() {
                t.rehearse_cognition(&b, rate)?;
            }
        }
    }
    Ok(log)
}
pub fn conserve(src: &Path, out: &Path, seed: u64, n: usize, bind: bool) -> R<()> {
    let base = Trainer::load_checkpoint(parent(seed))?;
    let mut t = Trainer::load_checkpoint(src.join(format!("grown-{seed}.ckpt")))?;
    let w = Machine::new(seed);
    let mut guard = Guard::new(base.model())?;
    let offset = u64::from(bind) * 0x100000;
    let extra = if bind {
        pairs(seed, Addressing::Single)?
    } else {
        vec![]
    };
    let rel = relations(base.model(), &guard.old)?;
    let previous = train::recent(seed)?;
    let recent = Pool::new(&previous)?;
    let mut review = learner::Review::measure(t.model(), &guard.old)?.0;
    let mut h = History {
        methods: Some(Methods::default()),
        ..History::default()
    };
    let mut control = SplitMix64::new(0x7832_0000 + seed + offset);
    let mut r = SplitMix64::new(0x7833_0000 + seed + offset);
    let mut reuse = SplitMix64::new(0x7834_0000 + seed + offset);
    let mut log = vec![];
    let mut count = Count::default();
    for i in 0..n {
        if i % 12 == 0 {
            interact(t.model(), &w, &mut control, &mut h, &mut count)?;
        }
        let lr = if bind { 0.00033 } else { 0.00025 } * (1. - 0.96 * i as f64 / n as f64);
        if bind && i % 2 == 0 {
            let batch = (0..40)
                .map(|_| extra[pick(&mut r, extra.len())])
                .collect::<Vec<_>>();
            t.rehearse_cognition(&batch, lr)?;
        }
        match i % 16 {
            0 | 4 | 8 => {
                train::practice(&mut t, &guard.cells, &mut reuse, lr)?;
            }
            1 | 5 => {
                let b = (0..40)
                    .map(|_| guard.keys[pick(&mut reuse, guard.keys.len())])
                    .collect::<Vec<_>>();
                t.rehearse_cognition(&b, lr)?;
            }
            2 | 6 | 10 | 14 => {
                review.update(&mut t, &mut reuse, lr, i % 16 == 2)?;
            }
            3 => {
                recent.update(&mut t, &mut reuse, lr)?;
            }
            7 | 9 => {
                rel.update(&mut t, &mut reuse, lr)?;
            }
            _ => {
                h.step(&mut t, &mut r, lr)?;
            }
        }
        if i % 2 == 1 {
            let key = 0xB755_0000 + offset + i as u64 / 2;
            if i % 8 == 7 {
                practice::memory(&mut t, key, lr)?;
            } else {
                shorter(&mut t, key, lr)?;
            }
        }
        if (i + 1) % 400 == 0 || i + 1 == n {
            let (a, b, c) = guard.mistakes(t.model())?;
            log.push(json!([
                i + 1,
                t.step_count(),
                count.hits,
                count.trials,
                count.moves,
                a.len(),
                b.len(),
                c.len(),
                h.methods.as_ref().unwrap().counts()
            ]));
            eprintln!("keep {seed} {:?}", log.last().unwrap());
            count = Count::default();
            review = learner::Review::measure(t.model(), &guard.old)?.0;
        }
    }
    guard.old.extend(previous);
    guard.keys.extend(extra);
    let close = recheck(&mut t, &guard, &mut reuse)?;
    eprintln!("closed {seed} {:?}", close.last());
    assert_eq!(weights(&t), 8478);
    t.save_checkpoint(out.join(format!("grown-{seed}.ckpt")))?;
    save(
        &out.join(format!("conserve-{seed}.json")),
        &json!({"seed":seed,"parameters":weights(&t),"log":log,"steps":t.step_count(),"close":close}),
    )
}

use cra_general::multimodal::observation::{Addressing, JointView, association_targets};
pub fn pairs(seed: u64, mode: Addressing) -> R<Vec<Decision>> {
    let first = Machine::new(seed);
    let second = first.other(seed);
    let mut examples = vec![];
    for (other, w) in [(false, first), (true, second)] {
        for panel in 0..6 {
            for order in 0..6 {
                // A fixed demonstrator per site. No agent actions, success tests, or
                // hidden causal variables in the paired observation stream.
                let t = Task {
                    panel,
                    order,
                    lights: 0,
                    noise: usize::from(other),
                    phrasing: 0,
                };
                if Machine::held(t) || (other && (order + 6 - panel) % 6 >= 4) {
                    continue;
                }
                examples.push(JointView {
                    cues: Machine::label(t, other).to_vec(),
                    observed: w.display(t, other),
                });
            }
        }
    }
    Ok(association_targets(&examples, mode)?)
}

// Re-encode sensory addresses after interference. Mix examples and mistakes
// from the training record only. No held panels, exam prompts or motor targets.
pub fn joint(src: &Path, out: &Path, seed: u64, n: usize, protect: bool) -> R<()> {
    let base = Trainer::load_checkpoint(parent(seed))?;
    let mut t = Trainer::load_checkpoint(src.join(format!("grown-{seed}.ckpt")))?;
    let w = Machine::new(seed);
    let mut guard = Guard::new(base.model())?;
    guard.keys.extend(pairs(seed, Addressing::Repeated)?);
    let rel = relations(base.model(), &guard.old)?;
    let previous = train::recent(seed)?;
    let recent = Pool::new(&previous)?;
    let mut review = learner::Review::measure(t.model(), &guard.old)?.0;
    let mut h = History {
        methods: Some(Methods::default()),
        ..History::default()
    };
    let offset = if protect { 0x200000 } else { 0 };
    let mut control = SplitMix64::new(0x7852_0000 + seed + offset);
    let mut r = SplitMix64::new(0x7853_0000 + seed + offset);
    let mut reuse = SplitMix64::new(0x7854_0000 + seed + offset);
    let mut log = vec![];
    let mut count = Count::default();
    let mut bad = vec![];
    let mut lost = vec![];
    for i in 0..n {
        if i % 24 == 0 {
            interact(t.model(), &w, &mut control, &mut h, &mut count)?;
        }
        let rate = if protect { 0.00024 } else { 0.00031 };
        let lr = rate * (1. - 0.965 * i as f64 / n as f64);
        let slot = if protect {
            [
                0, 1, 2, 3, 6, 10, 14, 7, 8, 11, 2, 1, 6, 12, 10, 19, 14, 15, 2, 6,
            ][i % 20]
        } else {
            i % 20
        };
        match slot {
            0 | 4 | 8 | 12 | 16 => {
                let src = if (i % 40 == 8 || protect && i % 40 == 20) && !bad.is_empty() {
                    &bad
                } else {
                    &guard.cells
                };
                train::practice(&mut t, src, &mut reuse, lr)?;
            }
            1 | 5 | 9 | 13 | 17 | 19 => {
                let b = (0..48)
                    .map(|j| {
                        let src = if slot == 19 && j < 8 && !lost.is_empty() {
                            &lost
                        } else {
                            &guard.keys
                        };
                        src[pick(&mut reuse, src.len())]
                    })
                    .collect::<Vec<_>>();
                t.rehearse_cognition(&b, lr)?;
            }
            2 | 6 | 10 | 14 => {
                review.update(&mut t, &mut reuse, lr, slot == 2)?;
            }
            3 => {
                recent.update(&mut t, &mut reuse, lr)?;
            }
            7 => {
                rel.update(&mut t, &mut reuse, lr)?;
            }
            _ => {
                h.step(&mut t, &mut r, lr)?;
            }
        }
        if i % 4 == 3 {
            let key = 0xB795_0000 + offset + i as u64 / 4;
            if i % 16 == 15 {
                practice::memory(&mut t, key, lr)?;
            } else {
                shorter(&mut t, key, lr)?;
            }
        }
        if (i + 1) % 400 == 0 || i + 1 == n {
            let (a, b, c) = guard.mistakes(t.model())?;
            log.push(json!([
                i + 1,
                t.step_count(),
                count.hits,
                count.trials,
                count.moves,
                a.len(),
                b.len(),
                c.len(),
                h.methods.as_ref().unwrap().counts()
            ]));
            bad = a;
            lost = b;
            eprintln!(
                "joint {seed} {i} cells {} code {} history {}",
                bad.len(),
                lost.len(),
                c.len()
            );
            count = Count::default();
            review = learner::Review::measure(t.model(), &guard.old)?.0;
        }
    }
    guard.old.extend(previous);
    let close = recheck(&mut t, &guard, &mut reuse)?;
    eprintln!("closed {seed} {:?}", close.last());
    assert_eq!(weights(&t), 8478);
    t.save_checkpoint(out.join(format!("grown-{seed}.ckpt")))?;
    save(
        &out.join(format!("joint-{seed}.json")),
        &json!({"seed":seed,"parameters":weights(&t),"log":log,"steps":t.step_count(),"close":close}),
    )
}

// Rehearse old worlds with unused training keys, and relations supported by
// multiple historical examples. Held-out successes never enter these pools.
pub fn settle(src: &Path, out: &Path, seed: u64, n: usize) -> R<()> {
    let base = Trainer::load_checkpoint(parent(seed))?;
    let mut t = Trainer::load_checkpoint(src.join(format!("grown-{seed}.ckpt")))?;
    let w = Machine::new(seed);
    let mut guard = Guard::new(base.model())?;
    guard.keys.extend(pairs(seed, Addressing::Repeated)?);
    let history = experience::Experience::collect(base.model(), &guard.old)?;
    let previous = train::recent(seed)?;
    let recent = Pool::new(&previous)?;
    let mut supported = std::collections::BTreeSet::new();
    for x in read("lesson-a")?.iter().chain(&read("lesson-b")?) {
        let src = experience::Record::parse(&format!("{}{}", x.prompt, x.answer))?;
        for (p, _) in association::decode(base.model(), &src)? {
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
    let rel = association::Trajectories::new(&supported.into_iter().collect::<Vec<_>>())?;
    let mut review = learner::Review::measure(t.model(), &guard.old)?.0;
    let mut h = History {
        methods: Some(Methods::default()),
        ..History::default()
    };
    let mut control = SplitMix64::new(0x7902_0000 + seed);
    let mut r = SplitMix64::new(0x7903_0000 + seed);
    let mut reuse = SplitMix64::new(0x7904_0000 + seed);
    let mut log = vec![];
    let mut count = Count::default();
    for i in 0..n {
        if i % 12 == 0 {
            interact(t.model(), &w, &mut control, &mut h, &mut count)?;
        }
        let lr = 0.000185 * (1. - 0.96 * i as f64 / n as f64);
        match i % 16 {
            0 | 4 | 8 => {
                train::practice(&mut t, &guard.cells, &mut reuse, lr)?;
            }
            1 | 5 | 9 => {
                let b = (0..48)
                    .map(|_| guard.keys[pick(&mut reuse, guard.keys.len())])
                    .collect::<Vec<_>>();
                t.rehearse_cognition(&b, lr)?;
            }
            2 | 6 | 10 | 14 => {
                review.update(&mut t, &mut reuse, lr, i % 16 == 2)?;
            }
            3 => {
                recent.update(&mut t, &mut reuse, lr)?;
            }
            7 | 13 => {
                rel.update(&mut t, &mut reuse, lr)?;
            }
            _ => {
                h.step(&mut t, &mut r, lr)?;
            }
        }
        let key = 0xB798_0000 + i as u64;
        if i % 4 == 3 {
            practice::memory(&mut t, key, lr)?;
        } else {
            shorter(&mut t, key, lr)?;
        }
        if (i + 1) % 400 == 0 || i + 1 == n {
            let (a, b, c) = guard.mistakes(t.model())?;
            log.push(json!([
                i + 1,
                t.step_count(),
                count.hits,
                count.trials,
                count.moves,
                a.len(),
                b.len(),
                c.len(),
                h.methods.as_ref().unwrap().counts()
            ]));
            eprintln!(
                "memory {seed} {i} cells {} code {} history {}",
                a.len(),
                b.len(),
                c.len()
            );
            count = Count::default();
            review = learner::Review::measure(t.model(), &guard.old)?.0;
        }
    }
    guard.old.extend(previous);
    let close = recheck(&mut t, &guard, &mut reuse)?;
    eprintln!("closed {seed} {:?}", close.last());
    assert_eq!(weights(&t), 8478);
    t.save_checkpoint(out.join(format!("grown-{seed}.ckpt")))?;
    save(
        &out.join(format!("settle-{seed}.json")),
        &json!({"seed":seed,"parameters":weights(&t),"log":log,"steps":t.step_count(),"close":close}),
    )
}
