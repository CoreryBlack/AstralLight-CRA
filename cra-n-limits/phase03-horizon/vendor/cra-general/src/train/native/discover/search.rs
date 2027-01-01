//! Acquire all observations once. Compare forecasts prospectively within the
//! training budget; confirm a selected edit on a separate, unopened slate.
use super::{
    Deploy, Episode, Evidence, Intervention, Plastic, Query,
    network::{Graph, Shape, Unit},
    policy::{Archive, Arm},
};
use crate::{rng::SplitMix64, train::roles::Transition};
use serde::{Deserialize, Serialize};

pub const FIRST: usize = 16;
pub const SECOND: usize = 4;
pub const PROBE: usize = 48;
pub const BASE_LR: f64 = 0.003;

#[derive(Clone, Copy, Default, Debug, Serialize, Deserialize, PartialEq, Eq, PartialOrd, Ord)]
pub struct Grade {
    pub symbols: usize,
    pub exact: usize,
}
impl Grade {
    pub fn add(&mut self, guess: &[u8], true_y: &[u8]) {
        assert_eq!(guess.len(), true_y.len());
        self.symbols += guess.iter().zip(true_y).filter(|(a, b)| a == b).count();
        self.exact += usize::from(guess == true_y);
    }
}
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Trial {
    pub spec: Option<Shape>,
    pub parent: Option<usize>,
    pub reuse: Option<usize>,
    pub train: Grade,
    pub first: Option<Grade>,
    pub second: Option<Grade>,
    pub confirm: Option<Grade>,
    pub probe_steps: usize,
    pub step_visits: usize,
    pub parameters: usize,
    pub neural: usize,
    pub nodes: usize,
    pub edges: usize,
    pub archive_seed: Option<u64>,
}
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Trace {
    pub seed: u64,
    pub arm: Arm,
    pub support_pairs: usize,
    pub conflicts: usize,
    pub incomplete: [usize; 2],
    pub before: Option<Grade>,
    pub triggered: bool,
    pub trials: Vec<Trial>,
    pub preferred: usize,
    pub chosen: usize,
    pub stored: bool,
    pub final_visits: usize,
    pub gradient_steps: usize,
    pub query_rounds: usize,
    pub planned_bytes: usize,
    pub policy_after_round1: Option<super::policy::Policy>,
}
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct Record {
    pub order: Vec<u16>,
    pub support: Option<Evidence>,
    pub final_edges: Vec<Transition>,
    pub losses: Vec<Vec<f64>>,
    pub votes: Vec<Vec<u8>>,
    pub sealed: Vec<Vec<u8>>,
    pub before: Vec<u8>,
    pub verifications: Vec<Vec<u8>>,
    pub panels: Vec<Vec<usize>>,
}
pub struct Experience {
    pub summary: Trace,
    pub details: Record,
    pub final_fit: Plastic,
    pub table: Evidence,
    pub archive: Archive,
    pub preserved: Option<Deploy>,
    pub stream: Vec<Episode>,
}
struct Candidate {
    reserved: Vec<u8>,
    grade: Trial,
    choices: Vec<u8>,
    trajectory: Vec<f64>,
}
struct Slate<'a, F: FnMut(usize) -> Vec<u8>> {
    queries: &'a [Query],
    labels: F,
    opened: Vec<Option<Vec<u8>>>,
    order: Vec<u16>,
}
impl<F: FnMut(usize) -> Vec<u8>> Slate<'_, F> {
    fn request(&mut self, which: usize) {
        assert!(self.opened[which].is_none());
        let y = (self.labels)(which);
        assert_eq!(y.len(), self.queries[which].frames.len());
        assert!(y.iter().all(|z| *z < 10));
        self.opened[which] = Some(y);
        self.order.push(which as u16);
    }
    fn observed(&self, n: usize) -> Vec<Episode> {
        self.queries[..n]
            .iter()
            .zip(&self.opened)
            .map(|(q, y)| Episode {
                query: q.clone(),
                observed: y.as_ref().unwrap().clone(),
            })
            .collect()
    }
    fn grade(&self, forecast: &[u8], ids: &[usize], start: usize) -> Grade {
        let mut g = Grade::default();
        for &i in ids {
            let obs = self.opened[start + i].as_ref().expect("unopened feedback");
            let a = i * obs.len();
            g.add(&forecast[a..a + obs.len()], obs);
        }
        g
    }
}
pub fn predict(model: &Deploy, w: &[f64], input: &[Query]) -> Vec<u8> {
    let mut guesses = Vec::with_capacity(input.len() * 4);
    for q in input {
        let (x, _) = model.predict(w, q, Intervention::Original);
        guesses.extend(x.into_iter().map(|z| z[0]));
    }
    guesses
}
fn anchor(
    family: super::Family,
    seed: u64,
    arm: Arm,
    old: Option<&Deploy>,
    layout: Option<Shape>,
) -> Plastic {
    old.map(Plastic::resume).unwrap_or_else(|| {
        Plastic::new(
            family,
            seed,
            layout
                .or_else(|| arm.anchor())
                .map(|s| Graph::new(s, seed ^ 99435)),
        )
    })
}
fn spawn(family: super::Family, seed: u64, shape: Shape, unit: Option<&Unit>) -> Plastic {
    let mut graph = Graph::new(shape, seed ^ 99435);
    if let Some(u) = unit {
        graph.insert(u);
    }
    let mut f = Plastic::new(family, seed, Some(graph));
    f.lock_unit = unit.is_some();
    f
}
fn probe(
    mut learner: Plastic,
    table: &Evidence,
    seen: &[Episode],
    sample: &[Query],
    parent: Option<usize>,
    reuse: Option<usize>,
    seed: u64,
) -> Candidate {
    let trajectory = (0..PROBE)
        .map(|_| learner.step(table, BASE_LR))
        .collect::<Vec<_>>();
    let (snapshot, signals) = learner.calibrate(table);
    let mut train = Grade::default();
    for e in seen {
        let x = snapshot
            .predict(&signals, &e.query, Intervention::Original)
            .0;
        let glyphs = x.iter().map(|s| s[0]).collect::<Vec<_>>();
        train.add(&glyphs, &e.observed);
    }
    let panel = (sample.len() - 8) / 2;
    let choices = predict(&snapshot, &signals, &sample[..panel]);
    let reserved = predict(&snapshot, &signals, &sample[panel..]);
    let neural = snapshot.base.values().map(Vec::len).sum();
    let (nodes, edges) = learner.graph.as_ref().map_or((0, 0), Graph::footprint);
    let grade = Trial {
        spec: learner.shape(),
        parent,
        reuse,
        train,
        first: None,
        second: None,
        confirm: None,
        probe_steps: PROBE,
        step_visits: PROBE * table.rows(learner.shape()).len(),
        parameters: snapshot.scalars(),
        neural,
        nodes,
        edges,
        archive_seed: reuse.map(|_| seed ^ 99435),
    };
    Candidate {
        reserved,
        grade,
        choices,
        trajectory,
    }
}
fn rank(tries: &[Candidate], first: bool) -> Vec<usize> {
    let mut ids = (0..tries.len()).collect::<Vec<_>>();
    ids.sort_by_key(|&i| {
        std::cmp::Reverse(if first {
            tries[i].grade.first
        } else {
            tries[i].grade.second
        })
    });
    ids
}
fn update_policy(block: usize, tries: &[Candidate], archive: &mut Archive, initial: bool) {
    let pairs = tries
        .iter()
        .skip(1)
        .map(|t| {
            let g = if initial {
                t.grade.first.unwrap()
            } else {
                t.grade.second.unwrap()
            };
            (t.grade.spec.unwrap(), g.symbols as f64 / (block * 4) as f64)
        })
        .collect::<Vec<_>>();
    archive.policy.reinforce(&pairs)
}

/// Feed prospective candidates solely from public questions and a one-shot
/// feedback capability. The caller cannot choose the learner's proposal.
pub fn experience<F: FnMut(usize) -> Vec<u8>>(
    seed: u64,
    arm: Arm,
    family: super::Family,
    archive: Archive,
    old: Option<&Deploy>,
    input: &[Query],
    reveal: F,
) -> Experience {
    gather(seed, arm, family, archive, old, input, reveal, None)
}
/// Diagnostics use only a validated topology. No readout, symbols, arrays,
/// predictions or weights of the donor reach the recipient.
pub fn transplant<F: FnMut(usize) -> Vec<u8>>(
    seed: u64,
    family: super::Family,
    layout: Shape,
    input: &[Query],
    reveal: F,
) -> Experience {
    assert!(layout.first <= 1 && !layout.continuous && layout == layout.canonical());
    for j in 0..layout.ports() {
        assert!(
            matches!(layout.width[j], 2 | 4 | 6)
                && matches!(layout.depth[j], 1 | 2)
                && layout.inputs[j] <= 7
        );
    }
    gather(
        seed,
        Arm::Transfer,
        family,
        Archive::default(),
        None,
        input,
        reveal,
        Some(layout),
    )
}
fn gather<F: FnMut(usize) -> Vec<u8>>(
    seed: u64,
    arm: Arm,
    family: super::Family,
    mut archive: Archive,
    old: Option<&Deploy>,
    input: &[Query],
    reveal: F,
    layout: Option<Shape>,
) -> Experience {
    assert_eq!(layout.is_some(), arm == Arm::Transfer);
    let feedback = input.len();
    assert!([256, 512, 1024].contains(&feedback));
    let support = feedback / 2;
    let panel = feedback / 8;
    let block = panel / 4;
    assert!(input.iter().all(|q| q.frames.len() == 4));
    if !arm.keep() {
        archive.units.clear();
    }
    if !arm.learn() {
        archive.policy = Default::default();
    }
    let prior_units = archive.units.clone();
    let mut sl = Slate {
        queries: input,
        labels: reveal,
        opened: vec![None; feedback],
        order: vec![],
    };
    let mut details = Record::default();
    if let Some(m) = old {
        details.before = predict(m, &m.signals(), &input[..support]);
    }
    for i in 0..support {
        sl.request(i);
    }
    let past = sl.observed(support);
    let data = if arm == Arm::Raw {
        Evidence::default()
    } else {
        Evidence::from(&past)
    };
    let before = old.map(|_| sl.grade(&details.before, &(0..support).collect::<Vec<_>>(), 0));
    let mut summary = Trace {
        seed,
        arm,
        support_pairs: data.available,
        conflicts: data.conflicts,
        incomplete: data.incomplete,
        before,
        triggered: false,
        trials: vec![],
        preferred: 0,
        chosen: 0,
        stored: false,
        final_visits: 0,
        gradient_steps: 0,
        query_rounds: 0,
        planned_bytes: 0,
        policy_after_round1: None,
    };
    if arm == Arm::Raw {
        assert!(old.is_none());
        for j in (support + 2 * panel..support + 2 * panel + 8)
            .chain(support..support + 2 * block)
            .chain(support + panel..support + 2 * panel)
            .chain(support + 2 * block..support + panel)
            .chain(support + 2 * panel + 8..feedback)
        {
            sl.request(j);
        }
        let stream = sl.observed(feedback);
        details.order = sl.order;
        return Experience {
            summary,
            details,
            final_fit: anchor(family, seed, arm, None, layout),
            table: data,
            archive,
            preserved: None,
            stream,
        };
    }
    if let Some(m) = old.filter(|_| before.is_some_and(|g| g.exact == support)) {
        // Keep the intact individual if the entire prequential block is explained.
        for i in support..feedback {
            sl.request(i);
        }
        let table = Evidence::from(&sl.observed(feedback));
        details.order = sl.order;
        details.support = Some(data);
        return Experience {
            summary,
            details,
            final_fit: Plastic::resume(m),
            table,
            archive,
            preserved: Some(m.clone()),
            stream: vec![],
        };
    }
    let mut graph_rng = SplitMix64::new(seed ^ 0x71a92);

    let offered = &input[support..support + 2 * panel + 8];
    let mut tries = vec![probe(
        anchor(family, seed, arm, old, layout),
        &data,
        &past,
        offered,
        None,
        None,
        seed,
    )];
    // A reactive model sometimes fits everything it has seen; we check it
    // against future evidence regardless of that in-sample fit.
    let forecast = tries[0].reserved[panel * 4..].to_vec();
    for j in 0..8 {
        sl.request(support + 2 * panel + j);
    }
    let challenge = sl.grade(&forecast, &(0..8).collect::<Vec<_>>(), support + 2 * panel);
    details.verifications.push(forecast);
    summary.triggered =
        arm.search() && (tries[0].grade.train.exact != support || challenge.exact != 8);
    if summary.triggered {
        let all = if arm == Arm::F {
            (0..FIRST)
                .map(|_| archive.policy.propose(&mut graph_rng, arm, &data))
                .collect::<Vec<_>>()
        } else {
            archive.policy.diverse(&mut graph_rng, arm, &data)
        };
        assert_eq!(all.len(), FIRST);
        for (k, s) in all.into_iter().enumerate() {
            let prior = prior_units.get(k);
            let s = prior.map_or(s, |u| u.spec);
            tries.push(probe(
                spawn(family, seed, s, prior),
                &data,
                &past,
                offered,
                None,
                prior.map(|_| k),
                seed,
            ));
        }
    }
    let candidates = (0..panel).collect::<Vec<_>>();
    let ids = candidates[..block].to_vec();
    for &j in &ids {
        sl.request(j + support);
    }
    for t in &mut tries {
        t.grade.first = Some(sl.grade(&t.choices, &ids, support));
    }
    let mut planned_bytes = 0;
    if summary.triggered {
        if arm.learn() {
            update_policy(block, &tries, &mut archive, true);
            summary.policy_after_round1 = Some(archive.policy.clone());
        }
        let order = rank(&tries, true);
        for j in 0..SECOND {
            let ref_id = order[j % 2];
            let parent = tries[ref_id].grade.spec.unwrap();
            let pick = if arm == Arm::F {
                archive.policy.propose(&mut graph_rng, arm, &data)
            } else {
                archive.policy.cross(&mut graph_rng, parent, arm, &data)
            };
            let next = probe(
                spawn(family, seed, pick, None),
                &data,
                &past,
                offered,
                (arm != Arm::F).then_some(ref_id),
                None,
                seed,
            );
            tries.push(next);
        }
        summary.query_rounds = 2;
    }
    let left = candidates
        .iter()
        .copied()
        .filter(|j| !ids.contains(j))
        .collect::<Vec<_>>();
    let follow = left[..block].to_vec();
    for &j in &follow {
        sl.request(j + support);
    }
    for t in &mut tries {
        t.grade.second = Some(sl.grade(&t.choices, &follow, support));
    }
    details.panels = vec![ids, follow];
    let preferred = rank(&tries, false)[0];
    summary.preferred = preferred;
    if arm.learn() && summary.triggered {
        update_policy(block, &tries, &mut archive, false);
    }
    for k in [0, preferred] {
        details
            .verifications
            .push(tries[k].reserved[..panel * 4].to_vec());
    }
    for j in 0..panel {
        sl.request(support + panel + j);
    }
    for (slot, k) in [0, preferred].into_iter().enumerate() {
        tries[k].grade.confirm = Some(sl.grade(
            &details.verifications[1 + slot],
            &candidates,
            support + panel,
        ));
    }
    let chosen = if arm == Arm::Lottery && summary.triggered {
        // Same proposals as E, replace only the final acceptance decision.
        1 + (SplitMix64::new(seed ^ 0xa1d599).next_u64() as usize % (tries.len() - 1))
    } else if tries[preferred].grade.confirm > tries[0].grade.confirm {
        preferred
    } else {
        0
    };
    summary.chosen = chosen;
    if chosen != 0 {
        // Re-execute the winner in the same storage instead of keeping a fleet
        // of auxiliary trainable networks live. Charge the extra updates.
        let g = &tries[chosen].grade;
        let mut fresh = spawn(
            family,
            seed,
            g.spec.unwrap(),
            g.reuse.map(|i| &prior_units[i]),
        );
        for &v in &tries[chosen].trajectory {
            assert_eq!(v.to_bits(), fresh.step(&data, BASE_LR).to_bits());
        }
        summary.gradient_steps += PROBE;
        let (d, tokens) = fresh.calibrate(&data);
        assert_eq!(
            predict(&d, &tokens, &offered[..panel]),
            tries[chosen].choices
        );
        assert_eq!(
            predict(&d, &tokens, &offered[panel..]),
            tries[chosen].reserved
        );
        if arm.keep() {
            if let Some(g) = d.read.graph() {
                archive.remember(g.unit());
                summary.stored = true;
            }
        }
    }
    for i in support..feedback {
        if sl.opened[i].is_none() {
            sl.request(i);
        }
    }
    let table = Evidence::from(&sl.observed(feedback));
    let final_fit = if chosen == 0 {
        anchor(family, seed, arm, old, layout)
    } else {
        let g = &tries[chosen].grade;
        spawn(
            family,
            seed,
            g.spec.unwrap(),
            g.reuse.map(|i| &prior_units[i]),
        )
    };
    for t in tries {
        summary.gradient_steps += t.grade.probe_steps;
        planned_bytes += 8 * t.trajectory.len() + t.choices.len() + t.reserved.len();
        summary.trials.push(t.grade);
        details.votes.push(t.choices);
        details.sealed.push(t.reserved);
        details.losses.push(t.trajectory);
    }
    summary.planned_bytes = planned_bytes;
    details.support = Some(data);
    details.order = sl.order;
    details.final_edges = table.rows(final_fit.shape()).to_vec();
    summary.final_visits = details.final_edges.len();
    Experience {
        summary,
        details,
        final_fit,
        table,
        archive,
        preserved: None,
        stream: vec![],
    }
}

impl Experience {
    pub fn advance(&mut self, epoch: usize) -> f64 {
        if self.stream.is_empty() {
            self.final_fit.step(&self.table, super::rate(epoch))
        } else {
            let j = (epoch - 1) % (self.stream.len() / 64) * 64;
            self.final_fit
                .step_raw(&self.stream[j..j + 64], super::rate(epoch))
        }
    }
}
