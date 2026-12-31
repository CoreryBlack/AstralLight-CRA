//! Learn only from past queries and disjoint later panels. No key, current
//! checkpoints, condition, channel label, or reconstruction of a clean test twin.
use super::*;

#[derive(Clone, Copy)]
pub(super) enum Target {
    Different(usize),
    Quiet,
    Ambiguous,
}
struct Example {
    index: usize,
    target: Target,
    readings: Vec<Reading>,
    power: f64,
    old: [usize; 3],
}
#[derive(Serialize, Deserialize, Clone)]
pub(super) struct Model {
    pub view: View,
    pub cut: f64,
    pub noise: f64,
    pub policy: learn::Linear,
    pub shuffled: learn::Linear,
    pub masked: learn::Linear,
    pub summary: serde_json::Value,
}
pub(super) fn streak(leaders: &[usize]) -> usize {
    leaders
        .iter()
        .rev()
        .take_while(|v| Some(*v) == leaders.last())
        .count()
}
// Keep only observations on which an independent history has a recurrent
// response. This is computed on learning questions only, never on test inputs.
pub(super) fn reference(bank: &[Prior], past: &[learn::Past], fold: usize) -> Vec<Option<Slots>> {
    let mut groups = vec![vec![]; bank.len()];
    for (_, p) in past.iter().enumerate().filter(|(i, _)| i % 2 != fold) {
        for o in p.real.iter().chain(&p.later) {
            groups[o.id].push(&o.delta);
        }
    }
    groups
        .iter()
        .map(|g| {
            if g.len() < 2 {
                return None;
            }
            let mut median = [[0.; 32]; 4];
            for k in 0..4 {
                for j in 0..32 {
                    let mut v = g.iter().map(|a| a[k][j]).collect::<Vec<_>>();
                    v.sort_by(f64::total_cmp);
                    median[k][j] = v[v.len() / 2];
                }
            }
            Some(median)
        })
        .collect()
}
pub(super) fn panel(
    bank: &[Prior],
    obs: &[Observation],
    reference: &[Option<Slots>],
) -> (Target, f64) {
    let mut power = [0.; 32];
    let mut total = 0.;
    for o in obs {
        let Some(base) = &reference[o.id] else {
            continue;
        };
        for k in 0..4 {
            let r = &bank[o.id].read[k];
            total += dot(r, r);
            for (j, y) in power.iter_mut().enumerate() {
                *y += (o.delta[k][j] - base[k][j]).powi(2);
            }
        }
    }
    if total == 0. {
        return (Target::Ambiguous, 0.);
    }
    let score = Reading::from_scores(power.map(|x| x / total));
    match score.first() {
        Some(j) => (Target::Different(j), score.scores[j]),
        None if score.scores.iter().all(|&x| x == 0.) => (Target::Quiet, 0.),
        _ => (Target::Ambiguous, 0.),
    }
}
fn examples(bank: &[Prior], past: &[learn::Past]) -> Vec<Example> {
    let mut out = vec![];
    for phase in 0..4 {
        let history = &past[..(phase + 1) * PHASE];
        let refs = [0, 1].map(|fold| reference(bank, history, fold));
        for index in phase * PHASE..(phase + 1) * PHASE {
            let p = &past[index];
            let [(a, x), (b, y)] =
                [0, 8].map(|k| panel(bank, &p.later[k..k + 8], &refs[index % 2]));
            let target = match (a, b) {
                (Target::Different(j), Target::Different(k)) if j == k => Target::Different(j),
                (Target::Quiet, Target::Quiet) => Target::Quiet,
                _ => Target::Ambiguous,
            };
            let old = [2, 3, 4].map(|k| State::new(bank, &p.real[..k]).order[0]);
            out.push(Example {
                index,
                target,
                old,
                power: (x + y) * 0.5,
                readings: views::library()
                    .iter()
                    .map(|v| v.measure(bank, &p.real))
                    .collect(),
            });
        }
    }
    out
}
fn assess(data: &[&Example], id: usize) -> (f64, f64, f64) {
    let mut samples = vec![];
    let mut rr = 0.;
    let mut n = 0;
    for e in data {
        let v = &e.readings[id];
        let hit = match e.target {
            Target::Ambiguous => continue,
            Target::Quiet => false,
            Target::Different(j) => {
                rr += 1. / v.rank(j) as f64;
                n += 1;
                v.first() == Some(j)
            }
        };
        samples.push((v.gap(), hit));
    }
    let p = samples.iter().filter(|t| t.1).count();
    let q = samples.len() - p;
    if p == 0 || q == 0 {
        return (rr / (n as f64).max(1.), 0., 1e10);
    }
    samples.sort_by(|a, b| a.0.total_cmp(&b.0));
    let (mut tp, mut tn, mut best, mut cut) = (p, 0, 0, 1e10);
    for i in 0..samples.len() - 1 {
        if samples[i].1 {
            tp -= 1;
        } else {
            tn += 1;
        }
        if samples[i].0 < samples[i + 1].0 && tp * q + tn * p >= best {
            best = tp * q + tn * p;
            cut = (samples[i].0 + samples[i + 1].0) * 0.5;
        }
    }
    (rr / n as f64, best as f64 / (2 * p * q) as f64, cut)
}
// Value an observation against the particular claim held BEFORE asking.
// When the incumbent was right, the same objective rewards protecting it.
fn utility(v: &Reading, leader: usize, target: Target) -> f64 {
    match target {
        Target::Different(j) => {
            let against = if j == leader { v.opposition(j) } else { leader };
            (v.margin(j, against) * 0.5).tanh() + 1. / v.rank(j) as f64
        }
        Target::Quiet => -v.gap().tanh(),
        Target::Ambiguous => 0.,
    }
}
fn train(bank: &[Prior], past: &[learn::Past], data: &[Example]) -> Fallible<Model> {
    let all = views::library();
    let usable = |x: &&Example| !matches!(x.target, Target::Ambiguous);
    let fit = data
        .iter()
        .filter(usable)
        .filter(|e| e.index % 5 != 4)
        .collect::<Vec<_>>();
    let dev = data
        .iter()
        .filter(usable)
        .filter(|e| e.index % 5 == 4)
        .collect::<Vec<_>>();
    let mut power = fit
        .iter()
        .filter(|e| matches!(e.target, Target::Different(_)))
        .map(|e| e.power)
        .collect::<Vec<_>>();
    if power.is_empty() {
        return Err("no repeated contrast in history".into());
    }
    power.sort_by(f64::total_cmp);
    let noise = power[power.len() / 2];
    let quality = (0..all.len()).map(|i| assess(&fit, i)).collect::<Vec<_>>();
    let merit = |i: usize| quality[i].0 + quality[i].1;
    let id = (0..all.len())
        .max_by(|&i, &j| merit(i).total_cmp(&merit(j)))
        .unwrap();
    let view = all[id];
    let (_, _, cut) = assess(&dev, id);
    let mut xs = vec![];
    let mut scrambled = vec![];
    let mut masked = vec![];
    let mut rng = SplitMix64::new(55551);
    for e in &fit {
        let p = &past[e.index];
        let mut actions = p.real[2..].to_vec();
        for _ in 0..2 {
            shuffle(&mut actions, &mut rng);
            let mut obs = p.real[..2].to_vec();
            let mut prior = vec![];
            for (i, o) in actions.iter().enumerate().take(5) {
                let state = State::new(bank, &obs);
                prior.push(state.order[0]);
                if obs.len() >= 4 {
                    let v = view.measure(bank, &obs);
                    let plan = probe::Plan::new(bank, &obs, &state, &v, noise, streak(&prior));
                    let before = utility(&v, state.order[0], e.target);
                    let mut ys = vec![];
                    let mut fs = vec![];
                    for a in &actions[i..] {
                        fs.push(plan.propose(a.id).1);
                        obs.push(a.clone());
                        let after = view.measure(bank, &obs);
                        ys.push(utility(&after, state.order[0], e.target) - before);
                        obs.pop();
                    }
                    let n = ys.len() as f64;
                    let ym = ys.iter().sum::<f64>() / n;
                    let mut perm = ys.clone();
                    shuffle(&mut perm, &mut rng);
                    let avg = (0..fs[0].len())
                        .map(|j| fs.iter().map(|f| f[j]).sum::<f64>() / n)
                        .collect::<Vec<_>>();
                    for (j, f) in fs.iter().enumerate() {
                        let centered = f.iter().zip(&avg).map(|(a, b)| a - b).collect::<Vec<_>>();
                        xs.push((centered.clone(), ys[j] - ym));
                        scrambled.push((centered.clone(), perm[j] - ym));
                        masked.push((centered[..30].to_vec(), ys[j] - ym));
                    }
                }
                obs.push(o.clone());
            }
        }
    }
    let mut stable = [0; 2];
    for e in &fit {
        if let Target::Different(j) = e.target {
            if streak(&e.old) == 3 {
                stable[usize::from(e.old[0] != j)] += 1;
            }
        }
    }
    let summary = json!({"episodes":data.len(),"fit":fit.len(),"different":power.len(),"validation":dev.len(),
        "unresolved":data.len()-fit.len()-dev.len(),"stable_right_wrong":stable,"view_id":id,
        "candidates":all,"metrics_mrr_ba_cut":quality,"comparisons":xs.len()});
    Ok(Model {
        view,
        cut,
        noise,
        policy: learn::Linear::fit(&xs),
        shuffled: learn::Linear::fit(&scrambled),
        masked: learn::Linear::fit(&masked),
        summary,
    })
}
pub(super) fn run(src: &Path, out: &Path) -> Fallible<()> {
    let bank: Vec<Prior> = policy::read(&src.join("bank.json"))?;
    let past: Vec<learn::Past> = lines(&src.join("past.jsonl"))?;
    if past.len() != 4 * PHASE {
        return Err("incomplete earlier history".into());
    }
    for p in &past {
        if p.real.len() != 8
            || p.later.len() != 16
            || p.ids.len() != 34
            || p.real
                .iter()
                .chain(&p.later)
                .map(|o| o.id)
                .collect::<BTreeSet<_>>()
                .len()
                != 24
            || p.real.iter().any(|o| !p.ids.contains(&o.id))
            || p.later.iter().any(|o| p.ids.contains(&o.id))
        {
            return Err("history and review are not disjoint".into());
        }
    }
    let data = examples(&bank, &past);
    fs::create_dir(out)?;
    for phase in 1..=4 {
        let model = train(&bank, &past, &data[..phase * PHASE])?;
        save(&out.join(format!("stage{phase}.json")), &model)?;
    }
    Ok(())
}
