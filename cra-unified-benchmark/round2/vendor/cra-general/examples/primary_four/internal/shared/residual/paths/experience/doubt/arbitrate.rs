//! Compare actual outcomes of earlier proposals on the NEXT period, without
//! reusing any of the rows or labels from the blind trials.
use super::*;
use study::{Model, Target};
const K: usize = 4;
const INPUTS: [&str; 8] = [
    "old_gap",
    "new_gap",
    "conflict",
    "run_length",
    "last_contrast",
    "sum_contrast",
    "arithmetic_error",
    "remaining",
];
#[derive(Serialize, Deserialize, Clone)]
pub(super) struct Rule {
    feature: usize,
    name: String,
    cut: f64,
    left: usize,
    right: usize,
    n: usize,
    improvements: [f64; K],
    gain: f64,
}
#[derive(Serialize, Deserialize)]
pub(super) struct Schedule {
    pub snapshots: Vec<Rule>,
}
impl Schedule {
    pub fn route(&self, x: &[f64; 8]) -> usize {
        let v = self.snapshots.last().unwrap();
        if x[v.feature] < v.cut {
            v.left
        } else {
            v.right
        }
    }
}
pub(super) fn context(old: &State, new: &Reading, streak: usize, evidence: &[f64]) -> [f64; 8] {
    [
        old.v[3],
        new.gap(),
        new.margin(new.opposition(old.order[0]), old.order[0]),
        streak as f64,
        evidence.last().copied().unwrap_or(0.),
        evidence.iter().sum(),
        old.v[10],
        8. - old.v[0],
    ]
}
struct Example {
    x: [f64; 8],
    reward: [f64; K],
}
fn best(a: &[f64; K]) -> usize {
    (0..K).max_by(|&i, &j| a[i].total_cmp(&a[j])).unwrap()
}
fn fit(data: &[Example]) -> Rule {
    let n = data.len();
    let total: [f64; K] = std::array::from_fn(|i| data.iter().map(|e| e.reward[i]).sum());
    let j = best(&total);
    let mut optimum = Rule {
        feature: 0,
        name: "constant".into(),
        cut: 0.,
        left: j,
        right: j,
        n,
        improvements: total,
        gain: 0.,
    };
    for (feature, name) in INPUTS.iter().enumerate() {
        let mut sorted = data.iter().collect::<Vec<_>>();
        sorted.sort_by(|a, b| a.x[feature].total_cmp(&b.x[feature]));
        let mut low = [0.; K];
        for i in 0..n - 1 {
            for k in 0..K {
                low[k] += sorted[i].reward[k];
            }
            if i + 1 < n / 8
                || n - i - 1 < n / 8
                || sorted[i].x[feature] == sorted[i + 1].x[feature]
            {
                continue;
            }
            let high = std::array::from_fn(|k| total[k] - low[k]);
            let (a, b) = (best(&low), best(&high));
            if a == b {
                continue;
            }
            let gain = low[a] + high[b] - total[j];
            if gain > optimum.gain {
                optimum = Rule {
                    feature,
                    name: name.to_string(),
                    cut: (sorted[i].x[feature] + sorted[i + 1].x[feature]) / 2.,
                    left: a,
                    right: b,
                    n,
                    improvements: total,
                    gain,
                };
            }
        }
    }
    optimum
}
fn quality(y: Target, v: &Reading) -> f64 {
    match y {
        Target::Different(j) => 1. / v.rank(j) as f64,
        Target::Quiet => -v.gap().tanh(),
        Target::Ambiguous => unreachable!(),
    }
}
pub(super) fn run(root: &Path, seed: &str) -> Fallible<()> {
    let src = root.join("history").join(seed);
    let models = root.join("models").join(seed);
    let bank: Vec<Prior> = policy::read(&src.join("bank.json"))?;
    let past: Vec<learn::Past> = lines(&src.join("past.jsonl"))?;
    let mut data = vec![];
    let mut snapshots = vec![];
    for phase in 1..=3 {
        let previous: learn::Model = policy::read(&src.join(format!("phase-{phase}.json")))?;
        let model: Model = policy::read(&models.join(format!("stage{phase}.json")))?;
        let history = &past[..phase * PHASE];
        let reference = study::reference(&bank, history, 2); // all earlier windows, no current period
        for p in &past[phase * PHASE..(phase + 1) * PHASE] {
            let (target, _) = study::panel(&bank, &p.later[8..], &reference);
            if matches!(target, Target::Ambiguous) {
                continue;
            }
            let mut leaders = [2, 3]
                .map(|i| State::new(&bank, &p.real[..i]).order[0])
                .to_vec();
            let mut evidence = vec![];
            for k in 4..8 {
                let obs = &p.real[..k];
                let old = State::new(&bank, obs);
                leaders.push(old.order[0]);
                let new = model.view.measure(&bank, obs);
                let streak = study::streak(&leaders);
                let plan = probe::Plan::new(&bank, obs, &old, &new, model.noise, streak);
                let x = context(&old, &new, streak, &evidence);
                let pool = p.real[k..].iter().chain(&p.later[..8]).collect::<Vec<_>>();
                let ids = p
                    .real
                    .iter()
                    .chain(&p.later[..8])
                    .map(|o| o.id)
                    .collect::<Vec<_>>();
                let old_choice = learn::decide(
                    &bank,
                    &ids,
                    obs,
                    Some(&previous),
                    0,
                    &mut SplitMix64::new(0),
                )
                .chosen
                .unwrap();
                let mut choices = [(0, f64::NEG_INFINITY); K];
                for o in &pool {
                    let (test, features) = plan.propose(o.id);
                    let scores = [
                        f64::from(o.id == old_choice),
                        model.policy.apply(&features),
                        plan.volume(o.id),
                        test.separation,
                    ];
                    for j in 0..K {
                        if scores[j] >= choices[j].1 {
                            choices[j] = (o.id, scores[j]);
                        }
                    }
                }
                let reward = choices.map(|(id, _)| {
                    let mut after = obs.to_vec();
                    let choice = pool.iter().copied().find(|o| o.id == id).unwrap();
                    after.push(choice.clone());
                    quality(target, &model.view.measure(&bank, &after)) - quality(target, &new)
                });
                data.push(Example { x, reward });
                evidence.push(plan.propose(p.real[k].id).0.observe(&p.real[k])?);
            }
        }
        snapshots.push(fit(&data));
    }
    save(&models.join("schedule.json"), &Schedule { snapshots })
}
