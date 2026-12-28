use super::*;
use state::{Context, State};

type Data = Vec<(Vec<f64>, f64)>;
#[derive(Clone, Serialize, Deserialize)]
pub struct Linear {
    mean: Vec<f64>,
    sd: Vec<f64>,
    coef: Vec<f64>,
    bias: f64,
}
impl Linear {
    pub(super) fn fit(xs: &Data) -> Self {
        let d = xs[0].0.len();
        let n = xs.len() as f64;
        let bias = xs.iter().map(|x| x.1).sum::<f64>() / n;
        let mean = (0..d)
            .map(|i| xs.iter().map(|x| x.0[i]).sum::<f64>() / n)
            .collect::<Vec<_>>();
        let sd = (0..d)
            .map(|i| {
                (xs.iter().map(|x| (x.0[i] - mean[i]).powi(2)).sum::<f64>() / n)
                    .sqrt()
                    .max(1e-8)
            })
            .collect::<Vec<_>>();
        let mut a = vec![vec![0.; d]; d];
        let mut b = vec![0.; d];
        for (x, y) in xs {
            let z: Vec<_> = (0..d).map(|j| (x[j] - mean[j]) / sd[j]).collect();
            for i in 0..d {
                b[i] += z[i] * (y - bias);
                for j in 0..=i {
                    a[i][j] += z[i] * z[j];
                }
            }
        }
        for i in 0..d {
            a[i][i] += 0.04 * n;
            for j in 0..=i {
                let t = a[i][j] - dot(&a[i][..j], &a[j][..j]);
                a[i][j] = if i == j { t.sqrt() } else { t / a[j][j] };
            }
            b[i] = (b[i] - dot(&a[i][..i], &b[..i])) / a[i][i];
        }
        for i in (0..d).rev() {
            b[i] = (b[i] - (i + 1..d).map(|k| a[k][i] * b[k]).sum::<f64>()) / a[i][i];
        }
        assert!(b.iter().all(|v| v.is_finite()));
        Self {
            mean,
            sd,
            coef: b,
            bias,
        }
    }
    pub(super) fn apply(&self, x: &[f64]) -> f64 {
        assert_eq!(x.len(), self.coef.len());
        self.bias
            + (0..x.len())
                .map(|j| self.coef[j] * (x[j] - self.mean[j]) / self.sd[j])
                .sum::<f64>()
    }
}
#[derive(Serialize, Deserialize)]
pub(super) struct Past {
    pub ids: Vec<usize>,
    pub real: Vec<Observation>,
    pub later: Vec<Observation>,
    pub lottery: u64,
}
struct Transition {
    features: Vec<Vec<f64>>,
    next: Vec<Vec<f64>>,
    before: Vec<f64>,
}
struct History {
    validation: bool,
    fold: usize,
    states: Vec<(Vec<f64>, [f64; 2])>,
    steps: Vec<Transition>,
}
impl History {
    fn from(bank: &[Prior], p: &Past, id: usize) -> Self {
        let check = [0, 8].map(|i| State::new(bank, &p.later[i..i + 8]).winner());
        let mut states = vec![];
        let mut steps = vec![];
        let mut selected = p.real[..2].to_vec();
        let mut available = p.real[2..].to_vec();
        let mut rng = SplitMix64::new(p.lottery);
        // Orders of actual observations can be exchanged because the model
        // is fixed for the whole episode. No synthetic outcomes are appended.
        for _ in 0..3 {
            shuffle(&mut available, &mut rng);
            selected.truncate(2);
            for (pos, o) in available.iter().enumerate() {
                let s = State::new(bank, &selected);
                let context = Context::new(bank, &selected);
                states.push((s.v.clone(), s.target(&check)));
                let mut t = Transition {
                    before: s.v.clone(),
                    features: vec![],
                    next: vec![],
                };
                for action in &available[pos..] {
                    t.features.push(context.describe(action.id, &s, false));
                    selected.push(action.clone());
                    let after = State::new(bank, &selected);
                    t.next.push(after.v.clone());
                    states.push((after.v.clone(), after.target(&check)));
                    selected.pop();
                }
                selected.push(o.clone());
                if t.next.len() > 1 {
                    steps.push(t);
                }
            }
        }
        let end = State::new(bank, &p.real);
        states.push((end.v.clone(), end.target(&check)));
        let split = (id % PHASE) % 6;
        Self {
            validation: split == 5,
            fold: id / 6 % 2,
            states,
            steps,
        }
    }
}
#[derive(Serialize, Deserialize, Clone)]
pub(super) struct Model {
    value: Linear,
    trust: Linear,
    policy: Linear,
    shuffle: Linear,
    limit: f64,
    calibration_n: usize,
    agreement_positives: usize,
    episodes: usize,
}
fn calibrated_limit(dev: &[(f64, bool)]) -> f64 {
    let pos = dev.iter().filter(|x| x.1).count();
    if pos == 0 || pos == dev.len() {
        return 1e9;
    }
    let mut best = (0., 1e9);
    for &(cut, _) in dev {
        let tp = dev.iter().filter(|&&(r, y)| r >= cut && y).count();
        let tn = dev.iter().filter(|&&(r, y)| r < cut && !y).count();
        let ba = tp as f64 / pos as f64 + tn as f64 / (dev.len() - pos) as f64;
        if (ba, cut) > best {
            best = (ba, cut);
        }
    }
    best.1
}
fn fit(hist: &[History]) -> Model {
    let learn = |head: usize, omit: Option<usize>| {
        let samples: Data = hist
            .iter()
            .filter(|h| !h.validation && Some(h.fold) != omit)
            .flat_map(|h| h.states.iter().map(|(v, y)| (v.clone(), y[head])))
            .collect();
        Linear::fit(&samples)
    };
    let value = learn(0, None);
    let trust = learn(1, None);
    let cross = [0, 1].map(|j| learn(0, Some(j)));
    let mut samples = vec![];
    let mut scrambled = vec![];
    let mut rng = SplitMix64::new(157);
    for h in hist.iter().filter(|h| !h.validation) {
        let v = &cross[h.fold];
        for t in &h.steps {
            let mut gains = t
                .next
                .iter()
                .map(|after| v.apply(after) - v.apply(&t.before))
                .collect::<Vec<_>>();
            let n = t.next.len() as f64;
            let mean = gains.iter().sum::<f64>() / n;
            for y in &mut gains {
                *y -= mean;
            }
            let mut shuffled = gains.clone();
            shuffle(&mut shuffled, &mut rng);
            let f = &t.features;
            let centroid = (0..f[0].len())
                .map(|k| f.iter().map(|x| x[k]).sum::<f64>() / n)
                .collect::<Vec<_>>();
            for (j, action) in f.iter().enumerate() {
                let x = action
                    .iter()
                    .zip(&centroid)
                    .map(|(a, b)| a - b)
                    .collect::<Vec<_>>();
                samples.push((x.clone(), gains[j]));
                scrambled.push((x, shuffled[j]));
            }
        }
    }
    let dev: Vec<_> = hist
        .iter()
        .filter(|h| h.validation)
        .map(|h| {
            let (v, y) = h.states.last().unwrap();
            (trust.apply(v), y[1] > 0.)
        })
        .collect();
    let limit = calibrated_limit(&dev);
    Model {
        value,
        trust,
        policy: Linear::fit(&samples),
        shuffle: Linear::fit(&scrambled),
        limit,
        calibration_n: dev.len(),
        agreement_positives: dev.iter().filter(|x| x.1).count(),
        episodes: hist.len(),
    }
}
pub(super) fn decide(
    bank: &[Prior],
    ids: &[usize],
    obs: &[Observation],
    model: Option<&Model>,
    method: usize,
    rng: &mut SplitMix64,
) -> Level {
    let s = State::new(bank, obs);
    let (chosen, expected_gain) = if obs.len() == 8 {
        (None, None)
    } else {
        let remaining: Vec<_> = ids[2..]
            .iter()
            .copied()
            .filter(|&i| !obs.iter().any(|o| o.id == i))
            .collect();
        if let Some(m) = model.filter(|_| method < 4) {
            let context = Context::new(bank, obs);
            let q = if method == 2 { &m.shuffle } else { &m.policy };
            let scores = remaining
                .iter()
                .map(|&i| q.apply(&context.describe(i, &s, method == 3)))
                .collect::<Vec<_>>();
            let (j, &best) = scores
                .iter()
                .enumerate()
                .max_by(|a, b| a.1.total_cmp(b.1))
                .unwrap();
            (
                Some(remaining[j]),
                Some(best - scores.iter().sum::<f64>() / scores.len() as f64),
            )
        } else {
            (
                Some(remaining[rng.next_u64() as usize % remaining.len()]),
                None,
            )
        }
    };
    let lead = s.scores[s.order[0]] / s.scores[s.order[1]].max(1e-15);
    Level {
        lead,
        predicted_value: model.map_or(0., |m| m.value.apply(&s.v)),
        reliability: model.map_or(0., |m| m.trust.apply(&s.v)),
        chosen,
        expected_gain,
        ranking: s.order,
    }
}
fn play(
    bank: &[Prior],
    start: &Start,
    model: Option<&Model>,
    method: usize,
    mut ask: impl FnMut(usize) -> Fallible<Observation>,
) -> Fallible<(Prediction, Vec<Observation>)> {
    let mut obs = start.initial.to_vec();
    let mut levels = vec![];
    let mut rng = SplitMix64::new(start.lottery.wrapping_add(method as u64));
    loop {
        let step = decide(bank, &start.ids, &obs, model, method, &mut rng);
        let choice = step.chosen;
        levels.push(step);
        let Some(id) = choice else {
            break;
        };
        let got = ask(id)?;
        if got.id != id {
            return Err("receipt not associated with query".into());
        }
        obs.push(got);
    }
    let end = levels.last().unwrap();
    let enough = model.is_some_and(|m| end.reliability >= m.limit && end.lead > 1.);
    Ok((Prediction { levels, enough }, obs))
}
fn fit_window(
    bank: &[Prior],
    start: &Start,
    models: &[Model],
    id: usize,
    ask: impl FnMut(usize) -> Fallible<Observation>,
) -> Fallible<Vec<Observation>> {
    let guided = if id % 2 == 0 { models.last() } else { None };
    Ok(play(bank, start, guided, 0, ask)?.1)
}
fn predict(
    bank: &[Prior],
    start: &Start,
    models: &[Model],
    mut ask: impl FnMut(usize) -> Fallible<Observation>,
) -> Fallible<Vec<Prediction>> {
    let mut choices = vec![];
    for method in 0..ARMS.len() {
        let m = if method == 1 {
            models.first()
        } else {
            models.last()
        };
        let (pred, _) = play(bank, start, m, method, &mut ask)?;
        choices.push(pred);
    }
    Ok(choices)
}
pub(super) fn stream() -> Fallible<()> {
    let mut r = std::io::stdin().lock();
    let mut w = std::io::stdout().lock();
    let bank: Vec<Prior> = receive(&mut r)?;
    let mut history = vec![];
    let mut models = vec![];
    for i in 0..PHASE * 4 {
        let start: Start = receive(&mut r)?;
        let real = fit_window(&bank, &start, &models, i, |j| {
            send(&mut w, &j)?;
            receive(&mut r)
        })?;
        let later: Vec<Observation> = receive(&mut r)?;
        if later.len() != 16 || later.iter().any(|x| start.ids.contains(&x.id)) {
            return Err("review must be separate".into());
        }
        let p = Past {
            ids: start.ids,
            real,
            later,
            lottery: start.lottery,
        };
        history.push(History::from(&bank, &p, i));
        if (i + 1) % PHASE == 0 {
            let model = fit(&history);
            send(&mut w, &model)?;
            models.push(model);
        }
    }
    drop(history);
    loop {
        let mut line = String::new();
        if r.read_line(&mut line)? == 0 {
            break;
        }
        let start = serde_json::from_str(&line)?;
        let choices = predict(&bank, &start, &models, |id| {
            send(&mut w, &id)?;
            receive(&mut r)
        })?;
        send(&mut w, &choices)?;
    }
    Ok(())
}
pub(super) fn verify(root: &Path) -> Fallible<()> {
    let bank: Vec<Prior> = policy::read(&root.join("bank.json"))?;
    let mut history = vec![];
    let mut models = vec![];
    for (i, line) in BufReader::new(fs::File::open(root.join("past.jsonl"))?)
        .lines()
        .enumerate()
    {
        let p: Past = serde_json::from_str(&line?)?;
        let start = Start {
            ids: p.ids.clone(),
            initial: [p.real[0].clone(), p.real[1].clone()],
            lottery: p.lottery,
        };
        let mut at = 2;
        fit_window(&bank, &start, &models, i, |_| {
            at += 1;
            Ok(p.real[at - 1].clone())
        })?;
        if p.later.len() != 16 || p.later.iter().any(|o| p.ids.contains(&o.id)) {
            return Err("invalid later review".into());
        }
        history.push(History::from(&bank, &p, i));
        if (i + 1) % PHASE == 0 {
            let model = fit(&history);
            let mut f = serde_json::to_vec(&model)?;
            f.push(b'\n');
            if fs::read(root.join(format!("phase-{}.json", models.len() + 1)))? != f {
                return Err("checkpoint differs".into());
            }
            models.push(model);
        }
    }
    if history.len() != PHASE * 4 {
        return Err("incomplete learning trajectory".into());
    }
    let mut count = 0;
    for line in BufReader::new(fs::File::open(root.join("decisions.jsonl"))?).lines() {
        let c: Commit = serde_json::from_str(&line?)?;
        let start = Start {
            ids: c.ids,
            initial: [c.outcomes[0].clone(), c.outcomes[1].clone()],
            lottery: c.lottery,
        };
        let choices = predict(&bank, &start, &models, |id| {
            c.outcomes
                .iter()
                .find(|x| x.id == id)
                .cloned()
                .ok_or("missing reply".into())
        })?;
        if serde_json::to_vec(&choices)? != serde_json::to_vec(&c.choices)? {
            return Err("noncausal decision".into());
        }
        count += 1;
    }
    if count != 2 * 2 * 32 * 4 {
        return Err("incomplete trials".into());
    }
    println!("4 policy states and {count} windows reproduced in order");
    Ok(())
}
