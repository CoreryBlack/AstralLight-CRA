//! Counterexamples are pairs of episodes whose futures differ but whose
//! observations still admit the wrong explanation.
use super::*;

pub(super) type Plan = Vec<usize>;

#[derive(Clone, Debug, Serialize)]
pub struct Witness {
    pub actual: usize,
    pub rival: usize,
    pub changed: Option<usize>,
    pub future_question: String,
    pub required: String,
    pub rival_prediction: String,
}
#[derive(Clone, Debug, Serialize)]
pub struct ResultSet {
    pub trials: usize,
    pub correct: usize,
    pub ambiguous: usize,
    pub wrong: usize,
    pub witness: Option<Witness>,
    #[serde(skip)]
    pub conflicts: BTreeSet<(usize, usize)>,
}
impl ResultSet {
    pub fn passes(&self) -> bool {
        self.trials > 0 && self.correct == self.trials
    }
}

// The reader is shared by replay and live execution. No confidence threshold
// or error-correction radius is supplied to the criterion synthesizer.
pub(super) fn nearest(probes: &[Probe], plan: &[usize], values: &[String]) -> Vec<usize> {
    let mut distances = vec![0; probes[0].predictions.len()];
    for (&i, v) in plan.iter().zip(values) {
        for (d, p) in distances.iter_mut().zip(&probes[i].predictions) {
            *d += usize::from(p != v)
        }
    }
    let best = *distances.iter().min().unwrap();
    distances
        .into_iter()
        .enumerate()
        .filter_map(|(i, d)| (d == best).then_some(i))
        .collect()
}

pub(super) fn assess(panel: &Panel, plan: &Plan, challenge: bool) -> ResultSet {
    let mut result = ResultSet {
        trials: 0,
        correct: 0,
        ambiguous: 0,
        wrong: 0,
        witness: None,
        conflicts: BTreeSet::new(),
    };
    for (actual, row) in panel.readings.iter().enumerate() {
        let mut values = plan.iter().map(|&i| row[i].clone()).collect::<Vec<_>>();
        let mut score = |values: &[String], changed: Option<usize>| {
            let winners = nearest(&panel.probes, plan, values);
            result.trials += 1;
            let mut bad = false;
            for &rival in &winners {
                if let Some((i, item)) = panel
                    .future
                    .iter()
                    .enumerate()
                    .find(|(i, p)| p.predictions[rival] != panel.answers[actual][*i])
                {
                    bad = true;
                    result
                        .conflicts
                        .insert((actual.min(rival), actual.max(rival)));
                    result.witness.get_or_insert_with(|| Witness {
                        actual,
                        rival,
                        changed,
                        future_question: item.expression.clone(),
                        required: panel.answers[actual][i].clone(),
                        rival_prediction: item.predictions[rival].clone(),
                    });
                }
            }
            if !bad {
                result.correct += 1
            } else if winners.len() > 1 {
                result.ambiguous += 1
            } else {
                result.wrong += 1
            }
        };
        score(&values, None);
        if challenge {
            for (j, &i) in plan.iter().enumerate() {
                for other in panel
                    .readings
                    .iter()
                    .map(|r| &r[i])
                    .collect::<BTreeSet<_>>()
                {
                    if other == &row[i] {
                        continue;
                    }
                    values[j].clone_from(other);
                    score(&values, Some(j));
                }
                values[j].clone_from(&row[i]);
            }
        }
    }
    result
}

#[derive(Serialize, Debug)]
pub struct Attempt {
    pub plan: Plan,
    pub outcome: ResultSet,
}
pub(super) fn refine(panel: &Panel, start: Plan, challenge: bool, limit: usize) -> Vec<Attempt> {
    let mut plan = start;
    let mut log = vec![];
    loop {
        let outcome = assess(panel, &plan, challenge);
        let next = (0..panel.probes.len())
            .filter(|i| !plan.contains(i))
            .map(|i| {
                let p = &panel.probes[i].predictions;
                let gain = outcome
                    .conflicts
                    .iter()
                    .filter(|&&(a, b)| p[a] != p[b])
                    .count();
                (gain, std::cmp::Reverse(i))
            })
            .max();
        let done = outcome.passes() || plan.len() >= limit;
        log.push(Attempt {
            plan: plan.clone(),
            outcome,
        });
        if done {
            break;
        }
        match next {
            Some((gain, std::cmp::Reverse(i))) if gain > 0 => plan.push(i),
            _ => break,
        }
    }
    log
}

// Independent portfolios. The blind arm never reads failure or future data.
pub(super) fn portfolio(panel: &Panel, discovery: bool) -> Vec<Plan> {
    let mut all = BTreeSet::new();
    let n = panel.probes.len();
    for i in 0..n {
        let mut p = vec![];
        for j in 0..LIMIT.min(n) {
            p.push((i + j) % n);
            let mut sorted = p.clone();
            sorted.sort_unstable();
            all.insert(sorted);
        }
        if discovery {
            for attempt in refine(panel, vec![i], true, LIMIT) {
                let mut plan = attempt.plan;
                plan.sort_unstable();
                all.insert(plan);
            }
        }
    }
    all.into_iter().collect()
}

// Equal number of cases per method. At each position use the first other
// episode with a different reading, independent of the method's verdict.
pub(super) fn paired(panel: &Panel, start: usize, len: usize) -> Value {
    let plan = (start..start + len).collect::<Plan>();
    let mut correct = 0;
    let mut ties = 0;
    let mut trials = 0;
    for (id, row) in panel.readings.iter().enumerate() {
        for &p in &plan {
            let Some(other) = panel.readings.iter().find(|r| r[p] != row[p]) else {
                continue;
            };
            let mut readings = plan.iter().map(|&j| row[j].clone()).collect::<Vec<_>>();
            readings[p - start] = other[p].clone();
            let winners = nearest(&panel.probes, &plan, &readings);
            trials += 1;
            ties += usize::from(winners.len() > 1);
            correct += usize::from(
                winners.len() == 1
                    && panel
                        .future
                        .iter()
                        .enumerate()
                        .all(|(i, q)| q.predictions[winners[0]] == panel.answers[id][i]),
            );
        }
    }
    json!({"trials":trials,"correct":correct,"ties":ties})
}
