//! Cross-window comparison restricted to the observer's own history.
use super::*;
use state::State;

struct Trial {
    now: State,
    later: [Option<usize>; 2],
}
fn history(dir: &Path) -> Fallible<Vec<Trial>> {
    let bank: Vec<Prior> = policy::read(&dir.join("bank.json"))?;
    let mut past = vec![];
    for line in BufReader::new(fs::File::open(dir.join("past.jsonl"))?).lines() {
        let p: learn::Past = serde_json::from_str(&line?)?;
        past.push(Trial {
            now: State::new(&bank, &p.real),
            later: [0, 8].map(|i| State::new(&bank, &p.later[i..i + 8]).winner()),
        });
    }
    if past.len() != PHASE * 4 {
        return Err("incomplete history".into());
    }
    Ok(past)
}
const NAMES: [&str; 10] = [
    "leader_ratio",
    "leader_share",
    "leader_over_median",
    "leader_z",
    "concentration",
    "entropy",
    "incorrect",
    "absolute_error_log",
    "error_change",
    "relative_energy_log",
];
fn describe(s: &State) -> [f64; 10] {
    let a = s.scores[s.order[0]];
    let b = s.scores[s.order[1]];
    let med = (s.scores[s.order[15]] + s.scores[s.order[16]]) / 2.;
    let mean = s.scores.iter().sum::<f64>() / 32.;
    let sd = (s.scores.iter().map(|x| (x - mean).powi(2)).sum::<f64>() / 32.).sqrt();
    [
        a / b.max(1e-15),
        s.v[4],
        a / med.max(1e-15),
        (a - mean) / sd.max(1e-15),
        s.v[7],
        s.v[6],
        s.v[10],
        s.v[13],
        s.v[14],
        s.v[17],
    ]
}
fn stable(t: &Trial) -> Option<usize> {
    t.now.winner().filter(|&w| t.later == [Some(w); 2])
}
fn specific(j: usize, counts: &[usize; 32]) -> bool {
    counts[j] * counts.iter().sum::<usize>() < counts.iter().map(|n| n * n).sum::<usize>()
}
#[derive(Serialize, Deserialize, Debug)]
struct Rule {
    feature: usize,
    name: String,
    sign: f64,
    cut: f64,
    cautious: f64,
    fit_balanced: f64,
    positives: usize,
}
impl Rule {
    fn accepts(&self, s: &State, cautious: bool) -> bool {
        let cut = if cautious { self.cautious } else { self.cut };
        s.winner().is_some() && self.sign * describe(s)[self.feature] >= cut
    }
}
// Strict percentile cutoff, including negative and signed-zero thresholds.
// Equivalent to next_up on finite inputs, available on the workspace MSRV.
fn strictly_above(x: f64) -> f64 {
    assert!(x.is_finite());
    if x == 0.0 {
        f64::from_bits(1)
    } else if x > 0.0 {
        f64::from_bits(x.to_bits() + 1)
    } else {
        f64::from_bits(x.to_bits() - 1)
    }
}
fn fit(past: &[Trial], adjust: bool) -> Rule {
    let mut counts = [[0usize; 32]; 2];
    for (i, t) in past.iter().enumerate() {
        if let Some(j) = stable(t) {
            counts[i / 6 % 2][j] += 1;
        }
    }
    let data = past
        .iter()
        .enumerate()
        .map(|(i, t)| {
            let y = stable(t).is_some_and(|j| !adjust || specific(j, &counts[1 - i / 6 % 2]));
            (describe(&t.now), y)
        })
        .collect::<Vec<_>>();
    let p = data.iter().filter(|t| t.1).count();
    let n = data.len() - p;
    let mut rule = Rule {
        feature: 0,
        name: "abstain".into(),
        sign: 1.,
        cut: f64::MAX,
        cautious: f64::MAX,
        fit_balanced: 0.5,
        positives: p,
    };
    if p == 0 || n == 0 {
        return rule;
    }
    let mut best = (p * n, 0);
    for (k, name) in NAMES.iter().enumerate() {
        for sign in [1., -1.] {
            let mut sorted = data
                .iter()
                .map(|(x, y)| (x[k] * sign, *y))
                .collect::<Vec<_>>();
            sorted.sort_by(|a, b| a.0.total_cmp(&b.0));
            let negative = sorted
                .iter()
                .filter(|x| !x.1)
                .map(|x| x.0)
                .collect::<Vec<_>>();
            let tail = strictly_above(negative[(95 * n).div_ceil(100) - 1]);
            let (mut tp, mut tn) = (p, 0);
            for i in 0..sorted.len() - 1 {
                if sorted[i].1 {
                    tp -= 1;
                } else {
                    tn += 1;
                }
                if sorted[i].0 == sorted[i + 1].0 {
                    continue;
                }
                let quality = (tp * n + tn * p, tn);
                if quality > best && quality.0 > p * n {
                    best = quality;
                    let cut = (sorted[i].0 + sorted[i + 1].0) * 0.5;
                    rule = Rule {
                        feature: k,
                        name: name.to_string(),
                        sign,
                        cut,
                        cautious: cut.max(tail),
                        fit_balanced: quality.0 as f64 / (2 * p * n) as f64,
                        positives: p,
                    };
                }
            }
        }
    }
    rule
}
fn rules(past: &[Trial]) -> Vec<[Rule; 2]> {
    (1..=4)
        .map(|phase| [false, true].map(|a| fit(&past[..phase * PHASE], a)))
        .collect()
}
pub(in super::super) fn criteria(dir: &Path) -> Fallible<()> {
    let past = history(dir)?;
    let mut count = [0; 32];
    for t in &past {
        if let Some(j) = stable(t) {
            count[j] += 1;
        }
    }
    println!(
        "{}",
        serde_json::to_string_pretty(&json!({"agreement_counts":count,"rules":rules(&past)}))?
    );
    Ok(())
}

#[derive(Serialize, Deserialize, Debug)]
struct Verdict {
    digest: String,
    // consistency, specificity, cautious specificity, first-phase specificity
    answer: Vec<[bool; 4]>,
}
fn reconstruct(dir: &Path) -> Fallible<Vec<Verdict>> {
    let rules = rules(&history(dir)?);
    let bank: Vec<Prior> = policy::read(&dir.join("bank.json"))?;
    let mut out = vec![];
    for line in BufReader::new(fs::File::open(dir.join("decisions.jsonl"))?).lines() {
        let bytes = line?;
        let c: Commit = serde_json::from_str(&bytes)?;
        let mut answer = vec![];
        for choice in &c.choices {
            let selected = c.ids[..2]
                .iter()
                .copied()
                .chain(choice.levels.iter().filter_map(|x| x.chosen))
                .map(|id| {
                    c.outcomes
                        .iter()
                        .find(|o| o.id == id)
                        .cloned()
                        .ok_or("missing response")
                })
                .collect::<Result<Vec<_>, _>>()?;
            let state = State::new(&bank, &selected);
            if state.order != choice.levels[6].ranking {
                return Err("ranking changed".into());
            }
            answer.push([
                rules[3][0].accepts(&state, false),
                rules[3][1].accepts(&state, false),
                rules[3][1].accepts(&state, true),
                rules[0][1].accepts(&state, false),
            ]);
        }
        out.push(Verdict {
            digest: hash(bytes.as_bytes()),
            answer,
        });
    }
    Ok(out)
}
pub(in super::super) fn decide(dir: &Path) -> Fallible<()> {
    let w = std::io::stdout();
    let mut out = w.lock();
    for v in reconstruct(dir)? {
        send(&mut out, &v)?;
    }
    Ok(())
}
pub(in super::super) fn check(root: &Path) -> Fallible<()> {
    let mut values = vec![];
    for seed in [11, 23, 37] {
        let dir = root.join(seed.to_string());
        let replay = reconstruct(&dir)?;
        let mut bytes = vec![];
        for v in &replay {
            send(&mut bytes, v)?;
        }
        if fs::read(dir.join("verdicts.jsonl"))? != bytes {
            return Err("verdict replay differs".into());
        }
        values.extend(replay);
    }
    let mut cases = load_cases(root)?;
    if values.len() != cases.len() {
        return Err("incomplete verdicts".into());
    }
    let mut result = json!({});
    for (i, k) in [
        "original",
        "agreement",
        "specific",
        "cautious",
        "phase1_specific",
    ]
    .iter()
    .enumerate()
    {
        for (c, v) in cases.iter_mut().zip(&values) {
            if c.key.digest != v.digest {
                return Err("wrong case".into());
            }
            if i > 0 {
                for (p, decisions) in c.c.choices.iter_mut().zip(&v.answer) {
                    p.enough = decisions[i - 1];
                }
            }
        }
        let mut groups = vec![];
        for cond in [
            "damage",
            "weak",
            "strong",
            "growth",
            "still",
            "improved",
            "hard_growth",
            "silent",
        ] {
            groups.push((
                cond.to_string(),
                cases
                    .iter()
                    .filter(|c| match cond {
                        "damage" => fault(c),
                        "improved" => c.key.condition == "growth" && c.key.growth,
                        "hard_growth" => c.key.condition == "growth" && c.key.hard,
                        "silent" => fault(c) && c.key.silent,
                        _ => c.key.condition == cond,
                    })
                    .collect::<Vec<_>>(),
            ));
        }
        for seed in [11, 23, 37] {
            for damage in [true, false] {
                let key = if damage { "damage" } else { "growth" };
                groups.push((
                    format!("{seed}_{key}"),
                    cases
                        .iter()
                        .filter(|c| {
                            c.key.seed == seed
                                && (if damage {
                                    fault(c)
                                } else {
                                    c.key.condition == "growth"
                                })
                        })
                        .collect(),
                ));
            }
        }
        for (key, rows) in groups {
            for (name, methods) in [("learned", 0..1), ("random", 4..9)] {
                let v = metrics(&rows, methods, 6);
                result[*k][name][&key] =
                    json!({"windows":v["windows"],"draws":v["draws"],"decision":v["decision"]});
            }
        }
    }
    println!("{}", serde_json::to_string_pretty(&result)?);
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn percentile_boundary_is_strict_for_both_signs() {
        assert_eq!(strictly_above(-0.0).to_bits(), 1);
        assert_eq!(strictly_above(0.0).to_bits(), 1);
        assert_eq!(strictly_above(1.0), 1.0 + f64::EPSILON);
        assert_eq!(strictly_above(-1.0), -1.0 + f64::EPSILON / 2.0);
    }
    #[test]
    fn chance_agreement_is_not_unique_evidence() {
        let mut freq = [1; 32];
        assert!(!specific(3, &freq));
        freq[3] = 90;
        assert!(!specific(3, &freq));
        assert!(specific(17, &freq));
        assert!(!specific(2, &[0; 32]));
    }
    #[test]
    fn single_class_or_tied_state_cannot_authorize_a_name() {
        let mut s = State {
            scores: [1.; 32],
            order: (0..32).collect(),
            v: vec![0.; 18],
        };
        s.scores[0] = 2.;
        let batch = [Trial {
            now: s,
            later: [Some(0); 2],
        }];
        let mut rule = fit(&batch, false);
        assert!(!rule.accepts(&batch[0].now, false));
        let mut tie = batch.into_iter().next().unwrap().now;
        tie.scores[1] = tie.scores[0];
        rule.cut = 0.;
        assert!(!rule.accepts(&tie, false));
    }
}
