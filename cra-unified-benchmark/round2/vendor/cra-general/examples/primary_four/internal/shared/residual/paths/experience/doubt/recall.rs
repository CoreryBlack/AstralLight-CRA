//! Delayed feedback and episodic retrieval. Fit, predict and reveal are separate processes.
use super::*;
use trial::{Arm, Trial};
type Vector = [f64; 10];
#[derive(Serialize, Deserialize, Clone)]
struct Cue {
    anchor: usize,
    other: usize,
    x: Vector,
    conflict: bool,
}
#[derive(Serialize, Deserialize)]
struct Episode {
    index: usize,
    cue: Cue,
    after: [Vector; 2],
    gain: [f64; 2],
    keep: [f64; 2],
    unresolved: bool,
}
#[derive(Serialize, Deserialize)]
struct Decision {
    route: usize,
    question: usize,
    anchor: usize,
    last: usize,
    pick: usize,
    name: Option<usize>,
    advantage: f64,
    retention: f64,
    recalled: Vec<usize>,
    pending: usize,
}
const MODES: [&str; 9] = [
    "memory",
    "no_evidence",
    "mispaired",
    "no_memory",
    "challenge",
    "always_keep",
    "no_pending",
    "masked",
    "follow_last",
];
fn inputs(bank: &[Prior], model: &study::Model, obs: &[Observation]) -> Cue {
    let mut leaders = vec![];
    let mut votes = [0.; 32];
    for k in 2..4 {
        let s = State::new(bank, &obs[..k]);
        leaders.push(s.order[0]);
        let v = model.view.measure(bank, &obs[..k]);
        let plan = probe::Plan::new(
            bank,
            &obs[..k],
            &s,
            &v,
            model.noise,
            study::streak(&leaders),
        );
        let test = plan.propose(obs[k].id).0;
        let z = test.observe(&obs[k]).unwrap().tanh();
        votes[test.axes[0]] -= z;
        votes[test.axes[1]] += z;
    }
    let s = State::new(bank, obs);
    let v = model.view.measure(bank, obs);
    let anchor = v.order[0];
    let other = if anchor == s.order[0] {
        v.order[1]
    } else {
        s.order[0]
    };
    let changed = leaders.iter().any(|&j| j != anchor);
    Cue {
        anchor,
        other,
        conflict: changed || s.order[0] != anchor || votes[anchor] < 0.,
        x: [
            v.gap().tanh(),
            s.v[3].tanh(),
            f64::from(s.order[0] != anchor),
            f64::from(changed),
            s.v[10],
            s.v[14].tanh(),
            votes[anchor] / 2.,
            votes[other] / 2.,
            0.,
            0.,
        ],
    }
}
fn final_features(c: &Cue, arm: &Arm) -> Vector {
    let last = &arm.levels[4];
    let mut x = c.x;
    x[8] = last.gap.tanh();
    let mut z = 0.;
    for (q, v) in arm.proposals.iter().zip(&arm.evidence) {
        let [i, j] = q.test.unwrap().axes;
        let direction = |k| f64::from(j == k) - f64::from(i == k);
        z += v.tanh() * (direction(c.anchor) - direction(last.rank[0]));
    }
    x[9] = z / 4.;
    x
}
// Label-free consequence. Rank support is delayed until further measurements
// have been completed. No review-arm data is available to the decision code.
fn remember(index: usize, cue: Cue, t: &Trial) -> Episode {
    let panels = &t.arms[6..9];
    let support = |j| {
        panels
            .iter()
            .map(|a| {
                let l = &a.levels[4];
                if l.gap == 0. {
                    0.
                } else {
                    1. / (l.rank.iter().position(|&k| k == j).unwrap() + 1) as f64
                }
            })
            .sum::<f64>()
            / 3.
    };
    let routes = [&t.arms[0], &t.arms[4]];
    let after = routes.map(|a| final_features(&cue, a));
    let keep = routes.map(|a| support(cue.anchor) - support(a.levels[4].rank[0]));
    let gain = routes.map(|a| {
        let ok = a
            .proposals
            .iter()
            .filter(|p| {
                t.outcomes
                    .iter()
                    .any(|o| o.id == p.id && o.emitted == Some(o.feedback))
            })
            .count();
        support(a.levels[4].rank[0]) + 0.05 * ok as f64 / 4.
    });
    let unresolved = panels
        .iter()
        .any(|p| p.levels[4].rank[0] != panels[0].levels[4].rank[0]);
    Episode {
        index,
        cue,
        after,
        gain,
        keep,
        unresolved,
    }
}
fn distance(x: &Vector, y: &Vector, mask: bool) -> f64 {
    (0..10)
        .filter(|i| !mask || !matches!(i, 6 | 7 | 9))
        .map(|i| (x[i] - y[i]).powi(2))
        .sum()
}
fn neighbors<'a>(
    memory: &'a [Episode],
    cue: &Cue,
    x: &Vector,
    route: Option<usize>,
    mode: &str,
) -> Vec<(&'a Episode, f64)> {
    let mut scored = memory
        .iter()
        .filter(|e| mode != "no_pending" || !e.unresolved)
        .filter(|e| mode != "masked" || e.cue.x[2] > 0. || e.cue.x[3] > 0.)
        .map(|e| {
            let y = route.map_or(&e.cue.x, |r| &e.after[r]);
            let d = distance(x, y, matches!(mode, "no_evidence" | "masked"))
                + f64::from(cue.anchor != e.cue.anchor)
                + 0.5 * f64::from(cue.other != e.cue.other);
            (e, d)
        })
        .collect::<Vec<_>>();
    scored.sort_by(|a, b| a.1.total_cmp(&b.1));
    scored.truncate(16);
    scored
}
fn estimate(
    items: &[(&Episode, f64)],
    memory: &[Episode],
    mode: &str,
    route: Option<usize>,
) -> f64 {
    let (mut sum, mut total) = (0., 0.);
    for &(e, d) in items {
        let consequence = if mode == "mispaired" {
            &memory[(e.index + 137) % memory.len()]
        } else {
            e
        };
        let w = 1. / (0.1 + d);
        sum += w * route.map_or(consequence.gain[1] - consequence.gain[0], |i| {
            consequence.keep[i]
        });
        total += w;
    }
    sum / total.max(1e-12)
}
fn choose<'a>(
    gates: Gates,
    memory: &[Episode],
    cue: &Cue,
    mode: &str,
    fetch: impl FnOnce(usize) -> &'a Arm,
) -> Decision {
    let use_memory = matches!(
        mode,
        "memory" | "no_evidence" | "mispaired" | "no_pending" | "follow_last"
    ) && cue.conflict
        || mode == "masked" && (cue.x[2] > 0. || cue.x[3] > 0.);
    let earlier = if use_memory {
        neighbors(memory, cue, &cue.x, None, mode)
    } else {
        vec![]
    };
    let advantage = estimate(&earlier, memory, mode, None);
    let route = usize::from(mode == "challenge" || advantage > 0. && advantage >= gates.route);
    let a = fetch(route);
    let last = a.levels[4].rank[0];
    let later = if use_memory && last != cue.anchor {
        neighbors(memory, cue, &final_features(cue, a), Some(route), mode)
    } else {
        vec![]
    };
    let retention = estimate(&later, memory, mode, Some(route));
    let pick = if mode == "always_keep"
        || (retention > 0. && retention >= gates.keep && mode != "follow_last")
    {
        cue.anchor
    } else {
        last
    };
    let name = (a.levels[4].accept && pick == last).then_some(pick);
    let recalled = earlier
        .iter()
        .chain(&later)
        .map(|t| t.0.index)
        .collect::<BTreeSet<_>>()
        .into_iter()
        .collect::<Vec<_>>();
    let pending = recalled.iter().filter(|&&i| memory[i].unresolved).count();
    Decision {
        route,
        question: a.proposals[0].id,
        anchor: cue.anchor,
        last,
        pick,
        name,
        advantage,
        retention,
        recalled,
        pending,
    }
}
#[path = "revisit.rs"]
mod revisit;
pub(super) fn run(args: &[String]) -> Fallible<()> {
    if let [cmd, rest @ ..] = args {
        if cmd == "revisit" {
            return revisit::run(rest);
        }
    }
    let [op, root, seed] = args else {
        return Err("recall fit|predict|score ROOT SEED".into());
    };
    let root = Path::new(root);
    if op == "score" || op == "final" {
        return reveal(root, seed, op == "final");
    }
    let bank: Vec<Prior> = policy::read(&root.join("history").join(seed).join("bank.json"))?;
    let model: study::Model = policy::read(&root.join("models").join(seed).join("stage4.json"))?;
    let fit = op == "fit";
    let dir = root.join(if fit { "past" } else { "blind" }).join(seed);
    let mut memory = if fit {
        vec![]
    } else {
        lines::<Episode>(&root.join("past").join(seed).join("memory.jsonl"))?
    };
    let calibrated = op == "calibrated";
    let gates = if calibrated {
        let split: usize = policy::read(&root.join("past").join(seed).join("boundary.json"))?;
        let g = calibrate(&memory, split);
        save(&dir.join("gates.json"), &g)?;
        g
    } else {
        Gates::default()
    };
    let mut output = BufWriter::new(fs::File::create_new(dir.join(if fit {
        "memory.jsonl"
    } else {
        "choices.jsonl"
    }))?);
    for (i, line) in BufReader::new(fs::File::open(dir.join("trials.jsonl"))?)
        .lines()
        .enumerate()
    {
        let line = line?;
        let t: Trial = serde_json::from_str(&line)?;
        if fit && i == 320 {
            save(&dir.join("boundary.json"), &memory.len())?;
        }
        let cue = inputs(&bank, &model, &t.outcomes[..4]);
        if fit {
            if cue.conflict {
                let e = remember(memory.len(), cue, &t);
                send(&mut output, &e)?;
                memory.push(e);
            }
        } else if op == "predict" || calibrated {
            let mut decisions = MODES
                .map(|mode| choose(gates, &memory, &cue, mode, |r| &t.arms[4 * r]))
                .into_iter()
                .collect::<Vec<_>>();
            if calibrated {
                decisions.push(choose(Gates::default(), &memory, &cue, "memory", |r| {
                    &t.arms[4 * r]
                }));
            }
            send(
                &mut output,
                &json!({"line":i,"digest":hash(line.as_bytes()),"decisions":decisions}),
            )?;
        } else {
            return Err("unknown operation".into());
        }
    }
    Ok(())
}
#[derive(Default, Serialize)]
struct Stats {
    n: usize,
    called: usize,
    with_pending: usize,
    challenge: usize,
    changes_vs_full: usize,
    question_changes: usize,
    rank_changes: usize,
    first: usize,
    right: usize,
    named: usize,
    confirmed: usize,
    saved: usize,
    spoiled: usize,
    veto: usize,
    veto_saved: usize,
    veto_harmed: usize,
    only_full: usize,
    only_control: usize,
}
impl Stats {
    fn add(&mut self, a: &Decision, full: &Decision, label: Option<usize>) {
        self.n += 1;
        self.called += usize::from(!a.recalled.is_empty());
        self.with_pending += usize::from(a.pending > 0);
        self.challenge += a.route;
        self.changes_vs_full += usize::from(a.route != full.route);
        self.question_changes += usize::from(a.question != full.question);
        self.rank_changes += usize::from(a.pick != full.pick);
        self.named += usize::from(a.name.is_some());
        if let Some(y) = label {
            self.first += usize::from(a.anchor == y);
            self.right += usize::from(a.pick == y);
            self.confirmed += usize::from(a.name == Some(y));
            self.saved += usize::from(a.anchor != y && a.pick == y);
            self.spoiled += usize::from(a.anchor == y && a.pick != y);
            self.veto += usize::from(a.last != a.pick);
            self.veto_saved += usize::from(a.last != y && a.pick == y);
            self.veto_harmed += usize::from(a.last == y && a.pick != y);
            self.only_full += usize::from(full.pick == y && a.pick != y);
            self.only_control += usize::from(full.pick != y && a.pick == y);
        }
    }
}
#[derive(Deserialize)]
struct Committed {
    line: usize,
    digest: String,
    decisions: Vec<Decision>,
}
fn reveal(root: &Path, seed: &str, calibrated: bool) -> Fallible<()> {
    let mut sums =
        std::collections::BTreeMap::<String, std::collections::BTreeMap<&str, Stats>>::new();
    let mut retention = json!({});
    let mut examples = json!({});
    for s in ["11", "23", "37"] {
        if s != seed && seed != "all" {
            continue;
        }
        let base = root.join("blind").join(s);
        let truths: Vec<environment::Truth> = lines(&base.join("truth.jsonl"))?;
        let choices: Vec<Committed> = lines(&base.join("choices.jsonl"))?;
        let memory: Vec<Episode> = lines(&root.join("past").join(s).join("memory.jsonl"))?;
        if truths.len() != 640 || choices.len() != 640 {
            return Err("incomplete test".into());
        }
        let mut used = BTreeSet::new();
        let mut n = 0;
        for (i, line) in BufReader::new(fs::File::open(base.join("trials.jsonl"))?)
            .lines()
            .enumerate()
        {
            let k = &truths[i].key;
            let c = &choices[i];
            if c.line != i
                || c.digest != k.digest
                || hash(line?.as_bytes()) != c.digest
                || c.decisions.len() != MODES.len() + usize::from(calibrated)
                || k.seed.to_string() != s
            {
                return Err("bad linkage".into());
            }
            let full = &c.decisions[0];
            used.extend(full.recalled.iter().copied());
            let damaged = matches!(k.condition.as_str(), "weak" | "strong" | "faint");
            let mut groups = vec![k.condition.clone(), "all".into()];
            if damaged {
                groups.push("damage".into());
            }
            if k.condition == "weak" {
                groups.extend([format!("weak_{s}"), format!("weak_wave{}", k.wave)]);
                if full.pending > 0 {
                    groups.push("weak_pending".into());
                }
                for (kind, yes) in [
                    ("protected", full.pick == k.row && full.last != k.row),
                    ("blocked", full.pick != k.row && full.last == k.row),
                    (
                        "evidence_helped",
                        full.pick == k.row && c.decisions[1].pick != k.row,
                    ),
                    (
                        "evidence_harmed",
                        full.pick != k.row && c.decisions[1].pick == k.row,
                    ),
                ] {
                    if yes && examples[kind].is_null() {
                        examples[kind] = json!({"seed":s,"line":i+1,"truth":k.row,"full":full,"masked_distance":c.decisions[1]});
                    }
                }
            }
            for group in groups {
                for (mode, a) in MODES.iter().chain([&"unrestricted"]).zip(&c.decisions) {
                    sums.entry(group.clone())
                        .or_default()
                        .entry(mode)
                        .or_default()
                        .add(a, full, damaged.then_some(k.row));
                }
            }
            n += 1;
        }
        if n != 640 {
            return Err("incomplete trials".into());
        }
        retention[s] = json!({"stored":memory.len(),"pending":memory.iter().filter(|a|a.unresolved).count(),
            "recalled":used.len(),"pending_recalled":used.iter().filter(|&&i|memory[i].unresolved).count()});
    }
    println!(
        "{}",
        serde_json::to_string_pretty(
            &json!({"groups":sums,"memory":retention,"examples":examples})
        )?
    );
    Ok(())
}

// Later actual consequences evaluate earlier memory suggestions. A threshold
// above every possible suggestion means no historical benefit was found.
#[derive(Clone, Copy, Default, Serialize)]
struct Gates {
    route: f64,
    keep: f64,
}
fn threshold(mut points: Vec<(f64, f64)>) -> f64 {
    points.retain(|(x, _)| *x > 0.);
    points.sort_by(|a, b| b.0.total_cmp(&a.0));
    let (mut cut, mut benefit, mut sum) = (1e6, 0., 0.);
    for (i, &(v, gain)) in points.iter().enumerate() {
        sum += gain;
        if points.get(i + 1).is_some_and(|t| t.0 == v) {
            continue;
        }
        if sum > benefit {
            benefit = sum;
            cut = v;
        }
    }
    cut
}
fn calibrate(memory: &[Episode], split: usize) -> Gates {
    let (base, later) = memory.split_at(split);
    let (mut route, mut keep) = (vec![], vec![]);
    for e in later {
        let near = neighbors(base, &e.cue, &e.cue.x, None, "memory");
        route.push((estimate(&near, base, "memory", None), e.gain[1] - e.gain[0]));
        for j in 0..2 {
            if e.keep[j] == 0. {
                continue;
            }
            let near = neighbors(base, &e.cue, &e.after[j], Some(j), "memory");
            keep.push((estimate(&near, base, "memory", Some(j)), e.keep[j]));
        }
    }
    Gates {
        route: threshold(route),
        keep: threshold(keep),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn tied_benefit_does_not_lower_the_gate() {
        assert_eq!(threshold(vec![(0.6, 1.), (0.2, 0.)]), 0.6);
        assert!(threshold(vec![(0.3, 1.), (0.3, -1.)]) > 1.);
        assert!(threshold(vec![]) > 1.);
    }
    #[test]
    fn remove_only_explicit_evidence() {
        let mut x = [0.; 10];
        x[6] = 1.;
        x[7] = -1.;
        x[9] = 2.;
        assert_eq!(distance(&x, &[0.; 10], true), 0.);
        assert_eq!(distance(&x, &[0.; 10], false), 6.);
        x[8] = 1.;
        assert_eq!(distance(&x, &[0.; 10], true), 1.);
    }
    #[test]
    fn pending_memory_can_change_a_suggestion() {
        let cue = Cue {
            anchor: 6,
            other: 2,
            x: [0.; 10],
            conflict: true,
        };
        let memory = [Episode {
            index: 0,
            cue: cue.clone(),
            after: [[0.; 10]; 2],
            gain: [0., 1.],
            keep: [0.; 2],
            unresolved: true,
        }];
        let with = neighbors(&memory, &cue, &cue.x, None, "memory");
        assert!(estimate(&with, &memory, "memory", None) > 0.);
        assert!(neighbors(&memory, &cue, &cue.x, None, "no_pending").is_empty());
    }
}
