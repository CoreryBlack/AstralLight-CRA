//! The observer has one read-only prior, no access to the current branch.
use super::*;
use probe::Test;

#[derive(Serialize, Deserialize)]
pub(super) struct PriorRule {
    feature: usize,
    sign: f64,
    cut: f64,
}
impl PriorRule {
    fn accepts(&self, s: &State) -> bool {
        let a = s.scores[s.order[0]];
        let b = s.scores[s.order[1]];
        let value = match self.feature {
            0 => a / b.max(1e-15),
            3 => {
                let m = s.scores.iter().sum::<f64>() / 32.;
                let sd = (s.scores.iter().map(|v| (v - m).powi(2)).sum::<f64>() / 32.).sqrt();
                (a - m) / sd.max(1e-15)
            }
            _ => unreachable!("only the frozen final V5.3 criteria are supported"),
        };
        s.winner().is_some() && value * self.sign >= self.cut
    }
}
pub(super) const ARMS: [&str; 9] = [
    "previous",
    "active",
    "history",
    "shuffled",
    "separation",
    "early",
    "uniform1",
    "uniform2",
    "uniform3",
];
#[derive(Serialize, Deserialize)]
pub(super) struct Agent {
    schedule: Option<arbitrate::Schedule>,
    pub bank: Vec<Prior>,
    previous: learn::Model,
    rule: PriorRule,
    early: study::Model,
    final_model: study::Model,
}
#[derive(Serialize, Deserialize)]
pub(super) struct Decision {
    pub old: Option<usize>,
    pub rank: Vec<usize>,
    pub gap: f64,
    pub old_accept: bool,
    pub accept: bool,
}
#[derive(Clone, Serialize, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub(super) struct Proposal {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub rule: Option<usize>,
    pub id: usize,
    pub test: Option<Test>,
    pub advantage: f64,
}
#[derive(Serialize, Deserialize)]
pub(super) struct Arm {
    pub levels: Vec<Decision>,
    pub evidence: Vec<f64>,
    pub proposals: Vec<Proposal>,
}
#[derive(Serialize, Deserialize)]
pub(super) struct Trial {
    pub ids: Vec<usize>,
    pub lottery: u64,
    pub outcomes: Vec<Observation>,
    pub leaders: Vec<Option<usize>>,
    pub arms: Vec<Arm>,
}
#[derive(Serialize, Deserialize)]
pub(super) struct Verdict {
    pub leaders: Vec<Option<usize>>,
    pub arms: Vec<Arm>,
}
impl Agent {
    pub fn open(history: &Path, models: &Path, second: bool) -> Fallible<Self> {
        Ok(Self {
            schedule: if second {
                Some(policy::read(&models.join("schedule.json"))?)
            } else {
                None
            },
            bank: policy::read(&history.join("bank.json"))?,
            rule: policy::read(&history.join("rule.json"))?,
            previous: policy::read(&history.join("phase-4.json"))?,
            early: policy::read(&models.join("stage1.json"))?,
            final_model: policy::read(&models.join("stage4.json"))?,
        })
    }
    fn incumbent_choice(&self, ids: &[usize], obs: &[Observation]) -> usize {
        learn::decide(
            &self.bank,
            ids,
            obs,
            Some(&self.previous),
            0,
            &mut SplitMix64::new(0),
        )
        .chosen
        .unwrap()
    }
    fn path(
        &self,
        start: &Start,
        common: &[Observation],
        leaders: &[Option<usize>],
        mode: usize,
        ask: &mut impl FnMut(&Proposal) -> Fallible<Observation>,
    ) -> Fallible<Arm> {
        let mut levels = vec![];
        let mut evidence = vec![];
        let mut proposals = vec![];
        let mut obs = common.to_vec();
        let mut past = leaders[..2]
            .iter()
            .map(|j| j.unwrap_or(32))
            .collect::<Vec<_>>();
        let model = if mode == 5 && self.schedule.is_none() {
            &self.early
        } else {
            &self.final_model
        };
        let mut rng = SplitMix64::new(start.lottery.wrapping_add(mode as u64));
        loop {
            let old = State::new(&self.bank, &obs);
            past.push(old.winner().unwrap_or(32));
            let view = model.view.measure(&self.bank, &obs);
            let accept = view.first().is_some() && view.gap() >= model.cut;
            levels.push(Decision {
                old: old.winner(),
                rank: view.order.to_vec(),
                gap: view.gap(),
                old_accept: self.rule.accepts(&old),
                accept,
            });
            if obs.len() == 8 {
                break;
            }
            let plan = probe::Plan::new(
                &self.bank,
                &obs,
                &old,
                &view,
                model.noise,
                study::streak(&past),
            );
            let available = start.ids[2..]
                .iter()
                .copied()
                .filter(|&id| !obs.iter().any(|o| o.id == id))
                .collect::<Vec<_>>();
            // Both batches use index 1 for the main policy. Keep the same
            // three random draws and readout for all arbitration comparisons.
            let rule = self.schedule.as_ref().and_then(|schedule| match mode {
                0 => Some(0),
                1 | 5 => {
                    let feedback = if mode == 5 { &[][..] } else { &evidence[..] };
                    Some(schedule.route(&arbitrate::context(
                        &old,
                        &view,
                        study::streak(&past),
                        feedback,
                    )))
                }
                2 => Some(1),
                3 => Some(2),
                4 => Some(3),
                _ => None,
            });
            let action = match rule {
                Some(0) => 0,
                Some(1) => 1,
                Some(2) => 9,
                Some(3) => 4,
                _ => mode,
            };
            let (test, advantage) = if action == 0 || mode >= 6 {
                let id = if action == 0 {
                    self.incumbent_choice(&start.ids, &obs)
                } else {
                    available[rng.next_u64() as usize % available.len()]
                };
                (plan.propose(id).0, 0.)
            } else {
                let scores = available
                    .iter()
                    .map(|&id| {
                        let (t, x) = plan.propose(id);
                        let score = match action {
                            2 => model.masked.apply(&x[..30]),
                            3 => model.shuffled.apply(&x),
                            4 => t.separation,
                            9 => plan.volume(id),
                            _ => model.policy.apply(&x),
                        };
                        (t, score)
                    })
                    .collect::<Vec<_>>();
                let &(best, v) = scores.iter().max_by(|a, b| a.1.total_cmp(&b.1)).unwrap();
                (
                    best,
                    v - scores.iter().map(|v| v.1).sum::<f64>() / scores.len() as f64,
                )
            };
            let p = Proposal {
                rule,
                id: test.id,
                test: Some(test),
                advantage,
            };
            let o = ask(&p)?;
            evidence.push(test.observe(&o)?);
            obs.push(o);
            proposals.push(p);
        }
        Ok(Arm {
            levels,
            evidence,
            proposals,
        })
    }
    fn predict(
        &self,
        start: &Start,
        mut ask: impl FnMut(&Proposal) -> Fallible<Observation>,
    ) -> Fallible<Verdict> {
        if start.ids.len() != 34
            || start.ids.iter().collect::<BTreeSet<_>>().len() != 34
            || start.initial[0].id != start.ids[0]
            || start.initial[1].id != start.ids[1]
        {
            return Err("invalid pool".into());
        }
        let mut obs = start.initial.to_vec();
        let mut leaders = vec![];
        for _ in 0..2 {
            let old = State::new(&self.bank, &obs);
            leaders.push(old.winner());
            let id = self.incumbent_choice(&start.ids, &obs);
            let o = ask(&Proposal {
                rule: None,
                id,
                test: None,
                advantage: 0.,
            })?;
            if o.id != id {
                return Err("mismatched start".into());
            }
            obs.push(o);
        }
        leaders.push(State::new(&self.bank, &obs).winner());
        let mut arms = vec![];
        for mode in 0..ARMS.len() {
            arms.push(self.path(start, &obs, &leaders, mode, &mut ask)?);
        }
        Ok(Verdict { leaders, arms })
    }
}
pub(super) fn stream() -> Fallible<()> {
    let mut r = std::io::stdin().lock();
    let mut w = std::io::stdout().lock();
    let agent: Agent = receive(&mut r)?;
    loop {
        let mut line = String::new();
        if r.read_line(&mut line)? == 0 {
            return Ok(());
        }
        let start: Start = serde_json::from_str(&line)?;
        let choices = agent.predict(&start, |p| {
            send(&mut w, p)?;
            receive(&mut r)
        })?;
        send(&mut w, &choices)?;
    }
}
pub(super) fn verify(root: &Path, seed: &str, second: bool) -> Fallible<()> {
    let src = root.join("history").join(seed);
    let models = root.join("models").join(seed);
    let agent = Agent::open(&src, &models, second)?;
    let history: Vec<learn::Past> = lines(&src.join("past.jsonl"))?;
    let used = history
        .iter()
        .flat_map(|p| p.ids.iter().copied().chain(p.later.iter().map(|o| o.id)))
        .collect::<BTreeSet<_>>();
    let mut count = 0;
    for line in BufReader::new(fs::File::open(
        root.join(if second { "repeat" } else { "blind" })
            .join(seed)
            .join("trials.jsonl"),
    )?)
    .lines()
    {
        let t: Trial = serde_json::from_str(&line?)?;
        if t.ids.iter().any(|id| used.contains(id)) {
            return Err("training overlap".into());
        }
        let mut receipts = BTreeSet::new();
        for o in &t.outcomes {
            if !receipts.insert(o.id)
                || !t.ids.contains(&o.id)
                || o.feedback != agent.bank[o.id].feedback
            {
                return Err("receipt mismatch".into());
            }
        }
        let start = Start {
            ids: t.ids,
            initial: [t.outcomes[0].clone(), t.outcomes[1].clone()],
            lottery: t.lottery,
        };
        let mut asked = BTreeSet::from([start.ids[0], start.ids[1]]);
        let result = agent.predict(&start, |p| {
            asked.insert(p.id);
            t.outcomes
                .iter()
                .find(|o| o.id == p.id)
                .cloned()
                .ok_or_else(|| "missing experiment".into())
        })?;
        if asked != receipts
            || serde_json::to_vec(&result)?
                != serde_json::to_vec(&Verdict {
                    leaders: t.leaders,
                    arms: t.arms,
                })?
        {
            return Err("predictions or choices differ".into());
        }
        count += 1;
    }
    if count != 640 {
        return Err("incomplete stream".into());
    }
    println!("{seed}: {count} blinded windows and all proposed contrasts reproduced");
    Ok(())
}
