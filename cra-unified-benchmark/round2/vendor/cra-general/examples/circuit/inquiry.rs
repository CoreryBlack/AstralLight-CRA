use super::{
    address::{World, test},
    *,
};
use cra_general::reversible::fold::circuit::{
    address::Address,
    inquiry::{Choice, Initiative},
};
const F: &str = "experiments/runs/cra-address-v1/final/F";
// Train on downstream performance alone: no binding labels, preferred
// questions, evidence gain target or reference query sequence.
fn outcome(agent: &Initiative, net: &Reader, seed: u64) -> R<(usize, usize)> {
    let mut rng = SplitMix64::new(seed);
    let (mut hits, mut cost) = (0, 0);
    for j in 0..12 {
        let n = [3, 5][j % 2];
        let w = World::new(&mut rng, n);
        let mut s = agent.start(net, n, rng.next_u64(), 16)?;
        while let Some(q) = s.ask(Choice::Learned)? {
            s.observe(w.answer(q.cue, &q.input))?;
            cost += 1;
        }
        let b = s.binding();
        for k in 0..12 {
            let x: Vec<_> = (0..n).map(|_| draw(&mut rng, -7, 15) as f64).collect();
            let y = w.answer(k % 3, &x);
            let input: Vec<_> = x.into_iter().map(|v| Some([v, 1.])).collect();
            hits += usize::from(same(agent.model.tick(net, &b, k % 3, &input), y as i64));
        }
    }
    Ok((hits, cost))
}
fn train(dir: &Path, seed: u64) -> R<()> {
    fs::create_dir_all(dir)?;
    let f: Fold = serde_json::from_slice(&fs::read(format!("{F}/fold-{seed}.json"))?)?;
    let prev = Trainer::load_checkpoint(format!("{F}/state-{seed}.ckpt"))?;
    let (model, old) = Address::unpack(&f, prev.model())?;
    let net = f.compile(&old)?;
    let mut agent = Initiative {
        model,
        weights: [0.; 4],
    };
    let mut rng = SplitMix64::new(seed + 173115);
    let mut updates = vec![];
    for ix in 0..160 {
        let mut proposal = agent.clone();
        // A purely local mutation can get trapped at a positive bias:
        // no small change beats the parent if both spend the full budget.
        let global = ix % 4 == 0;
        if global {
            proposal.weights = [0.; 4];
        }
        let scale = if global || ix < 32 { 1. } else { 0.25 };
        for w in &mut proposal.weights {
            *w += scale * (rng.next_u64() as f64 / u64::MAX as f64 * 2. - 1.);
        }
        let world_seed = rng.next_u64();
        let old_score = outcome(&agent, &net, world_seed)?;
        let new_score = outcome(&proposal, &net, world_seed)?;
        let utility = |(hits, cost): (usize, usize)| hits as i64 * 20 - cost as i64;
        if utility(new_score) > utility(old_score) {
            agent = proposal;
        }
        updates.push((ix, old_score, new_score, agent.weights));
    }
    let packed = agent.pack(&f, &old)?;
    assert_eq!(
        packed
            .weights()
            .iter()
            .map(|(_, w)| w.numel())
            .sum::<usize>(),
        8478
    );
    let (check, _) = Initiative::unpack(&f, &packed)?;
    assert_eq!(check, agent);
    Trainer::new(packed, *prev.config())?
        .save_checkpoint(dir.join(format!("state-{seed}.ckpt")))?;
    fs::copy(
        format!("{F}/fold-{seed}.json"),
        dir.join(format!("fold-{seed}.json")),
    )?;
    save(&dir.join(format!("train-{seed}.json")), json!(updates))
}
fn evaluate(dir: &Path, seed: u64, offset: u64) -> R<Vec<Value>> {
    let f: Fold = serde_json::from_slice(&fs::read(dir.join(format!("fold-{seed}.json")))?)?;
    let t = Trainer::load_checkpoint(dir.join(format!("state-{seed}.ckpt")))?;
    let (agent, m) = Initiative::unpack(&f, t.model())?;
    let net = f.compile(&m)?;
    Trainer::new(m.clone(), *t.config())?.save_checkpoint(dir.join(format!("fold-{seed}.ckpt")))?;
    let mut rng = SplitMix64::new(seed + 1121234 + offset);
    let mut rows = vec![];
    for n in [3, 5, 8, 16, 32] {
        for ix in 0..24 {
            let world = World::new(&mut rng, n);
            let start = rng.next_u64();
            let draw = rng.next_u64();
            let cap = 24;
            let mut arms = json!({});
            let mut used = cap;
            for (name, mode, limit) in [
                ("G", Choice::Learned, cap),
                ("random", Choice::Random, 0),
                ("reverse", Choice::Reverse, 0),
                ("disagree", Choice::Disagreement, cap),
                ("random_cap", Choice::Random, cap),
                ("zero", Choice::Learned, cap),
                ("variance", Choice::Learned, cap),
                ("no_variance", Choice::Learned, cap),
                ("no_feedback", Choice::Learned, cap),
                ("wrong", Choice::Learned, cap),
            ] {
                let mut model = agent.clone();
                if name == "zero" {
                    model.weights = [0.; 4]
                }
                if name == "variance" {
                    model.weights[1] = 0.;
                    model.weights[2] = 0.;
                }
                if name == "no_variance" {
                    model.weights[3] = 0.;
                }
                let mut session =
                    model.start(&net, n, start, if limit == 0 { used } else { limit })?;
                let mut transcript = vec![];
                if name != "no_feedback" {
                    while let Some(q) = session.ask(mode)? {
                        let y = world.answer(
                            if name == "wrong" {
                                (q.cue + 1) % 3
                            } else {
                                q.cue
                            },
                            &q.input,
                        );
                        session.observe(y)?;
                        transcript.push((q, y));
                    }
                }
                if name == "G" {
                    used = transcript.len();
                    if ix == 0
                        && session.binding().objects.iter().all(Option::is_some)
                        && session.binding().methods.iter().all(Option::is_some)
                    {
                        let bound = agent.consolidate(&f, &m, &session)?;
                        Trainer::new(bound, *t.config())?
                            .save_checkpoint(dir.join(format!("bound-{seed}-{n}.ckpt")))?;
                    }
                }
                let b = session.binding();
                let mut stats = test(&model.model, &net, &b, &world, draw);
                stats["calls"] = json!(transcript.len());
                stats["scores"] = json!(session.evaluated);
                stats["expanded"] = json!(session.expanded);
                if ix == 0 && name == "G" {
                    stats["trace"] = json!(transcript)
                }
                arms[name] = stats;
            }
            let mut count = 0;
            let e = agent.model.probe(&net, n, |c, x| {
                count += 1;
                world.answer(c, x)
            })?;
            let mut base = test(&agent.model, &net, &agent.model.bind(&e), &world, draw);
            base["calls"] = json!(count);
            arms["F"] = base;
            rows.push(json!({"seed":seed,"n":n,"ix":ix,"weights":agent.weights,"arms":arms}));
        }
    }
    Ok(rows)
}
// Separate process. No train logs, prior snapshots, probe callback or
// reference binding supplied to inference. New test values in the same world.
fn recall(dir: &Path, seed: u64, renew: bool) -> R<Vec<Value>> {
    let f: Fold = serde_json::from_slice(&fs::read(dir.join(format!("fold-{seed}.json")))?)?;
    let mut rng = SplitMix64::new(seed + 1121234 + 419000);
    let mut rows = vec![];
    for n in [3, 5, 8, 16, 32] {
        for ix in 0..24 {
            let world = World::new(&mut rng, n);
            let _ = rng.next_u64();
            let draw = rng.next_u64();
            if ix != 0 {
                continue;
            }
            let t = Trainer::load_checkpoint(dir.join(format!("bound-{seed}-{n}.ckpt")))?;
            let (agent, m, b) = Initiative::recall(&f, t.model(), n)?;
            assert!(Initiative::recall(&f, t.model(), n + 1).is_err());
            let net = f.compile(&m)?;
            let stats = test(&agent.model, &net, &b, &world, draw.wrapping_add(71300));
            let changed = World::new(&mut SplitMix64::new(draw), n);
            let stale = test(&agent.model, &net, &b, &changed, draw.wrapping_add(71300));
            if renew {
                // Same monitor in both worlds. Only a real failed prediction
                // starts a new session. No hidden environment-switch label.
                let mut record = json!({"seed":seed,"n":n});
                for (key, env) in [("same", &world), ("changed", &changed)] {
                    let mut live = SplitMix64::new(draw.wrapping_add(730000));
                    let mut seen = 0;
                    let mut queries = 0;
                    let mut new_binding = None;
                    for j in 0..12 {
                        let x: Vec<_> = (0..n)
                            .map(|_| (live.next_u64() % 37) as f64 - 18.)
                            .collect();
                        let input: Vec<_> = x.iter().map(|&v| Some([v, 1.])).collect();
                        let predicted = agent.model.tick(&net, &b, j % 3, &input);
                        let feedback = env.answer(j % 3, &x);
                        seen += 1;
                        if !same(predicted, feedback as i64) {
                            let mut s = agent.start(&net, n, live.next_u64(), 24)?;
                            while let Some(q) = s.ask(Choice::Learned)? {
                                s.observe(env.answer(q.cue, &q.input))?;
                                queries += 1;
                            }
                            new_binding = Some(s.binding());
                            break;
                        }
                    }
                    let checked = test(
                        &agent.model,
                        &net,
                        new_binding.as_ref().unwrap_or(&b),
                        env,
                        draw.wrapping_add(71300),
                    );
                    record[key] =
                        json!({"seen":seen,"queries":queries,"complete":checked["complete"]});
                }
                rows.push(record)
            } else {
                rows.push(json!({"seed":seed,"n":n,"same":stats,"changed":stale}));
            }
        }
    }
    Ok(rows)
}
pub(super) fn run(root: &Path, mode: &str) -> R<()> {
    let dir = root.join("G");
    let mut rows = vec![];
    for seed in SEEDS {
        match mode {
            "inquiry-train" => train(&dir, seed)?,
            "inquiry-recall" | "inquiry-renew" => {
                rows.extend(recall(&dir, seed, mode == "inquiry-renew")?)
            }
            "inquiry-eval" | "inquiry-pilot" => rows.extend(evaluate(
                &dir,
                seed,
                if mode == "inquiry-pilot" { 0 } else { 419000 },
            )?),
            _ => return Err("invalid mode".into()),
        }
    }
    if !rows.is_empty() {
        save(
            &root.join(if mode == "inquiry-renew" {
                "renew.json"
            } else if mode == "inquiry-recall" {
                "recall.json"
            } else {
                "inquiry.json"
            }),
            json!(rows),
        )?
    }
    Ok(())
}
