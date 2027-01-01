//! Mac retired-instruction protocol. Training receives only whole examples
//! and outcomes. Stage and capture an observer's archive outside the learner.
use cra_general::{lm::working::EventBatch, train::ports::PairRule};
use cra_structure::{
    Any, Cost, ROWS, batches,
    discover::{
        Episode, Plastic, Query, evolution::Proposal, horizon::*, network::Graph, policy::Arm,
    },
    hash, put, resident,
};
use serde::Serialize;
use serde_json::{Value, json};
use std::{fs, path::Path};
const CAP: u64 = 48_000_000_000;
const F: usize = 2048;
const R: usize = 4;
const LR: f64 = 0.003;
const WARM: usize = 192;
const TRIAL: [usize; 4] = [8, 40, 48, 48];
const SETTLE: usize = 32;
fn pack(x: &impl Serialize) -> Vec<u8> {
    bincode::serialize(x).unwrap()
}
fn save(dir: &Path, key: &str, x: &impl Serialize) -> Any<String> {
    let b = serde_json::to_vec(x)?;
    put(dir.join(key), &b)?;
    Ok(hash(&b))
}
fn record(dir: &Path, key: &str, x: &impl Serialize) -> Any<String> {
    let b = pack(x);
    put(dir.join(key), &b)?;
    Ok(hash(&b))
}
fn see(q: &[Query], ans: &[u8], v: &mut Vec<Episode>, len: usize) {
    assert!(len >= v.len() && len <= q.len());
    for i in v.len()..len {
        v.push(Episode {
            query: q[i].clone(),
            observed: ans[4 * i..4 * i + 4].to_vec(),
        });
    }
}
fn view(items: &[Episode], direct: bool) -> Study<'_> {
    if direct {
        Study {
            labeled: items,
            table: Default::default(),
        }
    } else {
        Study::seen(items)
    }
}
fn task<'a>(xs: &'a [EventBatch], ys: &'a [i64], n: usize) -> Streams<'a> {
    Streams {
        input: &xs[..n],
        labels: &ys[..n * ROWS],
    }
}
fn old<'a>(q: &'a [Query], x: &'a [EventBatch], i: usize, j: usize) -> Inputs<'a> {
    Inputs {
        sequences: &q[i - 32..i],
        tasks: &x[j.saturating_sub(2)..j],
    }
}
fn replies<'a>(v: &'a [Episode], y: &'a [i64], i: usize, j: usize) -> Replies<'a> {
    Replies {
        sequences: &v[i - 32..i],
        tasks: &y[j.saturating_sub(2) * ROWS..j * ROWS],
    }
}
fn deploy<M: Learner>(
    dir: &Path,
    name: &str,
    m: &M,
    d: &Study,
    tf: &str,
    mut bill: Option<&mut Cost>,
) -> Any<Value> {
    let model = if let Some(b) = &mut bill {
        b.measure(|| m.build(d))
    } else {
        m.build(d)
    };
    let sizes = M::sizes(&model);
    let mut raw = tf.as_bytes().to_vec();
    raw.extend(pack(&model));
    assert!(raw.len() <= 32768 && sizes[0] + sizes[1] <= 2407);
    put(dir.join(format!("{name}.ckpt")), &raw)?;
    Ok(
        json!({"sizes":sizes,"hash":hash(&raw),"bytes":raw.len(),"clock":m.clocks(),"graph":m.topology(),"interaction":m.mixed(),"nodes_edges":m.footprint()}),
    )
}
fn selected(n: Option<usize>, step: usize, used: u64) -> usize {
    if let Some(last) = n {
        assert!(step <= last);
        return (last - step).min(8);
    }
    if used + 125_000_000 >= CAP {
        0
    } else if used + 700_000_000 >= CAP {
        1
    } else {
        8
    }
}

struct Run<'a> {
    dir: &'a Path,
    seed: u64,
    method: &'a str,
    kind: Policy,
    capital: &'a str,
    fixed: &'a str,
    late: bool,
    resume: Option<&'a Path>,
    criterion: cra_structure::discover::network::Objective,
    trial: [usize; 4],
    tape: bool,
    flip: Option<usize>,
    mixing: bool,
    arena: &'a str,
    joint: bool,
    decay: bool,
    tf: &'a str,
    direct: bool,
    force: Option<usize>,
    rule: PairRule,
}
fn run<M: Learner>(r: &Run, raw: &[Vec<u8>; 4]) -> Any<()> {
    let dir = r.dir;
    let seed = r.seed;
    let pol = r.kind;
    let timeline = if r.late {
        [256, 384, 512, 768, 1024]
    } else {
        [512, 640, 768, 896, 1024]
    };
    let times = if r.joint {
        [8, 14, 20, 26, 32]
    } else {
        [0, 8, 16, 24, 32]
    };
    let prefix = |done: usize| {
        let i = timeline[done];
        let j = times[done];
        [
            hash(&raw[0][..i * 10]),
            hash(&raw[1][..i * 4]),
            hash(&raw[2][..j / 2 * (2 + 11 * ROWS)]),
            hash(&raw[3][..j * ROWS]),
        ]
    };
    let mut cost = Cost::default();
    let [q, ans, x, y] = raw;
    let (qs, batch, labels, mut seen, mut m, pair) = cost.measure(|| -> Any<_> {
        let qs = Query::parse(q);
        let batch = batches(x)?;
        assert_eq!(
            (qs.len(), ans.len(), batch.len() * ROWS, y.len()),
            (1024, 4096, 512, 512)
        );
        let mut s = Vec::with_capacity(1024);
        see(&qs, ans, &mut s, timeline[0]);
        let mut shape = Arm::Locked.anchor().unwrap();
        shape.rule[0] = r.criterion;
        let pair = (r.arena != "New").then(|| Proposal::draw(shape, seed, 0));
        let origin = if r.arena == "Away" {
            pair.as_ref().unwrap().next
        } else {
            shape
        };
        let net = M::start(
            seed,
            (!r.direct).then(|| {
                let mut graph = Graph::new(origin, seed ^ 99435);
                // Unranked, fixed placements. Given prior information on the
                // data schedule, an experimenter can privilege a route here.
                if r.fixed != "None" {
                    assert!(pol == Policy::Free);
                    let first = qs[0].context as usize;
                    for n in 0..2 {
                        if r.fixed == "All" || (n == first) == (r.fixed == "First") {
                            graph.flip_interaction(n);
                        }
                    }
                }
                graph
            }),
        );
        Ok((
            qs,
            batch,
            y.iter().copied().map(i64::from).collect::<Vec<_>>(),
            s,
            net,
            pair,
        ))
    })?;
    let mut cursor = Cursor::default();
    let mut history = Journal::default();
    let mut rounds = vec![];
    let mut segments = vec![];
    let mut checkpoints = vec![];
    let mut max_image = 0;
    let mut max_evidence = 0;
    let mut max_pending = 0;
    let mut max_deploy = 0;
    let mut max_neural = 0;
    let mut track = |file: &Value| {
        max_deploy = max_deploy.max(file["bytes"].as_u64().unwrap());
        max_neural =
            max_neural.max(file["sizes"][0].as_u64().unwrap() + file["sizes"][1].as_u64().unwrap());
    };
    let warm = if r.joint { 320 } else { WARM };

    let initial = record(dir, "initial.state", &m.snapshot())?;
    let mut begin = 0;
    if let Some(file) = r.resume {
        assert!(r.force.is_some());
        let saved: Life<M::Image> = bincode::deserialize(&fs::read(file)?)?;
        begin = saved.after;
        assert!(begin > 0 && begin < R);
        (m, cursor, history) = saved.open::<M>(seed, r.method, pol, prefix(begin))?;
        see(&qs, ans, &mut seen, timeline[begin]);
    } else {
        let d = cost.measure(|| view(&seen, r.direct));
        let early = r.joint.then(|| task(&batch, &labels, 8));
        segments.push(
            cost.measure(|| cursor.learn(&mut m, Some(&d), early.as_ref(), warm, LR, r.rule))?,
        );
        let v = deploy(dir, "warm", &m, &d, r.tf, None)?;
        track(&v);
        checkpoints.push(v);
    }
    for step in begin..R {
        let path = dir.join(format!("r{step}"));
        fs::create_dir(&path)?;
        let begin_cost = cost.inst;
        let i = timeline[step];
        let end = timeline[step + 1];
        let j = times[step];
        let count_new = times[step + 1] - j;
        let old_i = if r.joint { timeline[0] - 32 * step } else { i };
        let old_j = if r.joint { 8 - 2 * step } else { j };
        assert_eq!(i, seen.len());
        let mut proposal = cost.measure(|| {
            pol.forks().then(|| {
                let active = m.topology().unwrap();
                if r.mixing {
                    Proposal::interaction(active, seed, step, &qs[i..end - 64])
                } else if let Some(pair) = &pair {
                    Proposal::opponent(active, seed, step, (pair.old, pair.next, pair.operation))
                } else {
                    Proposal::draw(active, seed, step)
                }
            })
        });
        let count = 1 + pol.forks() as usize;
        let mut states = Vec::new();
        let mut evidence_a = vec![];
        let mut states_a = vec![];
        let mut cur_a = vec![];
        let mut snaps = vec![];
        let mut losses = vec![];
        let mut first = vec![];
        let mut late = vec![];
        let mut follow = vec![];
        let anchor = old(&qs, &batch, old_i, old_j);
        let a = old(&qs, &batch, end - 32, j + count_new - 2);
        let b = old(&qs, &batch, end, j + count_new);
        let pre = cost.measure(|| view(&seen, r.direct));
        let base = cost.measure(|| m.snapshot());
        let base_hash = record(&path, "before.state", &base)?;
        max_image = max_image.max(pack(&base).len());
        let orig = cost.measure(|| anchor.predict(&M::open(m.build(&pre)).unwrap()))?;
        let solved = cost.measure(|| replies(&seen, &labels, old_i, old_j).hits(&orig));
        let anchorkey = save(&path, "anchor.json", &(&orig, &solved))?;
        drop(m);
        // Both brief forecasts are sealed *before* the new observations.
        for arm in 0..count {
            let mut z = cursor.clone();
            let (episode, s, trial) = cost.measure(|| -> Any<_> {
                let mut alt = M::resume(&base)?;
                if arm == 1 {
                    alt.edit(proposal.as_mut().unwrap());
                }
                let loss = z.learn(&mut alt, Some(&pre), None, r.trial[0], LR, r.rule)?;
                let y = a.probe(&alt, &pre, &anchor)?;
                Ok((y, alt.snapshot(), loss))
            })?;
            max_image = max_image.max(pack(&s).len());
            let key = record(&path, &format!("quick{arm}.state"), &s)?;
            first.push(key);
            states.push(s);
            losses.push(vec![trial]);
            cur_a.push(z);
            evidence_a.push(vec![episode]);
        }
        drop(base);
        drop(pre);
        let quick_end = cost.inst;
        cost.measure(|| see(&qs, ans, &mut seen, end - 64));
        let support = cost.measure(|| view(&seen, r.direct));
        let fresh = task(&batch, &labels, j + count_new - 4);
        for (arm, s) in states.into_iter().enumerate() {
            let mut z = cost.measure(|| M::resume(&s))?;
            let pos = &mut cur_a[arm];
            losses[arm].push(
                cost.measure(|| pos.learn(&mut z, Some(&support), None, r.trial[1], LR, r.rule))?,
            );
            evidence_a[arm].push(cost.measure(|| a.probe(&z, &support, &anchor))?);
            losses[arm].push(cost.measure(|| {
                pos.learn(&mut z, Some(&support), Some(&fresh), r.trial[2], LR, r.rule)
            })?);
            evidence_a[arm].push(cost.measure(|| a.probe(&z, &support, &anchor))?);
            let ck = deploy(&path, &format!("post{arm}"), &z, &support, r.tf, None)?;
            track(&ck);
            snaps.push(ck);
            let image = cost.measure(|| z.snapshot());
            late.push(record(&path, &format!("post{arm}.state"), &image)?);
            states_a.push(image);
        }
        assert_eq!(cur_a.first(), cur_a.last());
        max_pending = max_pending.max(pack(&evidence_a).len() + pack(&orig).len());
        let sealed_a = save(&path, "a.json", &evidence_a)?;
        let evidence_a: Vec<[Probe; 3]> = evidence_a
            .into_iter()
            .map(|x| x.try_into().unwrap())
            .collect();
        let decision = cost.measure(|| {
            see(&qs, ans, &mut seen, end - 32);
            let answers = Feedback {
                fresh: replies(&seen, &labels, end - 32, j + count_new - 2),
                old: replies(&seen, &labels, old_i, old_j),
                anchor: &solved,
            };
            let mut c = history.commit(pol, proposal, &evidence_a, &answers);
            // Separate, fully billed causal replay. Invert exactly one decision
            // before either descendant is allowed to learn the next block.
            if r.flip == Some(step) {
                assert!(matches!(
                    pol,
                    Policy::Temporal | Policy::Calibrated | Policy::Delayed
                ));
                c.decision.change = !c.decision.change;
            }
            c
        });
        // This immutable file contains no late forecasts, targets or test signals.
        let signed = save(&path, "commit.json", &decision)?;
        let commit_end = cost.inst;
        let continued = cost.measure(|| view(&seen, r.direct));
        let extra = task(&batch, &labels, j + count_new - 2);
        let mut evidence_b = vec![];
        let mut finals = vec![];
        for (arm, s) in states_a.into_iter().enumerate() {
            let mut z = cost.measure(|| M::resume(&s))?;
            losses[arm].push(cost.measure(|| {
                cur_a[arm].learn(
                    &mut z,
                    Some(&continued),
                    Some(&extra),
                    r.trial[3],
                    LR,
                    r.rule,
                )
            })?);
            let y = cost.measure(|| b.probe(&z, &continued, &anchor))?;
            evidence_b.push(y);
            let image = cost.measure(|| z.snapshot());
            follow.push(record(&path, &format!("later{arm}.state"), &image)?);
            let ck = deploy(&path, &format!("later{arm}"), &z, &continued, r.tf, None)?;
            track(&ck);
            snaps.push(ck);
            finals.push(image);
        }
        assert_eq!(cur_a.first(), cur_a.last());
        let sealed_b = save(&path, "b.json", &evidence_b)?;
        let observed = cost.measure(|| {
            see(&qs, ans, &mut seen, end);
            let answers = Feedback {
                fresh: replies(&seen, &labels, end, j + count_new),
                old: replies(&seen, &labels, old_i, old_j),
                anchor: &solved,
            };
            history.finish(decision, &evidence_b, &answers)
        });
        let receipt = save(&path, "feedback.json", &observed)?;
        let later_end = cost.inst;
        m = cost.measure(|| M::resume(&finals[observed.chosen]))?;
        cursor = cur_a[observed.chosen].clone();
        drop(finals);
        let whole = cost.measure(|| view(&seen, r.direct));
        max_evidence = max_evidence.max(pack(&whole.table).len() + pack(&seen).len());
        let new_data = task(&batch, &labels, j + count_new);
        let consolidation = cost
            .measure(|| cursor.learn(&mut m, Some(&whole), Some(&new_data), SETTLE, LR, r.rule))?;
        let ck = deploy(dir, &format!("point{step}"), &m, &whole, r.tf, None)?;
        track(&ck);
        checkpoints.push(ck);
        let life = Life::capture(
            &m,
            &cursor,
            &history,
            pol,
            seed,
            r.method,
            step + 1,
            prefix(step + 1),
        );
        let after = hash(&pack(&life.image));
        let full = record(&path, "life.bin", &life)?;
        save(&path, "loss.json", &(losses, consolidation))?;
        rounds.push(json!({"index":step,"base":base_hash,"pre":anchorkey,"commit":signed,"sealed_a":sealed_a,"sealed_b":sealed_b,"receipt":receipt,
            "quick":first,"post":late,"later":follow,"after":after,"life":full,"checkpoints":snaps,"cursor":cursor,"chosen":observed.chosen,
            "clock":[begin_cost,quick_end,commit_end,later_end,cost.inst]}));
    }

    let data = cost.measure(|| view(&seen, r.direct));
    let all = task(&batch, &labels, 32);
    let spent = cost.inst;
    let mut tail = 0;
    if r.capital == "F" {
        let more = cursor.math - cursor.events;
        segments.push(cost.measure(|| cursor.learn(&mut m, None, Some(&all), more, LR, r.rule))?);
    }
    let goal = if r.capital == "F" {
        Some(F - cursor.math)
    } else {
        r.force
    };
    let tail_begin = cursor.clone();
    let mut tail_losses = vec![];
    loop {
        let add = selected(goal, tail, cost.inst);
        if add == 0 {
            break;
        }
        let loss = cost.measure(|| {
            cursor.learn(
                &mut m,
                Some(&data),
                Some(&all),
                add,
                if r.decay {
                    LR / (1. + (tail / 8 * 8) as f64 / 192.)
                } else {
                    LR
                },
                r.rule,
            )
        })?;
        tail_losses.extend(loss.losses);
        tail += add;
    }
    segments.push(Segment {
        before: tail_begin,
        after: cursor.clone(),
        seen: [1024, 512],
        losses: tail_losses,
    });
    assert!(tail >= 32, "budget exhausted at {spent} before tail {tail}");
    let last = deploy(dir, "final", &m, &data, r.tf, Some(&mut cost))?;
    track(&last);
    checkpoints.push(last);
    let saved = Life::capture(&m, &cursor, &history, pol, seed, r.method, R, prefix(R));
    let optim = record(dir, "final.state", &saved.image)?;
    let last_life = record(dir, "final.life", &saved)?;
    let loss = save(dir, "loss.json", &segments)?;
    let hist = save(dir, "history.json", &history)?;
    let history_bytes = pack(&history).len();
    let retained = 4 * max_image
        + max_evidence
        + max_pending
        + max_deploy as usize
        + history_bytes
        + raw.iter().map(Vec::len).sum::<usize>();
    assert!(retained <= 1_048_576, "{retained}");
    if r.capital == "K" && r.force.is_none() {
        assert!(
            (CAP * 98 / 100..=CAP).contains(&cost.inst),
            "{} {spent}",
            cost.inst
        )
    }
    if r.capital == "F" {
        assert_eq!([cursor.math, cursor.events], [F; 2]);
    }
    save(
        dir,
        "fit.json",
        &json!({
            "resume":begin,"fixed":r.fixed,"last_life":last_life,"timeline":timeline,"times":times,"tape":r.tape,"flip":r.flip,"mixing":r.mixing,"arena":r.arena,"joint_start":r.joint,"decay":r.decay,"seed":seed,"method":r.method,"policy":pol,"rule":r.rule,"budget":r.capital,"forced":r.force,
            "initial":initial,"data":raw.each_ref().map(|v|hash(v)),
            "cost":cost,"pre_tail":spent,"peak_train_state":retained,"bytes":{"max_optimizer":max_image,
             "max_examples":max_evidence,"max_pending":max_pending,"max_model":max_deploy,"history":history_bytes},
            "peak_neural":max_neural,"rss":resident(),"cursor":cursor,"tail":tail,"rounds":rounds,"checkpoints":checkpoints,
            "final_state":optim,"history":hist,"loss":loss,"extra_updates":(pol.forks() as usize)*R*r.trial.iter().sum::<usize>(),
            "schedule":[warm,r.trial[0],r.trial[1],r.trial[2],r.trial[3],SETTLE]
        }),
    )?;
    Ok(())
}

fn main() -> Any<()> {
    let a = std::env::args().collect::<Vec<_>>();
    assert_eq!(a.len(), 8, "out seed method K/F math stream tail-or-dash");
    assert!(matches!(a[4].as_str(), "K" | "F"));
    let dir = Path::new(&a[1]);
    fs::create_dir(dir)?;
    let tf = a[3].starts_with("Tf");
    let direct = a[3].ends_with("Direct");
    let prior = a[3].starts_with("TfPrior");
    let magic = if prior {
        "TFP1"
    } else if direct {
        "TFD1"
    } else if tf {
        "TFR1"
    } else {
        ""
    };
    let tag = a[3]
        .strip_prefix("TfPrior")
        .or_else(|| a[3].strip_prefix("Tf"))
        .unwrap_or(&a[3]);
    let (tape, tag) = if let Some(x) = tag.strip_prefix("Tape") {
        (true, x)
    } else {
        (false, tag)
    };
    let (trial, tag) = if let Some(x) = tag.strip_prefix("Long") {
        ([8, 80, 144, 144], x)
    } else if let Some(x) = tag.strip_prefix("Mid") {
        ([8, 56, 96, 96], x)
    } else {
        (TRIAL, tag)
    };
    let (name, rule) = match tag.strip_prefix("Balanced") {
        Some(g) => (g, PairRule::Balance),
        None => (tag, PairRule::Mean),
    };
    use cra_structure::discover::network::Objective;
    let (criterion, name) = if let Some(x) = name.strip_prefix("Contrast") {
        (Objective::Contrast, x)
    } else if let Some(x) = name.strip_prefix("Local") {
        (Objective::Local, x)
    } else {
        (Objective::Cohesion, name)
    };
    let (joint, name) = if let Some(rest) = name.strip_prefix("Joint") {
        (true, rest)
    } else {
        (false, name)
    };
    let (late, name) = if let Some(rest) = name.strip_prefix("Late") {
        (true, rest)
    } else {
        (false, name)
    };
    let (fixed, name) = if let Some(rest) = name.strip_prefix("BothOn") {
        ("All", rest)
    } else if let Some(rest) = name.strip_prefix("SeenOn") {
        ("First", rest)
    } else if let Some(rest) = name.strip_prefix("OtherOn") {
        ("Second", rest)
    } else {
        ("None", name)
    };
    let (mixing, name) = if let Some(rest) = name.strip_prefix("Scope") {
        (true, rest)
    } else {
        (false, name)
    };
    let (arena, name) = if let Some(x) = name.strip_prefix("Home") {
        ("Home", x)
    } else if let Some(x) = name.strip_prefix("Away") {
        ("Away", x)
    } else {
        ("New", name)
    };
    let (decay, name) = if let Some(x) = name.strip_prefix("Flat") {
        (false, x)
    } else {
        (true, name)
    };
    let (flip, name) = if let Some(rest) = name.strip_prefix("Flip") {
        let (i, k) = rest.split_at(1);
        let j = i.parse::<usize>()?;
        assert!(j < R);
        (Some(j), k)
    } else {
        (None, name)
    };
    let kind = if direct {
        Policy::Free
    } else {
        serde_json::from_value(json!(name))?
    };
    let replay: Option<serde_json::Value> = if a[7] == "-" {
        None
    } else {
        Some(serde_json::from_str(&a[7])?)
    };
    let force = replay.as_ref().map(|v| {
        v.as_u64()
            .or_else(|| v["tail"].as_u64())
            .expect("tail step count") as usize
    });
    let resume = replay
        .as_ref()
        .and_then(|v| v.get("resume"))
        .map(|v| Path::new(v.as_str().unwrap()));
    let r = Run {
        dir,
        fixed,
        late,
        resume,
        criterion,
        trial,
        tape,
        flip,
        mixing,
        arena,
        joint,
        decay,
        seed: a[2].parse()?,
        method: &a[3],
        kind,
        capital: &a[4],
        tf: magic,
        direct,
        force,
        rule,
    };
    let read = |i: usize, name: &str| fs::read(Path::new(&a[i]).join(name));
    let input = [
        read(5, "pool")?,
        read(5, "feedback")?,
        read(6, "x")?,
        read(6, "y")?,
    ];
    use cra_structure::transformer::{direct, prior, shared};
    if prior {
        return run::<prior::Transformer>(&r, &input);
    }
    if direct {
        return run::<direct::Transformer>(&r, &input);
    }
    if tf {
        return run::<shared::Transformer>(&r, &input);
    }
    if tape {
        return run::<Plastic>(&r, &input);
    }
    run::<Fused>(&r, &input)
}
