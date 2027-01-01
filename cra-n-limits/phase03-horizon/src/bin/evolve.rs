//! Hardware-bounded training driver. All predictions, structural edits and
//! policy updates are native calls. This binary has no answer oracle or test id.
use cra_structure::{
    Any, Cost, ROWS, batches,
    discover::{
        self, Episode, Evidence, Family, Plastic, Query,
        evolution::{self, Lifetime, Method, Preview, State},
        network::Graph,
        policy::Arm,
    },
    hash, put, resident,
};
use serde_json::{Value, json};
use std::{fs, path::Path};

const K: u64 = 24_000_000_000;
const F: usize = 2048;
const LR: f64 = 0.003;
const ROUNDS: usize = 8;
const FIRST: usize = 384;
const SHORT: usize = 16;
const LONG: usize = 64;
const FLASH: usize = 8;
const TAIL: usize = 80;
const LOCK: usize = 5;
const _: () = assert!(FIRST + ROUNDS * (SHORT + LONG) == 1024);

fn append(seen: &mut Vec<Episode>, qs: &[Query], truth: &[u8], n: usize) -> Vec<Vec<u8>> {
    let mut answers = Vec::with_capacity(n);
    for _ in 0..n {
        let i = seen.len();
        let observed = truth[4 * i..4 * i + 4].to_vec();
        answers.push(observed.clone());
        seen.push(Episode {
            query: qs[i].clone(),
            observed,
        });
    }
    answers
}
fn pack<T: serde::Serialize>(v: &T) -> Vec<u8> {
    bincode::serialize(v).unwrap()
}
fn take(goal: Option<usize>, done: usize, cost: u64, cap: u64) -> usize {
    if let Some(n) = goal {
        assert!(done <= n);
        return (n - done).min(8);
    }
    if cost + 90_000_000 >= cap {
        return 0;
    }
    if cost + 400_000_000 >= cap { 1 } else { 8 }
}
fn checkpoint(
    p: &Path,
    m: &Plastic,
    table: &Evidence,
    met: &mut Cost,
    final_step: bool,
) -> Any<Value> {
    let codes = if final_step {
        met.measure(|| m.calibrate(table).0.read)
    } else {
        m.calibrate(table).0.read
    };
    let out = m.picture(Some(codes));
    let b = pack(&out);
    let snapshot = pack(&State::save(m));
    let params = out.sizes();
    let g = m.graph.as_ref().unwrap();
    assert!(
        b.len() <= 32768
            && params[0] + params[1] <= 2407
            && params.iter().sum::<usize>() <= discover::CAP
    );
    put(p.with_extension("ckpt"), &b)?;
    if final_step || p.ends_with("mid") {
        put(p.with_extension("state"), &snapshot)?;
    }
    Ok(
        json!({"deploy":hash(&b),"optimizer":hash(&snapshot),"weights":hash(&pack(&out.weights)),
       "sizes":params,"bytes":b.len(),"state_bytes":snapshot.len(),"nodes_edges":g.footprint(),
       "shape":g.spec,"clock":m.base.clock(),"age":m.age}),
    )
}
fn main() -> Any<()> {
    let a: Vec<String> = std::env::args().collect();
    assert_eq!(
        a.len(),
        8,
        "out init method budget math-train stream-train steps-or-dash"
    );
    let dst = Path::new(&a[1]);
    fs::create_dir(dst)?;
    let seed: u64 = a[2].parse()?;
    let (arena, rule) = a[3].split_once('_').unwrap_or(("Free", &a[3]));
    assert!(matches!(arena, "Free" | "Home" | "Away"));
    let method: Method = serde_json::from_str(&format!("{:?}", rule))?;
    let compute = match a[4].as_str() {
        "K" => true,
        "F" => false,
        _ => unreachable!(),
    };
    let forced = if a[7] == "-" {
        None
    } else {
        Some(serde_json::from_str::<[[usize; 2]; ROUNDS]>(&a[7])?)
    };
    let read = |i: usize, f: &str| fs::read(Path::new(&a[i]).join(f)).unwrap();
    let (q, ans, x, y) = (
        read(5, "pool"),
        read(5, "feedback"),
        read(6, "x"),
        read(6, "y"),
    );
    let mut math = Cost::default();
    let mut stream = Cost::default();
    let (qs, mut net, mut seen, pair) = math.measure(|| {
        let input = Query::parse(&q);
        assert_eq!(input.len(), 1024);
        assert_eq!(ans.len(), 4096);
        let original = Arm::Locked.anchor().unwrap();
        let first = evolution::Proposal::draw(original, seed, 0);
        let pair = (original, first.next, first.operation);
        let g = Graph::new(if arena == "Away" { pair.1 } else { pair.0 }, seed ^ 99435);
        let net = Plastic::new(Family::Prior, seed, Some(g));
        let mut s = Vec::new();
        append(&mut s, &input, &ans, FIRST);
        (input, net, s, pair)
    });
    let (batch, labels) = stream.measure(|| -> Any<_> {
        let b = batches(&x)?;
        assert_eq!(b.len() * ROWS, 512);
        assert_eq!(512, y.len());
        Ok((b, y.iter().map(|&e| i64::from(e)).collect::<Vec<_>>()))
    })?;
    let mut lifetime = Lifetime::default();
    let mut queue_bytes = 0;
    let mut journal = vec![];
    let mut series = vec![];
    let mut loss = vec![];
    let mut n_memory = 0usize;
    let mut steps = Vec::new();
    let mut anchor = vec![];
    let mut active = 0;
    let mut audit = Vec::new();
    let mut search_cost = 0;
    let mut extras = 0;
    let mut counts = vec![];
    let init = hash(&pack(&net.base.weights()));
    for r in 0..ROUNDS {
        let round = dst.join(format!("e{r:02}"));
        fs::create_dir(&round)?;
        let locked = r >= LOCK;
        let offset = seen.len();
        assert_eq!(offset, FIRST + r * (SHORT + LONG));
        let mut n = 0;
        let mut nr = 0;
        let mut state_bytes = 0;
        let mut stage_bytes = 0;
        let before = math.inst;
        let began = net.age;
        if method != Method::Plain {
            let preview = math.measure(|| -> Any<_> {
                let start = State::save(&net);
                drop(net);
                let proposal = if arena == "Free" {
                    evolution::Proposal::draw(start.graph.spec, seed, r)
                } else {
                    evolution::Proposal::opponent(start.graph.spec, seed, r, pair)
                };
                Ok(Preview::contest(
                    start,
                    &seen,
                    &qs[offset..offset + SHORT],
                    proposal,
                    r,
                    FLASH,
                    locked,
                    LR,
                )?)
            })?;
            let keys = preview.states.each_ref().map(|s| hash(&pack(s)));
            put(round.join("early.sha"), &serde_json::to_vec(&keys)?)?;
            state_bytes = preview.states.iter().map(|s| pack(s).len()).max().unwrap();
            let choice = math.measure(|| {
                let answers = append(&mut seen, &qs, &ans, SHORT);
                lifetime.decide(preview, method, &answers)
            });
            // This commitment is serialized before either later forecast is made.
            put(
                round.join("commit.json"),
                &serde_json::to_vec(&choice.decision)?,
            )?;
            let locked_at = math.inst;
            let i = seen.len();
            let later =
                math.measure(|| choice.continue_learning(&seen, &qs[i..i + LONG], TAIL, LR))?;
            state_bytes =
                state_bytes.max(later.states().iter().map(|s| pack(s).len()).max().unwrap());
            let keys = later.states().each_ref().map(|s| hash(&pack(s)));
            put(round.join("late.sha"), &serde_json::to_vec(&keys)?)?;
            // Out-of-process diagnostic only. There is no deserialisation path
            // from this directory into any training decision.
            if compute && arena == "Free" && method == Method::Adaptive {
                for (j, state) in later.states().iter().enumerate() {
                    put(round.join(format!("late{j}.bin")), &pack(state))?;
                }
            }
            put(
                round.join("forecast.json"),
                &serde_json::to_vec(&later.future)?,
            )?;
            let sealed = math.measure(|| later.project(&seen, &qs[i + LONG..]))?;
            put(round.join("escrow.json"), &serde_json::to_vec(&sealed)?)?;
            let (next, record, revisions) = math.measure(|| -> Any<_> {
                append(&mut seen, &qs, &ans, LONG);
                let opened = seen[offset..]
                    .iter()
                    .map(|e| e.observed.clone())
                    .collect::<Vec<_>>();
                let (s, rec, revisions) = lifetime.observe(later, &opened, sealed);
                if method == Method::Frozen && r + 1 == ROUNDS / 2 {
                    lifetime.freeze_criterion();
                }
                Ok((s.load()?, rec, revisions))
            })?;
            queue_bytes = queue_bytes.max(pack(lifetime.store()).len());
            put(
                round.join("revisions.json"),
                &serde_json::to_vec(&revisions)?,
            )?;
            put(round.join("lifetime.bin"), &pack(&lifetime))?;
            put(
                round.join("opinions.json"),
                &serde_json::to_vec(&lifetime.history)?,
            )?;
            net = next;
            stage_bytes = pack(&record).len();
            assert_eq!(net.age, began + FLASH + TAIL);
            journal.push(record);
            search_cost += math.inst - before;
            extras += FLASH + TAIL;
            counts.push([before, locked_at, math.inst]);
        } else {
            math.measure(|| append(&mut seen, &qs, &ans, SHORT + LONG));
        }
        let table = math.measure(|| Evidence::from(&seen));
        let f_target = ((r + 1) * F / ROUNDS).saturating_sub(net.age);
        let stop = forced.map(|v| v[r][0]).or((!compute).then_some(f_target));
        // Stop all pre-decision fits on common, deterministic optimizer
        // boundaries. Spend the remaining measured budget only after the last
        // commitment. Otherwise jitter of one step can change later actions.
        let stop = stop.or_else(|| {
            (r + 1 < ROUNDS).then_some(match (method == Method::Plain, locked) {
                (false, false) => 48,
                (false, true) => 208,
                (true, false) => 224,
                (true, true) => 384,
            })
        });
        let limit = K;
        let mut mark = |kind: usize, n: usize, v: &Cost| {
            audit.push([
                r as u64,
                kind as u64,
                n as u64,
                v.inst,
                v.cycles,
                v.time_ns,
                v.peak,
                v.billed,
            ]);
        };
        mark(0, n, &math);
        loop {
            let k = take(stop, n, math.inst, limit);
            if k == 0 {
                break;
            }
            let losses = math.measure(|| evolution::advance(&mut net, &table, k, locked, LR))?;
            for z in losses {
                loss.extend(z.to_le_bytes());
            }
            n += k;
            mark(0, n, &math);
            assert!(n < 6000);
        }
        if r + 1 == LOCK {
            anchor = stream.measure(|| net.base.signals());
            put(dst.join("anchor.bin"), &pack(&anchor))?;
            let v = checkpoint(&dst.join("mid"), &net, &table, &mut math, false)?;
            put(dst.join("mid.json"), &serde_json::to_vec(&v)?)?;
        }
        if r + 1 >= LOCK {
            let part = r + 2 - LOCK;
            let total = ROUNDS + 1 - LOCK;
            let limit = K;
            let stop = forced
                .map(|v| v[r][1])
                .or((!compute).then_some((F * part / total).saturating_sub(n_memory)));
            let stop = stop.or_else(|| (r + 1 < ROUNDS).then_some(208));
            mark(1, nr, &stream);
            loop {
                let k = take(stop, nr, stream.inst, limit);
                if k == 0 {
                    break;
                }
                let out = stream.measure(|| -> Any<_> {
                    let mut out = vec![];
                    for t in n_memory..n_memory + k {
                        let j = t % batch.len();
                        let progress = t as f64 / if compute { 960. } else { F as f64 };
                        let lr = LR * (1. - 0.97 * ((progress - 0.4) / 0.6).clamp(0., 1.));
                        let vals = net.preserve_and_learn(
                            &anchor,
                            &batch[j],
                            &labels[j * ROWS..(j + 1) * ROWS],
                            1.,
                            lr,
                        )?;
                        for l in vals {
                            assert!(l.is_finite());
                            out.extend(l.to_le_bytes());
                        }
                    }
                    Ok(out)
                })?;
                loss.extend(out);
                nr += k;
                n_memory += k;
                mark(1, nr, &stream);
                assert!(n_memory < 12000);
            }
        }
        let final_step = r + 1 == ROUNDS;
        let pre = if final_step {
            dst.join("final")
        } else {
            round.join("end")
        };
        let snap = checkpoint(&pre, &net, &table, &mut math, final_step)?;
        let base_bytes = q.len()
            + ans.len()
            + x.len()
            + y.len()
            + x.len() * 4
            + labels.len() * 8
            + batch.len() * 15 * 8
            + pack(&qs).len()
            + pack(&seen).len()
            + pack(&table).len()
            + pack(&anchor).len();
        // Conservative serialized memory bound. Counts a start, both sleeping branches,
        // a restored learner, and two more snapshots of equal size during transfer.
        let width = state_bytes.max(snap["state_bytes"].as_u64().unwrap() as usize);
        let live = 2 * queue_bytes
            + base_bytes
            + 6 * width
            + 2 * stage_bytes
            + pack(&lifetime).len()
            + snap["bytes"].as_u64().unwrap() as usize;
        active = active.max(live);
        assert!(live <= 1 << 20);
        series.push(json!({"seen":seen.len(),"event_steps":n_memory,"snap":snap,"math":math.inst,"stream":stream.inst,
         "live":live,"slot":width,"history":pack(&lifetime.history).len(),"stage":stage_bytes,"base":base_bytes,
         "rejected_steps":extras}));
        steps.push([n, nr]);
    }
    assert!(lifetime.complete());
    assert_eq!(seen.len(), qs.len());
    if compute && forced.is_none() {
        for (what, n) in [("graph", math.inst), ("stream", stream.inst)] {
            assert!((K * 98 / 100..=K).contains(&n), "{what} {n} / {K}");
        }
    }
    if !compute {
        assert_eq!((net.age, n_memory), (F, F));
    }
    put(dst.join("loss"), &loss)?;
    put(dst.join("audit"), &pack(&audit))?;
    put(dst.join("journal.json"), &serde_json::to_vec(&journal)?)?;
    put(
        dst.join("history.json"),
        &serde_json::to_vec(&lifetime.history)?,
    )?;
    put(dst.join("history.bin"), &pack(&lifetime.history))?;
    put(dst.join("lifetime.bin"), &pack(&lifetime))?;
    let inst = math.inst + stream.inst;
    let fit = json!({"seed":seed,"method":method,"arena":arena,"pair":pair,"budget":a[4],"data":[hash(&q),hash(&ans),hash(&x),hash(&y)],
        "initial":init,"forced":forced,"steps":steps,"rounds":series,"age":net.age,"stream_steps":n_memory,"counterfactual_steps":extras,
        "pending_bytes":queue_bytes,"anchors":anchor.len(),"peak_train_state":active,"cost":{"inst":inst,"graph":math,"memory":stream,
         "cycles":math.cycles+stream.cycles,"time_ns":math.time_ns+stream.time_ns,"decisions":search_cost,"parts":counts},
         "loss":hash(&loss),"rss":resident()});
    put(dst.join("fit.json"), &serde_json::to_vec(&fit)?)?;
    Ok(())
}
