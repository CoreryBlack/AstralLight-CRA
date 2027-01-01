//! Offline fit. No task generator, private key, evaluation data, or answer decoder.
use cra_general::train::ports::PairRule;
use cra_structure::{
    Any, Cost, ROWS, batches,
    discover::{
        policy::{Archive, Arm},
        search::experience,
        *,
    },
    hash, put, resident,
};
use serde_json::json;
use std::{fs, path::Path};
const F: usize = 2048;
const K: u64 = 24_000_000_000;
const LR: f64 = 0.003;
#[derive(Clone, Copy, PartialEq, Debug, serde::Serialize)]
enum Stage {
    Graph,
    Recall,
    Alt,
    Joint(PairRule),
    Frozen,
    Trace(bool),
}
use Stage::*;
fn array(out: &mut Vec<u8>, bytes: &[u8]) {
    out.extend((bytes.len() as u32).to_le_bytes());
    out.extend(bytes);
}
fn structure(d: &search::Record) -> Vec<u8> {
    let mut out = vec![];

    for x in &d.order {
        out.extend(x.to_le_bytes());
    }
    for block in [
        d.support
            .as_ref()
            .map(|v| v.immediate.as_slice())
            .unwrap_or(&[]),
        d.support
            .as_ref()
            .map(|v| v.history.as_slice())
            .unwrap_or(&[]),
        &d.final_edges,
    ] {
        array(&mut out, block.as_flattened());
    }
    array(&mut out, &d.before);
    for v in [&d.votes, &d.sealed, &d.verifications] {
        out.extend((v.len() as u32).to_le_bytes());
        for b in v {
            array(&mut out, b);
        }
    }
    out
}
fn main() -> Any<()> {
    let args: Vec<String> = std::env::args().collect();
    assert_eq!(
        args.len(),
        10,
        "out seed arm family protocol budget graph-root stream-root forced-stage-sizes"
    );
    let dir = Path::new(&args[1]);
    fs::create_dir(dir)?;
    let seed: u64 = args[2].parse()?;
    let arm: Arm = serde_json::from_str(&format!("{:?}", args[3]))?;
    let family: Family = serde_json::from_str(&format!("{:?}", args[4]))?;
    assert!(
        matches!(family, Family::Prior | Family::Heads)
            && matches!(arm, Arm::Locked | Arm::E | Arm::Inherited)
    );
    let plan = &args[5];
    let stages = match plan.as_str() {
        "Graph" => vec![Graph],
        "Recall" => vec![Recall],
        "Trace" => vec![Graph, Trace(true)],
        "NoTrace" => vec![Graph, Trace(false)],
        "GR" => vec![Graph, Recall],
        "RG" => vec![Recall, Graph],
        "Frozen" => vec![Recall, Frozen],
        "Alt" => vec![Alt],
        "Mean" | "Cool" => vec![Joint(PairRule::Mean)],
        "Balance" => vec![Joint(PairRule::Balance)],
        "Project" => vec![Joint(PairRule::Project)],
        _ => panic!("unknown schedule"),
    };
    let has_graph = plan != "Recall";
    let has_stream = plan != "Graph";
    let compute = match &*args[6] {
        "K" => true,
        "F" => false,
        _ => panic!("invalid budget"),
    };
    let forced = if args[9] == "-" {
        None
    } else {
        let v = args[9]
            .split(',')
            .map(|v| v.parse::<usize>().unwrap())
            .collect::<Vec<_>>();
        assert_eq!(v.len(), stages.len());
        Some(v)
    };
    let read = |a: usize, name: &str| fs::read(Path::new(&args[a]).join(name)).unwrap();
    let (q, ans) = if has_graph {
        (read(7, "pool"), read(7, "feedback"))
    } else {
        (vec![], vec![])
    };
    let (x, y) = if has_stream {
        (read(8, "x"), read(8, "y"))
    } else {
        (vec![], vec![])
    };
    let mut cost = Cost::default();
    let mut support = q.len() + ans.len() + x.len() + y.len();
    let (mut learner, table, pre_steps, extra, held, origin) = cost.measure(|| -> Any<_> {
        if !has_graph {
            return Ok((
                Plastic::new(family, seed, None),
                Evidence::default(),
                0,
                0,
                0,
                vec![],
            ));
        }
        let input = Query::parse(&q);
        assert_eq!(input.len(), 1024);
        assert_eq!(ans.len(), 4 * input.len());
        let mut open = vec![false; input.len()];
        let ev = experience(seed, arm, family, Archive::default(), None, &input, |i| {
            assert!(!open[i]);
            open[i] = true;
            ans[4 * i..4 * i + 4].to_vec()
        });
        assert!(open.iter().all(|v| *v));
        assert!(ev.preserved.is_none() && ev.stream.is_empty() && ev.final_fit.age == 0);
        let packed = bincode::serialize(&(&ev.summary, &ev.details, &ev.archive, &ev.table))?;
        let max = ev
            .summary
            .trials
            .iter()
            .map(|x| x.neural)
            .max()
            .unwrap_or(0);
        let persist = ev.archive.scalars();
        Ok((
            ev.final_fit,
            ev.table,
            ev.summary.gradient_steps,
            persist,
            max,
            packed,
        ))
    })?;
    let setup_graph = cost.inst;
    let (batch, labels) = cost.measure(|| -> Any<_> {
        if has_stream {
            assert_eq!(y.len(), 512)
        }
        let b = batches(&x)?;
        assert_eq!(b.len() * ROWS, y.len());
        Ok((b, y.iter().map(|&a| i64::from(a)).collect::<Vec<_>>()))
    })?;
    let setup = cost.inst;
    let start = hash(&bincode::serialize(&learner.base.weights())?);
    let spec = learner.shape();
    support += origin.len() + labels.len() * 8 + bincode::serialized_size(&table)? as usize;
    if has_stream {
        support += batch.len() * 15 * 8 + x.len() * 4;
    }
    if has_graph {
        let (trace, record, _, _): (search::Trace, search::Record, Archive, Evidence) =
            bincode::deserialize(&origin)?;
        put(dir.join("search"), &origin)?;
        put(dir.join("trace.json"), &serde_json::to_vec(&trace)?)?;
        put(dir.join("ledger"), &structure(&record))?;
    }
    let mut steps = Vec::new();
    let mut nt = 0;
    let mut nr = 0;
    let mut graph_read = None;
    let mut losses = vec![];
    let mut audit = vec![];
    let mut snapshots = vec![];
    for (stage_id, &mode) in stages.iter().enumerate() {
        let span = if stages.len() > 1 {
            1
        } else {
            has_stream as u64 + has_graph as u64
        };
        let spent = match mode {
            Graph | Frozen => setup_graph,
            Recall | Trace(_) => setup - setup_graph,
            _ => setup,
        };
        let end = cost.inst + span * K - spent;
        let old_port = if matches!(mode, Trace(_)) {
            let saved = cost.measure(|| learner.base.signals());
            support += saved.len() * 8;
            put(dir.join("anchors"), &bincode::serialize(&saved)?)?;
            saved
        } else {
            Vec::new()
        };
        let mut n = 0;
        let mut cum = [0.; 5];
        let mut clashes = 0;
        loop {
            let take = if let Some(v) = &forced {
                (v[stage_id] - n).min(16)
            } else if !compute {
                (F - n).min(16)
            } else if cost.inst >= end - K * span / 200 {
                0
            } else if cost.inst >= end - K * span / 40 {
                1
            } else {
                16
            };
            if take == 0 {
                break;
            }
            cost.measure(|| -> Any<()> {
                for _ in 0..take {
                    let mut loss = [0.; 5];
                    // Optional delay-independent learning-rate schedule, fixed before tests.
                    let rate = if plan == "Cool" {
                        LR * (1. - 0.9 * ((n as f64 - 384.) / 768.).clamp(0., 1.))
                    } else {
                        LR
                    };
                    let b = nr % batch.len().max(1);
                    let outcome = || &labels[b * ROWS..(b + 1) * ROWS];
                    match mode {
                        Graph => {
                            loss[0] = learner.step(&table, rate);
                            nt += 1;
                        }
                        Recall => {
                            loss[1] = learner.train_stream(&batch[b], outcome(), rate)?;
                            nr += 1;
                        }
                        Trace(active) => {
                            let t = n as f64 / if compute { 960. } else { F as f64 };
                            let lr = LR * (1. - 0.97 * ((t - 0.4) / 0.6).clamp(0., 1.));
                            loss = learner.preserve_and_learn(
                                &old_port,
                                &batch[b],
                                outcome(),
                                if active { 1. } else { 0. },
                                lr,
                            )?;
                            nr += 1;
                        }
                        Alt => {
                            loss[0] = learner.step(&table, rate);
                            nt += 1;
                            loss[1] = learner.train_stream(&batch[b], outcome(), rate)?;
                            nr += 1;
                        }
                        Joint(rule) => {
                            loss = learner.train_pair(&table, &batch[b], outcome(), rate, rule)?;
                            nt += 1;
                            nr += 1;
                        }
                        Frozen => {
                            loss[0] = learner.graph_only(&table, rate);
                            nt += 1;
                        }
                    }
                    for (sum, v) in cum.iter_mut().zip(loss) {
                        assert!(v.is_finite());
                        *sum += v;
                        losses.extend(v.to_le_bytes());
                    }
                    clashes += (loss[4] < 0.) as usize;
                    n += 1;
                }
                Ok(())
            })?;
            for v in [
                stage_id as u64,
                n as u64,
                nt as u64,
                nr as u64,
                cost.inst,
                cost.cycles,
                cost.time_ns,
                cost.peak,
                cost.billed,
            ] {
                audit.extend(v.to_le_bytes());
            }
            assert!(n <= 32768);
        }
        // Keep the readout as it stood the last time its own objective was seen.
        // In particular, no recalibration on old examples after a Recall stage.
        if !matches!(mode, Recall | Trace(_)) {
            graph_read = Some(cost.measure(|| learner.calibrate(&table).0.read));
        }
        let file = learner.picture(graph_read.clone());
        let [base, n_graph, centers] = file.sizes();
        assert_eq!(base, 2175);
        let unit = learner.graph.as_ref().map(|g| g.footprint());
        assert!(base + n_graph + centers + extra <= CAP && held <= CAP);
        let deploy = bincode::serialize(&file)?;
        let full = bincode::serialize(&(
            learner.base.state(),
            &learner.graph,
            &learner.first,
            &learner.second,
            learner.age,
            learner.lock_unit,
        ))?;
        let active = support + deploy.len() + full.len();
        assert!(deploy.len() <= 32768 && active <= 1 << 20);
        let name = if stage_id + 1 == stages.len() {
            "final"
        } else {
            "mid"
        };
        let Encoder::Cra(t, _, _) = &learner.base else {
            unreachable!()
        };
        put(dir.join(format!("{name}.ckpt")), &deploy)?;
        put(dir.join(format!("{name}.state")), &full)?;
        let read_tag = hash(&bincode::serialize(&file.read)?);
        let stamp = hash(&bincode::serialize(&file.weights)?);
        snapshots.push(json!({"name":name,"stage":mode,"nt":nt,"nr":nr,"updates":t.step_count(),
            "weights":stamp,"read":read_tag,"inst":cost.inst,"time":cost.time_ns,"bytes":deploy.len(),"active":active,
            "deploy":hash(&deploy),"optimizer":hash(&full),"sizes":[base,n_graph,centers],"nodes_edges":unit,
            "clashes":clashes,"means":cum.map(|x|x/n as f64)}));
        steps.push(n);
    }
    let cap = K * (has_stream as u64 + has_graph as u64);
    if compute && forced.is_none() {
        assert!(
            (cap * 98 / 100..=cap).contains(&cost.inst),
            "{} / {}",
            cost.inst,
            cap
        );
    }
    if has_graph {
        assert!(nt >= 32 && learner.age == nt)
    }
    if has_stream {
        assert!(nr >= batch.len())
    }
    let summary = json!({"seed":seed,"plan":plan,"arm":arm,"family":family,"budget":args[6],"forced":forced,
        "data":[hash(&q),hash(&ans),hash(&x),hash(&y)],"initial":start,"setup":setup,"setup_graph":setup_graph,
        "steps":steps,"pre_steps":pre_steps,"archive_scalars":extra,"peak_search_neural":held,"support":support,
        "shape":spec,"stages":snapshots,"cost":cost,"rss":resident(),"search":hash(&origin),
        "loss":hash(&losses),"audit":hash(&audit)});
    put(dir.join("loss"), &losses)?;
    put(dir.join("audit"), &audit)?;
    put(dir.join("fit.json"), &serde_json::to_vec(&summary)?)?;
    Ok(())
}
