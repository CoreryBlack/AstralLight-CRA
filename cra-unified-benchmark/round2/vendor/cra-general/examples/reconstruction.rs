//! Do not provide order rules, role pairs or target labels to the individual.
//! Only the simulated environment below can answer a sealed question.
#[path = "reconstruction/environment.rs"]
mod environment;
#[path = "reassociation/world.rs"]
mod world;
use cra_general::{
    Result,
    core::{
        Batch, GeneralCra,
        evolution::{Discovery, Finding, ReadMode, Relation, Transfer},
    },
    rng::SplitMix64,
};
use environment::*;
use serde_json::{Value, json};
use std::collections::BTreeSet;
use world::{D, OBS, World, batch, correct};
type P = [usize; 6];
const ID: P = [0, 1, 2, 3, 4, 5];
const MATERIAL: [(f64, f64); 2] = [(0.79, 0.15), (-0.85, 0.91)];
const BUDGET: usize = 20;

fn input(w: &World, p: P, (x, v): (f64, f64)) -> Batch {
    let rows = w.query(x, v);
    batch(&p.map(|i| rows[i]))
}
fn identify(w: &World, b: &Batch) -> (P, usize) {
    for (j, &(x, v)) in MATERIAL.iter().enumerate() {
        let xs = w.query(x, v);
        let ids =
            b.x.data()
                .chunks_exact(D)
                .map(|r| xs.iter().position(|s| s == r))
                .collect::<Option<Vec<_>>>();
        if let Some(ids) = ids {
            return (ids.try_into().unwrap(), j);
        }
    }
    panic!("unrecognized input");
}
fn start(w: &World) -> Result<GeneralCra> {
    let mut m = w.individual(Discovery::Hnsw, None)?;
    for (x, v) in OBS {
        m.observe(m.forward(&input(w, ID, (x, v)), true)?, &w.goal(x, v, 1.))?;
    }
    assert_eq!(m.evolution().discoveries().retained, 1);
    Ok(m)
}

fn feedback(m: &mut GeneralCra, w: &World, env: &Env, p: P, k: usize) -> Result<Finding> {
    let pending = m.defer(m.forward(&input(w, p, MATERIAL[k]), true)?)?;
    let y = env.answer(w, p, MATERIAL[k]);
    Ok(m.settle(pending, &y)?.finding.unwrap())
}

fn trial(w: &World, initial: &GeneralCra, env: &Env, layouts: &[P]) -> Result<Value> {
    let history = &layouts[..8];
    let mut m = initial.clone();
    let mut seen = BTreeSet::from([ID]);
    for &p in history {
        seen.insert(p);
        let f = m.forward(&input(w, p, (0., 0.)), true)?;
        assert_eq!(
            m.observe(f, &w.original(0.))?.finding,
            Some(Finding::Ambiguous)
        );
        if feedback(&mut m, w, env, p, 0)? == Finding::Tentative {
            assert_eq!(feedback(&mut m, w, env, p, 1)?, Finding::Transferred);
        }
    }
    let before = m.clone();
    let mut random = m.clone();
    let pool = MATERIAL.map(|x| input(w, ID, x));
    let mut log = vec![];
    // Draw fresh random presentations from the same unused pool. Finish
    // tentative observations before drawing another. Same actual receipts.
    let mut shuffled = layouts[8..].iter();
    let mut repeat = None;
    let mut rand_seen = BTreeSet::new();
    for _ in 0..BUDGET {
        let snap = m.snapshot()?;
        let Some(q) = m.challenge(&pool, 2)? else {
            break;
        };
        assert_eq!(snap, m.snapshot()?);
        let (p, k) = identify(w, &q.input);
        assert_ne!(p, ID);
        assert!(!history.contains(&p));
        seen.insert(p);
        let y = env.answer(w, p, MATERIAL[k]);
        let r = m.settle(q.pending, &y)?;
        let (control, j) = repeat
            .take()
            .unwrap_or_else(|| (*shuffled.next().unwrap(), 0));
        rand_seen.insert(control);
        let rr = feedback(&mut random, w, env, control, j)?;
        if rr == Finding::Tentative {
            repeat = Some((control, 1));
        }
        let repr = m.evolution().representations();
        log.push(json!({"p":p,"material":k,"finding":r.finding,"event":r.event,
          "probes":q.probes,"random":control,"random_finding":rr,
          "contexts":repr[0].contexts.len(),"validated":repr[0].contexts.iter().filter(|c|c.validated).count()}));
    }
    let snap = m.snapshot()?;
    let mut restored = w.empty()?;
    restored.restore(&snap)?;
    assert_eq!(
        m.evolution().representations(),
        restored.evolution().representations()
    );
    assert_eq!(m.weights(), initial.weights());
    assert_eq!(m.evolution().units(), initial.evolution().units());
    for edge in initial.evolution().edges() {
        assert_eq!(m.evolution().credit(edge), initial.evolution().credit(edge));
        assert_eq!(
            random.evolution().credit(edge),
            initial.evolution().credit(edge)
        );
    }
    let mut hits = [0usize; 5];
    let mut false_use = [0usize; 5];
    let mut missed = [0usize; 5];
    let mut changes = [0usize; 2];
    let mut from_old = [0usize; 2];
    let mut n = 0;
    let mut gated = 0;
    let mut consistent = 0;
    let mut cut_checks = 0;
    let mut propagated = 0;
    let mut relay_checks = 0;
    let mut eligible = 0;
    for (j, &p) in layouts.iter().enumerate() {
        if seen.contains(&p) || rand_seen.contains(&p) {
            continue;
        }
        n += 1;
        let xy = (
            (j % 31) as f64 / 17. - 0.92,
            ((j * 11) % 37) as f64 / 21. - 0.9,
        );
        let b = input(w, p, xy);
        let y = env.answer(w, p, xy);
        let good = env.applies(p);
        eligible += usize::from(good);
        let mut ok = [false; 5];
        // The V6 arm and V7 share all concrete receipts and parameters.
        for (i, (arm, mode)) in [
            (&before, ReadMode::Pairwise),
            (&before, ReadMode::Full),
            (&m, ReadMode::Pairwise),
            (&m, ReadMode::Full),
            (&random, ReadMode::Full),
        ]
        .into_iter()
        .enumerate()
        {
            let f = if mode == ReadMode::Full {
                arm.forward(&b, true)?
            } else {
                arm.forward_controlled(&b, true, mode)?
            };
            let s = f.circuit(0, 5).unwrap().survey.as_ref().unwrap();
            ok[i] = correct(&f.output().data()[5 * D..], &y);
            hits[i] += usize::from(ok[i]);
            false_use[i] += usize::from(s.applied && !good);
            missed[i] += usize::from(!s.applied && good);
            if i != 3 {
                continue;
            }
            let reload = restored.forward_low_memory(&b, true)?;
            assert_eq!(reload.output(), f.output());
            assert_eq!(reload.circuit(0, 5), f.circuit(0, 5));
            if matches!(s.transfer, Some(Transfer::Local | Transfer::Excluded)) {
                gated += 1;
                consistent += usize::from(s.applied == good);
                let context = s.context.as_ref().unwrap();
                assert!(context.validated);
                if cut_checks < 8 {
                    let prior = m.forward_controlled(&b, true, ReadMode::Pairwise)?;
                    if f.output() != prior.output() {
                        for c in &context.conditions {
                            let cut = m.forward_controlled(
                                &b,
                                true,
                                ReadMode::WithoutRelation(c.relation),
                            )?;
                            assert_eq!(cut.output(), prior.output());
                            cut_checks += 1;
                        }
                    }
                }
                if s.applied && good && relay_checks < 8 {
                    let (mut xs, target) = w.continuation(xy.0, xy.1, 1.);
                    let prefix = p.map(|i| xs[i]);
                    xs[..6].copy_from_slice(&prefix);
                    let next = m.forward(&batch(&xs), true)?;
                    propagated += usize::from(correct(&next.output().data()[9 * D..], &target));
                    relay_checks += 1;
                }
            }
        }
        changes[0] += usize::from(!ok[2] && ok[3]);
        changes[1] += usize::from(ok[2] && !ok[3]);
        from_old[0] += usize::from(!ok[0] && ok[3]);
        from_old[1] += usize::from(ok[0] && !ok[3]);
    }
    assert_eq!(snap, m.snapshot()?);
    let mut preserved = 0;
    let mut checked = 0;
    for &p in &seen {
        for xy in [(0.68, 0.24), (-0.83, 0.39)] {
            let b = input(w, p, xy);
            let f = m.forward(&b, true)?;
            if history.contains(&p) {
                assert!(matches!(
                    f.circuit(0, 5).unwrap().survey.as_ref().unwrap().transfer,
                    Some(Transfer::Observed | Transfer::Blocked)
                ));
            }
            if p != ID
                && !matches!(
                    f.circuit(0, 5).unwrap().survey.as_ref().unwrap().transfer,
                    Some(Transfer::Observed | Transfer::Blocked)
                )
            {
                continue;
            }
            preserved += usize::from(correct(&f.output().data()[5 * D..], &env.answer(w, p, xy)));
            checked += 1;
        }
    }
    let repr = m.evolution().representations();
    let found = relations(&m);
    let truth = env.dependencies(layouts);
    Ok(json!({
        "seed":w.seed,"environment":env,"history":history,"log":log,"n":n,"eligible":eligible,
        "old_hits":preserved,"old_n":checked,"changes":changes,"change_from_v6":from_old,
        "hits":hits,"false_use":false_use,"missed":missed,"local":gated,"local_correct":consistent,
        "truth":truth,"found":found,"initial_found":relations(&before),"random_found":relations(&random),
        "representation":repr,"cut_checks":cut_checks,"relay":[propagated,relay_checks],
        "snap_bytes":snap.len(),"events":m.evolution().observations()
    }))
}

fn relations(m: &GeneralCra) -> BTreeSet<Relation> {
    m.evolution()
        .representations()
        .into_iter()
        .flat_map(|r| r.contexts)
        .flat_map(|c| c.conditions)
        .map(|d| d.relation)
        .collect()
}

fn main() -> Result<()> {
    let dev = std::env::args().any(|x| x == "--dev");
    let mut results = vec![];
    let old = [2027, 2029, 2039, 2053, 2063, 2069, 2081, 2083, 2087, 2089];
    let seeds: &[u64] = if dev { &[73, 11] } else { &old };
    for &seed in seeds {
        let w = World::new(seed);
        let base = start(&w)?;
        let layouts = permutations(seed);
        for env in Env::prior() {
            results.push(trial(&w, &base, &env, &layouts)?);
        }
        eprintln!("completed {seed}");
    }
    let fresh = [3079, 3083, 3089, 3109, 3119, 3121, 3137, 3163, 3167, 3169];
    let seeds: &[u64] = if dev { &[73] } else { &fresh };
    for &seed in seeds {
        let w = World::new(seed);
        let base = start(&w)?;
        let layouts = permutations(seed);
        for env in Env::novel(seed) {
            results.push(trial(&w, &base, &env, &layouts)?);
        }
        eprintln!("fresh {seed}");
    }
    if !dev {
        for seed in [4021, 4027, 4049, 4051, 4057, 4073, 4079, 4091, 4093, 4099] {
            let w = World::new(seed);
            results.push(trial(
                &w,
                &start(&w)?,
                &Env::shared(seed),
                &permutations(seed),
            )?);
            eprintln!("shared {seed}");
        }
    }
    let report = json!({"schema":"cra-native-evolution-v7","development":dev,"budget":BUDGET,
        "arms":["V6 initial","V7 initial","V6 same receipts","V7 active","V7 random"],
        "materials":MATERIAL,"results":results});
    println!("{}", serde_json::to_string_pretty(&report).unwrap());
    Ok(())
}
