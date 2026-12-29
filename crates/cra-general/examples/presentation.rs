//! Counterfactual questions and transfer after a change of presentation.
//! The simulated world supplies consequences only after each actual forecast.
#[path = "presentation/language.rs"]
mod language;
#[path = "presentation/probe.rs"]
mod probe;
#[path = "reassociation/world.rs"]
mod world;
use cra_general::{
    Result,
    core::{
        Batch, GeneralCra,
        evolution::{Discovery, Finding, ReadMode, Transfer},
    },
    rng::SplitMix64,
};
use serde_json::{Value, json};
use world::{D, OBS, World, X, batch, correct};

type Layout = [usize; 6];
const ORIG: Layout = [0, 1, 2, 3, 4, 5];
const SWAP: Layout = [0, 4, 2, 3, 1, 5];
const MATERIAL: [(f64, f64); 6] = [
    (0.002, 0.03),
    (0.79, 0.15),
    (-0.003, 0.05),
    (0.001, 0.02),
    (-0.85, 0.91),
    (0.002, 0.06),
];
fn input(w: &World, layout: Layout, x: f64, v: f64) -> Batch {
    let xs = w.query(x, v);
    batch(&layout.map(|i| xs[i]))
}
fn individual(w: &World, scale: f64) -> Result<GeneralCra> {
    let mut m = w.individual(Discovery::Pairwise, None)?;
    for (x, v) in OBS {
        let p = m.forward(&input(w, ORIG, x, v), true)?;
        m.observe(p, &w.goal(x, v, scale))?;
    }
    assert_eq!(m.evolution().discoveries().retained, 1);
    Ok(m)
}

fn answer(w: &World, positive: bool, x: f64, v: f64, scale: f64) -> X {
    if positive {
        w.goal(x, v, scale)
    } else {
        w.original(x)
    }
}
fn score(
    w: &World,
    m: &GeneralCra,
    layout: Layout,
    positive: bool,
    scale: f64,
    mode: ReadMode,
) -> Result<usize> {
    let mut hits = 0;
    for i in 0..32 {
        let x = (i as f64 - 15.5) / 16. + 0.0021;
        let v = ((i * 13 % 32) as f64 - 15.5) / 16. - 0.0053;
        let p = m.forward_controlled(&input(w, layout, x, v), true, mode)?;
        hits += usize::from(correct(
            &p.output().data()[5 * D..],
            &answer(w, positive, x, v, scale),
        ));
    }
    Ok(hits)
}

fn introduce(m: &mut GeneralCra, w: &World, layout: Layout) -> Result<Finding> {
    // Both explanations and the actual result coincide here in both worlds.
    let p = m.forward(&input(w, layout, 0., 0.), true)?;
    assert!(correct(&p.output().data()[5 * D..], &w.original(0.)));
    Ok(m.observe(p, &w.original(0.))?.finding.unwrap())
}

fn ask(
    m: &mut GeneralCra,
    w: &World,
    layout: Layout,
    positive: bool,
    scale: f64,
) -> Result<Vec<Value>> {
    let materials = MATERIAL.map(|(x, v)| input(w, ORIG, x, v));
    let mut actions = vec![];
    for _ in 0..2 {
        if m.evolution().transfers().open == 0 {
            break;
        }
        let prior = m.snapshot()?;
        let Some(q) = m.challenge(&materials, materials.len())? else {
            break;
        };
        assert_eq!(prior, m.snapshot()?);
        // The evaluator identifies the environment's input only after selection.
        let j = MATERIAL
            .iter()
            .position(|&(x, v)| q.input == input(w, layout, x, v))
            .unwrap();
        let (x, v) = MATERIAL[j];
        let feedback = m.settle(q.pending, &answer(w, positive, x, v, scale))?;
        actions
            .push(json!({"material":j,"probes":q.probes,"gap":q.gap,"finding":feedback.finding}));
    }
    Ok(actions)
}

fn relay(w: &World, m: &GeneralCra, scale: f64) -> Result<usize> {
    let mut hits = 0;
    for i in 0..32 {
        let x = (i as f64 - 15.5) / 16. + 0.0021;
        let v = ((i * 13 % 32) as f64 - 15.5) / 16. - 0.0053;
        let (mut xs, y) = w.continuation(x, v, scale);
        xs.swap(1, 4);
        let f = m.forward(&batch(&xs), true)?;
        hits += usize::from(correct(&f.output().data()[9 * D..], &y));
    }
    Ok(hits)
}

fn paired(w: &World, base: &GeneralCra, scale: f64) -> Result<Value> {
    let mut m = base.clone();
    let status = introduce(&mut m, w, SWAP)?;
    assert_eq!(status, Finding::Ambiguous);
    let mut branches = vec![];
    for positive in [true, false] {
        let mut model = m.clone();
        let pre = score(w, &model, SWAP, positive, scale, ReadMode::Full)?;
        let actions = ask(&mut model, w, SWAP, positive, scale)?;
        let full = score(w, &model, SWAP, positive, scale, ReadMode::Full)?;
        let mut random = 0;
        let mut random_correct = 0;
        // Equiprobable draws without replacement, same number of actual
        // consequences as the corresponding active branch.
        for i in 0..MATERIAL.len() {
            let ends = if actions.len() == 2 {
                0..MATERIAL.len()
            } else {
                i..i + 1
            };
            for j in ends {
                if actions.len() == 2 && i == j {
                    continue;
                }
                let mut b = m.clone();
                for k in [i, j].into_iter().take(actions.len()) {
                    let (x, v) = MATERIAL[k];
                    let p = b.forward(&input(w, SWAP, x, v), true)?;
                    b.settle(b.defer(p)?, &answer(w, positive, x, v, scale))?;
                }
                random += 1;
                random_correct += score(w, &b, SWAP, positive, scale, ReadMode::Full)?;
            }
        }
        branches.push(json!({
            "transfer_valid": positive, "pre": pre, "correct": full,
            "forced": score(w,&model,SWAP,positive,scale,ReadMode::ForceTransfer)?,
            "exact": score(w,&model,SWAP,positive,scale,ReadMode::ExactScope)?,
            "random_trials": random, "random_correct": random_correct, "actions": actions,
            "relay_positive": if positive { Some(relay(w,&model,scale)?) } else {None},
            "donor": score(w,&model,ORIG,true,scale,ReadMode::Full)?,
            "stats": model.evolution().transfers()
        }));
    }
    Ok(json!({"seed":w.seed,"scale":scale,"opening":status,"n":32,"branches":branches}))
}

fn permutations() -> Vec<Layout> {
    fn generate(mut a: Layout, i: usize, r: &mut Vec<Layout>) {
        if i == a.len() {
            r.push(a);
            return;
        }
        for j in i..a.len() {
            a.swap(i, j);
            generate(a, i + 1, r);
            a.swap(i, j);
        }
    }
    let mut r = vec![];
    generate(ORIG, 0, &mut r);
    assert_eq!(r.len(), 720);
    r
}

fn point(j: usize) -> (f64, f64) {
    (
        (j % 31) as f64 / 17. - 0.92,
        ((j * 11) % 37) as f64 / 21. - 0.9,
    )
}
fn layouts(w: &World, base: &GeneralCra, scale: f64) -> Result<Value> {
    let mut rng = SplitMix64::new(w.seed ^ 0x4e6f_7761);
    let mut all = permutations();
    all.retain(|l| l != &ORIG && l != &SWAP);
    for i in (1..all.len()).rev() {
        all.swap(i, rng.next_u64() as usize % (i + 1));
    }
    let (experienced, novel) = all.split_at(8);
    let mut rows = vec![];
    // Opposite consequences for the same input are confined to separate forks.
    for rule in 0..3 {
        let applies = |p: Layout| {
            let before = |a: usize, b: usize| {
                p.iter().position(|&v| v == a) < p.iter().position(|&v| v == b)
            };
            match rule {
                0 => true,
                1 => before(1, 4),
                _ => before(1, 4) == before(2, 5),
            }
        };
        let mut m = base.clone();
        let mut log = vec![];
        for &layout in experienced {
            let finding = introduce(&mut m, w, layout)?;
            let acts = ask(&mut m, w, layout, applies(layout), scale)?;
            log.push(
                json!({"layout":layout,"opening":finding,"valid":applies(layout),"asked":acts}),
            );
        }
        let probe = probe::run(w, &m, scale, novel, applies)?;
        let snap = m.snapshot()?;
        let mut copy = w.empty()?;
        copy.restore(&snap)?;
        let mut counts = [0; 4];
        let (mut proposed, mut bad, mut valid, mut conflict) = (0, 0, 0, 0);
        for (j, layout) in novel.iter().copied().chain([SWAP]).enumerate() {
            let (x, v) = point(j);
            let q = input(w, layout, x, v);
            let good = applies(layout);
            valid += usize::from(good);
            let y = answer(w, good, x, v, scale);
            let p = m.forward(&q, true)?;
            let check = copy.forward_low_memory(&q, true)?;
            assert_eq!(p.output(), check.output());
            assert_eq!(p.circuit(0, 5), check.circuit(0, 5));
            let method = p
                .circuit(0, 5)
                .and_then(|c| c.survey.as_ref())
                .and_then(|s| s.transfer);
            if method == Some(Transfer::Inferred) {
                proposed += 1;
                bad += usize::from(!good);
            }
            conflict += usize::from(method == Some(Transfer::Conflict));
            counts[0] += usize::from(correct(&p.output().data()[5 * D..], &y));
            for (i, mode) in [
                ReadMode::ObservedOnly,
                ReadMode::ForceTransfer,
                ReadMode::ExactScope,
            ]
            .into_iter()
            .enumerate()
            {
                let p = m.forward_controlled(&q, true, mode)?;
                counts[i + 1] += usize::from(correct(&p.output().data()[5 * D..], &y));
            }
        }
        assert_eq!(m.snapshot()?, snap);
        let name = ["any", "precedence", "interaction"][rule];
        rows.push(json!({
            "rule": name, "probe": probe, "experience": log, "n": novel.len()+1,
            "stats": m.evolution().transfers(), "valid": valid, "inferred": proposed,
            "false_transfer": bad, "conflict": conflict, "full": counts[0],
            "observed_only": counts[1], "force": counts[2], "exact": counts[3],
            "original": score(w,&m,ORIG,true,scale,ReadMode::Full)?,
            "swapped": score(w,&m,SWAP,applies(SWAP),scale,ReadMode::Full)?
        }));
    }
    Ok(json!({"seed":w.seed,"scale":scale,"worlds":rows}))
}
fn main() -> Result<()> {
    let dev = std::env::args().any(|x| x == "--dev");
    let seeds: &[u64] = if dev {
        &[73]
    } else {
        &[101, 211, 307, 401, 503, 601, 709, 811, 907, 1009]
    };
    let mut tokens = vec![];
    let mut pairs = vec![];
    let mut generalization = vec![];
    for &seed in seeds {
        let w = World::new(seed);
        for alphabet in 0..4 {
            tokens.push(language::run(seed, alphabet)?);
        }
        for scale in [1., -0.9] {
            let base = individual(&w, scale)?;
            pairs.push(paired(&w, &base, scale)?);
            generalization.push(layouts(&w, &base, scale)?);
        }
        eprintln!("completed {seed}");
    }
    let mut additional = vec![];
    if !dev {
        for seed in [2027, 2029, 2039, 2053, 2063, 2069, 2081, 2083, 2087, 2089] {
            let w = World::new(seed);
            let base = individual(&w, 1.)?;
            additional.push(layouts(&w, &base, 1.)?);
            eprintln!("additional {seed}");
        }
    }
    let report = json!({
        "schema": "cra-native-evolution-v6", "development": dev, "additional": additional,
        "tokens": tokens, "materials": MATERIAL, "paired": pairs, "generalization": generalization
    });
    println!("{}", serde_json::to_string_pretty(&report).unwrap());
    Ok(())
}
