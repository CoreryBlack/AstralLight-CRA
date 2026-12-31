//! Prospective verification under frozen parameters. No optimizer or old weights.
#[path = "reassociation/tokens.rs"]
mod tokens;
#[path = "reassociation/world.rs"]
mod world;
use cra_general::{
    Result,
    core::evolution::{Discovery, ReadMode},
};
use serde_json::{Value, json};
use world::{D, OBS, World, batch, correct};

const N: usize = 32;
fn run(
    w: &World,
    policy: Discovery,
    scale: f64,
    omit: Option<usize>,
    noise: bool,
) -> Result<Value> {
    let mut m = w.individual(policy, omit)?;
    let prior = m.clone();
    let mut history = vec![];
    for (j, (x, v)) in OBS.into_iter().enumerate() {
        let f = m.forward(&batch(&w.query(x, v)), true)?;
        let c = f.circuit(0, 5).cloned();
        let survey = c.as_ref().and_then(|s| s.survey.clone());
        let y = if noise && j != 0 {
            w.original(x)
        } else {
            w.goal(x, v, scale)
        };
        let ok = correct(&f.output().data()[D * 5..], &y);
        let r = m.observe(f, &y)?;
        history.push(json!({"compared":r.compared,"finding":r.finding,"survey":survey,"correct":ok,"discoveries":m.evolution().discoveries()}));
    }
    let bytes = m.snapshot()?;
    let mut restored = w.empty()?;
    restored.restore(&bytes)?;
    assert_eq!(restored.snapshot()?, bytes);
    assert_eq!(m.weights(), prior.weights());
    let mut full = 0;
    let mut base = 0;
    let mut active = 0;
    let mut route = Value::Null;
    let mut retained = 0;
    let mut lost = 0;
    let mut linear = 0;
    let mut cut = 0;
    let mut collapsed = 0;
    let mut resolved = 0;
    let mut reordered = 0;
    let mut continuation = 0;
    let mut continued = 0;
    let mut no_continuation = 0;
    let mut tail = Value::Null;
    for j in 0..N {
        let x = (j as f64 - 15.5) / 16. + 0.0021;
        let v = ((j * 13 % N) as f64 - 15.5) / 16. - 0.0053;
        let b = batch(&w.query(x, v));
        let y = if noise {
            w.original(x)
        } else {
            w.goal(x, v, scale)
        };
        let f = m.forward(&b, true)?;
        let c = f.circuit(0, 5);
        let applied = c.is_some_and(|c| c.survey.as_ref().is_some_and(|s| s.applied));
        if j == 0 && policy == Discovery::Hnsw {
            route = json!(c)
        }
        active += usize::from(applied);
        let ok = |ys: &[f64]| usize::from(correct(&ys[5 * D..], &y));
        full += ok(f.output().data());
        let copy = restored.forward_low_memory(&b, true)?;
        assert_eq!(copy.output(), f.output());
        assert_eq!(copy.circuit(0, 5), c);
        base += ok(m
            .forward_controlled(&b, true, ReadMode::NoDiscovery)?
            .output()
            .data());
        if policy == Discovery::Hnsw && omit.is_none() && !noise {
            linear += ok(m
                .forward_controlled(&b, true, ReadMode::LinearOnly)?
                .output()
                .data());
            let edge = c
                .filter(|_| applied)
                .and_then(|p| p.edges().first().copied());
            let mode = edge.map_or(ReadMode::NoDiscovery, ReadMode::WithoutEdge);
            cut += ok(m.forward_controlled(&b, true, mode)?.output().data());
            let (xs, y2) = w.continuation(x, v, scale);
            let q = batch(&xs);
            let f2 = m.forward(&q, true)?;
            let off = m.forward_controlled(&q, true, ReadMode::NoContinuation)?;
            let end = xs.len() - 1;
            if j == 0 {
                tail = json!(f2.circuit(0, end));
            }
            continuation += usize::from(correct(&f2.output().data()[end * D..], &y2));
            no_continuation += usize::from(correct(&off.output().data()[end * D..], &y2));
            continued += usize::from(
                f2.circuit(0, end)
                    .is_some_and(|c| c.firings.iter().any(|h| h.prior_position == Some(5))),
            );
            let mut permuted = w.query(x, v);
            permuted.swap(1, 4);
            reordered += ok(m.forward(&batch(&permuted), true)?.output().data());
            // Match the old prediction while varying the input. Both new
            // predictions must agree with the environment independently.
            let pair = [0.13, 0.93].map(|v| batch(&w.query(x, v)));
            let a = m.forward_controlled(&pair[0], true, ReadMode::NoDiscovery)?;
            let b = m.forward_controlled(&pair[1], true, ReadMode::NoDiscovery)?;
            let same = a.value("population_value").unwrap().data()[5 * D..]
                .iter()
                .zip(&b.value("population_value").unwrap().data()[5 * D..])
                .all(|(x, y)| (x - y).abs() < 1e-8);
            collapsed += usize::from(same);
            resolved += usize::from(
                same && correct(
                    &m.forward(&pair[0], true)?.output().data()[5 * D..],
                    &w.goal(x, 0.13, scale),
                ) && correct(
                    &m.forward(&pair[1], true)?.output().data()[5 * D..],
                    &w.goal(x, 0.93, scale),
                ),
            );
            for (xs, z) in w.old(x, v) {
                let q = batch(&xs);
                let offset = D * (xs.len() - 1);
                let before = prior.forward(&q, true)?;
                let after = m.forward(&q, true)?;
                if correct(&before.output().data()[offset..], &z) {
                    retained += 1;
                    lost += usize::from(!correct(&after.output().data()[offset..], &z));
                }
            }
        }
    }
    assert_eq!(m.snapshot()?, bytes);
    Ok(
        json!({"seed":w.seed,"scale":scale,"policy":format!("{policy:?}"),"omitted":omit,"noise":noise,"feedback":history,
 "n":N,"correct":full,"without_discovery":base,"active":active,"route":route,"bytes":bytes.len(),"tail":tail,
 "ablation":(policy==Discovery::Hnsw && omit.is_none() && !noise).then_some(json!({"linear":linear,"cut":cut,"formerly_correct":retained,"lost":lost,"collapsed_pairs":collapsed,"resolved_pairs":resolved,"swapped_cues":reordered,"continued":continued,"continuation":continuation,"no_continuation":no_continuation}))}),
    )
}
// Only one fork receives the missing view. Neither gets another
// demonstration of the two triggering inputs, even after a restart.
fn late(w: &World) -> Result<Value> {
    let mut m = w.individual(Discovery::Hnsw, Some(3))?;
    let mut start = vec![];
    for (x, v) in OBS[..2].iter().copied() {
        let p = m.forward(&batch(&w.query(x, v)), true)?;
        start.push(m.observe(p, &w.goal(x, v, 1.))?.finding);
    }
    let mut results = vec![];
    for added in [false, true] {
        let mut resumed = w.empty()?;
        resumed.restore(&m.snapshot()?)?;
        for j in 0..25 {
            let i = j * 7 % 25;
            let (xs, y) = w.old((i % 5) as f64 * 0.55 - 1.1, (i / 5) as f64 * 0.55 - 1.1)
                [if added { 3 } else { 2 }]
            .clone();
            resumed.observe(resumed.forward(&batch(&xs), true)?, &y)?;
        }
        let mut next = vec![];
        for (x, v) in [OBS[2], OBS[3], (0.24, 0.84)] {
            let p = resumed.forward(&batch(&w.query(x, v)), true)?;
            next.push(resumed.observe(p, &w.goal(x, v, 1.))?.finding);
        }
        let mut score = 0;
        let mut triggers = 0;
        for (i, (x, v)) in OBS[..2]
            .iter()
            .copied()
            .chain((0..N).map(|j| {
                (
                    (j as f64 - 15.5) / 16. + 0.0021,
                    ((j * 13 % N) as f64 - 15.5) / 16. - 0.0053,
                )
            }))
            .enumerate()
        {
            let p = resumed.forward(&batch(&w.query(x, v)), true)?;
            let ok = usize::from(correct(&p.output().data()[5 * D..], &w.goal(x, v, 1.)));
            if i < 2 {
                triggers += ok;
            } else {
                score += ok;
            }
        }
        results.push(json!({"new_view":added,"next":next,"correct":score,"n":N,"original_pair_correct":triggers,"discoveries":resumed.evolution().discoveries()}));
    }
    Ok(json!({"seed":w.seed,"start":start,"forks":results}))
}

fn main() -> Result<()> {
    let mut rows = vec![];
    let mut symbols = vec![];
    let mut resumed = vec![];
    let dev = std::env::args().any(|x| x == "--dev");
    let seeds: &[u64] = if dev {
        &[73, 11]
    } else {
        &[101, 211, 307, 401, 503, 601, 709, 811, 907, 1009]
    };
    for &seed in seeds {
        let w = World::new(seed);
        resumed.push(late(&w)?);
        for alphabet in 0..4 {
            for policy in [
                Discovery::Hnsw,
                Discovery::Exact,
                Discovery::Random(seed ^ alphabet),
                Discovery::SeedsOnly,
                Discovery::Disabled,
            ] {
                symbols.push(tokens::run(seed, alphabet, policy)?);
            }
        }
        for scale in [1., -0.9] {
            for policy in [
                Discovery::Hnsw,
                Discovery::Exact,
                Discovery::Random(seed),
                Discovery::SeedsOnly,
                Discovery::Disabled,
            ] {
                rows.push(run(&w, policy, scale, None, false)?);
            }
        }
        rows.push(run(&w, Discovery::Hnsw, 1., Some(3), false)?);
        rows.push(run(&w, Discovery::Hnsw, 1., None, true)?);
    }
    println!("{}",serde_json::to_string_pretty(&json!({"schema":"cra-native-evolution-v5","development":dev,"events":OBS,"results":rows,"symbols":symbols,"late":resumed})).unwrap());
    Ok(())
}
