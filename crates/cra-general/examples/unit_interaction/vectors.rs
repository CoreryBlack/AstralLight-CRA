use cra_general::{
    Result, Tensor,
    core::{Batch, GeneralCra, evolution::ReadMode},
};
use serde_json::{Value, json};

#[path = "review.rs"]
pub mod review;

const D: usize = 8;
type X = [f64; D];
fn signal(i: usize, t: f64) -> X {
    let mut x = [0.; D];
    x[i] = 1.;
    if t != 0. {
        x[i + 1] = t;
    }
    x
}
fn batch(x: &[X]) -> Batch {
    Batch::new(
        Tensor::from_vec(vec![1, x.len(), D], x.concat()).unwrap(),
        None,
    )
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum World {
    CueOrder,
    Sign,
    PrefixOrder,
    Band,
}

impl World {
    fn swaps(self) -> &'static [bool] {
        match self {
            Self::Sign | Self::Band => &[false],
            _ => &[false, true],
        }
    }

    fn prompt(self, x: f64, swap: bool, relay: bool) -> Batch {
        let mut xs = vec![signal(0, x), signal(4, 0.), signal(5, 0.)];
        if swap {
            match self {
                Self::CueOrder => xs.swap(1, 2),
                Self::PrefixOrder => xs.swap(0, 1),
                _ => unreachable!(),
            }
        }
        if relay {
            xs.extend([signal(6, 0.), signal(7, 0.)]);
        }
        batch(&xs)
    }

    fn first_a(self, x: f64, swap: bool, invert: bool) -> bool {
        let label = match self {
            Self::Sign => x > 0.,
            Self::Band => x.abs() < 0.5,
            _ => !swap,
        };
        label ^ invert
    }
}

fn answer(x: f64, first_a: bool) -> f64 {
    if first_a { -(x + 0.75) } else { -x + 0.75 }
}

fn third(x: f64) -> X {
    signal(2, 0.4 + 0.6 * x)
}

pub fn teach(seed: u64) -> Result<GeneralCra> {
    let mut m = GeneralCra::fresh(D, 16, 8, seed)?;
    for j in 0..20 {
        let x = ((j * 7) % 20) as f64 / 6. - 1.6;
        for (cue, y) in [(4, x + 0.75), (5, -x)] {
            let p = m.forward(&batch(&[signal(0, x), signal(cue, 0.)]), true)?;
            m.observe(p, &signal(0, y))?;
        }
        let p = m.forward(&batch(&[signal(0, x), signal(6, 0.), signal(7, 0.)]), true)?;
        m.observe(p, &third(x))?;
    }
    assert_eq!(m.evolution().units().len(), 3);
    Ok(m)
}

pub fn run(base: &GeneralCra, seed: u64, world: World, invert: bool) -> Result<Value> {
    let mut m = base.clone();
    let before = m.evolution().units();
    let unit = |xs: &[X]| -> Result<u64> {
        let p = base.forward(&batch(xs), true)?;
        Ok(p.circuit(0, xs.len() - 1).unwrap().firings[0].unit)
    };
    let zero = signal(0, 0.);
    let a = unit(&[zero, signal(4, 0.)])?;
    let b = unit(&[zero, signal(5, 0.)])?;
    let c = unit(&[zero, signal(6, 0.), signal(7, 0.)])?;
    assert!(a != b && a != c && b != c);
    for x in [-0.95, 0.95, -0.64, 0.64, -0.37, 0.37, -0.16, 0.16] {
        for &swap in world.swaps() {
            let p = m.forward(&world.prompt(x, swap, false), true)?;
            let y = answer(x, world.first_a(x, swap, invert));
            let r = m.observe(p, &signal(0, y))?;
            assert_eq!(r.compared, 2, "{r:?}");
        }
    }
    assert_eq!(before, m.evolution().units());
    assert_eq!(m.weights(), base.weights());
    let state = m.snapshot()?;
    let mut restored = GeneralCra::fresh(D, 16, 8, seed)?;
    restored.restore(&state)?;
    assert_eq!(state, restored.snapshot()?);
    let mut result = json!({"seed":seed,"world":format!("{world:?}"),"invert":invert,
        "feedback":m.evolution().observations()-base.evolution().observations(),
        "context_scalars":m.evolution().context_scalars(),
        "contacts":m.evolution().edges().filter(|&e| m.evolution().context_observations(e).unwrap()>0)
           .map(|e|(e,m.evolution().credit(e),m.evolution().context_observations(e))).collect::<Vec<_>>()});
    if world == World::PrefixOrder {
        // Exact addresses from the real prefix, before the shared pair interaction.
        let mut traces = vec![];
        for swap in [false, true] {
            let x = 0.34375;
            let p = m.forward(&world.prompt(x, swap, true), true)?;
            let key = &p.value("population_address").unwrap().data()[16..32];
            let hidden = &p.value("stream_state").unwrap().data()[16..32];
            let prefix = &p.value("population_value").unwrap().data()[8..16];
            traces.push(
                json!({"x":x,"swap":swap,"key":key,"hidden":hidden,"prefix":prefix,
                "pair":p.circuit(0,2),"pair_output":p.output().data()[17],
                "third":p.circuit(0,4),"third_output":p.output().data()[35]}),
            );
        }
        assert_eq!(traces[0]["key"], traces[1]["key"]);
        assert_eq!(traces[0]["prefix"], traces[1]["prefix"]);
        assert_ne!(traces[0]["hidden"], traces[1]["hidden"]);
        result["traces"] = json!(traces);
    }
    for relay in [false, true] {
        let group = if relay { "third" } else { "pair" };
        let idx = if relay { 4 } else { 2 };
        for &(name, mode) in super::MODES {
            let mut score = super::Score::default();
            for j in 0..32 {
                let x = (j as f64 - 15.5) / 16.;
                for &swap in world.swaps() {
                    let input = world.prompt(x, swap, relay);
                    let p = if mode == ReadMode::Full {
                        let p = m.forward(&input, true)?;
                        let q = restored.forward_low_memory(&input, true)?;
                        assert_eq!(p.output(), q.output());
                        assert_eq!(p.circuit(0, idx), q.circuit(0, idx));
                        p
                    } else {
                        m.forward_controlled(&input, true, mode)?
                    };
                    let first_a = world.first_a(x, swap, invert);
                    let y = answer(x, first_a);
                    let expected = if relay { third(y) } else { signal(0, y) };
                    let pred = &p.output().data()[idx * D..];
                    let correct = pred.iter().zip(expected).all(|(p, y)| (p - y).abs() < 0.04);
                    let route = if first_a { [a, b, c] } else { [b, a, c] };
                    score.record(
                        p.circuit(0, idx),
                        &route[..if relay { 3 } else { 2 }],
                        correct,
                    );
                }
            }
            result[group][name] = score.counts();
        }
    }
    assert_eq!(m.snapshot()?, state);
    Ok(result)
}
