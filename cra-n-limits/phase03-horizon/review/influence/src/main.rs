//! Sensitivity analysis at a fixed offer. The original policy is linked directly.
use cra_general::train::native::discover::horizon::{
    Decision, Effect, Journal, Policy, View, delta, outcome, sum,
};
use serde::Deserialize;
use serde_json::json;
use std::io::BufRead;
#[derive(Deserialize)]
struct Record {
    decision: Decision,
    effect: Effect,
}
#[derive(Deserialize)]
struct Run {
    steps: [Record; 4],
    history: Journal,
}
fn features(x: &View) -> Vec<f64> {
    [x[2], delta(x[2], x[1]), delta(x[2], x[0])]
        .into_iter()
        .flatten()
        .collect()
}
fn dot(x: &[f64], y: &[f64]) -> f64 {
    x.iter().zip(y).map(|(a, b)| a * b).sum()
}
fn orthogonalize(basis: &[Vec<f64>], mut a: Vec<f64>) -> Vec<f64> {
    for _ in 0..2 {
        for row in basis {
            let d = dot(&a, row);
            for (v, u) in a.iter_mut().zip(row) {
                *v -= d * u;
            }
        }
    }
    a
}
fn context(j: &Journal, x: &View) -> (usize, f64) {
    let mut basis = vec![];
    for e in &j.experiences {
        let rem = orthogonalize(&basis, features(&e.signals));
        let norm = dot(&rem, &rem).sqrt();
        if norm > 1.0e-10 {
            basis.push(rem.into_iter().map(|v| v / norm).collect());
        }
    }
    let q = features(x);
    let residual = orthogonalize(&basis, q.clone());
    let outside = if dot(&q, &q) == 0. {
        0.
    } else {
        dot(&residual, &residual) / dot(&q, &q)
    };
    assert!((0.0..=1.0000000001).contains(&outside));
    (basis.len(), outside)
}
fn main() {
    for input in std::io::stdin().lock().lines() {
        let run: Run = serde_json::from_str(&input.unwrap()).unwrap();
        let mut j = Journal::default();
        let mut report = vec![];
        for (i, step) in run.steps.into_iter().enumerate() {
            let obs = step.decision.observed;
            let actual = j.decide(obs, Policy::Delayed, false);
            assert_eq!(
                serde_json::to_vec(&actual).unwrap(),
                serde_json::to_vec(&step.decision).unwrap()
            );
            let (rank, outside) = context(&j, &obs);
            let mut partials = vec![];
            let mut rebuilt = outcome(obs[2]);
            for (row, &v) in j.experiences.iter().zip(&actual.weights) {
                let a = delta(row.delayed, outcome(row.signals[2])).map(|d| d * v);
                for (b, x) in rebuilt.iter_mut().zip(a) {
                    *b += x;
                }
                partials.push(a);
            }
            assert_eq!(rebuilt, actual.forecast);
            let mut choices = vec![];
            let mut test = |name: String, source: &Journal, policy: Policy| {
                let other = source.decide(obs, policy, false);
                if name == "none" {
                    assert_eq!(other.change, actual.votes[2]);
                }
                if name == "toggle_accept" {
                    assert_eq!(
                        serde_json::to_vec(&other).unwrap(),
                        serde_json::to_vec(&actual).unwrap()
                    );
                }
                choices.push(
                    json!({"edit":name,"change":other.change,"forecast":other.forecast,
                    "score":sum(other.forecast)/4.}),
                );
            };
            test("none".into(), &Journal::default(), Policy::Delayed);
            test("rotate".into(), &j, Policy::DelayShuffled);
            test("negate".into(), &j, Policy::DelayNegated);
            let mut cut = j.clone();
            cut.experiences.truncate(2);
            test("freeze".into(), &cut, Policy::Delayed);
            let mut toggle = j.clone();
            for p in &mut toggle.experiences {
                p.accepted = !p.accepted;
            }
            test("toggle_accept".into(), &toggle, Policy::Delayed);
            for (name, offset) in [("old", 2), ("new", 0)] {
                let mut replaced = j.clone();
                for p in &mut replaced.experiences {
                    let a = outcome(p.signals[2]);
                    p.delayed[offset..offset + 2].copy_from_slice(&a[offset..offset + 2]);
                }
                test(name.into(), &replaced, Policy::Delayed);
            }
            for n in 0..i {
                let mut c = j.clone();
                c.experiences.remove(n);
                test(format!("drop{n}"), &c, Policy::Delayed);
            }
            report.push(
                json!({"prior":i,"rank":rank,"outside":outside,"parts":partials,
                "coef":actual.weights,"score":sum(actual.forecast)/4.,"chosen":actual.change,
                "controls":choices}),
            );
            // No current outcome can affect any of the above decisions.
            j.remember(&actual, step.effect, Policy::Delayed);
        }
        assert_eq!(
            serde_json::to_value(&j).unwrap(),
            serde_json::to_value(&run.history).unwrap()
        );
        println!("{}", serde_json::to_string(&report).unwrap());
    }
}
#[test]
fn orthogonality() {
    let x = orthogonalize(&[vec![1., 0., 0.], vec![0., 1., 0.]], vec![1., 2., 3.]);
    assert_eq!(x, [0., 0., 3.]);
}
