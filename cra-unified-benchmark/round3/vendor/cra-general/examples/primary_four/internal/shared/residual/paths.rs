//! Discover and check candidate relationships from confirmed experiences.
use super::*;
#[path = "paths/diagnosis.rs"]
mod diagnosis;
#[path = "paths/engine.rs"]
mod engine;
#[path = "paths/eval.rs"]
mod eval;
#[path = "paths/experience.rs"]
mod experience;
#[path = "paths/fit.rs"]
mod fit;
#[path = "paths/guard.rs"]
mod guard;
#[path = "paths/history.rs"]
pub(super) mod history;
#[path = "paths/policy.rs"]
mod policy;
#[path = "paths/relations.rs"]
mod relations;
#[path = "paths/report.rs"]
mod report;
use relations::{Graph, inspect};
fn write_file(path: &Path, name: &str, v: &impl Serialize) -> Fallible<()> {
    fs::write(path.join(name), serde_json::to_vec(v)?)?;
    Ok(())
}
pub(super) fn run(args: &[String]) -> Fallible<()> {
    match args {
        [cmd, rest @ ..] if cmd == "trace" => history::run(rest),
        [cmd, rest @ ..] if cmd == "experience" => experience::run(rest),
        [cmd, src] if cmd == "bench" => engine::bench(&load(src)?),
        [cmd, r, out] if cmd == "report" => report::make(Path::new(r), Path::new(out)),
        [cmd, src, p, a, op, b] if cmd == "safe" => {
            let (t, g) = policy::load_pair(src, p)?;
            let task = parse_task(a, op, b)?;
            let attempt = g.solve(t.model(), task)?;
            println!(
                "{}",
                serde_json::to_string_pretty(
                    &json!({"safe":guard::strict(&attempt,task),"original":attempt})
                )?
            );
            Ok(())
        }
        [cmd, src, p] if cmd == "guard" => guard::audit(src, p),
        [cmd, src, s] if cmd == "diagnose" => diagnosis::audit(src, s.parse()?),
        [cmd, parent, root, out] if cmd == "eval" => {
            eval::suite(parent, Path::new(root), Path::new(out))
        }
        [cmd, src, out] if cmd == "calibrate" => policy::calibrate(src, Path::new(out)),
        [cmd, src, p, a, op, b] if cmd == "ask" => {
            let (t, g) = policy::load_pair(src, p)?;
            println!(
                "{}",
                serde_json::to_string_pretty(&g.solve(t.model(), parse_task(a, op, b)?)?)?
            );
            Ok(())
        }
        [cmd, src] if cmd == "discover" => {
            println!(
                "{}",
                relations::learn(load(src)?.model(), &subset("train"))?.1
            );
            Ok(())
        }
        [cmd, src, out, s] if cmd == "train" => fit::train(src, Path::new(out), s.parse()?),
        _ => Err("paths bench | discover | train | calibrate | eval | ask | safe | diagnose | guard | report".into()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::BTreeSet;
    #[test]
    fn new_items_are_outside_training_families() -> Fallible<()> {
        let mut old = BTreeSet::new();
        let mut all = BTreeSet::new();
        for name in ["train", "dev", "test", "transfer", "fresh", "far", "sealed"] {
            for x in split(name)? {
                old.insert(x.group);
                all.insert((x.op, x.a, x.b));
            }
        }
        let train: BTreeSet<_> = subset("train").into_iter().map(|x| x.group).collect();
        for (name, n) in [("reverse", 74), ("novel", 48), ("extension", 80)] {
            let cases = eval::cases(name)?;
            assert_eq!(cases.len(), n);
            for x in cases {
                assert!(!train.contains(&x.group));
                assert_eq!(old.contains(&x.group), name == "reverse");
                assert!(all.insert((x.op, x.a, x.b)));
                assert!(match x.op {
                    0 => x.a + x.b == x.answer,
                    1 => x.a - x.b == x.answer,
                    2 => x.a * x.b == x.answer,
                    3 => x.a == x.b * x.answer,
                    _ => false,
                });
            }
        }
        Ok(())
    }
    #[test]
    fn cached_write_loss_and_derivative_match_native_model() -> Fallible<()> {
        let cfg = LmConfig::new(V, 32, 4, 4, 7)?;
        let m = GeneralCraLm::new(cfg, init_lm(&cfg, 77))?;
        let ds: Vec<_> = subset("train")
            .iter()
            .step_by(3)
            .map(|x| ((Task::from(x), 1), x.answer))
            .collect();
        let cache = engine::cache(&m, &ds)?;
        let mut rng = SplitMix64::new(71);
        let step: Vec<_> = (0..engine::P).map(|_| rng.unit() * 0.1 - 0.05).collect();
        let changed = engine::adjusted(&m, &step);
        let mut full = objective(&changed, &ds)?;
        let offset: usize = m
            .weights()
            .iter()
            .take_while(|(name, _)| name.as_str() != engine::MATRIX)
            .map(|(_, w)| w.numel())
            .sum();
        full.grad = full.grad[offset..offset + engine::P].to_vec();
        let reduced = engine::cpu(&cache, &step);
        assert!((full.loss - reduced.loss).abs() < 1e-11);
        assert!(
            full.grad
                .iter()
                .zip(reduced.grad)
                .all(|(x, y)| (x - y).abs() < 1e-10)
        );
        Ok(())
    }
    #[test]
    fn calibration_rejects_a_known_harmful_change() {
        let mut b = policy::Bound::default();
        b.observe(1., Some(0.5));
        assert!(!b.safe(1., 0.5));
        assert!(b.safe(2., 0.5));
        assert!(!b.safe(5., 1.2));
    }
    #[test]
    fn duplicate_paths_do_not_pass_the_guard() {
        let make = |a| relations::Check {
            link: relations::Link {
                from: 0,
                to: 1,
                order: [2, 0, 1],
            },
            input: [a, 3],
            expected: 4,
            prediction: 4.,
        };
        let q = Task { a: 3, b: 4, op: 0 };
        let mut v = policy::Attempt {
            raw: 6.,
            first: Some(6),
            last: Some(7),
            old: None,
            alone: None,
            proposed: Some(7),
            before: None,
            after: Some(relations::Evidence {
                checks: vec![make(7), make(7)],
                conflict: false,
                discrepancy: 0.,
                intrinsic: 0.,
            }),
        };
        assert_eq!(guard::strict(&v, q), Some(6));
        v.after.as_mut().unwrap().checks.push(make(8));
        assert_eq!(guard::strict(&v, q), Some(7));
        v.after.as_mut().unwrap().checks[0].prediction = 5.;
        assert_eq!(guard::strict(&v, q), Some(6));
    }
}
