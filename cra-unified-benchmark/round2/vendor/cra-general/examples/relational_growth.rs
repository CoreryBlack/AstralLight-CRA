//! Continual general CRA: generative associations from verified experience.
#[path = "relational_growth/association.rs"]
mod association;
#[path = "relational_growth/audit.rs"]
mod audit;
#[path = "relational_growth/conditional.rs"]
mod conditional;
#[path = "working_memory/task.rs"]
mod earlier;
#[path = "relational_growth/experience.rs"]
mod experience;
#[allow(dead_code)]
#[path = "continual_math/learner.rs"]
mod learner;
#[path = "relational_growth/review.rs"]
mod review;
#[path = "relational_growth/study.rs"]
mod study;
#[path = "relational_growth/transfer.rs"]
mod transfer;
use cra_general::{
    lm::{GeneralCraLm, working::WorkingMode},
    train::Trainer,
};
use experience::{Experience, unpack};
use learner::{Example, Pool, generate};
use serde_json::json;
use std::{
    env, fs,
    path::{Path, PathBuf},
};
type R<T> = Result<T, Box<dyn std::error::Error + Send + Sync>>;
const SEEDS: [u64; 3] = [101, 211, 307];

fn root() -> PathBuf {
    env::var_os("CRA_MATH_PARENT")
        .map(PathBuf::from)
        .unwrap_or_else(|| "experiments/runs/cra-continual-math-v1/follow-fresh".into())
}
fn load(seed: u64) -> R<(Trainer, Vec<Example>)> {
    let path = root().join(format!("b-{seed}"));
    let t = Trainer::load_checkpoint(path.join("model.ckpt"))?;
    assert_eq!(
        t.model()
            .weights()
            .iter()
            .map(|(_, w)| w.numel())
            .sum::<usize>(),
        8478
    );
    let bank = fs::read_to_string(path.join("history.txt"))?
        .lines()
        .map(unpack)
        .collect::<R<Vec<_>>>()?;
    assert_eq!(bank.len(), 743);
    Ok((t, bank))
}
fn predictions(m: &GeneralCraLm, rows: &[Example]) -> R<Vec<String>> {
    let queries = rows.iter().map(|e| e.prompt.as_str()).collect::<Vec<_>>();
    generate(m, &queries, WorkingMode::Learned)
}
fn correct(m: &GeneralCraLm, rows: &[Example]) -> R<usize> {
    Ok(predictions(m, rows)?
        .iter()
        .zip(rows)
        .filter(|(x, e)| **x == e.answer)
        .count())
}
fn prepare(dir: &Path, seed: u64, shuffle: bool) -> R<()> {
    let (mut t, bank) = load(seed)?;
    let name = if shuffle { "broken" } else { "linked" };
    let exp = study::replay_history(t.model(), &bank, seed, name)?;
    let loss = association::fit(&mut t, &exp.pairs, &Pool::new(&bank)?, seed)?;
    t.save_checkpoint(dir.join(format!("{name}-{seed}.ckpt")))?;
    let old = correct(t.model(), &bank)?;
    eprintln!(
        "{name}-{seed}: {} verified, {} held, {} pairs, old {old}, final loss {}",
        exp.correct,
        exp.held(),
        exp.pairs.len(),
        loss[loss.as_array().unwrap().len() - 1]
    );
    fs::write(
        dir.join(format!("{name}-{seed}.json")),
        serde_json::to_vec_pretty(
            &json!({"seed":seed,"arm":name,"steps":t.step_count(),"correct":exp.correct,"fit_pairs":exp.pairs.len(),"held":exp.held(),"loss":loss,"old":old}),
        )?,
    )?;
    Ok(())
}
fn parallel(f: impl Fn(u64) -> R<()> + Sync) -> R<()> {
    std::thread::scope(|s| -> R<()> {
        let f = &f;
        let jobs = SEEDS.map(|seed| s.spawn(move || f(seed)));
        for job in jobs {
            job.join().expect("worker")?;
        }
        Ok(())
    })
}
fn main() -> R<()> {
    let args: Vec<_> = env::args().collect();
    match args.get(1).map(String::as_str) {
        Some("prepare") if args.len() == 3 => {
            let dir = Path::new(&args[2]);
            fs::create_dir(dir)?;
            for shuffled in [false, true] {
                parallel(|s| prepare(dir, s, shuffled))?;
            }
            Ok(())
        }
        Some("study" | "study-mixed") if args.len() == 5 => {
            let fit = Path::new(&args[2]);
            let out = Path::new(&args[3]);
            let data = Path::new(&args[4]);
            fs::create_dir(out)?;
            for arm in study::ARMS {
                parallel(|seed| study::study(fit, out, data, seed, arm, args[1] == "study-mixed"))?;
            }
            Ok(())
        }
        Some("review" | "review-mixed") if args.len() == 5 => {
            let out = Path::new(&args[3]);
            fs::create_dir(out)?;
            for arm in study::ARMS {
                parallel(|seed| {
                    review::review(
                        Path::new(&args[2]),
                        out,
                        Path::new(&args[4]),
                        arm,
                        seed,
                        args[1] == "review-mixed",
                    )
                })?;
            }
            Ok(())
        }
        Some("audit" | "conditional" | "transfer") if args.len() == 6 => {
            let [fit, run, review, data] = [2, 3, 4, 5].map(|i| Path::new(&args[i]));
            match args[1].as_str() {
                "audit" => audit::audit(fit, run, review, data),
                "conditional" => conditional::test(fit, run, review, data),
                _ => transfer::transfer(fit, run, review, data),
            }
        }
        Some("infer") if args.len() == 5 => {
            let p = Trainer::load_checkpoint(&args[2])?;
            println!(
                "{}",
                conditional::answer(p.model(), &args[3], &args[4])?
                    .unwrap_or_else(|| "<unbound>".into())
            );
            Ok(())
        }
        Some("inspect") if args.len() == 5 => {
            let seed = args[3].parse()?;
            let (t, bank) = load(seed)?;
            let exp = Experience::collect(t.model(), &bank)?;
            let p = Trainer::load_checkpoint(&args[2])?;
            let (_, v) = association::imagine(p.model(), &exp, &bank, &[unpack(&args[4])?])?;
            println!("{v}");
            Ok(())
        }
        _ => Err("usage: relational_growth prepare FIT | study[-mixed] FIT RUN DATA | review[-mixed] RUN REVIEW DATA | audit|conditional|transfer FIT RUN REVIEW DATA | infer MODEL FACT QUERY | inspect MODEL SEED FACT".into()),
    }
}

#[cfg(test)]
#[path = "relational_growth/tests.rs"]
mod tests;
