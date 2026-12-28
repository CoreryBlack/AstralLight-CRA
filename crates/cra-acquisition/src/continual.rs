#![forbid(unsafe_code)]
//! Explicitly opt-in driver for a future A -> B supervised control.
//! It does not participate in any inference, evidence or test command.
use anyhow::{Context, Result, ensure};
use cra_acquisition::{
    Strategy,
    baselines::{Arm, CONTEXT, Continual, Memory, VOCAB},
    neural::CraBaseline,
    protocol::{Protocol, neural_start, transcript_id},
};
use serde_json::json;
use std::{env, fs, path::Path};

fn main() -> Result<()> {
    let args: Vec<_> = env::args().skip(1).collect();
    ensure!(
        args.len() == 8 && args[0] == "--enable-weight-updates",
        "expected explicit update flag, initial checkpoint, new directory, A seed, B seed, query budget, policy and learning rate"
    );
    let strategy = if args[6] == "active" {
        Strategy::Disagreement
    } else {
        Strategy::Random(
            args[6]
                .strip_prefix("random=")
                .context("invalid policy")?
                .parse()?,
        )
    };
    let plan = Protocol {
        seed_a: args[3].parse()?,
        seed_b: args[4].parse()?,
        questions: args[5].parse()?,
        strategy,
    };
    let [a, b] = plan.pair()?;
    let [left, right] = plan.contacts()?;
    let limit = left.len() + right.len();
    let lr: f64 = args[7].parse()?;
    let mut teacher = Continual::new(true, limit, lr)?;
    let mut model = neural_start(&args[1])?;
    let initial = model.fingerprint();
    let start = model.steps();
    let root = Path::new(&args[2]);
    fs::create_dir(root)?;
    let m = Memory::default();
    let before = a.score_neural(&model, &m, Arm::Bare)?;
    teacher.apply(&mut model, &left)?;
    let save_and_restore = |model: &CraBaseline, name: &str| -> Result<CraBaseline> {
        let path = root.join(name);
        model.save(&path)?;
        let loaded = CraBaseline::load_checked(&path, VOCAB, CONTEXT, model.steps())?;
        ensure!(
            loaded.fingerprint() == model.fingerprint(),
            "different model after reload"
        );
        Ok(loaded)
    };
    model = save_and_restore(&model, "after-a.bin")?;
    let first = a.score_neural(&model, &m, Arm::Bare)?;
    teacher.apply(&mut model, &right)?;
    model = save_and_restore(&model, "after-b.bin")?;
    let second = b.score_neural(&model, &m, Arm::Bare)?;
    let retained = a.score_neural(&model, &m, Arm::Bare)?;
    ensure!(
        model.steps() - start == limit as u64,
        "step budget mismatch"
    );
    let report = json!({"schema":"cra-continual-control-v1","protocol":plan,"initial_weights":initial,
        "final_weights":model.fingerprint(),"initial_step":start,"untrained_initializer":start==0,"optimizer_steps":limit,
        "learning_rate":lr,"transcripts":[transcript_id(&left)?,transcript_id(&right)?],
        "target_tokens":limit,"contacts":[left.len(),right.len()],
        "before_a":before,"after_a":first,"after_b":second,"a_after_b":retained});
    fs::write(
        root.join("completed.json"),
        serde_json::to_vec_pretty(&report)?,
    )?;
    Ok(())
}
