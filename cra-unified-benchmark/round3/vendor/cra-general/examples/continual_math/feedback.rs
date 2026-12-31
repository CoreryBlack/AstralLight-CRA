//! Teacher-supplied corrections. The same checkpoint can be taught again.
//! The history is only accessed during learning. It is never used to answer.
use super::{Example, Part, Pool, R, SEEDS, generate, learner::Review, school};
use cra_general::{
    lm::{GeneralCraLm, working::WorkingMode},
    rng::SplitMix64,
    train::Trainer,
};
use serde_json::{Value, json};
use std::{collections::BTreeMap, fs, path::Path};

pub fn prompt(text: &str) -> R<String> {
    let s = text
        .replace('×', "*")
        .replace('÷', "/")
        .replace('−', "-")
        .replace(' ', "");
    let s = s.strip_suffix('=').unwrap_or(&s);
    if s.is_empty() || s.len() > 64 || s.contains('=') {
        return Err("expected one expression, up to 64 symbols".into());
    }
    Ok(format!("{s}="))
}
fn read(file: &Path) -> R<Vec<Example>> {
    let mut pairs = Vec::new();
    for line in fs::read_to_string(file)?
        .lines()
        .filter(|x| !x.trim().is_empty())
    {
        let (q, y) = line.split_once('=').ok_or("expected input=answer")?;
        let y = y.trim();
        if y.is_empty() || y.len() > 3 || !y.bytes().all(|b| b.is_ascii_digit()) {
            return Err("expected an answer with 1 to 3 digits".into());
        }
        pairs.push(Example::new(prompt(q)?, y));
    }
    if pairs.is_empty() {
        return Err("empty lesson".into());
    }
    Ok(pairs)
}
fn write(file: &Path, items: &[Example]) -> R<()> {
    let data = items
        .iter()
        .map(|x| format!("{}{}\n", x.prompt, x.answer))
        .collect::<String>();
    fs::write(file, data)?;
    Ok(())
}
fn predict(m: &GeneralCraLm, items: &[Example]) -> R<Vec<String>> {
    generate(
        m,
        &items.iter().map(|e| e.prompt.as_str()).collect::<Vec<_>>(),
        WorkingMode::Learned,
    )
}
fn changes(items: &[Example], before: &[String], after: &[String]) -> Value {
    let (mut retained, mut gained, mut lost) = (0, 0, 0);
    let mut rows = vec![];
    for ((q, x), y) in items.iter().zip(before).zip(after) {
        match (*x == q.answer, *y == q.answer) {
            (true, true) => retained += 1,
            (false, true) => gained += 1,
            (true, false) => lost += 1,
            _ => (),
        }
        rows.push(json!([q.prompt, x, y, q.answer]));
    }
    json!({"n":items.len(),"correct_before":retained+lost,"correct_after":retained+gained,"gained":gained,"lost":lost,"rows":rows})
}
pub fn teach(
    source: &Path,
    dir: &Path,
    file: &Path,
    history: Option<&Path>,
    protect: bool,
) -> R<()> {
    let mut t = Trainer::load_checkpoint(source)?;
    let mut ledger = BTreeMap::new();
    if let Some(old) = history {
        for e in read(old)? {
            ledger.insert(e.prompt, e.answer);
        }
    }
    let mut lesson = BTreeMap::new();
    for e in read(file)? {
        if let Some(other) = lesson.insert(e.prompt, e.answer.clone()) {
            if other != e.answer {
                return Err("inconsistent labels in lesson".into());
            }
        }
    }
    // New labels supersede earlier ones for the same prompt.
    for k in lesson.keys() {
        ledger.remove(k);
    }
    let examples = |m: BTreeMap<String, String>| {
        m.into_iter()
            .map(|(prompt, answer)| Example { prompt, answer })
            .collect::<Vec<_>>()
    };
    let old = examples(ledger);
    let recent = examples(lesson);
    let mut all = old.clone();
    all.extend(recent.clone());
    let recent_pool = Pool::new(&recent)?;
    let before = predict(t.model(), &old)?;
    let initial = predict(t.model(), &recent)?;
    fs::create_dir(dir)?;
    let start = t.step_count();
    let mut rng = SplitMix64::new(start ^ 0x7331);
    let mut regressions = vec![];
    for round in 0..8 {
        let (replay, lost) = Review::watch(t.model(), &all, Some(&before))?;
        regressions.push(lost);
        let lr = 0.0008 * (1. - 0.75 * round as f64 / 7.);
        for i in 0..100 {
            if i % 4 == 0 {
                recent_pool.update(&mut t, &mut rng, lr)?;
            } else {
                replay.update(&mut t, &mut rng, lr, protect)?;
            }
        }
    }
    let path = dir.join("model.ckpt");
    t.save_checkpoint(&path)?;
    let saved = Trainer::load_checkpoint(&path)?;
    assert_eq!(saved.model().weights(), t.model().weights());
    let prior = changes(&old, &before, &predict(saved.model(), &old)?);
    let acquired = changes(&recent, &initial, &predict(saved.model(), &recent)?);
    let report = json!({"protect":protect,"regressions":regressions,"start":start,"end":saved.step_count(),"prior":prior,"lesson":acquired});
    write(&dir.join("history.txt"), &all)?;
    fs::write(dir.join("report.json"), serde_json::to_vec(&report)?)?;
    eprintln!(
        "{}: lesson {} -> {} of {}, earlier {} -> {} of {}",
        dir.display(),
        acquired["correct_before"],
        acquired["correct_after"],
        recent.len(),
        prior["correct_before"],
        prior["correct_after"],
        old.len()
    );
    Ok(())
}

// Former development questions now form an explicitly labelled teaching set.
// No frozen test or transfer problems are passed into teach.
pub fn two_lessons(run: &Path, dir: &Path, arm: &str) -> R<()> {
    fs::create_dir(dir)?;
    let bank = school::lessons()
        .into_iter()
        .flat_map(|l| l.questions)
        .collect::<Vec<_>>();
    let history = dir.join("bank.txt");
    write(&history, &bank)?;
    let a = dir.join("a.txt");
    let b = dir.join("b.txt");
    write(&a, &school::single(Part::Dev, false))?;
    write(&b, &school::single(Part::Dev, true))?;
    for seed in SEEDS {
        let one = dir.join(format!("a-{seed}"));
        let two = dir.join(format!("b-{seed}"));
        teach(
            &run.join(format!("{arm}-{seed}-uniform.ckpt")),
            &one,
            &a,
            Some(&history),
            false,
        )?;
        teach(
            &one.join("model.ckpt"),
            &two,
            &b,
            Some(&one.join("history.txt")),
            false,
        )?;
        teach(
            &one.join("model.ckpt"),
            &dir.join(format!("protect-{seed}")),
            &b,
            Some(&one.join("history.txt")),
            true,
        )?;
    }
    Ok(())
}
