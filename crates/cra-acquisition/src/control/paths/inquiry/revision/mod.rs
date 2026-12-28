//! V9: failure-directed synthesis of observation bundles and retention tests.
use super::*;
use serde_json::{Value, json};
use std::collections::BTreeSet;
mod criteria;
mod experience;
mod methods;
use criteria::*;
use experience::{Panel, Probe};
use methods::*;
const LIMIT: usize = 10;
const KEYS: [&str; 6] = ["A", "B", "C", "D", "E", "F"];
fn pairs(n: usize) -> impl Iterator<Item = (usize, usize)> {
    (0..n).flat_map(move |i| (i + 1..n).map(move |j| (i, j)))
}
fn load(dir: &Path) -> Result<Vec<Study>> {
    KEYS.iter()
        .map(|k| Study::load(&dir.join(format!("{k}.json"))))
        .collect()
}

fn cycle(dir: &Path) -> Result<(Value, Book)> {
    let rows = load(dir)?;
    let mut envs = KEYS
        .iter()
        .map(|k| examiner(k))
        .collect::<Result<Vec<_>>>()?;
    let atoms = experience::atoms(&rows)?;
    let expanded = experience::grow(&atoms, &atoms);
    let holdout = experience::grow(&expanded, &atoms);
    let small = experience::panel(
        &rows,
        &mut envs,
        &atoms,
        &expanded,
        &[2, 3, 5, 7, 11],
        &[43, 37, 19, 13],
    )?;
    let missing = experience::indistinguishable(&small);
    ensure!(!missing.is_empty(), "no missing observation demonstrated");
    let (inventions, generated) = experience::invent(&small, &atoms)?;
    let source = experience::panel(
        &rows,
        &mut envs,
        &generated,
        &expanded,
        &[47, 37, 29, 23, 19],
        &[47, 41, 23, 17],
    )?;
    let clean = evaluate(&source, &portfolio(&source, false), false);
    let initial = derive(&clean, false)?;
    let plans = portfolio(&source, true);
    let challenged = evaluate(&source, &plans, true);
    let old = criteria::audit(initial, &challenged);
    let collision = alias(&challenged);
    ensure!(old.false_keeps > 0, "no revision needed");
    let revised = derive(&challenged, collision.is_some())?;
    let early = select(initial, clean.iter().map(|c| c.profile.clone()))?;
    let recovery = refine(&source, early.plan.clone(), true, LIMIT);
    let validation = experience::panel(
        &rows,
        &mut envs,
        &holdout,
        &expanded,
        &[211, 97, 43, 17, 7],
        &[53, 31, 11, 5],
    )?;
    let blind = portfolio(&validation, false);
    let selected = select(
        revised,
        blind
            .iter()
            .map(|p| Profile::new(&validation.probes, p.clone())),
    )?;
    let frozen = select(
        initial,
        blind
            .iter()
            .map(|p| Profile::new(&validation.probes, p.clone())),
    )?;
    let matched = select(
        initial,
        blind
            .iter()
            .filter(|p| p.len() == selected.plan.len())
            .map(|p| Profile::new(&validation.probes, p.clone())),
    )?;
    let cases = evaluate(&validation, &blind, true);
    let before = criteria::audit(initial, &cases);
    let after = criteria::audit(revised, &cases);
    let checks = assess(&validation, &selected.plan, true);
    let accepted = after.retained > 0
        && after.false_keeps == 0
        && after.false_rejections == 0
        && before.false_keeps > 0
        && checks.passes();
    let final_panel = experience::transfer(
        &rows,
        &mut envs,
        &validation,
        &[&matched.plan, &selected.plan],
        &expanded,
    )?;
    let n = selected.plan.len();
    let control = assess(&final_panel, &(0..n).collect(), true);
    let final_plan = (n..2 * n).collect::<Plan>();
    let result = assess(&final_panel, &final_plan, true);
    let accepted = accepted
        && result.passes()
        && revised.accepts(&Profile::new(&final_panel.probes, final_plan));
    let book = Book {
        criterion: revised,
        questions: final_panel.probes[n..]
            .iter()
            .map(|p| p.expression.clone())
            .collect(),
    };
    let collection_calls = [&small, &source, &validation, &final_panel]
        .iter()
        .map(|p| p.readings.len() * (p.probes.len() + p.future.len()))
        .sum::<usize>();
    Ok((
        json!({"optimizer_steps":0,"collection_calls":collection_calls,"missing":missing,"inventions":inventions,
        "transfer":{"paired_control":paired(&final_panel,0,n),"paired_revised":paired(&final_panel,n,n),"matched":control,"revised":result,"queries":final_panel.probes,"questions_each":n},
        "shapes":[atoms.len(),expanded.len(),holdout.len()],
        "source":{"methods":plans.len(),"initial":initial,"revised":revised,"clean":criteria::audit(initial,&clean),
            "failed":old,"alias":collision,"recovery":recovery,"probes":source.probes},
        "validation":{"frozen":before,"reconstructed":after,"frozen_plan":frozen,"selected":selected,
            "frozen_outcome":assess(&validation,&frozen.plan,true),"outcome":checks,"probes":validation.probes},
        "accepted":accepted}),
        book,
    ))
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Book {
    criterion: Criterion,
    questions: Vec<String>,
}
pub fn fixture(dir: &Path) -> Result<Value> {
    Ok(cycle(dir)?.0)
}

pub fn publish(dir: &Path, file: &Path) -> Result<Value> {
    let (report, book) = cycle(dir)?;
    ensure!(report["accepted"] == true, "criterion failed transfer");
    let hash = format!("{:x}", Sha256::digest(serde_json::to_vec(&book)?));
    let data = serde_json::to_vec_pretty(&("cra-revision-v9", hash, book))?;
    let mut f = fs::File::create_new(file)?;
    f.write_all(&data)?;
    f.sync_all()?;
    Ok(report)
}
// Only this step touches the live teacher. Load the old V8 memories as
// anonymous hypotheses. The teacher's identity is never an input to matching.
pub fn apply(dir: &Path, file: &Path, teacher: &mut impl Teacher, query: &str) -> Result<Value> {
    ensure!(fs::metadata(file)?.len() < 65536, "oversized book");
    let (version, hash, book): (String, String, Book) = serde_json::from_slice(&fs::read(file)?)?;
    ensure!(
        version == "cra-revision-v9"
            && hash == format!("{:x}", Sha256::digest(serde_json::to_vec(&book)?)),
        "damaged book"
    );
    ensure!(
        !book.questions.is_empty() && book.questions.len() <= LIMIT,
        "invalid plan"
    );
    let rows = load(dir)?;
    let probes = book
        .questions
        .iter()
        .map(|q| experience::predict(&rows, q))
        .collect::<Result<Vec<_>>>()?;
    let plan = (0..probes.len()).collect::<Vec<_>>();
    let profile = Profile::new(&probes, plan.clone());
    ensure!(
        book.criterion.accepts(&profile),
        "criterion no longer holds"
    );
    let readings = book
        .questions
        .iter()
        .map(|q| teacher.answer(q).map(|n| n.to_string()))
        .collect::<Result<Vec<_>>>()?;
    let winners = nearest(&probes, &plan, &readings);
    ensure!(winners.len() == 1, "ambiguous evidence");
    let id = winners[0];
    let differences = probes
        .iter()
        .zip(&readings)
        .filter(|(p, y)| p.predictions[id] != **y)
        .count();
    ensure!(differences <= 1, "outside validated fault budget");
    Ok(
        json!({"questions":book.questions,"readings":readings,"differences":differences,"prediction":rows[id].predict(query)?}),
    )
}

#[cfg(test)]
mod tests;
