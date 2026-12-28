//! V8. An ordinary answer interface is the only external capability.
//! An uncertain structure never becomes a chosen execution trace.
use super::*;
mod archive;
mod lab;
mod search;
pub use lab::{examiner, fixture};
use search::Candidate;
pub use search::Method;

#[derive(Serialize, Debug)]
pub struct Prediction {
    pub answer: Option<Number>,
    pub graphs: usize,
    pub example_graphs: Vec<Graph>,
    pub numeric_alternatives: usize,
}
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub struct Response {
    pub expression: String,
    pub answer: String,
}
#[derive(Debug, Serialize)]
pub struct Finding {
    pub method: Method,
    pub reused: bool,
    pub before: usize,
    pub after: usize,
    pub matched_reference: bool,
    pub check_question: String,
    pub possible_checks: Vec<String>,
    pub first_call: usize,
}
#[derive(Serialize)]
pub struct Study {
    pub initial: usize,
    pub initial_local_disputes: Vec<String>,
    pub local_calls: usize,
    pub inspected: usize,
    pub verifier_search: usize,
    pub findings: Vec<Finding>,
    pub remaining: usize,
    pub remaining_local_disputes: Vec<String>,
    pub calls: usize,
    pub transcript: Vec<Response>,
    #[serde(skip)]
    models: Vec<Candidate>,
    #[serde(skip)]
    library: Vec<Method>,
}
impl Study {
    pub fn predict(&self, q: &str) -> Result<Prediction> {
        search::consensus(&self.models, q)
    }
    pub fn methods(&self) -> Vec<Method> {
        self.findings.iter().map(|x| x.method.clone()).collect()
    }
}
struct Meter<'a, T> {
    teacher: &'a mut T,
    budget: usize,
    log: Vec<Response>,
}
impl<T: Teacher> Meter<'_, T> {
    fn ask(&mut self, q: &str) -> Result<Number> {
        ensure!(self.log.len() < self.budget, "answer budget exhausted");
        let y = self.teacher.answer(q)?;
        self.log.push(Response {
            expression: q.to_owned(),
            answer: y.to_string(),
        });
        Ok(y)
    }
}
// V7 is used solely to diagnose the failures of literal substitution.
// The bridge rejects intervention even if that implementation changes.
impl<T: Teacher> Environment for Meter<'_, T> {
    fn observe(&mut self, q: &str, c: Option<Clamp>) -> Result<Number> {
        ensure!(c.is_none(), "internal intervention unavailable");
        self.ask(q)
    }
}
pub fn study(teacher: &mut impl Teacher, budget: usize, prior: Option<&Study>) -> Result<Study> {
    let library = prior.map(Study::methods).unwrap_or_default();
    investigate(teacher, budget, &library)
}
fn investigate(teacher: &mut impl Teacher, budget: usize, library: &[Method]) -> Result<Study> {
    let mut meter = Meter {
        teacher,
        budget,
        log: vec![],
    };
    let local = discover(&mut meter, SEED, budget, false)?;
    let local_calls = meter.log.len();
    let mut models = search::expand(&local.controller);
    let initial = models.len();
    let initial_local_disputes = search::local_disputes(&models);
    let mut findings = vec![];
    let mut inspected = 0;
    let mut verifier_search = 0;
    while let Some((mut trial, reused)) = search::choose(&models, library, &mut inspected)? {
        let before = models.len();
        let first_call = meter.log.len() + 1;
        let mut verdict = None;
        let mut keep = vec![true; before];
        ensure!(meter.log.len() + 3 <= budget, "incomplete contrast budget");
        let alternate = search::alternative(&models, &trial, library, &mut verifier_search)?;
        let mut check_question = trial.cases[0].1.clone();
        let mut outcomes = vec![trial.cases[0].2; before];
        if let Some((word, q, ys)) = alternate {
            trial.method.verifier = Some(word);
            check_question = q;
            outcomes = ys;
        }
        let possible_checks = outcomes
            .iter()
            .map(ToString::to_string)
            .collect::<std::collections::BTreeSet<_>>()
            .into_iter()
            .collect();
        for (q, _, expected, answers) in trial.cases.iter().take(2) {
            let observed = meter.ask(q)?;
            let matched = observed == *expected;
            ensure!(
                verdict.is_none_or(|old| old == matched),
                "nontransferable contrast"
            );
            verdict = Some(matched);
            for (ok, p) in keep.iter_mut().zip(answers) {
                *ok &= *p == observed;
            }
            ensure!(keep.iter().any(|&ok| ok), "unexplained answer on {q}");
        }
        // The third measurement is a veto only. It cannot silently repair
        // an inconsistent observation by selecting another candidate.
        let check = meter.ask(&check_question)?;
        ensure!(
            keep.iter()
                .zip(outcomes)
                .all(|(&alive, y)| !alive || y == check),
            "independent check failed on {check_question}"
        );
        models = models
            .into_iter()
            .zip(keep)
            .filter_map(|(m, k)| k.then_some(m))
            .collect();
        ensure!(models.len() < before, "ineffective method");
        findings.push(Finding {
            method: trial.method,
            check_question,
            possible_checks,
            reused,
            before,
            after: models.len(),
            matched_reference: verdict.context("empty experiment")?,
            first_call,
        });
    }
    Ok(Study {
        initial,
        initial_local_disputes,
        local_calls,
        inspected,
        verifier_search,
        findings,
        remaining: models.len(),
        remaining_local_disputes: search::local_disputes(&models),
        calls: meter.log.len(),
        transcript: meter.log,
        models,
        library: library.to_vec(),
    })
}

#[cfg(test)]
mod tests;

pub mod revision;
