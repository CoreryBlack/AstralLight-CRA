//! Frozen comparisons. The reported totals are not available to the learner.
use super::super::effects::assess;
use super::*;

// These comparisons take place *after* activation. None are fed back to
// develop. Repeated budgets share a task and are not independent samples.
#[derive(Default, Serialize)]
struct Total {
    symbols: usize,
    verified: usize,
    rejected: usize,
    questions: usize,
    submissions: usize,
    views: usize,
    partitions: usize,
    scored: usize,
    sensed: usize,
    search_visits: usize,
    capped: usize,
    plans: usize,
    completed: usize,
    contradicted: usize,
    changed: usize,
    prevented: usize,
    truncated: usize,
    invalidated: usize,
    relative_wins: usize,
    relative_losses: usize,
}
impl Total {
    fn include(&mut self, score: &Score, parent: &Score, n: usize) {
        self.symbols += n;
        self.verified += score.verified.len();
        self.rejected += score.rejected.len();
        self.questions += score.questions;
        self.submissions += score.submissions;
        self.views += score.views;
        self.partitions += score.partitions;
        self.scored += score.scored;
        self.truncated += usize::from(score.truncated);
        let s = &score.operations;
        self.sensed += s.sensed;
        self.search_visits += s.search_visits;
        self.capped += s.capped;
        self.plans += s.plans;
        self.completed += s.completed;
        self.contradicted += s.contradicted;
        self.changed += s.changed;
        self.prevented += s.prevented;
        self.invalidated += s.invalidated;
        self.relative_wins += score.verified.difference(&parent.verified).count();
        self.relative_losses += parent.verified.difference(&score.verified).count();
    }
}
fn measure<T: Environment>(method: &Method, ops: &Archive, cases: &[(T, usize)]) -> Result<Value> {
    use std::collections::BTreeMap;
    let mut totals = BTreeMap::<&str, Total>::new();
    let mut rows = vec![];
    let mut traces = vec![];
    let mut missing = ops.active().cloned();
    const MISSING: u8 = 0b10101010; // low-cost fit has no prediction
    if let Some(m) = &mut missing {
        m.criterion.predicate = MISSING
    }
    for (task, n) in cases {
        let (parent, _, trace) = observe(task, *n, method, None, false)?;
        traces.push(trace);
        let mut line = BTreeMap::new();
        let default = Method::default();
        for (name, base, model, greedy) in [
            ("v2", &default, None, false),
            ("v3", method, None, false),
            ("unrepaired", method, ops.0.proposal.as_ref(), false),
            (
                "one_repair",
                method,
                ops.0.rounds[0].revision.as_ref(),
                false,
            ),
            ("missing_only", method, missing.as_ref(), false),
            ("greedy", method, ops.active(), true),
            ("v4", method, ops.active(), false),
        ] {
            let score = if name == "v3" {
                parent.clone()
            } else {
                observe(task, *n, base, model, greedy)?.0
            };
            totals
                .entry(name)
                .or_default()
                .include(&score, &parent, task.symbols().len());
            line.insert(
                name,
                (
                    score.verified.len(),
                    score.questions,
                    score.rejected.len(),
                    score.operations.completed,
                    score.operations.contradicted,
                ),
            );
        }
        rows.push(line);
    }
    let predicate = ops.active().map(|m| m.criterion.predicate);
    Ok(json!({"totals":totals,"rows":rows,
        "criterion_on_parent":{"learned":predicate.and_then(|p|assess(&traces,Some(p))),
        "missing_only":assess(&traces,Some(MISSING)),
        "complement":predicate.and_then(|p|assess(&traces,Some(!p)))}}))
}

fn confirmation(ops: &Archive) -> Value {
    let mut total = std::collections::BTreeMap::<&str, Total>::new();
    for t in &ops.0.confirmation {
        for (name, s) in [
            ("parent", &t.parent),
            ("original", &t.original),
            ("revised", &t.revised),
        ] {
            total
                .entry(name)
                .or_default()
                .include(s, &t.parent, t.case.components.len());
        }
    }
    json!(total)
}

pub fn fixture() -> Result<Value> {
    let book = Book::decode(include_bytes!(
        "../../../../../../experiments/verification/cra-math-strategy-v3/methods.json"
    ))?;
    let method = book.current();
    let ops = cycle(&book)?;
    let mut used = book.used_components();
    for l in ops.0.sources() {
        l.case.claim(&mut used)?;
    }
    for t in &ops.0.confirmation {
        t.case.claim(&mut used)?;
    }
    let mut panels = vec![];
    for (family, budget, first) in [
        ("mixed", 68, 60), // V3 historical comparison, never a fresh panel
        ("mixed", 28, 104),
        ("mixed", 60, 104),
        ("mixed", 68, 104),
        ("mixed", 72, 104),
        ("shift", 64, 104),
        ("single", 24, 104),
        ("weave", 28, 0),
        ("skew", 28, 0),
        ("trap", 28, 0),
    ] {
        let seeds = first..first + 12;
        let outcome = if matches!(family, "weave" | "skew" | "trap") {
            let cases = worlds(family, seeds, budget)?;
            for (t, n) in &cases {
                Case::new(t, *n)?.claim(&mut used)?;
            }
            measure(&method, &ops, &cases)?
        } else {
            let cases = seeds
                .map(|s| Ok((Task::new(family, s, budget)?, budget)))
                .collect::<Result<Vec<_>>>()?;
            if family != "mixed" || (budget == 68 && first != 60) {
                for (t, n) in &cases {
                    Case::new(t, *n)?.claim(&mut used)?;
                }
            }
            measure(&method, &ops, &cases)?
        };
        panels.push(json!({"family":family,"budget":budget,"first_seed":first,
            "historical":first==60,"results":outcome}));
    }
    let alternate = alternate(&book)?;
    let once = joint_once(&book)?;
    for t in &once.0.confirmation {
        t.case.claim(&mut used)?;
    }
    let joint = joint(&book)?;
    ensure!(
        once.0.discovery == joint.0.discovery && once.0.rounds.first() == joint.0.rounds.first(),
        "different joint starting point"
    );
    for a in [&alternate, &joint] {
        for l in a.0.sources() {
            l.case.claim(&mut used)?;
        }
        for t in &a.0.confirmation {
            t.case.claim(&mut used)?;
        }
    }
    let mut frozen = vec![];
    for family in ["weave", "skew", "trap"] {
        let tasks = worlds(family, 120..132, 28)?;
        for (t, n) in &tasks {
            Case::new(t, *n)?.claim(&mut used)?;
        }
        let measured = measure(&method, &joint, &tasks)?;
        frozen.push(json!({"family":family,"budget":28,"first_seed":120,"results":measured}));
    }
    Ok(
        json!({"schema":SCHEMA,"joint_frozen":frozen,"optimizer_steps":0,"review":ops.summary()?,"confirmation":confirmation(&ops),
        "alternate_review":alternate.summary()?,"alternate_confirmation":confirmation(&alternate),
        "one_pass_review":once.summary()?,"one_pass_confirmation":confirmation(&once),
        "joint_review":joint.summary()?,"joint_confirmation":confirmation(&joint),
        "rows_in_seed_order":["verified","questions","rejected","completed","contradicted"],"panels":panels}),
    )
}
