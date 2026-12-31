//! Exploratory, only when the two versions actually asked identical questions
//! on the first review. Do not use the later decision to choose features.
use super::*;

pub(super) type Review = Vec<(Input, f64)>;
pub(super) fn read(event: &Event) -> Review {
    event
        .action
        .steps
        .iter()
        .skip(1)
        .take_while(|s| {
            matches!(s.role, Role::Review)
                || matches!(s.role, Role::Relation { .. }) && s.source == Some(1)
        })
        .map(|s| (s.frame.input, s.frame.output))
        .collect()
}

pub(super) fn distances(a: &[(Input, f64)], b: &[(Input, f64)], initial: f64) -> Option<[f64; 4]> {
    if a.len() < 2 || a.len() != b.len() || a.iter().zip(b).any(|(x, y)| x.0 != y.0) {
        return None;
    }
    let review = (a[0].1 - b[0].1).abs();
    let sum = a
        .iter()
        .zip(b)
        .skip(1)
        .map(|(x, y)| (x.1 - y.1).powi(2))
        .sum::<f64>();
    Some([
        b[0].1.abs(),
        review,
        (sum / (a.len() - 1) as f64).sqrt(),
        ((sum + initial * initial + review * review) / (a.len() + 1) as f64).sqrt(),
    ])
}
pub(super) fn report(rows: &[(bool, [f64; 4])]) -> serde_json::Value {
    let bad = rows.iter().filter(|x| x.0).count();
    let pairs = bad * (rows.len() - bad);
    let mut r = json!({"n":rows.len(),"regressed":bad});
    for (i, name) in [
        "current_review",
        "review_drift",
        "relations_drift",
        "combined_drift",
    ]
    .iter()
    .enumerate()
    {
        let mut matches = 0;
        for (_, x) in rows.iter().filter(|v| v.0) {
            for (_, y) in rows.iter().filter(|v| !v.0) {
                matches += if x[i] > y[i] {
                    2
                } else {
                    usize::from(x[i] == y[i])
                };
            }
        }
        r[*name] = json!((pairs > 0).then(|| matches as f64 / (2 * pairs) as f64));
    }
    r
}
