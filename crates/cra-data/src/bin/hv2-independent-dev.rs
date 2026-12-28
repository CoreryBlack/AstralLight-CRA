#![forbid(unsafe_code)]

use serde_json::{Value, json};
use std::collections::{BTreeMap, BTreeSet};
use std::fs::File;
use std::io::{BufWriter, Write};

type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;

struct Draw(u64);

impl Draw {
    fn between(&mut self, lo: i64, hi: i64) -> i64 {
        self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1);
        lo + ((self.0 >> 32) as i64).rem_euclid(hi - lo + 1)
    }
}

fn bezout(a: i64, b: i64) -> (i64, i64, i64) {
    if b == 0 {
        (a, 1, 0)
    } else {
        let (g, x, y) = bezout(b, a % b);
        (g, y, x - (a / b) * y)
    }
}

fn synchronized(a: i64, b: i64, r: i64, s: i64, cap: i64) -> (i64, Vec<i64>) {
    let (g, inv, _) = bezout(a, b);
    let period = a / g * b;
    if (s - r) % g != 0 {
        return (period, Vec::new());
    }
    let factor = ((s - r) / g * inv).rem_euclid(b / g);
    (
        period,
        (r + a * factor..=cap).step_by(period as usize).collect(),
    )
}

fn exclusive(lo: i64, hi: i64, a: i64, b: i64) -> (i64, i64, i64) {
    let count = |n| hi / n - (lo - 1) / n;
    let (g, _, _) = bezout(a, b);
    (count(a), count(b), count(a / g * b))
}

fn weighted(n: i64, a: i64, b: i64, low: i64, high: i64) -> (i64, i64) {
    (n * b + (a - b) * low, n * b + (a - b) * high)
}

fn set(values: impl IntoIterator<Item = i64>) -> String {
    format!(
        "{{{}}}",
        values
            .into_iter()
            .map(|v| v.to_string())
            .collect::<Vec<_>>()
            .join(", ")
    )
}

struct Problem {
    family: &'static str,
    text: String,
    answer: String,
    kind: &'static str,
    math: Value,
    steps: BTreeMap<&'static str, String>,
    ops: &'static [&'static str],
}

fn make(rng: &mut Draw, family: usize) -> Problem {
    match family {
        0 => {
            let a = rng.between(4, 25);
            let b = rng.between(a + 1, 39);
            let (r, s, cap) = (
                rng.between(0, a - 1),
                rng.between(0, b - 1),
                rng.between(30, 260),
            );
            let (period, times) = synchronized(a, b, r, s, cap);
            Problem {
                family: "congruence_window",
                text: format!(
                    "On integer days 0 through {cap} inclusive, station Amber is active on days with remainder {r} modulo {a}, and station Cobalt on days with remainder {s} modulo {b}. List all days when both stations are active, as a set in braces; use {{}} for no days."
                ),
                answer: set(times),
                kind: "set",
                math: json!([a, b, r, s, cap]),
                steps: BTreeMap::from([("common_period", period.to_string())]),
                ops: &["crt", "bounded_progression"],
            }
        }
        1 => {
            let a = rng.between(3, 22);
            let b = rng.between(a + 1, 37);
            let lo = rng.between(1, 90);
            let hi = lo + rng.between(30, 230);
            let (first, second, both) = exclusive(lo, hi, a, b);
            Problem {
                family: "exclusive_multiples",
                text: format!(
                    "Archive cards are numbered {lo} through {hi}, including both ends. A card qualifies exactly when its number is divisible by one of {a} and {b}, but not by both. How many cards qualify?"
                ),
                answer: (first + second - 2 * both).to_string(),
                kind: "scalar",
                math: json!([lo, hi, a, b]),
                steps: BTreeMap::from([
                    ("first", first.to_string()),
                    ("second", second.to_string()),
                    ("both", both.to_string()),
                ]),
                ops: &["divisibility", "inclusion_exclusion"],
            }
        }
        _ => {
            let n = rng.between(10, 40);
            let lo = rng.between(0, n / 2);
            let hi = rng.between(lo + 1, n);
            let a = rng.between(2, 24);
            let b = rng.between(a + 1, 29);
            let (maximum, minimum) = weighted(n, a, b, lo, hi);
            Problem {
                family: "bounded_affine_extrema",
                text: format!(
                    "Exactly {n} objects are packed, each either clay of weight {a} or glass of weight {b}. The number of clay objects can be any integer from {lo} through {hi}, inclusive. Give the minimum and maximum possible total weight, in that order, as (min, max)."
                ),
                answer: format!("({minimum}, {maximum})"),
                kind: "pair",
                math: json!([n, a, b, lo, hi]),
                steps: BTreeMap::from([
                    ("minimum", minimum.to_string()),
                    ("maximum", maximum.to_string()),
                ]),
                ops: &["affine_complement", "bounded_extrema"],
            }
        }
    }
}

fn generate(seed: u64) -> Result<Vec<Value>> {
    let mut rng = Draw(seed);
    let mut seen = BTreeSet::new();
    let mut rows = Vec::new();
    for i in 0..306 {
        let mut accepted = None;
        for _ in 0..64 {
            let problem = make(&mut rng, i % 3);
            let canonical = json!([problem.family, problem.math]);
            if seen.insert(canonical.to_string()) {
                accepted = Some((problem, canonical));
                break;
            }
        }
        let (p, canonical) =
            accepted.ok_or("could not find distinct independent development instance")?;
        let id = format!("hv2-ind-dev-{seed}-{i:03}");
        rows.push(json!({"id": id, "split": "dev-ood", "group": "independent", "stratum": p.family,
                          "prompt": p.text, "answer": p.answer, "answer_kind": p.kind, "steps": p.steps,
                          "cluster": id, "structure": {"canonical_instance": canonical, "family": p.family, "ops": p.ops},
                          "annotations": {}}));
    }
    Ok(rows)
}

fn main() -> Result<()> {
    let args = std::env::args().skip(1).collect::<Vec<_>>();
    let [seed, output] = args.as_slice() else {
        return Err("usage: hv2-independent-dev SEED NEW-OUTPUT.jsonl".into());
    };
    let rows = generate(seed.parse()?)?;
    let mut file = BufWriter::new(File::create_new(output)?);
    for row in rows {
        serde_json::to_writer(&mut file, &row)?;
        file.write_all(b"\n")?;
    }
    file.flush()?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn crt_non_coprime_inclusive_and_infeasible() {
        assert_eq!(synchronized(4, 6, 0, 2, 20), (12, vec![8, 20]));
        assert_eq!(synchronized(4, 6, 0, 1, 99), (12, vec![]));
    }

    #[test]
    fn disjoint_and_identical_divisibility_contributions() {
        assert_eq!(exclusive(3, 18, 3, 6), (6, 3, 3));
        assert_eq!(exclusive(13, 14, 3, 5), (0, 0, 0));
        assert_eq!(weighted(6, 3, 8, 2, 5), (38, 23));
    }

    #[test]
    fn seeded_generation_is_balanced_and_mathematically_unique() {
        let rows = generate(2026120406).unwrap();
        assert_eq!(rows, generate(2026120406).unwrap());
        assert_eq!(rows.len(), 306);
        assert_eq!(
            rows.iter()
                .map(|r| r["structure"]["canonical_instance"].to_string())
                .collect::<BTreeSet<_>>()
                .len(),
            306
        );
        assert!(rows.iter().any(|r| r["answer"] == "{}"));
    }
}
