use super::{Candidate, Result, Sampler, digest, require};
use crate::{
    audit_oracle, quality_keys,
    train::{Train, v2_prompt},
    v2_families,
};
use serde_json::json;
use std::collections::HashSet;

pub fn build(train: &Train, rng: &mut Sampler, out: &mut Vec<Candidate>) -> Result<()> {
    let mut seen = train.stems.clone();
    let mut v2_rng = v2_families::Rng::new(rng.next());
    for family in v2_families::families().iter().filter(|f| {
        matches!(
            f.id,
            "linear-equation"
                | "two-variable-system"
                | "arithmetic-series"
                | "gcd-lcm"
                | "matrix-2x2-determinant"
        )
    }) {
        // Native v2 generator, conditioned only on the full stem being previously unseen.
        let count = 24;
        require(
            family.split == v2_families::Split::Train && count <= family.base_count,
            "invalid IID family budget",
        )?;
        let problems = v2_families::collect(family, count, &mut v2_rng, &mut seen)?;
        for p in problems {
            let (prompt, printed) = (
                v2_prompt(&p.text)?,
                p.text.rsplit_once("\nAnswer: ").ok_or("no v2 answer")?.1,
            );
            let answer = audit_oracle::answer(&p.canonical_key)
                .ok_or("v2 independent answer unavailable")?;
            require(
                p.family == family.id
                    && p.level == family.level
                    && p.tags == family.tags
                    && answer == printed,
                "v2 generation and oracle disagree",
            )?;
            require(
                train.shape_match(prompt) == Some(family.id),
                "IID instance has unsupported rendering",
            )?;
            out.push(Candidate::v2(
                "iid",
                p.family,
                prompt.to_owned(),
                answer,
                p.canonical_key,
            )?);
        }
    }
    linear_probes(train, rng, &mut seen, out)?;
    quadratics(rng, out)?;
    expression_matrix(train, rng, out)?;
    composition(train, rng, out)?;
    Ok(())
}

fn linear_probes(
    train: &Train,
    rng: &mut Sampler,
    seen: &mut HashSet<[u8; 32]>,
    out: &mut Vec<Candidate>,
) -> Result<()> {
    let upper = train
        .linear_coefficients
        .iter()
        .max()
        .copied()
        .ok_or("no linear coefficients")?;
    for (stratum, n) in [("unseen-parameters", 32), ("unseen-templates", 48)] {
        let mut made = 0;
        for _ in 0..8192 {
            if made == n {
                break;
            }
            let a = if stratum == "unseen-parameters" {
                rng.pick(upper + 1, upper + 24)
            } else {
                rng.pick(10, upper)
            };
            let b = rng.pick(10, 99);
            let x = rng.pick(
                -train.max_linear_solution_abs,
                train.max_linear_solution_abs,
            );
            if x == 0 || !train.linear_offsets.contains(&b) || quality_keys::gcd(a, b) != 1 {
                continue;
            }
            let key = format!("linear:{a}:{b}:{x}");
            if !seen.insert(quality_keys::stem_digest(&key)?) {
                continue;
            }
            let c = a * x + b;
            let direct = (-100..=100).filter(|v| a * v + b == c).collect::<Vec<_>>();
            require(
                direct == [x] && audit_oracle::answer(&key) == Some(x.to_string()),
                "linear oracle mismatch",
            )?;
            let style = if stratum == "unseen-parameters" {
                "v2"
            } else if made % 2 == 0 {
                "balance-card"
            } else {
                "integer-input-output"
            };
            let prompt = match style {
                "v2" => format!("Solve {a}x + {b} = {c} over the integers."),
                "balance-card" => format!(
                    "A balance card reads {a}x + {b} = {c}. What integer value belongs in the x position?"
                ),
                _ => format!(
                    "An integer input x goes into the rule {a}x + {b}; the output is {c}. Identify the input."
                ),
            };
            require(
                match style {
                    "v2" => a > upper && train.shape_match(&prompt) == Some("linear-equation"),
                    _ => {
                        train.linear_coefficients.contains(&a)
                            && train.shape_match(&prompt).is_none()
                    }
                },
                "linear stratum isolation failed",
            )?;
            out.push(Candidate::v2(stratum,"linear-equation",prompt,x.to_string(),key)?.details(json!({"template":style,"raw_and_primitive_coefficient":a,"offset":b,"solution":x})));
            made += 1;
        }
        require(
            made == n,
            format!("bounded selection exhausted for {stratum}"),
        )?;
    }
    Ok(())
}

fn quadratics(rng: &mut Sampler, out: &mut Vec<Candidate>) -> Result<()> {
    let mut seen = HashSet::new();
    let mut counts = [0; 3];
    for _ in 0..512 {
        if counts == [8; 3] {
            break;
        }
        let p = [11, 13, 17, 19][rng.pick(0, 3) as usize];
        let b = rng.pick(1, p - 1);
        let c = if counts[1] < 8 && rng.pick(0, 2) == 0 {
            (-b * b * ((p + 1) / 2) * ((p + 1) / 2)).rem_euclid(p)
        } else {
            rng.pick(0, p - 1)
        };
        if !seen.insert((p, b, c)) {
            continue;
        }
        let inv2 = (p + 1) / 2;
        let discriminant = (b * b + 4 * c).rem_euclid(p);
        let mut discriminant_roots = (0..p)
            .filter(|s| (s * s) % p == discriminant)
            .map(|s| ((s - b) * inv2).rem_euclid(p))
            .collect::<Vec<_>>();
        discriminant_roots.sort_unstable();
        let roots = (0..p)
            .filter(|x| (x * x + b * x - c).rem_euclid(p) == 0)
            .collect::<Vec<_>>();
        require(
            roots == discriminant_roots,
            "quadratic residue solvers disagree",
        )?;
        if counts[roots.len()] == 8 {
            continue;
        }
        counts[roots.len()] += 1;
        let key = format!("v1/quadratic-congruence/{p}/{b}/{c}");
        let answer = if roots.is_empty() {
            "none".into()
        } else {
            roots
                .iter()
                .map(ToString::to_string)
                .collect::<Vec<_>>()
                .join(", ")
        };
        let prompt = format!(
            "Find every integer x from 0 to {} inclusive for which x^2 + {b}*x has remainder {c} modulo {p}. List the values in ascending order, separated by commas, or write none if there are no values.",
            p - 1
        );
        out.push(
            Candidate::novel(
                "unseen-math-structures",
                "quadratic-congruence-roots",
                prompt,
                answer,
                &key,
            )
            .details(json!({"modulus":p,"root_count":roots.len()})),
        );
    }
    require(counts == [8; 3], "bounded quadratic selection exhausted")
}

const OPERATORS: [char; 7] = ['+', '*', '-', '+', '*', '-', '+'];
fn apply(op: char, x: i64, y: i64) -> Result<i64> {
    match op {
        '+' => Ok(x + y),
        '-' => Ok(x - y),
        '*' => Ok(x * y),
        _ => Err("invalid binary operator".into()),
    }
}

// Parse the evaluated expression rather than reading the generator's operand arrays.
fn evaluate(expr: &str) -> Result<(i64, usize, usize)> {
    fn node(tokens: &mut std::str::SplitAsciiWhitespace<'_>) -> Result<(i64, usize, usize)> {
        let first = tokens.next().ok_or("missing expression operand")?;
        if first != "(" {
            return Ok((first.parse()?, 0, 0));
        }
        let (a, d1, n1) = node(tokens)?;
        let op = match tokens.next() {
            Some("+") => '+',
            Some("-") => '-',
            Some("*") => '*',
            _ => return Err("bad operator".into()),
        };
        let (b, d2, n2) = node(tokens)?;
        require(tokens.next() == Some(")"), "unclosed expression")?;
        Ok((apply(op, a, b)?, d1.max(d2) + 1, n1 + n2 + 1))
    }
    let mut tokens = expr.split_ascii_whitespace();
    let value = node(&mut tokens)?;
    require(tokens.next().is_none(), "trailing expression input")?;
    Ok(value)
}

fn expression_matrix(train: &Train, rng: &mut Sampler, out: &mut Vec<Candidate>) -> Result<()> {
    let mut seen = HashSet::new();
    for _ in 0..512 {
        if seen.len() == 24 {
            break;
        }
        let operands: [i64; 8] = std::array::from_fn(|_| rng.pick(2, 9));
        let [a, b, c, d, e, f, g, h] = operands;
        let shallow =
            format!("( ( ( {a} + {b} ) * ( {c} - {d} ) ) + ( ( {e} * {f} ) - ( {g} + {h} ) ) )");
        let deep = (0..7).fold(a.to_string(), |expr, i| {
            format!("( {expr} {} {} )", OPERATORS[i], operands[i + 1])
        });
        let shallow_value = (a + b) * (c - d) + (e * f) - (g + h);
        let deep_value = (((((a + b) * c - d) + e) * f) - g) + h;
        if shallow_value == deep_value || !seen.insert(operands) {
            continue;
        }
        let group = digest(format!("expression-matrix/{operands:?}").as_bytes());
        let mut lengths = [0; 2];
        for (expr, depth, answer) in [(&shallow, 3, shallow_value), (&deep, 7, deep_value)] {
            require(
                evaluate(expr)? == (answer, depth, 7),
                "expression evaluator disagrees",
            )?;
            for (i,prefix) in ["Evaluate and give just the integer result: ", "This worksheet contains several independent exercises; the only one to answer here is copied after this note. The format for submitting a response is a plain integer, without surrounding commentary. The parentheses form part of the given expression, and the symbols printed around them are not placeholders. Do not invent auxiliary examples or modify the numbers provided on this page. Evaluate and give just the integer result: "].into_iter().enumerate() {
                let prompt = format!("{prefix}{expr}");
                require((i == 1) == (prompt.len() > train.max_prompt_bytes), "prompt-length isolation failed")?;
                if depth == 3 { lengths[i] = prompt.len(); }
                else { require(lengths[i] == prompt.len(),"depth and byte length are not crossed")?; }
                out.push(Candidate::novel("length-depth","parenthesized-integer-expression",prompt,answer.to_string(),&format!("v1/expression-matrix/{expr}"))
                    .group(group.clone(),None).details(json!({"depth":depth,"length":(["short","long"][i]),"operations":7})));
            }
        }
    }
    require(seen.len() == 24, "bounded expression selection exhausted")
}

fn composition(train: &Train, rng: &mut Sampler, out: &mut Vec<Candidate>) -> Result<()> {
    for (family, count) in [
        ("series-then-inverse", 32),
        ("determinant-then-inverse", 32),
    ] {
        let mut seen = HashSet::new();
        for _ in 0..8192 {
            if seen.len() == count {
                break;
            }
            let p = [11, 13, 17, 19, 23, 29, 31][rng.pick(0, 6) as usize];
            let (base, primitive, key, worked, question) = if family == "series-then-inverse" {
                let (first, d, n) = (rng.pick(-100, 100), rng.pick(2, 35), rng.pick(8, 75));
                let Some(stem) = train.arithmetic_component(first, d, n) else {
                    continue;
                };
                let sum = n * (2 * first + (n - 1) * d) / 2;
                let iterated: i64 = (first..).step_by(d as usize).take(n as usize).sum();
                (
                    sum,
                    stem,
                    format!("arith:{first}:{d}:{n}"),
                    iterated,
                    format!(
                        "An arithmetic sequence has first term {first} and common difference {d}. Let S be the sum of the first {n} terms."
                    ),
                )
            } else {
                let index = rng.pick(0, (train.composition_inputs.len() - 1) as i64) as usize;
                let ([a, b, c, d], stem) = train.composition_inputs[index];
                let det = a * d - b * c;
                // Determinant of the same map after adding the second row to the first.
                let transformed = (a + c) * d - (b + d) * c;
                (
                    det,
                    stem,
                    format!("m2:{a}:{b}:{c}:{d}"),
                    transformed,
                    format!("Let S be the determinant of the matrix [[{a}, {b}], [{c}, {d}]]."),
                )
            };
            require(
                base == worked && audit_oracle::answer(&key) == Some(base.to_string()),
                "composition base oracles disagree",
            )?;
            let coefficient = base.rem_euclid(p);
            if coefficient < 2 {
                continue;
            }
            let inv = (0..p - 2).fold(1, |acc, _| (acc * coefficient).rem_euclid(p));
            let inverses = (1..p)
                .filter(|v| (worked * v - 1).rem_euclid(p) == 0)
                .collect::<Vec<_>>();
            require(inverses == [inv], "composition modular oracles disagree")?;
            let inverse = quality_keys::stem_digest(&format!("mod:{p}:{coefficient}:{inv}"))?;
            let full = format!("v1/{family}/{primitive:x?}/{p}");
            if !seen.insert(full.clone()) {
                continue;
            }
            let prompt = format!(
                "{question} Find the unique integer x from 1 to {} inclusive for which S*x has remainder 1 modulo {p}. Give x only.",
                p - 1
            );
            out.push(Candidate::novel("unseen-composition",family,prompt,inv.to_string(),&full)
                .components([("base", primitive),("inverse",inverse)])
                .details(json!({"modulus":p,"base_family":if family == "series-then-inverse" {"arithmetic-series"} else {"matrix-2x2-determinant"},"inverse_family":"modular-inverse"})));
        }
        require(
            seen.len() == count,
            "bounded composition selection exhausted",
        )?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn expression_parser_counts_semantic_depth_and_rejects_trailing_input() {
        assert_eq!(evaluate("( 2 * ( 3 + 8 ) )").unwrap(), (22, 2, 2));
        assert!(evaluate("( 2 * 4 ) 8").is_err());
        assert!(evaluate("( 2 * 4").is_err());
    }
}
