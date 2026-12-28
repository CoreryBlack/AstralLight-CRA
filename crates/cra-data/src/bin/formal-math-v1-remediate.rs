#![forbid(unsafe_code)]

use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use std::collections::{BTreeMap, BTreeSet};
use std::fs::{self, OpenOptions};
use std::io::Write;
use std::path::Path;

type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;
const COEFFICIENTS: [i64; 9] = [53, 59, 61, 67, 71, 73, 79, 83, 89];
const SEED: u64 = 202612020501;
const ZERO: &str = "zero";
const NEGATIVE: &str = "negative";
const POSITIVE: &str = "positive";

fn digest(bytes: impl AsRef<[u8]>) -> String {
    format!("{:x}", Sha256::digest(bytes.as_ref()))
}
fn frame(seed: u64, numbers: &[i64]) -> [u8; 32] {
    let mut h = Sha256::new();
    h.update(b"cra-affine-zero-balance-v1\0");
    h.update(seed.to_le_bytes());
    for n in numbers {
        h.update(n.to_le_bytes());
    }
    h.finalize().into()
}

#[derive(Clone, Copy)]
struct Case {
    a: i64,
    b: i64,
    c: i64,
    proposed: i64,
    x: i64,
}

fn verify(case: Case, claims: [i64; 3], accepted: bool) -> bool {
    // Substitution over a complete proven interval is independent of the planting and
    // isolation protocol; outside this interval |a*x| exceeds every valid RHS offset.
    let Case {
        a,
        b,
        c,
        proposed,
        x,
    } = case;
    if !COEFFICIENTS.contains(&a)
        || b == 0
        || b.abs() > 100
        || b % a == 0
        || c.abs() > 1_000
        || proposed.abs() > 10
    {
        return false;
    }
    let bound = (c.abs() + b.abs()).div_euclid(a) + 1;
    let solutions: Vec<_> = (-bound..=bound).filter(|&v| a * v + b == c).collect();
    let [substituted, isolated, final_x] = claims;
    let expected_proposal = a * proposed + b;
    solutions == [x]
        && final_x == x
        && isolated == a * final_x
        && isolated + b == c
        && substituted == expected_proposal
        && accepted == (expected_proposal == c)
}

fn render(case: Case, style: usize) -> (String, String, [i64; 3], bool) {
    let Case {
        a,
        b,
        c,
        proposed,
        x,
    } = case;
    let term = if b < 0 {
        format!("{a}x - {}", -b)
    } else {
        format!("{a}x + {b}")
    };
    let question = if style == 0 {
        format!(
            "An integer x satisfies {term} = {c}. A learner suggests x = {proposed}. Is that value correct? Give yes or no, then the actual x."
        )
    } else {
        format!(
            "Check x = {proposed} against the equation {c} = {term}. Give yes or no, then the unique integer solution."
        )
    };
    let check = a * proposed + b;
    let verdict = check == c;
    let answer = if verdict { "yes" } else { "no" };
    let action = if b < 0 {
        format!("add {} to both sides", -b)
    } else {
        format!("subtract {b} from both sides")
    };
    let decision = if verdict {
        "matches the required value"
    } else {
        "does not match the required value"
    };
    let isolation = c - b;
    let text = format!(
        "Problem: {question}\nSolution:\n1. Substitute the proposed integer: {a}·({proposed}) + ({b}) = {check}. This {decision} {c}.\n2. To isolate {a}x, {action}. The result is {a}x = {isolation}.\n3. Divide by {a} to get x = {x}; checking the original equation gives {a}·({x}) + ({b}) = {c}.\nAnswer: {answer}, {x}"
    );
    (question, text, [check, isolation, x], verdict)
}

fn jsonl<T: serde::Serialize>(rows: &[T]) -> Result<Vec<u8>> {
    let mut result = Vec::new();
    for row in rows {
        serde_json::to_writer(&mut result, row)?;
        result.push(b'\n');
    }
    Ok(result)
}

fn build() -> Result<BTreeMap<&'static str, Vec<u8>>> {
    let mut text = Vec::new();
    let mut metadata = Vec::new();
    let mut instance = BTreeSet::new();
    let mut prompts = BTreeSet::new();
    let mut cross = BTreeMap::<String, [usize; 2]>::new();
    let mut rhs_digit = BTreeMap::<usize, [usize; 2]>::new();
    let mut shape = BTreeMap::<usize, [usize; 2]>::new();
    for a in COEFFICIENTS {
        for sign in [-1, 1] {
            let mut offsets: Vec<i64> =
                (1..=100).filter(|b| b % a != 0).map(|b| sign * b).collect();
            offsets.sort_unstable_by_key(|&b| frame(SEED, &[a, b]));
            let mut offsets = offsets.into_iter();
            for style in 0..2 {
                for (p_sign, p_name) in [(-1, NEGATIVE), (0, ZERO), (1, POSITIVE)] {
                    for expected in [false, true] {
                        for k in 0..5 {
                            let b = offsets.next().ok_or("offset inventory exhausted")?;
                            let proposed = p_sign * (k + 1);
                            let x = if expected {
                                proposed
                            } else if p_sign == 0 {
                                sign * (k + 1)
                            } else if k % 2 == 0 {
                                0
                            } else {
                                -proposed
                            };
                            let case = Case {
                                a,
                                b,
                                c: a * x + b,
                                proposed,
                                x,
                            };
                            let (q, body, claims, accepted) = render(case, style);
                            if expected != accepted || !verify(case, claims, accepted) {
                                return Err("independent affine verifier rejected candidate".into());
                            }
                            let id = digest(format!("affine:{a}:{b}:{}", case.c));
                            let prompt = digest(q);
                            if !instance.insert(id.clone()) || !prompts.insert(prompt.clone()) {
                                return Err("duplicate prompt or primitive equation".into());
                            }
                            cross.entry(format!("coefficient={a}/offset_sign={sign}/style={style}/proposal={p_name}")).or_default()[usize::from(accepted)]+=1;
                            rhs_digit.entry(case.c.to_string().len()).or_default()
                                [usize::from(accepted)] += 1;
                            shape.entry(body.len()).or_default()[usize::from(accepted)] += 1;
                            metadata.push(json!({"row_index":text.len(),"id":id,"template":format!("affine-repair-v1-{style}"),"prompt_sha256":prompt,
                "body_sha256":digest(&body),"canonical_equation":[a,b,case.c],"proposal":proposed,
                "answer":{"keep":accepted,"solution":x},"source":"cra-affine-zero-balance-v1",
                "parameter_domain":"coprime coefficient and offset, selected primes > max v2 coefficient",
                "dependency_graph":{"inputs":["equation","proposal"],"nodes":[["equation","proposal","substitution"],["substitution","equation","verdict"],["equation","isolation"],["isolation","solution"],["verdict","solution","answer"]]},
                "verified_steps":3,"split":"train_candidate"}));
                            text.push(json!({"text":body}));
                        }
                    }
                }
            }
        }
    }
    if cross.values().any(|&n| n != [5, 5]) || text.len() != 1080 {
        return Err("conditional label balance failed".into());
    }
    let files = BTreeMap::from([
        ("train.text.jsonl", jsonl(&text)?),
        ("train.metadata.jsonl", jsonl(&metadata)?),
    ]);
    let manifest = json!({"schema":"cra-affine-zero-balance-v1","status":"training_candidate_not_admitted","training_rows":text.len(),"seed":SEED,
        "structured_use":"closed-form 1-equation remediation; 108 feature cells across 2 templates; not new independent algorithm or proof family",
        "label_counts":{"yes":540,"no":540},"proposal_zero_counts":{"yes":180,"no":180},
        "cell_order":["no","yes"],"counts_by_coefficient_offset_sign_template_proposal_sign":cross,
        "rhs_surface_length_by_label":rhs_digit,"full_worked_bytes_by_label":shape,
        "math_verifier":"unique exact bounded enumeration plus verification of every emitted arithmetic/division/comparison claim",
        "historical_v2_stem_disjointness_basis":"primitive positive coefficient is a prime >24 and offset is coprime, so cannot match any v2 linear or repair primitive affine equation under integer scaling",
        "limitations":["feature balance not proof against all shortcuts","full corpus mixing not evaluated","new evaluation and external overlap not cleared","not eligible for formal fit"],
        "files":files.iter().map(|(n,b)|(*n,json!({"sha256":digest(b),"bytes":b.len()}))).collect::<BTreeMap<_,_>>()});
    let mut files = files;
    let mut m = serde_json::to_vec_pretty(&manifest)?;
    m.push(b'\n');
    files.insert("manifest.json", m);
    Ok(files)
}

fn main() -> Result<()> {
    let args = std::env::args_os().skip(1).collect::<Vec<_>>();
    let [mode, path] = args.as_slice() else {
        return Err(
            "usage: formal-math-v1-remediate --build|--verify <prepared-parent/out-dir>".into(),
        );
    };
    let dir = Path::new(path);
    let files = build()?;
    if mode == "--build" {
        fs::create_dir(dir)?;
        for (n, b) in &files {
            let mut f = OpenOptions::new()
                .create_new(true)
                .write(true)
                .open(dir.join(n))?;
            f.write_all(b)?;
            f.sync_all()?;
        }
    } else if mode != "--verify" {
        return Err("unknown command".into());
    }
    for (n, b) in &files {
        if &fs::read(dir.join(n))? != b {
            return Err(format!("candidate replay differs: {n}").into());
        }
    }
    println!(
        "{}",
        serde_json::to_string_pretty(&serde_json::from_slice::<Value>(&files["manifest.json"])?)?
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn validates_correct_zero_and_rejects_partial_math_corruption() {
        let zero = Case {
            a: 53,
            b: 6,
            c: 6,
            proposed: 0,
            x: 0,
        };
        assert!(verify(zero, [6, 0, 0], true));
        assert!(!verify(zero, [5, 0, 0], true));
        assert!(!verify(zero, [6, 0, 0], false));
        let revised = Case {
            a: 53,
            b: -7,
            c: -60,
            proposed: 0,
            x: -1,
        };
        assert!(verify(revised, [-7, -53, -1], false));
    }
    #[test]
    fn same_results_per_pair_of_runs() {
        assert_eq!(build().unwrap(), build().unwrap());
    }
}
