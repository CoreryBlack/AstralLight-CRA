use crate::{Result, Sections};
use serde::Serialize;

#[derive(Serialize)]
pub struct Spec {
    pub family: &'static str,
    key: &'static str,
    pub domains: &'static [&'static str],
    pub slots: &'static [&'static str],
    pub stem: &'static str,
    pub primitives: &'static [&'static str],
    links: &'static [&'static [usize]],
    target: usize,
    pub rationale: &'static str,
}

// Edges name prerequisites of each numbered solution line (one-based).
// The answer-producing line is the target; checks not used to produce it do not inflate depth.
macro_rules! spec {
    ($family:literal,$key:literal,[$($domain:literal),+],[$($slot:literal),+],$stem:literal,
     [$($primitive:literal),+], [$([$($edge:literal),*]),+], $target:literal,$why:literal) => {
        Spec {family: $family, key: $key, domains: &[$($domain),+], slots: &[$($slot),+],
             stem: $stem, primitives: &[$($primitive),+], links: &[$(&[$($edge),*]),+], target: $target, rationale: $why}
    };
}

pub static SPECS: [Spec; 16] = [
    spec!(
        "linear-equation",
        "linear",
        ["algebra"],
        ["a", "b", "indexed_x"],
        "affine-equation",
        ["affine-isolation"],
        [[], [1], [2]],
        2,
        "Shift then divide; substitution is a post-answer check. Zero shift is a no-op and does not enter the answer depth."
    ),
    spec!(
        "two-variable-system",
        "system",
        ["algebra"],
        ["a", "b", "c", "d", "indexed_x", "indexed_y"],
        "nonsingular-2x2-system",
        ["linear-elimination", "substitution"],
        [[], [1], [2], [2, 3]],
        3,
        "Eliminate y, recover x, substitute for y; exclude the check."
    ),
    spec!(
        "quadratic-integer-roots",
        "quadratic",
        ["algebra"],
        ["scale", "indexed_root1", "indexed_root2"],
        "distinct-integer-quadratic-roots",
        ["vietas-sum-product", "factorization"],
        [[], [1], [1, 2]],
        2,
        "Identify a factor pair and read the roots; nonmonic rendering prepends a required normalization to the shown factorization. Exclude the check."
    ),
    spec!(
        "arithmetic-series",
        "arith",
        ["sequences"],
        ["first", "difference", "terms"],
        "finite-arithmetic-sequence",
        ["arithmetic-series-sum"],
        [[], [1], [2], []],
        3,
        "Last term, endpoint sum, then total; direct addition check is independent."
    ),
    spec!(
        "integer-inequality-count",
        "ineq",
        ["algebra", "combinatorics"],
        ["scale", "shift", "lower", "upper"],
        "two-sided-integer-affine-interval",
        ["affine-bound-isolation", "integer-interval-count"],
        [[], [1]],
        2,
        "Move the offset then round and count in the second line. Zero shift is a no-op."
    ),
    spec!(
        "gcd-lcm",
        "gcd",
        ["number-theory"],
        ["left", "right"],
        "positive-integer-divisor-multiple",
        ["euclidean-division", "lcm-from-gcd"],
        [[]],
        1,
        "Use the observed Euclidean chain length k=steps-3; gcd extraction then lcm gives depth k+2. Exclude the product check."
    ),
    spec!(
        "modular-inverse",
        "mod",
        ["number-theory"],
        ["modulus", "coefficient", "indexed_x"],
        "single-prime-linear-congruence",
        [
            "euclidean-division",
            "bezout-inverse",
            "congruence-normalization"
        ],
        [[]],
        1,
        "Observed Euclidean chain k=steps-4; canonical inverse from Bezout, multiply, then select representative gives depth k+3. The inverse-verification line is redundant with Bezout. The final line also checks."
    ),
    spec!(
        "polynomial-derivative",
        "deriv",
        ["calculus"],
        ["cubic", "square", "linear", "constant", "point"],
        "cubic-point-derivative",
        ["polynomial-power-rule", "substitution"],
        [[], [1]],
        2,
        "Differentiate then evaluate at the given point; zero coefficients alter support, not the rendered dependency."
    ),
    spec!(
        "definite-integral",
        "int",
        ["calculus"],
        ["square", "linear", "constant", "low", "high"],
        "quadratic-definite-integral",
        ["polynomial-power-rule", "endpoint-evaluation", "difference"],
        [[], [1], [2]],
        3,
        "Integrate, evaluate endpoints (parallel within one line), subtract; denominator format is a label condition, not a different method."
    ),
    spec!(
        "matrix-2x2-determinant",
        "m2",
        ["linear-algebra"],
        ["a", "b", "c", "d"],
        "2x2-determinant",
        ["2x2-cross-products"],
        [[], [1]],
        2,
        "Formula then evaluate cross products and subtract in one rendered line."
    ),
    spec!(
        "system-then-expression",
        "systemexpr",
        ["algebra"],
        [
            "a",
            "b",
            "c",
            "d",
            "indexed_x",
            "indexed_y",
            "alpha",
            "beta",
            "gamma"
        ],
        "nonsingular-2x2-system",
        [
            "linear-elimination",
            "substitution",
            "affine-expression-evaluation"
        ],
        [[], [1], [2], [2, 3], [2, 3]],
        5,
        "Expression consumes x and y, not the system check; generator rejects expression coefficient vectors parallel to either input row."
    ),
    spec!(
        "series-then-remainder",
        "seriesmod",
        ["sequences", "number-theory"],
        ["first", "difference", "terms", "modulus"],
        "finite-arithmetic-sequence",
        ["arithmetic-series-sum", "congruence-normalization"],
        [[], [1], [2], [3]],
        4,
        "Compute the series total then the representative; the generator rejects simultaneous zero modular coefficients, not all possible shortcuts."
    ),
    spec!(
        "repair-linear-proposal",
        "repair",
        ["algebra"],
        ["a", "b", "indexed_x", "proposal"],
        "affine-equation",
        ["affine-isolation", "proposal-substitution-check"],
        [[], [1], []],
        2,
        "Substitute and assess proposal; the isolation branch computes the corrected integer independently in one line. Depth is max(decision branch, correction branch)."
    ),
    spec!(
        "geometric-series",
        "geom",
        ["sequences"],
        ["first", "ratio", "terms"],
        "finite-geometric-sequence",
        ["geometric-series-sum"],
        [[], [1], [2]],
        3,
        "Use closed form, evaluate power and form quotient, evaluate sum. Final line also independently checks by direct addition."
    ),
    spec!(
        "dice-sum-count",
        "dice",
        ["probability", "combinatorics"],
        ["first_sides", "second_sides", "target_sum"],
        "two-ordered-dice-sum",
        ["affine-bound-isolation", "integer-interval-count"],
        [[], [1], [2]],
        3,
        "Parameterize complementary face, intersect bounds, count the resulting integer interval."
    ),
    spec!(
        "matrix-3x3-determinant",
        "m3",
        ["linear-algebra"],
        ["a", "b", "c", "d", "e", "f", "g", "h", "i"],
        "3x3-determinant",
        ["2x2-cross-products", "cofactor-expansion"],
        [[], [1], [2]],
        3,
        "Choose first-row cofactor expansion, form expression using three parallel 2x2 minors, evaluate determinant."
    ),
];

pub struct Structure {
    pub signature: String,
    pub depth: usize,
}

fn depth(links: &[&[usize]], target: usize) -> usize {
    let mut depths = [0; 16];
    for (index, dependencies) in links.iter().enumerate() {
        assert!(dependencies.iter().all(|&step| step > 0 && step <= index));
        depths[index + 1] = 1 + dependencies
            .iter()
            .map(|&step| depths[step])
            .max()
            .unwrap_or(0);
    }
    depths[target]
}

pub fn arguments(spec: &Spec, key: &str) -> Result<Vec<i64>> {
    let (kind, values) = key.split_once(':').ok_or("key missing parameters")?;
    let values = values
        .split(':')
        .map(str::parse)
        .collect::<std::result::Result<Vec<i64>, _>>()?;
    if kind != spec.key || values.len() != spec.slots.len() {
        return Err(format!("unexpected parameter key for {}: {key}", spec.family).into());
    }
    Ok(values)
}

fn support(values: &[i64]) -> String {
    values
        .iter()
        .map(|&v| if v == 0 { '0' } else { '1' })
        .collect()
}

pub fn structure(spec: &Spec, args: &[i64], text: &Sections<'_>) -> Result<Structure> {
    let steps = text.steps.len();
    let default = (spec.links.len(), depth(spec.links, spec.target));
    let (expected, depth, variant) = match spec.key {
        "linear" => (
            3,
            if args[1] == 0 { 1 } else { 2 },
            if args[1] == 0 {
                "zero-offset"
            } else {
                "nonzero-offset"
            }
            .into(),
        ),
        "quadratic" => {
            let normalized = args[0] != 1;
            let shape = if args[1] == 0 || args[2] == 0 {
                "zero-root"
            } else if args[1] == -args[2] {
                "opposite-roots"
            } else {
                "general"
            };
            (
                3 + usize::from(normalized),
                2 + usize::from(normalized),
                format!(
                    "{}/{shape}",
                    if normalized {
                        "normalize-leading"
                    } else {
                        "monic"
                    }
                ),
            )
        }
        "ineq" => (
            2,
            if args[1] == 0 { 1 } else { 2 },
            if args[1] == 0 {
                "zero-offset"
            } else {
                "nonzero-offset"
            }
            .into(),
        ),
        "gcd" | "mod" => {
            // Count the emitted recurrence, without recomputing divisions or the solution.
            let is_division = |line: &&str| {
                if spec.key == "mod" {
                    line.contains(". Euclidean division:")
                } else {
                    line.contains("·") && !line.contains(". Check:") && !line.contains(". lcm")
                }
            };
            let k = text.steps.iter().copied().take_while(is_division).count();
            if k == 0 {
                return Err("missing Euclidean chain".into());
            }
            if spec.key == "gcd" {
                (k + 3, k + 2, format!("euclid-{k}"))
            } else {
                (k + 4, k + 3, format!("extended-euclid-{k}"))
            }
        }
        "deriv" => (
            default.0,
            default.1,
            format!("derivative-support-{}", support(&args[1..3])),
        ),
        "int" => (
            default.0,
            default.1,
            format!("integrand-support-{}", support(&args[1..3])),
        ),
        "m2" => {
            let live = usize::from(args[0] != 0 && args[3] != 0)
                + usize::from(args[1] != 0 && args[2] != 0);
            (
                default.0,
                default.1,
                format!("active-diagonal-products-{live}"),
            )
        }
        "m3" => {
            let live = args[..3].iter().filter(|&&a| a != 0).count();
            (
                default.0,
                default.1,
                format!("active-first-row-cofactors-{live}"),
            )
        }
        _ => (default.0, default.1, "base".into()),
    };
    if steps != expected {
        return Err(format!(
            "{}: expected {expected} numbered steps, got {steps}",
            spec.family
        )
        .into());
    }
    Ok(Structure {
        signature: format!("{}/{variant}", spec.family),
        depth,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn depth_does_not_include_independent_checks_or_sibling_branches() {
        assert_eq!(depth(SPECS[10].links, SPECS[10].target), 4);
        assert_eq!(
            depth(SPECS[12].links, SPECS[12].target).max(depth(SPECS[12].links, 3)),
            2
        );
        assert_eq!(depth(SPECS[3].links, SPECS[3].target), 3);
    }
}
