use std::io;

use super::algebra::integers;

pub(super) fn terms<const N: usize>(text: &str, units: [&str; N]) -> Option<[i64; N]> {
    let mut rest = text;
    let mut coefficients = [0; N];
    let mut min_index = 0;
    let mut sign = 1;
    while !rest.is_empty() {
        let (first, following, next_sign) = if let Some((head, tail)) = rest.split_once(" ") {
            if let Some(tail) = tail.strip_prefix("+ ") {
                (head, tail, 1)
            } else {
                (head, tail.strip_prefix("- ")?, -1)
            }
        } else {
            (rest, "", 1)
        };
        if first.is_empty() || (min_index != 0 && first.starts_with('-')) {
            return None;
        }
        let mut next_index = None;
        for (index, &unit) in units.iter().enumerate().skip(min_index) {
            let Some(raw) = first.strip_suffix(unit) else {
                continue;
            };
            let value = match raw {
                "" if !unit.is_empty() => Some(1),
                "-" if !unit.is_empty() => Some(-1),
                n => n
                    .parse::<i64>()
                    .ok()
                    .filter(|v| (-1_000_000..=1_000_000).contains(v) && v.to_string() == n),
            };
            if let Some(value) = value {
                coefficients[index] = sign * value;
                next_index = Some(index + 1);
                break;
            }
        }
        min_index = next_index?;
        if following.is_empty() && first.len() != rest.len() {
            return None;
        }
        rest = following;
        sign = next_sign;
    }
    (min_index > 0).then_some(coefficients)
}

fn matching(line: &str, form: &str, values: &[i64]) -> io::Result<bool> {
    let (shape, numbers) = integers(line)?;
    Ok(shape == form && numbers == values)
}

fn shape_atom(x: i64) -> &'static str {
    if x < 0 { "(#)" } else { "#" }
}

pub fn quadratic(question: &str, steps: &[&str], answer: &str) -> io::Result<bool> {
    let Some([a, b, c]) = question
        .strip_prefix("Solve ")
        .and_then(|p| p.strip_suffix(" = 0 over the integers."))
        .and_then(|p| terms(p, ["x^2", "x", ""]))
    else {
        return Ok(false);
    };
    if !(1..=5).contains(&a) || b % a != 0 || c % a != 0 {
        return Ok(false);
    }
    let steps = if a != 1 {
        let Some((head, tail)) = steps.split_first() else {
            return Ok(false);
        };
        if head
            .strip_prefix(&format!("Divide both sides by {a}: "))
            .and_then(|p| p.strip_suffix(" = 0."))
            .and_then(|p| terms(p, ["x^2", "x", ""]))
            != Some([1, b / a, c / a])
        {
            return Ok(false);
        }
        tail
    } else {
        steps
    };
    let [factorization, root_step, check] = steps else {
        return Ok(false);
    };
    let Some((left, right)) = answer.split_once(", ") else {
        return Ok(false);
    };
    let (Ok(x), Ok(y)) = (left.parse::<i64>(), right.parse::<i64>()) else {
        return Ok(false);
    };
    if !(-100..=100).contains(&x)
        || !(-100..=100).contains(&y)
        || x >= y
        || x + y != -b / a
        || x * y != c / a
        || answer != format!("{x}, {y}")
    {
        return Ok(false);
    }
    let parse_factor = |s: &str| -> Option<(i64, usize)> {
        if s.starts_with('x') {
            return Some((0, 1));
        }
        let end = s.find(')')?;
        let [one, c] = terms(s.get(1..end)?, ["x", ""])?;
        (s.starts_with('(') && one == 1).then_some((-c, end + 1))
    };
    let prefix = format!(
        "Look for two roots with sum {} and product {}. The pair {x}, {y} gives the factorization ",
        -b / a,
        c / a
    );
    let Some(factors) = factorization
        .strip_prefix(&prefix)
        .and_then(|s| s.strip_suffix(" = 0."))
    else {
        return Ok(false);
    };
    let Some((u, end)) = parse_factor(factors) else {
        return Ok(false);
    };
    let Some((v, end2)) = parse_factor(&factors[end..]) else {
        return Ok(false);
    };
    // Equality of factorization coefficients and a nonzero quadratic leading factor certify completeness.
    Ok(end + end2 == factors.len()
        && u == x
        && v == y
        && matching(root_step, "So x = # or x = #.", &[x, y])?
        && matching(
            check,
            "Check: the sum of the roots is # and the product is #.",
            &[x + y, x * y],
        )?)
}

pub fn derivative(question: &str, steps: &[&str], answer: &str) -> io::Result<bool> {
    let [d0, d1] = steps else {
        return Ok(false);
    };
    let Some((poly, point)) = question
        .strip_prefix("Let f(x) = ")
        .and_then(|p| p.split_once(". Find f'("))
        .and_then(|(e, p)| p.strip_suffix(").").map(|p| (e, p)))
    else {
        return Ok(false);
    };
    let (Some([a, b, c, d]), Ok(x)) = (terms(poly, ["x^3", "x^2", "x", ""]), point.parse::<i64>())
    else {
        return Ok(false);
    };
    if !(1..=8).contains(&a) || b.abs() > 9 || c.abs() > 15 || d.abs() > 15 || x.abs() > 8 {
        return Ok(false);
    }
    let f = |v: i64| ((a * v + b) * v + c) * v + d;
    // A symmetric finite-difference stencil is exact for a cubic at integer x.
    let slope = (8 * (f(x + 1) - f(x - 1)) - (f(x + 2) - f(x - 2))) / 12;
    let Some(coefficients) = d0
        .strip_prefix("Differentiate term by term: f'(x) = ")
        .and_then(|p| p.strip_suffix('.'))
        .and_then(|p| terms(p, ["x^2", "x", ""]))
    else {
        return Ok(false);
    };
    let positive = 3 * a;
    if coefficients != [positive, 2 * b, c] {
        return Ok(false);
    }
    let xatom = shape_atom(x);
    let batom = shape_atom(2 * b);
    let catom = shape_atom(c);
    let shape = format!("Substitute x = #: f'(#) = #·{xatom}^# + {batom}·{xatom} + {catom} = #.");
    Ok(positive * x * x + 2 * b * x + c == slope
        && matching(d1, &shape, &[x, x, positive, x, 2, 2 * b, x, c, slope])?
        && answer == slope.to_string())
}

fn rat(raw: &str) -> Option<(i64, i64)> {
    let (numerator, denominator) = raw.split_once('/').unwrap_or((raw, "1"));
    let n = numerator.parse::<i64>().ok()?;
    let d = denominator.parse::<i64>().ok()?;
    ((-1_000_000..=1_000_000).contains(&n) && (1..=6).contains(&d)).then_some((n, d))
}

fn exact(raw: &str, n6: i64) -> bool {
    rat(raw).is_some_and(|(n, d)| n * 6 == n6 * d)
}

pub fn integral(question: &str, steps: &[&str], answer: &str) -> io::Result<bool> {
    let [s0, s1, s2] = steps else {
        return Ok(false);
    };
    let Some((lo, hi, poly)) = question
        .strip_prefix("Evaluate the definite integral ∫ from ")
        .and_then(|p| p.split_once(" to "))
        .and_then(|(l, p)| p.split_once(" of (").map(|(h, p)| (l, h, p)))
        .and_then(|(l, h, p)| {
            p.strip_suffix(") dx. Give an exact integer or fraction.")
                .map(|p| (l, h, p))
        })
    else {
        return Ok(false);
    };
    let (Ok(l), Ok(h), Some([a, b, c])) = (
        lo.parse::<i64>(),
        hi.parse::<i64>(),
        terms(poly, ["x^2", "x", ""]),
    ) else {
        return Ok(false);
    };
    if !(1..=6).contains(&a) || b.abs() > 16 || c.abs() > 16 || l.abs() > 7 || h.abs() > 7 || l >= h
    {
        return Ok(false);
    }
    let Some(coefficients) = s0
        .strip_prefix("An antiderivative is F(x) = ")
        .and_then(|s| s.strip_suffix('.'))
        .and_then(|s| terms(s, ["x^3/3", "x^2/2", "x"]))
    else {
        return Ok(false);
    };
    if coefficients != [a, b, c] {
        return Ok(false);
    }
    let f = |x: i64| (a * x + b) * x + c;
    let fq = |x: i64| 2 * a * x * x * x + 3 * b * x * x + 6 * c * x;
    // Simpson's rule is exact for the quadratic integrand; retain denominator six.
    let m = l + h;
    let quadrature = (h - l) * (f(l) + a * m * m + 2 * b * m + 4 * c + f(h));
    let eval_prefix = format!("F({h}) = ");
    let eval_split = format!(", F({l}) = ");
    let value_prefix = format!("The definite integral is F({h}) - F({l}) = ");
    let Some((upper, lower)) = s1
        .strip_prefix(&eval_prefix)
        .and_then(|s| s.strip_suffix('.'))
        .and_then(|s| s.split_once(&eval_split))
    else {
        return Ok(false);
    };
    let Some(diff) = s2
        .strip_prefix(&value_prefix)
        .and_then(|s| s.strip_suffix('.'))
    else {
        return Ok(false);
    };
    Ok(exact(upper, fq(h))
        && exact(lower, fq(l))
        && fq(h) - fq(l) == quadrature
        && exact(diff, quadrature)
        && exact(answer, quadrature))
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn parses_polynomial_signs_and_proves_integrals_without_float() {
        assert_eq!(terms("x^2 - x - 9", ["x^2", "x", ""]), Some([1, -1, -9]));
        assert_eq!(terms("-x^2 + x - 9", ["x^2", "x", ""]), Some([-1, 1, -9]));
        assert!(exact("-1/2", -3));
        assert!(!exact("-1/3", -3));
        assert!(terms("x + x", ["x", ""]).is_none());
    }
}
