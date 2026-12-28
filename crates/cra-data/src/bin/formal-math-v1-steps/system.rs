use std::io;

use super::{algebra::integers, polynomial::terms};

fn matching(line: &str, form: &str, expected: &[i64]) -> io::Result<bool> {
    let (shape, nums) = integers(line)?;
    Ok(shape == form && nums == expected)
}

fn atom(v: i64) -> &'static str {
    if v < 0 { "(#)" } else { "#" }
}
fn determinant(a: i64, b: i64, c: i64, d: i64) -> i64 {
    a * d - b * c
}

// Parse equations independently from the stored instance key or planted solution.
fn equation(line: &str) -> Option<[i64; 3]> {
    let (lhs, rhs) = line.split_once(" = ")?;
    let [x, y] = terms(lhs, ["x", "y"])?;
    let n = rhs
        .parse::<i64>()
        .ok()
        .filter(|v| (-162..=162).contains(v) && v.to_string() == rhs)?;
    (x != 0 && y != 0 && x.abs() <= 9 && y.abs() <= 9).then_some([x, y, n])
}

pub fn verify(question: &str, steps: &[&str], answer: &str, composite: bool) -> io::Result<bool> {
    let [intro, first, second, output]: [&str; 4] =
        match question.split('\n').collect::<Vec<_>>().try_into() {
            Ok(v) => v,
            Err(_) => return Ok(false),
        };
    if intro != "Solve the system over the integers:" {
        return Ok(false);
    }
    let (Some([a, b, e]), Some([c, d, f])) = (equation(first), equation(second)) else {
        return Ok(false);
    };
    let det = determinant(a, b, c, d);
    if det == 0 {
        return Ok(false);
    }
    // Use exact Cramer's rule for uniqueness and integrality, irrespective of
    // the elimination worksheet. Check both equations and both quotients.
    let xn = determinant(e, b, f, d);
    let yn = determinant(a, e, c, f);
    if xn % det != 0 || yn % det != 0 {
        return Ok(false);
    }
    let (x, y) = (xn / det, yn / det);
    if a * x + b * y != e || c * x + d * y != f || x.abs() > 9 || y.abs() > 9 {
        return Ok(false);
    }
    let [s0, s1, s2, s3, extra @ ..] = steps else {
        return Ok(false);
    };
    let [aa, da, ba, ca, ea, fa, xa, ya] = [a, d, b, c, e, f, x, y].map(atom);
    let eliminate = format!(
        "Multiply the first equation by # and the second by #, then subtract: ({aa}·{da} - {ba}·{ca})x = {ea}·{da} - {fa}·{ba}."
    );
    if !matching(s0, &eliminate, &[d, b, a, d, b, c, e, d, f, b])?
        || !matching(
            s1,
            "The coefficient is #, so #x = # and x = #.",
            &[det, det, xn, x],
        )?
    {
        return Ok(false);
    }
    let prefix = format!("Substitute x = {x} into the first equation: ");
    let split = format!(" = {e}. Move the constant to the right: ");
    let Some((left, right)) = s2.strip_prefix(&prefix).and_then(|v| v.split_once(&split)) else {
        return Ok(false);
    };
    if terms(left, ["y", ""]) != Some([b, a * x])
        || !matching(
            right,
            "#y = #. Dividing by # gives y = #.",
            &[b, e - a * x, b, y],
        )?
        || !matching(
            s3,
            &format!("Check the second equation: {ca}·{xa} + {da}·{ya} = #."),
            &[c, x, d, y, f],
        )?
    {
        return Ok(false);
    }
    if !composite {
        return Ok(extra.is_empty()
            && output == "Give x and y, separated by a comma."
            && answer == format!("{x}, {y}"));
    }
    let [s4] = extra else {
        return Ok(false);
    };
    let Some(expr) = output
        .strip_prefix("Then compute ")
        .and_then(|v| v.strip_suffix('.'))
    else {
        return Ok(false);
    };
    let Some([p, q, r]) = terms(expr, ["x", "y", ""]) else {
        return Ok(false);
    };
    if p == 0
        || q == 0
        || p.abs() > 9
        || q.abs() > 9
        || r.abs() > 9
        || p * b == q * a
        || p * d == q * c
    {
        return Ok(false);
    }
    let Some(right) = s4.strip_prefix(&format!("Substitute x = {x} and y = {y} into {expr}: "))
    else {
        return Ok(false);
    };
    let [pa, qa, ra] = [p, q, r].map(atom);
    let value = p * x + q * y + r;
    Ok(matching(
        right,
        &format!("{pa}·{xa} + {qa}·{ya} + {ra} = #."),
        &[p, x, q, y, r, value],
    )? && answer == value.to_string())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn declines_singular_and_malformed_equations() {
        assert_eq!(equation("-x + 2y = -5"), Some([-1, 2, -5]));
        assert!(equation("2x + 3x = -5").is_none());
        assert!(!verify("Solve the system over the integers:\nx + 2y = 2\n2x + 4y = 4\nGive x and y, separated by a comma.",&[],"2, 0",false).unwrap());
    }
}
