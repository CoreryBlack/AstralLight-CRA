use std::io;

pub fn verify(family: &str, text: &str) -> io::Result<()> {
    let invalid = || io::Error::other("invalid decoded algebra document");
    let (question, worked) = text
        .strip_prefix("Problem: ")
        .and_then(|s| s.split_once("\nSolution:\n"))
        .ok_or_else(invalid)?;
    let (steps, answer) = worked.split_once("\nAnswer: ").ok_or_else(invalid)?;
    let steps: Vec<_> = steps
        .split('\n')
        .enumerate()
        .map(|(i, line)| {
            line.strip_prefix(&format!("{}. ", i + 1))
                .ok_or_else(invalid)
        })
        .collect::<io::Result<_>>()?;
    let ok = match family {
        "linear-equation" => solve_linear(question, &steps, answer)?,
        "repair-linear-proposal" => repair(question, &steps, answer)?,
        "integer-inequality-count" => inequality(question, &steps, answer)?,
        "matrix-2x2-determinant" => super::numeric::matrix2(question, &steps, answer)?,
        "arithmetic-series" => super::numeric::series(question, &steps, answer, false)?,
        "series-then-remainder" => super::numeric::series(question, &steps, answer, true)?,
        "gcd-lcm" => super::numeric::gcd_lcm(question, &steps, answer)?,
        "modular-inverse" => super::numeric::modular(question, &steps, answer)?,
        "quadratic-integer-roots" => super::polynomial::quadratic(question, &steps, answer)?,
        "polynomial-derivative" => super::polynomial::derivative(question, &steps, answer)?,
        "definite-integral" => super::polynomial::integral(question, &steps, answer)?,
        "two-variable-system" => super::system::verify(question, &steps, answer, false)?,
        "system-then-expression" => super::system::verify(question, &steps, answer, true)?,
        _ => false,
    };
    if !ok {
        return Err(io::Error::other(
            "independent validation of question, step or final answer failed",
        ));
    }
    Ok(())
}

pub(super) fn integers(text: &str) -> io::Result<(String, Vec<i64>)> {
    let mut shape = String::new();
    let mut values = Vec::new();
    let mut cursor = 0;
    let bytes = text.as_bytes();
    while cursor < bytes.len() {
        let i = cursor;
        if bytes[i].is_ascii_digit()
            || (bytes[i] == b'-' && bytes.get(i + 1).is_some_and(u8::is_ascii_digit))
        {
            cursor += 1;
            while bytes.get(cursor).is_some_and(u8::is_ascii_digit) {
                cursor += 1;
            }
            let token = &text[i..cursor];
            let number = token
                .parse::<i64>()
                .ok()
                .filter(|n| (-1_000_000..=1_000_000).contains(n))
                .ok_or_else(|| io::Error::other("numeric token outside algebra audit bound"))?;
            if number.to_string() != token {
                return Err(io::Error::other("noncanonical integer token"));
            }
            values.push(number);
            shape.push('#');
        } else {
            let c = text[i..].chars().next().unwrap();
            cursor += c.len_utf8();
            shape.push(c);
        }
    }
    Ok((shape, values))
}

fn eq(line: &str, expected_shape: &str, expected_numbers: &[i64]) -> io::Result<bool> {
    let (shape, numbers) = integers(line)?;
    Ok(shape == expected_shape && numbers == expected_numbers)
}

fn linear_lhs(line: &str) -> Option<(i64, i64)> {
    let (coefficient, offset) = line.split_once('x')?;
    let a = coefficient
        .parse::<i64>()
        .ok()
        .filter(|n| (2..=24).contains(n) && n.to_string() == coefficient)?;
    let b = if offset.is_empty() {
        0
    } else {
        let magnitude = |n: &str| {
            n.parse::<i64>()
                .ok()
                .filter(|value| (1..=140).contains(value) && value.to_string() == n)
        };
        if let Some(n) = offset.strip_prefix(" + ") {
            magnitude(n)?
        } else {
            -magnitude(offset.strip_prefix(" - ")?)?
        }
    };
    Some((a, b))
}

fn equation(line: &str) -> Option<(i64, i64, i64)> {
    let (lhs, rhs) = line.split_once(" = ")?;
    let (a, b) = linear_lhs(lhs)?;
    let rhs_value = rhs
        .parse::<i64>()
        .ok()
        .filter(|n| (-1500..=1500).contains(n) && n.to_string() == rhs)?;
    Some((a, b, rhs_value))
}

fn affine_value(a: i64, b: i64, p: i64) -> i64 {
    a * p + b
}
fn canonical_x(a: i64, b: i64, c: i64) -> Option<i64> {
    // Division establishes the unique integer solution over the stated domain;
    // unlike the historical bounded enumeration this does not exclude x = 0.
    ((c - b) % a == 0).then_some((c - b) / a)
}

fn substitution(
    line: &str,
    prefix: &str,
    rhs: i64,
    a: i64,
    b: i64,
    x: i64,
    always_parenthesized: bool,
) -> io::Result<bool> {
    let left_shape = if x < 0 || always_parenthesized {
        "#·(#)"
    } else {
        "#·#"
    };
    let mut nums = vec![a, x];
    let tail = if b == 0 {
        ""
    } else {
        nums.push(b.abs());
        if b > 0 { " + #" } else { " - #" }
    };
    nums.push(rhs);
    let expected = format!("{left_shape}{tail} = #.");
    match line.strip_prefix(prefix) {
        Some(content) => eq(content, &expected, &nums),
        None => Ok(false),
    }
}

fn solve_linear(question: &str, steps: &[&str], answer: &str) -> io::Result<bool> {
    let [move_step, divide, check] = steps else {
        return Ok(false);
    };
    let Some((a, b, c)) = question
        .strip_prefix("Solve ")
        .and_then(|s| s.strip_suffix(" over the integers."))
        .and_then(equation)
    else {
        return Ok(false);
    };
    let Some(x) = canonical_x(a, b, c) else {
        return Ok(false);
    };
    let movement = if b == 0 {
        eq(
            move_step,
            "The equation already has no constant term: #x = #.",
            &[a, c],
        )?
    } else if b > 0 {
        eq(
            move_step,
            "Subtract # from both sides: #x = # - # = #.",
            &[b, a, c, b, c - b],
        )?
    } else {
        eq(
            move_step,
            "Add # to both sides: #x = # + # = #.",
            &[-b, a, c, -b, c - b],
        )?
    };
    Ok(movement
        && eq(
            divide,
            "Divide both sides by #: x = # / # = #.",
            &[a, c - b, a, x],
        )?
        && affine_value(a, b, x) == c
        && substitution(check, "Check: ", c, a, b, x, true)?
        && answer == x.to_string())
}

fn repair(question: &str, steps: &[&str], answer: &str) -> io::Result<bool> {
    let [substitute, verdict, isolate] = steps else {
        return Ok(false);
    };
    let Some((original, proposal)) = question.strip_prefix("A student solved ")
        .and_then(|s| s.strip_suffix(". Is the proposal correct? Answer yes or no, followed by the correct integer solution."))
        .and_then(|s| s.split_once(" and proposed x = ")) else { return Ok(false); };
    let (Some((a, b, c)), Ok(p)) = (equation(original), proposal.parse::<i64>()) else {
        return Ok(false);
    };
    if !(-100..=100).contains(&p) || p.to_string() != proposal {
        return Ok(false);
    }
    let Some(x) = canonical_x(a, b, c) else {
        return Ok(false);
    };
    let checked = affine_value(a, b, p);
    let correct = checked == c;
    let verdict_ok = if correct {
        eq(
            verdict,
            "The left side equals #, so the proposal is correct.",
            &[c],
        )?
    } else {
        eq(
            verdict,
            "The left side is #, not #, so the proposal is incorrect.",
            &[checked, c],
        )?
    };
    let shape = if b < 0 {
        "Isolate the variable: #x = # - (#) = #. Divide by # to get x = #."
    } else {
        "Isolate the variable: #x = # - # = #. Divide by # to get x = #."
    };
    Ok(substitution(
        substitute,
        &format!("Substitute x = {p} into the left side: "),
        checked,
        a,
        b,
        p,
        false,
    )? && verdict_ok
        && eq(isolate, shape, &[a, c, b, c - b, a, x])?
        && answer == format!("{}, {x}", if correct { "yes" } else { "no" }))
}

fn inequality(question: &str, steps: &[&str], answer: &str) -> io::Result<bool> {
    let [move_step, interval] = steps else {
        return Ok(false);
    };
    let Some(raw) = question
        .strip_prefix("How many integers x satisfy ")
        .and_then(|s| s.strip_suffix('?'))
    else {
        return Ok(false);
    };
    let [lo, lhs, hi]: [&str; 3] = match raw.split(" ≤ ").collect::<Vec<_>>().try_into() {
        Ok(parts) => parts,
        Err(_) => return Ok(false),
    };
    let (Ok(lo), Some((a, b)), Ok(hi)) = (lo.parse::<i64>(), linear_lhs(lhs), hi.parse::<i64>())
    else {
        return Ok(false);
    };
    if lo >= hi
        || !(-100..=100).contains(&lo)
        || !(-100..=100).contains(&hi)
        || a > 9
        || b.abs() > 40
    {
        return Ok(false);
    }
    let l = lo - b;
    let h = hi - b;
    // Exact Euclidean quotient/remainder; also prove no missed edge with inequalities.
    let lower = l.div_euclid(a) + i64::from(l.rem_euclid(a) > 0);
    let upper = h.div_euclid(a);
    let count = (upper - lower + 1).max(0);
    if !((lower - 1) * a < l && lower * a >= l && upper * a <= h && (upper + 1) * a > h) {
        return Ok(false);
    }
    let moved = if b == 0 {
        eq(
            move_step,
            "The constant is zero, so # ≤ #x ≤ #.",
            &[lo, a, hi],
        )?
    } else if b > 0 {
        eq(
            move_step,
            "Subtract # from all parts: # ≤ #x ≤ #.",
            &[b, l, a, h],
        )?
    } else {
        eq(move_step, "Add # to all parts: # ≤ #x ≤ #.", &[-b, l, a, h])?
    };
    let interval_ok = if count == 0 {
        eq(
            interval,
            "Divide by #. The lower bound rounds up to # and the upper bound rounds down to #. Since # > #, no integer satisfies the bounds.",
            &[a, lower, upper, lower, upper],
        )?
    } else {
        let noun = if count == 1 { "integer" } else { "integers" };
        eq(
            interval,
            &format!("Divide by # and round inward: # ≤ x ≤ #, which contains # {noun}."),
            &[a, lower, upper, count],
        )?
    };
    Ok(moved && interval_ok && answer == count.to_string())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rejects_bad_step_even_when_final_answer_is_correct() {
        let text = "Problem: Solve 3x - 2 = -8 over the integers.\nSolution:\n1. Add 2 to both sides: 3x = -8 + 2 = -6.\n2. Divide both sides by 3: x = -6 / 3 = -2.\n3. Check: 3·(-2) - 2 = -8.\nAnswer: -2";
        assert!(verify("linear-equation", text).is_ok());
        assert!(
            verify(
                "linear-equation",
                &text.replace("-8 + 2 = -6", "-8 + 2 = -7")
            )
            .is_err()
        );
        assert!(
            verify(
                "linear-equation",
                &text.replace("Add 2 to both sides", "Subtract 2 from both sides")
            )
            .is_err()
        );
    }

    #[test]
    fn independently_checks_bounds_and_repair_reasons() {
        let text = "Problem: How many integers x satisfy 45 ≤ 7x ≤ 47?\nSolution:\n1. The constant is zero, so 45 ≤ 7x ≤ 47.\n2. Divide by 7. The lower bound rounds up to 7 and the upper bound rounds down to 6. Since 7 > 6, no integer satisfies the bounds.\nAnswer: 0";
        assert!(verify("integer-inequality-count", text).is_ok());
        assert!(verify("integer-inequality-count", &text.replace("7 > 6", "7 < 6")).is_err());
        let text = "Problem: A student solved 3x - 2 = -8 and proposed x = -2. Is the proposal correct? Answer yes or no, followed by the correct integer solution.\nSolution:\n1. Substitute x = -2 into the left side: 3·(-2) - 2 = -8.\n2. The left side equals -8, so the proposal is correct.\n3. Isolate the variable: 3x = -8 - (-2) = -6. Divide by 3 to get x = -2.\nAnswer: yes, -2";
        assert!(verify("repair-linear-proposal", text).is_ok());
        assert!(
            verify(
                "repair-linear-proposal",
                &text.replace("equals -8", "equals -9")
            )
            .is_err()
        );
    }
}
