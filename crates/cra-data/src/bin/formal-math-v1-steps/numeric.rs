use std::io;

use super::algebra::integers;

fn extract<const N: usize>(line: &str, expected: &str) -> io::Result<Option<[i64; N]>> {
    let (shape, nums) = integers(line)?;
    Ok(if shape == expected {
        nums.try_into().ok()
    } else {
        None
    })
}

fn eq(line: &str, expected: &str, nums: &[i64]) -> io::Result<bool> {
    let (shape, actual) = integers(line)?;
    Ok(shape == expected && actual == nums)
}

fn within(x: i64, low: i64, high: i64) -> bool {
    (low..=high).contains(&x)
}

pub fn matrix2(question: &str, steps: &[&str], answer: &str) -> io::Result<bool> {
    let [rule, calculation] = steps else {
        return Ok(false);
    };
    let Some([a, b, c, d]) = extract(
        question,
        "Find the determinant of the matrix [[#, #], [#, #]].",
    )?
    else {
        return Ok(false);
    };
    if [a, b, c, d].into_iter().any(|x| !within(x, -15, 15)) {
        return Ok(false);
    }
    let [p, q] = [a * d, b * c];
    let pa = if p < 0 { "(#)" } else { "#" };
    let qa = if q < 0 { "(#)" } else { "#" };
    let form = format!("det = (#)·(#) - (#)·(#) = {pa} - {qa} = #.");
    Ok(*rule == "For a 2×2 matrix the determinant is ad - bc."
        && eq(calculation, &form, &[a, d, b, c, p, q, p - q])?
        && answer == (p - q).to_string())
}

pub fn series(question: &str, steps: &[&str], answer: &str, modular: bool) -> io::Result<bool> {
    let [s0, s1, s2, s3] = steps else {
        return Ok(false);
    };
    let (a, d, n, m) = if modular {
        let Some([a, d, n, m]) = extract(
            question,
            "An arithmetic sequence has first term # and common difference #. Take the sum of its first # terms and divide that sum by #. Give the nonnegative remainder.",
        )?
        else {
            return Ok(false);
        };
        if !within(m, 5, 97) {
            return Ok(false);
        }
        (a, d, n, Some(m))
    } else {
        let Some([a, d, n]) = extract(
            question,
            "An arithmetic sequence has first term # and common difference #. Find the sum of its first # terms.",
        )?
        else {
            return Ok(false);
        };
        (a, d, n, None)
    };
    if !within(a, -100, 100) || !within(d, 2, 35) || !within(n, 8, 75) {
        return Ok(false);
    }
    let mut last = a;
    let mut sum = 0;
    for i in 0..n {
        if i > 0 {
            last += d;
        }
        sum += last;
    }
    if n * (a + last) != 2 * sum {
        return Ok(false);
    }
    let left = if a < 0 { "(#)" } else { "#" };
    let right = if last < 0 { "(#)" } else { "#" };
    let s0_ok = eq(
        s0,
        &format!("The last term is a_# = {left} + #·# = #."),
        &[n, a, n - 1, d, last],
    )?;
    let s1_ok = if modular {
        eq(
            s1,
            &format!("Then a_# + a_n = {left} + {right} = #."),
            &[1, a, last, a + last],
        )?
    } else {
        eq(
            s1,
            &format!("Use S = n(a_# + a_n)/# with a_# + a_n = {left} + {right} = #."),
            &[1, 2, 1, a, last, a + last],
        )?
    };
    let s2_ok = eq(s2, "S = #·(#)/# = #.", &[n, a + last, 2, sum])?;
    let (s3_ok, expected) = if let Some(m) = m {
        let q = sum.div_euclid(m);
        let r = sum.rem_euclid(m);
        let factor = if q < 0 { "(#)" } else { "#" };
        (
            eq(
                s3,
                &format!("Use the nonnegative remainder: # = {factor}·# + #, with # ≤ # < #."),
                &[sum, q, m, r, 0, r, m],
            )?,
            r,
        )
    } else {
        (
            eq(s3, "Check by direct addition of the # terms: #.", &[n, sum])?,
            sum,
        )
    };
    Ok(s0_ok && s1_ok && s2_ok && s3_ok && answer == expected.to_string())
}

fn division_chain(mut a: i64, mut b: i64, lines: &[&str], shape: &str) -> io::Result<Option<i64>> {
    // Check each submitted Euclidean identity and its remainder range, including termination.
    for line in lines {
        if b <= 0 {
            return Ok(None);
        }
        let Some([x, q, y, r]) = extract(line, shape)? else {
            return Ok(None);
        };
        if x != a || y != b || q < 0 || !within(r, 0, b - 1) || x != q * y + r {
            return Ok(None);
        }
        (a, b) = (b, r);
    }
    Ok((b == 0).then_some(a))
}

pub fn gcd_lcm(question: &str, steps: &[&str], answer: &str) -> io::Result<bool> {
    let [divisions @ .., s0, s1, s2] = steps else {
        return Ok(false);
    };
    let Some([a, b]) = extract(
        question,
        "Find the greatest common divisor and the least common multiple of # and #. Give them separated by a comma.",
    )?
    else {
        return Ok(false);
    };
    if !within(a, 2, 1000) || !within(b, a + 1, 1000) {
        return Ok(false);
    }
    let Some(gcd) = division_chain(b, a, divisions, "# = #·# + #.")? else {
        return Ok(false);
    };
    let scan = (1..=a).rev().find(|s| a % s == 0 && b % s == 0).unwrap();
    let lcm = a * b / scan;
    Ok(gcd == scan
        && eq(
            s0,
            "The divisor in the final division is #, so gcd = #.",
            &[gcd, gcd],
        )?
        && eq(s1, "lcm = #·#/# = #.", &[a, b, gcd, lcm])?
        && eq(s2, "Check: #·# = #·# = #.", &[gcd, lcm, a, b, a * b])?
        && answer == format!("{gcd}, {lcm}"))
}

pub fn modular(question: &str, steps: &[&str], answer: &str) -> io::Result<bool> {
    let [divisions @ .., bezout, inverse, multiply, representative] = steps else {
        return Ok(false);
    };
    let Some([a, r, m, zero, upper]) = extract(
        question,
        "Solve #x ≡ # (mod #) for the unique integer # ≤ x < #.",
    )?
    else {
        return Ok(false);
    };
    if !within(m, 7, 211) || zero != 0 || m != upper || !within(a, 2, m - 1) || !within(r, 1, m - 1)
    {
        return Ok(false);
    }
    let Some(g) = division_chain(m, a, divisions, "Euclidean division: # = #·# + #.")? else {
        return Ok(false);
    };
    if g != 1 {
        return Ok(false);
    }
    let mut solutions = (0..m).filter(|v| (a * v) % m == r);
    let Some(x) = solutions.next() else {
        return Ok(false);
    };
    if solutions.next().is_some() {
        return Ok(false);
    }
    let Some(inv) = (0..m).find(|v| (a * v) % m == 1) else {
        return Ok(false);
    };
    let (_, nums) = integers(bezout)?;
    let &[ca, u, cm, v, unity, printed_u, printed_inv, modulus] = nums.as_slice() else {
        return Ok(false);
    };
    let lhs = if u < 0 { "(#)" } else { "#" };
    let rhs = if v < 0 { "(#)" } else { "#" };
    let shape = format!("Back-substitution gives #·{lhs} + #·{rhs} = #, so {lhs} ≡ # (mod #).");
    Ok(ca == a
        && cm == m
        && unity == 1
        && a * u + m * v == 1
        && u == printed_u
        && inv == printed_inv
        && modulus == m
        && eq(bezout, &shape, &nums)?
        && eq(
            inverse,
            "The inverse of # modulo # is #, because #·# = # + #·#.",
            &[a, m, inv, a, inv, 1, (a * inv - 1) / m, m],
        )?
        && eq(
            multiply,
            "Multiply #x ≡ # by #: x ≡ #·# ≡ # (mod #).",
            &[a, r, inv, r, inv, x, m],
        )?
        && (r * inv) % m == x
        && eq(
            representative,
            "The representative in # ≤ x < # is #; check #·# = # and # mod # = #.",
            &[0, m, x, a, x, a * x, a * x, m, r],
        )?
        && answer == x.to_string())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn division_chain_rejects_bad_remainder_even_for_true_equation() {
        assert_eq!(
            division_chain(22, 7, &["22 = 3·7 + 1.", "7 = 7·1 + 0."], "# = #·# + #.").unwrap(),
            Some(1)
        );
        assert_eq!(
            division_chain(22, 7, &["22 = 2·7 + 8.", "7 = 0·8 + 7."], "# = #·# + #.").unwrap(),
            None
        );
    }
}
