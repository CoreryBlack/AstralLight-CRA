use super::quality_keys::gcd;

// Recompute the reference from the saved problem parameters, not the generator's answer.
// Bounded searches are used for equation and congruence families; matrices use a permutation sum.
pub fn answer(key: &str) -> Option<String> {
    let (kind, args) = key.split_once(':')?;
    let args = args
        .split(':')
        .map(str::parse::<i64>)
        .collect::<Result<Vec<_>, _>>()
        .ok()?;
    let unique = |mut values: Vec<i64>| (values.len() == 1).then(|| values.remove(0));
    let solve = |a: i64, b: i64, x: i64| {
        let rhs = a * x + b;
        unique((-100..=100).filter(|v| a * v + b == rhs).collect())
    };
    let seq = |a: i64, d: i64, n: i64| (0..n).map(|i| a + i * d).sum::<i64>();
    let system = |a, b, c, d, x, y| {
        let (r, s) = (a * x + b * y, c * x + d * y);
        let determinant = a * d - b * c;
        if determinant == 0 {
            return None;
        }
        let numerators: (i64, i64) = (r * d - b * s, a * s - r * c);
        if numerators.0 % determinant != 0 || numerators.1 % determinant != 0 {
            return None;
        }
        Some((numerators.0 / determinant, numerators.1 / determinant))
    };
    let bounded = |n: i64| (1..=100).contains(&n);
    Some(match (kind, args.as_slice()) {
        ("linear", &[a, b, x]) => solve(a, b, x)?.to_string(),
        ("repair", &[a, b, x, proposal]) => {
            let x = solve(a, b, x)?;
            format!("{}, {x}", if x == proposal { "yes" } else { "no" })
        }
        ("system", &[a, b, c, d, x, y]) => {
            let (x, y) = system(a, b, c, d, x, y)?;
            format!("{x}, {y}")
        }
        ("systemexpr", &[a, b, c, d, x, y, p, q, r]) => {
            let (x, y) = system(a, b, c, d, x, y)?;
            (p * x + q * y + r).to_string()
        }
        ("quadratic", &[a, u, v]) if a != 0 => {
            let roots = (-100..=100)
                .filter(|&x| a * x * x - a * (u + v) * x + a * u * v == 0)
                .map(|r| r.to_string())
                .collect::<Vec<_>>();
            if roots.is_empty() {
                return None;
            }
            roots.join(", ")
        }
        ("arith", &[a, d, n]) if bounded(n) => seq(a, d, n).to_string(),
        ("seriesmod", &[a, d, n, m]) if bounded(n) && m > 0 => {
            seq(a, d, n).rem_euclid(m).to_string()
        }
        ("geom", &[a, r, n]) if (1..=14).contains(&n) && r.abs() <= 5 => {
            (0..n as u32).map(|i| a * r.pow(i)).sum::<i64>().to_string()
        }
        ("ineq", &[a, s, lo, hi])
            if a > 0
                && (-100..=100).contains(&lo)
                && (-100..=100).contains(&hi)
                && s.abs() <= 100 =>
        {
            (-200..=200)
                .filter(|x| (lo..=hi).contains(&(a * x + s)))
                .count()
                .to_string()
        }
        ("gcd", &[a, b]) if a > 0 && b > 0 => {
            let g = gcd(a, b);
            format!("{g}, {}", (a / g) * b)
        }
        ("mod", &[m, a, x]) if (2..=1_000).contains(&m) => {
            let rhs = (a * x).rem_euclid(m);
            unique((0..m).filter(|v| (a * v).rem_euclid(m) == rhs).collect())?.to_string()
        }
        ("deriv", &[a, b, c, d, x]) if x.abs() <= 100 => {
            let f = |x| ((a * x + b) * x + c) * x + d;
            ((8 * (f(x + 1) - f(x - 1)) - (f(x + 2) - f(x - 2))) / 12).to_string()
        }
        ("int", &[a, b, c, lo, hi]) if lo.abs() <= 100 && hi.abs() <= 100 && lo < hi => {
            // Exact Simpson rule for degree <= 3, using four times the midpoint value.
            let f = |x| (a * x + b) * x + c;
            let mid = lo + hi;
            let numerator = (hi - lo) * (f(lo) + a * mid * mid + 2 * b * mid + 4 * c + f(hi));
            let divisor = gcd(numerator, 6);
            if divisor == 6 {
                (numerator / 6).to_string()
            } else {
                format!("{}/{}", numerator / divisor, 6 / divisor)
            }
        }
        ("m2", &[a, b, c, d]) => (a * d - c * b).to_string(),
        ("m3", &[a, b, c, d, e, f, g, h, i]) => {
            let rows = [[a, b, c], [d, e, f], [g, h, i]];
            [
                [0, 1, 2],
                [1, 2, 0],
                [2, 0, 1],
                [1, 0, 2],
                [0, 2, 1],
                [2, 1, 0],
            ]
            .iter()
            .enumerate()
            .map(|(n, p)| {
                let product = (0..3).map(|row| rows[row][p[row]]).product::<i64>();
                if n < 3 { product } else { -product }
            })
            .sum::<i64>()
            .to_string()
        }
        ("dice", &[a, b, sum]) if bounded(a) && bounded(b) => (1..=a)
            .flat_map(|x| (1..=b).map(move |y| x + y))
            .filter(|&s| s == sum)
            .count()
            .to_string(),
        _ => return None,
    })
}
