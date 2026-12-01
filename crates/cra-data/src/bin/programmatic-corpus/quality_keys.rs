use sha2::{Digest, Sha256};

pub fn stem_digest(key: &str) -> Result<[u8; 32], String> {
    Ok(Sha256::digest(identity(key)?.as_bytes()).into())
}

fn identity(key: &str) -> Result<String, String> {
    let (kind, args) = key.split_once(':').ok_or("missing key arguments")?;
    let args = args
        .split(':')
        .map(|value| value.parse::<i64>().map_err(|_| "invalid integer key"))
        .collect::<Result<Vec<_>, _>>()?;
    if args
        .iter()
        .any(|&value| !(-1_000_000..=1_000_000).contains(&value))
    {
        return Err("key arguments outside audit bounds".into());
    }
    let sort = |a: i64, b: i64| (a.min(b), a.max(b));
    let normalized = match (kind, args.as_slice()) {
        ("linear", [a, b, x]) | ("repair", [a, b, x, _]) => {
            let divisor = gcd(*a, *b).max(1) * if *a < 0 { -1 } else { 1 };
            format!("linear:{}:{}:{x}", a / divisor, b / divisor)
        }
        ("arith", [a, d, n]) | ("seriesmod", [a, d, n, _]) => format!("arith:{a}:{d}:{n}"),
        ("system", [a, b, c, d, x, y]) | ("systemexpr", [a, b, c, d, x, y, _, _, _]) => {
            let normalize = |a: i64, b: i64| {
                let sign = if a < 0 || (a == 0 && b < 0) { -1 } else { 1 };
                let divisor = gcd(a, b).max(1);
                (a / divisor * sign, b / divisor * sign)
            };
            let mut rows = [normalize(*a, *b), normalize(*c, *d)];
            rows.sort_unstable();
            format!(
                "system:{}:{}:{}:{}:{x}:{y}",
                rows[0].0, rows[0].1, rows[1].0, rows[1].1
            )
        }
        ("quadratic", [_, a, b]) => {
            let (a, b) = sort(*a, *b);
            format!("quadratic:{a}:{b}")
        }
        ("deriv", [a, b, c, _, x]) => format!("deriv:{a}:{b}:{c}:{x}"),
        ("ineq", [a, s, lo, hi]) => {
            let (lo, hi) = (lo - s, hi - s);
            let divisor = gcd(gcd(*a, lo), hi).max(1);
            format!("ineq:{}:{}:{}", a / divisor, lo / divisor, hi / divisor)
        }
        ("dice", [a, b, s]) => {
            let (a, b) = sort(*a, *b);
            format!("dice:{a}:{b}:{}", (*s).min(a + b + 2 - s))
        }
        ("gcd", [a, b]) => {
            let (a, b) = sort(*a, *b);
            format!("gcd:{a}:{b}")
        }
        ("mod", [_, _, _]) => key.to_string(),
        ("m2", [a, b, c, d]) => {
            let (b, c) = sort(*b, *c);
            format!("m2:{a}:{b}:{c}:{d}")
        }
        ("m3", [a, b, c, d, e, f, g, h, i]) => {
            let normal = [a, b, c, d, e, f, g, h, i];
            let transposed = [a, d, g, b, e, h, c, f, i];
            format!("m3:{:?}", normal.min(transposed))
        }
        ("int", [_, _, _, _, _]) => key.to_string(),
        ("geom", [_, _, _]) => key.to_string(),
        _ => return Err(format!("unknown key kind or arity: {kind}")),
    };
    Ok(normalized)
}

pub fn gcd(mut a: i64, mut b: i64) -> i64 {
    while b != 0 {
        (a, b) = (b, a % b);
    }
    a.abs()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn normalizes_targeted_equivalences_and_shared_stems() {
        for (a, b) in [
            ("linear:2:-3:4", "repair:2:-3:4:-1"),
            ("arith:1:2:10", "seriesmod:1:2:10:7"),
            ("system:1:2:3:1:4:5", "systemexpr:-6:-2:2:4:4:5:1:2:3"),
            ("quadratic:1:-3:7", "quadratic:2:7:-3"),
            ("deriv:1:2:3:4:5", "deriv:1:2:3:9:5"),
            ("ineq:2:5:1:11", "ineq:1:0:-2:3"),
            ("m2:1:2:3:4", "m2:1:3:2:4"),
            ("dice:4:6:5", "dice:6:4:5"),
        ] {
            assert_eq!(identity(a), identity(b), "{a} vs {b}");
        }
        assert_ne!(identity("arith:1:2:10"), identity("arith:1:2:11"));
        assert!(identity("unknown:0").is_err());
    }
}
