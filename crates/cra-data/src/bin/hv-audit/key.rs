use std::collections::BTreeMap;

pub fn family_kind(family: &str) -> Result<&'static str, String> {
    Ok(match family {
        "linear-equation" => "linear",
        "repair-linear-proposal" => "repair",
        "two-variable-system" => "system",
        "system-then-expression" => "systemexpr",
        "quadratic-integer-roots" => "quadratic",
        "arithmetic-series" => "arith",
        "series-then-remainder" => "seriesmod",
        "integer-inequality-count" => "ineq",
        "gcd-lcm" => "gcd",
        "modular-inverse" => "mod",
        "polynomial-derivative" => "deriv",
        "definite-integral" => "int",
        "matrix-2x2-determinant" => "m2",
        "matrix-3x3-determinant" => "m3",
        "geometric-series" => "geom",
        "dice-sum-count" => "dice",
        _ => return Err(format!("unknown family {family}")),
    })
}

pub const V2_KINDS: [&str; 16] = [
    "linear",
    "repair",
    "system",
    "systemexpr",
    "quadratic",
    "arith",
    "seriesmod",
    "ineq",
    "gcd",
    "mod",
    "deriv",
    "int",
    "m2",
    "m3",
    "geom",
    "dice",
];

pub struct Parsed {
    pub kind: String,
    pub normalized_s2: String,
    pub variables: u64,
    pub constants: u64,
    pub constraints: u64,
    pub operators: BTreeMap<String, u64>,
}

fn gcd(mut a: i64, mut b: i64) -> i64 {
    while b != 0 {
        (a, b) = (b, a % b);
    }
    a.abs().max(1)
}

fn scaled(a: i64, b: i64) -> (i64, i64) {
    let sign = if a < 0 || (a == 0 && b < 0) { -1 } else { 1 };
    let d = gcd(a, b);
    (a / d * sign, b / d * sign)
}

fn split_rows(a: i64, b: i64, c: i64, d: i64) -> [(i64, i64); 2] {
    let mut rows = [scaled(a, b), scaled(c, d)];
    rows.sort_unstable();
    rows
}

pub fn parse_key(key: &str) -> Result<Parsed, String> {
    let (kind, raw) = key.split_once(':').ok_or("key without arguments")?;
    let args = raw
        .split(':')
        .map(|v| {
            v.parse::<i64>()
                .map_err(|_| "non-integer canonical argument")
        })
        .collect::<Result<Vec<_>, _>>()?;
    if !V2_KINDS.contains(&kind) {
        return Err(format!("unknown canonical kind {kind}"));
    }
    if args.iter().any(|v| !(-1_000_000..=1_000_000).contains(v)) {
        return Err("canonical argument outside audit bounds".into());
    }
    let mut operators = BTreeMap::new();
    let (normalized_s2, variables, constants, constraints) = match (kind, args.as_slice()) {
        ("linear", [a, b, x]) => {
            operators.insert("mul".into(), 1);
            operators.insert(if *b < 0 { "sub" } else { "add" }.into(), 1);
            let d = gcd(*a, *b);
            (format!("linear:{}:{}:{x}", a / d, b / d), 1, 3, 1)
        }
        ("repair", [a, b, x, p]) => {
            operators.insert("mul".into(), 1);
            operators.insert(if *b < 0 { "sub" } else { "add" }.into(), 1);
            let d = gcd(*a, *b);
            (format!("repair:{}:{}:{x}:{p}", a / d, b / d), 1, 3, 1)
        }
        ("system", [a, b, c, d, x, y]) | ("systemexpr", [a, b, c, d, x, y, _, _, _]) => {
            for _ in 0..2 {
                operators.insert("mul".into(), 1);
                operators.insert("add".into(), 1);
            }
            let rows = split_rows(*a, *b, *c, *d);
            (
                format!(
                    "system:{}:{}:{}:{}:{x}:{y}",
                    rows[0].0, rows[0].1, rows[1].0, rows[1].1
                ),
                2,
                if kind == "system" { 6 } else { 9 },
                2,
            )
        }
        ("quadratic", [_, a, b]) => {
            operators.insert("mul".into(), 1);
            operators.insert("square".into(), 1);
            let (a, b) = (a.min(b), a.max(b));
            (format!("quadratic:{a}:{b}"), 1, 3, 1)
        }
        ("arith", [a, d, n]) | ("geom", [a, d, n]) => {
            operators.insert("add".into(), 1);
            operators.insert("mul".into(), 1);
            (
                format!("{kind}:{a}:{d}:{n}"),
                0,
                3,
                if kind == "arith" { 1 } else { 2 },
            )
        }
        ("seriesmod", [a, d, n, m]) => {
            operators.insert("add".into(), 1);
            operators.insert("mul".into(), 1);
            operators.insert("mod".into(), 1);
            (format!("seriesmod:{a}:{d}:{n}:{m}"), 0, 4, 2)
        }
        ("ineq", [a, shift, lo, hi]) => {
            operators.insert("mul".into(), 1);
            operators.insert(if *shift < 0 { "sub" } else { "add" }.into(), 1);
            let (lo, hi) = (lo - shift, hi - shift);
            let d = gcd(gcd(*a, lo), hi);
            (format!("ineq:{}:{}:{}", a / d, lo / d, hi / d), 1, 4, 2)
        }
        ("gcd", [a, b]) => {
            operators.insert("mod".into(), 1);
            let (a, b) = (a.min(b), a.max(b));
            (format!("gcd:{a}:{b}"), 0, 2, 1)
        }
        ("mod", [p, a, b]) => {
            operators.insert("mod".into(), 1);
            operators.insert("mul".into(), 1);
            (format!("mod:{p}:{a}:{b}"), 1, 3, 1)
        }
        ("deriv", [a, b, c, d, x]) => {
            operators.insert("mul".into(), 1);
            operators.insert("power".into(), 2);
            (format!("deriv:{a}:{b}:{c}:{d}:{x}"), 1, 5, 1)
        }
        ("int", [a, b, c, lo, hi]) => {
            operators.insert("power".into(), 1);
            operators.insert("mul".into(), 1);
            operators.insert("div".into(), 1);
            (format!("int:{a}:{b}:{c}:{lo}:{hi}"), 0, 5, 1)
        }
        ("m2", [a, b, c, d]) => {
            operators.insert("mul".into(), 2);
            operators.insert("sub".into(), 1);
            let (b, c) = (b.min(c), b.max(c));
            (format!("m2:{a}:{b}:{c}:{d}"), 0, 4, 1)
        }
        ("m3", [a, b, c, d, e, f, g, h, i]) => {
            operators.insert("mul".into(), 6);
            operators.insert("add".into(), 2);
            operators.insert("sub".into(), 2);
            let normal = [a, b, c, d, e, f, g, h, i];
            let transposed = [a, d, g, b, e, h, c, f, i];
            (format!("m3:{:?}", normal.min(transposed)), 0, 9, 3)
        }
        ("dice", [a, b, s]) => {
            operators.insert("count".into(), 1);
            let (a, b) = (a.min(b), a.max(b));
            (format!("dice:{a}:{b}:{}", s.min(&(a + b + 2 - s))), 0, 3, 1)
        }
        _ => return Err(format!("canonical arity mismatch for {kind}")),
    };
    Ok(Parsed {
        kind: kind.to_owned(),
        normalized_s2,
        variables,
        constants,
        constraints,
        operators,
    })
}

pub fn s3_topology(kind: &str, steps: u64, reuse: bool) -> String {
    format!("{kind}/linear-chain/{steps}/{reuse}")
}

pub fn s4_semantics(parsed: &Parsed, answer_kind: &str) -> String {
    let ops = parsed
        .operators
        .iter()
        .map(|(k, v)| format!("{k}x{v}"))
        .collect::<Vec<_>>()
        .join("+");
    format!(
        "{}/ops[{ops}]/constraints:{}/answers:{answer_kind}",
        parsed.kind, parsed.constraints
    )
}
