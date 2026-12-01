use std::collections::HashSet;

use super::quality_keys::stem_digest;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Split {
    Train,
    Validation,
}

pub struct Problem {
    pub family: &'static str,
    pub level: u8,
    pub tags: &'static [&'static str],
    pub canonical_key: String,
    pub text: String,
    pub replay_seed: u64,
}

pub struct Family {
    pub id: &'static str,
    pub level: u8,
    pub tags: &'static [&'static str],
    pub split: Split,
    pub base_count: usize,
    make: fn(&mut Rng) -> Option<Problem>,
}

impl Family {
    pub fn make(&self, rng: &mut Rng) -> Option<Problem> {
        let replay_seed = rng.0;
        let mut problem = (self.make)(rng)?;
        problem.replay_seed = replay_seed;
        Some(problem)
    }
}

pub fn families() -> Vec<Family> {
    vec![
        Family {
            id: "linear-equation",
            level: 1,
            tags: &["linear-equation"],
            split: Split::Train,
            base_count: 13_500,
            make: linear,
        },
        Family {
            id: "two-variable-system",
            level: 2,
            tags: &["linear-system"],
            split: Split::Train,
            base_count: 13_500,
            make: system,
        },
        Family {
            id: "quadratic-integer-roots",
            level: 2,
            tags: &["quadratic", "factorization"],
            split: Split::Train,
            base_count: 1_500,
            make: quadratic,
        },
        Family {
            id: "arithmetic-series",
            level: 2,
            tags: &["sequence", "arithmetic-series"],
            split: Split::Train,
            base_count: 12_000,
            make: arithmetic,
        },
        Family {
            id: "integer-inequality-count",
            level: 2,
            tags: &["inequality", "integer-count"],
            split: Split::Train,
            base_count: 13_500,
            make: inequality,
        },
        Family {
            id: "gcd-lcm",
            level: 1,
            tags: &["number-theory", "gcd", "lcm"],
            split: Split::Train,
            base_count: 12_000,
            make: gcd_lcm,
        },
        Family {
            id: "modular-inverse",
            level: 2,
            tags: &["modular-arithmetic", "inverse"],
            split: Split::Train,
            base_count: 12_000,
            make: modular,
        },
        Family {
            id: "polynomial-derivative",
            level: 2,
            tags: &["derivative", "polynomial"],
            split: Split::Train,
            base_count: 12_000,
            make: derivative,
        },
        Family {
            id: "definite-integral",
            level: 3,
            tags: &["integral", "polynomial", "exact-fraction"],
            split: Split::Train,
            base_count: 10_500,
            make: integral,
        },
        Family {
            id: "matrix-2x2-determinant",
            level: 1,
            tags: &["linear-algebra", "determinant"],
            split: Split::Train,
            base_count: 9_000,
            make: matrix2,
        },
        Family {
            id: "system-then-expression",
            level: 3,
            tags: &["linear-system", "substitution-evaluation"],
            split: Split::Train,
            base_count: 12_000,
            make: system_expression,
        },
        Family {
            id: "series-then-remainder",
            level: 3,
            tags: &["arithmetic-series", "modular-arithmetic"],
            split: Split::Train,
            base_count: 9_000,
            make: series_remainder,
        },
        Family {
            id: "repair-linear-proposal",
            level: 4,
            tags: &["linear-equation", "error-correction"],
            split: Split::Train,
            base_count: 12_000,
            make: repair_linear,
        },
        Family {
            id: "geometric-series",
            level: 2,
            tags: &["sequence", "geometric-series"],
            split: Split::Validation,
            base_count: 1_050,
            make: geometric,
        },
        Family {
            id: "dice-sum-count",
            level: 2,
            tags: &["probability", "counting"],
            split: Split::Validation,
            base_count: 200,
            make: dice,
        },
        Family {
            id: "matrix-3x3-determinant",
            level: 2,
            tags: &["linear-algebra", "determinant"],
            split: Split::Validation,
            base_count: 9_250,
            make: matrix3,
        },
    ]
}

pub fn collect(
    family: &Family,
    target: usize,
    rng: &mut Rng,
    seen: &mut HashSet<[u8; 32]>,
) -> Result<Vec<Problem>, String> {
    let mut out = Vec::with_capacity(target);
    let mut attempts = 0usize;
    let max_attempts = target.saturating_mul(400).saturating_add(2_000);
    while out.len() < target {
        if attempts >= max_attempts {
            return Err(format!(
                "family {} produced {} of {} unique items after {} attempts",
                family.id,
                out.len(),
                target,
                attempts
            ));
        }
        attempts += 1;
        if let Some(problem) = family.make(rng) {
            if seen.insert(stem_digest(&problem.canonical_key).map_err(|err| err.to_string())?) {
                out.push(problem);
            }
        }
    }
    Ok(out)
}

pub struct Rng(u64);

impl Rng {
    pub fn new(seed: u64) -> Self {
        Self(seed)
    }

    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    fn range(&mut self, low: i64, high: i64) -> i64 {
        debug_assert!(low <= high);
        low + (self.next() % (high - low + 1) as u64) as i64
    }

    fn pick<T: Copy>(&mut self, values: &[T]) -> T {
        values[(self.next() % values.len() as u64) as usize]
    }
}

fn build(
    family: &'static str,
    level: u8,
    tags: &'static [&'static str],
    key: String,
    prompt: String,
    steps: &[String],
    answer: String,
) -> Problem {
    let mut text = String::with_capacity(320);
    text.push_str("Problem: ");
    text.push_str(&prompt);
    text.push_str("\nSolution:");
    for (index, step) in steps.iter().enumerate() {
        text.push_str(&format!("\n{}. {step}", index + 1));
    }
    text.push_str("\nAnswer: ");
    text.push_str(&answer);
    Problem {
        family,
        level,
        tags,
        canonical_key: key,
        text,
        replay_seed: 0,
    }
}

fn unique<T: Copy + PartialEq>(mut values: impl Iterator<Item = T>) -> Option<T> {
    let first = values.next()?;
    values.next().is_none().then_some(first)
}

fn coef_unit(coefficient: i64, unit: &str) -> String {
    if unit.is_empty() {
        return coefficient.to_string();
    }
    match coefficient {
        1 => unit.into(),
        -1 => format!("-{unit}"),
        value => format!("{value}{unit}"),
    }
}

fn poly(terms: &[(i64, &str)]) -> String {
    let mut text = String::new();
    for (coefficient, unit) in terms {
        if *coefficient == 0 {
            continue;
        }
        if text.is_empty() {
            text.push_str(&coef_unit(*coefficient, unit));
        } else if *coefficient > 0 {
            text.push_str(" + ");
            text.push_str(&coef_unit(*coefficient, unit));
        } else {
            text.push_str(" - ");
            text.push_str(&coef_unit(-*coefficient, unit));
        }
    }
    if text.is_empty() { "0".into() } else { text }
}

fn linear2(x: i64, y: i64, constant: i64) -> String {
    let mut parts = Vec::new();
    if x != 0 {
        parts.push(coef_unit(x, "x"));
    }
    if y != 0 {
        parts.push(if parts.is_empty() {
            coef_unit(y, "y")
        } else if y > 0 {
            format!("+ {}", coef_unit(y, "y"))
        } else {
            format!("- {}", coef_unit(-y, "y"))
        });
    }
    if constant != 0 || parts.is_empty() {
        parts.push(if parts.is_empty() {
            constant.to_string()
        } else if constant > 0 {
            format!("+ {constant}")
        } else {
            format!("- {}", -constant)
        });
    }
    parts.join(" ")
}

fn factor(root: i64) -> String {
    if root == 0 {
        "x".into()
    } else if root > 0 {
        format!("(x - {root})")
    } else {
        format!("(x + {})", -root)
    }
}

fn div_floor(numerator: i64, denominator: i64) -> i64 {
    debug_assert!(denominator > 0);
    let quotient = numerator / denominator;
    let remainder = numerator % denominator;
    if remainder != 0 && remainder < 0 {
        quotient - 1
    } else {
        quotient
    }
}

fn div_ceil(numerator: i64, denominator: i64) -> i64 {
    -div_floor(-numerator, denominator)
}

fn gcd(mut a: i64, mut b: i64) -> i64 {
    while b != 0 {
        (a, b) = (b, a % b);
    }
    a
}

fn ext_gcd(a: i64, b: i64) -> (i64, i64, i64) {
    let (mut old_r, mut r) = (a, b);
    let (mut old_s, mut s) = (1i64, 0i64);
    let (mut old_t, mut t) = (0i64, 1i64);
    while r != 0 {
        let quotient = old_r / r;
        (old_r, r) = (r, old_r - quotient * r);
        (old_s, s) = (s, old_s - quotient * s);
        (old_t, t) = (t, old_t - quotient * t);
    }
    (old_r, old_s, old_t)
}

#[derive(Clone, Copy, Eq, PartialEq)]
struct Rat {
    numerator: i128,
    denominator: i128,
}

impl Rat {
    fn new(numerator: i128, denominator: i128) -> Self {
        assert!(denominator != 0);
        let sign = if denominator < 0 { -1 } else { 1 };
        let divisor = gcd128(numerator.abs(), denominator.abs()) * sign;
        Self {
            numerator: numerator / divisor,
            denominator: denominator / divisor,
        }
    }

    fn from_integer(value: i128) -> Self {
        Self {
            numerator: value,
            denominator: 1,
        }
    }

    fn add(self, other: Self) -> Self {
        Self::new(
            self.numerator * other.denominator + other.numerator * self.denominator,
            self.denominator * other.denominator,
        )
    }

    fn sub(self, other: Self) -> Self {
        self.add(Self {
            numerator: -other.numerator,
            denominator: other.denominator,
        })
    }

    fn is_integer(self) -> bool {
        self.denominator == 1
    }
}

impl std::fmt::Display for Rat {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        if self.denominator == 1 {
            write!(formatter, "{}", self.numerator)
        } else {
            write!(formatter, "{}/{}", self.numerator, self.denominator)
        }
    }
}

fn gcd128(mut a: i128, mut b: i128) -> i128 {
    while b != 0 {
        (a, b) = (b, a % b);
    }
    a.max(1)
}

fn determinant3(rows: [[i64; 3]; 3]) -> Rat {
    let mut matrix = [[Rat::from_integer(0); 3]; 3];
    for (row, values) in rows.iter().enumerate() {
        for (column, value) in values.iter().enumerate() {
            matrix[row][column] = Rat::from_integer(*value as i128);
        }
    }
    let mut sign = 1i128;
    for column in 0..3 {
        let Some(pivot) = (column..3).find(|row| matrix[*row][column].numerator != 0) else {
            return Rat::from_integer(0);
        };
        if pivot != column {
            matrix.swap(column, pivot);
            sign = -sign;
        }
        let pivot_value = matrix[column][column];
        let pivot_row = matrix[column];
        let (_, lower_rows) = matrix.split_at_mut(column + 1);
        for row in lower_rows {
            if row[column].numerator == 0 {
                continue;
            }
            let factor = divide(row[column], pivot_value);
            for (entry, pivot_entry) in row[column..].iter_mut().zip(pivot_row[column..].iter()) {
                *entry = entry.sub(multiply(factor, *pivot_entry));
            }
        }
    }
    let mut determinant = Rat::from_integer(sign);
    for (column, row) in matrix.iter().enumerate() {
        determinant = multiply(determinant, row[column]);
    }
    determinant
}

fn multiply(left: Rat, right: Rat) -> Rat {
    Rat::new(
        left.numerator * right.numerator,
        left.denominator * right.denominator,
    )
}

fn divide(left: Rat, right: Rat) -> Rat {
    Rat::new(
        left.numerator * right.denominator,
        left.denominator * right.numerator,
    )
}

fn plus_term(coefficient: i64, unit: &str) -> String {
    if coefficient >= 0 {
        format!(" + {}", coef_unit(coefficient, unit))
    } else {
        format!(" - {}", coef_unit(-coefficient, unit))
    }
}

fn two_terms(first: i64, first_unit: &str, second: i64, second_unit: &str) -> String {
    format!(
        "{}{}",
        coef_unit(first, first_unit),
        plus_term(second, second_unit)
    )
}

fn atom(value: i64) -> String {
    if value < 0 {
        format!("({value})")
    } else {
        value.to_string()
    }
}

fn product(coefficient: i64, value: &str) -> String {
    let value = if value.starts_with('-') {
        format!("({value})")
    } else {
        value.to_string()
    };
    format!("{}·{value}", atom(coefficient))
}

fn offset(term: i64) -> String {
    if term == 0 {
        String::new()
    } else if term > 0 {
        format!(" + {term}")
    } else {
        format!(" - {}", -term)
    }
}

fn linear(rng: &mut Rng) -> Option<Problem> {
    let a = rng.range(2, 24);
    let x = rng.range(-50, 50);
    if x == 0 {
        return None;
    }
    let b = rng.range(-140, 140);
    let c = a * x + b;
    let solved = unique((-100..=100).filter(|value| a * value + b == c))?;
    assert_eq!(solved, x, "linear-equation oracle disagreement");
    let moved = if b == 0 {
        format!("The equation already has no constant term: {a}x = {c}.")
    } else if b > 0 {
        format!(
            "Subtract {b} from both sides: {a}x = {c} - {b} = {}.",
            c - b
        )
    } else {
        format!("Add {} to both sides: {a}x = {c} + {} = {}.", -b, -b, c - b)
    };
    let steps = vec![
        moved,
        format!("Divide both sides by {a}: x = {} / {a} = {x}.", c - b),
        format!("Check: {a}·({x}){} = {c}.", offset(b)),
    ];
    Some(build(
        "linear-equation",
        1,
        &["linear-equation"],
        format!("linear:{a}:{b}:{x}"),
        format!("Solve {a}x{} = {c} over the integers.", offset(b)),
        &steps,
        x.to_string(),
    ))
}

#[derive(Clone, Copy)]
struct SystemParams {
    a: i64,
    b: i64,
    c: i64,
    d: i64,
    x: i64,
    y: i64,
    e: i64,
    f: i64,
}

fn system_params(rng: &mut Rng) -> Option<SystemParams> {
    let (a, b, c, d) = (
        rng.range(-9, 9),
        rng.range(-9, 9),
        rng.range(-9, 9),
        rng.range(-9, 9),
    );
    if a == 0 || b == 0 || c == 0 || d == 0 || a * d == b * c {
        return None;
    }
    let x = rng.range(-9, 9);
    let y = rng.range(-9, 9);
    let e = a * x + b * y;
    let f = c * x + d * y;
    let solved = unique(
        (-20..=20)
            .flat_map(|x| (-20..=20).map(move |y| (x, y)))
            .filter(|(x, y)| a * x + b * y == e && c * x + d * y == f),
    )?;
    assert_eq!(solved, (x, y), "two-variable-system oracle disagreement");
    Some(SystemParams {
        a,
        b,
        c,
        d,
        x,
        y,
        e,
        f,
    })
}

fn system_steps(params: SystemParams) -> Vec<String> {
    let SystemParams {
        a,
        b,
        c,
        d,
        x,
        y,
        e,
        f,
    } = params;
    let det = a * d - b * c;
    vec![
        format!(
            "Multiply the first equation by {d} and the second by {b}, then subtract: ({} - {})x = {} - {}.",
            product(a, &d.to_string()),
            product(b, &c.to_string()),
            product(e, &d.to_string()),
            product(f, &b.to_string())
        ),
        format!(
            "The coefficient is {det}, so {det}x = {} and x = {x}.",
            det * x
        ),
        format!(
            "Substitute x = {x} into the first equation: {} = {e}. Move the constant to the right: {b}y = {}. Dividing by {b} gives y = {y}.",
            linear2(0, b, a * x),
            e - a * x
        ),
        format!(
            "Check the second equation: {} + {} = {f}.",
            product(c, &atom(x)),
            product(d, &atom(y))
        ),
    ]
}

fn system(rng: &mut Rng) -> Option<Problem> {
    let params = system_params(rng)?;
    let SystemParams {
        a,
        b,
        c,
        d,
        x,
        y,
        e,
        f,
    } = params;
    let prompt = format!(
        "Solve the system over the integers:\n{} = {e}\n{} = {f}",
        two_terms(a, "x", b, "y"),
        two_terms(c, "x", d, "y")
    );
    Some(build(
        "two-variable-system",
        2,
        &["linear-system"],
        format!("system:{a}:{b}:{c}:{d}:{x}:{y}"),
        format!("{prompt}\nGive x and y, separated by a comma."),
        &system_steps(params),
        format!("{x}, {y}"),
    ))
}

fn quadratic(rng: &mut Rng) -> Option<Problem> {
    let scale = rng.pick(&[1, 1, 2, 3, 4, 5]);
    let first = rng.range(-100, 100);
    let second = rng.range(-100, 100);
    if first == second {
        return None;
    }
    let (r1, r2) = (first.min(second), first.max(second));
    let a = scale;
    let b = -a * (r1 + r2);
    let c = a * r1 * r2;
    let roots = (-100..=100)
        .filter(|value| a * value * value + b * value + c == 0)
        .collect::<Vec<_>>();
    assert_eq!(
        roots,
        vec![r1, r2],
        "quadratic-integer-roots oracle disagreement"
    );
    let mut steps = Vec::new();
    if a != 1 {
        steps.push(format!(
            "Divide both sides by {a}: {} = 0.",
            poly(&[(1, "x^2"), (-(r1 + r2), "x"), (r1 * r2, "")])
        ));
    }
    steps.push(format!("Look for two roots with sum {} and product {}. The pair {r1}, {r2} gives the factorization {}{} = 0.", r1 + r2, r1 * r2, factor(r1), factor(r2)));
    steps.push(format!("So x = {r1} or x = {r2}."));
    steps.push(format!(
        "Check: the sum of the roots is {} and the product is {}.",
        r1 + r2,
        r1 * r2
    ));
    Some(build(
        "quadratic-integer-roots",
        2,
        &["quadratic", "factorization"],
        format!("quadratic:{a}:{r1}:{r2}"),
        format!(
            "Solve {} = 0 over the integers.",
            poly(&[(a, "x^2"), (b, "x"), (c, "")])
        ),
        &steps,
        format!("{r1}, {r2}"),
    ))
}

fn arithmetic(rng: &mut Rng) -> Option<Problem> {
    let first = rng.range(-100, 100);
    let difference = rng.range(2, 35);
    let terms = rng.range(8, 75);
    let last = first + (terms - 1) * difference;
    let sum = terms * (first + last) / 2;
    let direct = (0..terms)
        .map(|index| first + index * difference)
        .sum::<i64>();
    assert_eq!(direct, sum, "arithmetic-series oracle disagreement");
    let steps = vec![
        format!(
            "The last term is a_{terms} = {} + {}·{difference} = {last}.",
            atom(first),
            terms - 1
        ),
        format!(
            "Use S = n(a_1 + a_n)/2 with a_1 + a_n = {} + {} = {}.",
            atom(first),
            atom(last),
            first + last
        ),
        format!("S = {terms}·({})/2 = {sum}.", first + last),
        format!("Check by direct addition of the {terms} terms: {direct}."),
    ];
    Some(build(
        "arithmetic-series",
        2,
        &["sequence", "arithmetic-series"],
        format!("arith:{first}:{difference}:{terms}"),
        format!(
            "An arithmetic sequence has first term {first} and common difference {difference}. Find the sum of its first {terms} terms."
        ),
        &steps,
        sum.to_string(),
    ))
}

fn geometric(rng: &mut Rng) -> Option<Problem> {
    let first = rng.range(1, 30);
    let ratio = rng.pick(&[-5, -4, -3, -2, 2, 3, 4, 5]);
    let terms = rng.range(4, 14);
    let power = (0..terms).fold(1i64, |value, _| value * ratio);
    let sum = first * (power - 1) / (ratio - 1);
    let direct = (0..terms).fold(0i64, |total, index| {
        total + first * (0..index).fold(1i64, |value, _| value * ratio)
    });
    assert_eq!(direct, sum, "geometric-series oracle disagreement");
    let steps = vec![
        format!("Use S = a_1(r^n - 1)/(r - 1) with a_1 = {first}, r = {ratio}, n = {terms}."),
        format!(
            "{}^{terms} = {power}, so S = {first}·({power} - 1)/({ratio} - 1).",
            atom(ratio)
        ),
        format!("The sum is {sum}; direct accumulation of the {terms} terms gives {direct}."),
    ];
    Some(build(
        "geometric-series",
        2,
        &["sequence", "geometric-series"],
        format!("geom:{first}:{ratio}:{terms}"),
        format!(
            "A geometric sequence has first term {first} and common ratio {ratio}. Find the sum of its first {terms} terms."
        ),
        &steps,
        sum.to_string(),
    ))
}

fn inequality(rng: &mut Rng) -> Option<Problem> {
    let scale = rng.range(2, 9);
    let shift = rng.range(-40, 40);
    let low = rng.range(-100, 99);
    let high = rng.range(low + 1, 100);
    let lower = div_ceil(low - shift, scale);
    let upper = div_floor(high - shift, scale);
    let count = (upper - lower + 1).max(0);
    let direct = (-100..=100)
        .filter(|value| low <= scale * value + shift && scale * value + shift <= high)
        .count() as i64;
    assert_eq!(
        direct, count,
        "integer-inequality-count oracle disagreement"
    );
    let moved = if shift == 0 {
        format!("The constant is zero, so {low} ≤ {scale}x ≤ {high}.")
    } else if shift > 0 {
        format!(
            "Subtract {shift} from all parts: {} ≤ {scale}x ≤ {}.",
            low - shift,
            high - shift
        )
    } else {
        format!(
            "Add {} to all parts: {} ≤ {scale}x ≤ {}.",
            -shift,
            low - shift,
            high - shift
        )
    };
    let interval = if count == 0 {
        format!(
            "Divide by {scale}. The lower bound rounds up to {lower} and the upper bound rounds down to {upper}. Since {lower} > {upper}, no integer satisfies the bounds."
        )
    } else {
        let noun = if count == 1 { "integer" } else { "integers" };
        format!(
            "Divide by {scale} and round inward: {lower} ≤ x ≤ {upper}, which contains {count} {noun}."
        )
    };
    let steps = vec![moved, interval];
    Some(build(
        "integer-inequality-count",
        2,
        &["inequality", "integer-count"],
        format!("ineq:{scale}:{shift}:{low}:{high}"),
        format!(
            "How many integers x satisfy {} ≤ {scale}x{} ≤ {high}?",
            low,
            offset(shift)
        ),
        &steps,
        count.to_string(),
    ))
}

fn gcd_lcm(rng: &mut Rng) -> Option<Problem> {
    let left = rng.range(2, 1000);
    let right = rng.range(2, 1000);
    if left == right {
        return None;
    }
    let (left, right) = (left.min(right), left.max(right));
    let divisor = gcd(left, right);
    let multiple = left / divisor * right;
    let mut steps = Vec::new();
    let (mut a, mut b) = (left.max(right), left.min(right));
    while b != 0 {
        let (quotient, remainder) = (a / b, a % b);
        steps.push(format!("{a} = {quotient}·{b} + {remainder}."));
        (a, b) = (b, remainder);
    }
    steps.push(format!(
        "The divisor in the final division is {divisor}, so gcd = {divisor}."
    ));
    steps.push(format!("lcm = {left}·{right}/{divisor} = {multiple}."));
    steps.push(format!(
        "Check: {divisor}·{multiple} = {left}·{right} = {}.",
        left * right
    ));
    Some(build(
        "gcd-lcm",
        1,
        &["number-theory", "gcd", "lcm"],
        format!("gcd:{left}:{right}"),
        format!(
            "Find the greatest common divisor and the least common multiple of {left} and {right}. Give them separated by a comma."
        ),
        &steps,
        format!("{divisor}, {multiple}"),
    ))
}

fn modular(rng: &mut Rng) -> Option<Problem> {
    const PRIMES: [i64; 44] = [
        7, 11, 13, 17, 19, 23, 29, 31, 37, 41, 43, 47, 53, 59, 61, 67, 71, 73, 79, 83, 89, 97, 101,
        103, 107, 109, 113, 127, 131, 137, 139, 149, 151, 157, 163, 167, 173, 179, 181, 191, 193,
        197, 199, 211,
    ];
    let modulus = rng.pick(&PRIMES);
    let coefficient = rng.range(2, modulus - 1);
    let x = rng.range(1, modulus - 1);
    let residue = (coefficient * x) % modulus;
    let direct = unique((0..modulus).filter(|value| (coefficient * value) % modulus == residue))?;
    assert_eq!(direct, x, "modular-inverse oracle disagreement");
    let (divisor, bezout, other) = ext_gcd(coefficient, modulus);
    assert_eq!(divisor, 1, "modular-inverse extended gcd");
    let inverse = bezout.rem_euclid(modulus);
    let multiple = (coefficient * inverse - 1) / modulus;
    let mut steps = Vec::new();
    let (mut dividend, mut divisor) = (modulus, coefficient);
    while divisor != 0 {
        let remainder = dividend % divisor;
        steps.push(format!(
            "Euclidean division: {dividend} = {}·{divisor} + {remainder}.",
            dividend / divisor
        ));
        (dividend, divisor) = (divisor, remainder);
    }
    steps.push(format!(
        "Back-substitution gives {} + {} = 1, so {} ≡ {inverse} (mod {modulus}).",
        product(coefficient, &atom(bezout)),
        product(modulus, &atom(other)),
        atom(bezout)
    ));
    steps.extend([
        format!(
            "The inverse of {coefficient} modulo {modulus} is {inverse}, because {coefficient}·{inverse} = 1 + {multiple}·{modulus}."
        ),
        format!(
            "Multiply {coefficient}x ≡ {residue} by {inverse}: x ≡ {residue}·{inverse} ≡ {x} (mod {modulus})."
        ),
        format!(
            "The representative in 0 ≤ x < {modulus} is {x}; check {coefficient}·{x} = {} and {} mod {modulus} = {residue}.",
            coefficient * x,
            coefficient * x
        ),
    ]);
    Some(build(
        "modular-inverse",
        2,
        &["modular-arithmetic", "inverse"],
        format!("mod:{modulus}:{coefficient}:{x}"),
        format!(
            "Solve {coefficient}x ≡ {residue} (mod {modulus}) for the unique integer 0 ≤ x < {modulus}."
        ),
        &steps,
        x.to_string(),
    ))
}

fn derivative(rng: &mut Rng) -> Option<Problem> {
    let cubic = rng.range(1, 8);
    let square = rng.range(-9, 9);
    let linear = rng.range(-15, 15);
    let constant = rng.range(-15, 15);
    let point = rng.range(-8, 8);
    let value = 3 * cubic * point * point + 2 * square * point + linear;
    let derivative = poly(&[(3 * cubic, "x^2"), (2 * square, "x"), (linear, "")]);
    Some(build(
        "polynomial-derivative",
        2,
        &["derivative", "polynomial"],
        format!("deriv:{cubic}:{square}:{linear}:{constant}:{point}"),
        format!(
            "Let f(x) = {}. Find f'({point}).",
            poly(&[
                (cubic, "x^3"),
                (square, "x^2"),
                (linear, "x"),
                (constant, "")
            ])
        ),
        &[
            format!("Differentiate term by term: f'(x) = {derivative}."),
            format!(
                "Substitute x = {point}: f'({point}) = {} + {} + {} = {value}.",
                product(3 * cubic, &format!("{}^2", atom(point))),
                product(2 * square, &atom(point)),
                atom(linear)
            ),
        ],
        value.to_string(),
    ))
}

fn integral(rng: &mut Rng) -> Option<Problem> {
    let square = rng.range(1, 6);
    let linear = rng.range(-16, 16);
    let constant = rng.range(-16, 16);
    let low = rng.range(-7, 6);
    let high = rng.range(low + 1, 7);
    let antiderivative = |point: i64| {
        Rat::new(square as i128 * (point as i128).pow(3), 3)
            .add(Rat::new(linear as i128 * (point as i128).pow(2), 2))
            .add(Rat::from_integer(constant as i128 * point as i128))
    };
    let upper = antiderivative(high);
    let lower = antiderivative(low);
    let exact = upper.sub(lower);
    let direct = Rat::new(
        square as i128 * ((high as i128).pow(3) - (low as i128).pow(3)),
        3,
    )
    .add(Rat::new(
        linear as i128 * ((high as i128).pow(2) - (low as i128).pow(2)),
        2,
    ))
    .add(Rat::from_integer(constant as i128 * (high - low) as i128));
    assert!(exact == direct, "definite-integral oracle disagreement");
    let mut antiderivative_text = format!("{square}x^3/3");
    if linear != 0 {
        antiderivative_text.push_str(&format!(
            "{}x^2/2",
            if linear > 0 {
                format!(" + {linear}")
            } else {
                format!(" - {}", -linear)
            }
        ));
    }
    if constant != 0 {
        antiderivative_text.push_str(&format!(
            "{}x",
            if constant > 0 {
                format!(" + {constant}")
            } else {
                format!(" - {}", -constant)
            }
        ));
    }
    let steps = vec![
        format!("An antiderivative is F(x) = {antiderivative_text}."),
        format!("F({high}) = {upper}, F({low}) = {lower}."),
        format!("The definite integral is F({high}) - F({low}) = {exact}."),
    ];
    Some(build(
        "definite-integral",
        if exact.is_integer() { 2 } else { 3 },
        &["integral", "polynomial", "exact-fraction"],
        format!("int:{square}:{linear}:{constant}:{low}:{high}"),
        format!(
            "Evaluate the definite integral ∫ from {low} to {high} of ({}) dx. Give an exact integer or fraction.",
            poly(&[(square, "x^2"), (linear, "x"), (constant, "")])
        ),
        &steps,
        exact.to_string(),
    ))
}

fn matrix2(rng: &mut Rng) -> Option<Problem> {
    let a = rng.range(-15, 15);
    let b = rng.range(-15, 15);
    let c = rng.range(-15, 15);
    let d = rng.range(-15, 15);
    let determinant = a * d - b * c;
    let oracle = determinant3([[a, b, 0], [c, d, 0], [0, 0, 1]]);
    assert!(
        oracle == Rat::from_integer(determinant as i128),
        "matrix-2x2-determinant oracle disagreement"
    );
    let steps = vec![
        "For a 2×2 matrix the determinant is ad - bc.".to_string(),
        format!(
            "det = ({a})·({d}) - ({b})·({c}) = {} - {} = {determinant}.",
            atom(a * d),
            atom(b * c)
        ),
    ];
    Some(build(
        "matrix-2x2-determinant",
        1,
        &["linear-algebra", "determinant"],
        format!("m2:{a}:{b}:{c}:{d}"),
        format!("Find the determinant of the matrix [[{a}, {b}], [{c}, {d}]]."),
        &steps,
        determinant.to_string(),
    ))
}

fn matrix3(rng: &mut Rng) -> Option<Problem> {
    let mut entries = [[0i64; 3]; 3];
    for row in &mut entries {
        for value in row {
            *value = rng.range(-5, 5);
        }
    }
    if (0..3).any(|i| {
        entries[i].iter().filter(|&&n| n != 0).count() < 2
            || entries.iter().filter(|row| row[i] != 0).count() < 2
    }) {
        return None;
    }
    let [[a, b, c], [d, e, f], [g, h, i]] = entries;
    let determinant = a * (e * i - f * h) - b * (d * i - f * g) + c * (d * h - e * g);
    let oracle = determinant3(entries);
    assert!(
        oracle == Rat::from_integer(determinant as i128),
        "matrix-3x3-determinant oracle disagreement"
    );
    let minor1 = format!(
        "{} - {}",
        product(e, &i.to_string()),
        product(f, &h.to_string())
    );
    let minor2 = format!(
        "{} - {}",
        product(d, &i.to_string()),
        product(f, &g.to_string())
    );
    let minor3 = format!(
        "{} - {}",
        product(d, &h.to_string()),
        product(e, &g.to_string())
    );
    let mut expansion = format!("det = {}·({minor1})", atom(a));
    let second_term = if b >= 0 {
        format!(" - {}·({minor2})", atom(b))
    } else {
        format!(" + {}·({minor2})", atom(-b))
    };
    expansion.push_str(&second_term);
    let third_term = if c >= 0 {
        format!(" + {}·({minor3})", atom(c))
    } else {
        format!(" - {}·({minor3})", atom(-c))
    };
    expansion.push_str(&third_term);
    let steps = vec![
        "Expand along the first row.".to_string(),
        format!("{expansion}."),
        format!("det = {determinant}."),
    ];
    Some(build(
        "matrix-3x3-determinant",
        2,
        &["linear-algebra", "determinant"],
        format!("m3:{a}:{b}:{c}:{d}:{e}:{f}:{g}:{h}:{i}"),
        format!(
            "Find the determinant of the matrix [[{a}, {b}, {c}], [{d}, {e}, {f}], [{g}, {h}, {i}]]."
        ),
        &steps,
        determinant.to_string(),
    ))
}

fn system_expression(rng: &mut Rng) -> Option<Problem> {
    let params = system_params(rng)?;
    let SystemParams {
        a,
        b,
        c,
        d,
        x,
        y,
        e,
        f,
    } = params;
    let alpha = rng.range(-9, 9);
    let beta = rng.range(-9, 9);
    if alpha == 0 || beta == 0 || alpha * b == beta * a || alpha * d == beta * c {
        return None;
    }
    let gamma = rng.range(-9, 9);
    let value = alpha * x + beta * y + gamma;
    let expression = linear2(alpha, beta, gamma);
    let mut steps = system_steps(params);
    steps.push(format!(
        "Substitute x = {x} and y = {y} into {expression}: {} + {} + {} = {value}.",
        product(alpha, &atom(x)),
        product(beta, &atom(y)),
        atom(gamma)
    ));
    Some(build(
        "system-then-expression",
        3,
        &["linear-system", "substitution-evaluation"],
        format!("systemexpr:{a}:{b}:{c}:{d}:{x}:{y}:{alpha}:{beta}:{gamma}"),
        format!(
            "Solve the system over the integers:\n{} = {e}\n{} = {f}\nThen compute {expression}.",
            two_terms(a, "x", b, "y"),
            two_terms(c, "x", d, "y")
        ),
        &steps,
        value.to_string(),
    ))
}

fn series_remainder(rng: &mut Rng) -> Option<Problem> {
    let first = rng.range(-100, 100);
    let difference = rng.range(2, 35);
    let terms = rng.range(8, 75);
    let modulus = rng.range(5, 97);
    if terms % modulus == 0 && (terms * (terms - 1) / 2) % modulus == 0 {
        return None;
    }
    let last = first + (terms - 1) * difference;
    let sum = terms * (first + last) / 2;
    let remainder = ((sum % modulus) + modulus) % modulus;
    let quotient = (sum - remainder) / modulus;
    let direct = (0..terms)
        .map(|index| first + index * difference)
        .sum::<i64>();
    let direct_remainder = ((direct % modulus) + modulus) % modulus;
    assert_eq!(
        direct_remainder, remainder,
        "series-then-remainder oracle disagreement"
    );
    let steps = vec![
        format!(
            "The last term is a_{terms} = {} + {}·{difference} = {last}.",
            atom(first),
            terms - 1
        ),
        format!(
            "Then a_1 + a_n = {} + {} = {}.",
            atom(first),
            atom(last),
            first + last
        ),
        format!("S = {terms}·({})/2 = {sum}.", first + last),
        format!(
            "Use the nonnegative remainder: {sum} = {} + {remainder}, with 0 ≤ {remainder} < {modulus}.",
            product(quotient, &modulus.to_string())
        ),
    ];
    Some(build(
        "series-then-remainder",
        3,
        &["arithmetic-series", "modular-arithmetic"],
        format!("seriesmod:{first}:{difference}:{terms}:{modulus}"),
        format!(
            "An arithmetic sequence has first term {first} and common difference {difference}. Take the sum of its first {terms} terms and divide that sum by {modulus}. Give the nonnegative remainder."
        ),
        &steps,
        remainder.to_string(),
    ))
}

fn repair_linear(rng: &mut Rng) -> Option<Problem> {
    let a = rng.range(2, 24);
    let x = rng.range(-50, 50);
    if x == 0 {
        return None;
    }
    let b = rng.range(-140, 140);
    let c = a * x + b;
    let delta = if rng.pick(&[false, true]) {
        0
    } else {
        rng.pick(&[-3, -2, -1, 1, 2, 3])
    };
    let proposed = x + delta;
    let check = a * proposed + b;
    let correct = check == c;
    let solved = unique((-100..=100).filter(|value| a * value + b == c))?;
    assert_eq!(solved, x, "repair-linear-proposal oracle disagreement");
    let steps = vec![
        format!(
            "Substitute x = {proposed} into the left side: {}{} = {check}.",
            product(a, &atom(proposed)),
            offset(b)
        ),
        if correct {
            format!("The left side equals {c}, so the proposal is correct.")
        } else {
            format!("The left side is {check}, not {c}, so the proposal is incorrect.")
        },
        format!(
            "Isolate the variable: {a}x = {c} - {} = {}. Divide by {a} to get x = {x}.",
            atom(b),
            c - b
        ),
    ];
    Some(build(
        "repair-linear-proposal",
        4,
        &["linear-equation", "error-correction"],
        format!("repair:{a}:{b}:{x}:{proposed}"),
        format!(
            "A student solved {a}x{} = {c} and proposed x = {proposed}. Is the proposal correct? Answer yes or no, followed by the correct integer solution.",
            offset(b)
        ),
        &steps,
        format!("{}, {x}", if correct { "yes" } else { "no" }),
    ))
}

fn dice(rng: &mut Rng) -> Option<Problem> {
    const SIDES: [i64; 6] = [4, 6, 8, 10, 12, 20];
    let first = rng.pick(&SIDES);
    let second = rng.pick(&SIDES);
    let sum = rng.range(2, first + second);
    let lower = (sum - second).max(1);
    let upper = first.min(sum - 1);
    let count = (upper - lower + 1).max(0);
    let direct = (1..=first)
        .filter(|face| (1..=second).contains(&(sum - face)))
        .count() as i64;
    assert_eq!(direct, count, "dice-sum-count oracle disagreement");
    let steps = vec![
        format!(
            "If the first die shows i, the second must show {sum} - i, which must lie between 1 and {second}."
        ),
        format!(
            "The bounds 1 ≤ i ≤ {first} and 1 ≤ {sum} - i ≤ {second} give {lower} ≤ i ≤ {upper}."
        ),
        format!(
            "That interval contains {count} values of i, so there are {count} ordered outcomes."
        ),
    ];
    Some(build(
        "dice-sum-count",
        2,
        &["probability", "counting"],
        format!("dice:{first}:{second}:{sum}"),
        format!(
            "Two fair dice with {first} and {second} sides are rolled. How many ordered outcomes have sum {sum}?"
        ),
        &steps,
        count.to_string(),
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_family_is_deterministic_and_oracle_consistent() {
        for family in families() {
            let mut first = Rng::new(7);
            let mut second = Rng::new(7);
            let left = collect(&family, 4, &mut first, &mut HashSet::new()).unwrap();
            let right = collect(&family, 4, &mut second, &mut HashSet::new()).unwrap();
            let left_text = left.iter().map(|p| p.text.clone()).collect::<Vec<_>>();
            let right_text = right.iter().map(|p| p.text.clone()).collect::<Vec<_>>();
            assert_eq!(left_text, right_text, "{} is not deterministic", family.id);
            for problem in &left {
                assert_eq!(problem.family, family.id);
                assert!(problem.text.starts_with("Problem: "));
                assert_eq!(problem.text.matches("\nAnswer: ").count(), 1);
                assert!(problem.text.contains("\nSolution:"));
                assert!(!problem.tags.is_empty());
            }
        }
    }

    #[test]
    fn composition_and_repair_families_declare_two_knowledge_tags() {
        for family in families() {
            if family.level >= 3 {
                assert!(family.tags.len() >= 2, "{} lacks a second tag", family.id);
            }
        }
    }
}
