use std::collections::BTreeMap;
use std::fmt;

const MAX_EXPR_BYTES: usize = 4_096;
const MAX_TOKENS: usize = 512;
const MAX_TERMS: usize = 256;
const MAX_EXPONENT: u32 = 12;
const MAX_DECIMAL_PLACES: usize = 18;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MathErrorKind {
    Invalid,
    Truncated,
    Unsupported,
    Limit,
}

#[derive(Clone, Debug)]
pub struct MathError {
    pub kind: MathErrorKind,
    pub message: String,
}

impl MathError {
    fn invalid(message: impl Into<String>) -> Self {
        Self {
            kind: MathErrorKind::Invalid,
            message: message.into(),
        }
    }

    fn truncated(message: impl Into<String>) -> Self {
        Self {
            kind: MathErrorKind::Truncated,
            message: message.into(),
        }
    }

    fn unsupported(message: impl Into<String>) -> Self {
        Self {
            kind: MathErrorKind::Unsupported,
            message: message.into(),
        }
    }

    fn limit(message: impl Into<String>) -> Self {
        Self {
            kind: MathErrorKind::Limit,
            message: message.into(),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Rational {
    numerator: i128,
    denominator: i128,
}

impl Rational {
    pub const ZERO: Self = Self {
        numerator: 0,
        denominator: 1,
    };
    pub const ONE: Self = Self {
        numerator: 1,
        denominator: 1,
    };

    pub fn new(numerator: i128, denominator: i128) -> Result<Self, MathError> {
        if denominator == 0 {
            return Err(MathError::invalid("division by zero"));
        }
        if numerator == 0 {
            return Ok(Self::ZERO);
        }
        let (numerator, denominator) = if denominator < 0 {
            (
                numerator
                    .checked_neg()
                    .ok_or_else(|| MathError::limit("rational overflow"))?,
                denominator
                    .checked_neg()
                    .ok_or_else(|| MathError::limit("rational overflow"))?,
            )
        } else {
            (numerator, denominator)
        };
        let divisor = gcd(numerator.unsigned_abs(), denominator as u128) as i128;
        Ok(Self {
            numerator: numerator / divisor,
            denominator: denominator / divisor,
        })
    }

    pub fn parse_decimal(source: &str) -> Result<Self, MathError> {
        if source.len() > 64 {
            return Err(MathError::limit("numeric literal length limit exceeded"));
        }
        let (negative, unsigned) = match source.strip_prefix('-') {
            Some(rest) => (true, rest),
            None => (false, source.strip_prefix('+').unwrap_or(source)),
        };
        if unsigned.is_empty() {
            return Err(MathError::truncated("expected digits in numeric literal"));
        }
        let mut parts = unsigned.split('.');
        let whole = parts.next().unwrap_or_default();
        let fractional = parts.next();
        if parts.next().is_some() {
            return Err(MathError::invalid(
                "numeric literal has multiple decimal points",
            ));
        }
        if whole.is_empty() && fractional.is_none_or(str::is_empty) {
            return Err(MathError::invalid("numeric literal requires digits"));
        }
        let fractional = fractional.unwrap_or("");
        if fractional.len() > MAX_DECIMAL_PLACES {
            return Err(MathError::limit("decimal precision limit exceeded"));
        }
        if !whole.bytes().all(|byte| byte.is_ascii_digit())
            || !fractional.bytes().all(|byte| byte.is_ascii_digit())
        {
            return Err(MathError::invalid("invalid decimal numeric literal"));
        }
        let digits = format!(
            "{}{}",
            if whole.is_empty() { "0" } else { whole },
            fractional
        );
        let mut numerator = parse_i128_digits(&digits)?;
        if negative {
            numerator = numerator
                .checked_neg()
                .ok_or_else(|| MathError::limit("rational overflow"))?;
        }
        let denominator = 10i128
            .checked_pow(fractional.len() as u32)
            .ok_or_else(|| MathError::limit("decimal denominator overflow"))?;
        Self::new(numerator, denominator)
    }

    pub fn add(self, other: Self) -> Result<Self, MathError> {
        let common = gcd(self.denominator as u128, other.denominator as u128) as i128;
        let left_scale = other.denominator / common;
        let right_scale = self.denominator / common;
        let left = self
            .numerator
            .checked_mul(left_scale)
            .ok_or_else(|| MathError::limit("rational addition overflow"))?;
        let right = other
            .numerator
            .checked_mul(right_scale)
            .ok_or_else(|| MathError::limit("rational addition overflow"))?;
        let numerator = left
            .checked_add(right)
            .ok_or_else(|| MathError::limit("rational addition overflow"))?;
        let denominator = self
            .denominator
            .checked_mul(left_scale)
            .ok_or_else(|| MathError::limit("rational addition overflow"))?;
        Self::new(numerator, denominator)
    }

    pub fn sub(self, other: Self) -> Result<Self, MathError> {
        self.add(other.neg()?)
    }

    pub fn mul(self, other: Self) -> Result<Self, MathError> {
        let left_cancel = gcd(self.numerator.unsigned_abs(), other.denominator as u128) as i128;
        let right_cancel = gcd(other.numerator.unsigned_abs(), self.denominator as u128) as i128;
        let numerator = (self.numerator / left_cancel)
            .checked_mul(other.numerator / right_cancel)
            .ok_or_else(|| MathError::limit("rational multiplication overflow"))?;
        let denominator = (self.denominator / right_cancel)
            .checked_mul(other.denominator / left_cancel)
            .ok_or_else(|| MathError::limit("rational multiplication overflow"))?;
        Self::new(numerator, denominator)
    }

    pub fn div(self, other: Self) -> Result<Self, MathError> {
        if other.numerator == 0 {
            return Err(MathError::invalid("division by zero"));
        }
        self.mul(Self::new(other.denominator, other.numerator)?)
    }

    pub fn neg(self) -> Result<Self, MathError> {
        Ok(Self {
            numerator: self
                .numerator
                .checked_neg()
                .ok_or_else(|| MathError::limit("rational negation overflow"))?,
            denominator: self.denominator,
        })
    }

    pub fn is_zero(self) -> bool {
        self.numerator == 0
    }

    pub fn is_negative(self) -> bool {
        self.numerator < 0
    }

    pub fn square_root(self) -> Option<Self> {
        if self.numerator < 0 {
            return None;
        }
        let numerator = integer_sqrt(self.numerator as u128)? as i128;
        let denominator = integer_sqrt(self.denominator as u128)? as i128;
        Self::new(numerator, denominator).ok()
    }
}

impl fmt::Display for Rational {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        if self.denominator == 1 {
            write!(formatter, "{}", self.numerator)
        } else {
            write!(formatter, "{}/{}", self.numerator, self.denominator)
        }
    }
}

fn parse_i128_digits(digits: &str) -> Result<i128, MathError> {
    if digits.is_empty() {
        return Err(MathError::invalid("expected digits"));
    }
    digits.bytes().try_fold(0i128, |value, byte| {
        value
            .checked_mul(10)
            .and_then(|value| value.checked_add((byte - b'0') as i128))
            .ok_or_else(|| MathError::limit("integer literal overflow"))
    })
}

fn gcd(mut left: u128, mut right: u128) -> u128 {
    while right != 0 {
        let remainder = left % right;
        left = right;
        right = remainder;
    }
    left.max(1)
}

fn integer_sqrt(value: u128) -> Option<u128> {
    if value < 2 {
        return Some(value);
    }
    let mut low = 1u128;
    let mut high = value.min(u64::MAX as u128 + 1);
    while low <= high {
        let middle = low + (high - low) / 2;
        if middle <= value / middle {
            if middle * middle == value {
                return Some(middle);
            }
            low = middle + 1;
        } else {
            high = middle - 1;
        }
    }
    None
}

#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
struct Monomial(Vec<(String, u8)>);

impl Monomial {
    fn constant() -> Self {
        Self(Vec::new())
    }

    fn variable(name: String) -> Self {
        Self(vec![(name, 1)])
    }

    fn multiply(&self, other: &Self) -> Result<Self, MathError> {
        let mut powers: BTreeMap<String, u8> = self.0.iter().cloned().collect();
        for (name, exponent) in &other.0 {
            let current = powers.entry(name.clone()).or_default();
            *current = current
                .checked_add(*exponent)
                .ok_or_else(|| MathError::limit("polynomial degree overflow"))?;
            if *current as u32 > MAX_EXPONENT {
                return Err(MathError::limit("polynomial degree limit exceeded"));
            }
        }
        Ok(Self(
            powers
                .into_iter()
                .filter(|(_, exponent)| *exponent != 0)
                .collect(),
        ))
    }

    fn total_degree(&self) -> u32 {
        self.0.iter().map(|(_, exponent)| *exponent as u32).sum()
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Polynomial(BTreeMap<Monomial, Rational>);

impl Polynomial {
    fn constant(value: Rational) -> Self {
        let mut terms = BTreeMap::new();
        if !value.is_zero() {
            terms.insert(Monomial::constant(), value);
        }
        Self(terms)
    }

    fn variable(name: String) -> Self {
        Self(BTreeMap::from([(Monomial::variable(name), Rational::ONE)]))
    }

    pub fn parse(source: &str) -> Result<Self, MathError> {
        if source.len() > MAX_EXPR_BYTES {
            return Err(MathError::limit("expression byte limit exceeded"));
        }
        let mut parser = ExpressionParser {
            source,
            offset: 0,
            tokens: 0,
        };
        let value = parser.sum()?;
        parser.whitespace();
        if parser.offset != source.len() {
            return Err(MathError::invalid("unexpected trailing expression input"));
        }
        Ok(value)
    }

    fn add(&self, other: &Self) -> Result<Self, MathError> {
        let mut terms = self.0.clone();
        for (monomial, coefficient) in &other.0 {
            let next = terms
                .get(monomial)
                .copied()
                .unwrap_or(Rational::ZERO)
                .add(*coefficient)?;
            if next.is_zero() {
                terms.remove(monomial);
            } else {
                terms.insert(monomial.clone(), next);
            }
        }
        if terms.len() > MAX_TERMS {
            return Err(MathError::limit("polynomial term limit exceeded"));
        }
        Ok(Self(terms))
    }

    fn neg(&self) -> Result<Self, MathError> {
        self.scale(Rational::new(-1, 1)?)
    }

    fn sub(&self, other: &Self) -> Result<Self, MathError> {
        self.add(&other.neg()?)
    }

    fn scale(&self, factor: Rational) -> Result<Self, MathError> {
        let mut terms = BTreeMap::new();
        for (monomial, coefficient) in &self.0 {
            let value = coefficient.mul(factor)?;
            if !value.is_zero() {
                terms.insert(monomial.clone(), value);
            }
        }
        Ok(Self(terms))
    }

    fn multiply(&self, other: &Self) -> Result<Self, MathError> {
        let mut result = Self::constant(Rational::ZERO);
        for (left_monomial, left_coefficient) in &self.0 {
            for (right_monomial, right_coefficient) in &other.0 {
                let monomial = left_monomial.multiply(right_monomial)?;
                let coefficient = left_coefficient.mul(*right_coefficient)?;
                let next = result
                    .0
                    .get(&monomial)
                    .copied()
                    .unwrap_or(Rational::ZERO)
                    .add(coefficient)?;
                if next.is_zero() {
                    result.0.remove(&monomial);
                } else {
                    result.0.insert(monomial, next);
                }
                if result.0.len() > MAX_TERMS {
                    return Err(MathError::limit("polynomial term limit exceeded"));
                }
            }
        }
        Ok(result)
    }

    fn divide_by_constant(&self, divisor: Rational) -> Result<Self, MathError> {
        if divisor.is_zero() {
            return Err(MathError::invalid("division by zero"));
        }
        let mut terms = BTreeMap::new();
        for (monomial, coefficient) in &self.0 {
            terms.insert(monomial.clone(), coefficient.div(divisor)?);
        }
        Ok(Self(terms))
    }

    fn power(&self, exponent: u32) -> Result<Self, MathError> {
        if exponent > MAX_EXPONENT {
            return Err(MathError::limit("polynomial exponent limit exceeded"));
        }
        let mut result = Self::constant(Rational::ONE);
        for _ in 0..exponent {
            result = result.multiply(self)?;
        }
        Ok(result)
    }

    fn constant_value(&self) -> Option<Rational> {
        match self.0.len() {
            0 => Some(Rational::ZERO),
            1 => self.0.get(&Monomial::constant()).copied(),
            _ => None,
        }
    }

    fn degree(&self) -> u32 {
        self.0.keys().map(Monomial::total_degree).max().unwrap_or(0)
    }

    fn is_zero(&self) -> bool {
        self.0.is_empty()
    }

    fn proportional_to(&self, other: &Self) -> Result<bool, MathError> {
        if self.is_zero() || other.is_zero() {
            return Ok(self.is_zero() && other.is_zero());
        }
        let Some((pivot, left_coefficient)) = self.0.iter().next() else {
            return Ok(false);
        };
        let right_coefficient = other.0.get(pivot).copied().unwrap_or(Rational::ZERO);
        if right_coefficient.is_zero() {
            return Ok(false);
        }
        let factor = left_coefficient.div(right_coefficient)?;
        for monomial in self.0.keys().chain(other.0.keys()) {
            let left = self.0.get(monomial).copied().unwrap_or(Rational::ZERO);
            let right = other
                .0
                .get(monomial)
                .copied()
                .unwrap_or(Rational::ZERO)
                .mul(factor)?;
            if left != right {
                return Ok(false);
            }
        }
        Ok(true)
    }

    fn coefficient(&self, variable: &str, exponent: u8) -> Rational {
        let monomial = if exponent == 0 {
            Monomial::constant()
        } else {
            Monomial(vec![(variable.to_owned(), exponent)])
        };
        self.0.get(&monomial).copied().unwrap_or(Rational::ZERO)
    }

    fn is_univariate(&self, variable: &str) -> bool {
        self.0
            .keys()
            .all(|monomial| monomial.0.iter().all(|(name, _)| name == variable))
    }

    fn variable_names(&self) -> Vec<String> {
        self.0
            .keys()
            .flat_map(|monomial| monomial.0.iter().map(|(name, _)| name.clone()))
            .collect::<std::collections::BTreeSet<_>>()
            .into_iter()
            .collect()
    }

    fn is_affine(&self) -> bool {
        self.degree() <= 1
    }
}

struct ExpressionParser<'a> {
    source: &'a str,
    offset: usize,
    tokens: usize,
}

impl ExpressionParser<'_> {
    fn sum(&mut self) -> Result<Polynomial, MathError> {
        let mut value = self.product()?;
        loop {
            self.whitespace();
            match self.peek() {
                Some(b'+') => {
                    self.offset += 1;
                    value = value.add(&self.product()?)?;
                }
                Some(b'-') => {
                    self.offset += 1;
                    value = value.sub(&self.product()?)?;
                }
                _ => return Ok(value),
            }
        }
    }

    fn product(&mut self) -> Result<Polynomial, MathError> {
        let mut value = self.power()?;
        loop {
            self.whitespace();
            match self.peek() {
                Some(b'*') => {
                    self.offset += 1;
                    value = value.multiply(&self.power()?)?;
                }
                Some(b'/') => {
                    self.offset += 1;
                    let divisor = self.power()?;
                    let Some(constant) = divisor.constant_value() else {
                        return Err(MathError::unsupported(
                            "division by a non-constant polynomial is unsupported",
                        ));
                    };
                    value = value.divide_by_constant(constant)?;
                }
                Some(b'(') | Some(b'a'..=b'z' | b'A'..=b'Z' | b'_') => {
                    value = value.multiply(&self.power()?)?;
                }
                _ => return Ok(value),
            }
        }
    }

    fn power(&mut self) -> Result<Polynomial, MathError> {
        let base = self.unary()?;
        self.whitespace();
        if self.peek() != Some(b'^') {
            return Ok(base);
        }
        self.offset += 1;
        self.whitespace();
        let start = self.offset;
        while matches!(self.peek(), Some(b'0'..=b'9')) {
            self.offset += 1;
        }
        if start == self.offset {
            return if self.peek().is_none() {
                Err(MathError::truncated("missing polynomial exponent"))
            } else if self.peek() == Some(b'-') {
                Err(MathError::unsupported("negative powers are unsupported"))
            } else {
                Err(MathError::invalid(
                    "polynomial exponent must be a nonnegative integer",
                ))
            };
        }
        let exponent = self.source[start..self.offset]
            .parse::<u32>()
            .map_err(|_| MathError::limit("polynomial exponent is too large"))?;
        base.power(exponent)
    }

    fn unary(&mut self) -> Result<Polynomial, MathError> {
        self.whitespace();
        match self.peek() {
            Some(b'+') => {
                self.offset += 1;
                self.unary()
            }
            Some(b'-') => {
                self.offset += 1;
                self.unary()?.neg()
            }
            _ => self.primary(),
        }
    }

    fn primary(&mut self) -> Result<Polynomial, MathError> {
        self.whitespace();
        self.tokens += 1;
        if self.tokens > MAX_TOKENS {
            return Err(MathError::limit("expression token limit exceeded"));
        }
        match self.peek() {
            Some(b'(') => {
                self.offset += 1;
                let value = self.sum()?;
                self.whitespace();
                if self.peek() != Some(b')') {
                    return if self.peek().is_none() {
                        Err(MathError::truncated("missing closing parenthesis"))
                    } else {
                        Err(MathError::invalid("expected closing parenthesis"))
                    };
                }
                self.offset += 1;
                Ok(value)
            }
            Some(b'0'..=b'9' | b'.') => self.number().map(Polynomial::constant),
            Some(b'a'..=b'z' | b'A'..=b'Z' | b'_') => self.identifier().map(Polynomial::variable),
            None => Err(MathError::truncated("expected expression term")),
            _ => Err(MathError::invalid(
                "expected number, variable, or parenthesized expression",
            )),
        }
    }

    fn number(&mut self) -> Result<Rational, MathError> {
        let start = self.offset;
        let mut digits = 0usize;
        while matches!(self.peek(), Some(b'0'..=b'9')) {
            self.offset += 1;
            digits += 1;
        }
        if self.peek() == Some(b'.') {
            self.offset += 1;
            while matches!(self.peek(), Some(b'0'..=b'9')) {
                self.offset += 1;
                digits += 1;
            }
        }
        if digits == 0 {
            return Err(MathError::invalid("numeric literal requires digits"));
        }
        Rational::parse_decimal(&self.source[start..self.offset])
    }

    fn identifier(&mut self) -> Result<String, MathError> {
        let start = self.offset;
        while matches!(
            self.peek(),
            Some(b'a'..=b'z' | b'A'..=b'Z' | b'0'..=b'9' | b'_')
        ) {
            self.offset += 1;
        }
        if self.offset - start > 32 {
            return Err(MathError::limit("variable name limit exceeded"));
        }
        Ok(self.source[start..self.offset].to_owned())
    }

    fn whitespace(&mut self) {
        while matches!(self.peek(), Some(b' ' | b'\n' | b'\r' | b'\t')) {
            self.offset += 1;
        }
    }

    fn peek(&self) -> Option<u8> {
        self.source.as_bytes().get(self.offset).copied()
    }
}

pub fn parse_numeric(source: &str) -> Result<Rational, MathError> {
    let polynomial = Polynomial::parse(source)?;
    polynomial
        .constant_value()
        .ok_or_else(|| MathError::invalid("expected a numeric expression without variables"))
}

pub fn parse_integer(source: &str) -> Result<i128, MathError> {
    let trimmed = source.trim_matches(|character: char| character.is_ascii_whitespace());
    if trimmed.is_empty() {
        return Err(MathError::invalid("integer output is empty"));
    }
    if trimmed.len() > 64 {
        return Err(MathError::limit("integer token length limit exceeded"));
    }
    let digits = trimmed.strip_prefix(['-', '+']).unwrap_or(trimmed);
    if digits.is_empty() || !digits.bytes().all(|byte| byte.is_ascii_digit()) {
        return Err(MathError::invalid(
            "expected one signed base-10 integer with no surrounding text",
        ));
    }
    trimmed
        .parse()
        .map_err(|_| MathError::limit("integer literal overflow"))
}

pub fn parse_equation(source: &str) -> Result<Polynomial, MathError> {
    let mut equalities = source.match_indices('=');
    let Some((position, _)) = equalities.next() else {
        return Err(MathError::invalid("equation requires exactly one '='"));
    };
    if equalities.next().is_some() {
        return Err(MathError::invalid("equation requires exactly one '='"));
    }
    let left = Polynomial::parse(&source[..position])?;
    let right = Polynomial::parse(&source[position + 1..])?;
    left.sub(&right)
}

pub fn same_equation(left: &str, right: &str) -> Result<bool, MathError> {
    parse_equation(left)?.proportional_to(&parse_equation(right)?)
}

pub fn parse_linear_constraint(source: &str) -> Result<Polynomial, MathError> {
    let constraint = parse_equation(source)?;
    if !constraint.is_affine() {
        return Err(MathError::unsupported(
            "polynomial_linear_constraints accepts affine equations only",
        ));
    }
    if constraint.variable_names().len() > 4 {
        return Err(MathError::limit(
            "linear constraint supports at most four variables",
        ));
    }
    Ok(constraint)
}

pub fn proportional_constraints(left: &Polynomial, right: &Polynomial) -> Result<bool, MathError> {
    left.proportional_to(right)
}

pub fn solve_finite_real_roots(source: &str) -> Result<Vec<Rational>, MathError> {
    let polynomial = parse_equation(source)?;
    if polynomial.is_zero() {
        return Err(MathError::unsupported(
            "equation has infinitely many real solutions",
        ));
    }
    let variables = polynomial.variable_names();
    if variables.len() > 1 {
        return Err(MathError::unsupported(
            "finite solution solver supports one variable only",
        ));
    }
    if variables.is_empty() {
        return Ok(Vec::new());
    }
    let variable = &variables[0];
    if !polynomial.is_univariate(variable) {
        return Err(MathError::unsupported("equation is not univariate"));
    }
    let degree = polynomial.degree();
    if degree > 2 {
        return Err(MathError::unsupported(
            "finite solution solver supports degree at most two",
        ));
    }
    let c = polynomial.coefficient(variable, 0);
    let b = polynomial.coefficient(variable, 1);
    if degree == 1 {
        return Ok(vec![c.neg()?.div(b)?]);
    }
    let a = polynomial.coefficient(variable, 2);
    let four = Rational::new(4, 1)?;
    let discriminant = b.mul(b)?.sub(four.mul(a)?.mul(c)?)?;
    if discriminant.is_negative() {
        return Ok(Vec::new());
    }
    let Some(root) = discriminant.square_root() else {
        return Err(MathError::unsupported(
            "quadratic roots are irrational; exact radical output is unsupported",
        ));
    };
    let denominator = Rational::new(2, 1)?.mul(a)?;
    let negative_b = b.neg()?;
    let first = negative_b.add(root)?.div(denominator)?;
    let second = negative_b.sub(root)?.div(denominator)?;
    if first == second {
        Ok(vec![first])
    } else if denominator.is_negative() {
        Ok(vec![first, second])
    } else {
        Ok(vec![second, first])
    }
}

#[cfg(test)]
mod tests {
    use super::{
        MathErrorKind, Polynomial, Rational, parse_equation, parse_numeric, same_equation,
        solve_finite_real_roots,
    };

    #[test]
    fn decimal_and_rational_arithmetic_are_exact() {
        assert_eq!(
            parse_numeric("0.1 + 0.2").unwrap(),
            parse_numeric("3/10").unwrap()
        );
        assert_ne!(
            parse_numeric("0.1 + 0.2").unwrap(),
            parse_numeric("0.30000000000000004").unwrap()
        );
        assert_eq!(parse_numeric(".125").unwrap().to_string(), "1/8");
    }

    #[test]
    fn polynomials_are_normalized_with_rational_coefficients() {
        assert_eq!(
            Polynomial::parse("(x+1)^2").unwrap(),
            Polynomial::parse("x^2 + 2x + 1").unwrap()
        );
        assert_ne!(
            Polynomial::parse("x^2").unwrap(),
            Polynomial::parse("x").unwrap()
        );
        assert_eq!(
            Polynomial::parse("x/2 + x/2").unwrap(),
            Polynomial::parse("x").unwrap()
        );
    }

    #[test]
    fn v1_integer_parser_accepts_only_one_bounded_integer() {
        assert_eq!(super::parse_integer("  -42\n").unwrap(), -42);
        assert_eq!(
            super::parse_integer(&i128::MIN.to_string()).unwrap(),
            i128::MIN
        );
        assert_eq!(
            super::parse_integer("42.0").unwrap_err().kind,
            MathErrorKind::Invalid
        );
        assert_eq!(
            super::parse_integer("answer: 42").unwrap_err().kind,
            MathErrorKind::Invalid
        );
        assert_eq!(
            super::parse_integer("999999999999999999999999999999999999999")
                .unwrap_err()
                .kind,
            MathErrorKind::Limit
        );
    }

    #[test]
    fn equivalent_equations_are_compared_up_to_nonzero_scale() {
        assert!(same_equation("x + 1 = 3", "2x + 2 = 6").unwrap());
        assert!(!same_equation("x + 1 = 3", "x = 3").unwrap());
    }

    #[test]
    fn equation_solver_returns_only_exact_finite_real_roots() {
        assert_eq!(
            solve_finite_real_roots("x^2 - 1 = 0").unwrap(),
            vec![Rational::new(-1, 1).unwrap(), Rational::ONE]
        );
        assert_eq!(
            solve_finite_real_roots("x^2 + 1 = 0").unwrap(),
            Vec::<Rational>::new()
        );
        assert_eq!(
            solve_finite_real_roots("2x - 1 = 0").unwrap(),
            vec![Rational::new(1, 2).unwrap()]
        );
        assert_eq!(
            solve_finite_real_roots("x^2 - 2 = 0").unwrap_err().kind,
            MathErrorKind::Unsupported
        );
        assert_eq!(
            solve_finite_real_roots("x = x").unwrap_err().kind,
            MathErrorKind::Unsupported
        );
    }

    #[test]
    fn parser_distinguishes_truncation_unsupported_and_invalid_syntax() {
        assert_eq!(
            Polynomial::parse("2 +").unwrap_err().kind,
            MathErrorKind::Truncated
        );
        assert_eq!(
            Polynomial::parse("2 + * 3").unwrap_err().kind,
            MathErrorKind::Invalid
        );
        assert_eq!(
            Polynomial::parse("1/x").unwrap_err().kind,
            MathErrorKind::Unsupported
        );
    }

    #[test]
    fn affine_constraints_have_explicit_linear_scope() {
        let equation = parse_equation("2x + 4y = 6").unwrap();
        assert!(equation.is_affine());
        assert!(!parse_equation("x^2 = 1").unwrap().is_affine());
    }
}
