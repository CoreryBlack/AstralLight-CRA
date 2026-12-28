use std::collections::{BTreeMap, BTreeSet};

const MAX_EXPR_BYTES: usize = 4_096;
const MAX_TOKENS: usize = 512;
const MAX_TERMS: usize = 256;
const MAX_NESTING: usize = 64;
const MAX_EXPONENT: u32 = 8;
const MAX_TOTAL_DEGREE: u32 = 24;
const MAX_DECIMAL_PLACES: usize = 18;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Rational {
    numerator: i128,
    denominator: i128,
}

impl Rational {
    const ZERO: Self = Self {
        numerator: 0,
        denominator: 1,
    };

    fn new(numerator: i128, denominator: i128) -> Result<Self, String> {
        if denominator == 0 {
            return Err("division by zero".to_owned());
        }
        if numerator == 0 {
            return Ok(Self::ZERO);
        }
        let (numerator, denominator) = if denominator < 0 {
            (
                numerator
                    .checked_neg()
                    .ok_or_else(|| "rational overflow".to_owned())?,
                denominator
                    .checked_neg()
                    .ok_or_else(|| "rational overflow".to_owned())?,
            )
        } else {
            (numerator, denominator)
        };
        let divisor = gcd(numerator.unsigned_abs(), denominator as u128);
        if divisor == (1u128 << 127) {
            return Ok(Self {
                numerator: -1,
                denominator: 1,
            });
        }
        let divisor = divisor as i128;
        Ok(Self {
            numerator: numerator / divisor,
            denominator: denominator / divisor,
        })
    }

    fn add(self, other: Self) -> Result<Self, String> {
        let common = gcd(self.denominator as u128, other.denominator as u128) as i128;
        let left_scale = other.denominator / common;
        let right_scale = self.denominator / common;
        let left = self
            .numerator
            .checked_mul(left_scale)
            .ok_or_else(|| "rational addition overflow".to_owned())?;
        let right = other
            .numerator
            .checked_mul(right_scale)
            .ok_or_else(|| "rational addition overflow".to_owned())?;
        let numerator = left
            .checked_add(right)
            .ok_or_else(|| "rational addition overflow".to_owned())?;
        let denominator = self
            .denominator
            .checked_mul(left_scale)
            .ok_or_else(|| "rational addition overflow".to_owned())?;
        Self::new(numerator, denominator)
    }

    fn neg(self) -> Result<Self, String> {
        Self::new(
            self.numerator
                .checked_neg()
                .ok_or_else(|| "rational negation overflow".to_owned())?,
            self.denominator,
        )
    }

    fn mul(self, other: Self) -> Result<Self, String> {
        let left_cancel = gcd(self.numerator.unsigned_abs(), other.denominator as u128);
        let right_cancel = gcd(other.numerator.unsigned_abs(), self.denominator as u128);
        let left_cancel = left_cancel as i128;
        let right_cancel = right_cancel as i128;
        let numerator = (self.numerator / left_cancel)
            .checked_mul(other.numerator / right_cancel)
            .ok_or_else(|| "rational multiplication overflow".to_owned())?;
        let denominator = (self.denominator / right_cancel)
            .checked_mul(other.denominator / left_cancel)
            .ok_or_else(|| "rational multiplication overflow".to_owned())?;
        Self::new(numerator, denominator)
    }

    fn div(self, other: Self) -> Result<Self, String> {
        if other.numerator == 0 {
            return Err("division by zero".to_owned());
        }
        self.mul(Self::new(other.denominator, other.numerator)?)
    }

    fn signature(self) -> String {
        if self.denominator == 1 {
            self.numerator.to_string()
        } else {
            format!("{}/{}", self.numerator, self.denominator)
        }
    }
}

fn gcd(mut left: u128, mut right: u128) -> u128 {
    while right != 0 {
        let remainder = left % right;
        left = right;
        right = remainder;
    }
    left.max(1)
}

#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
struct Monomial(Vec<(String, u32)>);

impl Monomial {
    fn variable(name: String) -> Self {
        Self(vec![(name, 1)])
    }

    fn multiply(&self, other: &Self) -> Result<Self, String> {
        let mut powers = BTreeMap::<String, u32>::new();
        for (name, power) in self.0.iter().chain(other.0.iter()) {
            let total = powers.entry(name.clone()).or_default();
            *total = total
                .checked_add(*power)
                .ok_or_else(|| "polynomial degree overflow".to_owned())?;
        }
        let degree = powers.values().try_fold(0u32, |sum, power| {
            sum.checked_add(*power)
                .ok_or_else(|| "polynomial degree overflow".to_owned())
        })?;
        if degree > MAX_TOTAL_DEGREE {
            return Err(format!("total degree exceeds {MAX_TOTAL_DEGREE}"));
        }
        Ok(Self(powers.into_iter().collect()))
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct Polynomial(BTreeMap<Monomial, Rational>);

impl Polynomial {
    fn constant(value: Rational) -> Self {
        if value == Rational::ZERO {
            Self(BTreeMap::new())
        } else {
            Self(BTreeMap::from([(Monomial(Vec::new()), value)]))
        }
    }

    fn variable(name: String) -> Self {
        Self(BTreeMap::from([(
            Monomial::variable(name),
            Rational {
                numerator: 1,
                denominator: 1,
            },
        )]))
    }

    fn add(&self, other: &Self) -> Result<Self, String> {
        let mut terms = self.0.clone();
        for (monomial, coefficient) in &other.0 {
            let sum = terms
                .get(monomial)
                .copied()
                .unwrap_or(Rational::ZERO)
                .add(*coefficient)?;
            if sum == Rational::ZERO {
                terms.remove(monomial);
            } else {
                terms.insert(monomial.clone(), sum);
            }
            if terms.len() > MAX_TERMS {
                return Err(format!("polynomial exceeds {MAX_TERMS} terms"));
            }
        }
        Ok(Self(terms))
    }

    fn neg(&self) -> Result<Self, String> {
        self.0
            .iter()
            .map(|(monomial, coefficient)| Ok((monomial.clone(), coefficient.neg()?)))
            .collect::<Result<BTreeMap<_, _>, String>>()
            .map(Self)
    }

    fn sub(&self, other: &Self) -> Result<Self, String> {
        self.add(&other.neg()?)
    }

    fn mul(&self, other: &Self) -> Result<Self, String> {
        let mut terms = BTreeMap::<Monomial, Rational>::new();
        for (left_monomial, left_coefficient) in &self.0 {
            for (right_monomial, right_coefficient) in &other.0 {
                let monomial = left_monomial.multiply(right_monomial)?;
                let coefficient = left_coefficient.mul(*right_coefficient)?;
                let sum = terms
                    .get(&monomial)
                    .copied()
                    .unwrap_or(Rational::ZERO)
                    .add(coefficient)?;
                if sum == Rational::ZERO {
                    terms.remove(&monomial);
                } else {
                    terms.insert(monomial, sum);
                }
                if terms.len() > MAX_TERMS {
                    return Err(format!("polynomial exceeds {MAX_TERMS} terms"));
                }
            }
        }
        Ok(Self(terms))
    }

    fn div_constant(&self, divisor: &Self) -> Result<Self, String> {
        if divisor.0.len() > 1 || divisor.0.keys().any(|monomial| !monomial.0.is_empty()) {
            return Err("division by a non-constant expression is unsupported".to_owned());
        }
        let Some(coefficient) = divisor.0.values().next().copied() else {
            return Err("division by zero".to_owned());
        };
        self.0
            .iter()
            .map(|(monomial, value)| Ok((monomial.clone(), value.div(coefficient)?)))
            .collect::<Result<BTreeMap<_, _>, String>>()
            .map(Self)
    }

    fn pow(&self, exponent: u32) -> Result<Self, String> {
        if exponent > MAX_EXPONENT {
            return Err(format!("exponent exceeds {MAX_EXPONENT}"));
        }
        if exponent == 0 {
            return Ok(Self::constant(Rational {
                numerator: 1,
                denominator: 1,
            }));
        }
        let mut result = Self::constant(Rational {
            numerator: 1,
            denominator: 1,
        });
        let mut factor = self.clone();
        let mut power = exponent;
        while power > 0 {
            if power & 1 == 1 {
                result = result.mul(&factor)?;
            }
            power >>= 1;
            if power > 0 {
                factor = factor.mul(&factor)?;
            }
        }
        Ok(result)
    }

    fn is_constant(&self) -> bool {
        self.0.keys().all(|monomial| monomial.0.is_empty())
    }

    fn signature(&self) -> String {
        if self.0.is_empty() {
            return "0".to_owned();
        }
        self.0
            .iter()
            .map(|(monomial, coefficient)| {
                let variables = monomial
                    .0
                    .iter()
                    .map(|(name, power)| {
                        if *power == 1 {
                            name.clone()
                        } else {
                            format!("{name}^{power}")
                        }
                    })
                    .collect::<Vec<_>>()
                    .join("*");
                if variables.is_empty() {
                    coefficient.signature()
                } else if coefficient.numerator == 1 && coefficient.denominator == 1 {
                    variables
                } else if coefficient.numerator == -1 && coefficient.denominator == 1 {
                    format!("-{variables}")
                } else {
                    format!("{}*{variables}", coefficient.signature())
                }
            })
            .collect::<Vec<_>>()
            .join("+")
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
enum Token {
    Number(Rational),
    Integer(u32),
    Identifier(String),
    Plus,
    Minus,
    Star,
    Slash,
    Caret,
    LeftParen,
    RightParen,
    End,
}

fn tokenize(source: &str) -> Result<Vec<Token>, String> {
    if source.len() > MAX_EXPR_BYTES {
        return Err(format!("expression exceeds {MAX_EXPR_BYTES} bytes"));
    }
    let bytes = source.as_bytes();
    let mut index = 0;
    let mut tokens = Vec::new();
    while index < bytes.len() {
        let byte = bytes[index];
        if byte.is_ascii_whitespace() {
            index += 1;
            continue;
        }
        let token = match byte {
            b'+' => {
                index += 1;
                Token::Plus
            }
            b'-' => {
                index += 1;
                Token::Minus
            }
            b'*' => {
                index += 1;
                Token::Star
            }
            b'/' => {
                index += 1;
                Token::Slash
            }
            b'^' => {
                index += 1;
                Token::Caret
            }
            b'(' => {
                index += 1;
                Token::LeftParen
            }
            b')' => {
                index += 1;
                Token::RightParen
            }
            b'0'..=b'9' | b'.' => {
                let start = index;
                let mut saw_dot = false;
                while index < bytes.len() {
                    match bytes[index] {
                        b'0'..=b'9' => index += 1,
                        b'.' if !saw_dot => {
                            saw_dot = true;
                            index += 1;
                        }
                        _ => break,
                    }
                }
                let literal = &source[start..index];
                let value = parse_decimal(literal)?;
                if !saw_dot && value.denominator == 1 && value.numerator >= 0 {
                    Token::Integer(u32::try_from(value.numerator).unwrap_or(u32::MAX))
                        .with_number_if_not_integer(value)
                } else {
                    Token::Number(value)
                }
            }
            b'A'..=b'Z' | b'a'..=b'z' | b'_' => {
                let start = index;
                index += 1;
                while index < bytes.len()
                    && (bytes[index].is_ascii_alphanumeric() || bytes[index] == b'_')
                {
                    index += 1;
                }
                let identifier = &source[start..index];
                if identifier.len() > 32 {
                    return Err("identifier exceeds 32 bytes".to_owned());
                }
                Token::Identifier(identifier.to_owned())
            }
            _ => return Err(format!("unsupported character at byte {index}")),
        };
        tokens.push(token);
        if tokens.len() > MAX_TOKENS {
            return Err(format!("expression exceeds {MAX_TOKENS} tokens"));
        }
    }
    tokens.push(Token::End);
    Ok(tokens)
}

trait IntegerToken {
    fn with_number_if_not_integer(self, value: Rational) -> Self;
}

impl IntegerToken for Token {
    fn with_number_if_not_integer(self, value: Rational) -> Self {
        match self {
            Token::Integer(integer) if integer != u32::MAX => Token::Integer(integer),
            _ => Token::Number(value),
        }
    }
}

fn parse_decimal(source: &str) -> Result<Rational, String> {
    let (whole, fractional) = source.split_once('.').unwrap_or((source, ""));
    if whole.is_empty() && fractional.is_empty() {
        return Err("numeric literal requires digits".to_owned());
    }
    if fractional.len() > MAX_DECIMAL_PLACES {
        return Err(format!(
            "decimal precision exceeds {MAX_DECIMAL_PLACES} places"
        ));
    }
    let digits = format!(
        "{}{}",
        if whole.is_empty() { "0" } else { whole },
        fractional
    );
    let numerator = digits
        .parse::<i128>()
        .map_err(|_| "numeric literal overflows i128".to_owned())?;
    let denominator = 10i128
        .checked_pow(fractional.len() as u32)
        .ok_or_else(|| "decimal denominator overflow".to_owned())?;
    Rational::new(numerator, denominator)
}

struct Parser {
    tokens: Vec<Token>,
    position: usize,
    nesting: usize,
}

impl Parser {
    fn parse(source: &str) -> Result<Polynomial, String> {
        let mut parser = Self {
            tokens: tokenize(source)?,
            position: 0,
            nesting: 0,
        };
        if parser.peek() == &Token::End {
            return Err("empty expression".to_owned());
        }
        let result = parser.parse_sum()?;
        if parser.peek() != &Token::End {
            return Err("unexpected trailing token".to_owned());
        }
        Ok(result)
    }

    fn peek(&self) -> &Token {
        &self.tokens[self.position]
    }

    fn advance(&mut self) -> Token {
        let token = self.tokens[self.position].clone();
        self.position += 1;
        token
    }

    fn parse_sum(&mut self) -> Result<Polynomial, String> {
        let mut value = self.parse_product()?;
        loop {
            match self.peek() {
                Token::Plus => {
                    self.advance();
                    value = value.add(&self.parse_product()?)?;
                }
                Token::Minus => {
                    self.advance();
                    value = value.sub(&self.parse_product()?)?;
                }
                _ => return Ok(value),
            }
        }
    }

    fn parse_product(&mut self) -> Result<Polynomial, String> {
        let mut value = self.parse_unary()?;
        loop {
            match self.peek() {
                Token::Star => {
                    self.advance();
                    value = value.mul(&self.parse_unary()?)?;
                }
                Token::Slash => {
                    self.advance();
                    value = value.div_constant(&self.parse_unary()?)?;
                }
                _ => return Ok(value),
            }
        }
    }

    fn parse_unary(&mut self) -> Result<Polynomial, String> {
        match self.peek() {
            Token::Plus => {
                self.advance();
                self.parse_unary()
            }
            Token::Minus => {
                self.advance();
                self.parse_unary()?.neg()
            }
            _ => self.parse_power(),
        }
    }

    fn parse_power(&mut self) -> Result<Polynomial, String> {
        let mut value = self.parse_atom()?;
        if self.peek() == &Token::Caret {
            self.advance();
            let exponent = match self.advance() {
                Token::Integer(exponent) if exponent <= MAX_EXPONENT => exponent,
                Token::Integer(_) => return Err(format!("exponent exceeds {MAX_EXPONENT}")),
                _ => return Err("exponent must be a nonnegative integer literal".to_owned()),
            };
            value = value.pow(exponent)?;
        }
        Ok(value)
    }

    fn parse_atom(&mut self) -> Result<Polynomial, String> {
        match self.advance() {
            Token::Number(value) => Ok(Polynomial::constant(value)),
            Token::Integer(value) => Ok(Polynomial::constant(Rational {
                numerator: value as i128,
                denominator: 1,
            })),
            Token::Identifier(name) => Ok(Polynomial::variable(name)),
            Token::LeftParen => {
                self.nesting += 1;
                if self.nesting > MAX_NESTING {
                    return Err(format!("parenthesis nesting exceeds {MAX_NESTING}"));
                }
                let value = self.parse_sum()?;
                if self.advance() != Token::RightParen {
                    return Err("unclosed parenthesis".to_owned());
                }
                self.nesting -= 1;
                Ok(value)
            }
            Token::End => Err("expression ended before a value".to_owned()),
            _ => Err("expected a number, variable, or parenthesized expression".to_owned()),
        }
    }
}

fn split_top_level(source: &str, delimiter: char) -> Result<Vec<&str>, String> {
    let mut pieces = Vec::new();
    let mut depth = 0usize;
    let mut start = 0usize;
    for (index, character) in source.char_indices() {
        match character {
            '(' | '[' | '{' => depth += 1,
            ')' | ']' | '}' => {
                depth = depth
                    .checked_sub(1)
                    .ok_or_else(|| "unbalanced closing delimiter".to_owned())?;
            }
            value if value == delimiter && depth == 0 => {
                pieces.push(source[start..index].trim());
                start = index + character.len_utf8();
            }
            _ => {}
        }
        if depth > MAX_NESTING {
            return Err(format!("container nesting exceeds {MAX_NESTING}"));
        }
    }
    if depth != 0 {
        return Err("unbalanced opening delimiter".to_owned());
    }
    pieces.push(source[start..].trim());
    Ok(pieces)
}

fn unwrap_pair(source: &str) -> Result<&str, String> {
    if !source.starts_with('(') || !source.ends_with(')') {
        return Ok(source);
    }
    let mut depth = 0i32;
    for (index, character) in source.char_indices() {
        if character == '(' {
            depth += 1;
        } else if character == ')' {
            depth -= 1;
            if depth == 0 && index + character.len_utf8() != source.len() {
                return Ok(source);
            }
        }
    }
    if depth != 0 {
        return Err("unbalanced pair parentheses".to_owned());
    }
    Ok(&source[1..source.len() - 1])
}

pub fn normalize(answer_kind: &str, source: &str) -> Result<String, String> {
    let source = source.trim();
    if source.is_empty() {
        return Err("answer is empty".to_owned());
    }
    if source.len() > MAX_EXPR_BYTES {
        return Err(format!("answer exceeds {MAX_EXPR_BYTES} bytes"));
    }
    match answer_kind {
        "scalar" => {
            let polynomial = Parser::parse(source)?;
            if !polynomial.is_constant() {
                return Err("scalar answer contains a variable".to_owned());
            }
            Ok(format!("scalar:{}", polynomial.signature()))
        }
        "formal_expression" => Ok(format!("poly:{}", Parser::parse(source)?.signature())),
        "pair" => {
            let contents = unwrap_pair(source)?;
            let components = split_top_level(contents, ',')?;
            if components.len() != 2 || components.iter().any(|component| component.is_empty()) {
                return Err("ordered pair requires exactly two nonempty components".to_owned());
            }
            let left = Parser::parse(components[0])?.signature();
            let right = Parser::parse(components[1])?.signature();
            Ok(format!("pair:({left},{right})"))
        }
        "set" => {
            if !source.starts_with('{') || !source.ends_with('}') {
                return Err("set must be enclosed in braces".to_owned());
            }
            let contents = &source[1..source.len() - 1];
            let items = if contents.trim().is_empty() {
                Vec::new()
            } else {
                split_top_level(contents, ',')?
                    .into_iter()
                    .map(|item| {
                        if item.is_empty() {
                            return Err("set contains an empty member".to_owned());
                        }
                        Parser::parse(item).map(|polynomial| polynomial.signature())
                    })
                    .collect::<Result<Vec<_>, _>>()?
            };
            let mut unique = BTreeSet::new();
            if items.iter().any(|item| !unique.insert(item.clone())) {
                return Err("set contains duplicate equivalent members".to_owned());
            }
            Ok(format!(
                "set:{{{}}}",
                unique.into_iter().collect::<Vec<_>>().join(",")
            ))
        }
        "matrix" => {
            if !source.starts_with('[') || !source.ends_with(']') {
                return Err("matrix must be enclosed in brackets".to_owned());
            }
            let contents = &source[1..source.len() - 1];
            let rows = if contents.trim().is_empty() {
                Vec::new()
            } else {
                split_top_level(contents, ',')?
                    .into_iter()
                    .map(|row| {
                        let row = row.trim();
                        if !row.starts_with('[') || !row.ends_with(']') {
                            return Err("matrix rows must be enclosed in brackets".to_owned());
                        }
                        let cells = &row[1..row.len() - 1];
                        if cells.trim().is_empty() {
                            Ok(Vec::new())
                        } else {
                            split_top_level(cells, ',')?
                                .into_iter()
                                .map(|cell| {
                                    if cell.is_empty() {
                                        return Err("matrix contains an empty cell".to_owned());
                                    }
                                    Parser::parse(cell).map(|polynomial| polynomial.signature())
                                })
                                .collect::<Result<Vec<_>, _>>()
                        }
                    })
                    .collect::<Result<Vec<_>, String>>()?
            };
            let columns = rows.first().map_or(0, Vec::len);
            if rows.iter().any(|row| row.len() != columns) {
                return Err("matrix rows have inconsistent dimensions".to_owned());
            }
            let entries = rows.iter().flatten().cloned().collect::<Vec<_>>();
            Ok(format!(
                "matrix:{}x{}:[{}]",
                rows.len(),
                columns,
                entries.join(",")
            ))
        }
        _ => Err(format!("unsupported answer_kind '{answer_kind}'")),
    }
}

pub fn infer_step_kind(source: &str) -> Result<&'static str, String> {
    let source = source.trim();
    if source.starts_with('{') || source.ends_with('}') {
        normalize("set", source)?;
        return Ok("set");
    }
    if source.starts_with('[') || source.ends_with(']') {
        normalize("matrix", source)?;
        return Ok("matrix");
    }
    if source.starts_with('(') && source.ends_with(')') {
        let contents = unwrap_pair(source)?;
        if split_top_level(contents, ',')?.len() == 2 {
            normalize("pair", source)?;
            return Ok("pair");
        }
    }
    if normalize("scalar", source).is_ok() {
        return Ok("scalar");
    }
    normalize("formal_expression", source)?;
    Ok("formal_expression")
}
