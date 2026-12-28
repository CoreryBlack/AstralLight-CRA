use serde_json::{Value as Json, json};
use std::fmt;

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Value {
    Int(i64),
    Rat(i64, i64),
    #[allow(dead_code)]
    Bool(bool),
    Pair(i64, i64),
    Set(Vec<i64>),
    Mat2([[i64; 2]; 2]),
}

fn gcd(mut a: i128, mut b: i128) -> i128 {
    a = a.abs();
    b = b.abs();
    while b != 0 {
        (a, b) = (b, a % b);
    }
    a.max(1)
}

fn checked(value: i128) -> Result<i64, String> {
    i64::try_from(value).map_err(|_| "exact value outside i64 range".to_owned())
}

impl Value {
    pub fn rational(n: i64, d: i64) -> Result<Self, String> {
        if d == 0 {
            return Err("zero denominator".into());
        }
        let sign = if d < 0 { -1 } else { 1 };
        let g = gcd(i128::from(n), i128::from(d));
        let num = checked(i128::from(n) / g * sign)?;
        let den = checked(i128::from(d).abs() / g)?;
        if den == 1 {
            Ok(Self::Int(num))
        } else {
            Ok(Self::Rat(num, den))
        }
    }

    pub fn value(&self) -> i128 {
        match self {
            Self::Int(v) => i128::from(*v),
            Self::Bool(b) => i128::from(*b),
            _ => 0,
        }
    }

    pub fn require_int(&self) -> Result<i64, String> {
        match self {
            Self::Int(v) => Ok(*v),
            _ => Err("expected an integer".into()),
        }
    }

    pub fn require_rat(&self) -> Result<(i64, i64), String> {
        match self {
            Self::Rat(n, d) => Ok((*n, *d)),
            Self::Int(v) => Ok((*v, 1)),
            _ => Err("expected a rational".into()),
        }
    }

    pub fn to_json(&self) -> Json {
        match self {
            Self::Int(v) => json!({"t":"int","v":v}),
            Self::Rat(n, d) => json!({"t":"rat","n":n,"d":d}),
            Self::Bool(b) => json!({"t":"bool","v":b}),
            Self::Pair(a, b) => json!({"t":"pair","a":a,"b":b}),
            Self::Set(v) => json!({"t":"set","v":v}),
            Self::Mat2(m) => json!({"t":"mat2","m":m}),
        }
    }
}

impl fmt::Display for Value {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Int(v) => write!(f, "{v}"),
            Self::Rat(n, d) => write!(f, "{n}/{d}"),
            Self::Bool(b) => write!(f, "{}", if *b { "yes" } else { "no" }),
            Self::Pair(a, b) => write!(f, "{a}, {b}"),
            Self::Set(v) => {
                let items = v
                    .iter()
                    .map(ToString::to_string)
                    .collect::<Vec<_>>()
                    .join(", ");
                write!(f, "{{{items}}}")
            }
            Self::Mat2(m) => write!(
                f,
                "[[{}, {}], [{}, {}]]",
                m[0][0], m[0][1], m[1][0], m[1][1]
            ),
        }
    }
}

pub fn add(a: &Value, b: &Value) -> Result<Value, String> {
    match (a, b) {
        (Value::Int(x), Value::Int(y)) => Ok(Value::Int(checked(i128::from(*x) + i128::from(*y))?)),
        (Value::Rat(n1, d1), Value::Rat(n2, d2)) => Value::rational(
            checked(i128::from(*n1) * i128::from(*d2) + i128::from(*n2) * i128::from(*d1))?,
            checked(i128::from(*d1) * i128::from(*d2))?,
        ),
        (Value::Rat(n, d), Value::Int(v)) | (Value::Int(v), Value::Rat(n, d)) => Value::rational(
            checked(i128::from(*n) + i128::from(*v) * i128::from(*d))?,
            *d,
        ),
        _ => Err("add expects numbers".into()),
    }
}

pub fn sub(a: &Value, b: &Value) -> Result<Value, String> {
    let neg = match b {
        Value::Int(v) => Value::Int(checked(-i128::from(*v))?),
        Value::Rat(n, d) => Value::Rat(checked(-i128::from(*n))?, *d),
        _ => return Err("sub expects numbers".into()),
    };
    add(a, &neg)
}

pub fn mul(a: &Value, b: &Value) -> Result<Value, String> {
    match (a, b) {
        (Value::Int(x), Value::Int(y)) => Ok(Value::Int(checked(i128::from(*x) * i128::from(*y))?)),
        (Value::Int(x), Value::Rat(n, d)) | (Value::Rat(n, d), Value::Int(x)) => {
            Value::rational(checked(i128::from(*x) * i128::from(*n))?, *d)
        }
        (Value::Rat(n1, d1), Value::Rat(n2, d2)) => Value::rational(
            checked(i128::from(*n1) * i128::from(*n2))?,
            checked(i128::from(*d1) * i128::from(*d2))?,
        ),
        _ => Err("mul expects numbers".into()),
    }
}

#[cfg(test)]
pub fn div(a: &Value, b: &Value) -> Result<Value, String> {
    let (n2, d2) = b.require_rat()?;
    if n2 == 0 {
        return Err("division by zero".into());
    }
    let (n1, d1) = a.require_rat()?;
    Value::rational(
        checked(i128::from(n1) * i128::from(d2))?,
        checked(i128::from(d1) * i128::from(n2))?,
    )
}

#[cfg(test)]
pub fn exact_div(a: &Value, b: &Value) -> Result<Value, String> {
    let (n1, d1) = a.require_rat()?;
    let (n2, d2) = b.require_rat()?;
    if n2 == 0 || i128::from(n1) * i128::from(d2) % (i128::from(d1) * i128::from(n2)) != 0 {
        return Err("non-exact division".into());
    }
    div(a, b)
}

pub fn mod_positive(a: i64, m: i64) -> Result<i64, String> {
    if m <= 0 {
        return Err("modulus must be positive".into());
    }
    Ok(a.rem_euclid(m))
}

pub fn checked_mul_add(a: i64, b: i64) -> Result<i64, String> {
    checked(i128::from(a) * i128::from(b))
}

pub fn checked_add(a: i64, b: i64) -> Result<i64, String> {
    checked(i128::from(a) + i128::from(b))
}

#[cfg(test)]
pub fn is_square(n: i64) -> Option<i64> {
    if n < 0 {
        return None;
    }
    let root = (n as f64).sqrt().round() as i64;
    [root - 1, root, root + 1]
        .into_iter()
        .find(|r| *r >= 0 && r.checked_mul(*r) == Some(n))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rational_arithmetic_is_exact_and_reduced() {
        let a = Value::rational(1, 3).unwrap();
        let b = Value::rational(1, 6).unwrap();
        assert_eq!(add(&a, &b).unwrap(), Value::rational(1, 2).unwrap());
        assert_eq!(mul(&a, &b).unwrap(), Value::rational(1, 18).unwrap());
        assert_eq!(div(&a, &b).unwrap(), Value::Int(2));
        assert!(div(&a, &Value::Int(0)).is_err());
        assert_eq!(
            Value::rational(-4, -8).unwrap(),
            Value::rational(1, 2).unwrap()
        );
    }

    #[test]
    fn exact_division_refuses_remainders_and_overflow() {
        assert_eq!(
            exact_div(&Value::Int(12), &Value::Int(3)).unwrap(),
            Value::Int(4)
        );
        assert!(exact_div(&Value::Int(13), &Value::Int(3)).is_err());
        assert!(checked_mul_add(i64::MAX, 2).is_err());
        assert_eq!(mod_positive(-7, 5).unwrap(), 3);
        assert_eq!(is_square(144), Some(12));
        assert_eq!(is_square(145), None);
    }
}
