use super::Split;

pub const GENERATOR_ID: &str = "cra-exp-001-synthetic-smoke-v1";

#[derive(Clone, Copy, Debug)]
pub enum Family {
    Add,
    Multiply,
    Affine,
    Square,
    Chain,
    SumProduct,
    SignedSquare,
}

impl Family {
    pub const ALL: [Self; 7] = [
        Self::Add,
        Self::Multiply,
        Self::Affine,
        Self::Square,
        Self::Chain,
        Self::SumProduct,
        Self::SignedSquare,
    ];

    pub fn id(self) -> &'static str {
        match self {
            Self::Add => "integer-add",
            Self::Multiply => "integer-multiply",
            Self::Affine => "single-affine-equation",
            Self::Square => "positive-integer-square",
            Self::Chain => "two-assigned-affine-transforms",
            Self::SumProduct => "positive-ordered-pair-from-sum-and-product",
            Self::SignedSquare => "repair-root-using-sign-constraint",
        }
    }

    pub fn split(self) -> Split {
        match self {
            Self::Add | Self::Multiply | Self::Affine | Self::Square => Split::Train,
            Self::Chain => Split::Validation,
            Self::SumProduct | Self::SignedSquare => Split::Test,
        }
    }

    fn stratum(self) -> &'static str {
        match self {
            Self::Add | Self::Multiply | Self::Affine | Self::Square => "atomic",
            Self::Chain => "sequential",
            Self::SumProduct => "composition",
            Self::SignedSquare => "reconstruction",
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub enum Task {
    Add(i64, i64),
    Multiply(i64, i64),
    Affine {
        scale: i64,
        bias: i64,
        target: i64,
    },
    Square {
        value: i64,
    },
    Chain {
        initial: i64,
        bias: i64,
        scale: i64,
    },
    SumProduct {
        sum: i64,
        product: i64,
    },
    SignedSquare {
        value: i64,
        proposed: i64,
        sign: i64,
    },
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub enum Answer {
    Integer(i64),
    Pair(i64, i64),
    Decision(bool, i64),
}

impl Answer {
    pub fn display(&self) -> String {
        match self {
            Self::Integer(n) => n.to_string(),
            Self::Pair(a, b) => format!("{a}, {b}"),
            Self::Decision(valid, n) => format!("{}, {n}", if *valid { "yes" } else { "no" }),
        }
    }
}

impl Task {
    pub fn family(self) -> Family {
        match self {
            Self::Add(..) => Family::Add,
            Self::Multiply(..) => Family::Multiply,
            Self::Affine { .. } => Family::Affine,
            Self::Square { .. } => Family::Square,
            Self::Chain { .. } => Family::Chain,
            Self::SumProduct { .. } => Family::SumProduct,
            Self::SignedSquare { .. } => Family::SignedSquare,
        }
    }

    pub fn render(self) -> String {
        match self {
            Self::Add(a, b) => format!("Compute {a} + {b}. Give a single integer."),
            Self::Multiply(a, b) => format!("Compute {a} times {b}. Give a single integer."),
            Self::Affine {
                scale,
                bias,
                target,
            } => {
                format!("Solve {scale}x + {bias} = {target} over the integers. Give the integer x.")
            }
            Self::Square { value } => format!(
                "Find the positive integer x such that x^2 = {value}. Give a single integer."
            ),
            Self::Chain {
                initial,
                bias,
                scale,
            } => format!(
                "Start with x = {initial}. Set y = x + {bias}, then z = {scale}y + 1. Give the integer z."
            ),
            Self::SumProduct { sum, product } => format!(
                "Find positive integers x < y such that x + y = {sum} and xy = {product}. Give x and y, separated by a comma."
            ),
            Self::SignedSquare {
                value,
                proposed,
                sign,
            } => {
                let inequality = if sign == 1 { "x > 0" } else { "x < 0" };
                format!(
                    "The conditions are x^2 = {value} and {inequality}, with x an integer. A proposed answer is x = {proposed}. Is the proposal valid? Give yes or no, a comma, and the unique integer x satisfying both conditions."
                )
            }
        }
    }

    /// The generator supplies a proposed key. This oracle solves the statement independently.
    pub fn solve(self) -> Option<Answer> {
        let integer = |value| Some(Answer::Integer(value));
        match self {
            Self::Add(a, b) => integer((0..b).fold(a, |sum, _| sum + 1)),
            Self::Multiply(a, b) => integer((0..b).map(|_| a).sum()),
            Self::Affine {
                scale,
                bias,
                target,
            } if scale > 0 && bias >= 0 && target > 0 => {
                unique((1..=target).filter(|x| scale * x + bias == target)).and_then(integer)
            }
            Self::Square { value } => {
                unique((1..=value).filter(|x| x * x == value)).and_then(integer)
            }
            Self::Chain {
                initial,
                bias,
                scale,
            } => {
                let intermediate = (0..bias).fold(initial, |n, _| n + 1);
                integer(1 + (0..scale).map(|_| intermediate).sum::<i64>())
            }
            Self::SumProduct { sum, product } => unique((1..sum).flat_map(|x| {
                ((x + 1)..sum)
                    .filter(move |&y| x + y == sum && x * y == product)
                    .map(move |y| Answer::Pair(x, y))
            })),
            Self::SignedSquare {
                value,
                proposed,
                sign,
            } => unique((-value..=value).filter(|x| x.signum() == sign && x * x == value))
                .map(|x| Answer::Decision(proposed == x, x)),
            _ => None,
        }
    }

    /// Treat commuted operands as one problem even if the renderer changes.
    pub fn normalized_key(self) -> String {
        let order = |a: i64, b: i64| (a.min(b), a.max(b));
        let arguments = match self {
            Self::Add(a, b) | Self::Multiply(a, b) => format!("{:?}", order(a, b)),
            Self::Affine {
                scale,
                bias,
                target,
            } => {
                let numerator = target - bias;
                let (mut a, mut b) = (numerator, scale);
                while b != 0 {
                    (a, b) = (b, a % b);
                }
                format!("{}/{}", numerator / a, scale / a)
            }
            Self::Square { value } => value.to_string(),
            Self::Chain {
                initial,
                bias,
                scale,
            } => format!("{initial}/{bias}/{scale}"),
            Self::SumProduct { sum, product } => format!("{sum}/{product}"),
            Self::SignedSquare {
                value,
                proposed,
                sign,
            } => format!("{value}/{proposed}/{sign}"),
        };
        format!("{}:{arguments}", self.family().id())
    }
}

fn unique<T>(mut values: impl Iterator<Item = T>) -> Option<T> {
    let first = values.next()?;
    values.next().is_none().then_some(first)
}

pub struct Sample {
    pub source_group: String,
    pub stratum: &'static str,
    pub pair_id: Option<String>,
    pub task: Task,
    pub key: Answer,
}

pub fn generate(mut emit: impl FnMut(Sample) -> std::io::Result<()>) -> std::io::Result<()> {
    let mut add = |task: Task, key: Answer, pair_id: Option<String>| {
        let family = task.family();
        emit(Sample {
            source_group: format!("{GENERATOR_ID}/{}", family.id()),
            stratum: family.stratum(),
            pair_id,
            task,
            key,
        })
    };
    for a in 1..=40 {
        for b in a..=40 {
            add(Task::Add(a, b), Answer::Integer(a + b), None)?;
            add(Task::Multiply(a, b), Answer::Integer(a * b), None)?;
        }
    }
    for x in 1..=128 {
        add(
            Task::Affine {
                scale: 2 + x % 7,
                bias: 1 + x % 5,
                target: (2 + x % 7) * x + 1 + x % 5,
            },
            Answer::Integer(x),
            None,
        )?;
        add(Task::Square { value: x * x }, Answer::Integer(x), None)?;
    }
    for initial in 1..=16 {
        for bias in 1..=8 {
            let scale = 2 + (initial + bias) % 5;
            add(
                Task::Chain {
                    initial,
                    bias,
                    scale,
                },
                Answer::Integer((initial + bias) * scale + 1),
                None,
            )?;
        }
    }
    for x in 1..=24 {
        for y in x + 1..=24 {
            add(
                Task::SumProduct {
                    sum: x + y,
                    product: x * y,
                },
                Answer::Pair(x, y),
                None,
            )?;
        }
        for sign in [-1, 1] {
            add(
                Task::SignedSquare {
                    value: x * x,
                    proposed: x,
                    sign,
                },
                Answer::Decision(sign == 1, sign * x),
                Some(format!("signed-square-{x}")),
            )?;
        }
    }
    Ok(())
}
