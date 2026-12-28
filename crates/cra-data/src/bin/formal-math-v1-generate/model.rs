use serde::{Deserialize, Serialize};

pub const GENERATOR_ID: &str = "cra-formal-math-v1-candidates";
pub const STATUS: &str = "local_candidate_not_admitted";
pub const MAX_CANDIDATES: usize = 38;
pub const MAX_TEXT_BYTES: usize = 4096;
pub const MAX_GRAPH_NODES: usize = 20;

#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(tag = "type", content = "value", rename_all = "snake_case")]
pub enum ExactValue {
    Integer(i64),
    Rational { numerator: i64, denominator: i64 },
    DecimalMilli(i64),
    MoneyCents(i64),
    Polynomial([i64; 3]),
    Vector([i64; 2]),
    Matrix([[i64; 2]; 2]),
    IntegerPair(i64, i64),
    IntegerSet(Vec<i64>),
}

#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum Task {
    FractionAdd {
        a_num: i64,
        a_den: i64,
        b_num: i64,
        b_den: i64,
    },
    FractionMultiply {
        a_num: i64,
        a_den: i64,
        b_num: i64,
        b_den: i64,
    },
    DecimalAdd {
        left_milli: i64,
        right_milli: i64,
    },
    PercentOfMoney {
        amount_cents: i64,
        percent_basis_points: i64,
    },
    ExpandBinomials {
        a: i64,
        b: i64,
        c: i64,
        d: i64,
    },
    SolveLinearEquation {
        a: i64,
        b: i64,
        c: i64,
        d: i64,
    },
    EvaluateQuadratic {
        a: i64,
        b: i64,
        c: i64,
        x: i64,
    },
    AbsoluteEquation {
        center: i64,
        distance: i64,
    },
    RestrictedCancellation {
        excluded: i64,
        rhs: i64,
    },
    PiecewiseEvaluation {
        threshold: i64,
        x: i64,
        low_slope: i64,
        low_intercept: i64,
        high_slope: i64,
        high_intercept: i64,
    },
    DiscountThenTax {
        price_cents: i64,
        discount_basis_points: i64,
        tax_basis_points: i64,
    },
    RecipeScale {
        base_servings: i64,
        target_servings: i64,
        ingredient_milliliters: i64,
    },
    TwoLegTravelTime {
        distance1_km: i64,
        speed1_kph: i64,
        distance2_km: i64,
        speed2_kph: i64,
    },
    MatrixVector {
        matrix: [[i64; 2]; 2],
        vector: [i64; 2],
    },
    Determinant2x2 {
        matrix: [[i64; 2]; 2],
    },
    SolveLinearSystem2x2 {
        matrix: [[i64; 2]; 2],
        rhs: [i64; 2],
    },
    ComposeAffineEvaluation {
        a: i64,
        b: i64,
        c: i64,
        d: i64,
        x: i64,
    },
    SolveComposedAffine {
        a: i64,
        b: i64,
        c: i64,
        d: i64,
        target: i64,
    },
    ComposeMatricesOnVector {
        outer: [[i64; 2]; 2],
        inner: [[i64; 2]; 2],
        vector: [i64; 2],
    },
}

impl Task {
    pub fn gap_id(&self) -> &'static str {
        match self {
            Self::FractionAdd { .. }
            | Self::FractionMultiply { .. }
            | Self::DecimalAdd { .. }
            | Self::PercentOfMoney { .. } => "A",
            Self::ExpandBinomials { .. }
            | Self::SolveLinearEquation { .. }
            | Self::EvaluateQuadratic { .. } => "B",
            Self::AbsoluteEquation { .. }
            | Self::RestrictedCancellation { .. }
            | Self::PiecewiseEvaluation { .. } => "C",
            Self::DiscountThenTax { .. }
            | Self::RecipeScale { .. }
            | Self::TwoLegTravelTime { .. } => "D",
            Self::MatrixVector { .. }
            | Self::Determinant2x2 { .. }
            | Self::SolveLinearSystem2x2 { .. } => "E",
            Self::ComposeAffineEvaluation { .. }
            | Self::SolveComposedAffine { .. }
            | Self::ComposeMatricesOnVector { .. } => "F",
        }
    }

    pub fn expression_schema(&self) -> &'static str {
        match self {
            Self::FractionAdd { .. } => "number.rational.add.v1",
            Self::FractionMultiply { .. } => "number.rational.multiply.v1",
            Self::DecimalAdd { .. } => "number.decimal_milli.add.v1",
            Self::PercentOfMoney { .. } => "number.money.percent_of.v1",
            Self::ExpandBinomials { .. } => "algebra.binomial.expand.v1",
            Self::SolveLinearEquation { .. } => "algebra.linear_equation.solve.v1",
            Self::EvaluateQuadratic { .. } => "algebra.quadratic.evaluate.v1",
            Self::AbsoluteEquation { .. } => "relation.absolute_value.equation.v1",
            Self::RestrictedCancellation { .. } => "relation.rational_domain.cancellation.v1",
            Self::PiecewiseEvaluation { .. } => "relation.piecewise.evaluate.v1",
            Self::DiscountThenTax { .. } => "dependency.money.discount_then_tax.v1",
            Self::RecipeScale { .. } => "dependency.proportion.recipe_scale.v1",
            Self::TwoLegTravelTime { .. } => "dependency.rate_time.two_leg.v1",
            Self::MatrixVector { .. } => "linear_algebra.matrix_vector.v1",
            Self::Determinant2x2 { .. } => "linear_algebra.determinant_2x2.v1",
            Self::SolveLinearSystem2x2 { .. } => "linear_algebra.solve_2x2.v1",
            Self::ComposeAffineEvaluation { .. } => "composition.affine.evaluate.v1",
            Self::SolveComposedAffine { .. } => "composition.affine.preimage.v1",
            Self::ComposeMatricesOnVector { .. } => "composition.matrix_vector.v1",
        }
    }
}

#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct GraphNode {
    pub id: String,
    pub operation: String,
    pub depends_on: Vec<String>,
    pub result: ExactValue,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub explanation: Option<String>,
}

#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct ProofGraph {
    pub nodes: Vec<GraphNode>,
    pub answer_node: String,
}

#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct TextRow {
    pub text: String,
}

#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct MetadataRow {
    pub row_index: usize,
    pub instance_id: String,
    pub status: String,
    pub gap_id: String,
    pub expression_schema: String,
    pub question: String,
    pub prompt_sha256: String,
    pub canonical_instance_sha256: String,
    pub text_sha256: String,
    pub instance: Task,
    pub answer: ExactValue,
    pub proof_graph: ProofGraph,
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct BuiltDerivation {
    pub question: String,
    pub answer: ExactValue,
    pub graph: ProofGraph,
}

pub fn render_text(question: &str, graph: &ProofGraph, answer: &ExactValue) -> String {
    let mut out = format!("Problem: {question}\nSolution:\n");
    let mut number = 0usize;
    for node in &graph.nodes {
        if let Some(explanation) = &node.explanation {
            number += 1;
            out.push_str(&format!("{number}. {explanation}\n"));
        }
    }
    out.push_str("Answer: ");
    out.push_str(&display_answer(answer));
    out
}

pub fn display_answer(value: &ExactValue) -> String {
    match value {
        ExactValue::Integer(n) => n.to_string(),
        ExactValue::Rational {
            numerator,
            denominator,
        } => {
            if *denominator == 1 {
                numerator.to_string()
            } else {
                format!("{numerator}/{denominator}")
            }
        }
        ExactValue::DecimalMilli(milli) => display_scaled(*milli, 3),
        ExactValue::MoneyCents(cents) => format!("${}.{:02}", cents / 100, cents.abs() % 100),
        ExactValue::Polynomial(coefficients) => format_polynomial(*coefficients),
        ExactValue::Vector([x, y]) => format!("({x}, {y})"),
        ExactValue::Matrix([[a, b], [c, d]]) => format!("[[{a}, {b}], [{c}, {d}]]"),
        ExactValue::IntegerPair(a, b) => format!("(x, y) = ({a}, {b})"),
        ExactValue::IntegerSet(values) => {
            if values.is_empty() {
                "no solution".to_owned()
            } else {
                format!(
                    "{{{}}}",
                    values
                        .iter()
                        .map(i64::to_string)
                        .collect::<Vec<_>>()
                        .join(", ")
                )
            }
        }
    }
}

pub fn format_polynomial(coefficients: [i64; 3]) -> String {
    let mut terms = Vec::new();
    for (coefficient, variable) in [
        (coefficients[0], "x^2"),
        (coefficients[1], "x"),
        (coefficients[2], ""),
    ] {
        if coefficient == 0 {
            continue;
        }
        let magnitude = coefficient.abs();
        let body = if variable.is_empty() {
            magnitude.to_string()
        } else if magnitude == 1 {
            variable.to_owned()
        } else {
            format!("{magnitude}{variable}")
        };
        let sign = if terms.is_empty() {
            if coefficient < 0 { "-" } else { "" }
        } else if coefficient < 0 {
            " - "
        } else {
            " + "
        };
        terms.push(format!("{sign}{body}"));
    }
    if terms.is_empty() {
        "0".to_owned()
    } else {
        terms.concat()
    }
}

pub fn format_linear(coefficient: i64, variable: &str, constant: i64) -> String {
    let variable_term = match coefficient {
        0 => String::new(),
        1 => variable.to_owned(),
        -1 => format!("-{variable}"),
        value => format!("{value}{variable}"),
    };
    if variable_term.is_empty() {
        constant.to_string()
    } else if constant < 0 {
        format!("{variable_term} - {}", constant.abs())
    } else {
        format!("{variable_term} + {constant}")
    }
}

pub fn display_scaled(value: i64, scale: u32) -> String {
    let divisor = 10_i64.pow(scale);
    let sign = if value < 0 { "-" } else { "" };
    let magnitude = value.abs();
    format!(
        "{sign}{}.{:0width$}",
        magnitude / divisor,
        magnitude % divisor,
        width = scale as usize
    )
}

pub fn node(
    id: &str,
    operation: &str,
    depends_on: &[&str],
    result: ExactValue,
    explanation: Option<String>,
) -> GraphNode {
    GraphNode {
        id: id.to_owned(),
        operation: operation.to_owned(),
        depends_on: depends_on.iter().map(|value| (*value).to_owned()).collect(),
        result,
        explanation,
    }
}

pub fn leaf(id: &str, result: ExactValue) -> GraphNode {
    node(id, "given", &[], result, None)
}

pub fn rational(numerator: i64, denominator: i64) -> ExactValue {
    let (numerator, denominator) = normalize_rational(numerator, denominator);
    ExactValue::Rational {
        numerator,
        denominator,
    }
}

pub fn normalize_rational(numerator: i64, denominator: i64) -> (i64, i64) {
    assert_ne!(denominator, 0, "rational denominator must be nonzero");
    let sign = if denominator < 0 { -1 } else { 1 };
    let mut a = numerator.abs();
    let mut b = denominator.abs();
    while b != 0 {
        let remainder = a % b;
        a = b;
        b = remainder;
    }
    let divisor = a.max(1);
    (numerator / divisor * sign, denominator.abs() / divisor)
}

pub fn sha256(bytes: &[u8]) -> String {
    use sha2::{Digest, Sha256};
    format!("{:x}", Sha256::digest(bytes))
}

pub fn normalized_prompt(prompt: &str) -> String {
    prompt
        .split_ascii_whitespace()
        .map(str::to_ascii_lowercase)
        .collect::<Vec<_>>()
        .join(" ")
}
