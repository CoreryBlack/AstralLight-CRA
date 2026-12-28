use crate::json::{self, ErrorKind as JsonErrorKind, Value};
use crate::math::{self, MathError, MathErrorKind, Polynomial, Rational};
use std::collections::BTreeMap;

const SCHEMA_VERSION: &str = "cra-math-v1-score/1";
const MAX_ITEMS: usize = 128;
const MAX_STEPS: usize = 64;
const LIMITATIONS: &[&str] = &[
    "All numeric arithmetic is exact over bounded signed rational values with numerator and denominator magnitudes no larger than i128::MAX; overflow returns a limit status.",
    "Polynomial equivalence supports +, -, *, division by a nonzero constant, parentheses, and nonnegative integer powers up to 12; rational functions, radicals, inequalities, and transcendental functions are unsupported.",
    "Finite equation solving is over the real numbers for one variable and degree at most two; quadratic roots must be rational, while irrational exact radicals are unsupported.",
    "Linear-constraint comparison matches unordered affine equations up to nonzero scalar; it is not a general logical-equivalence or linear-system solver.",
    "Unit conversion uses a fixed exact table and does not support offset units, significant-figure policy, or implicit unit inference.",
    "Matrix comparison requires equal rectangular dimensions and compares entries exactly; it does not perform algebraic row/column equivalence.",
    "Step statements are compared independently from final answers; this checker does not prove that one step follows from another.",
];

pub struct Score {
    pub value: Value,
    pub exit_success: bool,
}

pub fn evaluate_request(input: &str) -> Score {
    let root = match json::parse(input) {
        Ok(root) => root,
        Err(error) => {
            return Score {
                value: json_error_result(error.kind, &error.message),
                exit_success: false,
            };
        }
    };
    let result = match request_object(&root) {
        Ok((task, request)) => match task {
            "numeric_equivalence" => eval_text_pair(task, request, TextKind::Numeric),
            "v1_integer_reference" => eval_v1_integer_reference(task, request),
            "polynomial_equivalence" => eval_text_pair(task, request, TextKind::Polynomial),
            "equation_equivalence" => eval_text_pair(task, request, TextKind::Equation),
            "equation_solution_set" => eval_equation_solutions(task, request),
            "polynomial_linear_constraints" => eval_linear_constraints(task, request),
            "unit_conversion" => eval_unit_conversion(task, request),
            "matrix_equivalence" => eval_matrix(task, request),
            "step_check" => eval_steps(task, request),
            _ => Err(format!("unsupported task '{task}'")),
        },
        Err(error) => Err(error),
    };
    match result {
        Ok(value) => Score {
            value,
            exit_success: true,
        },
        Err(error) => Score {
            value: format_error_result(None, "invalid", "valid", "not_detected", &error),
            exit_success: false,
        },
    }
}

pub fn io_error_result(message: &str) -> Value {
    format_error_result(None, "invalid", "not_attempted", "not_detected", message)
}

fn request_object(root: &Value) -> Result<(&str, &BTreeMap<String, Value>), String> {
    let object = root
        .as_object()
        .ok_or_else(|| "request must be a JSON object".to_owned())?;
    if root.get("schema_version").and_then(Value::as_str) != Some(SCHEMA_VERSION) {
        return Err(format!("schema_version must be '{SCHEMA_VERSION}'"));
    }
    let task = object
        .get("task")
        .and_then(Value::as_str)
        .ok_or_else(|| "task must be a string".to_owned())?;
    Ok((task, object))
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum TextKind {
    Numeric,
    Polynomial,
    Equation,
}

fn eval_text_pair(
    task: &str,
    request: &BTreeMap<String, Value>,
    kind: TextKind,
) -> Result<Value, String> {
    validate_fields(
        request,
        &["schema_version", "task", "expected", "submitted"],
    )?;
    let expected = required_string(request, "expected")?;
    let submitted = required_string(request, "submitted")?;
    let score = compare_text(kind, expected, submitted);
    Ok(math_result(task, score, &[]))
}

fn compare_text(kind: TextKind, expected: &str, submitted: &str) -> Subscore {
    let comparison = match kind {
        TextKind::Numeric => math::parse_numeric(expected)
            .and_then(|left| math::parse_numeric(submitted).map(|right| left == right)),
        TextKind::Polynomial => Polynomial::parse(expected)
            .and_then(|left| Polynomial::parse(submitted).map(|right| left == right)),
        TextKind::Equation => math::same_equation(expected, submitted),
    };
    match comparison {
        Ok(correct) => Subscore::completed(correct, "both values parsed and were compared exactly"),
        Err(error) => Subscore::from_error(error),
    }
}

fn eval_v1_integer_reference(
    task: &str,
    request: &BTreeMap<String, Value>,
) -> Result<Value, String> {
    validate_fields(
        request,
        &[
            "schema_version",
            "task",
            "ref",
            "output",
            "output_truncated",
        ],
    )?;
    let reference = required_string(request, "ref")?;
    let output = required_string(request, "output")?;
    let output_truncated = request
        .get("output_truncated")
        .and_then(|value| match value {
            Value::Bool(value) => Some(*value),
            _ => None,
        })
        .ok_or_else(|| "'output_truncated' must be a boolean".to_owned())?;
    let score = if output_truncated {
        Subscore {
            outcome: "unscorable".to_owned(),
            parse_status: "not_attempted",
            truncation_status: "detected",
            reason: "caller marked the candidate output truncated; comparison was not attempted"
                .to_owned(),
        }
    } else {
        match (math::parse_integer(reference), math::parse_integer(output)) {
            (Ok(reference), Ok(output)) => Subscore::completed(
                reference == output,
                "V1 single-integer reference and output compared exactly",
            ),
            (Err(error), _) | (_, Err(error)) => Subscore::from_error(error),
        }
    };
    Ok(math_result(task, score, &[]))
}

fn eval_equation_solutions(task: &str, request: &BTreeMap<String, Value>) -> Result<Value, String> {
    validate_fields(
        request,
        &["schema_version", "task", "expected", "submitted"],
    )?;
    let expected = required_string(request, "expected")?;
    let submitted = required_string(request, "submitted")?;
    let left = math::solve_finite_real_roots(expected);
    let right = math::solve_finite_real_roots(submitted);
    let score = match (left, right) {
        (Ok(left), Ok(right)) => Subscore::completed(
            equal_sets(&left, &right),
            "finite real root sets compared exactly",
        ),
        (Err(error), _) | (_, Err(error)) => Subscore::from_error(error),
    };
    Ok(math_result(task, score, &[LIMITATIONS[2]]))
}

fn eval_linear_constraints(task: &str, request: &BTreeMap<String, Value>) -> Result<Value, String> {
    validate_fields(
        request,
        &["schema_version", "task", "expected", "submitted"],
    )?;
    let expected = required_string_array(request, "expected", MAX_ITEMS)?;
    let submitted = required_string_array(request, "submitted", MAX_ITEMS)?;
    let expected_polys = expected
        .iter()
        .map(|value| math::parse_linear_constraint(value))
        .collect::<Result<Vec<_>, _>>();
    let submitted_polys = submitted
        .iter()
        .map(|value| math::parse_linear_constraint(value))
        .collect::<Result<Vec<_>, _>>();
    let score = match (expected_polys, submitted_polys) {
        (Ok(expected), Ok(submitted)) => {
            let matching = (|| -> Result<bool, MathError> {
                if expected.len() != submitted.len() {
                    return Ok(false);
                }
                let mut matched = vec![false; submitted.len()];
                for expected_constraint in &expected {
                    let mut found = false;
                    for (index, candidate) in submitted.iter().enumerate() {
                        if !matched[index]
                            && math::proportional_constraints(expected_constraint, candidate)?
                        {
                            matched[index] = true;
                            found = true;
                            break;
                        }
                    }
                    if !found {
                        return Ok(false);
                    }
                }
                Ok(true)
            })();
            match matching {
                Ok(correct) => Subscore::completed(
                    correct,
                    "affine constraints matched as an unordered multiset up to nonzero scaling",
                ),
                Err(error) => Subscore::from_error(error),
            }
        }
        (Err(error), _) | (_, Err(error)) => Subscore::from_error(error),
    };
    Ok(math_result(task, score, &[LIMITATIONS[3]]))
}

fn eval_unit_conversion(task: &str, request: &BTreeMap<String, Value>) -> Result<Value, String> {
    validate_fields(
        request,
        &["schema_version", "task", "expected", "submitted"],
    )?;
    let expected = required_object(request, "expected")?;
    let submitted = required_object(request, "submitted")?;
    validate_fields(expected, &["value", "unit"])?;
    validate_fields(submitted, &["value", "unit"])?;
    let expected_value = required_string(expected, "value")?;
    let expected_unit = required_string(expected, "unit")?;
    let submitted_value = required_string(submitted, "value")?;
    let submitted_unit = required_string(submitted, "unit")?;
    let left = quantity_base(expected_value, expected_unit);
    let right = quantity_base(submitted_value, submitted_unit);
    let score = match (left, right) {
        (Ok((left_dimension, left)), Ok((right_dimension, right))) => Subscore::completed(
            left_dimension == right_dimension && left == right,
            "amounts converted to exact base-unit rationals",
        ),
        (Err(error), _) | (_, Err(error)) => Subscore::from_error(error),
    };
    Ok(math_result(task, score, &[LIMITATIONS[4]]))
}

fn quantity_base(value: &str, unit: &str) -> Result<(&'static str, Rational), MathError> {
    let amount = math::parse_numeric(value)?;
    let (dimension, scale) = unit_definition(unit).ok_or_else(|| MathError {
        kind: MathErrorKind::Unsupported,
        message: format!("unit '{unit}' is not in the exact conversion table"),
    })?;
    Ok((dimension, amount.mul(scale)?))
}

fn unit_definition(unit: &str) -> Option<(&'static str, Rational)> {
    let (dimension, numerator, denominator) = match unit {
        "m" => ("length", 1, 1),
        "km" => ("length", 1_000, 1),
        "cm" => ("length", 1, 100),
        "mm" => ("length", 1, 1_000),
        "in" => ("length", 127, 5_000),
        "ft" => ("length", 381, 1_250),
        "kg" => ("mass", 1, 1),
        "g" => ("mass", 1, 1_000),
        "mg" => ("mass", 1, 1_000_000),
        "lb" => ("mass", 45_359_237, 100_000_000),
        "s" => ("time", 1, 1),
        "ms" => ("time", 1, 1_000),
        "min" => ("time", 60, 1),
        "h" => ("time", 3_600, 1),
        "L" => ("volume", 1, 1),
        "mL" => ("volume", 1, 1_000),
        "m2" => ("area", 1, 1),
        "cm2" => ("area", 1, 10_000),
        "mm2" => ("area", 1, 1_000_000),
        _ => return None,
    };
    Rational::new(numerator, denominator)
        .ok()
        .map(|scale| (dimension, scale))
}

fn eval_matrix(task: &str, request: &BTreeMap<String, Value>) -> Result<Value, String> {
    validate_fields(
        request,
        &["schema_version", "task", "expected", "submitted"],
    )?;
    let expected = required_matrix(request, "expected")?;
    let submitted = required_matrix(request, "submitted")?;
    let left = parse_matrix(&expected);
    let right = parse_matrix(&submitted);
    let score = match (left, right) {
        (Ok(left), Ok(right)) => Subscore::completed(
            left == right,
            "rectangular matrix shapes and rational entries compared exactly",
        ),
        (Err(error), _) | (_, Err(error)) => Subscore::from_error(error),
    };
    Ok(math_result(task, score, &[LIMITATIONS[5]]))
}

fn parse_matrix(rows: &[Vec<String>]) -> Result<Vec<Vec<Rational>>, MathError> {
    if rows.is_empty() || rows.len() > 16 {
        return Err(MathError {
            kind: MathErrorKind::Limit,
            message: "matrix row count must be between 1 and 16".to_owned(),
        });
    }
    if rows[0].is_empty() || rows[0].len() > 16 {
        return Err(MathError {
            kind: MathErrorKind::Limit,
            message: "matrix column count must be between 1 and 16".to_owned(),
        });
    }
    let columns = rows[0].len();
    if rows.iter().any(|row| row.len() != columns) {
        return Err(MathError {
            kind: MathErrorKind::Invalid,
            message: "matrix rows must have equal lengths".to_owned(),
        });
    }
    rows.iter()
        .map(|row| row.iter().map(|value| math::parse_numeric(value)).collect())
        .collect()
}

fn eval_steps(task: &str, request: &BTreeMap<String, Value>) -> Result<Value, String> {
    validate_fields(
        request,
        &[
            "schema_version",
            "task",
            "expected_steps",
            "submitted_steps",
            "expected_final_answer",
            "submitted_final_answer",
        ],
    )?;
    let expected_steps = required_step_array(request, "expected_steps")?;
    let submitted_steps = required_step_array(request, "submitted_steps")?;
    let mut step_results = Vec::new();
    let mut step_outcomes = Vec::new();
    let count = expected_steps.len().max(submitted_steps.len());
    for index in 0..count {
        let expected = expected_steps.get(index);
        let submitted = submitted_steps.get(index);
        let score = match (expected, submitted) {
            (Some(expected), Some(submitted)) if expected.kind == submitted.kind => {
                compare_text(expected.kind, &expected.value, &submitted.value)
            }
            (Some(_), Some(_)) => Subscore::completed(false, "step statement kinds differ"),
            _ => Subscore::completed(false, "step count differs"),
        };
        step_outcomes.push(score.outcome.clone());
        step_results.push(subscore_json(Some(index), score));
    }
    let expected_final = required_step(request, "expected_final_answer")?;
    let submitted_final = required_step(request, "submitted_final_answer")?;
    let final_score = compare_text(
        expected_final.kind,
        &expected_final.value,
        &submitted_final.value,
    );
    let steps_outcome = aggregate_outcomes(&step_outcomes);
    let top = object([
        ("schema_version", Value::string(SCHEMA_VERSION)),
        ("task", Value::string(task)),
        ("format_status", Value::string("valid")),
        ("parse_status", Value::string("valid")),
        ("truncation_status", Value::string("not_detected")),
        ("step_outcome", Value::string(steps_outcome)),
        ("steps", Value::array(step_results)),
        ("final_answer", subscore_json(None, final_score)),
        (
            "limitations",
            string_array(&[LIMITATIONS[1], LIMITATIONS[6]]),
        ),
    ]);
    Ok(top)
}

#[derive(Clone)]
struct Step {
    kind: TextKind,
    value: String,
}

fn required_step_array(request: &BTreeMap<String, Value>, key: &str) -> Result<Vec<Step>, String> {
    let array = request
        .get(key)
        .and_then(Value::as_array)
        .ok_or_else(|| format!("'{key}' must be an array"))?;
    if array.is_empty() {
        return Err(format!("'{key}' must contain at least one step"));
    }
    if array.len() > MAX_STEPS {
        return Err(format!("'{key}' exceeds {MAX_STEPS} steps"));
    }
    array
        .iter()
        .enumerate()
        .map(|(index, value)| parse_step(value, &format!("{key}[{index}]")))
        .collect()
}

fn required_step(request: &BTreeMap<String, Value>, key: &str) -> Result<Step, String> {
    parse_step(
        request
            .get(key)
            .ok_or_else(|| format!("missing required field '{key}'"))?,
        key,
    )
}

fn parse_step(value: &Value, path: &str) -> Result<Step, String> {
    let object = value
        .as_object()
        .ok_or_else(|| format!("'{path}' must be an object"))?;
    validate_fields(object, &["kind", "value"])?;
    let kind = match required_string(object, "kind")? {
        "expression" => TextKind::Polynomial,
        "numeric" => TextKind::Numeric,
        "equation" => TextKind::Equation,
        other => return Err(format!("'{path}.kind' has unsupported value '{other}'")),
    };
    Ok(Step {
        kind,
        value: required_string(object, "value")?.to_owned(),
    })
}

fn math_result(task: &str, score: Subscore, limitations: &[&str]) -> Value {
    object([
        ("schema_version", Value::string(SCHEMA_VERSION)),
        ("task", Value::string(task)),
        ("format_status", Value::string("valid")),
        ("parse_status", Value::string(score.parse_status)),
        ("truncation_status", Value::string(score.truncation_status)),
        ("outcome", Value::string(score.outcome)),
        ("reason", Value::string(score.reason)),
        ("limitations", string_array(limitations)),
    ])
}

struct Subscore {
    outcome: String,
    parse_status: &'static str,
    truncation_status: &'static str,
    reason: String,
}

impl Subscore {
    fn completed(correct: bool, reason: &str) -> Self {
        Self {
            outcome: if correct { "correct" } else { "incorrect" }.to_owned(),
            parse_status: "valid",
            truncation_status: "not_detected",
            reason: reason.to_owned(),
        }
    }

    fn from_error(error: MathError) -> Self {
        let (outcome, parse_status, truncation_status) = match error.kind {
            MathErrorKind::Invalid => ("unscorable", "invalid", "not_detected"),
            MathErrorKind::Truncated => ("unscorable", "truncated", "detected"),
            MathErrorKind::Unsupported => ("unsupported", "unsupported", "not_detected"),
            MathErrorKind::Limit => ("unsupported", "limit", "not_detected"),
        };
        Self {
            outcome: outcome.to_owned(),
            parse_status,
            truncation_status,
            reason: error.message,
        }
    }
}

fn subscore_json(index: Option<usize>, score: Subscore) -> Value {
    let mut entries = vec![
        ("format_status".to_owned(), Value::string("valid")),
        ("parse_status".to_owned(), Value::string(score.parse_status)),
        (
            "truncation_status".to_owned(),
            Value::string(score.truncation_status),
        ),
        ("outcome".to_owned(), Value::string(score.outcome)),
        ("reason".to_owned(), Value::string(score.reason)),
    ];
    if let Some(index) = index {
        entries.push(("index".to_owned(), Value::Number(index.to_string())));
    }
    Value::object(entries)
}

fn aggregate_outcomes(outcomes: &[String]) -> &'static str {
    if outcomes.iter().all(|outcome| outcome == "correct") {
        "correct"
    } else if outcomes.iter().any(|outcome| outcome == "incorrect") {
        "incorrect"
    } else if outcomes.iter().any(|outcome| outcome == "unsupported") {
        "unsupported"
    } else {
        "unscorable"
    }
}

fn equal_sets(left: &[Rational], right: &[Rational]) -> bool {
    left.len() == right.len() && left.iter().all(|value| right.contains(value))
}

fn required_string<'a>(object: &'a BTreeMap<String, Value>, key: &str) -> Result<&'a str, String> {
    object
        .get(key)
        .and_then(Value::as_str)
        .ok_or_else(|| format!("'{key}' must be a string"))
}

fn required_object<'a>(
    object: &'a BTreeMap<String, Value>,
    key: &str,
) -> Result<&'a BTreeMap<String, Value>, String> {
    object
        .get(key)
        .and_then(Value::as_object)
        .ok_or_else(|| format!("'{key}' must be an object"))
}

fn required_string_array(
    object: &BTreeMap<String, Value>,
    key: &str,
    limit: usize,
) -> Result<Vec<String>, String> {
    let array = object
        .get(key)
        .and_then(Value::as_array)
        .ok_or_else(|| format!("'{key}' must be an array"))?;
    if array.len() > limit {
        return Err(format!("'{key}' exceeds {limit} items"));
    }
    array
        .iter()
        .enumerate()
        .map(|(index, item)| {
            item.as_str()
                .map(str::to_owned)
                .ok_or_else(|| format!("'{key}[{index}]' must be a string"))
        })
        .collect()
}

fn required_matrix(
    object: &BTreeMap<String, Value>,
    key: &str,
) -> Result<Vec<Vec<String>>, String> {
    let rows = object
        .get(key)
        .and_then(Value::as_array)
        .ok_or_else(|| format!("'{key}' must be an array of rows"))?;
    if rows.len() > 16 {
        return Err(format!("'{key}' exceeds 16 rows"));
    }
    rows.iter()
        .enumerate()
        .map(|(row_index, row)| {
            let cells = row
                .as_array()
                .ok_or_else(|| format!("'{key}[{row_index}]' must be an array"))?;
            if cells.len() > 16 {
                return Err(format!("'{key}[{row_index}]' exceeds 16 columns"));
            }
            cells
                .iter()
                .enumerate()
                .map(|(column_index, cell)| {
                    cell.as_str().map(str::to_owned).ok_or_else(|| {
                        format!("'{key}[{row_index}][{column_index}]' must be a string")
                    })
                })
                .collect()
        })
        .collect()
}

fn validate_fields(object: &BTreeMap<String, Value>, allowed: &[&str]) -> Result<(), String> {
    if let Some(key) = object.keys().find(|key| !allowed.contains(&key.as_str())) {
        return Err(format!("unknown field '{key}'"));
    }
    for key in allowed {
        if !object.contains_key(*key) {
            return Err(format!("missing required field '{key}'"));
        }
    }
    Ok(())
}

fn string_array(values: &[&str]) -> Value {
    Value::array(values.iter().map(|value| Value::string(*value)))
}

fn object<const N: usize>(entries: [(&str, Value); N]) -> Value {
    Value::object(
        entries
            .into_iter()
            .map(|(key, value)| (key.to_owned(), value)),
    )
}

fn format_error_result(
    task: Option<&str>,
    format: &str,
    parse: &str,
    truncation: &str,
    message: &str,
) -> Value {
    let task = task.map(Value::string).unwrap_or(Value::Null);
    object([
        ("schema_version", Value::string(SCHEMA_VERSION)),
        ("task", task),
        ("format_status", Value::string(format)),
        ("parse_status", Value::string(parse)),
        ("truncation_status", Value::string(truncation)),
        ("outcome", Value::string("unscorable")),
        ("reason", Value::string(message)),
        ("limitations", Value::array(Vec::<Value>::new())),
    ])
}

fn json_error_result(kind: JsonErrorKind, message: &str) -> Value {
    let (parse, truncation) = match kind {
        JsonErrorKind::Invalid => ("invalid", "not_detected"),
        JsonErrorKind::Truncated => ("truncated", "detected"),
        JsonErrorKind::Limit => ("limit", "not_detected"),
    };
    format_error_result(None, "invalid", parse, truncation, message)
}

#[cfg(test)]
mod tests {
    use super::{JsonErrorKind, evaluate_request, json_error_result};
    use crate::json::{Value, parse};
    use std::collections::BTreeMap;

    fn request(task: &str, fields: &[(&str, Value)]) -> String {
        let mut object = BTreeMap::new();
        object.insert(
            "schema_version".to_owned(),
            Value::string("cra-math-v1-score/1"),
        );
        object.insert("task".to_owned(), Value::string(task));
        for (key, value) in fields {
            object.insert((*key).to_owned(), value.clone());
        }
        crate::json::stringify(&Value::Object(object))
    }

    fn text_pair(task: &str, expected: &str, submitted: &str) -> String {
        request(
            task,
            &[
                ("expected", Value::string(expected)),
                ("submitted", Value::string(submitted)),
            ],
        )
    }

    fn field<'a>(result: &'a Value, name: &str) -> &'a str {
        result.get(name).and_then(Value::as_str).unwrap()
    }

    #[test]
    fn exact_decimal_and_rational_equivalence_accepts_and_rejects_false_matches() {
        let positive = evaluate_request(&text_pair("numeric_equivalence", "0.1 + 0.2", "3/10"));
        assert_eq!(field(&positive.value, "outcome"), "correct");
        let adversarial = evaluate_request(&text_pair(
            "numeric_equivalence",
            "0.1 + 0.2",
            "0.30000000000000004",
        ));
        assert_eq!(field(&adversarial.value, "outcome"), "incorrect");
    }

    #[test]
    fn polynomial_equivalence_expands_bounded_symbolic_products() {
        let positive = evaluate_request(&text_pair(
            "polynomial_equivalence",
            "(x + 1)^2",
            "x^2 + 2x + 1",
        ));
        assert_eq!(field(&positive.value, "outcome"), "correct");
        let false_match = evaluate_request(&text_pair("polynomial_equivalence", "x^2", "x"));
        assert_eq!(field(&false_match.value, "outcome"), "incorrect");
        let unsupported = evaluate_request(&text_pair("polynomial_equivalence", "1/x", "x^-1"));
        assert_eq!(field(&unsupported.value, "outcome"), "unsupported");
    }

    #[test]
    fn equation_solution_sets_compare_exact_roots_not_surface_text() {
        let positive = evaluate_request(&text_pair(
            "equation_solution_set",
            "x^2 - 1 = 0",
            "(x - 1)(x + 1) = 0",
        ));
        assert_eq!(field(&positive.value, "outcome"), "correct");
        let false_match = evaluate_request(&text_pair(
            "equation_solution_set",
            "x^2 - 1 = 0",
            "x - 1 = 0",
        ));
        assert_eq!(field(&false_match.value, "outcome"), "incorrect");
        let limited = evaluate_request(&text_pair(
            "equation_solution_set",
            "x^2 - 2 = 0",
            "x^2 - 2 = 0",
        ));
        assert_eq!(field(&limited.value, "outcome"), "unsupported");
    }

    #[test]
    fn affine_constraints_match_order_independent_and_scaled_forms() {
        let input = request(
            "polynomial_linear_constraints",
            &[
                (
                    "expected",
                    Value::array([Value::string("x + y = 3"), Value::string("x - y = 1")]),
                ),
                (
                    "submitted",
                    Value::array([Value::string("2x - 2y = 2"), Value::string("3x + 3y = 9")]),
                ),
            ],
        );
        let result = evaluate_request(&input);
        assert_eq!(field(&result.value, "outcome"), "correct");
        let nonlinear = request(
            "polynomial_linear_constraints",
            &[
                ("expected", Value::array([Value::string("x^2 = 1")])),
                ("submitted", Value::array([Value::string("x^2 = 1")])),
            ],
        );
        assert_eq!(
            field(&evaluate_request(&nonlinear).value, "outcome"),
            "unsupported"
        );
    }

    #[test]
    fn exact_units_and_matrix_shapes_are_checked() {
        let units = request(
            "unit_conversion",
            &[
                (
                    "expected",
                    Value::object([
                        ("value".to_owned(), Value::string("1")),
                        ("unit".to_owned(), Value::string("in")),
                    ]),
                ),
                (
                    "submitted",
                    Value::object([
                        ("value".to_owned(), Value::string("2.54")),
                        ("unit".to_owned(), Value::string("cm")),
                    ]),
                ),
            ],
        );
        assert_eq!(field(&evaluate_request(&units).value, "outcome"), "correct");
        let matrix = request(
            "matrix_equivalence",
            &[
                (
                    "expected",
                    Value::array([Value::array([Value::string("1/2"), Value::string("2")])]),
                ),
                (
                    "submitted",
                    Value::array([Value::array([Value::string("0.5"), Value::string("2")])]),
                ),
            ],
        );
        assert_eq!(
            field(&evaluate_request(&matrix).value, "outcome"),
            "correct"
        );
        let shape = request(
            "matrix_equivalence",
            &[
                (
                    "expected",
                    Value::array([Value::array([Value::string("1"), Value::string("2")])]),
                ),
                (
                    "submitted",
                    Value::array([Value::array([Value::string("1")])]),
                ),
            ],
        );
        assert_eq!(
            field(&evaluate_request(&shape).value, "outcome"),
            "incorrect"
        );
    }

    #[test]
    fn step_outcome_and_final_answer_are_separate_with_parse_truncation_status() {
        let positive: Value = parse(include_str!("../../../../../experiments/data-specialist/cra-math-v1/scoring/fixtures/step-positive.json")).unwrap();
        let negative: Value = parse(include_str!("../../../../../experiments/data-specialist/cra-math-v1/scoring/fixtures/step-negative.json")).unwrap();
        let positive_result = evaluate_request(&crate::json::stringify(&positive));
        assert_eq!(field(&positive_result.value, "step_outcome"), "correct");
        assert_eq!(
            field(
                positive_result.value.get("final_answer").unwrap(),
                "outcome"
            ),
            "correct"
        );
        let negative_result = evaluate_request(&crate::json::stringify(&negative));
        assert_eq!(field(&negative_result.value, "step_outcome"), "incorrect");
        assert_eq!(
            field(
                negative_result.value.get("final_answer").unwrap(),
                "outcome"
            ),
            "incorrect"
        );
        let truncated = evaluate_request(&text_pair("numeric_equivalence", "1", "1 +"));
        assert_eq!(field(&truncated.value, "parse_status"), "truncated");
        assert_eq!(field(&truncated.value, "truncation_status"), "detected");
    }

    #[test]
    fn v1_integer_adapter_keeps_reference_scorer_side_and_honors_explicit_truncation() {
        let positive: Value = parse(include_str!("../../../../../experiments/data-specialist/cra-math-v1/scoring/fixtures/v1-integer-positive.json")).unwrap();
        let negative: Value = parse(include_str!("../../../../../experiments/data-specialist/cra-math-v1/scoring/fixtures/v1-integer-negative.json")).unwrap();
        let truncated: Value = parse(include_str!("../../../../../experiments/data-specialist/cra-math-v1/scoring/fixtures/v1-integer-truncated.json")).unwrap();
        assert_eq!(
            field(
                &evaluate_request(&crate::json::stringify(&positive)).value,
                "outcome"
            ),
            "correct"
        );
        assert_eq!(
            field(
                &evaluate_request(&crate::json::stringify(&negative)).value,
                "outcome"
            ),
            "incorrect"
        );
        let truncated_result = evaluate_request(&crate::json::stringify(&truncated));
        assert_eq!(field(&truncated_result.value, "outcome"), "unscorable");
        assert_eq!(
            field(&truncated_result.value, "parse_status"),
            "not_attempted"
        );
        assert_eq!(
            field(&truncated_result.value, "truncation_status"),
            "detected"
        );
        let decimal = request(
            "v1_integer_reference",
            &[
                ("ref", Value::string("42")),
                ("output", Value::string("42.0")),
                ("output_truncated", Value::Bool(false)),
            ],
        );
        assert_eq!(
            field(&evaluate_request(&decimal).value, "parse_status"),
            "invalid"
        );
    }

    #[test]
    fn malformed_format_and_truncated_json_are_distinct() {
        let format = evaluate_request(
            r#"{"schema_version":"cra-math-v1-score/1","task":"numeric_equivalence","expected":"1","submitted":"1","extra":true}"#,
        );
        assert_eq!(field(&format.value, "format_status"), "invalid");
        let error = json_error_result(JsonErrorKind::Truncated, "unterminated object");
        assert_eq!(field(&error, "parse_status"), "truncated");
        assert_eq!(field(&error, "truncation_status"), "detected");
    }

    #[test]
    fn schema_artifact_is_valid_json() {
        let schema = include_str!("schema.json");
        assert!(parse(schema).is_ok());
    }
}
