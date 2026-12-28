#![forbid(unsafe_code)]

use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use std::collections::{BTreeMap, BTreeSet};
use std::fs::{self, File};
use std::io::{BufWriter, Write};
use std::path::Path;

type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;

struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }
    fn range(&mut self, low: i64, high: i64) -> i64 {
        low + (self.next() % (high - low + 1) as u64) as i64
    }
}

fn sha(text: &str) -> String {
    format!("{:x}", Sha256::digest(text.as_bytes()))
}

#[derive(Clone)]
struct Step {
    expression: String,
    result: i64,
    primitive: &'static str,
    inputs: Vec<(String, i64)>,
    error_correction: bool,
}

struct Doc {
    id: String,
    kind: &'static str,
    split: &'static str,
    problem: String,
    steps: Vec<Step>,
    answer: i64,
    given: BTreeMap<String, i64>,
    bindings: Vec<(String, i64)>,
    error_statement: Option<i64>,
    difficulty: Vec<&'static str>,
}

impl Doc {
    fn render(&self) -> String {
        let mut text = String::new();
        text.push_str("Problem: ");
        text.push_str(&self.problem);
        text.push_str("\nSolution:\n");
        for step in &self.steps {
            text.push_str(&format!("{} = {}.\n", step.expression, step.result));
        }
        text.push_str(&format!("Answer: {}", self.answer));
        text
    }

    fn signature(&self) -> Value {
        let primitives = self
            .steps
            .iter()
            .map(|step| step.primitive)
            .collect::<Vec<_>>();
        let input_width = self
            .given
            .values()
            .map(|value| digits(*value))
            .max()
            .unwrap_or(1);
        let output_width = self
            .steps
            .iter()
            .map(|step| digits(step.result))
            .max()
            .unwrap_or(1);
        let sign = self
            .given
            .values()
            .chain(self.steps.iter().map(|s| &s.result))
            .any(|value| *value < 0);
        let carries = self
            .steps
            .iter()
            .any(|step| step.primitive == "MUL" && step.result.abs() >= 100);
        let zero = self
            .given
            .values()
            .chain(self.steps.iter().map(|s| &s.result))
            .any(|value| *value == 0);
        let numeric_structure = json!([
            self.kind,
            self.steps.len(),
            input_width,
            output_width,
            carries,
            sign,
            zero
        ]);
        let structure = json!([
            self.kind,
            primitives.clone(),
            self.steps.len(),
            input_width,
            output_width,
            carries,
            sign
        ]);
        json!({
            "type": self.kind, "primitive_ids": primitives, "operation_structure": self.kind,
            "operand_width": input_width, "result_width": output_width,
            "carry_pattern": if carries { "present" } else { "none" },
            "sign_pattern": if sign { "mixed" } else { "nonnegative" },
            "execution_signature": sha(&serde_json::to_string(&structure).unwrap_or_default()),
            "numeric_signature": sha(&serde_json::to_string(&numeric_structure).unwrap_or_default()),
            "tokenizer_pattern": "byte-bpe-v1-leading-space",
            "difficulty": self.difficulty,
        })
    }
}

fn digits(value: i64) -> usize {
    value.abs().to_string().len()
}

fn number_present(text: &str, value: i64) -> bool {
    if value < 0 {
        return text.contains(&value.to_string());
    }
    let target = value.to_string();
    text.split(|c: char| !c.is_ascii_digit())
        .any(|part| part == target)
}

fn step(
    expression: String,
    result: i64,
    primitive: &'static str,
    inputs: Vec<(String, i64)>,
) -> Step {
    Step {
        expression,
        result,
        primitive,
        inputs,
        error_correction: false,
    }
}

fn type_a(rng: &mut Rng, index: usize, split: &'static str, wide: bool) -> Doc {
    let mut given = BTreeMap::new();
    if wide {
        let a = rng.range(10_000, 99_999);
        let b = rng.range(1_000, 9_999);
        let result = a * b;
        given.insert("a".to_string(), a);
        given.insert("b".to_string(), b);
        return Doc {
            id: format!("hve-{split}-a-{index:05}"),
            kind: "A-wide-multiply",
            split,
            problem: format!("Calculate {a} × {b}."),
            steps: vec![step(
                format!("{a} × {b}"),
                result,
                "MUL",
                vec![("a".into(), a), ("b".into(), b)],
            )],
            answer: result,
            given,
            bindings: vec![("a".into(), a), ("b".into(), b)],
            error_statement: None,
            difficulty: vec!["ood-width", "five-digit-operand"],
        };
    }
    let class = (index / 8) % 8;
    let (kind, problem, expression, result, primitive, inputs): (
        &'static str,
        String,
        String,
        i64,
        &'static str,
        Vec<(String, i64)>,
    ) = match class {
        0 => {
            let a = rng.range(7, 19);
            let b = rng.range(7, 19);
            (
                "A-small-multiply",
                format!("Calculate {a} × {b}."),
                format!("{a} × {b}"),
                a * b,
                "MUL",
                vec![("a".into(), a), ("b".into(), b)],
            )
        }
        1 => {
            let a = rng.range(23, 99);
            let b = rng.range(13, 99);
            (
                "A-multiply",
                format!("Calculate {a} × {b}."),
                format!("{a} × {b}"),
                a * b,
                "MUL",
                vec![("a".into(), a), ("b".into(), b)],
            )
        }
        2 => {
            let a = rng.range(90, 999);
            let b = rng.range(90, 999);
            (
                "A-large-multiply",
                format!("Calculate {a} × {b}."),
                format!("{a} × {b}"),
                a * b,
                "MUL",
                vec![("a".into(), a), ("b".into(), b)],
            )
        }
        3 => {
            let b = rng.range(2, 99);
            let quotient = rng.range(2, 99);
            let a = b * quotient;
            (
                "A-division",
                format!("Calculate {a} ÷ {b}."),
                format!("{a} ÷ {b}"),
                quotient,
                "DIV",
                vec![("a".into(), a), ("b".into(), b)],
            )
        }
        4 => {
            let a = rng.range(100, 9_999);
            let b = rng.range(2, 99);
            (
                "A-modulo",
                format!("Calculate {a} mod {b}."),
                format!("{a} mod {b}"),
                a % b,
                "MOD",
                vec![("a".into(), a), ("b".into(), b)],
            )
        }
        5 => {
            let a = -rng.range(12, 500);
            let b = rng.range(12, 500);
            (
                "A-negative-multiply",
                format!("Calculate {a} × {b}."),
                format!("{a} × {b}"),
                a * b,
                "MUL",
                vec![("a".into(), a), ("b".into(), b)],
            )
        }
        6 => {
            let a = rng.range(1_000, 9_999);
            let b = rng.range(100, 999);
            (
                "A-wide-multiply",
                format!("Calculate {a} × {b}."),
                format!("{a} × {b}"),
                a * b,
                "MUL",
                vec![("a".into(), a), ("b".into(), b)],
            )
        }
        _ => {
            let a = rng.range(2, 300);
            (
                "A-power",
                format!("Calculate {a}^2."),
                format!("{a}^2"),
                a * a,
                "POW",
                vec![("a".into(), a)],
            )
        }
    };
    for (name, value) in &inputs {
        given.insert(name.clone(), *value);
    }
    let bindings = inputs.clone();
    Doc {
        id: format!("hve-{split}-a-{index:05}"),
        kind,
        split,
        problem,
        steps: vec![step(expression, result, primitive, inputs)],
        answer: result,
        given,
        bindings,
        error_statement: None,
        difficulty: match class {
            0 => vec!["small-operands"],
            1 => vec!["two-digit"],
            2 => vec!["three-digit"],
            3 => vec!["exact-division"],
            4 => vec!["modulo"],
            5 => vec!["negative"],
            6 => vec!["four-digit"],
            _ => vec!["square"],
        },
    }
}

fn type_b(rng: &mut Rng, index: usize, split: &'static str, wide: bool) -> Doc {
    let (x, y) = if wide {
        (rng.range(100, 999), rng.range(100, 999))
    } else {
        (rng.range(2, 200), rng.range(2, 200))
    };
    let x2 = x * x;
    let y2 = y * y;
    let answer = x2 + y2;
    let mut given = BTreeMap::new();
    given.insert("x".into(), x);
    given.insert("y".into(), y);
    Doc {
        id: format!("hve-{split}-b-{index:05}"),
        kind: "B-primitive-squares",
        split,
        problem: format!("Given x = {x} and y = {y}, evaluate x^2 + y^2."),
        steps: vec![
            step(format!("{x}^2"), x2, "POW", vec![("x".into(), x)]),
            step(format!("{y}^2"), y2, "POW", vec![("y".into(), y)]),
            step(
                format!("{x2} + {y2}"),
                answer,
                "ADD",
                vec![("x^2".into(), x2), ("y^2".into(), y2)],
            ),
        ],
        answer,
        given,
        bindings: vec![("x".into(), x), ("y".into(), y)],
        error_statement: None,
        difficulty: vec!["two-primitive", "intermediate-state"],
    }
}

fn type_c(rng: &mut Rng, index: usize, split: &'static str) -> Doc {
    let x = rng.range(2, 200);
    let y = rng.range(2, 200);
    let s = x + y;
    let p = x * y;
    let answer = s * s - 2 * p;
    let mut given = BTreeMap::new();
    given.insert("s".into(), s);
    given.insert("p".into(), p);
    Doc {
        id: format!("hve-{split}-c-{index:05}"),
        kind: "C-formula-instantiation",
        split,
        problem: format!("Given a + b = {s} and a*b = {p}, evaluate (a + b)^2 - 2ab."),
        steps: vec![
            step(format!("{s}^2"), s * s, "POW", vec![("s".into(), s)]),
            step(format!("2 × {p}"), 2 * p, "MUL", vec![("p".into(), p)]),
            step(
                format!("{} - {}", s * s, 2 * p),
                answer,
                "SUB",
                vec![("s^2".into(), s * s), ("2p".into(), 2 * p)],
            ),
        ],
        answer,
        given,
        bindings: vec![("s".into(), s), ("p".into(), p)],
        error_statement: None,
        difficulty: vec!["formula", "variable-binding", "three-step"],
    }
}

fn type_d(rng: &mut Rng, index: usize, split: &'static str) -> Doc {
    let x = rng.range(2, 300);
    let y = rng.range(2, 300);
    let x2 = x * x;
    let y2 = y * y;
    let answer = x2 + y2;
    let mut given = BTreeMap::new();
    given.insert("x^2".into(), x2);
    given.insert("y^2".into(), y2);
    Doc {
        id: format!("hve-{split}-d-{index:05}"),
        kind: "D-intermediate-state",
        split,
        problem: format!(
            "Current state: x^2 = {x2} and y^2 = {y2}. Next operation: compute x^2 + y^2. The unrelated value 997 is ignored."
        ),
        steps: vec![step(
            format!("{x2} + {y2}"),
            answer,
            "ADD",
            vec![("x^2".into(), x2), ("y^2".into(), y2)],
        )],
        answer,
        given,
        bindings: vec![],
        error_statement: None,
        difficulty: vec!["state-input", "single-step"],
    }
}

fn type_e(rng: &mut Rng, index: usize, split: &'static str, depth: usize) -> Doc {
    let x = rng.range(3, 200);
    let y = rng.range(3, 200);
    let mut state = BTreeMap::new();
    state.insert("x".into(), x);
    state.insert("y".into(), y);
    let mut steps = Vec::new();
    let mut operations = Vec::new();
    let mut current = x + y;
    operations.push("x+y".to_string());
    steps.push(step(
        format!("{x} + {y}"),
        current,
        "ADD",
        vec![("x".into(), x), ("y".into(), y)],
    ));
    let a = current;
    current *= 3;
    operations.push("×3".to_string());
    steps.push(step(
        format!("{} × 3", a),
        current,
        "MUL",
        vec![("a".into(), a), ("3".into(), 3)],
    ));
    let b = current;
    current -= x;
    operations.push("-x".to_string());
    steps.push(step(
        format!("{} - {}", b, x),
        current,
        "SUB",
        vec![("b".into(), b), ("x".into(), x)],
    ));
    for step_index in 3..depth {
        let before = current;
        match rng.range(0, 1) {
            0 => {
                current += y;
                operations.push("+y".to_string());
                steps.push(step(
                    format!("{} + {}", before, y),
                    current,
                    "ADD",
                    vec![(format!("p{step_index}"), before), ("y".into(), y)],
                ));
            }
            _ => {
                current -= x;
                operations.push("-x".to_string());
                steps.push(step(
                    format!("{} - {}", before, x),
                    current,
                    "SUB",
                    vec![(format!("p{step_index}"), before), ("x".into(), x)],
                ));
            }
        }
    }
    Doc {
        id: format!("hve-{split}-e-{index:05}"),
        kind: if depth >= 6 {
            "E-deep-chain"
        } else {
            "E-state-chain"
        },
        split,
        problem: format!(
            "Initial state: x = {x}, y = {y}. Operation chain (apply each operation to the previous result): {}. Report the final value.",
            operations.join("; ")
        ),
        steps,
        answer: current,
        given: state,
        bindings: vec![("x".into(), x), ("y".into(), y)],
        error_statement: None,
        difficulty: if depth >= 32 {
            vec!["thirty-two-step", "deep-dependency"]
        } else if depth >= 16 {
            vec!["sixteen-step", "deep-dependency"]
        } else if depth >= 8 {
            vec!["eight-step", "deep-dependency"]
        } else if depth >= 5 {
            vec!["five-step", "deep-dependency"]
        } else {
            vec!["three-step"]
        },
    }
}

fn type_f(rng: &mut Rng, index: usize, split: &'static str) -> Doc {
    let values = [rng.range(10, 300), rng.range(10, 300), rng.range(10, 300)];
    let names = ["p", "q", "r"];
    let order = match index % 3 {
        0 => [0usize, 1, 2],
        1 => [2, 0, 1],
        _ => [1, 2, 0],
    };
    let first = values[order[0]];
    let second = values[order[1]];
    let third = values[order[2]];
    let sum = first + second;
    let answer = sum - third;
    let mut given = BTreeMap::new();
    for (name, value) in names.iter().zip(values.iter()) {
        given.insert((*name).to_string(), *value);
    }
    let mut bindings = Vec::new();
    for (name, value) in names.iter().zip(values.iter()) {
        bindings.push(((*name).to_string(), *value));
    }
    Doc {
        id: format!("hve-{split}-f-{index:05}"),
        kind: "F-variable-binding",
        split,
        problem: format!(
            "Let {} = {}, {} = {}, {} = {}. Also z = 777 is unused. Compute ({6} + {7}) - {8}. The similar formula ({6} - {7}) + {8} is not requested; do not apply division.",
            names[0],
            values[0],
            names[1],
            values[1],
            names[2],
            values[2],
            names[order[0]],
            names[order[1]],
            names[order[2]]
        ),
        steps: vec![
            step(
                format!("{} + {}", first, second),
                sum,
                "ADD",
                vec![
                    (names[order[0]].into(), first),
                    (names[order[1]].into(), second),
                ],
            ),
            step(
                format!("{} - {}", sum, third),
                answer,
                "SUB",
                vec![("sum".into(), sum), (names[order[2]].into(), third)],
            ),
        ],
        answer,
        given,
        bindings,
        error_statement: None,
        difficulty: vec!["role-permutation", "binding"],
    }
}

fn type_h(rng: &mut Rng, index: usize, split: &'static str) -> Doc {
    let a = rng.range(12, 500);
    let b = rng.range(12, 500);
    let correct = a * b;
    let wrong = correct + rng.range(1, 9);
    let mut given = BTreeMap::new();
    given.insert("a".into(), a);
    given.insert("b".into(), b);
    Doc {
        id: format!("hve-{split}-h-{index:05}"),
        kind: "H-error-repair",
        split,
        problem: format!(
            "A solution states that {a} × {b} = {wrong}. Identify and correct the error."
        ),
        steps: vec![Step {
            expression: format!("{a} × {b}"),
            result: correct,
            primitive: "MUL",
            inputs: vec![("a".into(), a), ("b".into(), b)],
            error_correction: true,
        }],
        answer: correct,
        given,
        bindings: vec![("a".into(), a), ("b".into(), b)],
        error_statement: Some(wrong),
        difficulty: vec!["error-repair", "single-step"],
    }
}

fn type_i(rng: &mut Rng, index: usize, split: &'static str) -> Doc {
    let x = rng.range(5, 500);
    let a = x + 5;
    let correct = a * 2;
    let wrong = correct + rng.range(1, 99);
    let mut given = BTreeMap::new();
    given.insert("x".into(), x);
    Doc {
        id: format!("hve-{split}-i-{index:05}"),
        kind: "I-state-recovery",
        split,
        problem: format!(
            "A derivation starts with x = {x}, then states x + 5 = {a}. It then claims 2 × {a} = {wrong}. Correct the error and report the correct value of 2 × {a}."
        ),
        steps: vec![
            step(
                format!("{x} + 5"),
                a,
                "ADD",
                vec![("x".into(), x), ("5".into(), 5)],
            ),
            Step {
                expression: format!("2 × {a}"),
                result: correct,
                primitive: "MUL",
                inputs: vec![("a".into(), a), ("2".into(), 2)],
                error_correction: true,
            },
        ],
        answer: correct,
        given,
        bindings: vec![("x".into(), x)],
        error_statement: Some(wrong),
        difficulty: vec!["state-recovery", "two-step"],
    }
}

fn make_doc(rng: &mut Rng, index: usize, split: &'static str, eval: bool) -> Doc {
    let wide = eval && index % 7 == 0;
    let depth = if eval && index % 5 == 0 {
        32
    } else if !eval && index % 6 == 0 {
        28
    } else if !eval && index % 3 == 0 {
        8
    } else if !eval && index % 4 == 0 {
        5
    } else {
        3
    };
    match index % 8 {
        0 => type_a(rng, index, split, wide),
        1 => type_b(rng, index, split, wide),
        2 => type_c(rng, index, split),
        3 => type_d(rng, index, split),
        4 => type_e(rng, index, split, depth),
        5 => type_f(rng, index, split),
        6 => type_h(rng, index, split),
        _ => type_i(rng, index, split),
    }
}

fn find_number(text: &str, value: i64, from: usize) -> Option<(usize, usize)> {
    let target = value.to_string();
    let bytes = text.as_bytes();
    let mut index = from;
    while index < bytes.len() {
        let negative = bytes[index] == b'-';
        let digits_start = if negative { index + 1 } else { index };
        if digits_start < bytes.len() && bytes[digits_start].is_ascii_digit() {
            let mut end = digits_start;
            while end < bytes.len() && bytes[end].is_ascii_digit() {
                end += 1;
            }
            if &text[index..end] == target {
                return Some((index, end));
            }
            index = end;
        } else {
            index += 1;
        }
    }
    None
}

fn char_offsets(text: &str, start: usize, end: usize) -> (usize, usize) {
    (text[..start].chars().count(), text[..end].chars().count())
}

fn sidecar(doc: &Doc, text: &str) -> Value {
    let mut spans = Vec::new();
    let problem_end = text.find("\nSolution:\n").unwrap_or(text.len());
    let solution = &text[problem_end..];
    spans.push(
        json!({"category": "CONTEXT_ONLY", "text": &text[..problem_end],
        "start_byte": 0, "end_byte": problem_end, "object_id": "problem", "dependencies": []}),
    );
    spans.push(
        json!({"category": "NATURAL_LANGUAGE", "text": &text[..problem_end],
        "start_byte": 0, "end_byte": problem_end, "object_id": "problem", "dependencies": []}),
    );
    for (label, start) in [
        ("Problem: ", 0),
        ("Solution:", problem_end + 1),
        ("Answer: ", text.rfind("Answer: ").unwrap_or(text.len())),
    ] {
        if let Some(position) = text[start..].find(label) {
            let begin = start + position;
            spans.push(json!({"category": "FORMAT", "text": label,
                "start_byte": begin, "end_byte": begin + label.len(),
                "object_id": "format", "dependencies": []}));
        }
    }
    let mut cursor = 0;
    for (name, value) in &doc.given {
        if let Some((start, end)) = find_number(&text[..problem_end], *value, cursor) {
            spans.push(json!({"category": "KNOWN_VALUE", "text": value.to_string(),
                "start_byte": start, "end_byte": end, "object": name, "object_id": name,
                "dependencies": []}));
            if let Some((name_start, name_end)) = text[..problem_end]
                .find(name)
                .map(|offset| (offset, offset + name.len()))
            {
                spans.push(json!({"category": "VARIABLE_BINDING", "text": name,
                    "start_byte": name_start, "end_byte": name_end, "object_id": name,
                    "dependencies": []}));
            }
            cursor = end;
        }
    }
    let mut solution_cursor = 0;
    for (index, step) in doc.steps.iter().enumerate() {
        let needle = format!("= {}.", step.result);
        if let Some(offset) = solution[solution_cursor..].find(&needle) {
            let start = solution_cursor + offset + 2;
            let end = start + step.result.to_string().len();
            let line_start = solution[..offset]
                .rfind('\n')
                .map(|position| position + 1)
                .unwrap_or(0);
            let line_end = solution[end..]
                .find('\n')
                .map(|position| end + position)
                .unwrap_or(solution.len());
            let event_id = format!("{}#e{}", doc.id, index);
            let dependencies = (0..index)
                .map(|prior| format!("{}#e{}", doc.id, prior))
                .collect::<Vec<_>>();
            spans.push(json!({
                "category": if step.error_correction { "ERROR_CORRECTION" } else { "COMPUTED_VALUE" },
                "text": step.result.to_string(), "start_byte": problem_end + start, "end_byte": problem_end + end,
                "event": event_id, "primitive": step.primitive, "object_id": event_id,
                "dependencies": dependencies
            }));
            if index + 1 < doc.steps.len() {
                spans.push(
                    json!({"category": "INTERMEDIATE_STATE", "text": step.result.to_string(),
                    "start_byte": problem_end + start, "end_byte": problem_end + end,
                    "event": event_id, "object_id": event_id, "dependencies": dependencies}),
                );
            }
            let expression = solution[line_start..]
                .find(" = ")
                .map(|position| &solution[line_start..line_start + position]);
            if let Some(expression) = expression {
                let expression_end = line_start + expression.len();
                if expression_end > line_start {
                    spans.push(json!({"category": "FORMULA", "text": expression,
                        "start_byte": problem_end + line_start, "end_byte": problem_end + expression_end,
                        "event": event_id, "object_id": event_id, "dependencies": dependencies}));
                    spans.push(json!({"category": "PRIMITIVE_SELECTION", "text": expression,
                        "start_byte": problem_end + line_start, "end_byte": problem_end + expression_end,
                        "event": event_id, "object_id": event_id, "dependencies": dependencies}));
                    if let Some((operator_start, operator_end)) =
                        [" × ", " + ", " - ", " ÷ ", " mod "]
                            .iter()
                            .filter_map(|operator| {
                                expression
                                    .find(operator)
                                    .map(|position| (position, position + operator.len()))
                            })
                            .min_by_key(|(position, _)| *position)
                    {
                        spans.push(json!({"category": "OPERATOR", "text": &expression[operator_start..operator_end],
                            "start_byte": problem_end + line_start + operator_start,
                            "end_byte": problem_end + line_start + operator_end,
                            "event": event_id, "object_id": event_id, "dependencies": dependencies}));
                    }
                }
            }
            spans.push(
                json!({"category": "STATE_TRANSITION", "text": &solution[line_start..line_end],
                "start_byte": problem_end + line_start, "end_byte": problem_end + line_end,
                "event": event_id, "object_id": event_id, "dependencies": dependencies}),
            );
            solution_cursor = start + needle.len() - 2;
        }
    }
    let answer_start = text.rfind("Answer: ").unwrap_or(text.len());
    if let Some((start, end)) = find_number(text, doc.answer, answer_start) {
        spans.push(
            json!({"category": "FINAL_ANSWER_NUMERIC", "text": doc.answer.to_string(),
            "start_byte": start, "end_byte": end, "object_id": "answer", "dependencies": []}),
        );
    }
    let answer_line_start = text.rfind("Answer: ").unwrap_or(text.len());
    spans.push(json!({"category": "FINAL_ANSWER", "text": &text[answer_line_start..],
        "start_byte": answer_line_start, "end_byte": text.len(), "object_id": "answer", "dependencies": []}));
    spans.push(json!({"category": "VERIFICATION", "text": &text[answer_line_start..],
        "start_byte": answer_line_start, "end_byte": text.len(), "object_id": "answer", "dependencies": []}));
    if let Some(wrong) = doc.error_statement {
        if let Some((start, end)) = find_number(&text[..problem_end], wrong, 0) {
            spans.push(
                json!({"category": "ERROR_LOCATION", "text": wrong.to_string(),
                "start_byte": start, "end_byte": end, "object_id": "error", "dependencies": []}),
            );
        }
    }
    for span in &mut spans {
        if let (Some(start), Some(end)) = (span["start_byte"].as_u64(), span["end_byte"].as_u64()) {
            let (char_start, char_end) = char_offsets(text, start as usize, end as usize);
            span["start_char"] = json!(char_start);
            span["end_char"] = json!(char_end);
            if span.get("object_id").is_none() {
                span["object_id"] = span
                    .get("event")
                    .cloned()
                    .or_else(|| span.get("object").cloned())
                    .unwrap_or(json!("unknown"));
            }
            if span.get("dependencies").is_none() {
                span["dependencies"] = json!([]);
            }
        }
    }
    json!({"doc_id": doc.id, "spans": spans})
}

fn emit(
    doc: &Doc,
    docs: &mut BufWriter<File>,
    events: &mut BufWriter<File>,
    sidecars: &mut BufWriter<File>,
    transitions: &mut BufWriter<File>,
    bindings: &mut BufWriter<File>,
    samples: &mut BufWriter<File>,
    errors: &mut BufWriter<File>,
) -> Result<()> {
    let text = doc.render();
    writeln!(
        docs,
        "{}",
        json!({"id": doc.id, "split": doc.split, "type": doc.kind, "text": text})
    )?;
    writeln!(sidecars, "{}", sidecar(doc, &text))?;
    let mut state = doc.given.clone();
    for (index, step) in doc.steps.iter().enumerate() {
        let event_id = format!("{}#e{}", doc.id, index);
        let mut added_bindings = Vec::new();
        for (name, value) in &step.inputs {
            let starts_name = name.chars().next().is_some_and(|c| c.is_ascii_alphabetic());
            if starts_name && !state.contains_key(name) {
                state.insert(name.clone(), *value);
                added_bindings.push((name.clone(), *value));
            }
        }
        let before = state.clone();
        let mut after = state.clone();
        after.insert(format!("step{}", index + 1), step.result);
        let delta = json!({format!("step{}", index + 1): step.result});
        let dependency_events = (0..index)
            .map(|prior| format!("{}#e{}", doc.id, prior))
            .collect::<Vec<_>>();
        writeln!(
            events,
            "{}",
            json!({
                "schema": "cra-hve-execution-event-v1", "event_id": event_id, "doc_id": doc.id,
                "source_problem_id": doc.id, "source_cluster_id": doc.id,
                "source_solution_id": format!("{}#solution", doc.id), "source_split": doc.split,
                "mathematical_domain": "integer-arithmetic", "type": doc.kind,
                "primitive_id": step.primitive, "operation_id": step.expression,
                "required_inputs": step.inputs, "variable_bindings": step.inputs,
                "preconditions": ["integer operands", "exact operation"],
                "domain_constraints": ["signed 64-bit integer", "no floating point"],
                "input_state": before, "output_state": after, "state_delta": delta,
                "dependency_events": dependency_events, "mathematical_expression": step.expression,
                "expected_output": step.result, "alternative_valid_outputs": [],
                "execution_cost": 1, "text_span": {"expression": step.expression},
                "token_span": null, "visibility_boundary": "after_previous_events",
                "provenance": "hve-synthetic-v1", "verifier_version": "independent-verifier-v1",
                "error_correction": step.error_correction,
                "exact_verification": {"status": "UNVERIFIED", "independent": true},
            })
        )?;
        writeln!(
            transitions,
            "{}",
            json!({
                "doc_id": doc.id, "event_id": event_id, "from_state": before, "operation": step.expression,
                "to_state": after, "primitive_id": step.primitive, "verified": false,
            })
        )?;
        for (name, value) in added_bindings {
            writeln!(
                bindings,
                "{}",
                json!({"doc_id": doc.id, "variable": name, "value": value, "event": event_id, "kind": "intermediate"})
            )?;
        }
        writeln!(
            bindings,
            "{}",
            json!({"doc_id": doc.id, "variable": format!("step{}", index + 1), "value": step.result, "event": event_id, "kind": "result"})
        )?;
        state = after;
    }
    for (name, value) in &doc.bindings {
        writeln!(
            bindings,
            "{}",
            json!({"doc_id": doc.id, "variable": name, "value": value, "event": format!("{}#b", doc.id)})
        )?;
    }
    writeln!(
        samples,
        "{}",
        json!({"doc_id": doc.id, "type": doc.kind, "text": text, "signature": doc.signature()})
    )?;
    if let Some(wrong) = doc.error_statement {
        writeln!(
            errors,
            "{}",
            json!({"doc_id": doc.id, "type": doc.kind, "wrong_value": wrong, "correct_answer": doc.answer})
        )?;
    }
    Ok(())
}

fn main() -> Result<()> {
    let args = std::env::args().skip(1).collect::<Vec<_>>();
    let [seed, out] = args.as_slice() else {
        return Err("usage: hve-generate SEED NEW-OUTPUT-DIR".into());
    };
    let seed: u64 = seed.parse()?;
    let out = Path::new(out);
    if out.exists() {
        return Err("refusing to overwrite existing output".into());
    }
    fs::create_dir(out)?;
    let mut docs = BufWriter::new(File::create(out.join("execution-samples.jsonl"))?);
    let mut events = BufWriter::new(File::create(out.join("execution-events.jsonl"))?);
    let mut sidecars = BufWriter::new(File::create(out.join("supervision-sidecars.jsonl"))?);
    let mut transitions = BufWriter::new(File::create(out.join("state-transitions.jsonl"))?);
    let mut bindings = BufWriter::new(File::create(out.join("variable-bindings.jsonl"))?);
    let mut samples = BufWriter::new(File::create(out.join("numerical-execution-samples.jsonl"))?);
    let mut errors = BufWriter::new(File::create(out.join("error-repair-samples.jsonl"))?);
    let mut rng = Rng(seed);
    let mut seen = BTreeSet::new();
    let mut emitted = 0usize;
    let mut index = 0usize;
    let mut rejected_answer_leak = 0usize;
    while emitted < 40_000 {
        let doc = make_doc(&mut rng, index, "train", false);
        index += 1;
        let text = doc.render();
        if number_present(&doc.problem, doc.answer) {
            rejected_answer_leak += 1;
            continue;
        }
        if !seen.insert(text) {
            continue;
        }
        emit(
            &doc,
            &mut docs,
            &mut events,
            &mut sidecars,
            &mut transitions,
            &mut bindings,
            &mut samples,
            &mut errors,
        )?;
        emitted += 1;
    }
    let mut eval = 0usize;
    index = 0;
    while eval < 1_000 {
        let split = if eval < 600 { "dev" } else { "research" };
        let doc = make_doc(&mut rng, index, split, true);
        index += 1;
        let text = doc.render();
        if number_present(&doc.problem, doc.answer) {
            rejected_answer_leak += 1;
            continue;
        }
        if !seen.insert(text) {
            continue;
        }
        emit(
            &doc,
            &mut docs,
            &mut events,
            &mut sidecars,
            &mut transitions,
            &mut bindings,
            &mut samples,
            &mut errors,
        )?;
        eval += 1;
    }
    for writer in [
        &mut docs,
        &mut events,
        &mut sidecars,
        &mut transitions,
        &mut bindings,
        &mut samples,
        &mut errors,
    ] {
        writer.flush()?;
    }
    writeln!(
        File::create(out.join("generation-log.json"))?,
        "{}",
        serde_json::to_string_pretty(&json!({
            "schema": "cra-hve-generation-v1", "seed": seed, "train_documents": emitted,
            "eval_documents": eval, "split": {"dev": 600, "research": 400},
            "types": ["A","B","C","D","E","F","H","I"],
            "rejected_answer_literal_in_problem": rejected_answer_leak,
            "limits": ["synthetic exact integer execution only", "complete HV replay is a separate selection", "no model training"],
        }))?
    )?;
    println!("{}", json!({"train": emitted, "eval": eval}));
    Ok(())
}
