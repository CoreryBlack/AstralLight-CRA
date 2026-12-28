use std::collections::HashSet;
use std::env;
use std::fs::{self, OpenOptions};
use std::io::Write;
use std::path::Path;

const ROWS_PER_GROUP: usize = 86;
const MAX_UNIQUE_BATCHES: usize = 64;

#[derive(Clone, Debug)]
struct Row {
    id: String,
    group: String,
    stratum: String,
    prompt: String,
    answer: String,
    answer_kind: String,
    steps: Vec<(String, String)>,
    cluster: String,
    structure: String,
    canonical_instance: String,
    accepted_answers: Option<Vec<String>>,
    annotations: Option<String>,
}

struct Rng {
    state: u64,
}

impl Rng {
    fn new(seed: u64) -> Self {
        Self { state: seed }
    }

    fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9e3779b97f4a7c15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d049bb133111eb);
        z ^ (z >> 31)
    }

    fn range(&mut self, low: i64, high: i64) -> i64 {
        let width = (high - low + 1) as u64;
        low + (self.next_u64() % width) as i64
    }
}

fn quote(value: &str) -> String {
    let mut out = String::from("\"");
    for ch in value.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if c < ' ' => out.push_str(&format!("\\u{:04x}", c as u32)),
            c => out.push(c),
        }
    }
    out.push('"');
    out
}

fn string_array(values: &[String]) -> String {
    format!(
        "[{}]",
        values
            .iter()
            .map(|v| quote(v))
            .collect::<Vec<_>>()
            .join(",")
    )
}

fn string_map(values: &[(String, String)]) -> String {
    format!(
        "{{{}}}",
        values
            .iter()
            .map(|(key, value)| format!("{}:{}", quote(key), quote(value)))
            .collect::<Vec<_>>()
            .join(",")
    )
}

#[allow(clippy::too_many_arguments)]
fn make_row(
    group: &str,
    index: usize,
    stratum: String,
    prompt: String,
    answer: String,
    answer_kind: &str,
    steps: Vec<(String, String)>,
    relations: usize,
    depth: usize,
    canonical_instance: String,
    accepted_answers: Option<Vec<String>>,
    annotations: Option<String>,
) -> Row {
    Row {
        id: format!("hv2-ind-{}-{:03}", group.to_lowercase(), index),
        group: group.to_string(),
        stratum,
        prompt,
        answer,
        answer_kind: answer_kind.to_string(),
        steps,
        cluster: format!("hv2-ind-{}-cluster-{:03}", group.to_lowercase(), index),
        structure: format!(
            "{{\"relations\":{},\"depth\":{},\"width\":1,\"reuse\":0,\"canonical_instance\":{}}}",
            relations,
            depth,
            quote(&canonical_instance)
        ),
        canonical_instance,
        accepted_answers,
        annotations,
    }
}

fn row_json(row: &Row) -> String {
    let mut fields = vec![
        format!("\"id\":{}", quote(&row.id)),
        "\"split\":\"research\"".to_string(),
        format!("\"group\":{}", quote(&row.group)),
        format!("\"stratum\":{}", quote(&row.stratum)),
        format!("\"prompt\":{}", quote(&row.prompt)),
        format!("\"answer\":{}", quote(&row.answer)),
        format!("\"answer_kind\":{}", quote(&row.answer_kind)),
        format!("\"steps\":{}", string_map(&row.steps)),
        format!("\"cluster\":{}", quote(&row.cluster)),
        format!("\"structure\":{}", row.structure),
        format!(
            "\"annotations\":{}",
            row.annotations.as_deref().unwrap_or("{}")
        ),
    ];
    if let Some(answers) = &row.accepted_answers {
        fields.push(format!("\"accepted_answers\":{}", string_array(answers)));
    }
    format!("{{{}}}", fields.join(","))
}

fn push_g1(rows: &mut Vec<Row>, rng: &mut Rng) {
    for i in 0..ROWS_PER_GROUP {
        let (stratum, prompt, answer, steps, relations, depth, canonical_instance) = match i % 4 {
            0 => {
                let reading = rng.range(1000, 9999);
                (
                    "single-read".to_string(),
                    format!(
                        "The counter display reads {}. What integer is shown?",
                        reading
                    ),
                    reading.to_string(),
                    vec![("counter_read".to_string(), reading.to_string())],
                    0,
                    0,
                    format!("read({})", reading),
                )
            }
            1 => {
                let a = rng.range(1000, 9999);
                let b = rng.range(3, 35);
                let c = rng.range(2, 16);
                let d = rng.range(2, 14);
                (
                    "paired-arithmetic".to_string(),
                    format!(
                        "Compute both expressions: ({} + {}) and ({} * {}). Return their results as a pair.",
                        a, b, c, d
                    ),
                    format!("({}, {})", a + b, c * d),
                    vec![
                        ("sum".to_string(), (a + b).to_string()),
                        ("product".to_string(), (c * d).to_string()),
                    ],
                    2,
                    1,
                    format!("pair(add({},{}),multiply({},{}))", a, b, c, d),
                )
            }
            2 => {
                let a = rng.range(1000, 9999);
                let b = rng.range(5, 50);
                let c = rng.range(2, 7);
                let d = rng.range(1, 18);
                let answer = (a + b) * c - d;
                (
                    "mixed-operations".to_string(),
                    format!(
                        "Compute ({} + {}) * {} - {}. Return the integer.",
                        a, b, c, d
                    ),
                    answer.to_string(),
                    vec![
                        ("after_add".to_string(), (a + b).to_string()),
                        ("after_multiply".to_string(), ((a + b) * c).to_string()),
                        ("result".to_string(), answer.to_string()),
                    ],
                    3,
                    3,
                    format!("subtract(multiply(add({},{}),{}),{})", a, b, c, d),
                )
            }
            _ => {
                let a = rng.range(1000, 9999);
                let b = rng.range(7, 65);
                let c = rng.range(2, 8);
                let fact1 = rng.range(11, 99);
                let fact2 = rng.range(11, 99);
                let fact3 = rng.range(11, 99);
                let answer = (a + b) * c;
                (
                    "many-distractor-arithmetic".to_string(),
                    format!(
                        "Compute ({} + {}) * {}. Ignore unrelated facts: the notice board has {} blue cards, the room has {} chairs, and {} files were archived.",
                        a, b, c, fact1, fact2, fact3
                    ),
                    answer.to_string(),
                    vec![
                        ("after_add".to_string(), (a + b).to_string()),
                        ("result".to_string(), answer.to_string()),
                    ],
                    2,
                    2,
                    format!("multiply(add({},{}),{})", a, b, c),
                )
            }
        };
        rows.push(make_row(
            "G1",
            i,
            stratum,
            prompt,
            answer,
            if i % 4 == 1 { "pair" } else { "scalar" },
            steps,
            relations,
            depth,
            canonical_instance,
            None,
            None,
        ));
    }
}

fn push_g2(rows: &mut Vec<Row>, rng: &mut Rng) {
    for i in 0..ROWS_PER_GROUP {
        let mut x = rng.range(1000, 9999);
        let mut y = rng.range(12, 65);
        let x0 = x;
        let y0 = y;
        let count = if i % 2 == 0 { 3 } else { 4 };
        let mut lines = vec![format!("Initial state: x = {}; y = {}.", x, y)];
        let mut steps = Vec::new();
        let mut canonical_steps = Vec::new();
        for step in 1..=count {
            let (operation, amount, next_x) = match (i + step) % 3 {
                0 => {
                    let n = rng.range(2, 12);
                    ("+", n, x + n)
                }
                1 => {
                    let n = rng.range(2, 5);
                    ("*", n, x * n)
                }
                _ => {
                    let n = rng.range(1, 8);
                    ("-", n, x - n)
                }
            };
            let y_operator = if step % 2 == 1 { "+" } else { "-" };
            x = next_x;
            y = if y_operator == "+" { y + x } else { y - x };
            lines.push(format!(
                "Step {}: x <- x {} {}; then y <- y {} x.",
                step, operation, amount, y_operator
            ));
            canonical_steps.push(format!("x{}{};y{}x", operation, amount, y_operator));
            steps.push((format!("x_after_step_{}", step), x.to_string()));
            steps.push((format!("y_after_step_{}", step), y.to_string()));
            if step == 2 {
                steps.push(("step_2_x".to_string(), x.to_string()));
                steps.push(("step_2_y".to_string(), y.to_string()));
            }
        }
        lines.push("Report the final values of x and y as a pair.".to_string());
        let prompt = lines.join("\n");
        let canonical = format!(
            "state_pair(x0={},y0={};{})",
            x0,
            y0,
            canonical_steps.join("|")
        );
        rows.push(make_row(
            "G2",
            i,
            if count == 3 {
                "three-step-two-state-update"
            } else {
                "four-step-two-state-update"
            }
            .to_string(),
            prompt,
            format!("({}, {})", x, y),
            "pair",
            steps,
            count * 2,
            count,
            canonical,
            None,
            None,
        ));
    }
}

fn push_g3(rows: &mut Vec<Row>, rng: &mut Rng) {
    for i in 0..ROWS_PER_GROUP {
        match i % 4 {
            0 => {
                let reading = rng.range(1000, 9999);
                rows.push(make_row(
                    "G3",
                    i,
                    "depth-0-literal-read".to_string(),
                    format!(
                        "The marked register displays {}. Report the integer shown.",
                        reading
                    ),
                    reading.to_string(),
                    "scalar",
                    vec![("register_read".to_string(), reading.to_string())],
                    0,
                    0,
                    format!("read_register({})", reading),
                    None,
                    None,
                ));
            }
            1 => {
                let x = rng.range(1000, 9999);
                let (operation, operand, result, instance) = if i % 8 == 1 {
                    let addend = rng.range(3, 75);
                    ("+", addend, x + addend, format!("add({},{})", x, addend))
                } else {
                    let factor = rng.range(2, 9);
                    (
                        "*",
                        factor,
                        x * factor,
                        format!("multiply({},{})", x, factor),
                    )
                };
                rows.push(make_row(
                    "G3",
                    i,
                    "depth-1-direct-operation".to_string(),
                    format!(
                        "Evaluate {} {} {}. Return the integer.",
                        x, operation, operand
                    ),
                    result.to_string(),
                    "scalar",
                    vec![("result".to_string(), result.to_string())],
                    1,
                    1,
                    instance,
                    None,
                    None,
                ));
            }
            2 => {
                let x = rng.range(1000, 9999);
                let add = rng.range(2, 24);
                let multiplier = rng.range(2, 8);
                let after_add = x + add;
                let result = after_add * multiplier;
                rows.push(make_row(
                    "G3",
                    i,
                    "depth-2-composed-operation".to_string(),
                    format!("Start with {}. First add {}; then multiply by {}. Return the final integer.", x, add, multiplier),
                    result.to_string(),
                    "scalar",
                    vec![("after_add".to_string(), after_add.to_string()), ("result".to_string(), result.to_string())],
                    2,
                    2,
                    format!("multiply(add({},{}),{})", x, add, multiplier),
                    None,
                    None,
                ));
            }
            _ => {
                let x = rng.range(1000, 9999);
                let add = rng.range(2, 24);
                let multiplier = rng.range(2, 8);
                let subtract = rng.range(1, 20);
                let after_add = x + add;
                let after_multiply = after_add * multiplier;
                let result = after_multiply - subtract;
                rows.push(make_row(
                    "G3",
                    i,
                    "depth-3-composed-operation".to_string(),
                    format!("Start with {}. First add {}; then multiply by {}; then subtract {}. Return the final integer.", x, add, multiplier, subtract),
                    result.to_string(),
                    "scalar",
                    vec![("after_add".to_string(), after_add.to_string()), ("after_multiply".to_string(), after_multiply.to_string()), ("result".to_string(), result.to_string())],
                    3,
                    3,
                    format!("subtract(multiply(add({},{}),{}),{})", x, add, multiplier, subtract),
                    None,
                    None,
                ));
            }
        }
    }
}

fn span_json(prompt: &str, text: &str, from: usize) -> (String, usize, usize) {
    let start = prompt[from..]
        .find(text)
        .map(|offset| from + offset)
        .expect("span text occurs in prompt");
    let end = start + text.len();
    (
        format!(
            "\"text\":{},\"start_byte\":{},\"end_byte\":{}",
            quote(text),
            start,
            end
        ),
        start,
        end,
    )
}

fn push_g4(rows: &mut Vec<Row>, rng: &mut Rng) {
    for i in 0..ROWS_PER_GROUP {
        let x = rng.range(1000, 9999);
        let a = rng.range(1, 9);
        let b = rng.range(1, 9);
        let m = rng.range(2, 6);
        let mut labels = [1, 2, 3, 4, 5];
        for position in (1..labels.len()).rev() {
            let swap_with = (rng.next_u64() % (position as u64 + 1)) as usize;
            labels.swap(position, swap_with);
        }
        let route_specs = [
            (
                "legal",
                "apply R1, then R2, then R3.",
                "[\"r1\",\"r2\",\"r3\",\"target\"]",
            ),
            (
                "alternate",
                "apply R2, then R1, then R3.",
                "[\"r1\",\"r2\",\"r3\",\"target\"]",
            ),
            (
                "distractor",
                "apply R1, then R3, then R2.",
                "[\"r1\",\"r2\",\"r3\",\"target\"]",
            ),
            (
                "distractor",
                "apply R2, then R3, then R1.",
                "[\"r1\",\"r2\",\"r3\",\"target\"]",
            ),
            ("distractor", "apply R9, then R3.", "[\"r3\",\"target\"]"),
        ];
        let candidate_lines = route_specs
            .iter()
            .zip(labels.iter())
            .map(|((_, route, _), label)| format!("{}: {}", label, route))
            .collect::<Vec<_>>();
        let mut lines = vec![
            "Rules:".to_string(),
            format!("R1: add {} to the current value.", a),
            format!("R2: add {} to the current value.", b),
            format!("R3: multiply the current value by {}.", m),
            format!("Target: start at x={}; compute (x + a + b) * m.", x),
            "Candidates:".to_string(),
        ];
        lines.extend(candidate_lines.iter().cloned());
        lines.push("Identify one candidate that computes the target using the visible rules. Return its numeric label.".to_string());
        let prompt = lines.join("\n");
        let target_value = (x + a + b) * m;

        let r1_line = lines[1].clone();
        let r2_line = lines[2].clone();
        let r3_line = lines[3].clone();
        let target_line = lines[4].clone();
        let (r1_span, r1_start, _) = span_json(&prompt, &r1_line, 0);
        let (r2_span, r2_start, _) = span_json(&prompt, &r2_line, r1_start + r1_line.len());
        let (r3_span, r3_start, _) = span_json(&prompt, &r3_line, r2_start + r2_line.len());
        let (target_span, target_start, _) =
            span_json(&prompt, &target_line, r3_start + r3_line.len());

        let mut candidate_json = Vec::new();
        let mut candidate_cursor = target_start + target_line.len();
        for (((class, route, support), label), candidate_line) in route_specs
            .iter()
            .zip(labels.iter())
            .zip(candidate_lines.iter())
        {
            let (span, _, end) = span_json(&prompt, candidate_line, candidate_cursor);
            candidate_cursor = end;
            candidate_json.push(format!(
                "{{\"label\":{},\"class\":{}, {},\"supporting_anchor_ids\":{}}}",
                quote(&label.to_string()),
                quote(class),
                span,
                support
            ));
            let _ = route;
        }
        let annotations = format!(
            "{{\"span_unit\":\"UTF-8 byte offsets, half-open\",\"prefix_visible\":true,\"anchors\":[{{\"id\":\"r1\",\"role\":\"rule\",{}}},{{\"id\":\"r2\",\"role\":\"rule\",{}}},{{\"id\":\"r3\",\"role\":\"rule\",{}}},{{\"id\":\"target\",\"role\":\"causal-target\",{}}}],\"operands\":[{{\"name\":\"x\",\"value\":{},\"text\":{},\"start_byte\":{},\"end_byte\":{}}},{{\"name\":\"a\",\"value\":{},\"text\":{},\"start_byte\":{},\"end_byte\":{}}},{{\"name\":\"b\",\"value\":{},\"text\":{},\"start_byte\":{},\"end_byte\":{}}},{{\"name\":\"m\",\"value\":{},\"text\":{},\"start_byte\":{},\"end_byte\":{}}}],\"candidates\":[{}]}}",
            r1_span,
            r2_span,
            r3_span,
            target_span,
            x,
            quote(&x.to_string()),
            target_start + target_line.find(&format!("x={}", x)).unwrap() + 2,
            target_start + target_line.find(&format!("x={}", x)).unwrap() + 2 + x.to_string().len(),
            a,
            quote(&a.to_string()),
            r1_start + r1_line.find("add ").unwrap() + 4,
            r1_start + r1_line.find("add ").unwrap() + 4 + a.to_string().len(),
            b,
            quote(&b.to_string()),
            r2_start + r2_line.find("add ").unwrap() + 4,
            r2_start + r2_line.find("add ").unwrap() + 4 + b.to_string().len(),
            m,
            quote(&m.to_string()),
            r3_start + r3_line.find("by ").unwrap() + 3,
            r3_start + r3_line.find("by ").unwrap() + 3 + m.to_string().len(),
            candidate_json.join(",")
        );
        let primary_index = i % 2;
        let candidate_answer = labels[primary_index].to_string();
        let alternate_answer = labels[1 - primary_index].to_string();
        rows.push(make_row(
            "G4",
            i,
            "labeled-legal-alternate-distractor-candidates".to_string(),
            prompt,
            candidate_answer,
            "scalar",
            vec![("target_value".to_string(), target_value.to_string())],
            3,
            3,
            format!("target(x={},a={},b={},m={})", x, a, b, m),
            Some(vec![alternate_answer]),
            Some(annotations),
        ));
    }
}

fn push_g5(rows: &mut Vec<Row>, rng: &mut Rng) {
    for i in 0..ROWS_PER_GROUP {
        let initial = rng.range(1000, 9999);
        let first_add = rng.range(2, 12);
        let corrected_subtract = rng.range(1, 11);
        let multiplier = rng.range(2, 6);
        let final_add = rng.range(1, 14);
        let original_read = initial + first_add;
        let corrected_read = initial - corrected_subtract;
        let final_state = corrected_read * multiplier + final_add;
        let prompt = format!(
            "Initial state: s = {}.\nRead 1: s = {}.\nUpdate 1: s <- s + {}.\nRead 2: s = {}.\nCorrection: replace Update 1 with subtract {}.\nRead 3: s = {}.\nUpdate 2: multiply by {} and add {}.\nSummary: what is the corrected final state?",
            initial,
            initial,
            first_add,
            original_read,
            corrected_subtract,
            corrected_read,
            multiplier,
            final_add
        );
        let steps = vec![
            ("read_1".to_string(), initial.to_string()),
            ("original_read_2".to_string(), original_read.to_string()),
            ("corrected_read_3".to_string(), corrected_read.to_string()),
            ("corrected_final_state".to_string(), final_state.to_string()),
        ];
        rows.push(make_row(
            "G5",
            i,
            "repeated-reads-correction-summary".to_string(),
            prompt,
            final_state.to_string(),
            "scalar",
            steps,
            3,
            2,
            format!(
                "corrected_state(initial={},subtract={},multiply={},add={})",
                initial, corrected_subtract, multiplier, final_add
            ),
            None,
            None,
        ));
    }
}

fn push_g6(rows: &mut Vec<Row>, rng: &mut Rng) {
    for i in 0..ROWS_PER_GROUP {
        match i % 3 {
            0 => {
                let a = rng.range(1000, 9999);
                let b = rng.range(5, 45);
                let c = rng.range(2, 8);
                let d = rng.range(1, 20);
                let after_add = a + b;
                let after_multiply = after_add * c;
                let answer = after_multiply - d;
                rows.push(make_row(
                    "G6",
                    i,
                    "arithmetic".to_string(),
                    format!(
                        "Compute ({} + {}) * {} - {}. Return the integer.",
                        a, b, c, d
                    ),
                    answer.to_string(),
                    "scalar",
                    vec![
                        ("after_add".to_string(), after_add.to_string()),
                        ("after_multiply".to_string(), after_multiply.to_string()),
                        ("result".to_string(), answer.to_string()),
                    ],
                    3,
                    3,
                    format!("subtract(multiply(add({},{}),{}),{})", a, b, c, d),
                    None,
                    None,
                ));
            }
            1 => {
                let coefficient = rng.range(2, 12);
                let solution = if i % 2 == 1 {
                    rng.range(1000, 9999)
                } else {
                    rng.range(-9999, -1000)
                };
                let constant = rng.range(-30, 30);
                let rhs = coefficient * solution + constant;
                let (sign, magnitude) = if constant < 0 {
                    ('-', -constant)
                } else {
                    ('+', constant)
                };
                let adjusted_rhs = rhs - constant;
                rows.push(make_row(
                    "G6",
                    i,
                    "linear-equation-out-of-iid-root-range".to_string(),
                    format!(
                        "Solve for x: {}*x {} {} = {}. Return the integer.",
                        coefficient, sign, magnitude, rhs
                    ),
                    solution.to_string(),
                    "scalar",
                    vec![
                        (
                            "rhs_after_constant_removal".to_string(),
                            adjusted_rhs.to_string(),
                        ),
                        ("solution".to_string(), solution.to_string()),
                    ],
                    2,
                    2,
                    format!(
                        "solve_linear(coefficient={},constant={},rhs={},root={})",
                        coefficient, constant, rhs, solution
                    ),
                    None,
                    None,
                ));
            }
            _ => {
                let length = rng.range(1000, 9999);
                let width = rng.range(2, 18);
                let answer = length * width;
                rows.push(make_row(
                    "G6",
                    i,
                    "basic-geometry".to_string(),
                    format!("A rectangle has length {} units and width {} units. What is its area in square units?", length, width),
                    answer.to_string(),
                    "scalar",
                    vec![("area".to_string(), answer.to_string())],
                    1,
                    1,
                    format!("rectangle_area(length={},width={})", length, width),
                    None,
                    None,
                ));
            }
        }
    }
}

fn push_unique_group(
    rows: &mut Vec<Row>,
    rng: &mut Rng,
    group: &str,
    builder: fn(&mut Vec<Row>, &mut Rng),
) {
    let mut seen_prompts = rows
        .iter()
        .map(|row| row.prompt.clone())
        .collect::<HashSet<_>>();
    let mut seen_canonical = rows
        .iter()
        .map(|row| row.canonical_instance.clone())
        .collect::<HashSet<_>>();
    let mut accepted = 0;

    for _ in 0..MAX_UNIQUE_BATCHES {
        let mut candidates = Vec::with_capacity(ROWS_PER_GROUP);
        builder(&mut candidates, rng);
        for mut row in candidates {
            if seen_prompts.contains(&row.prompt)
                || seen_canonical.contains(&row.canonical_instance)
            {
                continue;
            }
            seen_prompts.insert(row.prompt.clone());
            seen_canonical.insert(row.canonical_instance.clone());
            row.id = format!("hv2-ind-{}-{:03}", group.to_lowercase(), accepted);
            row.cluster = format!("hv2-ind-{}-cluster-{:03}", group.to_lowercase(), accepted);
            rows.push(row);
            accepted += 1;
            if accepted == ROWS_PER_GROUP {
                return;
            }
        }
    }

    panic!(
        "could not generate {ROWS_PER_GROUP} unique rows for {group} within {MAX_UNIQUE_BATCHES} batches"
    );
}

fn generate(seed: u64) -> Vec<Row> {
    let mut rng = Rng::new(seed);
    let mut rows = Vec::with_capacity(ROWS_PER_GROUP * 6);
    // The inspected Dev generator tops out at 320; every Research instance carries an anchor above that range.
    push_unique_group(&mut rows, &mut rng, "G1", push_g1);
    push_unique_group(&mut rows, &mut rng, "G2", push_g2);
    push_unique_group(&mut rows, &mut rng, "G3", push_g3);
    push_unique_group(&mut rows, &mut rng, "G4", push_g4);
    push_unique_group(&mut rows, &mut rng, "G5", push_g5);
    push_unique_group(&mut rows, &mut rng, "G6", push_g6);
    rows
}

fn run() -> Result<(), String> {
    let args: Vec<String> = env::args().collect();
    if args.len() != 3 {
        return Err(format!(
            "usage: {} <seed> <new-output-jsonl>",
            args.first()
                .map(String::as_str)
                .unwrap_or("hv2-independent")
        ));
    }
    let seed = args[1]
        .parse::<u64>()
        .map_err(|_| "seed must be an unsigned 64-bit integer".to_string())?;
    let output = Path::new(&args[2]);
    if output.exists() {
        return Err(format!(
            "refusing to overwrite existing output: {}",
            output.display()
        ));
    }
    if !output.parent().unwrap_or_else(|| Path::new(".")).is_dir() {
        return Err(format!(
            "output parent directory does not exist: {}",
            output.display()
        ));
    }
    let rows = generate(seed);
    let mut content = String::new();
    for row in &rows {
        content.push_str(&row_json(row));
        content.push('\n');
    }
    let mut file = OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(output)
        .map_err(|e| format!("cannot create output {}: {}", output.display(), e))?;
    if let Err(error) = file
        .write_all(content.as_bytes())
        .and_then(|_| file.sync_all())
    {
        drop(file);
        let _ = fs::remove_file(output);
        return Err(format!(
            "failed writing output {}: {}",
            output.display(),
            error
        ));
    }
    Ok(())
}

fn main() {
    if let Err(error) = run() {
        eprintln!("error: {}", error);
        std::process::exit(2);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn deterministic_and_balanced_research_rows() {
        let first = generate(0x5eed);
        let second = generate(0x5eed);
        assert_eq!(first.len(), 516);
        assert_eq!(
            first.iter().map(row_json).collect::<Vec<_>>(),
            second.iter().map(row_json).collect::<Vec<_>>()
        );
        for group in ["G1", "G2", "G3", "G4", "G5", "G6"] {
            assert_eq!(
                first.iter().filter(|r| r.group == group).count(),
                ROWS_PER_GROUP
            );
        }
        assert_eq!(
            first
                .iter()
                .map(|r| r.prompt.as_str())
                .collect::<HashSet<_>>()
                .len(),
            first.len()
        );
        assert_eq!(
            first
                .iter()
                .map(|r| r.canonical_instance.as_str())
                .collect::<HashSet<_>>()
                .len(),
            first.len()
        );
        assert!(first.iter().all(|row| {
            row.canonical_instance
                .split(|ch: char| !ch.is_ascii_digit())
                .filter_map(|digits| digits.parse::<u64>().ok())
                .any(|value| value >= 1000)
        }));
    }

    #[test]
    fn g4_offsets_point_to_visible_text_and_has_two_routes() {
        let row = generate(7).into_iter().find(|r| r.group == "G4").unwrap();
        let annotations = row.annotations.as_ref().unwrap();
        assert!(annotations.contains("\"span_unit\":\"UTF-8 byte offsets, half-open\""));
        assert!(annotations.contains("\"class\":\"legal\""));
        assert!(annotations.contains("\"class\":\"alternate\""));
        assert_eq!(row.answer_kind, "scalar");

        let mut expected_labels = Vec::new();
        for line in row.prompt.lines() {
            if let Some((label, route)) = line.split_once(": apply ") {
                if route == "R1, then R2, then R3." || route == "R2, then R1, then R3." {
                    expected_labels.push(label.to_string());
                }
            }
        }
        assert_eq!(expected_labels.len(), 2);
        let accepted = row.accepted_answers.as_ref().unwrap();
        assert_eq!(accepted.len(), 1);
        assert_ne!(row.answer, accepted[0]);
        assert!(expected_labels.contains(&row.answer));
        assert!(expected_labels.contains(&accepted[0]));
    }

    #[test]
    fn serializer_escapes_json_strings() {
        assert_eq!(quote("a\nb\"c"), "\"a\\nb\\\"c\"");
    }
}
