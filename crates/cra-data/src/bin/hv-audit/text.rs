use serde_json::Value;
use std::ops::Range;

pub struct Sections<'a> {
    pub problem: &'a str,
    pub solution: &'a str,
    pub answer: &'a str,
}

pub fn split(text: &str) -> Result<Sections<'_>, String> {
    let problem = text
        .strip_prefix("Problem: ")
        .ok_or("missing problem prefix")?;
    let (problem, rest) = problem
        .split_once("\nSolution:\n")
        .ok_or("missing solution separator")?;
    let (solution, answer) = rest
        .split_once("\nAnswer: ")
        .ok_or("missing answer separator")?;
    if problem.trim().is_empty() || solution.trim().is_empty() || answer.trim().is_empty() {
        return Err("empty problem, solution or answer".into());
    }
    Ok(Sections {
        problem,
        solution,
        answer,
    })
}

pub fn steps(solution: &str) -> u64 {
    solution
        .lines()
        .filter(|line| {
            let Some((head, rest)) = line.split_once(". ") else {
                return false;
            };
            !head.is_empty() && head.bytes().all(|b| b.is_ascii_digit()) && !rest.trim().is_empty()
        })
        .count() as u64
}

pub fn mask_numbers(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    let mut digits = false;
    for c in text.chars() {
        if c.is_ascii_digit() {
            if !digits {
                out.push('#');
            }
            digits = true;
        } else {
            digits = false;
            out.push(c);
        }
    }
    out
}

pub fn answer_kind(answer: &str) -> &'static str {
    let a = answer.trim();
    let signed = |s: &str| {
        let t = s.strip_prefix('-').unwrap_or(s);
        !t.is_empty() && t.bytes().all(|b| b.is_ascii_digit())
    };
    let fraction = a
        .split_once('/')
        .is_some_and(|(n, d)| signed(n) && d.bytes().all(|b| b.is_ascii_digit()) && !d.is_empty());
    let parts = a.split(", ").collect::<Vec<_>>();
    if a == "yes" || a == "no" {
        "verdict"
    } else if a.starts_with("yes, ") || a.starts_with("no, ") {
        "verdict_integer"
    } else if fraction {
        "fraction"
    } else if parts.len() == 1 && signed(a) {
        "integer"
    } else if parts.len() == 2 && parts.iter().all(|p| signed(p)) {
        "integer_pair"
    } else if parts.len() > 1 && parts.iter().all(|p| signed(p)) {
        "integer_list"
    } else {
        "other"
    }
}

pub fn scaffold_ranges(text: &str) -> Vec<Range<usize>> {
    let mut ranges = Vec::new();
    let markers = ["Problem: ", "\nSolution:\n", "\nAnswer: "];
    let mut offset = 0usize;
    for marker in markers {
        if let Some(pos) = text[offset..].find(marker) {
            let start = offset + pos;
            ranges.push(start..start + marker.len());
            offset = start + marker.len();
        }
    }
    // Numbered step prefixes: "N. " at a line start inside the solution.
    let mut at_line_start = false;
    let mut i = 0usize;
    let bytes = text.as_bytes();
    while i < bytes.len() {
        let line_start = i == 0 || bytes[i - 1] == b'\n';
        if line_start {
            at_line_start = true;
        }
        if at_line_start && bytes[i].is_ascii_digit() {
            let mut j = i;
            while j < bytes.len() && bytes[j].is_ascii_digit() {
                j += 1;
            }
            if j + 1 < bytes.len() && bytes[j] == b'.' && bytes[j + 1] == b' ' {
                ranges.push(i..j + 2);
                at_line_start = false;
                i = j + 2;
                continue;
            }
        }
        if bytes[i] != b' ' || !at_line_start {
            at_line_start = false;
        }
        i += 1;
    }
    ranges
}

pub fn operator_counts(text: &str) -> Value {
    let mut counts = std::collections::BTreeMap::new();
    for c in text.chars() {
        let name = match c {
            '+' => Some("add"),
            '-' | '−' => Some("sub"),
            '*' | '·' | '×' => Some("mul"),
            '/' | '÷' => Some("div"),
            '^' => Some("pow"),
            '=' => Some("eq"),
            '≤' => Some("le"),
            '≥' => Some("ge"),
            '≡' => Some("cong"),
            '∫' => Some("integral"),
            '√' => Some("sqrt"),
            ',' => Some("comma"),
            _ => None,
        };
        if let Some(name) = name {
            *counts.entry(name).or_insert(0u64) += 1;
        }
    }
    serde_json::to_value(counts).unwrap_or(Value::Null)
}

pub fn is_symbol_token(token: &str) -> bool {
    !token.is_empty()
        && token
            .chars()
            .all(|c| "+-−*·×/÷^=<>≤≥≡∫√()[],.{}".contains(c))
}

pub fn is_number_token(token: &str) -> bool {
    !token.is_empty() && token.chars().all(|c| c.is_ascii_digit())
}
