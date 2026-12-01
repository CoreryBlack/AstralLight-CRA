use super::sha256;
use serde_json::{Value, json};
use std::collections::{BTreeMap, BTreeSet};

pub(super) fn normalize(text: &str) -> String {
    text.split_whitespace().collect::<Vec<_>>().join(" ")
}

// ASCII decimal digit runs not adjacent to a letter/underscore/backslash. The
// entire remaining string (case, identifiers, operators, delimiters) survives.
fn number_shape(s: &str) -> (String, bool) {
    let mut shaped = String::with_capacity(s.len());
    let mut changed = false;
    let mut chars = s.chars().peekable();
    let mut prev = None;
    let identifier = |c: char| c.is_alphabetic() || c == '_' || c == '\\';
    while let Some(c) = chars.next() {
        if !c.is_ascii_digit() {
            shaped.push(c);
            prev = Some(c);
            continue;
        }
        let mut digits = String::from(c);
        while let Some(digit) = chars.next_if(char::is_ascii_digit) {
            digits.push(digit);
        }
        if !prev.is_some_and(identifier) && !chars.peek().is_some_and(|c| identifier(*c)) {
            shaped.push_str("\u{241f}N\u{241f}");
            changed = true;
        } else {
            shaped.push_str(&digits);
        }
        prev = digits.chars().last();
    }
    (shaped, changed)
}

pub(super) fn keys(text: &str) -> (String, String, String) {
    let normalized = normalize(text);
    let (shape, _) = number_shape(&normalized);
    (sha256(text), sha256(normalized), sha256(shape))
}

pub(super) struct Unit {
    pub id: String,
    pub group: &'static str,
    pub text: String,
}

pub(super) struct Document {
    pub id: String,
    pub text: String,
}

fn collisions(
    units: &[Unit],
    key: impl Fn(&Unit) -> Option<String>,
    structure_only: bool,
) -> Value {
    let mut buckets: BTreeMap<String, Vec<&Unit>> = BTreeMap::new();
    for unit in units {
        if let Some(key) = key(unit) {
            buckets.entry(key).or_default().push(unit);
        }
    }
    let compared = buckets.values().map(Vec::len).sum::<usize>();
    let mut groups = Vec::new();
    let mut cross_group = 0;
    for (key, members) in buckets {
        if members.len() < 2
            || (structure_only
                && members
                    .iter()
                    .map(|u| normalize(&u.text))
                    .collect::<BTreeSet<_>>()
                    .len()
                    < 2)
        {
            continue;
        }
        let cross = members
            .iter()
            .map(|u| u.group)
            .collect::<BTreeSet<_>>()
            .len()
            > 1;
        cross_group += usize::from(cross);
        groups.push(json!({"key_sha256":key,"ids":members.iter().map(|u| &u.id).collect::<Vec<_>>(),"cross_group":cross}));
    }
    json!({"units_compared":compared,"collision_groups":groups.len(),"cross_group_collision_groups":cross_group,"groups":groups})
}

pub(super) fn compare(units: &[Unit], docs: &[Document]) -> Value {
    let exact = collisions(units, |u| Some(sha256(&u.text)), false);
    let normalized = collisions(units, |u| Some(sha256(normalize(&u.text))), false);
    let structure = collisions(
        units,
        |u| {
            let s = normalize(&u.text);
            let (shape, number_masked) = number_shape(&s);
            (number_masked && s.split(' ').count() >= 8 && s.len() >= 40 && !s.contains('\u{241f}'))
                .then(|| sha256(shape))
        },
        true,
    );
    let docs_normalized = docs.iter().map(|d| normalize(&d.text)).collect::<Vec<_>>();
    let mut line_index = BTreeMap::<String, BTreeSet<&str>>::new();
    let mut full_buckets = BTreeMap::<String, Vec<&str>>::new();
    for (doc, full) in docs.iter().zip(&docs_normalized) {
        full_buckets.entry(sha256(full)).or_default().push(&doc.id);
        for line in doc.text.lines() {
            let line = normalize(line);
            if line.len() >= 80 && line.split(' ').count() >= 10 {
                line_index.entry(sha256(line)).or_default().insert(&doc.id);
            }
        }
    }
    let mut pairs = BTreeMap::<(&str, &str), usize>::new();
    let mut shared_lines = 0;
    for hits in line_index.values().filter(|hits| hits.len() > 1) {
        shared_lines += 1;
        let hits = hits.iter().copied().collect::<Vec<_>>();
        for (i, a) in hits.iter().enumerate() {
            for b in &hits[i + 1..] {
                *pairs.entry((a, b)).or_default() += 1;
            }
        }
    }
    let mut contains = Vec::new();
    let mut eligible = 0;
    for unit in units {
        let key = normalize(&unit.text);
        if key.len() < 60 || key.split(' ').count() < 8 {
            continue;
        }
        eligible += 1;
        for (doc, text) in docs.iter().zip(&docs_normalized) {
            if text.match_indices(&key).any(|(i, s)| {
                (i == 0 || text.as_bytes()[i - 1] == b' ')
                    && text.as_bytes().get(i + s.len()).is_none_or(|b| *b == b' ')
            }) {
                contains.push(json!({"unit_id":unit.id,"document_id":doc.id}));
            }
        }
    }
    json!({"exact_raw":exact,"normalized_whitespace":normalized,"strict_numeric_structure_hints":structure,
        "document_comparison":{
            "documents":docs.iter().zip(&docs_normalized).map(|(d,n)| json!({"path":d.id,"normalized_sha256":sha256(n)})).collect::<Vec<_>>(),
            "whole_normalized_collision_groups":full_buckets.into_values().filter(|g|g.len()>1).collect::<Vec<_>>(),
            "unique_eligible_line_keys":line_index.len(),"shared_distinct_normalized_line_keys":shared_lines,
            "shared_lines_by_document_pair":pairs.into_iter().map(|((a,b),count)|json!({"left":a,"right":b,"distinct_line_count":count})).collect::<Vec<_>>(),
            "whole_unit_containment":{"eligible_units":eligible,"comparisons":eligible*docs.len(),"hits":contains}
        },
        "limits":["Whitespace is collapsed only; case, punctuation, operators and notation are preserved. This is a comparison key, not a TeX transform.",
            "Structure groups require at least 40 bytes, eight whitespace-delimited tokens, a masked number and differing normalized text; not a formula parser or equivalence proof.",
            "Document matching is neither a rendered-text extraction from markup nor a fuzzy text search; line break changes, paraphrases and inaccessible source are uncovered.",
            "No semantic or blind/exam overlap clearance; no deduplication, deletion or label correction is performed."]})
}

// A deliberately small brace scanner. Escapes and LaTeX line comments are
// respected. Packages, delimiters, environments, HTML and proof semantics are not checked.
pub(super) fn brace_status(s: &str, tex_comments: bool) -> &'static str {
    let mut depth = 0;
    let mut chars = s.chars();
    while let Some(ch) = chars.next() {
        match ch {
            '\\' => {
                chars.next();
            }
            '%' if tex_comments => {
                chars.by_ref().find(|c| *c == '\n');
            }
            '{' => depth += 1,
            '}' if depth == 0 => return "unmatched_closing_brace",
            '}' => depth -= 1,
            _ => {}
        }
    }
    if depth == 0 {
        "balanced_braces_only"
    } else {
        "unmatched_opening_brace"
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn keys_preserve_math_and_folding_is_conservative() {
        assert_eq!(keys("x + 2  =\n5").1, keys("x + 2 = 5").1);
        assert_ne!(keys("X + 2 = 5").1, keys("x + 2 = 5").1);
        assert_ne!(keys("x + 2 = 5").2, keys("x - 7 = 9").2);
        assert_eq!(keys("x + 2 = 5").2, keys("x + 28 = 97").2);
        assert_ne!(keys("u2 + z_2").2, keys("u3 + z_3").2);
    }

    #[test]
    fn brace_scan_handles_tex_escapes_comments_and_underflow() {
        assert_eq!(brace_status("{x% }\n \\} }", true), "balanced_braces_only");
        assert_eq!(brace_status(" } {", false), "unmatched_closing_brace");
        assert_eq!(brace_status("{ x", false), "unmatched_opening_brace");
    }

    #[test]
    fn structure_only_requires_different_normalized_forms() {
        let one = "Calculate the answer when the amount equal to 23 is added now.";
        let two = "Calculate the answer when the amount equal to 51 is added now.";
        let units = [
            Unit {
                id: "a".into(),
                group: "x",
                text: one.into(),
            },
            Unit {
                id: "b".into(),
                group: "y",
                text: two.into(),
            },
        ];
        let result = compare(&units, &[]);
        assert_eq!(result["normalized_whitespace"]["collision_groups"], 0);
        assert_eq!(
            result["strict_numeric_structure_hints"]["cross_group_collision_groups"],
            1
        );
    }
}
