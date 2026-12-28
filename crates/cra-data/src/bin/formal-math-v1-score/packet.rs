use super::evaluator;
use serde::Deserialize;
use serde_json::json;
use std::collections::BTreeSet;
use std::fs::File;
use std::io::{BufRead, BufReader, Read};
use std::path::Path;

#[derive(Deserialize)]
struct Reference {
    id: String,
    answer: ReferenceAnswer,
    validator: String,
}

#[derive(Deserialize)]
#[serde(untagged)]
enum ReferenceAnswer {
    Number(i64),
    Text(String),
}

pub fn verify_public(path: &Path) -> Result<serde_json::Value, Box<dyn std::error::Error>> {
    if !path.symlink_metadata()?.is_file() {
        return Err("public references must be a regular file".into());
    }
    let mut reader = BufReader::new(File::open(path)?);
    let mut buffer = Vec::new();
    let mut seen = BTreeSet::new();
    loop {
        buffer.clear();
        let bytes = (&mut reader).take(16_385).read_until(b'\n', &mut buffer)?;
        if bytes == 0 {
            break;
        }
        if bytes > 16_384 || buffer.last() != Some(&b'\n') || seen.len() >= 10_000 {
            return Err("invalid or oversized public reference file".into());
        }
        let Reference {
            id,
            answer,
            validator,
        } = serde_json::from_slice(&buffer)?;
        if id.len() != 64
            || !id.bytes().all(|b| b.is_ascii_hexdigit())
            || !seen.insert(id)
            || validator != "canonical_integer_exact_v1"
        {
            return Err("unexpected reference ID or validator".into());
        }
        let answer = match answer {
            ReferenceAnswer::Number(value) => value,
            ReferenceAnswer::Text(value) => value.parse::<i64>()?,
        };
        let expected = answer.to_string();
        let other = (i128::from(answer) + 1).to_string();
        for (output, truncated, outcome) in [
            (&expected, false, "correct"),
            (&other, false, "incorrect"),
            (&expected, true, "unscorable"),
        ] {
            let input = json!({"schema_version":"cra-math-v1-score/1","task":"v1_integer_reference","ref":expected,"output":output,"output_truncated":truncated});
            let result = evaluator::evaluate_request(&input.to_string());
            if !result.exit_success
                || result
                    .value
                    .get("outcome")
                    .and_then(super::json::Value::as_str)
                    != Some(outcome)
            {
                return Err("integer reference transport or scoring control disagreed".into());
            }
        }
    }
    if seen.is_empty() {
        return Err("empty public reference file".into());
    }
    Ok(
        json!({"status":"public_reference_wiring_only","references_checked":seen.len(),"controls_per_reference":["golden","off_by_one","truncated"],"model_scored":false,"formal":false}),
    )
}
