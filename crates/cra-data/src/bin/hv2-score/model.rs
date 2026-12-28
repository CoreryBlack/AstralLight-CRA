use crate::math;
use serde::de::{MapAccess, Visitor};
use serde::{Deserialize, Deserializer};
use std::collections::{BTreeMap, BTreeSet};
use std::fmt;
use std::fs::File;
use std::io::{self, BufRead, BufReader};
use std::path::PathBuf;

const MAX_JSONL_LINE_BYTES: usize = 1_048_576;
const MAX_ROWS: usize = 1_000_000;
const MAX_OUTPUT_BYTES: usize = 65_536;

#[derive(Clone, Copy, Debug, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum AnswerKind {
    Scalar,
    Pair,
    Set,
    Matrix,
    FormalExpression,
}

impl AnswerKind {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Scalar => "scalar",
            Self::Pair => "pair",
            Self::Set => "set",
            Self::Matrix => "matrix",
            Self::FormalExpression => "formal_expression",
        }
    }
}

#[derive(Clone, Copy, Debug, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum Variant {
    Base,
    Sensitivity,
    Invariance,
}

#[derive(Debug, Default)]
pub struct UniqueStringMap(pub BTreeMap<String, String>);

impl<'de> Deserialize<'de> for UniqueStringMap {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: Deserializer<'de>,
    {
        struct UniqueMapVisitor;

        impl<'de> Visitor<'de> for UniqueMapVisitor {
            type Value = UniqueStringMap;

            fn expecting(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
                formatter.write_str("a map with unique string keys and string values")
            }

            fn visit_map<A>(self, mut access: A) -> Result<Self::Value, A::Error>
            where
                A: MapAccess<'de>,
            {
                let mut values = BTreeMap::new();
                while let Some((key, value)) = access.next_entry::<String, String>()? {
                    if values.insert(key.clone(), value).is_some() {
                        return Err(serde::de::Error::custom(format!(
                            "duplicate steps key '{key}'"
                        )));
                    }
                }
                Ok(UniqueStringMap(values))
            }
        }

        deserializer.deserialize_map(UniqueMapVisitor)
    }
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct ReferenceRow {
    id: String,
    group: String,
    stratum: String,
    answer: String,
    answer_kind: AnswerKind,
    steps: UniqueStringMap,
    #[serde(default)]
    accepted_answers: Vec<String>,
    cluster: String,
    #[serde(default)]
    variant: Option<Variant>,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct PredictionRow {
    id: String,
    output: String,
    #[serde(default)]
    truncated: bool,
}

#[derive(Clone, Debug)]
pub struct AcceptedAnswer {
    pub text: String,
    pub signature: String,
}

#[derive(Clone, Debug)]
pub struct StepValue {
    pub answer_kind: String,
    pub text: String,
}

#[derive(Clone, Debug)]
pub struct Reference {
    pub id: String,
    pub group: String,
    pub stratum: String,
    pub answer_kind: AnswerKind,
    pub steps: BTreeMap<String, StepValue>,
    pub accepted_answers: Vec<AcceptedAnswer>,
    pub cluster: String,
    pub variant: Option<Variant>,
}

#[derive(Clone, Debug)]
pub struct Prediction {
    pub output: String,
    pub truncated: bool,
}

#[derive(Clone, Debug)]
pub struct Dataset {
    pub references: Vec<Reference>,
    pub predictions: BTreeMap<String, Prediction>,
}

pub fn load(
    reference_path: std::ffi::OsString,
    prediction_path: std::ffi::OsString,
) -> Result<Dataset, String> {
    let reference_path = PathBuf::from(reference_path);
    let prediction_path = PathBuf::from(prediction_path);
    let raw_references = read_jsonl::<ReferenceRow>(&reference_path)?;
    let raw_predictions = read_jsonl::<PredictionRow>(&prediction_path)?;

    let mut reference_ids = BTreeSet::new();
    let mut references = Vec::with_capacity(raw_references.len());
    for row in raw_references {
        validate_identifier(&row.id, "reference id")?;
        if !reference_ids.insert(row.id.clone()) {
            return Err(format!("duplicate reference id '{}'", row.id));
        }
        validate_nonempty(&row.group, "group", &row.id)?;
        validate_nonempty(&row.stratum, "stratum", &row.id)?;
        validate_nonempty(&row.cluster, "cluster", &row.id)?;
        let kind = row.answer_kind.as_str();
        let mut accepted_answers = Vec::with_capacity(row.accepted_answers.len() + 1);
        let mut exact_answers = BTreeSet::new();
        for (answer_index, answer) in std::iter::once(&row.answer)
            .chain(row.accepted_answers.iter())
            .enumerate()
        {
            let text = answer.trim().to_owned();
            if text.is_empty() {
                return Err(format!(
                    "reference '{}' has an empty accepted answer",
                    row.id
                ));
            }
            if !exact_answers.insert(text.clone()) {
                return Err(format!(
                    "reference '{}' has a duplicate accepted answer at index {}",
                    row.id, answer_index
                ));
            }
            let signature = math::normalize(kind, &text)
                .map_err(|error| format!("reference '{}' answer is invalid: {error}", row.id))?;
            accepted_answers.push(AcceptedAnswer { text, signature });
        }
        let steps = row
            .steps
            .0
            .into_iter()
            .map(|(label, text)| {
                validate_step_label(&label).map_err(|error| {
                    format!("reference '{}' has an invalid step label: {error}", row.id)
                })?;
                let answer_kind = math::infer_step_kind(&text).map_err(|error| {
                    format!("reference '{}' step '{label}' is invalid: {error}", row.id)
                })?;
                math::normalize(answer_kind, &text).map_err(|error| {
                    format!("reference '{}' step '{label}' is invalid: {error}", row.id)
                })?;
                Ok((
                    label,
                    StepValue {
                        answer_kind: answer_kind.to_owned(),
                        text,
                    },
                ))
            })
            .collect::<Result<BTreeMap<_, _>, String>>()?;
        references.push(Reference {
            id: row.id,
            group: row.group,
            stratum: row.stratum,
            answer_kind: row.answer_kind,
            steps,
            accepted_answers,
            cluster: row.cluster,
            variant: row.variant,
        });
    }

    let mut predictions = BTreeMap::new();
    for row in raw_predictions {
        validate_identifier(&row.id, "prediction id")?;
        if row.output.len() > MAX_OUTPUT_BYTES {
            return Err(format!(
                "prediction '{}' output exceeds {MAX_OUTPUT_BYTES} bytes",
                row.id
            ));
        }
        if predictions
            .insert(
                row.id.clone(),
                Prediction {
                    output: row.output,
                    truncated: row.truncated,
                },
            )
            .is_some()
        {
            return Err(format!("duplicate prediction id '{}'", row.id));
        }
    }
    for prediction_id in predictions.keys() {
        if !reference_ids.contains(prediction_id) {
            return Err(format!("prediction '{}' has no reference", prediction_id));
        }
    }
    Ok(Dataset {
        references,
        predictions,
    })
}

fn validate_identifier(value: &str, field: &str) -> Result<(), String> {
    if value.trim().is_empty() || value.trim() != value {
        return Err(format!(
            "{field} must be nonempty and have no outer whitespace"
        ));
    }
    Ok(())
}

fn validate_nonempty(value: &str, field: &str, id: &str) -> Result<(), String> {
    if value.trim().is_empty() {
        return Err(format!("reference '{id}' has an empty {field}"));
    }
    Ok(())
}

fn validate_step_label(label: &str) -> Result<(), String> {
    if label.is_empty()
        || !label
            .bytes()
            .all(|byte| byte.is_ascii_alphanumeric() || matches!(byte, b'_' | b'-' | b'.'))
    {
        return Err(format!("'{label}' is not an ASCII step identifier"));
    }
    Ok(())
}

fn read_jsonl<T: for<'de> Deserialize<'de>>(path: &PathBuf) -> Result<Vec<T>, String> {
    let file =
        File::open(path).map_err(|error| format!("cannot open {}: {error}", path.display()))?;
    let mut reader = BufReader::new(file);
    let mut rows = Vec::new();
    let mut line = Vec::new();
    let mut line_number = 0usize;
    while read_bounded_line(&mut reader, &mut line)
        .map_err(|error| format!("cannot read {}: {error}", path.display()))?
    {
        line_number += 1;
        if line.iter().all(u8::is_ascii_whitespace) {
            line.clear();
            continue;
        }
        let value = serde_json::from_slice::<T>(&line).map_err(|error| {
            format!(
                "invalid JSONL row in {} at line {line_number}: {error}",
                path.display()
            )
        })?;
        rows.push(value);
        if rows.len() > MAX_ROWS {
            return Err(format!("{} exceeds {MAX_ROWS} rows", path.display()));
        }
        line.clear();
    }
    Ok(rows)
}

fn read_bounded_line(reader: &mut BufReader<File>, line: &mut Vec<u8>) -> io::Result<bool> {
    line.clear();
    loop {
        let available = reader.fill_buf()?;
        if available.is_empty() {
            return Ok(!line.is_empty());
        }
        let newline = available.iter().position(|byte| *byte == b'\n');
        let length = newline.map_or(available.len(), |index| index + 1);
        if line.len() + length > MAX_JSONL_LINE_BYTES {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!("JSONL line exceeds {MAX_JSONL_LINE_BYTES} bytes"),
            ));
        }
        line.extend_from_slice(&available[..length]);
        reader.consume(length);
        if newline.is_some() {
            if line.last() == Some(&b'\n') {
                line.pop();
            }
            if line.last() == Some(&b'\r') {
                line.pop();
            }
            return Ok(true);
        }
    }
}
