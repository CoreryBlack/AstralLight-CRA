use std::collections::BTreeSet;
use std::io;

use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

const MAX_INPUT_BYTES: usize = 64 * 1024 * 1024;
const MAX_ROWS_PER_SPLIT: usize = 500_000;
const MAX_LABEL_BYTES: usize = 4096;
const MAX_TEXT_BYTES: usize = 8 * 1024 * 1024;

#[derive(Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Row {
    pub id: String,
    pub family: String,
    pub text: String,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct InputDocument {
    schema_version: u32,
    admission: String,
    fit: Vec<Row>,
    validation: Vec<Row>,
}

pub(super) struct PreparedInput {
    pub fit: Vec<Row>,
    pub validation: Vec<Row>,
    pub fit_sha256: String,
    pub validation_sha256: String,
    pub fit_id_sha256: String,
    pub validation_id_sha256: String,
    pub fit_family_sha256: String,
    pub validation_family_sha256: String,
    pub fit_content_sha256: String,
    pub validation_content_sha256: String,
    pub fit_utf8_bytes: usize,
    pub validation_utf8_bytes: usize,
    pub fit_family_count: usize,
    pub validation_family_count: usize,
}

impl PreparedInput {
    pub fn parse(input_bytes: &[u8]) -> io::Result<Self> {
        if input_bytes.len() > MAX_INPUT_BYTES {
            return Err(invalid("input JSON exceeds the 512 MiB limit"));
        }
        let document: InputDocument = serde_json::from_slice(input_bytes)
            .map_err(|error| invalid(format!("invalid tokenizer input JSON: {error}")))?;
        if document.schema_version != 1 {
            return Err(invalid("schema_version must be 1"));
        }
        if document.admission != "approved" {
            return Err(invalid("input admission must be exactly `approved`"));
        }
        if document.fit.is_empty() || document.validation.is_empty() {
            return Err(invalid("fit and validation splits must both be nonempty"));
        }
        if document.fit.len() > MAX_ROWS_PER_SPLIT || document.validation.len() > MAX_ROWS_PER_SPLIT
        {
            return Err(invalid("a split exceeds the 500,000 row limit"));
        }

        let mut ids = BTreeSet::new();
        let mut fit_families = BTreeSet::new();
        let mut validation_families = BTreeSet::new();
        let mut normalized_contents = BTreeSet::new();
        validate_rows(
            &document.fit,
            "fit",
            &mut ids,
            &mut fit_families,
            &mut normalized_contents,
        )?;
        validate_rows(
            &document.validation,
            "validation",
            &mut ids,
            &mut validation_families,
            &mut normalized_contents,
        )?;
        if let Some(family) = fit_families.intersection(&validation_families).next() {
            return Err(invalid(format!(
                "fit and validation families overlap: {family}"
            )));
        }

        let fit_utf8_bytes = byte_count(&document.fit)?;
        let validation_utf8_bytes = byte_count(&document.validation)?;
        let fit_sha256 = rows_digest(&document.fit, false);
        let validation_sha256 = rows_digest(&document.validation, false);
        let fit_id_sha256 = string_set_digest(document.fit.iter().map(|row| row.id.as_str()));
        let validation_id_sha256 =
            string_set_digest(document.validation.iter().map(|row| row.id.as_str()));
        let fit_family_sha256 = string_set_digest(fit_families.iter().map(String::as_str));
        let validation_family_sha256 =
            string_set_digest(validation_families.iter().map(String::as_str));
        let fit_content_sha256 = content_set_digest(&document.fit);
        let validation_content_sha256 = content_set_digest(&document.validation);

        Ok(Self {
            fit: document.fit,
            validation: document.validation,
            fit_sha256,
            validation_sha256,
            fit_id_sha256,
            validation_id_sha256,
            fit_family_sha256,
            validation_family_sha256,
            fit_content_sha256,
            validation_content_sha256,
            fit_utf8_bytes,
            validation_utf8_bytes,
            fit_family_count: fit_families.len(),
            validation_family_count: validation_families.len(),
        })
    }
}

fn validate_rows(
    rows: &[Row],
    split: &str,
    ids: &mut BTreeSet<String>,
    families: &mut BTreeSet<String>,
    normalized_contents: &mut BTreeSet<[u8; 32]>,
) -> io::Result<()> {
    for (index, row) in rows.iter().enumerate() {
        if row.id.trim().is_empty()
            || row.family.trim().is_empty()
            || row.id.trim() != row.id
            || row.family.trim() != row.family
        {
            return Err(invalid(format!(
                "{split} row {} has an empty or padded id/family",
                index + 1
            )));
        }
        if row.id.len() > MAX_LABEL_BYTES || row.family.len() > MAX_LABEL_BYTES {
            return Err(invalid(format!(
                "{split} row {} id/family exceeds 4 KiB",
                index + 1
            )));
        }
        if row.text.trim().is_empty() {
            return Err(invalid(format!("{split} row {} has empty text", index + 1)));
        }
        if row.text.len() > MAX_TEXT_BYTES {
            return Err(invalid(format!(
                "{split} row {} text exceeds 8 MiB",
                index + 1
            )));
        }
        if !ids.insert(row.id.clone()) {
            return Err(invalid(format!("duplicate row id: {}", row.id)));
        }
        families.insert(row.family.clone());
        let normalized = row.text.split_whitespace().collect::<Vec<_>>().join(" ");
        let digest: [u8; 32] = Sha256::digest(normalized.as_bytes()).into();
        if !normalized_contents.insert(digest) {
            return Err(invalid(format!(
                "duplicate normalized text in fit/validation: {}",
                row.id
            )));
        }
    }
    Ok(())
}

fn byte_count(rows: &[Row]) -> io::Result<usize> {
    rows.iter().try_fold(0usize, |sum, row| {
        sum.checked_add(row.text.len())
            .ok_or_else(|| invalid("aggregate text byte count overflow"))
    })
}

fn rows_digest(rows: &[Row], normalize: bool) -> String {
    let mut digest = Sha256::new();
    for row in rows {
        update_framed(&mut digest, row.id.as_bytes());
        update_framed(&mut digest, row.family.as_bytes());
        let text = if normalize {
            row.text
                .split_whitespace()
                .collect::<Vec<_>>()
                .join(" ")
                .to_lowercase()
        } else {
            row.text.clone()
        };
        update_framed(&mut digest, text.as_bytes());
    }
    format!("{:x}", digest.finalize())
}

fn content_set_digest(rows: &[Row]) -> String {
    let mut contents = rows
        .iter()
        .map(|row| {
            row.text
                .split_whitespace()
                .collect::<Vec<_>>()
                .join(" ")
                .to_lowercase()
        })
        .collect::<Vec<_>>();
    contents.sort_unstable();
    let mut digest = Sha256::new();
    for content in contents {
        update_framed(&mut digest, content.as_bytes());
    }
    format!("{:x}", digest.finalize())
}

fn string_set_digest<'a>(strings: impl Iterator<Item = &'a str>) -> String {
    let mut values = strings.collect::<Vec<_>>();
    values.sort_unstable();
    let mut digest = Sha256::new();
    for value in values {
        update_framed(&mut digest, value.as_bytes());
    }
    format!("{:x}", digest.finalize())
}

fn update_framed(digest: &mut Sha256, bytes: &[u8]) {
    digest.update((bytes.len() as u64).to_le_bytes());
    digest.update(bytes);
}

fn invalid(message: impl Into<String>) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, message.into())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn input(fit: Vec<Row>, validation: Vec<Row>) -> Vec<u8> {
        serde_json::to_vec(&serde_json::json!({
            "schema_version": 1,
            "admission": "approved",
            "fit": fit,
            "validation": validation,
        }))
        .unwrap()
    }

    fn row(id: &str, family: &str, text: &str) -> Row {
        Row {
            id: id.into(),
            family: family.into(),
            text: text.into(),
        }
    }

    #[test]
    fn accepts_separate_approved_fit_and_selection_splits() {
        let prepared = PreparedInput::parse(&input(
            vec![row("fit-1", "book-a", "Proof of the theorem.")],
            vec![row("val-1", "book-b", "A separate validation statement.")],
        ))
        .unwrap();
        assert_eq!(prepared.fit.len(), 1);
        assert_eq!(prepared.validation.len(), 1);
        assert_ne!(prepared.fit_sha256, prepared.validation_sha256);
        assert_eq!(prepared.fit_family_count, 1);
        assert_eq!(prepared.validation_family_count, 1);
    }

    #[test]
    fn content_dedup_collapses_whitespace_without_case_folding() {
        let prepared = PreparedInput::parse(&input(
            vec![row("fit-1", "book-a", "x + Y = 1")],
            vec![row("val-1", "book-b", "X + Y = 1")],
        ))
        .unwrap();
        assert_eq!(prepared.fit.len(), 1);
        assert_eq!(prepared.validation.len(), 1);
    }

    #[test]
    fn rejects_unapproved_or_unknown_top_level_data() {
        let unapproved = br#"{"schema_version":1,"admission":"pending","fit":[{"id":"a","family":"fa","text":"alpha"}],"validation":[{"id":"b","family":"fb","text":"beta"}]}"#;
        assert!(PreparedInput::parse(unapproved).is_err());

        let unknown = br#"{"schema_version":1,"admission":"approved","test":[],"fit":[{"id":"a","family":"fa","text":"alpha"}],"validation":[{"id":"b","family":"fb","text":"beta"}]}"#;
        assert!(PreparedInput::parse(unknown).is_err());
    }

    #[test]
    fn rejects_empty_splits_duplicate_ids_family_overlap_and_content_overlap() {
        assert!(PreparedInput::parse(&input(vec![], vec![row("b", "fb", "beta")])).is_err());
        assert!(
            PreparedInput::parse(&input(
                vec![row("same", "fa", "alpha")],
                vec![row("same", "fb", "beta")],
            ))
            .is_err()
        );
        assert!(
            PreparedInput::parse(&input(
                vec![row("a", "same-family", "alpha")],
                vec![row("b", "same-family", "beta")],
            ))
            .is_err()
        );
        assert!(
            PreparedInput::parse(&input(
                vec![row("a", "fa", "Alpha  \nBeta")],
                vec![row("b", "fb", "Alpha Beta")],
            ))
            .is_err()
        );
    }

    #[test]
    fn rejects_empty_text_and_extra_row_fields() {
        assert!(
            PreparedInput::parse(&input(
                vec![row("a", "fa", "  ")],
                vec![row("b", "fb", "beta")],
            ))
            .is_err()
        );
        let extra = br#"{"schema_version":1,"admission":"approved","fit":[{"id":"a","family":"fa","text":"alpha","split":"test"}],"validation":[{"id":"b","family":"fb","text":"beta"}]}"#;
        assert!(PreparedInput::parse(extra).is_err());
    }
}
