use super::{FINGERPRINT_VERSION, Result, lower_hex, require, sha256};
use serde::Deserialize;
use serde_json::{Value, json};
use std::collections::BTreeSet;
use std::path::Path;

// This allowlist is a structural contract, not a covert-channel or rights detector.
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Envelope<T> {
    schema: String,
    fingerprint_version: String,
    records: Vec<T>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Identity {
    id: String,
    source_id: String,
    source_family: String,
    source_revision: String,
    source_artifact_sha256: String,
    locator_sha256: String,
    exact_sha256: String,
    normalized_sha256: String,
    structure_sha256: String,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Reviewed {
    identity: Identity,
    license_evidence_sha256: String,
    syntax_review_sha256: String,
    math_review_sha256: String,
}

#[derive(Deserialize)]
#[serde(rename_all = "snake_case")]
enum Holdout {
    Blind,
    Exam,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Excluded {
    identity: Identity,
    holdout: Holdout,
}

const REVIEW: &str = "cra-reviewed-source-metadata-v1";
const EXCLUSION: &str = "cra-private-exclusion-index-v1";

fn opaque(s: &str) -> bool {
    (1..=96).contains(&s.len())
        && s.starts_with(|c: char| c.is_ascii_lowercase() || c.is_ascii_digit())
        && s.bytes()
            .all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || b == b'-')
}

fn digest(s: &str) -> bool {
    lower_hex(s, 64) && s.bytes().any(|b| b != b'0')
}

impl Identity {
    fn keys(&self) -> Result<[&str; 8]> {
        require(
            [&self.id, &self.source_id, &self.source_family]
                .into_iter()
                .all(|s| opaque(s))
                && (lower_hex(&self.source_revision, 40) || digest(&self.source_revision))
                && self.source_revision.bytes().any(|b| b != b'0')
                && [
                    &self.source_artifact_sha256,
                    &self.locator_sha256,
                    &self.exact_sha256,
                    &self.normalized_sha256,
                    &self.structure_sha256,
                ]
                .into_iter()
                .all(|s| digest(s)),
            "invalid identity metadata",
        )?;
        Ok([
            &self.id,
            &self.source_id,
            &self.source_family,
            &self.source_revision,
            &self.source_artifact_sha256,
            &self.locator_sha256,
            &self.exact_sha256,
            &self.normalized_sha256,
        ]
        .map(String::as_str))
    }
}

#[derive(Default)]
struct Index<'a> {
    // Distinct namespaces prevent comparing (e.g.) a source digest to a prompt digest.
    keys: [BTreeSet<&'a str>; 9],
}

impl<'a> Index<'a> {
    fn add(&mut self, row: &'a Identity) -> Result<()> {
        let keys = row.keys()?;
        require(self.keys[0].insert(keys[0]), "duplicate record id")?;
        for (set, value) in self.keys.iter_mut().skip(1).zip(
            keys.into_iter()
                .skip(1)
                .chain([row.structure_sha256.as_str()]),
        ) {
            set.insert(value);
        }
        Ok(())
    }

    fn disjoint(&self, other: &Self) -> bool {
        self.keys
            .iter()
            .zip(&other.keys)
            .all(|(left, right)| left.is_disjoint(right))
    }
}

fn validate(review: &[u8], private: &[u8], expected: Option<&str>) -> Result<Value> {
    require(
        expected.is_some_and(|s| digest(s) && sha256(private) == s),
        "private exclusion index hash missing or mismatched",
    )?;
    let review: Envelope<Reviewed> =
        serde_json::from_slice(review).map_err(|_| "invalid review metadata schema")?;
    let private: Envelope<Excluded> =
        serde_json::from_slice(private).map_err(|_| "invalid private exclusion metadata schema")?;
    require(
        review.schema == REVIEW
            && private.schema == EXCLUSION
            && review.fingerprint_version == FINGERPRINT_VERSION
            && private.fingerprint_version == FINGERPRINT_VERSION,
        "schema or fingerprint version mismatch",
    )?;
    require(!review.records.is_empty(), "empty review metadata")?;
    let (mut reviewed, mut blind, mut exam) =
        (Index::default(), Index::default(), Index::default());
    for row in &review.records {
        require(
            [
                &row.license_evidence_sha256,
                &row.syntax_review_sha256,
                &row.math_review_sha256,
            ]
            .into_iter()
            .all(|s| digest(s)),
            "missing or invalid review evidence digest",
        )?;
        reviewed.add(&row.identity)?;
    }
    for row in &private.records {
        match row.holdout {
            Holdout::Blind => blind.add(&row.identity)?,
            Holdout::Exam => exam.add(&row.identity)?,
        }
    }
    require(
        !blind.keys[0].is_empty() && !exam.keys[0].is_empty(),
        "blind or exam exclusion partition empty",
    )?;
    require(
        reviewed.disjoint(&blind) && reviewed.disjoint(&exam) && blind.disjoint(&exam),
        "exclusion overlap",
    )?;
    Ok(
        json!({"status":"metadata_disjoint_only", "review_count":review.records.len(),
        "blind_count":blind.keys[0].len(), "exam_count":exam.keys[0].len(),
        "formal_admission":false, "semantic_clearance":false}),
    )
}

pub(super) fn run(review: &Path, private: &Path, expected: Option<&str>) -> Result<Value> {
    validate(
        &std::fs::read(review).map_err(|_| "unable to read review metadata")?,
        &std::fs::read(private).map_err(|_| "unable to read private exclusion metadata")?,
        expected,
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    fn identity(n: u8) -> Value {
        let h = |field| sha256([n, field]);
        json!({"id":format!("r-{n}"),"source_id":format!("s-{n}"),"source_family":format!("f-{n}"),
            "source_revision":h(1),"source_artifact_sha256":h(2),"locator_sha256":h(3),
            "exact_sha256":h(4),"normalized_sha256":h(5),"structure_sha256":h(6)})
    }

    fn fixture() -> (Value, Value) {
        (
            json!({"schema":REVIEW,"fingerprint_version":FINGERPRINT_VERSION,"records":[
            {"identity":identity(1),"license_evidence_sha256":sha256("license"),
             "syntax_review_sha256":sha256("syntax"),"math_review_sha256":sha256("math")}]}),
            json!({"schema":EXCLUSION,"fingerprint_version":FINGERPRINT_VERSION,"records":[
            {"identity":identity(2),"holdout":"blind"},{"identity":identity(3),"holdout":"exam"}]}),
        )
    }

    fn check(review: &Value, private: &Value) -> Result<Value> {
        let private = serde_json::to_vec(private)?;
        validate(
            &serde_json::to_vec(review)?,
            &private,
            Some(&sha256(&private)),
        )
    }

    #[test]
    fn accepts_metadata_only_and_returns_no_private_identity() {
        let (review, private) = fixture();
        let out = check(&review, &private).unwrap();
        assert_eq!(
            out,
            json!({"status":"metadata_disjoint_only","review_count":1,"blind_count":1,
            "exam_count":1,"formal_admission":false,"semantic_clearance":false})
        );
    }

    #[test]
    fn each_identity_field_blocks_all_partition_pairs() {
        let keys = identity(1)
            .as_object()
            .unwrap()
            .keys()
            .cloned()
            .collect::<Vec<_>>();
        for key in keys {
            for i in [0, 1] {
                let (review, mut private) = fixture();
                private["records"][i]["identity"][&key] =
                    review["records"][0]["identity"][&key].clone();
                assert_eq!(
                    check(&review, &private).unwrap_err().to_string(),
                    "exclusion overlap",
                    "{key}"
                );
            }
            let (review, mut private) = fixture();
            private["records"][1]["identity"][&key] =
                private["records"][0]["identity"][&key].clone();
            assert_eq!(
                check(&review, &private).unwrap_err().to_string(),
                "exclusion overlap",
                "{key}"
            );
        }
    }

    #[test]
    fn fails_closed_for_empty_unpinned_duplicate_or_payload_inputs() {
        let (review, private) = fixture();
        assert!(validate(b"{}", b"{}", Some(&sha256("wrong"))).is_err());
        let mut ed = private.clone();
        ed["records"].as_array_mut().unwrap().pop();
        assert!(check(&review, &ed).is_err());
        let mut ed = private.clone();
        ed["records"]
            .as_array_mut()
            .unwrap()
            .push(private["records"][0].clone());
        assert!(check(&review, &ed).is_err());
        let mut ed = private;
        ed["records"][1]["identity"]["problem"] = json!("never log this");
        assert_eq!(
            check(&review, &ed).unwrap_err().to_string(),
            "invalid private exclusion metadata schema"
        );
        let mut ed = review;
        ed["records"][0]["math_review_sha256"] = json!("0".repeat(64));
        assert!(check(&ed, &fixture().1).is_err());
    }
}
