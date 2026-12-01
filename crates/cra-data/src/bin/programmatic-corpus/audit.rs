use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::fs::{self, File};
use std::io::{BufRead, BufReader};
use std::path::Path;

use serde::{Deserialize, Serialize};
use serde_json::Value;
use sha2::{Digest, Sha256};

use super::families::Rng;
use super::{GENERATOR, Result, audit_oracle, hash, quality_keys::stem_digest};

type DigestKey = [u8; 32];

#[derive(Default, Serialize)]
struct Collisions {
    within_bundle: usize,
    train_validation: usize,
    prior_train: usize,
    prior_validation: usize,
    prior_other_split: usize,
}

#[derive(Default)]
struct Seen {
    previous_train: HashSet<DigestKey>,
    previous_validation: HashSet<DigestKey>,
    current: HashMap<DigestKey, bool>,
}

impl Seen {
    fn add(&mut self, key: DigestKey, train: bool, collisions: &mut Collisions) {
        match self.current.entry(key) {
            std::collections::hash_map::Entry::Occupied(entry) if *entry.get() != train => {
                collisions.train_validation += 1;
            }
            std::collections::hash_map::Entry::Occupied(_) => collisions.within_bundle += 1,
            std::collections::hash_map::Entry::Vacant(entry) => {
                entry.insert(train);
            }
        }
        let prior_train = self.previous_train.contains(&key);
        let prior_validation = self.previous_validation.contains(&key);
        if train && prior_train {
            collisions.prior_train += 1;
        }
        if !train && prior_validation {
            collisions.prior_validation += 1;
        }
        if (train && prior_validation) || (!train && prior_train) {
            collisions.prior_other_split += 1;
        }
    }

    fn advance(&mut self) {
        for (key, train) in self.current.drain() {
            if train {
                self.previous_train.insert(key);
            } else {
                self.previous_validation.insert(key);
            }
        }
    }
}

#[derive(Default)]
pub struct Comparison {
    exact: Seen,
    prompt: Seen,
    stem: Seen,
    families: BTreeMap<String, bool>,
    validated_base: Option<String>,
}

#[derive(Default, Serialize)]
pub struct Report {
    bundle: String,
    generator: String,
    manifest_sha256: String,
    legacy: bool,
    train_rows: usize,
    validation_rows: usize,
    train_text_bytes: usize,
    validation_text_bytes: usize,
    answers_recomputed: usize,
    rows_replayed: usize,
    answer_mismatches: usize,
    malformed_text: usize,
    misleading_text: usize,
    exact_text: Collisions,
    normalized_prompt: Collisions,
    normalized_math_stem: Collisions,
    per_family: BTreeMap<String, FamilyReport>,
    examples: BTreeMap<String, String>,
    passed: bool,
}

#[derive(Default, Serialize)]
struct FamilyReport {
    rows: usize,
    answer_mismatches: usize,
    misleading_text: usize,
    repeated_stem_in_bundle: usize,
    repeated_training_stem_from_prior_bundle: usize,
    repair_yes: usize,
    repair_no: usize,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Text {
    text: String,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Row {
    id: String,
    split: String,
    family: String,
    level: u8,
    tags: Vec<String>,
    canonical_key: String,
    replay_seed: Option<u64>,
    bytes: usize,
    text_sha256: String,
}

impl Report {
    pub fn manifest_sha256(&self) -> &str {
        &self.manifest_sha256
    }

    pub fn require_clean(&self) -> Result<()> {
        if self.passed {
            Ok(())
        } else {
            Err(format!("corpus quality checks failed for {}", self.bundle).into())
        }
    }
}

pub fn audit(bundle: &Path, comparison: &mut Comparison) -> Result<Report> {
    let manifest_bytes = fs::read(bundle.join("manifest.json"))?;
    let manifest: Value = serde_json::from_slice(&manifest_bytes)?;
    let generator = manifest["generator"].as_str().ok_or("missing generator")?;
    let legacy = generator == "programmatic-math-v1";
    let excluded = manifest["excluded_training_manifest_sha256"].as_str();
    let reserve = excluded.is_some();
    if reserve
        && (excluded != comparison.validated_base.as_deref()
            || manifest["validation_policy"] != "use_validation_from_excluded_bundle")
    {
        return Err("audit reserve after its hash-pinned candidate bundle".into());
    }
    let prefix = if reserve { "reserve-" } else { "" };
    if (!legacy && generator != GENERATOR)
        || manifest["experiment"] != "CRA-EXP-001"
        || manifest["schema_version"] != 1
        || manifest["status"] != "training_candidate_not_admitted"
        || manifest["formal_admission"]
            != serde_json::json!({"training": false, "validation": false, "tokenizer_fit": false, "retrieval": false})
    {
        return Err("not a supported non-admitted programmatic bundle".into());
    }
    let mut report = Report {
        bundle: bundle.display().to_string(),
        generator: generator.to_string(),
        manifest_sha256: hash(&manifest_bytes),
        legacy,
        ..Report::default()
    };
    let mut index = Artifact::open(bundle, "index.jsonl")?;
    let mut train = Artifact::open(bundle, "train.text.jsonl")?;
    let mut validation = Artifact::open(bundle, "validation.text.jsonl")?;
    let mut levels = BTreeMap::new();
    let mut families = BTreeSet::new();
    let mut validation_families = BTreeSet::new();
    let mut line = String::new();
    let mut payload = String::new();
    let specs = super::families::families();
    let manifest_families = manifest["families"]
        .as_array()
        .ok_or("missing family inventory")?;
    if manifest_families.len() != specs.len() {
        return Err("incomplete family inventory".into());
    }
    for family in manifest_families {
        let id = family["id"].as_str().ok_or("missing family id")?;
        let split = family["split"].as_str().ok_or("missing family split")?;
        let spec = specs
            .iter()
            .find(|spec| spec.id == id)
            .ok_or("unknown family")?;
        let is_train = match (split, spec.split) {
            ("train", super::Split::Train) => true,
            ("validation", super::Split::Validation) => false,
            _ => return Err(format!("unexpected family split: {id}: {split}").into()),
        };
        if !families.insert(id)
            || comparison
                .families
                .get(id)
                .is_some_and(|&prior| prior != is_train)
        {
            return Err(format!("duplicate or cross-split family: {id}").into());
        }
        comparison.families.insert(id.to_string(), is_train);
        let count = family["count"].as_u64().ok_or("missing family count")?;
        if reserve && !is_train && count == 0 {
            continue;
        }
        if count == 0 || (reserve && !is_train) {
            return Err("invalid validation placement or empty family".into());
        }
        let artifact = if is_train {
            &mut train
        } else {
            validation_families.insert(id);
            &mut validation
        };
        for ordinal in 1..=count {
            if !index.next(&mut line)? || !artifact.next(&mut payload)? {
                return Err(format!("truncated rows for {id}").into());
            }
            let row: Row = serde_json::from_str(&line)?;
            let Text { text } = serde_json::from_str(&payload)?;
            let level_ok = row.level == spec.level || (id == "definite-integral" && row.level == 2);
            if row.id != format!("{prefix}{id}-{ordinal:06}")
                || row.split != split
                || row.family != id
                || !level_ok
                || row.tags != spec.tags
                || row.bytes != text.len()
                || row.text_sha256 != hash(text.as_bytes())
            {
                return Err(format!("index/payload mismatch for {id} row {ordinal}").into());
            }
            *levels.entry(row.level.to_string()).or_insert(0usize) += 1;
            if is_train {
                report.train_rows += 1;
                report.train_text_bytes += text.len();
            } else {
                report.validation_rows += 1;
                report.validation_text_bytes += text.len();
            }
            if !legacy {
                let mut rng = Rng::new(row.replay_seed.ok_or("missing replay seed")?);
                let replayed = spec
                    .make(&mut rng)
                    .ok_or("seed did not reproduce a problem")?;
                if replayed.text != text
                    || replayed.canonical_key != row.canonical_key
                    || replayed.level != row.level
                {
                    return Err(format!("prompt, steps or key failed replay: {}", row.id).into());
                }
                report.rows_replayed += 1;
            }
            check_row(&row, &text, is_train, comparison, &mut report)?;
        }
    }
    if index.next(&mut line)? || train.next(&mut line)? || validation.next(&mut line)? {
        return Err("unindexed rows after family inventory".into());
    }
    for artifact in [&index, &train, &validation] {
        artifact.verify(&manifest)?;
    }
    if manifest["counts"]
        != serde_json::json!({"train":report.train_rows,"validation":report.validation_rows,"total":report.train_rows + report.validation_rows})
        || manifest["levels"] != serde_json::to_value(levels)?
        || manifest["validation_families"] != serde_json::to_value(validation_families)?
        || manifest["bytes"]
            != serde_json::json!({"train":train.bytes,"validation":validation.bytes,"total":train.bytes + validation.bytes})
        || (!legacy
            && (manifest["token_estimate"]["tokens_mid"] != report.train_text_bytes * 2 / 7
                || manifest["model_text_bytes"]
                    != serde_json::json!({"train":report.train_text_bytes,"validation":report.validation_text_bytes})))
    {
        return Err("manifest count, level, split, byte or token estimate mismatch".into());
    }
    let collisions = [
        &report.exact_text,
        &report.normalized_prompt,
        &report.normalized_math_stem,
    ];
    let repair = &report.per_family["repair-linear-proposal"];
    let repair_balanced = repair.rows < 100
        || (45 * repair.rows..=55 * repair.rows).contains(&(100 * repair.repair_yes));
    report.passed = !legacy
        && repair_balanced
        && report.answer_mismatches == 0
        && report.malformed_text == 0
        && report.misleading_text == 0
        && collisions.into_iter().all(|counts| {
            counts.within_bundle == 0
                && counts.train_validation == 0
                && counts.prior_train == 0
                && counts.prior_other_split == 0
        });
    if report.passed && !reserve {
        comparison.validated_base = Some(report.manifest_sha256.clone());
    }
    Ok(report)
}

impl Comparison {
    pub fn advance(&mut self) {
        self.exact.advance();
        self.prompt.advance();
        self.stem.advance();
    }

    pub fn into_training_stems(mut self) -> HashSet<DigestKey> {
        let mut set = std::mem::take(&mut self.stem.previous_train);
        set.extend(
            self.stem
                .current
                .into_iter()
                .filter_map(|(key, train)| train.then_some(key)),
        );
        set
    }
}

fn key_family(key: &str) -> Option<&'static str> {
    Some(match key.split_once(':')?.0 {
        "linear" => "linear-equation",
        "repair" => "repair-linear-proposal",
        "system" => "two-variable-system",
        "systemexpr" => "system-then-expression",
        "quadratic" => "quadratic-integer-roots",
        "arith" => "arithmetic-series",
        "seriesmod" => "series-then-remainder",
        "geom" => "geometric-series",
        "ineq" => "integer-inequality-count",
        "gcd" => "gcd-lcm",
        "mod" => "modular-inverse",
        "deriv" => "polynomial-derivative",
        "int" => "definite-integral",
        "m2" => "matrix-2x2-determinant",
        "m3" => "matrix-3x3-determinant",
        "dice" => "dice-sum-count",
        _ => return None,
    })
}

fn check_row(
    row: &Row,
    text: &str,
    train: bool,
    comparison: &mut Comparison,
    report: &mut Report,
) -> Result<()> {
    if key_family(&row.canonical_key) != Some(&row.family) {
        return Err(format!("key/family mismatch: {}", row.id).into());
    }
    let stem = stem_digest(&row.canonical_key)?;
    let family = report.per_family.entry(row.family.clone()).or_default();
    family.rows += 1;
    if comparison.stem.current.contains_key(&stem) {
        family.repeated_stem_in_bundle += 1;
    }
    if train && comparison.stem.previous_train.contains(&stem) {
        family.repeated_training_stem_from_prior_bundle += 1;
    }
    comparison
        .stem
        .add(stem, train, &mut report.normalized_math_stem);
    comparison.exact.add(
        Sha256::digest(text.as_bytes()).into(),
        train,
        &mut report.exact_text,
    );
    let Some((prompt, steps, answer)) = sections(text) else {
        report.malformed_text += 1;
        report
            .examples
            .entry("malformed_text".into())
            .or_insert_with(|| row.id.clone());
        return Ok(());
    };
    let prompt = prompt
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ")
        .to_lowercase();
    comparison.prompt.add(
        Sha256::digest(prompt.as_bytes()).into(),
        train,
        &mut report.normalized_prompt,
    );
    if row.family == "repair-linear-proposal" {
        if answer.starts_with("yes, ") {
            family.repair_yes += 1;
        }
        if answer.starts_with("no, ") {
            family.repair_no += 1;
        }
    }
    let expected = audit_oracle::answer(&row.canonical_key);
    report.answers_recomputed += usize::from(expected.is_some());
    if expected.as_deref() != Some(answer) {
        report.answer_mismatches += 1;
        family.answer_mismatches += 1;
        report
            .examples
            .entry(format!("answer_mismatch/{}", row.family))
            .or_insert_with(|| format!("{}: got {answer}, expected {expected:?}", row.id));
    }
    if ["+ -", "·-", " - .", "= -0", "  "]
        .iter()
        .any(|marker| text.contains(marker))
        || (report.legacy && row.family == "repair-linear-proposal" && steps.contains("gives x ="))
    {
        report.misleading_text += 1;
        family.misleading_text += 1;
        report
            .examples
            .entry(format!("misleading_text/{}", row.family))
            .or_insert_with(|| row.id.clone());
    }
    Ok(())
}

fn sections(text: &str) -> Option<(&str, &str, &str)> {
    let (prompt, rest) = text
        .strip_prefix("Problem: ")?
        .split_once("\nSolution:\n")?;
    let (steps, answer) = rest.split_once("\nAnswer: ")?;
    if prompt.trim().is_empty()
        || answer.trim().is_empty()
        || answer.contains('\n')
        || text.chars().any(|c| c.is_control() && c != '\n')
        || steps.lines().count() < 2
        || steps.lines().enumerate().any(|(i, line)| {
            line.strip_prefix(&format!("{}. ", i + 1))
                .is_none_or(|step| step.trim().is_empty())
        })
    {
        return None;
    }
    Some((prompt, steps, answer))
}

struct Artifact {
    name: &'static str,
    reader: BufReader<File>,
    sha: Sha256,
    bytes: usize,
}

impl Artifact {
    fn open(bundle: &Path, name: &'static str) -> Result<Self> {
        let path = bundle.join(name);
        if !path.symlink_metadata()?.file_type().is_file() {
            return Err(format!("not a regular payload: {name}").into());
        }
        Ok(Self {
            name,
            reader: BufReader::new(File::open(path)?),
            sha: Sha256::new(),
            bytes: 0,
        })
    }

    fn next(&mut self, line: &mut String) -> Result<bool> {
        line.clear();
        let len = self.reader.read_line(line)?;
        if len == 0 {
            return Ok(false);
        }
        if !line.ends_with('\n') || len > 8192 {
            return Err(format!("invalid JSONL record in {}", self.name).into());
        }
        self.sha.update(line.as_bytes());
        self.bytes += len;
        Ok(true)
    }

    fn verify(&self, manifest: &Value) -> Result<()> {
        let record = &manifest["files"][self.name];
        let sha = format!("{:x}", self.sha.clone().finalize());
        if record["bytes"] != self.bytes || record["sha256"] != sha {
            return Err(format!("file digest/length mismatch: {}", self.name).into());
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn checks_solution_sections_and_numbering() {
        assert!(sections("Problem: p\nSolution:\n1. a\n2. b\nAnswer: z").is_some());
        for bad in [
            "Problem: p\nSolution:\n1. a\n3. b\nAnswer: z",
            "Problem: p\nSolution:\n1. a\n2. b\nAnswer: z\nAnswer: w",
            "Problem: p\nSolution:\n1. a\nAnswer: z",
        ] {
            assert!(sections(bad).is_none());
        }
    }

    #[test]
    fn distinguishes_shared_validation_from_training_duplicates_or_leakage() {
        let mut seen = Seen::default();
        let mut totals = Collisions::default();
        seen.add([0; 32], false, &mut totals);
        seen.add([1; 32], true, &mut totals);
        seen.advance();
        seen.add([0; 32], false, &mut totals);
        seen.add([0; 32], true, &mut totals);
        seen.add([1; 32], true, &mut totals);
        assert_eq!(totals.prior_validation, 1);
        assert_eq!(totals.prior_other_split, 1);
        assert_eq!(totals.prior_train, 1);
        assert_eq!(totals.train_validation, 1);
    }
}
