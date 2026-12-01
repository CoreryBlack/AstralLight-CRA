use std::collections::{BTreeSet, HashMap};
use std::error::Error;
use std::fs::File;
use std::io::{self, Read};
use std::path::{Component, Path, PathBuf};

use serde::Deserialize;
use sha2::{Digest, Sha256};

const AUTHORITY: &str = "experiments/manifests/corpus_manifest.json";
const RELEASES: &str = "data/corpus-store/approved";
const MAX_ARTIFACT_BYTES: u64 = 64 * 1024 * 1024;

#[derive(Deserialize)]
struct CorpusManifest {
    experiment: String,
    formal_tokenizer_release: Option<Release>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Release {
    split_index: Artifact,
    tokenizer_input: Artifact,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Artifact {
    path: PathBuf,
    sha256: String,
}

#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd, Deserialize)]
#[serde(rename_all = "snake_case")]
enum Split {
    Train,
    Validation,
    BlindTest,
    Exam,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct SplitIndex {
    schema_version: u32,
    experiment: String,
    rows: Vec<IndexedRow>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct IndexedRow {
    id: String,
    split: Split,
    source_group: String,
    family: String,
    canonical_identity: String,
    normalized_content_sha256: String,
    // Blind/exam rows carry exclusion keys only, never tokenizer payloads.
    approved_text_sha256: Option<String>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct TokenizerInput {
    schema_version: u32,
    admission: String,
    fit: Vec<TokenizerRow>,
    validation: Vec<TokenizerRow>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct TokenizerRow {
    id: String,
    family: String,
    text: String,
}

#[derive(serde::Serialize)]
pub struct ApprovedInput {
    pub input_path: PathBuf,
    pub input_sha256: String,
    pub split_index_sha256: String,
    pub fit_rows: usize,
    pub validation_rows: usize,
}

pub fn check(root: &Path) -> Result<ApprovedInput, Box<dyn Error + Send + Sync>> {
    let root = root.canonicalize()?;
    let authority = root.join(AUTHORITY);
    let manifest = read_local(&root, Path::new(AUTHORITY), |p| p == authority)?;
    let manifest: CorpusManifest = serde_json::from_slice(&manifest)?;
    if manifest.experiment != "CRA-EXP-001" {
        return Err(invalid("unexpected corpus authority").into());
    }
    let release = manifest.formal_tokenizer_release.ok_or_else(|| {
        io::Error::other("BLOCKED: no formal tokenizer release in the corpus manifest")
    })?;
    let index = serde_json::from_slice(&read_pinned(&root, &release.split_index)?)?;
    let input: TokenizerInput =
        serde_json::from_slice(&read_pinned(&root, &release.tokenizer_input)?)?;
    verify(&index, &input)?;
    Ok(ApprovedInput {
        input_path: root.join(release.tokenizer_input.path),
        input_sha256: release.tokenizer_input.sha256,
        split_index_sha256: release.split_index.sha256,
        fit_rows: input.fit.len(),
        validation_rows: input.validation.len(),
    })
}

fn verify(index: &SplitIndex, input: &TokenizerInput) -> io::Result<()> {
    if index.schema_version != 1
        || index.experiment != "CRA-EXP-001"
        || input.schema_version != 1
        || input.admission != "approved"
    {
        return Err(invalid("unexpected index or tokenizer-input contract"));
    }
    let mut ids = HashMap::new();
    let mut sources = HashMap::new();
    let mut families = HashMap::new();
    let mut identities = BTreeSet::new();
    let mut content = BTreeSet::new();
    let mut splits = BTreeSet::new();
    for row in &index.rows {
        if [
            &row.id,
            &row.source_group,
            &row.family,
            &row.canonical_identity,
        ]
        .iter()
        .any(|s| s.is_empty() || s.trim() != s.as_str())
            || !valid_hash(&row.normalized_content_sha256)
            || !identities.insert(&row.canonical_identity)
            || !content.insert(&row.normalized_content_sha256)
            || ids.insert(row.id.as_str(), row).is_some()
        {
            return Err(invalid("blank/duplicate split-index key or invalid digest"));
        }
        let has_payload = match &row.approved_text_sha256 {
            Some(digest) if valid_hash(digest) => true,
            Some(_) => return Err(invalid("malformed approved payload digest")),
            None => false,
        };
        if has_payload != matches!(row.split, Split::Train | Split::Validation) {
            return Err(invalid(
                "missing approved payload or held-out payload exposed",
            ));
        }
        add_group(&mut sources, &row.source_group, row.split, "source")?;
        add_group(&mut families, &row.family, row.split, "family")?;
        splits.insert(row.split);
    }
    if splits
        != BTreeSet::from([
            Split::Train,
            Split::Validation,
            Split::BlindTest,
            Split::Exam,
        ])
    {
        return Err(invalid(
            "formal train, validation, blind-test and exam indexes are required",
        ));
    }
    let mut selected = BTreeSet::new();
    for (split, rows) in [
        (Split::Train, &input.fit),
        (Split::Validation, &input.validation),
    ] {
        if rows.is_empty() {
            return Err(invalid("missing tokenizer fit or validation rows"));
        }
        for row in rows {
            let reviewed = ids
                .get(row.id.as_str())
                .ok_or_else(|| invalid("unindexed tokenizer row"))?;
            if reviewed.split != split || reviewed.family != row.family || !selected.insert(&row.id)
            {
                return Err(invalid(
                    "tokenizer row outside its approved split or family",
                ));
            }
            let normalized = row.text.split_whitespace().collect::<Vec<_>>().join(" ");
            if normalized.is_empty()
                || reviewed.approved_text_sha256.as_deref() != Some(&hash(row.text.as_bytes()))
                || reviewed.normalized_content_sha256 != hash(normalized.as_bytes())
            {
                return Err(invalid("tokenizer payload differs from approved text"));
            }
        }
    }
    Ok(())
}

fn add_group<'a>(
    groups: &mut HashMap<&'a str, Split>,
    group: &'a str,
    split: Split,
    kind: &str,
) -> io::Result<()> {
    if groups
        .insert(group, split)
        .is_some_and(|prior| prior != split)
    {
        return Err(invalid(format!(
            "{kind} occurs in multiple splits: {group}"
        )));
    }
    Ok(())
}

fn read_pinned(root: &Path, artifact: &Artifact) -> io::Result<Vec<u8>> {
    let release_root = root.join(RELEASES);
    let bytes = read_local(root, &artifact.path, |p| p.starts_with(&release_root))?;
    if hash(&bytes) != artifact.sha256 {
        return Err(invalid(format!(
            "artifact digest mismatch: {}",
            artifact.path.display()
        )));
    }
    Ok(bytes)
}

fn read_local(
    root: &Path,
    path: &Path,
    allowed: impl FnOnce(&Path) -> bool,
) -> io::Result<Vec<u8>> {
    if path.as_os_str().is_empty() || !path.components().all(|p| matches!(p, Component::Normal(_)))
    {
        return Err(invalid("artifact path must be project-relative"));
    }
    let path = root.join(path).canonicalize()?;
    if !path.starts_with(root) || !allowed(&path) || !path.is_file() {
        return Err(invalid(
            "artifact path is outside its approved project location",
        ));
    }
    let mut bytes = Vec::new();
    File::open(path)?
        .take(MAX_ARTIFACT_BYTES + 1)
        .read_to_end(&mut bytes)?;
    if bytes.len() as u64 > MAX_ARTIFACT_BYTES {
        return Err(invalid("artifact exceeds the bounded local verifier size"));
    }
    Ok(bytes)
}

fn valid_hash(text: &str) -> bool {
    text.len() == 64
        && text
            .bytes()
            .all(|c| c.is_ascii_digit() || (b'a'..=b'f').contains(&c))
}

fn hash(bytes: &[u8]) -> String {
    format!("{:x}", Sha256::digest(bytes))
}

fn invalid(message: impl Into<String>) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, message.into())
}

#[cfg(test)]
#[path = "formal_fit/tests.rs"]
mod tests;
