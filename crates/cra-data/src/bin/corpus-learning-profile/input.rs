use crate::{Result, digest_hex, require};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::collections::BTreeMap;
use std::fs::File;
use std::io::{BufRead, BufReader};
use std::path::Path;

pub const MAIN_SHA: &str = "a56c44b6b8c4130e37c69d06c0deb13490b0550df9d0003cb06ce17144c941d9";

pub struct BundleSpec {
    pub name: &'static str,
    pub sha: &'static str,
    pub train: usize,
    pub validation: usize,
    pub reserve: bool,
}

pub const BUNDLES: [BundleSpec; 2] = [
    BundleSpec {
        name: "programmatic-math-v2",
        sha: MAIN_SHA,
        train: 285_000,
        validation: 10_500,
        reserve: false,
    },
    BundleSpec {
        name: "programmatic-math-reserve-v2",
        sha: "7393cf8b5e0cb13eecd4afd167d407e091589ef24cd1f0327e7ebc5001b35656",
        train: 1_096_000,
        validation: 0,
        reserve: true,
    },
];

#[derive(Deserialize)]
pub struct Manifest {
    pub generator: String,
    pub status: String,
    pub counts: BTreeMap<String, usize>,
    pub bytes: BTreeMap<String, usize>,
    pub model_text_bytes: BTreeMap<String, usize>,
    pub excluded_training_manifest_sha256: Option<String>,
    pub validation_families: Vec<String>,
    pub levels: BTreeMap<String, usize>,
    pub families: Vec<Family>,
    pub files: BTreeMap<String, FilePin>,
    pub formal_admission: BTreeMap<String, bool>,
}

#[derive(Deserialize)]
pub struct Family {
    pub id: String,
    pub split: String,
    pub level: u8,
    pub tags: Vec<String>,
    pub count: usize,
}

#[derive(Deserialize, Serialize)]
pub struct FilePin {
    pub bytes: usize,
    pub sha256: String,
}

impl Manifest {
    pub fn load(path: &Path, pins: &BundleSpec) -> Result<Self> {
        let bytes = std::fs::read(path.join("manifest.json"))?;
        require(
            digest_hex(&bytes) == pins.sha,
            format!("manifest pin mismatch for {}", pins.name),
        )?;
        let m: Self = serde_json::from_slice(&bytes)?;
        require(
            m.generator == "programmatic-math-v2"
                && m.status == "training_candidate_not_admitted"
                && m.formal_admission
                    == BTreeMap::from([
                        ("retrieval".into(), false),
                        ("tokenizer_fit".into(), false),
                        ("training".into(), false),
                        ("validation".into(), false),
                    ])
                && m.excluded_training_manifest_sha256.as_deref()
                    == pins.reserve.then_some(MAIN_SHA),
            "wrong bundle provenance or scope",
        )?;
        require(
            m.counts.get("train") == Some(&pins.train)
                && m.counts.get("validation") == Some(&pins.validation)
                && m.counts.get("total") == Some(&(pins.train + pins.validation)),
            "unexpected manifest row counts",
        )?;
        require(
            m.files.len() == 3 && m.files.contains_key("index.jsonl"),
            "invalid manifest file set",
        )?;
        Ok(m)
    }
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Row<'a> {
    pub bytes: usize,
    pub canonical_key: &'a str,
    pub family: &'a str,
    pub id: &'a str,
    pub level: u8,
    #[serde(rename = "replay_seed")]
    pub _replay_seed: u64,
    pub split: &'a str,
    pub tags: Vec<&'a str>,
    pub text_sha256: &'a str,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Payload {
    pub text: String,
}

pub struct Stream {
    path: std::path::PathBuf,
    reader: BufReader<File>,
    sha: Sha256,
    bytes: usize,
}

impl Stream {
    pub fn open(dir: &Path, name: &str) -> Result<Self> {
        let path = dir.join(name);
        require(
            path.symlink_metadata()?.file_type().is_file(),
            format!("non-regular shard: {}", path.display()),
        )?;
        let reader = BufReader::with_capacity(256 * 1024, File::open(&path)?);
        Ok(Self {
            path,
            reader,
            sha: Sha256::new(),
            bytes: 0,
        })
    }

    pub fn next(&mut self, line: &mut String) -> Result<bool> {
        line.clear();
        use std::io::Read;
        let n = self.reader.by_ref().take(8193).read_line(line)?;
        if n == 0 {
            return Ok(false);
        }
        require(
            line.ends_with('\n') && n <= 8192,
            format!(
                "invalid JSONL record in {} at byte {}",
                self.path.display(),
                self.bytes
            ),
        )?;
        self.bytes += n;
        self.sha.update(line.as_bytes());
        Ok(true)
    }

    pub fn verify(self, pin: &FilePin) -> Result<()> {
        require(
            self.bytes == pin.bytes && format!("{:x}", self.sha.finalize()) == pin.sha256,
            format!(
                "file byte count or SHA-256 mismatch: {}",
                self.path.display()
            ),
        )
    }
}
