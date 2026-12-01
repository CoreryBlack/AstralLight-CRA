#![forbid(unsafe_code)]

#[path = "corpus-freeze/synthetic.rs"]
mod synthetic;
#[cfg(feature = "tokenizer-smoke")]
#[path = "corpus-freeze/tokenizer.rs"]
mod tokenizer;

use std::collections::{BTreeMap, BTreeSet};
use std::error::Error;
use std::fs::{self, OpenOptions};
use std::io::{self, Write};
use std::path::Path;

use serde::Serialize;
use sha2::{Digest, Sha256};
use synthetic::{Answer, Family, GENERATOR_ID, Sample};

#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Split {
    Train,
    Validation,
    Test,
}

impl Split {
    const ALL: [Self; 3] = [Self::Train, Self::Validation, Self::Test];

    fn name(self) -> &'static str {
        match self {
            Self::Train => "train",
            Self::Validation => "validation",
            Self::Test => "test",
        }
    }
}

#[derive(Default)]
struct Frozen {
    files: BTreeMap<String, Vec<u8>>,
}

#[derive(Default)]
struct PartitionGuard {
    sources: BTreeMap<String, Split>,
    families: BTreeMap<String, Split>,
    prompts: BTreeSet<String>,
    identities: BTreeSet<String>,
}

impl PartitionGuard {
    fn add(
        &mut self,
        split: Split,
        source: &str,
        family: &str,
        prompt: &str,
        canonical: &str,
    ) -> io::Result<()> {
        fn belong(
            groups: &mut BTreeMap<String, Split>,
            name: &str,
            split: Split,
        ) -> io::Result<()> {
            if let Some(existing) = groups.get(name) {
                if *existing != split {
                    return Err(invalid(format!("partition conflict: {name}")));
                }
            } else {
                groups.insert(name.into(), split);
            }
            Ok(())
        }
        belong(&mut self.sources, source, split)?;
        belong(&mut self.families, family, split)?;
        let normalized = prompt
            .split_whitespace()
            .collect::<Vec<_>>()
            .join(" ")
            .to_ascii_lowercase();
        if !self.prompts.insert(normalized) || !self.identities.insert(canonical.into()) {
            return Err(invalid("duplicate normalized prompt or problem identity"));
        }
        Ok(())
    }
}

impl Frozen {
    fn build() -> io::Result<Self> {
        let mut bundle = Self::default();
        let mut guard = PartitionGuard::default();
        let mut counts = BTreeMap::new();
        let mut pairs = BTreeMap::<String, Vec<Answer>>::new();
        synthetic::generate(|sample: Sample| {
            let family = sample.task.family();
            let split = family.split();
            let prompt = sample.task.render();
            let key = sample.task.normalized_key();
            guard.add(split, &sample.source_group, family.id(), &prompt, &key)?;
            if sample.task.solve().as_ref() != Some(&sample.key) {
                return Err(invalid(format!("independent oracle disagrees for {key}")));
            }
            if let Some(pair) = sample.pair_id.as_ref() {
                pairs
                    .entry(pair.clone())
                    .or_default()
                    .push(sample.key.clone());
            }
            let id = hash(key.as_bytes());
            let answer = sample.key.display();
            *counts.entry(split).or_insert(0usize) += 1;
            bundle.push("index.jsonl", &serde_json::json!({
                "id":id,"split":split,"family":family.id(),"source_group":sample.source_group,
                "stratum":sample.stratum,"counterfactual_group":sample.pair_id,"canonical_key":key,
            }))?;
            if split == Split::Train {
                bundle.push(
                    "train.text.jsonl",
                    &serde_json::json!({"text":format!("{prompt}\nAnswer: {answer}")}),
                )?;
            } else {
                bundle.push(
                    &format!("{}.problems.jsonl", split.name()),
                    &serde_json::json!({"id":id,"prompt":prompt}),
                )?;
                bundle.push(
                    &format!("{}.answers.jsonl", split.name()),
                    &serde_json::json!({"id":id,"answer":answer}),
                )?;
            }
            Ok(())
        })?;
        if Split::ALL.iter().any(|split| !counts.contains_key(split))
            || guard.families.len() != Family::ALL.len()
        {
            return Err(invalid("missing planned split or family"));
        }
        if pairs.is_empty() || !pairs.values().all(|pair| matches!(pair.as_slice(), [Answer::Decision(false, a), Answer::Decision(true, b)] if *a == -*b && *b > 0)) {
            return Err(invalid("invalid reconstruction/control pairing"));
        }
        let file_hashes = bundle
            .files
            .iter()
            .map(|(name, bytes)| (name, hash(bytes)))
            .collect::<BTreeMap<_, _>>();
        let generator_hashes = BTreeMap::from([
            ("corpus-freeze.rs", hash(include_bytes!("corpus-freeze.rs"))),
            (
                "synthetic.rs",
                hash(include_bytes!("corpus-freeze/synthetic.rs")),
            ),
        ]);
        let mut manifest = serde_json::to_vec_pretty(&serde_json::json!({
            "schema": 1, "experiment": "CRA-EXP-001", "corpus_id": GENERATOR_ID,
            "status": "synthetic_smoke_only", "formal_training_ready": false, "blind_test": false,
            "counts": counts, "source_groups": guard.sources, "families": guard.families,
            "counterfactual_groups": pairs.len(), "generator_sha256": generator_hashes,
            "sha256": file_hashes, "tokenizer_fit_allowlist": ["train.text.jsonl"],
            "external_knowledge_access": {"transformer":"disabled","loop_transformer":"disabled","cra":"disabled"},
            "external_data_admitted": [],
        }))?;
        manifest.push(b'\n');
        bundle.files.insert("manifest.json".into(), manifest);
        Ok(bundle)
    }

    fn push(&mut self, name: &str, row: &impl Serialize) -> io::Result<()> {
        let bytes = self.files.entry(name.into()).or_default();
        serde_json::to_writer(&mut *bytes, row)?;
        bytes.push(b'\n');
        Ok(())
    }

    fn publish(&self, root: &Path) -> io::Result<()> {
        fs::create_dir(root)?;
        for (name, bytes) in self
            .files
            .iter()
            .filter(|(name, _)| *name != "manifest.json")
        {
            write_new(&root.join(name), bytes)?;
        }
        // A directory with an interrupted write has no completed manifest.
        write_new(&root.join("manifest.json"), &self.files["manifest.json"])
    }

    fn verify(&self, root: &Path) -> io::Result<()> {
        let names = fs::read_dir(root)?
            .map(|entry| {
                let entry = entry?;
                if !entry.file_type()?.is_file() {
                    return Err(invalid("non-regular corpus entry"));
                }
                entry
                    .file_name()
                    .into_string()
                    .map_err(|_| invalid("non-UTF-8 corpus file name"))
            })
            .collect::<io::Result<BTreeSet<_>>>()?;
        if names != self.files.keys().cloned().collect() {
            return Err(invalid("unexpected or missing corpus files"));
        }
        for (name, expected) in &self.files {
            let path = root.join(name);
            if fs::metadata(&path)?.len() != expected.len() as u64 || fs::read(&path)? != *expected
            {
                return Err(invalid(format!("frozen artifact mismatch: {name}")));
            }
        }
        Ok(())
    }
}

fn invalid(reason: impl Into<String>) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, reason.into())
}

fn hash(bytes: &[u8]) -> String {
    format!("{:x}", Sha256::digest(bytes))
}

fn write_new(path: &Path, bytes: &[u8]) -> io::Result<()> {
    let mut file = OpenOptions::new().write(true).create_new(true).open(path)?;
    file.write_all(bytes)?;
    file.sync_all()
}

fn main() -> Result<(), Box<dyn Error>> {
    let mut args = std::env::args_os().skip(1);
    let usage = "usage: corpus-freeze <freeze|verify> <bundle-directory> (tokenizer-smoke feature: audit-tokenizers <bundle-directory> <new-output-directory>)";
    let command = args.next().ok_or(usage)?;
    let root = args.next().ok_or(usage)?;
    let output = args.next();
    if args.next().is_some() {
        return Err(usage.into());
    }
    let root = Path::new(&root);
    let bundle = Frozen::build()?;
    match (command.to_str(), output) {
        (Some("freeze"), None) => bundle.publish(root)?,
        (Some("verify"), None) => (),
        #[cfg(feature = "tokenizer-smoke")]
        (Some("audit-tokenizers"), Some(output)) => {
            let actual = fs::read(root.join("train.text.jsonl"))?;
            if actual != bundle.files["train.text.jsonl"] {
                return Err(invalid("training shard differs from the pinned generator").into());
            }
            return tokenizer::audit(&actual, Path::new(&output))
                .map_err(|error| error.to_string().into());
        }
        _ => return Err(usage.into()),
    }
    bundle.verify(root)?;
    println!("Verified synthetic smoke bundle: {}", root.display());
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use synthetic::Task;

    #[test]
    fn contamination_guard_rejects_source_family_and_identity_collisions() {
        let mut guard = PartitionGuard::default();
        guard
            .add(Split::Train, "train-src", "train-family", "A + B", "a")
            .unwrap();
        assert!(
            guard
                .add(Split::Test, "train-src", "test-family", "B + C", "b")
                .is_err()
        );
        assert!(
            guard
                .add(Split::Test, "test-src", "train-family", "C + D", "c")
                .is_err()
        );
        assert!(
            guard
                .add(Split::Test, "test-src", "test-family", " a   + B ", "d")
                .is_err()
        );
        assert_eq!(
            Task::Add(4, 9).normalized_key(),
            Task::Add(9, 4).normalized_key()
        );
        let key = Task::Add(4, 9).normalized_key();
        guard
            .add(Split::Train, "train-src", "train-family", "4+9", &key)
            .unwrap();
        assert!(
            guard
                .add(
                    Split::Train,
                    "train-src",
                    "train-family",
                    "9+4",
                    &Task::Add(9, 4).normalized_key()
                )
                .is_err()
        );
    }

    #[test]
    fn frozen_inputs_are_deterministic_and_train_fit_is_text_only() {
        let a = Frozen::build().unwrap();
        let b = Frozen::build().unwrap();
        assert_eq!(a.files, b.files);
        let rows = |name: &str| {
            std::str::from_utf8(&a.files[name])
                .unwrap()
                .lines()
                .map(|row| serde_json::from_str::<serde_json::Value>(row).unwrap())
                .collect::<Vec<_>>()
        };
        assert_eq!(rows("train.text.jsonl").len(), 1896);
        assert_eq!(rows("validation.problems.jsonl").len(), 128);
        assert_eq!(rows("test.problems.jsonl").len(), 324);
        assert!(
            rows("train.text.jsonl")
                .iter()
                .all(|row| row.as_object().unwrap().len() == 1 && row["text"].is_string())
        );
        for split in ["validation", "test"] {
            let prompts = rows(&format!("{split}.problems.jsonl"));
            let answers = rows(&format!("{split}.answers.jsonl"));
            assert_eq!(prompts.len(), answers.len());
            assert!(prompts.iter().zip(answers).all(|(p, a)| p["id"] == a["id"]
                && p.get("answer").is_none()
                && a.get("prompt").is_none()));
        }
    }

    #[test]
    fn oracle_rejects_impossible_constraints() {
        assert_eq!(Task::Square { value: 15 }.solve(), None);
        assert_eq!(
            Task::SumProduct {
                sum: 9,
                product: 19
            }
            .solve(),
            None
        );
        assert_eq!(
            Task::SignedSquare {
                value: 16,
                proposed: 4,
                sign: -1
            }
            .solve(),
            Some(Answer::Decision(false, -4))
        );
    }
}
