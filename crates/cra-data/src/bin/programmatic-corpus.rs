#![forbid(unsafe_code)]

#[path = "programmatic-corpus/audit.rs"]
mod audit;
#[path = "programmatic-corpus/audit_oracle.rs"]
mod audit_oracle;
#[path = "programmatic-corpus/families.rs"]
mod families;
#[path = "programmatic-corpus/quality_keys.rs"]
mod quality_keys;

use std::collections::{BTreeMap, BTreeSet, HashSet};
use std::error::Error;
use std::fs::{self, OpenOptions};
use std::io::Write;
use std::path::{Path, PathBuf};

use families::{Family, Problem, Rng, Split, collect, families};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};

type Result<T> = std::result::Result<T, Box<dyn Error + Send + Sync>>;

const GENERATOR: &str = "programmatic-math-v2";
const DEFAULT_SEED: u64 = 0x4352_412D_4D41_5448;
const PILOT_TOKENS: u64 = 16_777_216;
const FORMAL_TOKENS: u64 = 268_435_456;

fn main() -> Result<()> {
    let mut output = None;
    let mut scale = 1usize;
    let mut validation_scale = 1usize;
    let mut seed = DEFAULT_SEED;
    let mut exclude = None;
    let mut args = std::env::args().skip(1).peekable();
    if args.peek().is_some_and(|arg| arg == "--audit") {
        args.next();
        let mut comparison = audit::Comparison::default();
        let mut reports = Vec::new();
        for bundle in args {
            reports.push(audit::audit(Path::new(&bundle), &mut comparison)?);
            comparison.advance();
        }
        if reports.is_empty() {
            return Err(usage().into());
        }
        println!("{}", serde_json::to_string_pretty(&reports)?);
        return reports.iter().try_for_each(audit::Report::require_clean);
    }
    while let Some(argument) = args.next() {
        match argument.as_str() {
            "--scale" => {
                scale = args
                    .next()
                    .ok_or("missing value for --scale")?
                    .parse()
                    .map_err(|_| "invalid --scale")?;
            }
            "--validation-scale" => {
                validation_scale = args
                    .next()
                    .ok_or("missing value for --validation-scale")?
                    .parse()
                    .map_err(|_| "invalid --validation-scale")?;
            }
            "--exclude-training" => {
                exclude = Some(PathBuf::from(
                    args.next().ok_or("missing bundle for --exclude-training")?,
                ));
            }
            "--seed" => {
                seed = args
                    .next()
                    .ok_or("missing value for --seed")?
                    .parse()
                    .map_err(|_| "invalid --seed")?;
            }
            _ if output.is_none() => output = Some(PathBuf::from(argument)),
            _ => return Err(usage().into()),
        }
    }
    let output = output.ok_or_else(|| usage().to_string())?;
    let manifest = build(&output, seed, scale, validation_scale, exclude.as_deref())?;
    println!(
        "{}",
        serde_json::to_string(&json!({
            "generator": GENERATOR,
            "output": output,
            "counts": manifest["counts"],
            "token_estimate": manifest["token_estimate"],
        }))?
    );
    Ok(())
}

fn usage() -> &'static str {
    "usage: programmatic-corpus <output-directory> [--scale N] [--validation-scale N] [--seed N] [--exclude-training BUNDLE]\n       programmatic-corpus --audit BUNDLE [BUNDLE ...]"
}

fn build(
    output: &Path,
    seed: u64,
    scale: usize,
    validation_scale: usize,
    exclude: Option<&Path>,
) -> Result<Value> {
    if !(1..=12).contains(&scale) || validation_scale != 1 {
        return Err("training scale must be in 1..=12; validation scale must be 1".into());
    }
    let specs = families();
    let counts = specs
        .iter()
        .map(|family| match family.split {
            Split::Train if family.id == "quadratic-integer-roots" => {
                (family.base_count * scale).min(15_000)
            }
            Split::Train if family.id == "polynomial-derivative" => {
                (family.base_count * scale).min(52_000)
            }
            Split::Train => family.base_count * scale,
            Split::Validation if exclude.is_some() => 0,
            Split::Validation => family.base_count,
        })
        .collect::<Vec<_>>();
    let prior = if let Some(path) = exclude {
        let mut comparison = audit::Comparison::default();
        let report = audit::audit(path, &mut comparison)?;
        report.require_clean()?;
        Some((
            comparison.into_training_stems(),
            report.manifest_sha256().to_string(),
        ))
    } else {
        None
    };
    build_with_counts(
        output,
        seed,
        &counts,
        &specs,
        scale,
        validation_scale,
        prior,
    )
}

fn build_with_counts(
    output: &Path,
    seed: u64,
    counts: &[usize],
    specs: &[Family],
    scale: usize,
    validation_scale: usize,
    prior: Option<(HashSet<[u8; 32]>, String)>,
) -> Result<Value> {
    if counts.len() != specs.len() {
        return Err("count vector must match the family list".into());
    }
    let mut rng = Rng::new(seed);
    let (mut seen, excluded_manifest) = match prior {
        Some((seen, sha)) => (seen, Some(sha)),
        None => (HashSet::new(), None),
    };
    let mut train_text_bytes = 0usize;
    let mut validation_text_bytes = 0usize;
    let mut train_bytes = Vec::new();
    let mut validation_bytes = Vec::new();
    let mut index_bytes = Vec::new();
    let mut train_count = 0usize;
    let mut validation_count = 0usize;
    let mut levels = BTreeMap::<String, u64>::new();
    let mut validation_families = BTreeSet::new();
    let mut family_counts = Vec::new();
    for (family, target) in specs.iter().zip(counts) {
        let items = collect(family, *target, &mut rng, &mut seen)?;
        let text_bytes = items.iter().map(|p| p.text.len()).sum::<usize>();
        match family.split {
            Split::Train => train_text_bytes += text_bytes,
            Split::Validation => validation_text_bytes += text_bytes,
        }
        let split = match family.split {
            Split::Train => "train",
            Split::Validation => "validation",
        };
        let split_bytes = match family.split {
            Split::Train => &mut train_bytes,
            Split::Validation => &mut validation_bytes,
        };
        for (number, problem) in items.iter().enumerate() {
            serde_json::to_writer(&mut *split_bytes, &json!({"text": problem.text}))?;
            split_bytes.push(b'\n');
            serde_json::to_writer(
                &mut index_bytes,
                &index_row(problem, split, number + 1, excluded_manifest.is_some()),
            )?;
            index_bytes.push(b'\n');
            *levels.entry(problem.level.to_string()).or_default() += 1;
        }
        match family.split {
            Split::Train => train_count += items.len(),
            Split::Validation => {
                validation_count += items.len();
                if *target != 0 {
                    validation_families.insert(family.id);
                }
            }
        }
        family_counts.push(json!({
            "id": family.id,
            "split": split,
            "level": family.level,
            "tags": family.tags,
            "count": items.len(),
        }));
    }

    let total_bytes = (train_bytes.len() + validation_bytes.len()) as u64;
    let files = json!({
        "train.text.jsonl": file_record(&train_bytes),
        "validation.text.jsonl": file_record(&validation_bytes),
        "index.jsonl": file_record(&index_bytes),
    });
    let token_estimate = json!({
        "method": "decoded training text UTF-8 bytes divided by 3.5; 3.0 to 4.0 bytes-per-token range; not a tokenizer measurement",
        "tokens_low": train_text_bytes / 4,
        "tokens_mid": train_text_bytes * 2 / 7,
        "tokens_high": train_text_bytes / 3,
        "pilot_target_tokens": PILOT_TOKENS,
        "formal_target_tokens": FORMAL_TOKENS,
        "pilot_fraction_mid": (train_text_bytes * 2) as f64 / 7.0 / PILOT_TOKENS as f64,
    });
    let manifest = json!({
        "schema_version": 1,
        "experiment": "CRA-EXP-001",
        "generator": GENERATOR,
        "status": "training_candidate_not_admitted",
        "seed": seed,
        "scale": scale,
        "validation_scale": validation_scale,
        "counts": {
            "train": train_count,
            "validation": validation_count,
            "total": train_count + validation_count,
        },
        "bytes": {
            "train": train_bytes.len(),
            "validation": validation_bytes.len(),
            "total": total_bytes,
        },
        "token_estimate": token_estimate,
        "model_text_bytes": {"train": train_text_bytes, "validation": validation_text_bytes},
        "excluded_training_manifest_sha256": excluded_manifest,
        "validation_policy": if excluded_manifest.is_some() { "use_validation_from_excluded_bundle" } else { "family_disjoint_local_validation" },
        "levels": levels,
        "families": family_counts,
        "files": files,
        "validation_families": validation_families,
        "oracle_policy": "audit independently recomputes answers from parameters and replays the complete rendered problem and solution for every row",
        "metadata_policy": "family, level and knowledge tags stay in index.jsonl and never enter the model text",
        "formal_admission": {
            "training": false,
            "validation": false,
            "tokenizer_fit": false,
            "retrieval": false,
        },
        "held_out": {
            "blind_test": "absent",
            "exam": "absent",
            "note": "a public deterministic generator cannot produce a blind bank; independent or withheld families and exam manifests are still required",
        },
        "limitations": [
            "template families bound diversity; this corpus is one component of the training mix",
            "no open-ended L5 strategy-reconstruction family",
            "no licensed textbook prose; mathematical knowledge coverage still depends on the admitted textbook corpus",
            "prompts and worked solutions are generated, not human-authored",
        ],
    });
    let manifest_bytes = {
        let mut bytes = serde_json::to_vec_pretty(&manifest)?;
        bytes.push(b'\n');
        bytes
    };

    if let Some(parent) = output.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent)?;
        }
    }
    fs::create_dir(output)?;
    write_new(&output.join("train.text.jsonl"), &train_bytes)?;
    write_new(&output.join("validation.text.jsonl"), &validation_bytes)?;
    write_new(&output.join("index.jsonl"), &index_bytes)?;
    write_new(&output.join("manifest.json"), &manifest_bytes)?;
    Ok(manifest)
}

fn index_row(problem: &Problem, split: &str, number: usize, reserve: bool) -> Value {
    let prefix = if reserve { "reserve-" } else { "" };
    json!({
        "id": format!("{prefix}{}-{number:06}", problem.family),
        "split": split,
        "family": problem.family,
        "level": problem.level,
        "tags": problem.tags,
        "canonical_key": problem.canonical_key,
        "replay_seed": problem.replay_seed,
        "bytes": problem.text.len(),
        "text_sha256": hash(problem.text.as_bytes()),
    })
}

fn file_record(bytes: &[u8]) -> Value {
    json!({"bytes": bytes.len(), "sha256": hash(bytes)})
}

fn hash(bytes: &[u8]) -> String {
    format!("{:x}", Sha256::digest(bytes))
}

fn write_new(path: &Path, bytes: &[u8]) -> std::io::Result<()> {
    let mut file = OpenOptions::new().write(true).create_new(true).open(path)?;
    file.write_all(bytes)?;
    file.sync_all()
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicU64, Ordering};

    struct Project(PathBuf);

    impl Project {
        fn new() -> Self {
            static NEXT: AtomicU64 = AtomicU64::new(0);
            let path = std::env::temp_dir().join(format!(
                "cra-programmatic-{}-{}-{}",
                std::process::id(),
                std::time::SystemTime::now()
                    .duration_since(std::time::UNIX_EPOCH)
                    .unwrap()
                    .as_nanos(),
                NEXT.fetch_add(1, Ordering::Relaxed),
            ));
            Self(path)
        }
    }

    impl Drop for Project {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }

    #[test]
    fn bundle_is_deterministic_and_keeps_split_families_disjoint() {
        let specs = families();
        let counts = vec![4usize; specs.len()];
        let first = Project::new();
        let second = Project::new();
        build_with_counts(&first.0, 7, &counts, &specs, 1, 1, None).unwrap();
        build_with_counts(&second.0, 7, &counts, &specs, 1, 1, None).unwrap();
        for name in [
            "train.text.jsonl",
            "validation.text.jsonl",
            "index.jsonl",
            "manifest.json",
        ] {
            assert_eq!(
                fs::read(first.0.join(name)).unwrap(),
                fs::read(second.0.join(name)).unwrap(),
                "{name} is not reproducible"
            );
        }
        let manifest: Value =
            serde_json::from_slice(&fs::read(first.0.join("manifest.json")).unwrap()).unwrap();
        assert_eq!(manifest["status"], "training_candidate_not_admitted");
        assert_eq!(manifest["counts"]["total"], 4 * specs.len());
        assert_eq!(manifest["formal_admission"]["training"], false);

        let index = fs::read_to_string(first.0.join("index.jsonl")).unwrap();
        let mut train = BTreeSet::new();
        let mut validation = BTreeSet::new();
        for line in index.lines() {
            let row: Value = serde_json::from_str(line).unwrap();
            let family = row["family"].as_str().unwrap().to_string();
            match row["split"].as_str().unwrap() {
                "train" => {
                    train.insert(family);
                }
                "validation" => {
                    validation.insert(family);
                }
                other => panic!("unexpected split {other}"),
            }
        }
        assert!(train.is_disjoint(&validation));
        assert!(!train.is_empty() && !validation.is_empty());

        for name in ["train.text.jsonl", "validation.text.jsonl"] {
            for line in fs::read_to_string(first.0.join(name)).unwrap().lines() {
                let row: Value = serde_json::from_str(line).unwrap();
                let text = row["text"].as_str().unwrap();
                assert!(text.starts_with("Problem: "));
                assert_eq!(text.matches("\nAnswer: ").count(), 1);
                assert!(text.contains("\nSolution:"));
            }
        }
    }

    #[test]
    fn rejects_rehashed_solution_edit() {
        let specs = families();
        let project = Project::new();
        build_with_counts(&project.0, 7, &[1; 16], &specs, 1, 1, None).unwrap();
        audit::audit(&project.0, &mut audit::Comparison::default())
            .unwrap()
            .require_clean()
            .unwrap();

        let train_path = project.0.join("train.text.jsonl");
        let index_path = project.0.join("index.jsonl");
        let manifest_path = project.0.join("manifest.json");
        let train = fs::read_to_string(&train_path).unwrap();
        let (first, tail) = train.split_once('\n').unwrap();
        let mut payload: Value = serde_json::from_str(first).unwrap();
        let text = payload["text"].as_str().unwrap().replacen("1. ", "1. !", 1);
        payload["text"] = json!(text);
        let index = fs::read_to_string(&index_path).unwrap();
        let (first, remaining) = index.split_once('\n').unwrap();
        let mut row: Value = serde_json::from_str(first).unwrap();
        row["text_sha256"] = json!(hash(text.as_bytes()));
        row["bytes"] = json!(text.len());
        let train = format!("{payload}\n{tail}");
        let index = format!("{row}\n{remaining}");
        let mut manifest: Value =
            serde_json::from_slice(&fs::read(&manifest_path).unwrap()).unwrap();
        manifest["files"]["train.text.jsonl"] = file_record(train.as_bytes());
        manifest["files"]["index.jsonl"] = file_record(index.as_bytes());
        manifest["bytes"]["total"] =
            json!(train.len() + manifest["bytes"]["validation"].as_u64().unwrap() as usize);
        manifest["bytes"]["train"] = json!(train.len());
        let bytes = manifest["model_text_bytes"]["train"].as_u64().unwrap() + 1;
        manifest["model_text_bytes"]["train"] = json!(bytes);
        manifest["token_estimate"]["tokens_mid"] = json!(bytes * 2 / 7);
        fs::write(train_path, train).unwrap();
        fs::write(index_path, index).unwrap();
        fs::write(manifest_path, manifest.to_string()).unwrap();
        let result = audit::audit(&project.0, &mut audit::Comparison::default());
        assert!(matches!(result, Err(err) if err.to_string().contains("failed replay")));
    }

    #[test]
    fn reserve_requires_base_and_excludes_its_training_stems() {
        let specs = families();
        let base = Project::new();
        let reserve = Project::new();
        build_with_counts(&base.0, 7, &[4; 16], &specs, 1, 1, None).unwrap();
        let mut prior = audit::Comparison::default();
        let report = audit::audit(&base.0, &mut prior).unwrap();
        report.require_clean().unwrap();
        let counts = specs
            .iter()
            .map(|spec| if spec.split == Split::Train { 4 } else { 0 })
            .collect::<Vec<_>>();
        build_with_counts(
            &reserve.0,
            7,
            &counts,
            &specs,
            1,
            1,
            Some((
                prior.into_training_stems(),
                report.manifest_sha256().to_string(),
            )),
        )
        .unwrap();
        assert!(audit::audit(&reserve.0, &mut audit::Comparison::default()).is_err());
        let mut group = audit::Comparison::default();
        audit::audit(&base.0, &mut group)
            .unwrap()
            .require_clean()
            .unwrap();
        group.advance();
        audit::audit(&reserve.0, &mut group)
            .unwrap()
            .require_clean()
            .unwrap();
    }

    #[test]
    fn refuses_to_overwrite_an_existing_output() {
        let project = Project::new();
        fs::create_dir(&project.0).unwrap();
        let specs = families();
        let counts = vec![1usize; specs.len()];
        assert!(build_with_counts(&project.0, 7, &counts, &specs, 1, 1, None).is_err());
    }
}
