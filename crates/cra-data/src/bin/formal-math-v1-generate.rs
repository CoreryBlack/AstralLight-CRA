#![forbid(unsafe_code)]

#[path = "formal-math-v1-generate/bank.rs"]
mod bank;
#[path = "formal-math-v1-generate/cases.rs"]
mod cases;
#[path = "formal-math-v1-generate/generator.rs"]
mod generator;
#[path = "formal-math-v1-generate/model.rs"]
mod model;
#[path = "formal-math-v1-generate/verify.rs"]
mod verify;

use std::error::Error;
use std::path::PathBuf;

use serde_json::json;
use sha2::{Digest, Sha256};

fn main() -> Result<(), Box<dyn Error + Send + Sync>> {
    let mut args = std::env::args().skip(1);
    let mode = args
        .next()
        .ok_or("usage: formal-math-v1-generate generate|verify")?;
    if args.next().is_some() {
        return Err("usage: formal-math-v1-generate generate|verify".into());
    }
    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..");
    let first = bank::build()?;
    match mode.as_str() {
        "generate" => {
            let replay = bank::build()?;
            if first.files != replay.files {
                return Err("in-memory deterministic replay differs".into());
            }
            bank::write_new(&root, &first.files)?;
            let text_sha = sha256(&first.files["train.text.jsonl"]);
            let metadata_sha = sha256(&first.files["train.metadata.jsonl"]);
            println!(
                "{}",
                serde_json::to_string(&json!({
                    "result":"CANDIDATE_BANK_GENERATED_NOT_ADMITTED",
                    "rows":first.text_rows.len(),
                    "text_sha256":text_sha,
                    "metadata_sha256":metadata_sha,
                    "bank":bank::BANK_REL
                }))?
            );
        }
        "verify" => {
            bank::verify_on_disk(&root, &first)?;
            println!(
                "{}",
                serde_json::to_string(&json!({
                    "result":"PASS_LOCAL_GENERATION_REPLAY_AND_INDEPENDENT_VALIDATION",
                    "rows":first.text_rows.len(),
                    "text_sha256":sha256(&first.files["train.text.jsonl"]),
                    "metadata_sha256":sha256(&first.files["train.metadata.jsonl"]),
                    "manifest_sha256":sha256(&first.files["manifest.json"]),
                    "checksums_sha256":sha256(&first.files["SHA256SUMS"]),
                    "bank":bank::BANK_REL,
                    "admitted":false
                }))?
            );
        }
        _ => return Err("mode must be generate or verify".into()),
    }
    Ok(())
}

fn sha256(bytes: &[u8]) -> String {
    format!("{:x}", Sha256::digest(bytes))
}
