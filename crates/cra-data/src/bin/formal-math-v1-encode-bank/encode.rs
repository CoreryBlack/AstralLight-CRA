use std::error::Error;
use std::fs::{self, File, OpenOptions};
use std::io::{BufRead, BufReader, Write};
use std::path::{Component, Path};

use serde::Deserialize;
use serde_json::json;
use sha2::{Digest, Sha256};
use tokenizers::Tokenizer;

type Result<T> = std::result::Result<T, Box<dyn Error + Send + Sync>>;
const AUTHORITY: &str = "experiments/manifests/tokenizer_manifest.json";
const APPROVED: &str = "data/corpus-store/approved";

#[derive(Deserialize)]
struct Authority {
    experiment: String,
    selected_tokenizer: Option<Frozen>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
#[allow(dead_code)]
struct Frozen {
    schema: String,
    path: std::path::PathBuf,
    sha256: String,
    fit_input_sha256: String,
    split_index_sha256: String,
    context: u64,
    actual_vocab_size: usize,
    special_token_ids: Special,
}

#[derive(Clone, Copy, Deserialize)]
#[serde(deny_unknown_fields)]
#[allow(dead_code)]
struct Special {
    bos: u32,
    eos: u32,
    pad: u32,
}

#[derive(Deserialize)]
struct Row {
    id: String,
    text: String,
}

pub fn run(root: &Path, input: &Path, output: &Path) -> Result<()> {
    let authority: Authority = serde_json::from_slice(&fs::read(root.join(AUTHORITY))?)?;
    let selected = authority
        .selected_tokenizer
        .ok_or("BLOCKED: no frozen tokenizer selection")?;
    if authority.experiment != "CRA-EXP-001"
        || selected.schema != "cra-frozen-byte-bpe-v1"
        || selected.context != 1024
        || selected.actual_vocab_size != 8192
    {
        return Err("frozen tokenizer contract mismatch".into());
    }
    if selected.path.as_os_str().is_empty()
        || !selected
            .path
            .components()
            .all(|c| matches!(c, Component::Normal(_)))
    {
        return Err("invalid frozen tokenizer path".into());
    }
    let model_path = root.join(&selected.path).canonicalize()?;
    if !model_path.starts_with(root.join(APPROVED).canonicalize()?) || !model_path.is_file() {
        return Err("frozen tokenizer is outside the approved store".into());
    }
    let model_bytes = fs::read(&model_path)?;
    if format!("{:x}", Sha256::digest(&model_bytes)) != selected.sha256 {
        return Err("frozen tokenizer digest mismatch".into());
    }
    let tokenizer = Tokenizer::from_bytes(&model_bytes)?;
    let special = selected.special_token_ids;
    let mut reader = BufReader::new(File::open(input)?);
    let mut writer = OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(output)?;
    let mut count = 0usize;
    let mut line = String::new();
    while reader.read_line(&mut line)? > 0 {
        if line.trim().is_empty() {
            line.clear();
            continue;
        }
        let row: Row = serde_json::from_str(&line)?;
        let encoded = tokenizer.encode(row.text.as_str(), false)?;
        let payload = encoded.get_ids();
        if payload.is_empty() || payload.iter().any(|id| *id as usize >= 8192) {
            return Err(format!("{}: invalid encoded payload", row.id).into());
        }
        if tokenizer.decode(payload, false)? != row.text {
            return Err(format!("{}: tokenizer round-trip failed", row.id).into());
        }
        let mut tokens = Vec::with_capacity(payload.len() + 2);
        tokens.push(special.bos);
        tokens.extend_from_slice(payload);
        tokens.push(special.eos);
        writer.write_all(
            serde_json::to_string(&json!({"id": row.id, "tokens": tokens}))?.as_bytes(),
        )?;
        writer.write_all(b"\n")?;
        count += 1;
        line.clear();
    }
    writer.sync_all()?;
    eprintln!("encoded {count} rows with frozen tokenizer");
    Ok(())
}
