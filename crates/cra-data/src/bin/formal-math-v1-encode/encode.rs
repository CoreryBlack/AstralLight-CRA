use std::error::Error;
use std::fs::{self, File, OpenOptions};
use std::io::{Read, Write};
use std::path::{Component, Path, PathBuf};

use serde::{Deserialize, Serialize};
use serde_json::json;
use sha2::{Digest, Sha256};
use tokenizers::Tokenizer;
use tokenizers::decoders::DecoderWrapper;
use tokenizers::models::ModelWrapper;
use tokenizers::pre_tokenizers::PreTokenizerWrapper;

type Result<T> = std::result::Result<T, Box<dyn Error + Send + Sync>>;
const AUTHORITY: &str = "experiments/manifests/tokenizer_manifest.json";
const APPROVED: &str = "data/corpus-store/approved";
const MAX_INPUT: u64 = 64 * 1024 * 1024;
const SHARD_BYTES: usize = 32 * 1024 * 1024;

#[derive(Deserialize)]
struct Authority {
    experiment: String,
    selected_tokenizer: Option<Frozen>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Frozen {
    schema: String,
    path: PathBuf,
    sha256: String,
    fit_input_sha256: String,
    split_index_sha256: String,
    context: u64,
    actual_vocab_size: usize,
    special_token_ids: Special,
}

#[derive(Clone, Copy, Deserialize)]
#[serde(deny_unknown_fields)]
struct Special {
    bos: u32,
    eos: u32,
    pad: u32,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Input {
    schema_version: u32,
    admission: String,
    fit: Vec<Document>,
    validation: Vec<Document>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Document {
    id: String,
    family: String,
    text: String,
}

#[derive(Serialize)]
struct Shard {
    path: String,
    sha256: String,
    rows: usize,
    bytes: usize,
}

fn hash(bytes: &[u8]) -> String {
    format!("{:x}", Sha256::digest(bytes))
}

fn bounded(path: &Path) -> Result<Vec<u8>> {
    let mut bytes = Vec::new();
    File::open(path)?
        .take(MAX_INPUT + 1)
        .read_to_end(&mut bytes)?;
    if bytes.len() as u64 > MAX_INPUT {
        return Err("approved input exceeds 64 MiB".into());
    }
    Ok(bytes)
}

fn main_error(message: &str) -> Box<dyn Error + Send + Sync> {
    message.to_string().into()
}

pub fn run(root: &Path, output: &Path) -> Result<()> {
    let receipt = cra_data::formal_fit::check(root)?;
    if output.exists() {
        return Err(main_error("output directory already exists"));
    }
    let authority_path = root.join(AUTHORITY);
    let authority: Authority = serde_json::from_slice(&fs::read(&authority_path)?)?;
    let selected = authority
        .selected_tokenizer
        .ok_or_else(|| main_error("BLOCKED: no frozen tokenizer selection"))?;
    if authority.experiment != "CRA-EXP-001"
        || selected.schema != "cra-frozen-byte-bpe-v1"
        || selected.fit_input_sha256 != receipt.input_sha256
        || selected.split_index_sha256 != receipt.split_index_sha256
        || selected.context != 1024
        || selected.actual_vocab_size != 8192
    {
        return Err(main_error(
            "frozen tokenizer is not bound to the verified release",
        ));
    }
    if selected.path.as_os_str().is_empty()
        || !selected
            .path
            .components()
            .all(|c| matches!(c, Component::Normal(_)))
    {
        return Err(main_error("invalid frozen tokenizer path"));
    }
    let model_path = root.join(&selected.path).canonicalize()?;
    if !model_path.starts_with(root.join(APPROVED).canonicalize()?) || !model_path.is_file() {
        return Err(main_error("frozen tokenizer is outside the approved store"));
    }
    let model_bytes = bounded(&model_path)?;
    if hash(&model_bytes) != selected.sha256 {
        return Err(main_error("frozen tokenizer digest mismatch"));
    }
    let tokenizer = Tokenizer::from_bytes(&model_bytes)?;
    let special = selected.special_token_ids;
    let ids = [special.bos, special.eos, special.pad];
    if !matches!(tokenizer.get_model(), ModelWrapper::BPE(_))
        || !matches!(
            tokenizer.get_pre_tokenizer(),
            Some(PreTokenizerWrapper::ByteLevel(level)) if !level.add_prefix_space && level.use_regex
        )
        || !matches!(tokenizer.get_decoder(), Some(DecoderWrapper::ByteLevel(_)))
        || tokenizer.get_normalizer().is_some()
        || tokenizer.get_post_processor().is_some()
        || tokenizer.get_truncation().is_some()
        || tokenizer.get_padding().is_some()
        || tokenizer.get_vocab_size(true) != 8192
        || ids.iter().any(|&id| id as usize >= 8192)
        || ids[0] == ids[1]
        || ids[0] == ids[2]
        || ids[1] == ids[2]
    {
        return Err(main_error("unexpected frozen byte-BPE contract"));
    }
    for token in ["<|bos|>", "<|eos|>", "<|pad|>"] {
        if tokenizer.token_to_id(token).is_none() {
            return Err(main_error("missing special token in frozen vocabulary"));
        }
    }
    let input_bytes = bounded(&receipt.input_path)?;
    if hash(&input_bytes) != receipt.input_sha256 {
        return Err(main_error("approved tokenizer-input digest drift"));
    }
    let input: Input = serde_json::from_slice(&input_bytes)?;
    if input.schema_version != 1
        || input.admission != "approved"
        || input.fit.len() != receipt.fit_rows
        || input.validation.len() != receipt.validation_rows
    {
        return Err(main_error("approved input receipt mismatch"));
    }

    fs::create_dir(output)?;
    let mut manifest = serde_json::Map::new();
    let mut totals = [0usize; 2];
    let mut families: std::collections::BTreeMap<String, usize> = std::collections::BTreeMap::new();
    for (split, rows) in [("train", &input.fit), ("validation", &input.validation)] {
        let mut shards = Vec::new();
        let mut buffer = Vec::new();
        let mut rows_in_shard = 0usize;
        let mut shard_index = 0usize;
        for row in rows {
            let encoded = tokenizer.encode(row.text.as_str(), false)?;
            let payload = encoded.get_ids();
            if payload.is_empty()
                || payload
                    .iter()
                    .any(|id| *id as usize >= 8192 || ids.contains(id))
            {
                return Err(format!("{}: invalid encoded payload", row.id).into());
            }
            if tokenizer.decode(payload, false)? != row.text {
                return Err(format!("{}: tokenizer round-trip failed", row.id).into());
            }
            let mut tokens = Vec::with_capacity(payload.len() + 2);
            tokens.push(special.bos);
            tokens.extend_from_slice(payload);
            tokens.push(special.eos);
            let line = serde_json::to_vec(&json!({"id": row.id, "tokens": tokens}))?;
            buffer.extend_from_slice(&line);
            buffer.push(b'\n');
            rows_in_shard += 1;
            if split == "train" {
                *families.entry(row.family.clone()).or_default() += 1;
            }
            if buffer.len() >= SHARD_BYTES {
                let name = format!("{split}-{shard_index:04}.jsonl");
                let path = output.join(&name);
                let mut file = OpenOptions::new()
                    .write(true)
                    .create_new(true)
                    .open(&path)?;
                file.write_all(&buffer)?;
                file.sync_all()?;
                shards.push(Shard {
                    path: format!("streams/{name}"),
                    sha256: hash(&buffer),
                    rows: rows_in_shard,
                    bytes: buffer.len(),
                });
                shard_index += 1;
                buffer.clear();
                rows_in_shard = 0;
            }
        }
        if rows_in_shard > 0 {
            let name = format!("{split}-{shard_index:04}.jsonl");
            let path = output.join(&name);
            let mut file = OpenOptions::new()
                .write(true)
                .create_new(true)
                .open(&path)?;
            file.write_all(&buffer)?;
            file.sync_all()?;
            shards.push(Shard {
                path: format!("streams/{name}"),
                sha256: hash(&buffer),
                rows: rows_in_shard,
                bytes: buffer.len(),
            });
        }
        totals[usize::from(split == "validation")] = rows.len();
        manifest.insert(split.to_string(), serde_json::to_value(shards)?);
    }
    manifest.insert("context".into(), json!(1024));
    manifest.insert("packing".into(), json!("packed-single-pass-v1"));
    manifest.insert("tokenizer_sha256".into(), json!(selected.sha256));
    manifest.insert("fit_input_sha256".into(), json!(receipt.input_sha256));
    manifest.insert(
        "split_index_sha256".into(),
        json!(receipt.split_index_sha256),
    );
    manifest.insert("bos".into(), json!(special.bos));
    manifest.insert("eos".into(), json!(special.eos));
    manifest.insert("pad".into(), json!(special.pad));
    manifest.insert("train_rows".into(), json!(totals[0]));
    manifest.insert("validation_rows".into(), json!(totals[1]));
    manifest.insert("train_families".into(), serde_json::to_value(families)?);
    let manifest_bytes = serde_json::to_vec_pretty(&serde_json::Value::Object(manifest))?;
    let mut file = OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(output.join("shards.json"))?;
    file.write_all(&manifest_bytes)?;
    file.sync_all()?;
    println!("{}", String::from_utf8_lossy(&manifest_bytes));
    Ok(())
}
