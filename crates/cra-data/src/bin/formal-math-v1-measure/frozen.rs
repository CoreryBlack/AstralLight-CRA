use std::fs::File;
use std::io::Read;
use std::path::{Component, Path, PathBuf};

use serde::Deserialize;
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use tokenizers::Tokenizer;
use tokenizers::decoders::DecoderWrapper;
use tokenizers::models::ModelWrapper;
use tokenizers::pre_tokenizers::PreTokenizerWrapper;

use super::packing::account;

type Result<T> = std::result::Result<T, Box<dyn std::error::Error + Send + Sync>>;
const MAX: u64 = 64 * 1024 * 1024;
const CONTEXT: u64 = 1024;
const ROWS_PER_STEP_CANDIDATE: u64 = 32;
const VOCAB: usize = 8192;
const AUTHORITY: &str = "experiments/manifests/tokenizer_manifest.json";
const APPROVED: &str = "data/corpus-store/approved";
const BUDGETS: [u64; 8] = [
    8_388_608,
    16_777_216,
    33_554_432,
    67_108_864,
    134_217_728,
    268_435_456,
    500_000_000,
    1_000_000_000,
];

#[derive(Deserialize)]
struct Authority {
    experiment: String,
    selected_tokenizer: Option<Frozen>,
}

// A proposed binding for an owner-reviewed selection. It is not a publication mechanism.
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

#[derive(Deserialize)]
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
    validation: Vec<serde::de::IgnoredAny>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Document {
    id: String,
    family: String,
    text: String,
}

fn digest(bytes: &[u8]) -> String {
    format!("{:x}", Sha256::digest(bytes))
}

fn bounded(path: &Path) -> Result<Vec<u8>> {
    let mut bytes = Vec::new();
    File::open(path)?.take(MAX + 1).read_to_end(&mut bytes)?;
    if bytes.len() as u64 > MAX {
        return Err("measurement input exceeds 64 MiB bound".into());
    }
    Ok(bytes)
}

fn approved_model_path(root: &Path, path: &Path) -> Result<PathBuf> {
    if path.as_os_str().is_empty() || !path.components().all(|c| matches!(c, Component::Normal(_)))
    {
        return Err("invalid frozen tokenizer path".into());
    }
    let real = root.join(path).canonicalize()?;
    if !real.starts_with(root.join(APPROVED)) || !real.is_file() {
        return Err("frozen tokenizer is outside approved store".into());
    }
    Ok(real)
}

fn validate_tokenizer(tokenizer: &Tokenizer, selected: &Frozen) -> Result<()> {
    let special = &selected.special_token_ids;
    let ids = [special.bos, special.eos, special.pad];
    if !matches!(tokenizer.get_model(), ModelWrapper::BPE(_))
        || !matches!(tokenizer.get_pre_tokenizer(), Some(PreTokenizerWrapper::ByteLevel(level)) if !level.add_prefix_space && level.use_regex)
        || !matches!(tokenizer.get_decoder(), Some(DecoderWrapper::ByteLevel(_)))
        || tokenizer.get_normalizer().is_some()
        || tokenizer.get_post_processor().is_some()
    {
        return Err("unexpected frozen byte-BPE transforms".into());
    }
    if tokenizer.get_vocab_size(true) != VOCAB
        || ids.iter().any(|&id| id as usize >= VOCAB)
        || ids[0] == ids[1]
        || ids[0] == ids[2]
        || ids[1] == ids[2]
        || tokenizer.get_truncation().is_some()
        || tokenizer.get_padding().is_some()
    {
        return Err("frozen vocabulary, boundary IDs, truncation or padding mismatch".into());
    }
    for (token, id) in ["<|bos|>", "<|eos|>", "<|pad|>"].into_iter().zip(ids) {
        if tokenizer.token_to_id(token) != Some(id)
            || !tokenizer
                .get_added_tokens_decoder()
                .get(&id)
                .is_some_and(|entry| entry.special)
        {
            return Err("frozen special-token identity mismatch".into());
        }
    }
    Ok(())
}

fn encode(tokenizer: &Tokenizer, selected: &Frozen, text: &str) -> Result<Vec<u32>> {
    let encoded = tokenizer.encode(text, false)?;
    let ids = encoded.get_ids();
    let special = &selected.special_token_ids;
    if ids.is_empty()
        || ids
            .iter()
            .any(|id| *id as usize >= VOCAB || [special.bos, special.eos, special.pad].contains(id))
        || tokenizer.decode(ids, false)? != text
    {
        return Err(
            "encode rejected: empty, reserved payload token, invalid ID or round-trip failure"
                .into(),
        );
    }
    Ok(ids.to_vec())
}

fn quantiles(mut lengths: Vec<u64>) -> Value {
    lengths.sort_unstable();
    let at = |pct: usize| lengths[(lengths.len() * pct).div_ceil(100) - 1];
    json!({"minimum":lengths[0],"p50":at(50),"p95":at(95),"p99":at(99),"maximum":at(100)})
}

pub fn measure(root: &Path) -> Result<Value> {
    // Never encode a candidate, even if a caller has a loose tokenizer file.
    let receipt = cra_data::formal_fit::check(root)?;
    let root = root.canonicalize()?;
    let authority_path = root.join(AUTHORITY);
    if authority_path.canonicalize()? != authority_path {
        return Err("frozen tokenizer authority must reside in its exact project path".into());
    }
    let authority_bytes = bounded(&authority_path)?;
    let authority: Authority = serde_json::from_slice(&authority_bytes)?;
    let selected = authority
        .selected_tokenizer
        .ok_or("BLOCKED: no frozen tokenizer selection")?;
    if authority.experiment != "CRA-EXP-001"
        || selected.schema != "cra-frozen-byte-bpe-v1"
        || selected.fit_input_sha256 != receipt.input_sha256
        || selected.split_index_sha256 != receipt.split_index_sha256
        || selected.context != CONTEXT
        || selected.actual_vocab_size != VOCAB
    {
        return Err(
            "selected tokenizer is not bound to the verified input and model contract".into(),
        );
    }
    let model_bytes = bounded(&approved_model_path(&root, &selected.path)?)?;
    if digest(&model_bytes) != selected.sha256 {
        return Err("frozen tokenizer digest mismatch".into());
    }
    let tokenizer = Tokenizer::from_bytes(&model_bytes)?;
    validate_tokenizer(&tokenizer, &selected)?;
    let input_bytes = bounded(&receipt.input_path)?;
    if digest(&input_bytes) != receipt.input_sha256 {
        return Err("approved tokenizer-input digest drift".into());
    }
    let input: Input = serde_json::from_slice(&input_bytes)?;
    if input.schema_version != 1
        || input.admission != "approved"
        || input.fit.len() != receipt.fit_rows
        || input.validation.len() != receipt.validation_rows
        || input.fit.is_empty()
        || input.fit.len() > 500_000
    {
        return Err("approved fit receipt mismatch".into());
    }
    let mut lengths = Vec::with_capacity(input.fit.len());
    let mut stream_digest = Sha256::new();
    stream_digest.update(b"cra-formal-math-v1-receipt-order-bos-eos\0");
    for row in &input.fit {
        let ids =
            encode(&tokenizer, &selected, &row.text).map_err(|e| format!("{}: {e}", row.id))?;
        let length = ids.len() as u64 + 2;
        stream_digest.update((row.id.len() as u64).to_le_bytes());
        stream_digest.update(row.id.as_bytes());
        stream_digest.update(length.to_le_bytes());
        for id in [selected.special_token_ids.bos]
            .into_iter()
            .chain(ids)
            .chain([selected.special_token_ids.eos])
        {
            stream_digest.update(id.to_le_bytes());
        }
        lengths.push(length);
    }
    let ledger = account(
        input
            .fit
            .iter()
            .zip(&lengths)
            .map(|(row, &len)| (row.family.as_str(), len)),
        CONTEXT,
        ROWS_PER_STEP_CANDIDATE,
    )?;
    let probes = [
        ("digits", "0123456789 00100000 -104729"), ("operators", "+ - × ÷ ≡ ≤ ≥ = ^"),
        ("decimal_fraction_exponent", "-0.125 = -1/8; 2^10 = 1024; 1e-6"),
        ("unicode_math", "∀ε>0, ∑ aₙ ≤ ∞, ℚ ∈ ℝ; −x ≠ x"),
        ("english_math_whitespace", "  For each nonzero integer, compute its square.\n\tAnswer: 64\n"),
    ].into_iter().map(|(name, text)| encode(&tokenizer, &selected, text)
        .map(|ids| json!({"name": name, "utf8_bytes":text.len(), "tokens":ids.len(),"roundtrip_exact":true})))
        .collect::<Result<Vec<_>>>()?;
    let special = selected.special_token_ids;
    Ok(json!({
        "state":"measured_approved_fit_receipt_only","asserts_full_formal_training_inventory":false,
        "scope":"Complete ordered fit array in the verified receipt; it may not be the entire training inventory. No development or heldout text encoded.",
        "tokenizer_sha256":selected.sha256,"tokenizer_authority_sha256":digest(&authority_bytes),"fit_input_sha256":receipt.input_sha256,
        "split_index_sha256":receipt.split_index_sha256,"encoded_fit_receipt_order_sha256":format!("{:x}",stream_digest.finalize()),
        "actual_vocab_size":VOCAB,"special_token_ids":{"bos":special.bos,"eos":special.eos,"pad":special.pad},
        "context_length":CONTEXT,"rows_per_optimizer_step_candidate":ROWS_PER_STEP_CANDIDATE,
        "token_length_quantiles_with_boundaries":quantiles(lengths),"all_fit_roundtrip_exact":true,"probes":probes,
        "one_pass_receipt_order_packing":ledger,
        "epoch_scenarios": BUDGETS.map(|budget|json!({"requested_consumed_corpus_tokens":budget,
            "effective_epochs_if_receipt_is_full_training_inventory":budget as f64/ledger.unique_corpus_tokens as f64,
            "unique_one_pass_shortfall":budget.saturating_sub(ledger.unique_corpus_tokens),"replay_authorized":false})),
        "formal_training_started":false,"tokenizer_fitted":false,
    }))
}

#[cfg(test)]
mod tests {
    use super::*;

    use tokenizers::AddedToken;
    use tokenizers::models::bpe::BPE;
    use tokenizers::pre_tokenizers::byte_level::ByteLevel;

    fn synthetic_model() -> (Tokenizer, Frozen) {
        let mut alphabet: Vec<_> = ByteLevel::alphabet().into_iter().collect();
        alphabet.sort_unstable();
        let alphabet = alphabet.into_iter().map(|c| c.to_string());
        let synthetic = (0..VOCAB - 256 - 3).map(|i| format!("UNREACHABLE_MERGE_{i}"));
        let vocab: tokenizers::models::bpe::Vocab = alphabet
            .chain(synthetic)
            .enumerate()
            .map(|(id, word)| (word, id as u32))
            .collect();
        let mut tokenizer = Tokenizer::new(
            BPE::builder()
                .vocab_and_merges(vocab, vec![])
                .build()
                .unwrap(),
        );
        tokenizer.with_pre_tokenizer(Some(ByteLevel::new(false, false, true)));
        tokenizer.with_decoder(Some(ByteLevel::new(false, false, true)));
        tokenizer.add_special_tokens(
            &["<|bos|>", "<|eos|>", "<|pad|>"].map(|part| AddedToken::from(part, true)),
        );
        let selected = Frozen {
            schema: "test-only".into(),
            path: "fixture".into(),
            sha256: String::new(),
            fit_input_sha256: String::new(),
            split_index_sha256: String::new(),
            context: CONTEXT,
            actual_vocab_size: VOCAB,
            special_token_ids: Special {
                bos: tokenizer.token_to_id("<|bos|>").unwrap(),
                eos: tokenizer.token_to_id("<|eos|>").unwrap(),
                pad: tokenizer.token_to_id("<|pad|>").unwrap(),
            },
        };
        (tokenizer, selected)
    }

    #[test]
    fn validates_full_fixture_vocab_without_training_and_rejects_reserved_input() {
        let (tokenizer, mut selected) = synthetic_model();
        validate_tokenizer(&tokenizer, &selected).unwrap();
        let text = "Solve: −0.125 + 3/7.\n";
        assert_eq!(
            encode(&tokenizer, &selected, text).unwrap().len(),
            text.len()
        );
        assert!(encode(&tokenizer, &selected, "answer <|eos|>").is_err());
        selected.special_token_ids.eos = selected.special_token_ids.bos;
        assert!(validate_tokenizer(&tokenizer, &selected).is_err());
    }

    #[test]
    fn rejects_relative_traversal_and_reports_nearest_rank_quantiles() {
        assert!(approved_model_path(Path::new("."), Path::new("data/../model")).is_err());
        assert_eq!(
            quantiles(vec![8, 1, 2, 7]),
            json!({"minimum":1,"p50":2,"p95":8,"p99":8,"maximum":8})
        );
    }
}
