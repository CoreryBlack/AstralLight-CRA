//! Encode one explicitly selected candidate stream. No training and no release changes.
//! Keep the input vocabulary, boundary ids and packing implementation identical to CRA v1.
#![forbid(unsafe_code)]
type Result<T> = std::result::Result<T, Box<dyn std::error::Error + Send + Sync>>;

#[cfg(not(feature = "tokenizer-smoke"))]
fn main() -> Result<()> {
    Err("math-evidence-encode needs --features tokenizer-smoke".into())
}

#[cfg(feature = "tokenizer-smoke")]
fn main() -> Result<()> {
    use cra_models::{PackedStream, Packing};
    use serde::{Deserialize, Serialize};
    use sha2::{Digest, Sha256};
    use std::{
        collections::HashSet,
        fs::{self, File},
        io::{BufRead, BufReader, BufWriter, Write},
        path::Path,
    };
    use tokenizers::Tokenizer;
    #[derive(Deserialize)]
    #[serde(deny_unknown_fields)]
    struct Text {
        id: String,
        text: String,
    }
    #[derive(Serialize)]
    struct Document<'a> {
        id: &'a str,
        tokens: &'a [usize],
    }
    const SHA: &str = "346e10ff8f2b4a440365970b0f0ffcf52390aaca8898759537ecf26ad020dfa7";
    const SEED: u64 = 2026122607;
    let argv: Vec<_> = std::env::args_os().skip(1).collect();
    let [model, source, destination] = argv.as_slice() else {
        return Err("usage: math-evidence-encode TOKENIZER TEXT.jsonl TOKENS.jsonl".into());
    };
    let raw = fs::read(model)?;
    if format!("{:x}", Sha256::digest(&raw)) != SHA {
        return Err("unexpected tokenizer digest".into());
    }
    let tokenizer = Tokenizer::from_bytes(raw)?;
    if tokenizer.get_vocab_size(true) != 8192
        || tokenizer.get_truncation().is_some()
        || tokenizer.get_padding().is_some()
        || ["<|bos|>", "<|eos|>", "<|pad|>"].map(|s| tokenizer.token_to_id(s))
            != [Some(0), Some(1), Some(2)]
    {
        return Err("invalid tokenizer contract".into());
    }
    let input = BufReader::new(File::open(source)?);
    let target = Path::new(destination);
    let mut output = BufWriter::new(File::create_new(target)?);
    let mut ids = HashSet::new();
    let mut docs = Vec::new();
    let mut tokens = 0usize;
    let mut longest = 0usize;
    for line in input.lines() {
        let Text { id, text } = serde_json::from_str(&line?)?;
        if id.is_empty() || text.is_empty() || !ids.insert(id.clone()) {
            return Err("empty or repeated document".into());
        }
        let enc = tokenizer.encode(text.as_str(), false)?;
        let body = enc.get_ids();
        if body.iter().any(|&x| !(3..8192).contains(&x))
            || tokenizer.decode(body, false)? != text
            || body.len() + 2 > 1024
        {
            return Err(format!("bad token, round trip or length in document {id}").into());
        }
        let mut row = Vec::with_capacity(body.len() + 2);
        row.push(0usize);
        row.extend(body.iter().map(|&x| x as usize));
        row.push(1);
        tokens += row.len();
        longest = longest.max(row.len());
        serde_json::to_writer(
            &mut output,
            &Document {
                id: &id,
                tokens: &row,
            },
        )?;
        output.write_all(b"\n")?;
        docs.push(row);
    }
    output.flush()?;
    let spec = Packing {
        context: 1024,
        rows_per_batch: 16,
        vocab: 8192,
    };
    let mut stream = PackedStream::new(&docs, spec, SEED)?;
    let mut batches = 0;
    let mut rows = 0;
    let mut nonpadding = 0;
    let mut targets = 0;
    let mut cuts = 0;
    let mut digest = Sha256::new();
    let checkpoint = stream.checkpoint();
    let first = stream.next_batch();
    stream.restore(&checkpoint)?;
    while let Some(batch) = stream.next_batch() {
        if batches == 0 && Some(&batch) != first.as_ref() {
            return Err("checkpoint replay failed".into());
        }
        batches += 1;
        for row in batch {
            rows += 1;
            let mut last = None;
            for input in row.into_iter().flatten() {
                nonpadding += 1;
                digest.update((input.token as u16).to_le_bytes());
                digest.update(input.segment.to_le_bytes());
                match last {
                    Some((segment, token)) if segment == input.segment => {
                        if token == 1 || input.token == 0 {
                            return Err("invalid next-token target at document boundary".into());
                        }
                        targets += 1;
                    }
                    Some((_, token)) if token != 1 || input.token != 0 => {
                        return Err("documents not separated".into());
                    }
                    None if input.token != 0 => cuts += 1,
                    _ => (),
                }
                last = Some((input.segment, input.token));
            }
            digest.update([255; 6]);
        }
    }
    if targets != tokens - docs.len() || nonpadding != tokens + cuts || batches == 0 {
        return Err("packing accounting mismatch".into());
    }
    println!(
        "{}",
        serde_json::json!({
            "documents":docs.len(),"tokens_bos_eos":tokens,"max_document_tokens":longest,
            "supervised_edges":targets,"replayed_boundary_tokens":cuts,"nonpadding":nonpadding,
            "context":1024,"rows_per_batch":16,"batches":batches,"rows":rows,"seed":SEED,
            "packed_sha256":format!("{:x}",digest.finalize()),
            "tokenizer_sha256":SHA,"round_trip":true,"first_batch_restore":true
        })
    );
    Ok(())
}
