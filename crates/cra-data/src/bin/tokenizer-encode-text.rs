#![forbid(unsafe_code)]

#[cfg(feature = "tokenizer-smoke")]
fn run() -> Result<(), Box<dyn std::error::Error + Send + Sync>> {
    use std::fs::File;
    use std::io::{BufRead, BufReader, Write};
    use tokenizers::Tokenizer;

    let args = std::env::args_os().skip(1).collect::<Vec<_>>();
    let [model, input, output, bos] = args.as_slice() else {
        return Err(
            "usage: tokenizer-encode-text <tokenizer.json> <text.jsonl> <out.jsonl> <bos>".into(),
        );
    };
    let bos: u32 = std::str::from_utf8(bos.as_encoded_bytes())?.parse()?;
    let tokenizer = Tokenizer::from_bytes(std::fs::read(model)?)?;
    let mut reader = BufReader::new(File::open(input)?);
    let mut writer = File::create(output)?;
    let mut line = String::new();
    while reader.read_line(&mut line)? > 0 {
        if line.trim().is_empty() {
            line.clear();
            continue;
        }
        let row: serde_json::Value = serde_json::from_str(&line)?;
        let id = row["id"].as_str().ok_or("missing id")?.to_string();
        let text = row["text"].as_str().ok_or("missing text")?;
        let mut ids = vec![bos];
        ids.extend(tokenizer.encode(text, false)?.get_ids().iter().copied());
        let payload = serde_json::json!({"id": id, "prefix_ids": ids});
        writer.write_all(serde_json::to_string(&payload)?.as_bytes())?;
        writer.write_all(b"\n")?;
        line.clear();
    }
    writer.sync_all()?;
    Ok(())
}

fn main() -> Result<(), Box<dyn std::error::Error + Send + Sync>> {
    #[cfg(feature = "tokenizer-smoke")]
    {
        run()
    }
    #[cfg(not(feature = "tokenizer-smoke"))]
    {
        Err("tokenizer-encode-text requires --features tokenizer-smoke".into())
    }
}
