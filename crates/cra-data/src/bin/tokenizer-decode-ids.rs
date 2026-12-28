#![forbid(unsafe_code)]

#[cfg(feature = "tokenizer-smoke")]
fn run() -> Result<(), Box<dyn std::error::Error + Send + Sync>> {
    use std::fs::File;
    use std::io::{BufRead, BufReader, Write};
    use tokenizers::Tokenizer;

    let args = std::env::args_os().skip(1).collect::<Vec<_>>();
    let [model, input, output] = args.as_slice() else {
        return Err(
            "usage: tokenizer-decode-ids <tokenizer.json> <ids.jsonl> <output.jsonl>".into(),
        );
    };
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
        let ids = row["generated_ids"]
            .as_array()
            .ok_or("missing generated_ids")?
            .iter()
            .map(|value| value.as_u64().map(|item| item as u32).ok_or("invalid id"))
            .collect::<Result<Vec<_>, _>>()?;
        let text = tokenizer.decode(&ids, true)?;
        let payload = serde_json::json!({"id": id, "output": text, "generated_tokens": ids.len()});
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
        Err("tokenizer-decode-ids requires --features tokenizer-smoke".into())
    }
}
