use serde::Deserialize;
use serde_json::json;
use sha2::{Digest, Sha256};
use std::collections::BTreeSet;
use std::fs::{self, File};
use std::io::{BufRead, BufReader, BufWriter, Write};
use std::path::Path;

type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;

#[derive(Deserialize)]
struct Protocol {
    schema: String,
    tokenizer_sha256: String,
    token_ids: Special,
    generation: Generation,
}

#[derive(Deserialize)]
struct Special {
    bos: u32,
    eos: u32,
    pad: u32,
}

#[derive(Deserialize)]
struct Generation {
    max_new_tokens: usize,
}

#[derive(Deserialize)]
struct Continuation {
    id: String,
    generated_ids: Vec<u32>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Stop {
    AnswerLine,
    Eos,
    Budget,
    Early,
}

impl Stop {
    fn truncated(self) -> bool {
        matches!(self, Self::Budget | Self::Early)
    }
}

fn complete_answer(text: &str) -> Option<usize> {
    let mut end = 0;
    for line in text.split_inclusive('\n') {
        end += line.len();
        if line.ends_with('\n')
            && line
                .trim()
                .strip_prefix("Answer:")
                .is_some_and(|a| !a.trim().is_empty())
        {
            return Some(end);
        }
    }
    None
}

fn settle(
    ids: &[u32],
    budget: usize,
    eos: u32,
    mut decode: impl FnMut(&[u32]) -> Result<String>,
) -> Result<(String, Stop, usize)> {
    if ids.len() > budget {
        return Err("generated token budget exceeded".into());
    }
    let mut output = String::new();
    for (i, token) in ids.iter().enumerate() {
        if *token == eos {
            if i + 1 != ids.len() {
                return Err("IDs provided after EOS".into());
            }
            return Ok((output, Stop::Eos, i + 1));
        }
        output = decode(&ids[..=i])?;
        if let Some(end) = complete_answer(&output) {
            if i + 1 != ids.len() {
                return Err("IDs provided after required answer-line stop".into());
            }
            output.truncate(end);
            return Ok((output, Stop::AnswerLine, i + 1));
        }
    }
    Ok((
        output,
        if ids.len() == budget {
            Stop::Budget
        } else {
            Stop::Early
        },
        ids.len(),
    ))
}

pub fn run() -> Result<()> {
    let args = std::env::args().skip(1).collect::<Vec<_>>();
    let [root, input, out] = args.as_slice() else {
        return Err("usage: hv2-continuations ROOT GENERATED-IDS.jsonl NEW-OUTPUT.jsonl".into());
    };
    let root = Path::new(root);
    let protocol: Protocol = serde_json::from_slice(&fs::read(
        root.join("experiments/data-specialist/cra-math-hv-v2/decoder.json"),
    )?)?;
    let bytes = fs::read(root.join("data/corpus-store/approved/cra-v1/tokenizer.json"))?;
    if protocol.schema != "cra-hv2-decoder-v1"
        || format!("{:x}", Sha256::digest(&bytes)) != protocol.tokenizer_sha256
    {
        return Err("protocol or tokenizer failed identity check".into());
    }
    let tokenizer = tokenizers::Tokenizer::from_bytes(bytes).map_err(|e| e.to_string())?;
    let mut output = BufWriter::new(File::create_new(out)?);
    let mut seen = BTreeSet::new();
    for line in BufReader::new(File::open(input)?).lines() {
        let row: Continuation = serde_json::from_str(&line?)?;
        if row.id.trim().is_empty() || !seen.insert(row.id.clone()) {
            return Err("empty or duplicate ID".into());
        }
        if row.generated_ids.iter().any(|id| {
            *id == protocol.token_ids.bos
                || *id == protocol.token_ids.pad
                || *id as usize >= tokenizer.get_vocab_size(true)
        }) {
            return Err(format!("{}: illegal generated token ID", row.id).into());
        }
        let (text, stop, _) = settle(
            &row.generated_ids,
            protocol.generation.max_new_tokens,
            protocol.token_ids.eos,
            |ids| {
                tokenizer
                    .decode(ids, false)
                    .map_err(|e| e.to_string().into())
            },
        )?;
        writeln!(
            output,
            "{}",
            json!({"id": row.id, "output": text, "truncated": stop.truncated()})
        )?;
    }
    output.flush()?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn decode(ids: &[u32]) -> Result<String> {
        let tokens = [
            "Answer: 1",
            "\nmore",
            "noise",
            "Answer: ",
            "\n",
            "Answer: 5\n",
        ];
        Ok(ids.iter().map(|&id| tokens[id as usize]).collect())
    }

    #[test]
    fn newline_stop_keeps_only_first_complete_line_and_handles_overhang() {
        assert_eq!(
            settle(&[0, 1], 5, 9, decode).unwrap(),
            ("Answer: 1\n".into(), Stop::AnswerLine, 2)
        );
        assert!(settle(&[0, 1, 2], 5, 9, decode).is_err());
        assert_eq!(
            settle(&[3, 4, 5], 5, 9, decode).unwrap().1,
            Stop::AnswerLine
        );
    }

    #[test]
    fn eos_and_truncation_follow_distinct_paths() {
        assert_eq!(
            settle(&[0, 9], 2, 9, decode).unwrap(),
            ("Answer: 1".into(), Stop::Eos, 2)
        );
        assert!(settle(&[9, 2], 2, 9, decode).is_err());
        assert_eq!(settle(&[0], 1, 9, decode).unwrap().1, Stop::Budget);
        assert_eq!(settle(&[0], 2, 9, decode).unwrap().1, Stop::Early);
        assert!(settle(&[0, 1], 1, 9, decode).is_err());
    }
}
