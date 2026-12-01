#![forbid(unsafe_code)]

#[path = "corpus-source-ledger/compare.rs"]
mod compare;
#[path = "corpus-source-ledger/contract.rs"]
mod contract;
#[path = "corpus-source-ledger/inventory.rs"]
mod inventory;
#[path = "corpus-source-ledger/spans.rs"]
mod spans;

use sha2::{Digest, Sha256};
use std::io::{self, Write};
use std::path::Path;

const FINGERPRINT_VERSION: &str = "cra-corpus-text-v1";
type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;

fn sha256(bytes: impl AsRef<[u8]>) -> String {
    format!("{:x}", Sha256::digest(bytes.as_ref()))
}

fn lower_hex(s: &str, len: usize) -> bool {
    s.len() == len
        && s.bytes()
            .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
}

fn require(ok: bool, message: impl Into<String>) -> Result<()> {
    if !ok {
        return Err(message.into().into());
    }
    Ok(())
}

fn main() -> std::process::ExitCode {
    let args: Vec<_> = std::env::args_os().skip(1).collect();
    let result = match args.as_slice() {
        [cmd, root, store] if cmd == "inventory" => {
            inventory::run(Path::new(root), Path::new(store))
        }
        [cmd, reviewed, exclusions, expected] if cmd == "check-contract" => {
            contract::run(Path::new(reviewed), Path::new(exclusions), expected.to_str())
        }
        _ => Err("usage: corpus-source-ledger inventory <cra-root> <local-source-root>\n       corpus-source-ledger check-contract <review.json> <private-exclusions.json> <expected-private-sha256>".into()),
    };
    match result.and_then(|value| {
        let mut out = io::BufWriter::new(io::stdout().lock());
        serde_json::to_writer_pretty(&mut out, &value)?;
        out.write_all(b"\n")?;
        out.flush()?;
        Ok(())
    }) {
        Ok(()) => std::process::ExitCode::SUCCESS,
        Err(err) => {
            eprintln!("corpus-source-ledger: {err}");
            std::process::ExitCode::FAILURE
        }
    }
}
