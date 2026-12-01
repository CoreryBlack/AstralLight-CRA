#![forbid(unsafe_code)]

mod seed;

use std::error::Error;
use std::io::{self, Write};
use std::path::Path;

fn main() -> Result<(), Box<dyn Error>> {
    let mut args = std::env::args().skip(1);
    match (args.next().as_deref(), args.next(), args.next()) {
        (Some("check-archive"), Some(root), None) => {
            let corpus = seed::Corpus::load(Path::new(&root))?;
            let mut out = io::BufWriter::new(io::stdout().lock());
            corpus.report(&mut out)?;
            out.flush()?;
            Ok(())
        }
        (Some("export" | "export-retrieval"), _, _) => {
            Err("the Chinese seed is retired from both training and knowledge retrieval; no export is available".into())
        }
        _ => Err("usage: cra-data check-archive <retired-seed-root>".into()),
    }
}
