#![forbid(unsafe_code)]

#[path = "mathlib-index/anchors.rs"]
mod anchors;

use std::collections::{BTreeMap, BTreeSet};
use std::error::Error;
use std::fs::{self, File, OpenOptions};
use std::io::{self, BufWriter, Read, Write};
use std::path::Path;

use flate2::bufread::GzDecoder;
use serde::Serialize;
use tar::Archive;

const UPSTREAM: &str = "https://github.com/leanprover-community/mathlib4";
const DOMAINS: &[&str] = &[
    "Algebra",
    "Analysis",
    "Combinatorics",
    "Data",
    "FieldTheory",
    "Geometry",
    "GroupTheory",
    "LinearAlgebra",
    "Logic",
    "MeasureTheory",
    "NumberTheory",
    "Order",
    "Probability",
    "RingTheory",
    "SetTheory",
    "Topology",
];
const MAX_MODULE_BYTES: u64 = 8 * 1024 * 1024;
const MAX_TAR_BYTES: u64 = 256 * 1024 * 1024;

#[derive(Serialize)]
struct Module<'a> {
    path: &'a str,
    source_url: String,
    source: &'a str,
}

#[derive(Serialize)]
struct Anchor<'a> {
    path: &'a str,
    line: usize,
    kind: &'a str,
    surface_name: &'a str,
    source_url: String,
}

#[derive(Default, Serialize)]
struct Counts {
    modules: usize,
    source_bytes: usize,
    anchors: usize,
}

struct Shard {
    modules: BufWriter<File>,
    anchors: BufWriter<File>,
    counts: Counts,
}

impl Shard {
    fn open(dir: &Path, domain: &str) -> io::Result<Self> {
        fn new(path: &Path) -> io::Result<BufWriter<File>> {
            Ok(BufWriter::new(
                OpenOptions::new().write(true).create_new(true).open(path)?,
            ))
        }
        Ok(Self {
            modules: new(&dir.join(format!("{domain}.modules.jsonl")))?,
            anchors: new(&dir.join(format!("{domain}.anchors.jsonl")))?,
            counts: Counts::default(),
        })
    }
}

fn main() -> Result<(), Box<dyn Error>> {
    let args = std::env::args().skip(1).collect::<Vec<_>>();
    let [archive, revision, output] = args.as_slice() else {
        return Err(
            "usage: mathlib-index <source.tar.gz> <40-character commit> <new-output-directory>"
                .into(),
        );
    };
    if revision.len() != 40
        || !revision
            .bytes()
            .all(|b| b.is_ascii_hexdigit() && !b.is_ascii_uppercase())
    {
        return Err("expected a lowercase full Git commit".into());
    }
    let output = Path::new(output);
    let file = File::open(archive)?;
    let input = GzDecoder::new(io::BufReader::new(file)).take(MAX_TAR_BYTES + 1);
    let mut archive = Archive::new(input);
    fs::create_dir(output)?;
    let prefix = format!("mathlib4-{revision}/");
    let mut seen = BTreeSet::new();
    let mut shards = BTreeMap::<String, Shard>::new();
    for entry in archive.entries()? {
        let mut entry = entry?;
        let path = entry
            .path()?
            .to_str()
            .ok_or("non-UTF-8 archive path")?
            .to_owned();
        let ty = entry.header().entry_type();
        if ty.is_pax_global_extensions() || (ty.is_dir() && path == prefix.trim_end_matches('/')) {
            continue;
        }
        let Some(relative) = path.strip_prefix(&prefix) else {
            return Err(format!("unexpected path outside pinned archive root: {path}").into());
        };
        let Some(domain) = domain(relative) else {
            continue;
        };
        if !ty.is_file() || entry.size() > MAX_MODULE_BYTES {
            return Err(format!("invalid source entry: {relative}").into());
        }
        if !seen.insert(relative.to_owned()) {
            return Err(format!("duplicate source entry: {relative}").into());
        }
        let mut source = String::new();
        entry.read_to_string(&mut source)?;
        if !shards.contains_key(domain) {
            shards.insert(domain.into(), Shard::open(output, domain)?);
        }
        let shard = shards.get_mut(domain).expect("opened shard");
        let source_url = format!("{UPSTREAM}/blob/{revision}/{relative}");
        shard.counts.modules += 1;
        shard.counts.source_bytes += source.len();
        for (line, kind, surface_name) in anchors::find(&source) {
            json_line(
                &mut shard.anchors,
                &Anchor {
                    path: relative,
                    line,
                    kind,
                    surface_name,
                    source_url: format!("{source_url}#L{line}"),
                },
            )?;
            shard.counts.anchors += 1;
        }
        json_line(
            &mut shard.modules,
            &Module {
                path: relative,
                source_url,
                source: &source,
            },
        )?;
    }
    let mut input = archive.into_inner();
    io::copy(&mut input, &mut io::sink())?;
    if input.limit() == 0 || shards.len() != DOMAINS.len() {
        return Err("archive exceeds the size limit or lacks expected domains".into());
    }
    let mut summary = BTreeMap::new();
    for (domain, mut shard) in shards {
        shard.modules.flush()?;
        shard.anchors.flush()?;
        summary.insert(domain, shard.counts);
    }
    let mut manifest = BufWriter::new(
        OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(output.join("report.json"))?,
    );
    serde_json::to_writer_pretty(
        &mut manifest,
        &serde_json::json!({
            "upstream": UPSTREAM,
            "git_commit": revision,
            "license": "Apache-2.0",
            "index_kind": "lexical_top_level_declaration_anchors",
            "local_lean_verification": false,
            "training_admitted": false,
            "domains": summary,
            "totals": {
                "modules": summary.values().map(|s| s.modules).sum::<usize>(),
                "source_bytes": summary.values().map(|s| s.source_bytes).sum::<usize>(),
                "anchors": summary.values().map(|s| s.anchors).sum::<usize>(),
            }
        }),
    )?;
    writeln!(manifest)?;
    manifest.flush()?;
    Ok(())
}

fn domain(relative: &str) -> Option<&str> {
    let mut parts = relative.split('/');
    if parts.next()? != "Mathlib" {
        return None;
    }
    let domain = parts.next()?;
    let first = parts.next()?;
    if !relative.ends_with(".lean")
        || !DOMAINS.contains(&domain)
        || !safe_component(first)
        || !parts.all(safe_component)
    {
        return None;
    }
    Some(domain)
}

fn safe_component(part: &str) -> bool {
    !part.is_empty()
        && part
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b"_-.".contains(&b))
        && part != ".."
        && part != "."
}

fn json_line(mut out: impl Write, value: &impl Serialize) -> io::Result<()> {
    serde_json::to_writer(&mut out, value)?;
    writeln!(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn source_paths_are_limited_to_regular_mathematics_modules() {
        assert_eq!(
            domain("Mathlib/LinearAlgebra/Matrix/Determinant/Basic.lean"),
            Some("LinearAlgebra")
        );
        for path in [
            "./Mathlib/Logic/A.lean",
            "Mathlib/Logic/../Tactic/A.lean",
            "Mathlib/Tactic/A.lean",
            "Mathlib/Data//A.lean",
            "Mathlib/Data/A.lean.bak",
            "Mathlib/Data.lean",
        ] {
            assert_eq!(domain(path), None, "{path}");
        }
    }
}
