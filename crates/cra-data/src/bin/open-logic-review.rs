#![forbid(unsafe_code)]

use std::collections::{BTreeMap, BTreeSet};
use std::fs::{self, OpenOptions};
use std::io::{self, BufWriter, Write};
use std::path::Path;
use std::process::Command;

use flate2::read::GzDecoder;
use serde::Serialize;
use sha2::{Digest, Sha256};
use tar::Archive;

type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;
const REVISION: &str = "2e19d0957dca5effe1e739efb13018573bbc41ce";
const SOURCE_SHA: &str = "929f594f4d99d8604e852e4c9ef5b7b6d421e8f33e9b2158431ef38164aecc3f";
const PDF_SHA: &str = "4a9a8a82347628b5509ad44970acedd3daeb459b51e41b4c70497d538f1e3464";
const BASE: &str = "https://github.com/OpenLogicProject/OpenLogic";
const PDF_URL: &str = "https://builds.openlogicproject.org/open-logic-complete.pdf";
const FOL: &str = "content/first-order-logic/syntax-and-semantics";
const PICKS: &str =
    include_str!("../../../../data/al-mathcorpus/acquisition/open-logic-verbatim-v0.1.tsv");

#[derive(Serialize)]
struct Span {
    path: String,
    first_line: usize,
    last_line: usize,
    sha256: String,
    source_url: String,
}

fn hash(bytes: &[u8]) -> String {
    format!("{:x}", Sha256::digest(bytes))
}

fn checked(path: &Path, sha: &str) -> Result<Vec<u8>> {
    let bytes = fs::read(path)?;
    if hash(&bytes) != sha {
        return Err(format!("unexpected digest for {}", path.display()).into());
    }
    Ok(bytes)
}

fn members(archive: &[u8], wanted: &BTreeSet<String>) -> Result<BTreeMap<String, String>> {
    use std::io::Read;

    let prefix = format!("OpenLogic-{REVISION}/");
    let mut members = BTreeMap::new();
    for entry in Archive::new(GzDecoder::new(archive)).entries()? {
        let mut entry = entry?;
        let path = entry.path()?.into_owned();
        let Some(path) = path.to_str().and_then(|name| name.strip_prefix(&prefix)) else {
            continue;
        };
        if !wanted.contains(path) {
            continue;
        }
        if !entry.header().entry_type().is_file() || entry.size() > 1_000_000 {
            return Err("invalid selected archive entry".into());
        }
        let mut text = String::new();
        entry.read_to_string(&mut text)?;
        if members.insert(path.into(), text).is_some() {
            return Err(format!("duplicate archive entry: {path}").into());
        }
    }
    if members.len() != wanted.len() {
        return Err("selected source members missing".into());
    }
    Ok(members)
}

fn source_span<'a>(path: &str, text: &'a str, coords: &str, env: &str) -> Result<(Span, &'a str)> {
    let (first, last) = coords
        .split_once('-')
        .ok_or("expected explicit source range")?;
    let (first, last): (usize, usize) = (first.parse()?, last.parse()?);
    if first == 0 || last < first || last - first > 1000 {
        return Err("invalid source coordinates".into());
    }
    let mut lines = text.split_inclusive('\n');
    let before = lines.by_ref().take(first - 1).map(str::len).sum::<usize>();
    let bytes = lines
        .by_ref()
        .take(last - first)
        .map(str::len)
        .sum::<usize>()
        + lines
            .next()
            .ok_or("source coordinates exceed document")?
            .len();
    let raw = &text[before..before + bytes];
    if !raw.trim_start().starts_with(&format!("\\begin{{{env}}}"))
        || !raw.trim_end().ends_with(&format!("\\end{{{env}}}"))
    {
        return Err(format!("unclosed {env}: {path}#{coords}").into());
    }
    Ok((
        Span {
            path: path.into(),
            first_line: first,
            last_line: last,
            sha256: hash(raw.as_bytes()),
            source_url: format!("{BASE}/blob/{REVISION}/{path}#L{first}-L{last}"),
        },
        raw,
    ))
}

fn page_matches(page: &str, kind: &str, number: &str, printed: &str) -> bool {
    let heading = format!("{kind} {number}");
    page.lines().any(|line| {
        line.trim_start()
            .strip_prefix(&heading)
            .is_some_and(|rest| {
                rest.starts_with(['.', ' '])
                    && rest
                        .get(1..)
                        .is_some_and(|s| !s.starts_with(|c: char| c.is_ascii_digit()))
            })
    }) && page.lines().any(|line| {
        line.contains("Release : 2e19d09 (2026-11-24)")
            && (line.split_whitespace().next() == Some(printed)
                || line.split_whitespace().last() == Some(printed))
    })
}

fn main() -> Result<()> {
    let [root, out] = std::env::args_os()
        .skip(1)
        .collect::<Vec<_>>()
        .try_into()
        .map_err(|_| "usage: open-logic-review <corpus-store> <new-output-directory>")?;
    let (root, out) = (Path::new(&root).join("textbooks"), Path::new(&out));
    let archive = checked(
        &root.join("open-logic-2e19d09-source/source.tar.gz"),
        SOURCE_SHA,
    )?;
    let pdf = root.join("open-logic-complete/book.pdf");
    checked(&pdf, PDF_SHA)?;
    let output = Command::new("pdftotext")
        .args(["-enc", "UTF-8", "-layout"])
        .arg(pdf)
        .arg("-")
        .output()?;
    if !output.status.success() {
        return Err("pdftotext failed; no assertion pages verified".into());
    }
    let pdf = std::str::from_utf8(&output.stdout)?;
    let pages = pdf.split('\u{c}').collect::<Vec<_>>();
    if !pages.first().is_some_and(|page| {
        page.contains("Revision: 2e19d09") && page.contains("Commons Attribution 4.0")
    }) {
        return Err("expected the pinned edition's license and revision on page one".into());
    }
    let sources = [
        "first-order-languages.tex",
        "terms-formulas.tex",
        "free-vars-sentences.tex",
        "structures.tex",
        "satisfaction.tex",
        "semantic-notions.tex",
    ];
    let support = [
        "LICENSE.md",
        "open-logic-complete.tex",
        "open-logic-complete-config.sty",
        "sty/open-logic.sty",
        "sty/open-logic-formulas.sty",
        "sty/open-logic-selective.sty",
        "sty/open-logic-tokenize.sty",
    ];
    let wanted = sources
        .map(|name| format!("{FOL}/{name}"))
        .into_iter()
        .chain(support.map(str::to_owned))
        .collect::<BTreeSet<_>>();
    let members = members(&archive, &wanted)?;
    if !members["LICENSE.md"]
        .contains("Creative Commons Attribution 4.0 International Public License")
    {
        return Err("expected the archive's CC BY 4.0 license".into());
    }
    let mut records = BTreeMap::new();
    let mut payloads = BTreeMap::new();
    for row in PICKS.lines().skip(1) {
        let [number, kind, name, statement, proof, printed, physical]: [&str; 7] = row
            .split('\t')
            .collect::<Vec<_>>()
            .try_into()
            .map_err(|_| "invalid selection")?;
        let (env, label) = match kind {
            "definition" => ("defn", "Definition"),
            "proposition" => ("prop", "Proposition"),
            "theorem" => ("thm", "Theorem"),
            _ => return Err("unsupported assertion kind".into()),
        };
        let index = physical
            .parse::<usize>()?
            .checked_sub(1)
            .ok_or("invalid page")?;
        if !pages
            .get(index)
            .is_some_and(|page| page_matches(page, label, number, printed))
        {
            return Err(format!("publisher PDF page check failed for {number}").into());
        }
        let path = format!("{FOL}/{name}");
        let source = members.get(&path).ok_or("unknown selection source")?;
        let (statement, statement_raw) = source_span(&path, source, statement, env)?;
        let proof = if proof == "-" {
            None
        } else {
            let (proof, raw) = source_span(&path, source, proof, "proof")?;
            if proof.first_line <= statement.last_line {
                return Err("proof overlaps statement".into());
            }
            Some((proof, raw))
        };
        let id = format!("open-logic-2e19d09-{number}");
        let section = if name == "terms-formulas.tex" {
            "15.3 Terms and Formulas"
        } else {
            "16.7 Semantic Notions"
        };
        let chapter = if name == "terms-formulas.tex" {
            "15 Syntax of First-Order Logic"
        } else {
            "16 Semantics of First-Order Logic"
        };
        let record = serde_json::json!({
            "id":id,"kind":kind,"statement":statement,"proof":proof.as_ref().map(|(p,_)| p),
            "chapter":chapter,"section":section,"printed_number":number,
            "printed_page":printed.parse::<usize>()?,"physical_pdf_page":index+1,"pdf_url":format!("{PDF_URL}#page={}",index+1),
            "status":"review_only", "context_closed":false,
        });
        if records.insert(id.clone(), record).is_some() {
            return Err("duplicate assertion ID".into());
        }
        payloads.insert(id, serde_json::json!({"statement_raw_latex":statement_raw,"proof_raw_latex":proof.map(|(_,raw)| raw)}));
    }
    let materials: BTreeMap<_, _> = members
        .iter()
        .map(|(path, text)| (path, hash(text.as_bytes())))
        .collect();
    // Metadata and byte-preserving mathematical payloads are distinct. The
    // author archive supplies context and macros; nothing is expanded here.
    fs::create_dir(out)?;
    write(out.join("payloads.json").as_path(), &payloads)?;
    write(
        out.join("review.json").as_path(),
        &serde_json::json!({
            "status":"review_only", "training_admitted":0, "retrieval_admitted":0,
            "book":"The Open Logic Text", "author":"Open Logic Project", "edition":"Complete build 2026-11-24",
            "language":"en", "license":"CC-BY-4.0", "license_url":"https://creativecommons.org/licenses/by/4.0/",
            "license_source":format!("{BASE}/blob/{REVISION}/LICENSE.md"), "source_archive_sha256":SOURCE_SHA,
            "source_revision":REVISION, "pdf_sha256":PDF_SHA, "source_support_sha256":materials,
            "limitations":["source macros and edition-specific tags retained, not rendered or equivalence-checked", "proof dependency closure not verified", "PDF used only to verify edition and statement locator"],
            "records":records,
        }),
    )?;
    Ok(())
}

fn write(path: &Path, data: &impl Serialize) -> Result<()> {
    let mut out = BufWriter::new(OpenOptions::new().create_new(true).write(true).open(path)?);
    serde_json::to_writer_pretty(&mut out, data)?;
    writeln!(out)?;
    out.flush().map_err(io::Error::into)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn copies_author_whitespace_and_never_infers_a_missing_end() {
        let text = "outside\r\n\\begin{defn}[A]\r\n  $\\lforall[x][!A]$  \r\n\\end{defn}\r\n";
        assert_eq!(
            source_span("def.tex", text, "2-4", "defn").unwrap().1,
            &text[9..]
        );
        assert!(source_span("def.tex", text, "2-3", "defn").is_err());
        assert!(source_span("def.tex", text, "2-5", "defn").is_err());
    }

    #[test]
    fn requires_same_number_physical_footer_and_edition() {
        let page = "  Definition 15.4 (Terms).\n212  Release : 2e19d09 (2026-11-24)\n";
        assert!(page_matches(page, "Definition", "15.4", "212"));
        assert!(!page_matches(page, "Definition", "15.4", "213"));
        assert!(!page_matches(
            &page.replace("15.4", "15.41"),
            "Definition",
            "15.4",
            "212"
        ));
        assert!(!page_matches(
            &page.replace("2e19d09", "b9b5cf0"),
            "Definition",
            "15.4",
            "212"
        ));
    }
}
