#![forbid(unsafe_code)]

use std::collections::{BTreeMap, BTreeSet};
use std::error::Error;
use std::fs::File;
use std::io::{self, BufReader, Read, Write};
use std::ops::RangeInclusive;
use std::path::Path;
use std::process::Command;

use flate2::read::GzDecoder;
use serde::Serialize;
use sha2::{Digest, Sha256};
use tar::Archive;

type Result<T> = std::result::Result<T, Box<dyn Error>>;
const BASE: &str = "https://github.com/jirilebl/ra";
const REVISION: &str = "00f5a8635cfba0d908cd95da53068572f30687b1";
const SOURCE_HASH: &str = "02fe5a7abf5ca82fefbdb04c1ea60da8ff3fc153ec0abcbf0486be9b4faf05a1";
const PICKS: &str =
    include_str!("../../../../data/al-mathcorpus/acquisition/basic-analysis-verbatim-v0.1.tsv");
const DEPENDENCIES: &str = include_str!(
    "../../../../data/al-mathcorpus/acquisition/basic-analysis-dependency-spans-v0.1.tsv"
);
const VOLUMES: [(&str, &str, &str, &str); 2] = [
    (
        "I",
        "basic-analysis-i",
        "realanal.pdf",
        "9c204ae1f1ee1641fa604a6456c0d13db4390db44633ee2df9c9d97b5486b7a6",
    ),
    (
        "II",
        "basic-analysis-ii",
        "realanal2.pdf",
        "a89e544f4010781f16ad39721eb916ecf3d51d9e9d3b91793a66df09b1809da3",
    ),
];

#[derive(Serialize)]
struct Span<'a> {
    first_line: usize,
    last_line: usize,
    source_url: String,
    raw_latex: &'a str,
}

fn main() -> Result<()> {
    const USAGE: &str = "usage: theorem-review <corpus-store> [--dependency-review]";
    let mut args = std::env::args_os().skip(1);
    let root = args.next().ok_or(USAGE)?;
    let picks = match args.next().as_deref() {
        None => PICKS,
        Some(flag) if flag == "--dependency-review" && args.next().is_none() => DEPENDENCIES,
        _ => return Err(USAGE.into()),
    };
    let root = Path::new(&root).join("textbooks");
    let source = root.join("basic-analysis-v6.3-source/source.tar.gz");
    verify_hash(&source, SOURCE_HASH)?;
    let rows = picks
        .lines()
        .skip(1)
        .map(|line| {
            line.split('\t')
                .collect::<Vec<_>>()
                .try_into()
                .map_err(|_| "invalid selection row")
        })
        .collect::<std::result::Result<Vec<[&str; 11]>, _>>()?;
    let wanted = rows.iter().map(|row| row[3]).collect::<BTreeSet<_>>();
    let source_files = read_sources(&source, &wanted)?;
    let mut pdfs = BTreeMap::new();
    for (volume, slug, filename, hash) in VOLUMES {
        let pdf = root.join(slug).join("book.pdf");
        verify_hash(&pdf, hash)?;
        let result = Command::new("pdftotext")
            .args(["-enc", "UTF-8", "-layout"])
            .arg(&pdf)
            .arg("-")
            .output()?;
        if !result.status.success() {
            return Err(format!("pdftotext failed for {}", pdf.display()).into());
        }
        pdfs.insert(volume, (String::from_utf8(result.stdout)?, filename, hash));
    }

    let mut out = Vec::new();
    let mut seen = BTreeSet::new();
    for [
        number,
        volume,
        section,
        file,
        kind,
        statements,
        proofs,
        context,
        printed,
        pages,
        reason,
    ] in rows
    {
        if !seen.insert((volume, number)) || reason.is_empty() {
            return Err("duplicate selection or missing review reason".into());
        }
        let (environment, heading) = match kind {
            "definition" => ("defn", "Definition"),
            "theorem" => ("thm", "Theorem"),
            "lemma" => ("lemma", "Lemma"),
            "proposition" => ("prop", "Proposition"),
            _ => return Err("unrecognized assertion kind".into()),
        };
        let tex = &source_files[file];
        let chapter = tex
            .lines()
            .next()
            .filter(|line| line.starts_with("\\chapter"))
            .ok_or("missing original chapter title")?;
        let statement = span(tex, file, statements)?;
        check_environment(&statement, environment)?;
        let proof = if proofs == "-" {
            None
        } else {
            let proof = span(tex, file, proofs)?;
            check_environment(&proof, "proof")?;
            if proof.first_line <= statement.last_line {
                return Err("proof must follow the statement".into());
            }
            Some(proof)
        };
        let context = context
            .split(';')
            .filter(|value| *value != "-")
            .map(|range| span(tex, file, range))
            .collect::<Result<Vec<_>>>()?;
        let permitted_pages = parse_pages(pages)?;
        let printed_pages = parse_pages(printed)?;
        let (pdf, pdf_name, pdf_hash) = pdfs.get(volume).ok_or("invalid volume")?;
        if permitted_pages
            .iter()
            .any(|&page| page > pdf.split('\u{c}').count().saturating_sub(1))
        {
            return Err(format!("PDF page range does not exist for {number}").into());
        }
        let statement_page = find_page(pdf, heading, number)?;
        if !permitted_pages.contains(&statement_page) || !printed_pages.contains(&statement_page) {
            return Err(format!("printed or physical page does not cover {number}").into());
        }
        out.push(serde_json::json!({
            "id": format!("lebl-ra-v6.3-{volume}-{number}"), "language": "en",
            "kind": kind, "printed_number": number, "section": section, "chapter_source": chapter,
            "book": "Basic Analysis: Introduction to Real Analysis", "author": "Jiří Lebl",
            "edition": "6th edition, revision 6.3", "volume": volume,
            "license": "CC-BY-SA-4.0", "license_url": "https://creativecommons.org/licenses/by-sa/4.0/",
            "license_evidence": format!("{BASE}/blob/{REVISION}/LICENSE.md"),
            "source_revision": REVISION, "source_archive_sha256": SOURCE_HASH, "source_path": file,
            "pdf_sha256": pdf_hash, "pdf_url": format!("https://www.jirka.org/ra/{pdf_name}#page={statement_page}"),
            "statement_printed_page": statement_page, "statement_pdf_page": statement_page,
            "review_printed_pages": printed_pages, "review_pdf_pages": permitted_pages,
            "statement": statement, "proof": proof, "context": context,
            "status": "review_only", "training_admitted": false, "retrieval_admitted": false,
            "reason": reason
        }));
    }
    if out.is_empty() {
        return Err("no cards extracted".into());
    }
    let mut stdout = io::BufWriter::new(io::stdout().lock());
    for row in out {
        serde_json::to_writer(&mut stdout, &row)?;
        writeln!(stdout)?;
    }
    stdout.flush()?;
    Ok(())
}

fn verify_hash(path: &Path, expected: &str) -> Result<()> {
    let mut reader = BufReader::new(File::open(path)?);
    let mut hasher = Sha256::new();
    io::copy(&mut reader, &mut hasher)?;
    if format!("{:x}", hasher.finalize()) != expected {
        return Err(format!("digest mismatch for {}", path.display()).into());
    }
    Ok(())
}

fn read_sources(path: &Path, wanted: &BTreeSet<&str>) -> Result<BTreeMap<String, String>> {
    let mut archive = Archive::new(GzDecoder::new(File::open(path)?));
    let prefix = format!("ra-{REVISION}/");
    let mut sources = BTreeMap::new();
    for entry in archive.entries()? {
        let mut entry = entry?;
        let path = entry.path()?.into_owned();
        let Some(name) = path.to_str().and_then(|name| name.strip_prefix(&prefix)) else {
            continue;
        };
        if !wanted.contains(name) {
            continue;
        }
        if !entry.header().entry_type().is_file() || entry.size() > 1_000_000 {
            return Err("invalid selected archive member".into());
        }
        let mut tex = String::new();
        entry.read_to_string(&mut tex)?;
        if sources.insert(name.to_string(), tex).is_some() {
            return Err("duplicate archive member".into());
        }
    }
    if sources.len() != wanted.len() {
        return Err("missing selected archive member".into());
    }
    Ok(sources)
}

fn bounds(text: &str) -> Result<RangeInclusive<usize>> {
    let (from, to) = text.split_once('-').unwrap_or((text, text));
    let (from, to) = (from.parse()?, to.parse()?);
    if from == 0 || to < from || to - from > 500 {
        return Err("invalid range".into());
    }
    Ok(from..=to)
}

fn parse_pages(text: &str) -> Result<Vec<usize>> {
    Ok(text
        .split(',')
        .map(bounds)
        .collect::<Result<Vec<_>>>()?
        .into_iter()
        .flatten()
        .collect())
}

fn span<'a>(tex: &'a str, file: &str, lines: &str) -> Result<Span<'a>> {
    let range = bounds(lines)?;
    let (first, last) = (*range.start(), *range.end());
    let start = tex
        .split_inclusive('\n')
        .take(first - 1)
        .map(str::len)
        .sum::<usize>();
    let mut chunks = tex[start..].split_inclusive('\n');
    let size = chunks
        .by_ref()
        .take(last - first)
        .map(str::len)
        .sum::<usize>()
        + chunks
            .next()
            .ok_or("source location past end of file")?
            .len();
    Ok(Span {
        first_line: first,
        last_line: last,
        source_url: format!("{BASE}/blob/{REVISION}/{file}#L{first}-L{last}"),
        raw_latex: &tex[start..start + size],
    })
}

fn check_environment(span: &Span<'_>, name: &str) -> Result<()> {
    if !span
        .raw_latex
        .trim_start()
        .starts_with(&format!("\\begin{{{name}}}"))
        || !span
            .raw_latex
            .trim_end()
            .ends_with(&format!("\\end{{{name}}}"))
    {
        return Err(format!("unbalanced {name} span: {}", span.source_url).into());
    }
    Ok(())
}

fn find_page(pdf: &str, heading: &str, number: &str) -> Result<usize> {
    let prefix = format!("{heading} {number}");
    let mut pages = pdf.split('\u{c}').enumerate().filter(|(_, page)| {
        page.lines().any(|line| {
            line.trim_start()
                .strip_prefix(&prefix)
                .is_some_and(|rest| rest.trim_start().starts_with(['.', '(']))
        })
    });
    let (page, _) = pages
        .next()
        .ok_or_else(|| format!("number not found: {prefix}"))?;
    if pages.next().is_some() {
        return Err(format!("ambiguous printed number: {prefix}").into());
    }
    Ok(page + 1)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn exact_slice_preserves_spacing_comments_and_operators() {
        let source = "outside\r\n\\begin{lemma} % header\r\n$\\forall x \\in A, x \\ne 0$.  \r\n\\end{lemma}\r\n";
        assert_eq!(
            span(source, "test.tex", "2-4").unwrap().raw_latex,
            &source[9..]
        );
        assert!(check_environment(&span(source, "test.tex", "2-3").unwrap(), "lemma").is_err());
        assert!(span(source, "test.tex", "2-5").is_err());
    }

    #[test]
    fn page_number_requires_a_unique_exact_heading() {
        let pdf = "Theorem 4.2.50. Other\u{c}Theorem 4.2.5 (Name). Statement\u{c}";
        assert_eq!(find_page(pdf, "Theorem", "4.2.5").unwrap(), 2);
        assert!(find_page(pdf, "Definition", "4.2.5").is_err());
        assert!(find_page(&pdf.repeat(2), "Theorem", "4.2.5").is_err());
    }
}
