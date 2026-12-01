use super::compare::{Unit, brace_status, keys};
use super::inventory::{json_file, json_lines, text};
use super::{Result, require, sha256};
use flate2::read::GzDecoder;
use serde_json::{Value, json};
use std::collections::{BTreeMap, BTreeSet};
use std::fs::File;
use std::io::Read;
use std::path::{Component, Path};

pub(super) const BASIC_REV: &str = "00f5a8635cfba0d908cd95da53068572f30687b1";
pub(super) const LOGIC_REV: &str = "2e19d0957dca5effe1e739efb13018573bbc41ce";
pub(super) const BASIC: &str = "textbooks/basic-analysis-v6.3-source/source.tar.gz";
pub(super) const LOGIC: &str = "textbooks/open-logic-2e19d09-source/source.tar.gz";

pub(super) fn archive_files(
    path: &Path,
    root: &str,
    wanted: &BTreeSet<String>,
) -> Result<BTreeMap<String, String>> {
    let mut archive = tar::Archive::new(GzDecoder::new(File::open(path)?));
    let mut found = BTreeMap::new();
    for entry in archive.entries()? {
        let mut entry = entry?;
        if entry.header().entry_type().is_pax_global_extensions() {
            continue;
        }
        let member_path = entry.path()?.into_owned();
        require(
            member_path
                .components()
                .all(|c| matches!(c, Component::Normal(_))),
            "non-relative archive path",
        )?;
        let child = member_path
            .strip_prefix(root)
            .map_err(|_| format!("unexpected root for {}: expected {root}", path.display()))?;
        let Some(name) = child.to_str().filter(|p| wanted.contains(*p)) else {
            continue;
        };
        require(
            entry.header().entry_type().is_file() && entry.size() <= 16 * 1024 * 1024,
            "expected a bounded regular archive member",
        )?;
        let mut bytes = String::new();
        entry.read_to_string(&mut bytes)?;
        require(
            found.insert(name.to_string(), bytes).is_none(),
            "duplicate archive member",
        )?;
    }
    if found.len() != wanted.len() {
        let missing = wanted
            .iter()
            .filter(|p| !found.contains_key(*p))
            .collect::<Vec<_>>();
        return Err(format!(
            "required archive members missing in {}: {missing:?}",
            path.display()
        )
        .into());
    }
    Ok(found)
}

fn line_slice(text: &str, first: u64, last: u64) -> Result<String> {
    require(first >= 1 && last >= first, "invalid source line range")?;
    let lines = text.split_inclusive('\n').collect::<Vec<_>>();
    let span = lines
        .get(usize::try_from(first - 1)?..usize::try_from(last)?)
        .ok_or("source line range outside archive member")?;
    Ok(span.concat())
}

struct Span<'a> {
    pub id: String,
    pub role: &'a str,
    pub member: &'a str,
    pub span: &'a Value,
    pub raw: &'a str,
}

fn index_span(
    s: Span<'_>,
    archive: &BTreeMap<String, String>,
    base: &str,
    group: &'static str,
    out: &mut Vec<Unit>,
) -> Result<Value> {
    let first = s.span["first_line"].as_u64().ok_or("missing first line")?;
    let last = s.span["last_line"].as_u64().ok_or("missing last line")?;
    let url = format!("{base}/{}#L{first}-L{last}", s.member);
    let member = archive
        .get(s.member)
        .ok_or("archive member is not indexed")?;
    require(
        s.span["source_url"] == url && line_slice(member, first, last)? == s.raw,
        format!(
            "source locator or exact archive slice mismatch for {}",
            s.id
        ),
    )?;
    let syntax = brace_status(s.raw, true);
    let (exact, normal, structure) = keys(s.raw);
    let entry = json!({"id":s.id,"role":s.role,"path":s.member,"first_line":first,"last_line":last,
        "publisher_locator":url,"byte_length":s.raw.len(),"exact_sha256":exact,"normalized_sha256":normal,
        "structure_sha256":structure,"syntax_review":syntax,"archive_slice_verified":true});
    out.push(Unit {
        id: s.id,
        group,
        text: s.raw.to_string(),
    });
    Ok(entry)
}

pub(super) fn review(store: &Path, historic: &Path, units: &mut Vec<Unit>) -> Result<Value> {
    let legacy = json_file(&historic.join("admission.json"))?;
    let basic_inventory = json_file(&historic.join("basic-analysis-inventory.json"))?;
    let logic_spans = json_lines(&historic.join("source-excerpts.jsonl"))?;
    let logic_dir = store.join("processed/theorem-cards/open-logic-2e19d09-review-v0.1");
    let logic_review = json_file(&logic_dir.join("review.json"))?;
    let logic_payloads = json_file(&logic_dir.join("payloads.json"))?;
    let logic_members = logic_spans
        .iter()
        .map(|r| Ok(text(&r["source_span"], "path")?.to_string()))
        .collect::<Result<_>>()?;
    let logic_archive = archive_files(
        &store.join(LOGIC),
        &format!("OpenLogic-{LOGIC_REV}"),
        &logic_members,
    )?;
    let mut logic = BTreeMap::<&str, Vec<Value>>::new();
    for row in &logic_spans {
        let id = text(row, "record_id")?;
        let raw = text(row, "raw_latex")?;
        let role = text(row, "excerpt_role")?;
        require(
            matches!(role, "statement" | "proof")
                && row["source_revision"] == LOGIC_REV
                && row["context_closed"] == false
                && row["language"] == "en"
                && row["formal_training_admitted"] == false
                && row["retrieval_admitted"] == false
                && row["exam_eligible"] == false
                && logic_review["source_revision"] == LOGIC_REV
                && logic_review["records"][id]["context_closed"] == false
                && logic_payloads[id][format!("{role}_raw_latex")] == raw
                && row["exact_bytes_sha256"] == sha256(raw)
                && logic_review["records"][id][role]["sha256"] == sha256(raw),
            "Open Logic evidence mismatch",
        )?;
        let entry = index_span(
            Span {
                id: format!("{id}:{role}"),
                role,
                member: text(&row["source_span"], "path")?,
                span: &row["source_span"],
                raw,
            },
            &logic_archive,
            &format!("https://github.com/OpenLogicProject/OpenLogic/blob/{LOGIC_REV}"),
            "open_logic",
            units,
        )?;
        logic.entry(id).or_default().push(entry);
    }
    require(
        legacy["counts"]["open_logic_exact_source_spans"] == logic_spans.len()
            && legacy["counts"]["open_logic_assertions"] == logic.len()
            && logic_review["records"]
                .as_object()
                .is_some_and(|r| r.len() == logic.len()),
        "Open Logic record counts differ from prior evidence",
    )?;
    let logic_rows = logic.into_iter().map(|(id, spans)| {
        let row = &logic_review["records"][id];
        json!({"id":id,"kind":row["kind"],"physical_page":row["physical_pdf_page"],"printed_page":row["printed_page"],
            "printed_number":row["printed_number"],"section":row["section"],"context_closed":false,"spans":spans})
    }).collect::<Vec<_>>();
    let selection =
        json_lines(&store.join("processed/theorem-cards/basic-analysis-v6.3/review.jsonl"))?;
    let dependencies = json_lines(
        &store.join("processed/theorem-cards/basic-analysis-v6.3-dependencies-v0.1/review.jsonl"),
    )?;
    require(
        basic_inventory["selection_entry_count"] == selection.len()
            && basic_inventory["dependency_review_entry_count"] == dependencies.len(),
        "Basic Analysis record counts differ from prior evidence",
    )?;
    let members = selection
        .iter()
        .chain(&dependencies)
        .map(|row| Ok(text(row, "source_path")?.to_string()))
        .collect::<Result<_>>()?;
    let basic_archive = archive_files(&store.join(BASIC), &format!("ra-{BASIC_REV}"), &members)?;
    let basic_start = units.len();
    let mut basic = Vec::new();
    let mut ids = BTreeSet::new();
    for (kind, rows, history) in [
        ("selection", selection, "selection_rows"),
        ("dependency", dependencies, "dependency_review_records"),
    ] {
        let historic_rows = basic_inventory[history]
            .as_array()
            .ok_or("missing prior Basic Analysis rows")?;
        for row in &rows {
            let id = text(row, "id")?;
            require(
                ids.insert(id.to_string())
                    && row["status"] == "review_only"
                    && row["training_admitted"] == false
                    && row["source_revision"] == BASIC_REV
                    && row["language"] == "en"
                    && row["license"] == "CC-BY-SA-4.0"
                    && row["retrieval_admitted"] == false,
                "unexpected Basic Analysis review record",
            )?;
            let member = text(row, "source_path")?;
            let previous = historic_rows
                .iter()
                .find(|r| {
                    if kind == "selection" {
                        r["number"] == row["printed_number"] && r["volume"] == row["volume"]
                    } else {
                        r["record_id"] == id
                    }
                })
                .ok_or_else(|| format!("prior Basic Analysis entry missing for {id}"))?;
            require(
                previous["source_path"] == member,
                "prior Basic Analysis source path mismatch",
            )?;
            let range = |v: &Value| format!("{}-{}", v["first_line"], v["last_line"]);
            if kind == "selection" {
                let context_ranges = row["context"]
                    .as_array()
                    .ok_or("missing Basic Analysis context array")?
                    .iter()
                    .map(range)
                    .collect::<Vec<_>>()
                    .join(";");
                require(
                    previous["statement_lines"] == range(&row["statement"])
                        && previous["proof_lines"]
                            == if row["proof"].is_null() {
                                "-".into()
                            } else {
                                range(&row["proof"])
                            }
                        && previous["context_lines"] == context_ranges,
                    "prior Basic Analysis selection ranges differ",
                )?;
            }
            let mut entries = Vec::new();
            let mut add = |role: &str, value: &Value, suffix: &str| -> Result<()> {
                let raw = text(value, "raw_latex")?;
                if let Some(prior_sha) = previous[role]["exact_bytes_sha256"].as_str() {
                    require(
                        prior_sha == sha256(raw),
                        "historical Basic Analysis span hash mismatch",
                    )?;
                }
                entries.push(index_span(
                    Span {
                        id: format!("{id}:{suffix}"),
                        role,
                        member,
                        span: value,
                        raw,
                    },
                    &basic_archive,
                    &format!("https://github.com/jirilebl/ra/blob/{BASIC_REV}"),
                    "basic_analysis",
                    units,
                )?);
                Ok(())
            };
            add("statement", &row["statement"], "statement")?;
            if !row["proof"].is_null() {
                add("proof", &row["proof"], "proof")?;
            }
            for (i, value) in row["context"]
                .as_array()
                .ok_or("missing Basic Analysis context array")?
                .iter()
                .enumerate()
            {
                add("context", value, &format!("context-{}", i + 1))?;
            }
            basic.push(json!({"id":id,"review_set":kind,"kind":row["kind"],"volume":row["volume"],
                "printed_page":row["statement_printed_page"],"physical_page":row["statement_pdf_page"],
                "section":row["section"],"reason":row["reason"],"spans":entries}));
        }
    }
    Ok(
        json!({"open_logic":{"records":logic_rows,"records_count":logic_rows.len(),"spans_count":logic_spans.len(),
            "license_locator":format!("{LOGIC}!/OpenLogic-{LOGIC_REV}/LICENSE.md"),"revision":LOGIC_REV,"status":"review_only"},
        "basic_analysis":{"records":basic,"records_count":basic.len(),"spans_count":units.len()-basic_start,
            "license_locator":format!("{BASIC}!/ra-{BASIC_REV}/LICENSE.md"),"revision":BASIC_REV,
            "historical_open_dependencies":basic_inventory["closure_status"],"status":"review_only"},
        "math_review_scope":"Exact archive slices and recorded locators only. No fresh proof verification, rendering, macro expansion, equivalence or context closure.",
        "syntax_review_scope":"Brace balancing only with TeX comment and escape handling. A balanced fragment establishes neither valid TeX nor valid mathematics."}),
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn source_ranges_are_one_based_inclusive_and_keep_endings() {
        assert_eq!(line_slice("a\r\nb\nc", 1, 2).unwrap(), "a\r\nb\n");
        assert_eq!(line_slice("a\r\nb\nc", 3, 3).unwrap(), "c");
        for (first, last) in [(0, 2), (2, 1), (1, 4)] {
            assert!(line_slice("a\nb\nc", first, last).is_err());
        }
    }
}
