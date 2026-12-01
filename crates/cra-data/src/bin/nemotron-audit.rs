#![forbid(unsafe_code)]

use std::collections::{BTreeMap, BTreeSet};
use std::error::Error;
use std::fs;
use std::io;
use std::path::Path;

use serde::Deserialize;
use sha2::{Digest, Sha256};

const REVISION: &str = "ff4439c1073c87e006ab7ee5f1e5e28c4790dab3";
const SHARDS: [(&str, &str, bool); 2] = [
    (
        "stackexchange-cc-by-sa.jsonl",
        "9dc5d12665decacb1b3aa4e1d126ee5f1721bfa9adae3acad6f8a5941e242304",
        true,
    ),
    (
        "missing-source-url.jsonl",
        "77e881c868451782e07022225705f87b5a9d695d48b8e7b31453a7f67f6c87fa",
        false,
    ),
];

#[derive(Deserialize)]
struct Raw<'a> {
    uuid: &'a str,
    data_source: &'a str,
    url: &'a str,
    license: &'a str,
    tool_usage: &'a str,
    changed_answer_to_majority: bool,
    provenance_status: &'a str,
    review_status: &'a str,
    problem: String,
    expected_answer: String,
    reasoning: String,
    response: String,
}

struct Row {
    id: String,
    post: Option<String>,
    exact_key: String,
    space_key: String,
    answer_key: String,
}

fn invalid(message: impl Into<String>) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, message.into())
}

fn digest(text: &[u8]) -> String {
    format!("{:x}", Sha256::digest(text))
}

fn post_id(url: &str) -> Option<String> {
    let (host, resource) = url.strip_prefix("https://")?.split_once('/')?;
    if !matches!(host, "math.stackexchange.com" | "mathoverflow.net") {
        return None;
    }
    let id = resource
        .strip_prefix("questions/")?
        .split(['/', '?', '#'])
        .next()?;
    if id.is_empty() || !id.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    let id: u64 = id.parse().ok()?;
    (id > 0).then(|| format!("{host}/{id}"))
}

fn read_shard(
    root: &Path,
    name: &str,
    expected: &str,
    linked: bool,
) -> Result<Vec<Row>, Box<dyn Error>> {
    let bytes = fs::read(root.join(name))?;
    if digest(&bytes) != expected {
        return Err(invalid(format!("source hash mismatch: {name}")).into());
    }
    let mut rows = Vec::new();
    for line in std::str::from_utf8(&bytes)?.lines() {
        let raw: Raw<'_> = serde_json::from_str(line)?;
        let post = post_id(raw.url);
        let good_origin = if linked {
            raw.data_source == "StackExchange-Math"
                && raw.license == "cc-by-sa-4.0"
                && raw.provenance_status == "source_url_available"
                && post.is_some()
        } else {
            raw.data_source == "AoPS"
                && raw.url == "N/A"
                && raw.provenance_status == "quarantined_missing_source_url"
        };
        if !good_origin
            || raw.review_status != "candidate_unverified"
            || raw.changed_answer_to_majority
            || raw.tool_usage != "without Python TIR"
            || raw.uuid.is_empty()
            || [
                &raw.problem,
                &raw.expected_answer,
                &raw.reasoning,
                &raw.response,
            ]
            .iter()
            .any(|s| s.trim().is_empty())
        {
            return Err(invalid(format!(
                "candidate metadata mismatch: {name}/{}",
                rows.len() + 1
            ))
            .into());
        }
        // Formatting collisions are only grouping hints, never automatic
        // equivalence or deletion. Preserve case, punctuation and operators.
        let folded = raw.problem.split_whitespace().collect::<Vec<_>>().join(" ");
        rows.push(Row {
            id: raw.uuid.into(),
            post,
            exact_key: digest(raw.problem.as_bytes()),
            space_key: digest(folded.as_bytes()),
            answer_key: digest(raw.expected_answer.trim().as_bytes()),
        });
    }
    Ok(rows)
}

fn representative(parents: &mut [usize], mut node: usize) -> usize {
    while node != parents[node] {
        parents[node] = parents[parents[node]];
        node = parents[node];
    }
    node
}

fn connect(parents: &mut [usize], left: usize, right: usize) {
    let left = representative(parents, left);
    let right = representative(parents, right);
    parents[left.max(right)] = left.min(right);
}

fn index<'a>(keys: impl Iterator<Item = (usize, &'a str)>) -> BTreeMap<&'a str, Vec<usize>> {
    let mut index = BTreeMap::<_, Vec<_>>::new();
    for (i, key) in keys {
        index.entry(key).or_default().push(i);
    }
    index
}

fn groups(rows: &[Row]) -> serde_json::Value {
    let posts = index(
        rows.iter()
            .enumerate()
            .filter_map(|(i, row)| row.post.as_deref().map(|id| (i, id))),
    );
    let exact = index(
        rows.iter()
            .enumerate()
            .map(|(i, row)| (i, row.exact_key.as_str())),
    );
    let spaces = index(
        rows.iter()
            .enumerate()
            .map(|(i, row)| (i, row.space_key.as_str())),
    );
    let mut parents = (0..rows.len()).collect::<Vec<_>>();
    for group in posts.values().chain(spaces.values()) {
        for &other in &group[1..] {
            connect(&mut parents, group[0], other);
        }
    }
    let mut components = BTreeMap::<_, Vec<_>>::new();
    for (i, row) in rows.iter().enumerate() {
        components
            .entry(representative(&mut parents, i))
            .or_default()
            .push(row);
    }
    let count_collisions =
        |map: &BTreeMap<&str, Vec<usize>>| map.values().filter(|rows| rows.len() > 1).count();
    let mut collisions = Vec::new();
    let mut disagreements = 0;
    let mut mixed = 0;
    for group in components.values().filter(|g| g.len() > 1) {
        let unique = |map: fn(&Row) -> &str| {
            group
                .iter()
                .map(|row| map(row).to_owned())
                .collect::<BTreeSet<_>>()
        };
        let answer_forms = unique(|row| &row.answer_key);
        let sources = group
            .iter()
            .filter_map(|row| row.post.as_deref())
            .collect::<BTreeSet<_>>();
        let missing = group.iter().filter(|row| row.post.is_none()).count();
        disagreements += usize::from(answer_forms.len() > 1);
        mixed += usize::from(missing > 0 && !sources.is_empty());
        collisions.push(serde_json::json!({
            "candidate_ids": unique(|row| &row.id), "publisher_post_ids": sources, "missing_source_rows": missing,
            "exact_prompt_forms": unique(|row| &row.exact_key).len(), "whitespace_folded_forms": unique(|row| &row.space_key).len(),
            "expected_answer_string_forms": answer_forms.len(),
        }));
    }
    serde_json::json!({
        "candidate_rows": rows.len(), "distinct_publisher_posts": posts.len(),
        "post_collision_keys": count_collisions(&posts), "exact_prompt_collision_keys": count_collisions(&exact),
        "whitespace_folded_collision_keys": count_collisions(&spaces), "components_including_singletons": components.len(),
        "collision_components": collisions.len(), "collision_components_with_expected_answer_string_variants": disagreements,
        "collision_components_spanning_linked_and_quarantined": mixed, "collision_groups": collisions,
    })
}

fn main() -> Result<(), Box<dyn Error>> {
    let mut args = std::env::args_os().skip(1);
    let dir = args
        .next()
        .ok_or("usage: nemotron-audit <nemotron-candidate-dir>")?;
    if args.next().is_some() {
        return Err(invalid("expected one candidate directory").into());
    }
    let dir = Path::new(&dir);
    let mut rows = Vec::new();
    for (name, hash, linked) in SHARDS {
        rows.extend(read_shard(dir, name, hash, linked)?);
    }
    if rows
        .iter()
        .map(|row| &row.id)
        .collect::<BTreeSet<_>>()
        .len()
        != rows.len()
    {
        return Err(invalid("UUID collision between pinned shards").into());
    }
    let mut report = groups(&rows);
    report["status"] = "sample_candidate_audit_only".into();
    report["pinned_dataset_revision"] = REVISION.into();
    report["shards_sha256"] =
        serde_json::to_value(BTreeMap::from(SHARDS.map(|(name, hash, _)| (name, hash))))?;
    report["training_admitted"] = 0.into();
    report["retrieval_admitted"] = 0.into();
    report["missing_source_rows"] = rows.iter().filter(|row| row.post.is_none()).count().into();
    report["limitations"] = serde_json::json!([
        "bounded dataset sample only",
        "publisher post ID does not pin source revision or rights",
        "whitespace folding is only a grouping hint",
        "answer strings are not checked for mathematical equivalence or truth",
        "no semantic or held-out contamination clearance"
    ]);
    println!("{}", serde_json::to_string_pretty(&report)?);
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn post_identity_ignores_slug_but_keeps_the_publisher() {
        assert_eq!(
            post_id("https://mathoverflow.net/questions/9/slug#42").as_deref(),
            Some("mathoverflow.net/9")
        );
        assert_eq!(
            post_id("https://math.stackexchange.com/questions/9?foo=1").as_deref(),
            Some("math.stackexchange.com/9")
        );
        assert!(post_id("https://mathoverflow.net.other.test/questions/9").is_none());
        assert!(post_id("https://mathoverflow.net/questions/0").is_none());
    }

    #[test]
    fn a_shared_post_and_a_cross_shard_prompt_form_one_component() {
        let row = |id: &str, post: Option<&str>, key: &str, answer: &str| Row {
            id: id.into(),
            post: post.map(str::to_owned),
            exact_key: key.into(),
            space_key: key.into(),
            answer_key: answer.into(),
        };
        let report = groups(&[
            row("a", Some("mathoverflow.net/9"), "words", "1"),
            row("b", Some("mathoverflow.net/9"), "other", "1"),
            row("c", None, "other", "2"),
            row("d", None, "unrelated", "3"),
        ]);
        assert_eq!(report["components_including_singletons"], 2);
        assert_eq!(
            report["collision_components_spanning_linked_and_quarantined"],
            1
        );
        assert_eq!(
            report["collision_components_with_expected_answer_string_variants"],
            1
        );
        assert_eq!(
            report["collision_groups"][0]["candidate_ids"],
            serde_json::json!(["a", "b", "c"])
        );
    }
}
