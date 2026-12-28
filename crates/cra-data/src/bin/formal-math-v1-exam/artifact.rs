use super::Result;
use super::candidates::{self, Candidate, Group};
use serde::Deserialize;
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::fs::{self, File, OpenOptions};
use std::io::{BufRead, BufReader, Read, Write};
use std::path::Path;

const ARTIFACT_ID: &str = "cra-math-v1-exam-candidates-r1";
const SEED_ID: &str = "cra-math-v1-exam-candidate-r1";
const PUBLIC_SET_ID: &str = "corpus-eval-candidates-v1";

pub struct Bundle {
    pub files: BTreeMap<String, Vec<u8>>,
    pub candidates: Vec<Candidate>,
    pub group_rows: Vec<Value>,
    pub exclusion_rows: Vec<Value>,
    pub public_prompt_count: usize,
    pub public_exact_prompt_hits: usize,
    public_prompt_file_sha256: String,
}

impl Bundle {
    pub fn build() -> Result<Self> {
        let (candidates, groups) = candidates::build()?;
        let (public_prompts, public_prompt_file_sha256) = load_public_prompts()?;
        let public_prompt_count = public_prompts.len();
        let prompt_hits = candidates
            .iter()
            .filter(|candidate| public_prompts.contains(candidate.prompt.as_str()))
            .count();
        require(
            prompt_hits == 0,
            format!("exact prompt collision with {PUBLIC_SET_ID}"),
        )?;

        let mut files = BTreeMap::new();
        let mut group_rows = Vec::new();
        let mut exclusion_rows = Vec::new();
        for split in candidates::SPLITS {
            let dir = if split == "research-v1" {
                "research-v1"
            } else {
                "development"
            };
            for (name, mut rows) in [
                ("prompts.jsonl", Vec::new()),
                ("references.jsonl", Vec::new()),
                ("groups.jsonl", Vec::new()),
            ] {
                match name {
                    "prompts.jsonl" => {
                        for candidate in candidates
                            .iter()
                            .filter(|candidate| candidate.split == split)
                        {
                            rows.push(json!({"id":candidate.id,"prompt":candidate.prompt}));
                        }
                    }
                    "references.jsonl" => {
                        for candidate in candidates
                            .iter()
                            .filter(|candidate| candidate.split == split)
                        {
                            rows.push(json!({
                                "id":candidate.id,
                                "answer":candidate.answer,
                                "validator":"canonical_integer_exact_v1"
                            }));
                        }
                    }
                    _ => {
                        for group in groups.iter().filter(|group| group.split == split) {
                            rows.push(group_json(group));
                            group_rows.push(group_json(group));
                        }
                    }
                }
                rows.sort_by_key(|row| row["id"].as_str().map(str::to_owned).unwrap_or_default());
                if name == "groups.jsonl" {
                    rows.sort_by_key(|row| {
                        row["group_id"]
                            .as_str()
                            .map(str::to_owned)
                            .unwrap_or_default()
                    });
                }
                files.insert(format!("{dir}/{name}"), jsonl(&rows)?);
            }
        }

        for candidate in &candidates {
            let hit = public_prompts.contains(candidate.prompt.as_str());
            let row = candidates::exclusion_json(candidate, hit);
            require(
                row.get("prompt").is_none(),
                "exclusion index must not contain prompt text",
            )?;
            exclusion_rows.push(row);
        }
        exclusion_rows.sort_by_key(|row| row["id"].as_str().map(str::to_owned).unwrap_or_default());
        files.insert("exclusion-index.jsonl".into(), jsonl(&exclusion_rows)?);

        let research_files = [
            "research-v1/prompts.jsonl",
            "research-v1/references.jsonl",
            "research-v1/groups.jsonl",
        ];
        let research_rows = research_files
            .iter()
            .map(|name| {
                let bytes = files.get(*name).ok_or("research file missing")?;
                Ok(((*name).to_owned(), file_record(bytes)))
            })
            .collect::<Result<BTreeMap<_, _>>>()?;
        let research_manifest = json!({
            "id":"cra-math-v1-research-freeze-r1",
            "status":"bounded_public_research_candidate_freeze",
            "blind":false,
            "formal_benchmark_ready":false,
            "point_count":candidates.iter().filter(|candidate| candidate.split == "research-v1").count(),
            "matched_group_count":groups.iter().filter(|group| group.split == "research-v1").count(),
            "e_codes":candidates::E_CODES,
            "grouping":"Matched pairs are wholly inside research-v1; no Development counterpart is exposed.",
            "items_are_public":true,
            "references_separate_from_prompts":true,
            "files":research_rows,
            "freeze":"Exact file bytes are pinned by SHA256 and reproduced by this binary; no custody or blind-evaluation claim."
        });
        files.insert(
            "research-v1/manifest.json".into(),
            pretty_json(&research_manifest)?,
        );

        let e_counts = counts_by_e(&candidates, &groups);
        let file_records = files
            .iter()
            .map(|(name, bytes)| (name.clone(), file_record(bytes)))
            .collect::<BTreeMap<_, _>>();
        let root_manifest = json!({
            "id":ARTIFACT_ID,
            "schema_version":1,
            "status":"public_candidate_not_formal",
            "blind":false,
            "formal_benchmark_ready":false,
            "admission":{"train":false,"tokenizer_fit":false,"retrieval":false,"formal_evaluation":false},
            "final_blind_payload":{
                "status":"BLOCKED",
                "created":false,
                "reason":"No independent custodian or isolated access-controlled package is available."
            },
            "scope":"Bounded public Development and Research candidate slices; not an IID claim or final exam.",
            "counts":{
                "development":{"points":16,"matched_groups":8},
                "research-v1":{"points":16,"matched_groups":8},
                "total_points":32,
                "total_matched_groups":16,
                "matched_pair_size":2
            },
            "counts_by_e_code":e_counts,
            "scheme":{
                "task_codes":candidates::E_CODES,
                "candidate_generation":"Enumerate valid 3x3 bipartite layer patterns with five edges, plus a fixed three-edge detour and four off-route distractor vertices; select one matched pair per E code per split.",
                "pairing":"Each within-split pair matches graph order, edge count, longest route depth, shortest distance, shortest-route count, all-route count, distractor count, and exact reference answer. Pair members have distinct canonical graph hashes.",
                "cross_split":"Graph instances and match_group_id values are disjoint across Development and Research. There are no Dev/Research matched counterparts.",
                "graph_metrics":{"order":17,"edge_count":23,"depth":5,"shortest_distance":4,"distractor_count":4},
                "graph_order_definition":"Order is vertex count; edge_count is directed edge count; depth is maximum simple S-to-T route length; distance is minimum S-to-T route length.",
                "iid":{"claim":false,"sampling":"not_performed","shared_templates":"Per-group allowlists are metadata for a future explicitly declared IID slice only. They do not authorize train-family/source overlap or change formal_fit policy."},
                "train_family_labels":"E codes and task_template_id values are candidate task signatures only; no train family is renamed or claimed as IID."
            },
            "tasks":task_definitions(),
            "exclusion":{
                "unit":"match_group_id; keep the two within-split matched items together.",
                "prompt_free_index":"exclusion-index.jsonl contains hashes and canonical graph instances, never natural-language prompt text or references.",
                "allowed_shared_templates_for_iid":"Every row explicitly lists its task_template_id. No IID slice was sampled; this is not permission to share an actual training family or source.",
                "public_reference":{"id":PUBLIC_SET_ID,"prompt_count":public_prompt_count,"source_file_sha256":public_prompt_file_sha256,"exact_prompt_hits":prompt_hits,"use":"Exact prompt collision check only; no source prompts or answers imported."},
                "training_source_overlap":{"status":"not_checked","reason":"No complete frozen training-source bundle or authoritative exclusion index was supplied."},
                "normalization":"normalized_question_sha256 is SHA256 of the full rendered prompt after split_whitespace collapse and one-space joining; query_signature and query_signature_sha256 carry the placeholder query template. Cross-source semantic/template overlap was not checked."
            },
            "validation":{
                "answer_format":"Canonical nonnegative base-10 integer; exact byte-for-byte match, no trimming or aliases.",
                "independent_solvers":["simple-route enumeration","BFS/dynamic-programming count"],
                "matched_group_answer_check":"The two exact solvers agree for every item; each matched pair also has the same reference answer.",
                "references":"Stored in references.jsonl, separate from prompts.jsonl.",
                "model_input":"Only prompts.jsonl. Group metadata, exclusion metadata, and references are not prompt content."
            },
            "freeze":{"research_manifest":"research-v1/manifest.json","research_status":"bounded_public_research_candidate_freeze","blind_payload":"BLOCKED"},
            "generator":{"version":"r1","seed_id":SEED_ID,"sampling":"deterministic selection from enumerated graph parameter configurations; no low-value duplicate padding"},
            "files":file_records
        });
        files.insert("manifest.json".into(), pretty_json(&root_manifest)?);

        Ok(Self {
            files,
            candidates,
            group_rows,
            exclusion_rows,
            public_prompt_count,
            public_exact_prompt_hits: prompt_hits,
            public_prompt_file_sha256,
        })
    }

    pub fn publish(&self, path: &Path) -> Result<()> {
        require(
            !path.exists(),
            "refusing to overwrite an existing artifact directory",
        )?;
        if let Some(parent) = path.parent() {
            fs::create_dir_all(parent)?;
        }
        fs::create_dir(path)?;
        for (relative, bytes) in &self.files {
            let target = path.join(relative);
            if let Some(parent) = target.parent() {
                fs::create_dir_all(parent)?;
            }
            let mut file = OpenOptions::new()
                .write(true)
                .create_new(true)
                .open(target)?;
            file.write_all(bytes)?;
            file.sync_all()?;
        }
        Ok(())
    }

    pub fn verify(&self, path: &Path) -> Result<()> {
        for (relative, expected) in &self.files {
            let actual = fs::read(path.join(relative))?;
            require(actual == *expected, format!("artifact differs: {relative}"))?;
        }
        let actual_files = collect_files(path)?;
        let expected_files = self.files.keys().cloned().collect::<BTreeSet<_>>();
        require(
            actual_files == expected_files,
            "artifact has missing, extra, or nested unexpected entries",
        )?;
        let manifest: Value = serde_json::from_slice(&self.files["manifest.json"])?;
        require(
            manifest["exclusion"]["public_reference"]["source_file_sha256"]
                == self.public_prompt_file_sha256,
            "public comparison source hash mismatch",
        )?;
        Ok(())
    }

    pub fn summary(&self) -> Result<Value> {
        let manifest: Value = serde_json::from_slice(&self.files["manifest.json"])?;
        Ok(json!({
            "status":manifest["status"],
            "blind":manifest["blind"],
            "final_blind_payload":manifest["final_blind_payload"],
            "development":manifest["counts"]["development"],
            "research-v1":manifest["counts"]["research-v1"],
            "total_points":manifest["counts"]["total_points"],
            "total_matched_groups":self.group_rows.len(),
            "exclusion_rows":self.exclusion_rows.len(),
            "public_512_exact_prompt_hits":self.public_exact_prompt_hits,
            "public_512_prompt_count":self.public_prompt_count,
            "files":self.files.len()
        }))
    }
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Prediction {
    id: String,
    answer: String,
}

pub fn score(bundle: &Bundle, cohort: &str, predictions_path: &Path) -> Result<Value> {
    require(
        matches!(cohort, "development" | "research-v1"),
        "cohort must be development or research-v1",
    )?;
    let file = File::open(predictions_path)?;
    score_predictions(bundle, cohort, file)
}

pub fn score_predictions(bundle: &Bundle, cohort: &str, input: impl Read) -> Result<Value> {
    require(
        matches!(cohort, "development" | "research-v1"),
        "cohort must be development or research-v1",
    )?;
    let mut remaining = bundle
        .candidates
        .iter()
        .filter(|candidate| candidate.split == cohort)
        .map(|candidate| (candidate.id.as_str(), candidate))
        .collect::<HashMap<_, _>>();
    let total = remaining.len();
    let mut correct = 0usize;
    let mut by_e = BTreeMap::<String, (usize, usize)>::new();
    for line in BufReader::new(input).lines() {
        let line = line?;
        let prediction: Prediction = serde_json::from_str(&line)?;
        let candidate = remaining
            .remove(prediction.id.as_str())
            .ok_or("prediction has duplicate or unexpected ID")?;
        let entry = by_e.entry(candidate.e_code.to_owned()).or_default();
        entry.1 += 1;
        let exact = prediction.answer == candidate.answer;
        entry.0 += usize::from(exact);
        correct += usize::from(exact);
    }
    require(
        remaining.is_empty(),
        "prediction file is missing one or more IDs",
    )?;
    let per_e = by_e
        .into_iter()
        .map(|(e_code, (hits, count))| (e_code, json!({"exact":{"correct":hits,"total":count}})))
        .collect::<BTreeMap<_, _>>();
    Ok(json!({
        "status":"public_candidate_score",
        "blind":false,
        "cohort":cohort,
        "exact":{"correct":correct,"total":total},
        "by_e_code":per_e,
        "answer_normalization":"none; byte-exact canonical integer comparison"
    }))
}

pub fn digest(bytes: &[u8]) -> String {
    format!("{:x}", Sha256::digest(bytes))
}

fn load_public_prompts() -> Result<(HashSet<String>, String)> {
    #[derive(Deserialize)]
    #[serde(deny_unknown_fields)]
    struct PublicPrompt {
        id: String,
        prompt: String,
    }
    let path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../experiments/evaluations/corpus-eval-candidates-v1/prompts.jsonl");
    let bytes = fs::read(&path)?;
    let mut prompts = HashSet::new();
    let mut ids = HashSet::new();
    for line in BufReader::new(bytes.as_slice()).lines() {
        let row: PublicPrompt = serde_json::from_str(&line?)?;
        require(
            digest(row.prompt.as_bytes()) == row.id,
            "public candidate prompt ID mismatch",
        )?;
        require(ids.insert(row.id), "duplicate public candidate prompt ID")?;
        prompts.insert(row.prompt);
    }
    require(
        prompts.len() == 512,
        "public candidate reference set is not 512 prompts",
    )?;
    Ok((prompts, digest(&bytes)))
}

fn counts_by_e(candidates: &[Candidate], groups: &[Group]) -> Value {
    let mut entries = BTreeMap::new();
    for e_code in candidates::E_CODES {
        let by_split = candidates::SPLITS
            .into_iter()
            .map(|split| {
                let points = candidates
                    .iter()
                    .filter(|candidate| candidate.split == split && candidate.e_code == e_code)
                    .count();
                let matched_groups = groups
                    .iter()
                    .filter(|group| group.split == split && group.e_code == e_code)
                    .count();
                (
                    split,
                    json!({"points":points,"matched_groups":matched_groups}),
                )
            })
            .collect::<BTreeMap<_, _>>();
        entries.insert(e_code, json!(by_split));
    }
    json!(entries)
}

fn task_definitions() -> Value {
    json!({
        "E01":{"task_template_id":"cra-math-v1/exact-dag/minimum-distance-v1","question":"Minimum directed-edge distance from S to T."},
        "E02":{"task_template_id":"cra-math-v1/exact-dag/shortest-route-count-v1","question":"Count shortest S-to-T routes."},
        "E03":{"task_template_id":"cra-math-v1/exact-dag/all-simple-route-count-v1","question":"Count all simple S-to-T routes, including longer routes."},
        "E04":{"task_template_id":"cra-math-v1/exact-dag/shortest-routes-through-vertex-v1","question":"Count shortest routes through D."},
        "E05":{"task_template_id":"cra-math-v1/exact-dag/shortest-routes-through-edge-v1","question":"Count shortest routes through A -> D."},
        "E06":{"task_template_id":"cra-math-v1/exact-dag/edge-deletion-shortest-route-count-v1","question":"Delete the first canonical A/B/C-to-D/E/F edge and count remaining shortest routes."},
        "E07":{"task_template_id":"cra-math-v1/exact-dag/vertex-avoidance-shortest-route-count-v1","question":"Forbid D and count remaining shortest routes."},
        "E08":{"task_template_id":"cra-math-v1/exact-dag/distractor-on-route-count-v1","question":"Count the listed distractor vertices that lie on a simple S-to-T route."}
    })
}

fn group_json(group: &Group) -> Value {
    candidates::group_json(group)
}

fn jsonl(rows: &[Value]) -> Result<Vec<u8>> {
    let mut bytes = Vec::new();
    for row in rows {
        serde_json::to_writer(&mut bytes, row)?;
        bytes.push(b'\n');
    }
    Ok(bytes)
}

fn pretty_json(value: &Value) -> Result<Vec<u8>> {
    let mut bytes = serde_json::to_vec_pretty(value)?;
    bytes.push(b'\n');
    Ok(bytes)
}

fn file_record(bytes: &[u8]) -> Value {
    json!({"sha256":digest(bytes),"bytes":bytes.len()})
}

fn collect_files(root: &Path) -> Result<BTreeSet<String>> {
    fn walk(root: &Path, path: &Path, files: &mut BTreeSet<String>) -> Result<()> {
        for entry in fs::read_dir(path)? {
            let entry = entry?;
            let file_type = entry.file_type()?;
            let child = entry.path();
            require(!file_type.is_symlink(), "artifact contains a symlink")?;
            if file_type.is_dir() {
                walk(root, &child, files)?;
            } else if file_type.is_file() {
                let relative = child
                    .strip_prefix(root)?
                    .to_string_lossy()
                    .replace('\\', "/");
                files.insert(relative);
            } else {
                return Err("artifact contains an unsupported filesystem entry".into());
            }
        }
        Ok(())
    }
    let mut files = BTreeSet::new();
    walk(root, root, &mut files)?;
    Ok(files)
}

fn require(ok: bool, message: impl Into<String>) -> Result<()> {
    if !ok {
        let message: String = message.into();
        return Err(message.into());
    }
    Ok(())
}
