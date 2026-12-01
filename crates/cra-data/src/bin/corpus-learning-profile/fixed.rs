use crate::catalog::Spec;
use crate::stats::{BaselineModel, Baselines, mask, normalize, numbers};
use crate::{Result, digest_hex, require};
use serde_json::{Value, json};
use std::collections::{BTreeMap, HashMap, HashSet};
use std::path::Path;

const REGISTRY: &str = "experiments/manifests/test_data_manifest.json";
const REGISTRY_SHA: &str = "66e08c096147d2abe9c6315be8c5ccf5b2501ba712d821cc03d1ab9c08bb45d1";

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
enum Invariant {
    Affine(i64, i64, i64),        // same a, b and RHS, not just a common solution
    PositiveSumProduct(i64, i64), // same sum and product for a pair of distinct positive integers
}

struct Probe {
    family: String,
    prompt: String,
    answer: String,
}

#[derive(Default)]
struct Hits {
    exact: u8,
    normalized: u8,
    shape: u8,
    invariant: u8,
}

#[derive(Default)]
pub struct Fixed {
    files: BTreeMap<String, Value>,
    probes: Vec<Probe>,
    hits: Vec<Hits>,
    exact: HashMap<String, Vec<usize>>,
    normalized: HashMap<String, Vec<usize>>,
    shape: HashMap<String, Vec<usize>>,
    invariant: HashMap<Invariant, Vec<usize>>,
    relations: Value,
}

fn lines(bytes: &[u8]) -> Result<Vec<Value>> {
    require(bytes.ends_with(b"\n"), "fixed JSONL must end with newline")?;
    bytes[..bytes.len() - 1]
        .split(|&byte| byte == b'\n')
        .map(|line| Ok(serde_json::from_slice(line)?))
        .collect()
}

fn field<'a>(row: &'a Value, name: &str) -> Result<&'a str> {
    row.get(name)
        .and_then(Value::as_str)
        .ok_or_else(|| format!("fixed row field {name} missing").into())
}

impl Fixed {
    pub fn load(root: &Path) -> Result<Self> {
        let registry = std::fs::read(root.join(REGISTRY))?;
        require(
            digest_hex(&registry) == REGISTRY_SHA,
            "fixed registry pin mismatch",
        )?;
        let registry: Value = serde_json::from_slice(&registry)?;
        let mut this = Self::default();
        for asset in ["synthetic-smoke-v1", "relation-revision-smoke-v1"] {
            let records = registry["assets"]
                .as_array()
                .and_then(|rows| rows.iter().find(|r| r["id"] == asset))
                .and_then(|row| row["files"].as_array())
                .ok_or("fixed asset missing from pinned registry")?;
            let mut files = BTreeMap::new();
            for record in records {
                let path = field(record, "path")?;
                let dir = format!("experiments/evaluations/{asset}");
                let filename = path
                    .strip_prefix(&format!("{dir}/"))
                    .filter(|p| !p.contains('/'))
                    .ok_or("unexpected fixed file path")?;
                let bytes = std::fs::read(root.join(path))?;
                require(
                    record["bytes"] == bytes.len()
                        && field(record, "sha256")? == digest_hex(&bytes),
                    format!("fixed file pin mismatch: {path}"),
                )?;
                this.files.insert(
                    path.into(),
                    json!({"bytes": bytes.len(), "sha256": record["sha256"]}),
                );
                require(
                    files.insert(filename, bytes).is_none(),
                    "duplicate fixed file",
                )?;
            }
            let manifest: Value = serde_json::from_slice(
                files.get("manifest.json").ok_or("fixed manifest missing")?,
            )?;
            for (name, bytes) in &files {
                if *name != "manifest.json" {
                    require(
                        manifest["sha256"][name] == digest_hex(bytes),
                        format!("fixed manifest disagreement: {name}"),
                    )?;
                }
            }
            let get = |name: &str| {
                files
                    .get(name)
                    .map(Vec::as_slice)
                    .ok_or_else(|| format!("missing fixed file {name}"))
            };
            if asset == "synthetic-smoke-v1" {
                let index = lines(get("index.jsonl")?)?;
                let mut covered = HashSet::new();
                let mut by_id = HashMap::new();
                for row in &index {
                    require(
                        by_id.insert(field(row, "id")?, row).is_none(),
                        "duplicate fixed synthetic index ID",
                    )?;
                }
                let train = lines(get("train.text.jsonl")?)?;
                let train_index = index
                    .iter()
                    .filter(|r| r["split"] == "train")
                    .collect::<Vec<_>>();
                require(
                    train.len() == train_index.len() && manifest["counts"]["train"] == train.len(),
                    "fixed synthetic train count mismatch",
                )?;
                for (payload, row) in train.iter().zip(train_index) {
                    let (prompt, answer) = field(payload, "text")?
                        .split_once("\nAnswer: ")
                        .ok_or("fixed synthetic train missing answer")?;
                    covered.insert(field(row, "id")?);
                    this.add_synthetic("train", field(row, "family")?, prompt, answer)?;
                }
                for split in ["validation", "test"] {
                    let prompts = lines(get(&format!("{split}.problems.jsonl"))?)?;
                    let answers = lines(get(&format!("{split}.answers.jsonl"))?)?;
                    require(
                        prompts.len() == answers.len()
                            && manifest["counts"][split] == prompts.len(),
                        "fixed synthetic eval count mismatch",
                    )?;
                    for (p, a) in prompts.iter().zip(answers.iter()) {
                        let id = field(p, "id")?;
                        let row = by_id
                            .get(id)
                            .ok_or("fixed synthetic prompt missing index ID")?;
                        require(
                            field(a, "id")? == id
                                && row["split"] == split
                                && covered.insert(field(row, "id")?),
                            "fixed synthetic split or join mismatch",
                        )?;
                        this.add_synthetic(
                            split,
                            field(row, "family")?,
                            field(p, "prompt")?,
                            field(a, "answer")?,
                        )?;
                    }
                }
                require(
                    covered.len() == index.len(),
                    "fixed synthetic index not fully covered",
                )?;
            } else {
                let prompts = lines(get("prompts.jsonl")?)?;
                let answers = lines(get("answers.jsonl")?)?;
                let cohorts = lines(get("cohorts.jsonl")?)?;
                require(
                    prompts.len() == cohorts.len() && prompts.len() == answers.len(),
                    "fixed relation lengths differ",
                )?;
                let mut groups = BTreeMap::<&str, BTreeMap<&str, (&str, &str)>>::new();
                let mut seen_ids = HashSet::new();
                let mut necessity = 0;
                let mut single_counts = BTreeMap::<String, usize>::new();
                for ((p, a), c) in prompts.iter().zip(answers.iter()).zip(cohorts.iter()) {
                    let id = field(p, "id")?;
                    require(
                        field(a, "id")? == id && field(c, "id")? == id && seen_ids.insert(id),
                        "fixed relation join mismatch",
                    )?;
                    let role = field(c, "role")?;
                    let single = c["certificate"]["single_clue_counts"]
                        .as_array()
                        .ok_or("missing single-clue certificate")?;
                    let key = format!(
                        "{}/{}",
                        single.first().ok_or("missing first clue count")?,
                        single.get(1).ok_or("missing second clue count")?
                    );
                    *single_counts.entry(key).or_default() += 1;
                    necessity += usize::from(
                        c["certificate"]["joint_count"] == 1
                            && single.len() == 2
                            && single.iter().all(|x| x.as_u64().is_some_and(|n| n > 1)),
                    );
                    let prompt = field(p, "prompt")?;
                    let answer = field(a, "answer")?;
                    let proposal = if role == "joint" {
                        ""
                    } else {
                        prompt
                            .split_once("the proposed values are ")
                            .and_then(|(_, s)| s.split_once(". The previous report"))
                            .ok_or("missing proposal span")?
                            .0
                    };
                    require(
                        groups
                            .entry(field(c, "group")?)
                            .or_default()
                            .insert(role, (proposal, answer))
                            .is_none(),
                        "duplicate fixed relation role",
                    )?;
                    this.add(
                        format!("relation-revision-smoke-v1/{role}"),
                        prompt,
                        answer,
                        None,
                    );
                }
                require(
                    manifest["groups"] == groups.len(),
                    "fixed relation group count mismatch",
                )?;
                let mut same_stale_proposal = 0;
                let mut changed_label_pair = 0;
                let mut mode_yes_and_copy = 0;
                for roles in groups.values() {
                    let (_, joint) = roles.get("joint").ok_or("missing joint role")?;
                    let (keep_proposal, keep) = roles.get("keep").ok_or("missing keep role")?;
                    let (revise_proposal, revise) =
                        roles.get("revise").ok_or("missing revise role")?;
                    require(roles.len() == 3, "unexpected fixed relation role")?;
                    same_stale_proposal += usize::from(keep_proposal == revise_proposal);
                    if let (Some((kl, ka)), Some((rl, ra))) =
                        (keep.split_once(", "), revise.split_once(", "))
                    {
                        changed_label_pair += usize::from(kl != rl && ka != ra && ka == *joint);
                        for (proposal, decision, answer) in
                            [(keep_proposal, kl, ka), (revise_proposal, rl, ra)]
                        {
                            mode_yes_and_copy += usize::from(
                                decision == "yes"
                                    && numbers(proposal).collect::<Vec<_>>().join(", ") == answer,
                            );
                        }
                    }
                }
                this.relations = json!({"groups": groups.len(), "rows": prompts.len(), "manifest_rows_by_role": manifest["splits"]["public_eval_smoke"],
                    "recorded_certificates_joint_unique_and_each_single_clue_nonunique": necessity, "recorded_single_clue_candidate_counts": single_counts,
                    "keep_revise_groups_with_same_stale_proposal": same_stale_proposal,
                    "keep_revise_groups_with_changed_decision_and_answer_pair_and_keep_matches_joint": changed_label_pair,
                    "always_yes_copy_stale_proposal_exact_correct": mode_yes_and_copy, "always_yes_copy_stale_proposal_eligible": 2*groups.len(),
                    "scope": "Read pinned certificates and labels; did not enumerate candidates or solve these prompts."});
            }
        }
        Ok(this)
    }

    fn add_synthetic(
        &mut self,
        split: &str,
        family: &str,
        prompt: &str,
        answer: &str,
    ) -> Result<()> {
        let nums = || {
            numbers(prompt)
                .map(str::parse::<i64>)
                .collect::<std::result::Result<Vec<_>, _>>()
        };
        let invariant = match family {
            "single-affine-equation" => match nums()?.as_slice() {
                &[a, b, c] => Some(Invariant::Affine(a, b, c)),
                _ => return Err("unrecognized fixed affine prompt".into()),
            },
            "positive-ordered-pair-from-sum-and-product" => match nums()?.as_slice() {
                &[s, p] => Some(Invariant::PositiveSumProduct(s, p)),
                _ => return Err("unrecognized fixed sum-product prompt".into()),
            },
            _ => None,
        };
        self.add(
            format!("synthetic-smoke-v1/{split}/{family}"),
            prompt,
            answer,
            invariant,
        );
        Ok(())
    }

    fn add(&mut self, family: String, prompt: &str, answer: &str, invariant: Option<Invariant>) {
        let i = self.probes.len();
        let normalized = normalize(prompt);
        self.exact.entry(prompt.into()).or_default().push(i);
        self.shape.entry(mask(&normalized)).or_default().push(i);
        self.normalized.entry(normalized).or_default().push(i);
        if let Some(key) = invariant {
            self.invariant.entry(key).or_default().push(i);
        }
        self.probes.push(Probe {
            family,
            prompt: prompt.into(),
            answer: answer.into(),
        });
        self.hits.push(Hits::default());
    }

    pub fn observe(
        &mut self,
        source: usize,
        spec: &Spec,
        args: &[i64],
        prompt: &str,
        normalized: &str,
        shape: &str,
    ) {
        let flag = 1 << source;
        let invariant = match (spec.family, args) {
            ("linear-equation" | "repair-linear-proposal", [a, b, x, ..]) => {
                Some(Invariant::Affine(*a, *b, a * x + b))
            }
            ("quadratic-integer-roots", [_, r1, r2]) if *r1 > 0 && *r2 > *r1 => {
                Some(Invariant::PositiveSumProduct(r1 + r2, r1 * r2))
            }
            _ => None,
        };
        for (ids, update) in [
            (
                self.exact.get(prompt),
                (|h: &mut Hits, bit| h.exact |= bit) as fn(&mut Hits, u8),
            ),
            (self.normalized.get(normalized), |h, b| h.normalized |= b),
            (self.shape.get(shape), |h, b| h.shape |= b),
            (
                invariant.and_then(|key| self.invariant.get(&key)),
                |h, b| h.invariant |= b,
            ),
        ] {
            for &i in ids.into_iter().flatten() {
                update(&mut self.hits[i], flag);
            }
        }
    }

    pub fn json(&self, model: &BaselineModel) -> Value {
        let sources = [
            ("base_train", 1),
            ("reserve_train", 2),
            ("pooled_train", 3),
            ("base_validation", 4),
        ];
        let mut groups = BTreeMap::<&str, Vec<(&Probe, &Hits)>>::new();
        for (probe, hits) in self.probes.iter().zip(&self.hits) {
            groups.entry(&probe.family).or_default().push((probe, hits));
        }
        let groups: BTreeMap<_,_> = groups.into_iter().map(|(family, rows)| {
            let source_hits: BTreeMap<_,_> = sources.into_iter().map(|(name, bits)| (name, json!({
                "exact_prompt_fixed_rows_hit": rows.iter().filter(|(_,h)| h.exact & bits != 0).count(),
                "normalized_prompt_fixed_rows_hit": rows.iter().filter(|(_,h)| h.normalized & bits != 0).count(),
                "masked_prompt_fixed_rows_hit": rows.iter().filter(|(_,h)| h.shape & bits != 0).count(),
                "reviewed_parameter_invariant_fixed_rows_hit": rows.iter().filter(|(_,h)| h.invariant & bits != 0).count()
            }))).collect();
            let mut baselines = Baselines::default();
            for (p, _) in &rows { baselines.add(model, family, &mask(&normalize(&p.prompt)), &p.prompt, &p.answer); }
            (family, json!({"rows": rows.len(), "corpus_overlap": source_hits, "shortcut_baselines": baselines.json()}))
        }).collect();
        json!({"registry": REGISTRY, "registry_sha256": REGISTRY_SHA, "files_verified": self.files,
            "rows_profiled": self.probes.len(), "groups": groups, "relation_counterfactuals": self.relations,
            "meaning": "Probe-side row coverage. Invariants are tested only for synthetic single-affine (identical a,b,RHS from indexed parameters; repaired equation counts as shared stem) and positive ordered pair (identical sum/product of two indexed distinct positive roots; v2 requests roots, fixture requests ordered pair). Other groups have no invariant coverage, not a certified absence of semantic overlap. Relation revision shares modular/check motifs but not the reviewed one-congruence or affine-repair task. Synthetic square-sign repair shares a verify/correct motif but not affine repair. Fixed smoke includes synthetic train plus its validation/test and all relation roles; none is blind. Tensor fixed fixtures are not math prompts. Formal blind/exam leakage remains BLOCKED: no pinned bank."})
    }
}
