//! Descriptive v2 corpus learning profile. Reads labels and worked text; never calls an answer oracle.
#[path = "corpus-learning-profile/catalog.rs"]
mod catalog;
#[path = "corpus-learning-profile/fixed.rs"]
mod fixed;
#[path = "corpus-learning-profile/identify.rs"]
mod identify;
#[path = "corpus-learning-profile/input.rs"]
mod input;
#[path = "programmatic-corpus/quality_keys.rs"]
mod quality_keys;
#[path = "corpus-learning-profile/stats.rs"]
mod stats;

use catalog::{SPECS, Spec};
use fixed::Fixed;
use identify::Identifiability;
use input::{BUNDLES, BundleSpec, Manifest, Payload, Row, Stream};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use stats::{BaselineFit, BaselineModel, Baselines, CaseStats, Counts, mask, normalize};
use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::fs::OpenOptions;
use std::io::Write;
use std::path::Path;

pub type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;
const OUTPUT: &str = "experiments/verification/corpus-learning-profile-v1.json";
const SPLITS: [&str; 3] = ["base_train", "reserve_train", "base_validation"];

fn require(condition: bool, message: impl Into<String>) -> Result<()> {
    if !condition {
        return Err(message.into().into());
    }
    Ok(())
}

fn digest(s: &[u8]) -> [u8; 32] {
    Sha256::digest(s).into()
}
fn digest_hex(s: &[u8]) -> String {
    format!("{:x}", Sha256::digest(s))
}

pub struct Sections<'a> {
    pub prompt: &'a str,
    pub solution: &'a str,
    pub steps: Vec<&'a str>,
    pub answer: &'a str,
    pub whitespace_terms: usize,
}

impl<'a> Sections<'a> {
    fn parse(text: &'a str) -> Result<Self> {
        let (prompt, rest) = text
            .strip_prefix("Problem: ")
            .and_then(|s| s.split_once("\nSolution:\n"))
            .ok_or("missing problem/solution boundary")?;
        let (solution, answer) = rest
            .split_once("\nAnswer: ")
            .ok_or("missing answer boundary")?;
        let steps: Vec<_> = solution.lines().collect();
        require(
            !prompt.trim().is_empty()
                && !answer.is_empty()
                && answer.trim() == answer
                && !answer.contains('\n')
                // The JSONL reader already bounds row size; a valid Euclidean trace can exceed 15 lines.
                && steps.len() >= 2
                && steps.iter().enumerate().all(|(i, s)| {
                    s.strip_prefix(&format!("{}. ", i + 1))
                        .is_some_and(|line| !line.trim().is_empty())
                }),
            "bad answer or numbered section",
        )?;
        Ok(Self {
            prompt,
            solution,
            steps,
            answer,
            whitespace_terms: text.split_whitespace().count(),
        })
    }
}

#[derive(Default)]
struct Identities {
    masks: HashMap<[u8; 32], u8>,
    duplicate_rows: [usize; 3],
}

impl Identities {
    fn add(&mut self, id: [u8; 32], split: usize) {
        let flag = 1 << split;
        let prior = self.masks.entry(id).or_default();
        self.duplicate_rows[split] += usize::from(*prior & flag != 0);
        *prior |= flag;
    }

    fn json(&self) -> Value {
        let mut presence = [0usize; 8];
        for &flags in self.masks.values() {
            presence[flags as usize] += 1;
        }
        let distinct = |flags: u8| {
            presence
                .iter()
                .enumerate()
                .filter(|(mask, _)| *mask & usize::from(flags) == usize::from(flags))
                .map(|(_, &n)| n)
                .sum::<usize>()
        };
        json!({"distinct_pooled_train": distinct(1) + distinct(2) - distinct(3),
            "distinct_by_split": SPLITS.iter().enumerate().map(|(i,name)| (*name,distinct(1<<i))).collect::<BTreeMap<_,_>>(),
            "within_split_repeat_rows_beyond_first": SPLITS.into_iter().zip(self.duplicate_rows).collect::<BTreeMap<_,_>>(),
            "base_train_intersect_reserve_train": distinct(3), "base_train_intersect_base_validation": distinct(5),
            "reserve_train_intersect_base_validation": distinct(6), "pooled_train_intersect_base_validation": distinct(5) + distinct(6) - distinct(7)})
    }
}

#[derive(Default)]
struct SplitProfile {
    all: CaseStats,
    family: BTreeMap<&'static str, CaseStats>,
    observed_levels: Counts,
    counts: Counts,
    domains: Counts,
    tags: Counts,
    tag_combinations: Counts,
    stems: Counts,
    primitives: Counts,
    signatures: Counts,
    prompt_surfaces: Counts,
    worked_surfaces: Counts,
    bytes: usize,
    rows: usize,
    shortcut: Baselines,
}

fn inc(counts: &mut Counts, key: &str) {
    if let Some(n) = counts.get_mut(key) {
        *n += 1;
    } else {
        counts.insert(key.into(), 1);
    }
}

struct Observation<'a> {
    row: Row<'a>,
    spec: &'static Spec,
    args: Vec<i64>,
    text: Sections<'a>,
    shape: String,
    worked_shape: String,
    structure: catalog::Structure,
}

impl SplitProfile {
    fn observe(&mut self, o: &Observation<'_>) {
        let (r, s) = (&o.row, o.spec);
        self.rows += 1;
        self.bytes += r.bytes;
        inc(&mut self.counts, s.family);
        inc(&mut self.observed_levels, &r.level.to_string());
        for domain in s.domains {
            inc(&mut self.domains, domain);
        }
        for tag in &r.tags {
            inc(&mut self.tags, tag);
        }
        let mut tags = r.tags.clone();
        tags.sort_unstable();
        inc(&mut self.tag_combinations, &tags.join(" + "));
        inc(&mut self.stems, s.stem);
        for p in s.primitives {
            inc(&mut self.primitives, p);
        }
        inc(&mut self.signatures, &o.structure.signature);
        inc(&mut self.prompt_surfaces, &o.shape);
        inc(&mut self.worked_surfaces, &o.worked_shape);
        let update = |stats: &mut CaseStats| {
            stats.observe(
                &o.text,
                r.bytes,
                r.level,
                &o.structure,
                &o.shape,
                &o.worked_shape,
            )
        };
        update(&mut self.all);
        let family = self.family.entry(s.family).or_default();
        update(family);
        family.parameters(s, &o.args, o.text.answer, r.level);
    }

    fn json(&self, shortcuts_measured: bool) -> Value {
        json!({"template_families": self.counts, "distinct_template_families": self.counts.len(), "domain_row_counts_multilabel": self.domains,
            "knowledge_tag_row_counts_multilabel": self.tags, "knowledge_tag_combinations": self.tag_combinations,
            "reviewed_stem_skeleton_counts": self.stems, "distinct_reviewed_stem_skeletons": self.stems.len(),
            "primitive_row_counts_multilabel": self.primitives, "distinct_reviewed_task_signatures": self.signatures.len(),
            "model_text_utf8_bytes": self.bytes, "profile": self.all.json(None),
            "per_template": SPECS.iter().filter_map(|s| self.family.get(s.family).map(|f| (s.family,f.json(Some(s))))).collect::<BTreeMap<_,_>>(),
            "shortcuts": shortcuts_measured.then(|| self.shortcut.json())})
    }
}

struct Run {
    splits: [SplitProfile; 3],
    pooled: SplitProfile,
    exact_text: Identities,
    exact_prompt: Identities,
    normalized_prompt: Identities,
    stems: Identities,
    fit: BaselineFit,
    fixed: Fixed,
    identify: Identifiability,
}

impl Run {
    fn new(fixed: Fixed) -> Self {
        Self {
            splits: Default::default(),
            pooled: Default::default(),
            exact_text: Default::default(),
            exact_prompt: Default::default(),
            normalized_prompt: Default::default(),
            stems: Default::default(),
            fit: Default::default(),
            fixed,
            identify: Default::default(),
        }
    }

    fn bundle(&mut self, root: &Path, pins: &BundleSpec) -> Result<Value> {
        let bundle = root.join("experiments/corpora").join(pins.name);
        let manifest = Manifest::load(&bundle, pins)?;
        let mut index = Stream::open(&bundle, "index.jsonl")?;
        let mut train = Stream::open(&bundle, "train.text.jsonl")?;
        let mut valid = Stream::open(&bundle, "validation.text.jsonl")?;
        let mut levels = Counts::new();
        let main_index = usize::from(pins.reserve);
        require(
            manifest.families.len() == SPECS.len(),
            "source catalogue size mismatch",
        )?;
        let mut observed_validation = BTreeSet::new();
        let mut idx_line = String::new();
        let mut payload = String::new();
        let mut seen = BTreeSet::new();
        let mut model = pins.reserve.then(|| self.fit.freeze());
        for family in &manifest.families {
            let spec = SPECS
                .iter()
                .find(|s| s.family == family.id)
                .ok_or("uncatalogued manifest family")?;
            require(seen.insert(spec.family), "duplicate manifest family")?;
            let (number, stream) = match family.split.as_str() {
                "train" => (main_index, &mut train),
                "validation" => {
                    if family.count != 0 {
                        observed_validation.insert(spec.family);
                    }
                    (2, &mut valid)
                }
                _ => return Err("unknown corpus split".into()),
            };
            if number == 2 && family.count != 0 && model.is_none() {
                require(
                    self.splits[0].rows == pins.train,
                    "validation must follow base fit rows",
                )?;
                model = Some(self.fit.freeze());
            }
            for row_number in 1..=family.count {
                if !index.next(&mut idx_line)? || !stream.next(&mut payload)? {
                    return Err(format!(
                        "{} {}: unexpected EOF at {row_number}",
                        pins.name, spec.family
                    )
                    .into());
                }
                let row: Row<'_> = serde_json::from_str(&idx_line)?;
                let expected_id = format!(
                    "{}{}-{row_number:06}",
                    if pins.reserve { "reserve-" } else { "" },
                    spec.family
                );
                require(
                    row.family == family.id
                        && row.id == expected_id
                        && row.split == family.split
                        && row.tags == family.tags
                        && (row.level == family.level
                            || (row.family == "definite-integral" && row.level == 2)),
                    format!("index mismatch for {}", row.id),
                )?;
                let data: Payload = serde_json::from_str(&payload)?;
                let hashed = digest(data.text.as_bytes());
                require(
                    data.text.len() == row.bytes
                        && row.text_sha256.len() == 64
                        && row
                            .text_sha256
                            .as_bytes()
                            .chunks_exact(2)
                            .zip(hashed)
                            .all(|(h, b)| {
                                h == [
                                    b"0123456789abcdef"[(b >> 4) as usize],
                                    b"0123456789abcdef"[(b & 15) as usize],
                                ]
                            }),
                    format!("decoded row digest or byte length mismatch for {}", row.id),
                )?;
                let text = Sections::parse(&data.text).map_err(|e| format!("{}: {e}", row.id))?;
                let args = catalog::arguments(spec, row.canonical_key)?;
                let structure = catalog::structure(spec, &args, &text)
                    .map_err(|e| format!("{}: {e}", row.id))?;
                inc(&mut levels, &row.level.to_string());
                let normalized = normalize(text.prompt);
                self.exact_text.add(hashed, number);
                self.exact_prompt
                    .add(digest(text.prompt.as_bytes()), number);
                self.normalized_prompt
                    .add(digest(normalized.as_bytes()), number);
                self.stems
                    .add(quality_keys::stem_digest(row.canonical_key)?, number);
                let shape = mask(&normalized);
                let worked_shape = mask(&data.text);
                self.fixed
                    .observe(number, spec, &args, text.prompt, &normalized, &shape);
                if number != 2 {
                    self.identify.observe(spec.family, &args, &text)?;
                }
                if number == 0 {
                    self.fit
                        .observe(spec.family, &shape, text.prompt, text.answer);
                }
                let o = Observation {
                    row,
                    spec,
                    args,
                    text,
                    shape,
                    worked_shape,
                    structure,
                };
                self.splits[number].observe(&o);
                if let Some(frozen) = &model {
                    add_shortcut(&mut self.splits[number], frozen, &o);
                }
                if number != 2 {
                    self.pooled.observe(&o);
                }
            }
            if family.count != 0 {
                eprintln!(
                    "{} {} {}: {} rows",
                    pins.name, family.split, family.id, family.count
                );
            }
        }
        let data_sums = (
            &self.splits[main_index],
            if pins.reserve {
                None
            } else {
                Some(&self.splits[2])
            },
        );
        require(
            levels == manifest.levels
                && observed_validation
                    .iter()
                    .copied()
                    .eq(manifest.validation_families.iter().map(String::as_str))
                && data_sums.0.rows == pins.train
                && data_sums.1.map_or(0, |s| s.rows) == pins.validation
                && manifest.model_text_bytes.get("train") == Some(&data_sums.0.bytes)
                && manifest.model_text_bytes.get("validation").copied()
                    == Some(data_sums.1.map_or(0, |s| s.bytes)),
            "manifest profile reconciliation failed",
        )?;
        require(
            !index.next(&mut idx_line)?
                && !train.next(&mut idx_line)?
                && !valid.next(&mut idx_line)?,
            "unexpected trailing rows",
        )?;
        let pin = |name| manifest.files.get(name).ok_or("missing data pin");
        require(
            manifest.bytes.get("train") == Some(&pin("train.text.jsonl")?.bytes)
                && manifest.bytes.get("validation") == Some(&pin("validation.text.jsonl")?.bytes)
                && manifest.bytes.get("total")
                    == Some(
                        &(pin("train.text.jsonl")?.bytes + pin("validation.text.jsonl")?.bytes),
                    ),
            "manifest serialized payload byte summary mismatch",
        )?;
        index.verify(pin("index.jsonl")?)?;
        train.verify(pin("train.text.jsonl")?)?;
        valid.verify(pin("validation.text.jsonl")?)?;
        Ok(
            json!({"name": pins.name, "manifest_sha256": pins.sha, "files_verified": manifest.files,
            "rows_verified_by_index_id_and_decoded_text_sha256": pins.train+pins.validation,
            "counts": manifest.counts, "levels": levels, "formal_admission": manifest.formal_admission}),
        )
    }
}

// Score the held-out bytes in a single pass: freeze the fit at the first validation record,
// after the base train families have been seen. Use the same frozen fit on reserve and fixed.
fn add_shortcut(profile: &mut SplitProfile, model: &BaselineModel, o: &Observation<'_>) {
    profile
        .shortcut
        .add(model, o.spec.family, &o.shape, o.text.prompt, o.text.answer);
}

fn overlap(a: &Counts, b: &Counts) -> Value {
    let intersection: Vec<_> = a.keys().filter(|&k| b.contains_key(k)).collect();
    let common_a: usize = intersection.iter().map(|&key| a[key]).sum();
    let common_b: usize = intersection.iter().map(|&key| b[key]).sum();
    let union = a.len() + b.len() - intersection.len();
    json!({"left_distinct":a.len(),"right_distinct":b.len(),"intersection_distinct":intersection.len(),
           "union_distinct":union,"jaccard":intersection.len() as f64/union as f64,
           "left_rows_in_intersection":common_a,"right_rows_in_intersection":common_b,
           "left_total_rows":a.values().sum::<usize>(),"right_total_rows":b.values().sum::<usize>()})
}

fn compare(a: &SplitProfile, b: &SplitProfile) -> Value {
    json!({"family_templates": overlap(&a.counts,&b.counts), "reviewed_task_signatures":overlap(&a.signatures,&b.signatures),
           "reviewed_coarse_stems":overlap(&a.stems,&b.stems), "masked_prompt_surfaces":overlap(&a.prompt_surfaces,&b.prompt_surfaces),
           "masked_worked_surfaces":overlap(&a.worked_surfaces,&b.worked_surfaces),
           "primitives_multilabel_memberships_not_rows":overlap(&a.primitives,&b.primitives),
           "tags_multilabel_memberships_not_rows":overlap(&a.tags,&b.tags)})
}

fn main() -> Result<()> {
    let root = Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .and_then(Path::parent)
        .ok_or("no workspace root")?;
    let (write, valid_args) = match std::env::args().skip(1).collect::<Vec<_>>().as_slice() {
        [arg] if arg == "--write-new" => (true, true),
        [arg] if arg == "--stdout" => (false, true),
        _ => (false, false),
    };
    require(
        valid_args,
        "usage: corpus-learning-profile --write-new | --stdout",
    )?;
    if write {
        require(
            !root.join(OUTPUT).try_exists()?,
            "refusing to overwrite existing evidence; use --stdout for replay",
        )?;
    }
    let mut run = Run::new(Fixed::load(root)?);
    let bundles = BUNDLES
        .iter()
        .map(|spec| run.bundle(root, spec))
        .collect::<Result<Vec<_>>>()?;
    let [base, reserve, validation] = &run.splits;
    require(
        run.pooled.rows == 1_381_000 && validation.rows == 10_500,
        "unexpected corpus total",
    )?;
    let report = json!({"schema":"corpus-learning-profile-v1", "tasks":[1,2], "status":"profile_complete_not_training_admission",
        "corpus_train_rows":run.pooled.rows,"corpus_validation_rows":validation.rows,"answer_resolves":0,
        "input_bundles":bundles,
        "definition":{
            "family_template":"One source generator family/rendering recipe; branches and slot assignments do not create families.",
            "reviewed_task_signature":"Source-reviewed task method plus designated math-relevant branch/sparsity/Euclid length. Includes declared task/target (e.g. repair vs solve); never raw number tuples, not universal mathematical equivalence. Coarse stem discards target extension (e.g. system vs evaluate at solution). Primitives independently detect overlap even across different stems, e.g. 2x2 minors in 3x3 expansion.",
            "surface_templates":"Replace signed ASCII integer literals with # retaining operators, words and punctuation; prompt additionally folds whitespace and case. Worked surface masks the entire decoded record including numbered steps and answer. Different only up to this explicitly lexical transform, not semantically normalized text.",
            "parameter_repetitions":"Rows beyond the first per surface and independently measured exact UTF-8 text/prompt, normalized prompt, and existing v2 normalized mathematical stem (which retains values). Per-template indexed parameter slot support includes disclosed source-only indexed solutions and is not used by prompt baselines.",
            "worked_depth":"Longest chain of numbered solution lines feeding the answer along the source-reviewed worked method, not a shortest proof, count of arithmetic operations, or model inference depth. Excludes post-answer/independent checks and follows longest branch. See catalogue rationale for variable paths.",
            "difficulty":"Index difficulty (generator-declared L1–L4; not human calibrated). Integral level is conditioned on integer vs fraction answer. No tokenization; lengths are UTF-8 bytes and whitespace terms.",
            "answer_histogram":"Exact nonempty rendered answer strings. Histogram bin k counts all distinct labels occurring exactly k times, with deterministic top labels and entropy; hence all row mass is represented without leaking a per-question label key. Decision label and full answer are separate.",
            "shortcut_protocol":"Fit global, family and masked-prompt exact-answer modes using only base train; lexicographic ties. Reserve and base validation are scored without fitting (reserve is in-distribution under shared templates; validation is family-disjoint, not blind). Unseen template/family abstains. Metadata family mode is an oracle control; copy gold visibility is not a predictor. Fitted copy position picks the per-masked-prompt literal position maximizing exact base-train hits, earliest tie, abstain with no hit. Public fixed probes reuse the same frozen fit. No solution or Answer section is used as a predictor.",
            "identifiability_limit":"No learner or interventions are run. Many distinct parameter rows per recipe and no blind exam imply held-out numbers alone do not identify reusable mathematical inference versus template-specific routines. Lightweight controlled feature-omission and paired fixture results are neither causal model evidence nor proof of generalization.",
        },
        "source_review_catalogue":SPECS,
        "profiles":{"base_train":base.json(false),"reserve_train":reserve.json(true),"base_validation":validation.json(true),"pooled_train":run.pooled.json(false)},
        "identity_overlap":{"exact_decoded_text":run.exact_text.json(),"exact_prompt":run.exact_prompt.json(),"normalized_prompt":run.normalized_prompt.json(),"v2_parameterized_math_stem":run.stems.json()},
        "structure_overlap":{"base_train_vs_reserve_train":compare(base,reserve),"pooled_train_vs_base_validation":compare(&run.pooled,validation)},
        "fixed_fixture_leakage_and_baselines":run.fixed.json(&run.fit.freeze()), "identifiability":run.identify.json(),
        "not_run":["answer re-solving or generator replay", "training, model runs or tokenizer work", "independent blind/exam leakage: BLOCKED, no registered bank", "external operations/workspace-wide tests" ]});
    let mut bytes = serde_json::to_vec_pretty(&report)?;
    bytes.push(b'\n');
    if write {
        let mut file = OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(root.join(OUTPUT))?;
        file.write_all(&bytes)?;
        file.sync_all()?;
        println!(
            "profiled {} train + {} validation rows; wrote {OUTPUT} ({} bytes, SHA-256 {})",
            run.pooled.rows,
            validation.rows,
            bytes.len(),
            digest_hex(&bytes)
        );
    } else {
        std::io::stdout().lock().write_all(&bytes)?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rejects_bad_sections() {
        for s in [
            "Problem: p\nSolution:\n1. a\n3. b\nAnswer: 0",
            "Problem: p\nSolution:\n1. a\n2. b\nAnswer: 0\nAnswer: 1",
        ] {
            assert!(Sections::parse(s).is_err());
        }
        assert!(Sections::parse("Problem: p\np2\nSolution:\n1. a\n2. b\nAnswer: 0").is_ok());
        let long_steps = (1..=16).map(|i| format!("{i}. a\n")).collect::<String>();
        let long_record = format!("Problem: p\nSolution:\n{long_steps}Answer: 0");
        assert_eq!(Sections::parse(&long_record).unwrap().steps.len(), 16);
    }

    #[test]
    fn intersection_reports_distinct_not_duplicate_rows() {
        let mut ids = Identities::default();
        for (name, source) in [
            (b"A", 0),
            (b"A", 0),
            (b"A", 1),
            (b"B", 1),
            (b"B", 2),
            (b"C", 2),
        ] {
            ids.add(digest(name), source);
        }
        let out = ids.json();
        assert_eq!(out["distinct_pooled_train"], 2);
        assert_eq!(out["base_train_intersect_reserve_train"], 1);
        assert_eq!(out["pooled_train_intersect_base_validation"], 1);
        assert_eq!(
            out["within_split_repeat_rows_beyond_first"]["base_train"],
            1
        );
    }
}
