#![forbid(unsafe_code)]

#[path = "programmatic-corpus/audit_oracle.rs"]
mod audit_oracle;
#[path = "programmatic-corpus/quality_keys.rs"]
mod quality_keys;
#[path = "corpus-eval-candidates/relation.rs"]
mod relation;
#[path = "corpus-eval-candidates/score.rs"]
mod score;
#[path = "corpus-eval-candidates/strata.rs"]
mod strata;
#[path = "corpus-eval-candidates/train.rs"]
mod train;
#[path = "programmatic-corpus/families.rs"]
mod v2_families;

use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use std::collections::{BTreeMap, HashMap, HashSet};
use std::fs::{self, OpenOptions};
use std::io::{self, Write};
use std::path::Path;
use train::Train;

type Result<T> = std::result::Result<T, Box<dyn std::error::Error + Send + Sync>>;
const ID: &str = "corpus-eval-candidates-v1";
const STATUS: &str = "public_candidate_not_formal";
const EXPECTED: [(&str, usize); 7] = [
    ("iid", 120),
    ("unseen-parameters", 32),
    ("unseen-templates", 48),
    ("unseen-math-structures", 56),
    ("length-depth", 96),
    ("unseen-composition", 64),
    ("keep-revise", 96),
];

fn require(ok: bool, message: impl Into<String>) -> Result<()> {
    if !ok {
        return Err(io::Error::new(io::ErrorKind::InvalidData, message.into()).into());
    }
    Ok(())
}
fn digest(bytes: &[u8]) -> String {
    format!("{:x}", Sha256::digest(bytes))
}

struct Sampler(u64);
impl Sampler {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut x = self.0;
        x = (x ^ (x >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        x = (x ^ (x >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        x ^ (x >> 31)
    }
    fn pick(&mut self, low: i64, high: i64) -> i64 {
        low + (self.next() % (high - low + 1) as u64) as i64
    }
}

struct Candidate {
    stratum: &'static str,
    family: &'static str,
    prompt: String,
    answer: String,
    id: String,
    group: String,
    block: Option<String>,
    stem: [u8; 32],
    comparable: bool,
    components: Vec<(&'static str, [u8; 32])>,
    details: Value,
}

impl Candidate {
    fn new(
        stratum: &'static str,
        family: &'static str,
        prompt: String,
        answer: String,
        stem: [u8; 32],
        comparable: bool,
    ) -> Self {
        let id = digest(prompt.as_bytes());
        Self {
            stratum,
            family,
            prompt,
            answer,
            group: id.clone(),
            id,
            block: None,
            stem,
            comparable,
            components: Vec::new(),
            details: json!({}),
        }
    }
    fn novel(
        stratum: &'static str,
        family: &'static str,
        prompt: String,
        answer: String,
        key: &str,
    ) -> Self {
        Self::new(
            stratum,
            family,
            prompt,
            answer,
            Sha256::digest(key).into(),
            false,
        )
    }
    fn v2(
        stratum: &'static str,
        family: &'static str,
        prompt: String,
        answer: String,
        key: String,
    ) -> Result<Self> {
        let stem = quality_keys::stem_digest(&key)?;
        Ok(Self::new(stratum, family, prompt, answer, stem, true))
    }
    fn group(mut self, id: String, block: Option<String>) -> Self {
        self.group = id;
        self.block = block;
        self
    }
    fn details(mut self, details: Value) -> Self {
        self.details = details;
        self
    }
    fn components(
        mut self,
        components: impl IntoIterator<Item = (&'static str, [u8; 32])>,
    ) -> Self {
        self.components.extend(components);
        self
    }
}

#[derive(Default)]
struct Bundle(BTreeMap<&'static str, Vec<u8>>);
impl Bundle {
    fn row(&mut self, name: &'static str, row: Value) -> Result<()> {
        let out = self.0.entry(name).or_default();
        serde_json::to_writer(&mut *out, &row)?;
        out.push(b'\n');
        Ok(())
    }
    fn json(&mut self, name: &'static str, row: Value) -> Result<()> {
        let mut out = serde_json::to_vec_pretty(&row)?;
        out.push(b'\n');
        self.0.insert(name, out);
        Ok(())
    }
    fn build(train: &Train) -> Result<(Self, Vec<Candidate>)> {
        let mut rng = Sampler(0xce42_4636_f59b_a105);
        let mut cases = Vec::new();
        strata::build(train, &mut rng, &mut cases)?;
        let controls = relation::build(&mut rng, &mut cases)?;
        cases.sort_unstable_by(|a, b| a.id.cmp(&b.id));
        let mut bundle = Self::default();
        let mut counts = BTreeMap::new();
        let mut families = BTreeMap::new();
        let mut matched_shapes = BTreeMap::new();
        let mut lengths = BTreeMap::<_, [usize; 2]>::new();
        let mut comparables = BTreeMap::new();
        let mut component_hits = BTreeMap::<_, [usize; 2]>::new();
        let mut stems = HashMap::new();
        let mut ids = HashSet::new();
        for c in &cases {
            require(
                ids.insert(&c.id) && !train.prompt_seen(&c.prompt),
                "exact prompt collision",
            )?;
            require(
                !train.stems.contains(&c.stem),
                "whole stem collision with v2",
            )?;
            if let Some(prior) = stems.insert(c.stem, &c.group) {
                require(
                    c.stratum == "length-depth" && prior == &c.group,
                    "nonlocal duplicate candidate stem",
                )?;
            }
            let shape_match = train.shape_match(&c.prompt);
            *counts.entry(c.stratum).or_insert(0) += 1;
            *families
                .entry(c.stratum)
                .or_insert_with(BTreeMap::new)
                .entry(c.family)
                .or_insert(0) += 1;
            *matched_shapes.entry(c.stratum).or_insert(0) += usize::from(shape_match.is_some());
            *comparables.entry(c.stratum).or_insert(0) += usize::from(c.comparable);
            let length = c.prompt.len();
            let extrema = lengths.entry(c.stratum).or_insert([length, length]);
            *extrema = [extrema[0].min(length), extrema[1].max(length)];
            let component_records = c
                .components
                .iter()
                .map(|&(role, stem)| {
                    let present = train.stems.contains(&stem);
                    let counts = component_hits.entry(role).or_default();
                    counts[0] += usize::from(present);
                    counts[1] += 1;
                    json!({"role":role,"stem_sha256":hex(&stem),"v2_train_seen":present})
                })
                .collect::<Vec<_>>();
            bundle.row("prompts.jsonl", json!({"id":c.id,"prompt":c.prompt}))?;
            bundle.row("answers.jsonl", json!({"id":c.id,"answer":c.answer}))?;
            bundle.row("cohorts.jsonl",json!({"id":c.id,"stratum":c.stratum,"family":c.family,"group_id":c.group,"crossed_block_id":c.block,"prompt_utf8_bytes":length,"v2_prompt_shape_match":shape_match,"components":component_records,"details":c.details}))?;
            bundle.row("exclusion-index.jsonl",json!({"id":c.id,"group_id":c.group,"prompt_sha256":c.id,"stem_sha256":hex(&c.stem),"stem_scheme":if c.comparable { "programmatic-v2-quality-stem" } else { "corpus-eval-candidates-v1" },"component_stem_sha256":c.components.iter().map(|(_,h)| hex(h)).collect::<Vec<_>>() }))?;
        }
        require(
            counts == BTreeMap::from(EXPECTED),
            "unexpected final stratum counts",
        )?;
        require(
            component_hits.get("base") == Some(&[64, 64]),
            "composition bases not verified in v2",
        )?;
        bundle.json("custodian-protocol.json",json!({
            "status":"protocol_only_final_blind_absent",
            "this_directory":"public candidates only; never a source for final blind items",
            "required_owner":"independent custodian separate from development, scaling, model selection, and training",
            "precommit": ["Freeze sampling frame, minimum item/family counts and cluster units, gates, scoring normalization, endpoint and uncertainty before any model scoring.","After corpus/tokenizer/retrieval inputs and checksums are frozen, privately author or sample using independent generators/families; do not import public generator or reuse prompts, labels, seeds, or expected outputs.","Verify with a second solver; for relations enumerate unique joint solution and witnesses for each omitted clue; reject duplicates and incomplete scoring references.","Check exact prompt, normalized identity, template and reviewed semantic overlaps against actual frozen training/tokenizer/retrieval inputs and the public exclusion index; report residual primitive overlap separately."],
            "privacy": ["Keep item prompts, seeds, pairing keys, per-item hashes, reference answers and hidden rubrics in access-controlled storage; publish only counts, versioned protocol, exclusion method, and authorized aggregate results.","Commit to the privately held package and provenance using a salted or keyed commitment; keep the salt/key private until the evaluation policy permits release.","Blind graders to arm, budget, checkpoint, seed and intervention. Do not expose answers to inference. Freeze models/checkpoints before any access, and permit only a preregistered one-shot run or custodian-controlled retries."],
            "gate":"No independent custodian appointed, no private bundle created, no final blind coverage or isolation established."
        }))?;
        let files: BTreeMap<_, _> = bundle
            .0
            .iter()
            .map(|(&name, bytes)| (name, json!({"sha256":digest(bytes),"bytes":bytes.len()})))
            .collect();
        let coverage = json!({
            "iid":{"status":"bounded_verified_proxy","scope":"5 of 13 actual v2 training families; same generator, conditioned on absence of whole stems; exact IID and all-family coverage not established"},
            "unseen-parameters":{"status":"verified_single_axis","scope":"linear coefficient 25..48 outside actual linear and repair supports; coprime coefficient/offset avoids rescaling. v2 wording retained; induced RHS magnitudes can shift"},
            "unseen-templates":{"status":"verified_surface_only","scope":"two linear renderings, in-range seen coefficient/offset values, no digit-run skeleton collision; paraphrase or semantic isolation not claimed"},
            "unseen-math-structures":{"status":"verified_at_v2_family_schema_only","scope":"quadratic congruence and two-variable modular affine relations are absent as v2 train schemas; modular arithmetic, integer quadratics and two-variable linear systems are seen primitives. No claim of novelty to all training sources or algebraic representations"},
            "length-depth":{"status":"verified_public_factorial_fixture_ood_incomplete","scope":"24 matched 2x2 groups, 7 operations and identical byte length across depths per rendering; long versions exceed v2 train problem-prompt max and differ only by prose padding; depth is parsed tree depth 3 vs 7, not minimum reasoning depth or a v2-worked-solution depth comparison. Token/context length not measured; grammar/wording also differ from v2"},
            "unseen-composition":{"status":"verified_v2_directed_edges_only","scope":"series to modular inverse and determinant to modular inverse absent as v2 schemas; arithmetic-series to remainder, system to substitution and related operations are seen. Base component identities intentionally seen; inverse overlap measured. Broader composition isolation and formal primary endpoint not established"},
            "keep-revise":{"status":"verified_partial_proposal_pairs","scope":"one replacement line changed; exhaustively checked joint answer and both omissions, balanced one-clue verdict lookup. Only bounded two-variable affine modular family and partial X proposals; full-assignment revision, causal model behavior and general shortcut resistance not established"}
        });
        bundle.json("manifest.json",json!({
            "id":ID,"schema_version":1,"status":STATUS,"blind":false,"formal_benchmark_ready":false,
            "admission":{"train":false,"tokenizer_fit":false,"retrieval":false,"formal_evaluation":false},
            "final_blind":{"status":"absent","protocol":"custodian-protocol.json"},
            "items":cases.len(),"counts":counts,"families_by_stratum":families,"coverage":coverage,
            "training_reference":{"sources":train.sources,"joined_rows":train.stems.len(),"train_families":train.families,"max_problem_prompt_utf8_bytes":train.max_prompt_bytes,"max_linear_solution_abs":train.max_linear_solution_abs,"linear_coefficient_max":train.linear_coefficients.iter().max(),"boundary":"Union of pinned main and reserve v2 train splits only; validation indexes included in file hashes, validation texts and other training sources not compared"},
            "overlap":{"exact_prompt_hits":0,"v2_stem_comparable_by_stratum":comparables,"whole_v2_stem_hits_among_comparable":0,"new_namespace":"Do not interpret zero hash hits for novel namespaces as a test of mathematical equivalence.","digit_run_shape_matches_by_stratum":matched_shapes,"seen_component_counts_hit_total":component_hits},
            "prompt_utf8_bytes_min_max":lengths,"relation_controls":controls,
            "model_input":"Only prompt text from prompts.jsonl; IDs for offline joins only. Answers, cohorts, controls and exclusion identities never enter the model context.",
            "partition_unit":"Group IDs for paired rows and length/depth paraphrases; crossed_block_id for the two correlated Keep/Revise pairs. This pack is public; do not turn rerenderings into independent test examples.",
            "score":"Exact canonical comma-separated answers; report per-stratum items, role-specific exact and verdict, paired both-exact and both-verdict, and crossed-block both-pairs exact. No model scores run.",
            "exclusion":"Reserve all exact prompt hashes and v2-normalized whole stems; new-scheme stems applicable only with matching normalizer. component_stem_sha256 is diagnostic, not whole item equality (base overlap deliberate).",
            "files":files
        }))?;
        Ok((bundle, cases))
    }
    fn publish(&self, path: &Path) -> Result<()> {
        fs::create_dir(path)?;
        for (name, bytes) in &self.0 {
            let mut file = OpenOptions::new()
                .write(true)
                .create_new(true)
                .open(path.join(name))?;
            file.write_all(bytes)?;
            file.sync_all()?;
        }
        Ok(())
    }
    fn verify(&self, path: &Path) -> Result<()> {
        for (name, bytes) in &self.0 {
            require(
                fs::read(path.join(name))? == *bytes,
                format!("artifact differs: {name}"),
            )?;
        }
        require(
            fs::read_dir(path)?.count() == self.0.len(),
            "unexpected artifact entries",
        )
    }
    fn summary(&self) -> Result<Value> {
        let m: Value = serde_json::from_slice(&self.0["manifest.json"])?;
        Ok(
            json!({"status":m["status"],"items":m["items"],"counts":m["counts"],"relation_controls":m["relation_controls"],"overlap":m["overlap"]}),
        )
    }
}

fn hex(bytes: &[u8]) -> String {
    bytes.iter().map(|byte| format!("{byte:02x}")).collect()
}

fn main() -> Result<()> {
    let args: Vec<_> = std::env::args_os().skip(1).collect();
    let (mode,train,reserve,path,remaining) = match args.as_slice() {
        [mode,train,reserve,path,remaining @ ..] => (mode.to_str().ok_or("invalid mode")?,Path::new(train),Path::new(reserve),Path::new(path),remaining),
        _ => return Err("usage: corpus-eval-candidates --build|--verify V2_BUNDLE V2_RESERVE_BUNDLE OUTPUT_BUNDLE | --score V2_BUNDLE V2_RESERVE_BUNDLE OUTPUT_BUNDLE PREDICTIONS.jsonl".into()),
    };
    require(
        matches!(
            (mode, remaining.len()),
            ("--build" | "--verify", 0) | ("--score", 1)
        ),
        "invalid command or arguments",
    )?;
    let (bundle, cases) = Bundle::build(&Train::load(train, reserve)?)?;
    let result = match mode {
        "--build" => {
            bundle.publish(path)?;
            bundle.verify(path)?;
            bundle.summary()?
        }
        "--verify" => {
            bundle.verify(path)?;
            bundle.summary()?
        }
        "--score" => {
            bundle.verify(path)?;
            score::score(&cases, fs::File::open(&remaining[0])?)?
        }
        _ => unreachable!(),
    };
    println!("{}", serde_json::to_string_pretty(&result)?);
    Ok(())
}
