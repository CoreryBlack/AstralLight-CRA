#![forbid(unsafe_code)]

use std::collections::{BTreeMap, BTreeSet};
use std::fs::{self, File, OpenOptions};
use std::io::{BufRead, BufReader, Read, Write};
use std::path::Path;

use serde::Deserialize;
use serde_json::{Value, json};
use sha2::{Digest, Sha256};

#[path = "programmatic-corpus/quality_keys.rs"]
mod quality_keys;

type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;
const SEED: u64 = 202612020603;
const PER_COHORT: usize = 64;
const PINS: [(&str, &str, u64); 2] = [
    (
        "programmatic-math-v2",
        "a56c44b6b8c4130e37c69d06c0deb13490b0550df9d0003cb06ce17144c941d9",
        295_500,
    ),
    (
        "programmatic-math-reserve-v2",
        "7393cf8b5e0cb13eecd4afd167d407e091589ef24cd1f0327e7ebc5001b35656",
        1_096_000,
    ),
];

type Stem = [u8; 32];

fn digest(bytes: impl AsRef<[u8]>) -> String {
    format!("{:x}", Sha256::digest(bytes))
}

#[derive(Deserialize)]
struct IndexRow {
    family: String,
    canonical_key: String,
}

fn history(root: &Path) -> Result<(BTreeSet<Stem>, Vec<Value>)> {
    let mut stems = BTreeSet::new();
    let mut inputs = Vec::new();
    for (name, pin, expected_rows) in PINS {
        let dir = root.join("experiments/corpora").join(name);
        let bytes = fs::read(dir.join("manifest.json"))?;
        if digest(&bytes) != pin {
            return Err("affine history manifest hash mismatch".into());
        }
        let manifest: Value = serde_json::from_slice(&bytes)?;
        let path = dir.join("index.jsonl");
        if !path.symlink_metadata()?.is_file() {
            return Err("affine history index is not a regular file".into());
        }
        let mut r = BufReader::new(File::open(path)?);
        let mut buf = Vec::new();
        let mut h = Sha256::new();
        let mut rows = 0u64;
        let mut affine = 0u64;
        loop {
            buf.clear();
            let n = (&mut r).take(4097).read_until(b'\n', &mut buf)?;
            if n == 0 {
                break;
            }
            if n > 4096 || buf.last() != Some(&b'\n') {
                return Err("invalid affine history index framing".into());
            }
            h.update(&buf);
            rows += 1;
            let row: IndexRow = serde_json::from_slice(&buf)?;
            if matches!(
                row.family.as_str(),
                "linear-equation" | "repair-linear-proposal"
            ) {
                let stem = quality_keys::stem_digest(&row.canonical_key)?;
                if !stems.insert(stem) {
                    return Err("duplicate historical affine stem".into());
                }
                affine += 1;
            }
        }
        let index_sha256 = format!("{:x}", h.finalize());
        if rows != expected_rows
            || manifest["files"]["index.jsonl"]["sha256"] != index_sha256
            || affine == 0
        {
            return Err("historical affine index pin or count mismatch".into());
        }
        inputs.push(json!({"source":name,"manifest_sha256":pin,"index_sha256":index_sha256,"index_rows":rows,"affine_rows":affine}));
    }
    Ok((stems, inputs))
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Equation {
    a: i64,
    b: i64,
    x: i64,
}

impl Equation {
    fn rhs(self) -> i64 {
        self.a * self.x + self.b
    }

    fn stem(self) -> Result<Stem> {
        Ok(quality_keys::stem_digest(&format!(
            "linear:{}:{}:{}",
            self.a, self.b, self.x
        ))?)
    }

    fn isolate(self) -> Result<i64> {
        let rhs = self.rhs();
        let bound = (rhs.abs() + self.b.abs()).div_euclid(self.a) + 1;
        let mut solutions = (-bound..=bound).filter(|x| self.a * x + self.b == rhs);
        match (solutions.next(), solutions.next()) {
            (Some(value), None) if value == self.x => Ok(value),
            _ => Err("affine reference lacks a unique independently checked answer".into()),
        }
    }

    fn prompt(self, render: &str) -> String {
        let Self { a, b, .. } = self;
        let c = self.rhs();
        let lhs = match b.cmp(&0) {
            std::cmp::Ordering::Less => format!("{a}x - {}", -b),
            std::cmp::Ordering::Equal => format!("{a}x"),
            std::cmp::Ordering::Greater => format!("{a}x + {b}"),
        };
        match render {
            "reverse_equality" => format!("Solve {c} = {lhs} over the integers."),
            "alternate_question" => format!("Which integer value of x makes {lhs} = {c} true?"),
            _ => format!("Solve {lhs} = {c} over the integers."),
        }
    }
}

struct Stream(u64);
impl Stream {
    fn range(&mut self, min: i64, max: i64) -> i64 {
        let n = (max - min + 1) as u64;
        loop {
            self.0 = self.0.wrapping_add(0x9e3779b97f4a7c15);
            let mut x = self.0;
            x = (x ^ (x >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
            x = (x ^ (x >> 27)).wrapping_mul(0x94d049bb133111eb);
            x ^= x >> 31;
            if x >= n.wrapping_neg() % n {
                return min + (x % n) as i64;
            }
        }
    }
}

fn shifted(eq: Equation, used: &BTreeSet<Stem>) -> Result<Option<Equation>> {
    for a in 31..=47 {
        let new = Equation { a, ..eq };
        if quality_keys::gcd(a, eq.b) == 1
            && eq.prompt("base").len() == new.prompt("base").len()
            && eq.rhs().signum() == new.rhs().signum()
            && !used.contains(&new.stem()?)
        {
            return Ok(Some(new));
        }
    }
    Ok(None)
}

#[derive(Default)]
struct SplitRows {
    prompts: Vec<Value>,
    references: Vec<Value>,
    exclusions: Vec<Value>,
}

impl SplitRows {
    fn add(
        &mut self,
        split: &str,
        code: &str,
        group: &str,
        eq: Equation,
        render: &str,
        arm: &str,
    ) -> Result<()> {
        let prompt = eq.prompt(render);
        let id = digest(&prompt);
        let x = eq.isolate()?;
        self.references.push(json!({"id":id,"answer":x,"validator":"canonical_integer_exact_v1",
            "worked_reference":[format!("Isolate the variable term: {}x = {} - ({}) = {}.",eq.a,eq.rhs(),eq.b,eq.rhs()-eq.b),
              format!("Divide by nonzero {} to obtain x = {x}.",eq.a),
              format!("Check: {} × ({x}) + ({}) = {}.",eq.a,eq.b,eq.rhs())]}));
        self.exclusions.push(json!({"id":id,"split":split,"e_code":code,"match_group_id":group,"arm":arm,
            "normalized_question_sha256":digest(prompt.split_whitespace().collect::<Vec<_>>().join(" ")),
            "canonical_instance_sha256":eq.stem()?.iter().map(|byte|format!("{byte:02x}")).collect::<String>(),
            "template":if render=="alternate_question" {"affine_question_v1"} else {"v2_affine_solve"},
            "expression":render,"source_family":"programmatic-v2::linear-equation",
            "dependency_depth":2,"answer_variable_count":1,"prompt_bytes":prompt.len()}));
        self.prompts.push(json!({"id":id,"prompt":prompt}));
        Ok(())
    }
}

fn build_split(
    split: &str,
    rng: &mut Stream,
    used: &mut BTreeSet<Stem>,
    count: usize,
) -> Result<SplitRows> {
    let mut rows = SplitRows::default();
    for code in ["E1", "E2", "E3", "E4"] {
        let mut groups = 0;
        for _ in 0..50_000 {
            if groups == count {
                break;
            }
            let eq = Equation {
                a: rng.range(2, 24),
                b: rng.range(-140, 140),
                x: rng.range(-50, 50),
            };
            let stem = eq.stem()?;
            if eq.x == 0 || used.contains(&stem) {
                continue;
            }
            let variant = match code {
                "E2" => {
                    let Some(changed) = shifted(eq, used)? else {
                        continue;
                    };
                    used.insert(changed.stem()?);
                    Some((changed, "base"))
                }
                "E3" => Some((eq, "reverse_equality")),
                "E4" => Some((eq, "alternate_question")),
                _ => None,
            };
            used.insert(stem);
            let group = digest(format!("cra-affine-controls-v1/{split}/{code}/{groups}"));
            rows.add(
                split,
                code,
                &group,
                eq,
                "base",
                if variant.is_some() {
                    "control"
                } else {
                    "singleton"
                },
            )?;
            if let Some((changed, render)) = variant {
                rows.add(split, code, &group, changed, render, "variant")?;
            }
            groups += 1;
        }
        if groups != count {
            return Err(format!("affine control sampling shortfall for {split}/{code}").into());
        }
    }
    Ok(rows)
}

fn jsonl(rows: &[Value]) -> Result<Vec<u8>> {
    let mut bytes = Vec::new();
    for row in rows {
        serde_json::to_writer(&mut bytes, row)?;
        bytes.push(b'\n');
    }
    Ok(bytes)
}

fn build(root: &Path) -> Result<BTreeMap<String, Vec<u8>>> {
    let (mut used, inputs) = history(root)?;
    let mut rng = Stream(SEED);
    let mut files = BTreeMap::new();
    let mut exclusions = Vec::new();
    let mut ids = BTreeSet::new();
    for split in ["development", "research-v1"] {
        let rows = build_split(split, &mut rng, &mut used, PER_COHORT)?;
        for row in &rows.prompts {
            if !ids.insert(
                row["id"]
                    .as_str()
                    .ok_or("missing affine prompt ID")?
                    .to_owned(),
            ) {
                return Err("duplicate prompt across affine cut".into());
            }
        }
        files.insert(format!("{split}/prompts.jsonl"), jsonl(&rows.prompts)?);
        files.insert(
            format!("{split}/references.jsonl"),
            jsonl(&rows.references)?,
        );
        exclusions.extend(rows.exclusions);
    }
    files.insert("exclusion-index.jsonl".into(), jsonl(&exclusions)?);
    let manifest = json!({"schema":"cra-affine-holdout-controls-v1","status":"public_candidate_not_formal","seed":SEED,
        "points":ids.len(),"points_per_split":7*PER_COHORT,"groups_per_split_and_code":PER_COHORT,
        "historical_inventory":inputs,"strict_iid_claim":false,"blind":false,"formal_ready":false,
        "controls":{
          "E1":"same v2 family, renderer and proposal support before rejection; conditional on absent canonical equation and allocation, not strict unconditional IID",
          "E2":"pair preserves solution, offset, prompt byte length, RHS sign, v2 syntax; moves primitive coefficient outside v2 support; RHS magnitude necessarily varies; shifted coefficients are not uniform",
          "E3":"pair is the same equation with sides reversed; mathematical problem and answer identical; cluster-by-pair (not new independent examples)",
          "E4":"same equation, new question wording; template and text length necessarily vary; cluster-by-pair"},
        "isolation":"Canonical affine stem comparison against historical linear and repair inventory and across all eval groups; within E3/E4 pair same instance is intentional; public candidates excluded from training. Historical index includes candidate validation but comparison only includes indexed linear/repair families.",
        "limits":["not a corpus-wide semantic proof","one mathematical family; not a complete exam","E3/E4 train novelty limited to scoped v2 generator and text checks","other bank inputs require cross-scheme screening","rights and independent custody gates remain open"],
        "files":files.iter().map(|(k,b)|(k,json!({"sha256":digest(b),"bytes":b.len()}))).collect::<BTreeMap<_,_>>()});
    let mut payload = serde_json::to_vec_pretty(&manifest)?;
    payload.push(b'\n');
    files.insert("manifest.json".into(), payload);
    Ok(files)
}

fn main() -> Result<()> {
    let args: Vec<_> = std::env::args_os().skip(1).collect();
    let [mode, root, output] = args.as_slice() else {
        return Err(
            "usage: formal-math-v1-affine-exam --build|--verify <CRA-root> <out-dir>".into(),
        );
    };
    if mode != "--build" && mode != "--verify" {
        return Err("invalid affine exam mode".into());
    }
    let out = Path::new(output);
    let files = build(Path::new(root))?;
    if mode == "--build" {
        fs::create_dir(out)?;
        for split in ["development", "research-v1"] {
            fs::create_dir(out.join(split))?;
        }
        for (name, bytes) in &files {
            let mut f = OpenOptions::new()
                .write(true)
                .create_new(true)
                .open(out.join(name))?;
            f.write_all(bytes)?;
        }
    }
    for (name, bytes) in &files {
        if &fs::read(out.join(name))? != bytes {
            return Err(format!("affine exam replay mismatch: {name}").into());
        }
    }
    println!(
        "{}",
        std::str::from_utf8(&files["manifest.json"])?.trim_end()
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn uses_real_canonical_identity_and_keeps_numeric_pair_matched() {
        let eq = Equation {
            a: 12,
            b: -17,
            x: 3,
        };
        assert_eq!(
            eq.stem().unwrap(),
            Equation {
                a: 24,
                b: -34,
                x: 3
            }
            .stem()
            .unwrap()
        );
        let changed = shifted(eq, &BTreeSet::new()).unwrap().unwrap();
        assert!(changed.a > 24);
        assert_ne!(changed.stem().unwrap(), eq.stem().unwrap());
        assert_eq!(changed.isolate().unwrap(), eq.isolate().unwrap());
        assert_eq!(changed.prompt("base").len(), eq.prompt("base").len());
    }

    #[test]
    fn matching_stays_within_split_and_draws_are_repeatable() {
        let make = || {
            let (mut rng, mut stems) = (Stream(SEED), BTreeSet::new());
            ["development", "research-v1"]
                .map(|split| build_split(split, &mut rng, &mut stems, 16).unwrap())
        };
        let [dev, test] = make();
        assert_eq!(dev.prompts, make()[0].prompts);
        let stems = |r: SplitRows| {
            r.exclusions
                .into_iter()
                .map(|row| {
                    row["canonical_instance_sha256"]
                        .as_str()
                        .unwrap()
                        .to_owned()
                })
                .collect::<BTreeSet<_>>()
        };
        assert_eq!(dev.prompts.len(), 112);
        let d = stems(dev);
        let t = stems(test);
        assert_eq!(d.len(), 80);
        assert!(d.is_disjoint(&t));
    }
}
