#![forbid(unsafe_code)]

#[path = "formal-math-v1-steps/algebra.rs"]
mod algebra;
#[path = "formal-math-v1-steps/numeric.rs"]
mod numeric;
#[path = "formal-math-v1-steps/polynomial.rs"]
mod polynomial;
#[path = "formal-math-v1-steps/system.rs"]
mod system;

use serde::Deserialize;
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use std::collections::BTreeMap;
use std::error::Error;
use std::fs;
use std::io::{self, BufRead, BufReader, Read};
use std::path::Path;

type Result<T> = std::result::Result<T, Box<dyn Error>>;
const BUNDLE: &str = "experiments/corpora/programmatic-math-v2";
const PIN: &str = "a56c44b6b8c4130e37c69d06c0deb13490b0550df9d0003cb06ce17144c941d9";
const FAMILIES: [&str; 13] = [
    "linear-equation",
    "integer-inequality-count",
    "repair-linear-proposal",
    "matrix-2x2-determinant",
    "arithmetic-series",
    "series-then-remainder",
    "gcd-lcm",
    "modular-inverse",
    "quadratic-integer-roots",
    "polynomial-derivative",
    "definite-integral",
    "two-variable-system",
    "system-then-expression",
];

#[derive(Deserialize)]
struct IndexRow {
    id: String,
    split: String,
    family: String,
    text_sha256: String,
    bytes: usize,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Payload {
    text: String,
}

fn main() -> Result<()> {
    let mut args = std::env::args_os().skip(1);
    let root = args
        .next()
        .filter(|_| args.next().is_none())
        .ok_or("usage: formal-math-v1-steps <CRA-root>")?;
    let report = run(Path::new(&root))?;
    println!("{}", serde_json::to_string_pretty(&report)?);
    if report["failed_rows"] != 0 {
        return Err("independent step audit found failures".into());
    }
    Ok(())
}

fn digest(bytes: &[u8]) -> String {
    format!("{:x}", Sha256::digest(bytes))
}

fn open(root: &Path, name: &str) -> io::Result<BufReader<fs::File>> {
    let path = root.join(name);
    if !path.symlink_metadata()?.is_file() {
        return Err(io::Error::other("expected regular bundle member"));
    }
    Ok(BufReader::new(fs::File::open(path)?))
}

fn line(reader: &mut impl BufRead, buf: &mut Vec<u8>, hasher: &mut Sha256) -> io::Result<bool> {
    buf.clear();
    let len = reader.take(8193).read_until(b'\n', buf)?;
    if len == 0 {
        return Ok(false);
    }
    if len > 8192 || buf.last() != Some(&b'\n') {
        return Err(io::Error::other("invalid bounded JSONL line"));
    }
    hasher.update(&buf);
    Ok(true)
}

fn run(root: &Path) -> Result<Value> {
    let root = root.join(BUNDLE);
    let manifest = fs::read(root.join("manifest.json"))?;
    if digest(&manifest) != PIN {
        return Err("unexpected base manifest".into());
    }
    let manifest: Value = serde_json::from_slice(&manifest)?;
    let mut index = open(&root, "index.jsonl")?;
    let mut train = open(&root, "train.text.jsonl")?;
    let mut index_hash = Sha256::new();
    let mut train_hash = Sha256::new();
    let (mut a, mut b) = (Vec::new(), Vec::new());
    let (mut aligned, mut skipped, mut failed) = (0u64, 0u64, 0u64);
    let mut counts = BTreeMap::<String, [u64; 2]>::new();
    let mut examples = Vec::<Value>::new();
    while line(&mut index, &mut a, &mut index_hash)? {
        let row: IndexRow = serde_json::from_slice(&a)?;
        match &*row.split {
            "validation" => continue,
            "train" => {}
            _ => return Err("unknown input split".into()),
        }
        if !line(&mut train, &mut b, &mut train_hash)? {
            return Err("truncated training input".into());
        }
        aligned += 1;
        if !FAMILIES.contains(&row.family.as_str()) {
            skipped += 1;
            continue;
        }
        let payload: Payload = serde_json::from_slice(&b)?;
        if payload.text.len() != row.bytes || digest(payload.text.as_bytes()) != row.text_sha256 {
            return Err("index payload mismatch".into());
        }
        let counts = counts.entry(row.family.clone()).or_default();
        counts[0] += 1;
        if let Err(error) = algebra::verify(&row.family, &payload.text) {
            counts[1] += 1;
            failed += 1;
            if examples.len() < 30 {
                examples.push(json!({"id":row.id,"family":row.family,"error":error.to_string()}));
            }
        }
    }
    if line(&mut train, &mut b, &mut train_hash)? || aligned != 285_000 {
        return Err("unexpected training extent".into());
    }
    let idx = format!("{:x}", index_hash.finalize());
    let text = format!("{:x}", train_hash.finalize());
    if manifest["files"]["index.jsonl"]["sha256"] != idx
        || manifest["files"]["train.text.jsonl"]["sha256"] != text
    {
        return Err("manifest member digest mismatch".into());
    }
    let families = BTreeMap::from(FAMILIES.map(|f| {
        let [checked, failed] = counts.get(f).copied().unwrap_or_default();
        (f, json!({"checked":checked,"failed":failed}))
    }));
    Ok(
        json!({"schema":"cra-base-v2-independent-rendered-algebra-step-audit-v1","state":if failed==0 {"passed_scoped_only"}else{"failed"},
        "bundle":BUNDLE,"manifest_sha256":PIN,"index_sha256":idx,"train_text_sha256":text,"aligned_train_rows":aligned,
        "checked_rows":aligned-skipped,"not_step_checked_rows":skipped,"failed_rows":failed,"families":families,"failure_examples":examples,
        "verification":"Parsed English template bodies; checked all numbered assertions with bounded exact algebra, direct summation, Cramer's rule, Euclidean division certificates, polynomial factors, finite differences and exact Simpson integration as applicable. Generator keys, source verifier, and solution replay are not used as answer evidence here.",
        "not_covered":["base validation and reserve", "unstructured external proofs", "license/admission", "blind/evaluation overlap"],"formal_admission":false}),
    )
}
