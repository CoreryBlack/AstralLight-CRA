//! New representations induced from public counterexamples to the empty
//! concept library. The observation maps and individual state writes are
//! learned together. The examiner remains separate from both.
mod defect;
mod execution;
mod induce;
mod research;
mod worlds;
use super::{
    CHALLENGES, Library, Oracle, operations, public,
    strategy::{Book, Environment},
};
use crate::{
    Executor,
    language::{digits, pack},
};
use anyhow::{Context, Result, ensure};
use serde::{Deserialize, Serialize, de::DeserializeOwned};
use sha2::{Digest, Sha256};
use std::{
    collections::{BTreeMap, BTreeSet},
    fs,
    io::Write,
    path::Path,
};

pub use defect::Defect;
pub use execution::{Memory, Probe, Report, Status, WriteEvent};
pub use induce::{Representation, Search};
pub use research::{Archive, History, build, cycle, fixture, run};
type Sheet = BTreeMap<u8, [u8; 3]>;
fn digest<T: Serialize>(v: &T) -> Result<String> {
    Ok(format!("{:x}", Sha256::digest(serde_json::to_vec(v)?)))
}
const LIMIT: usize = 1 << 20;
#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct File<T> {
    schema: String,
    digest: String,
    contents: T,
}
fn encode<T: Serialize>(schema: &str, contents: &T) -> Result<Vec<u8>> {
    let bytes = serde_json::to_vec(&File {
        schema: schema.into(),
        digest: digest(contents)?,
        contents,
    })?;
    ensure!(bytes.len() <= LIMIT, "file too large");
    Ok(bytes)
}
fn decode<T: DeserializeOwned + Serialize>(schema: &str, bytes: &[u8]) -> Result<T> {
    ensure!(bytes.len() <= LIMIT, "file too large");
    let f: File<T> = serde_json::from_slice(bytes)?;
    ensure!(
        f.schema == schema && digest(&f.contents)? == f.digest,
        "wrong schema or changed data"
    );
    Ok(f.contents)
}
fn load(path: &Path) -> Result<Vec<u8>> {
    ensure!(fs::metadata(path)?.len() <= LIMIT as u64, "file too large");
    Ok(fs::read(path)?)
}
fn save(path: &Path, bytes: &[u8]) -> Result<()> {
    let mut f = fs::File::create_new(path)?;
    f.write_all(bytes)?;
    f.sync_all()?;
    Ok(())
}
fn single(t: &impl Oracle) -> Result<u8> {
    let syms = t.symbols();
    ensure!(syms.len() == 1, "representation lesson requires one symbol");
    Ok(syms[0])
}
