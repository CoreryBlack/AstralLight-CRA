pub fn meter() -> [u64; 4] {
    #[cfg(target_os = "macos")]
    {
        unsafe extern "C" {
            fn proc_pid_rusage(pid: i32, flavor: i32, p: *mut u64) -> i32;
        }
        let mut a = [0u64; 64];
        assert_eq!(
            unsafe { proc_pid_rusage(std::process::id() as i32, 4, a.as_mut_ptr()) },
            0
        );
        assert_ne!(a[31], 0);
        [a[31], a[32], a[30], a[33]]
    }
    #[cfg(not(target_os = "macos"))]
    panic!("requires macOS process counters")
}

pub mod models;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::{fs, path::Path};
pub type R<T> = Result<T, Box<dyn std::error::Error>>;
pub fn hash(b: &[u8]) -> String {
    format!("{:x}", Sha256::digest(b))
}
pub fn put(path: impl AsRef<Path>, b: &[u8]) {
    use std::io::Write;
    fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(path)
        .unwrap()
        .write_all(b)
        .unwrap()
}
#[derive(Serialize, Deserialize)]
pub struct Episode {
    pub split: String,
    pub instance: u64,
    pub family: usize,
    pub code: usize,
    pub inputs: Vec<[f64; 2]>,
    pub tests: Vec<[f64; 2]>,
}
#[derive(Deserialize)]
pub struct Config {
    pub seeds: Vec<u64>,
    pub train: u64,
    pub val: u64,
    pub test: u64,
    pub warm: u64,
    pub compute: u64,
    pub feedback: u64,
    pub inference: u64,
    pub storage: usize,
    pub target: f64,
    pub boot: usize,
}
pub fn config() -> Config {
    serde_json::from_slice(&fs::read("config.json").unwrap()).unwrap()
}
pub fn load(seed: u64, t: usize, split: &str) -> Vec<Episode> {
    serde_json::from_slice(&fs::read(format!("data/{seed}-{t}-{split}.json")).unwrap()).unwrap()
}
pub const ARMS: &str = "ABCDEFG";
#[derive(Serialize, Deserialize, Clone)]
pub struct Task {
    pub code: usize,
    pub dim: usize,
    pub inputs: Vec<[f64; 3]>,
    pub tests: Vec<[f64; 3]>,
}
pub fn tasks(seed: u64, split: &str) -> Vec<Task> {
    serde_json::from_slice(&fs::read(format!("data/{seed}-{split}.json")).unwrap()).unwrap()
}
pub fn prior(split: &str, s: u64, a: char, budget: &str) -> Vec<u8> {
    let dir = format!("../round2/first/run/{split}-{s}-{a}-{budget}-main");
    let j: serde_json::Value =
        serde_json::from_slice(&fs::read(format!("{dir}/log.json")).unwrap()).unwrap();
    let h = j["stages"][4]["rows"].as_array().unwrap().last().unwrap()["sha"]
        .as_str()
        .unwrap();
    let b = fs::read(format!("{dir}/{h}.bin")).unwrap();
    assert_eq!(hash(&b), h);
    b
}
#[derive(Serialize, Deserialize, Clone)]
pub struct Case {
    pub tag: String,
    pub task: Task,
    pub channels: Vec<usize>,
    pub family: usize,
    pub side: usize,
}
pub fn cases(split: &str, s: u64) -> Vec<Case> {
    serde_json::from_slice(&fs::read(format!("data/{split}-{s}.json")).unwrap()).unwrap()
}
pub fn diagram(kind: usize, side: usize, next: bool) -> Vec<[usize; 3]> {
    let mut v = vec![[kind, 0, 1], [2, 4, 4]];
    if kind != 2 {
        v.push([2, 5, 5])
    }
    if next {
        v.push([2, 3 + v.len(), side]);
    }
    v
}
// Lossless on-disk delta only. Charge the complete, uncompressed state.
#[link(name = "z")]
unsafe extern "C" {
    fn compress2(dst: *mut u8, n: *mut usize, src: *const u8, len: usize, level: i32) -> i32;
    fn uncompress(dst: *mut u8, n: *mut usize, src: *const u8, len: usize) -> i32;
}
fn xor(mut b: Vec<u8>, last: &[u8]) -> Vec<u8> {
    for (x, y) in b.iter_mut().zip(last) {
        *x ^= y
    }
    b
}
pub fn pack(b: &[u8], prev: &[u8]) -> Vec<u8> {
    let delta = xor(b.to_vec(), prev);
    let mut n = delta.len() * 2 + 1024;
    let mut out = vec![0; n];
    unsafe {
        assert_eq!(
            compress2(out.as_mut_ptr(), &mut n, delta.as_ptr(), delta.len(), 1),
            0
        );
    }
    out.truncate(n);
    out
}
pub fn unpack(d: &[u8], prev: &[u8], mut n: usize) -> Vec<u8> {
    let mut v = vec![0; n];
    unsafe {
        assert_eq!(uncompress(v.as_mut_ptr(), &mut n, d.as_ptr(), d.len()), 0);
    }
    assert_eq!(n, v.len());
    xor(v, prev)
}
