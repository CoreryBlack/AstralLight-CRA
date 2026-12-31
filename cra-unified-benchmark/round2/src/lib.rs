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
