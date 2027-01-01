//! Transport and the hardware audit counter. No generators or model helpers.
use sha2::{Digest, Sha256};
use std::{io::Write, path::Path};
pub type Any<T> = Result<T, Box<dyn std::error::Error>>;
pub fn put(path: impl AsRef<Path>, b: &[u8]) -> Any<()> {
    let mut f = std::fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(path)?;
    f.write_all(b)?;
    Ok(())
}
pub fn hash(b: &[u8]) -> String {
    format!("{:x}", Sha256::digest(b))
}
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
        assert!(a[31] > 0);
        [a[31], a[32], a[30], a[33]]
    }
    #[cfg(not(target_os = "macos"))]
    panic!("hardware budget requires macOS")
}
pub fn resident() -> u64 {
    let mut u = std::mem::MaybeUninit::<libc::rusage>::zeroed();
    unsafe {
        assert_eq!(libc::getrusage(libc::RUSAGE_SELF, u.as_mut_ptr()), 0);
        u.assume_init().ru_maxrss as u64
    }
}
pub use cra_general::train::native::discover;

use cra_general::lm::{
    port_cell::{V, events},
    working::EventBatch,
};
pub const ROWS: usize = 16;
pub fn batch(n: usize, bytes: &[u8]) -> Any<EventBatch> {
    assert!(
        (1..=64).contains(&n)
            && !bytes.is_empty()
            && bytes.len() % n == 0
            && bytes.iter().all(|&x| (x as usize) < V)
    );
    let rows = bytes
        .chunks_exact(n)
        .map(|q| q.iter().map(|&c| c as usize).collect())
        .collect::<Vec<Vec<_>>>();
    Ok(events(&rows)?)
}
pub fn batches(mut x: &[u8]) -> Any<Vec<EventBatch>> {
    let mut out = Vec::new();
    while !x.is_empty() {
        let n = x[0] as usize;
        out.push(batch(n, &x[1..1 + ROWS * n])?);
        x = &x[1 + ROWS * n..];
    }
    Ok(out)
}
#[derive(Default, Clone, Copy, serde::Serialize)]
pub struct Cost {
    pub inst: u64,
    pub cycles: u64,
    pub time_ns: u64,
    pub peak: u64,
    pub billed: u64,
}
impl Cost {
    pub fn measure<T>(&mut self, f: impl FnOnce() -> T) -> T {
        let t = std::time::Instant::now();
        let a = meter();
        let x = f();
        let b = meter();
        self.time_ns += t.elapsed().as_nanos() as u64;
        self.inst += b[0] - a[0];
        self.cycles += b[1] - a[1];
        self.peak = self.peak.max(b[2]);
        self.billed += b[3].saturating_sub(a[3]);
        x
    }
}
pub mod transformer;
