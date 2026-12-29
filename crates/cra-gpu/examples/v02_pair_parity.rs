//! Offline SM80 diagnostic; reads only the fixed binary fixture schema.
#[cfg(unix)]
mod unix {
    use cra_gpu::Device;
    use cra_gpu::v02_probe::{Operands, evaluate};
    use std::{env, error::Error, ffi::CString, fs, path::Path};
    type Result<T> = std::result::Result<T, Box<dyn Error>>;

    fn words(dir: &Path, name: &str, count: usize) -> Result<Vec<u32>> {
        let p = dir.join(format!("{name}.bin"));
        if fs::metadata(&p)?.len() != 4 * count as u64 {
            return Err(format!("invalid {name} extent").into());
        }
        let bytes = fs::read(p)?;
        if bytes.len() != 4 * count {
            return Err("fixture changed".into());
        }
        Ok(bytes
            .chunks_exact(4)
            .map(|v| u32::from_le_bytes(v.try_into().expect("4 bytes")))
            .collect())
    }
    fn floats(dir: &Path, name: &str, count: usize) -> Result<Vec<f32>> {
        Ok(words(dir, name, count)?
            .into_iter()
            .map(f32::from_bits)
            .collect())
    }
    fn compare(name: &str, expected: &[u32], actual: &[u32], floating: bool) -> Result<bool> {
        if expected.len() != actual.len() || expected.is_empty() {
            return Err("invalid comparison".into());
        }
        let mut mismatch = 0;
        let mut first = None;
        let mut linf = 0f64;
        for (i, (&a, &b)) in expected.iter().zip(actual).enumerate() {
            if floating {
                let (x, y) = (f32::from_bits(a), f32::from_bits(b));
                if !x.is_finite() || !y.is_finite() {
                    return Err(format!("nonfinite {name}[{i}]").into());
                }
                linf = linf.max((f64::from(x) - f64::from(y)).abs());
            }
            if a != b {
                mismatch += 1;
                if first.is_none() {
                    first = Some((i, a, b));
                }
            }
        }
        let first = first.map_or_else(
            || "null".to_owned(),
            |(i, a, b)| {
                format!(
                    "{{\"index\":{i},\"expected_bits\":\"{a:08x}\",\"actual_bits\":\"{b:08x}\"}}"
                )
            },
        );
        println!(
            "{{\"field\":\"{name}\",\"elements\":{},\"mismatches\":{mismatch},\"linf\":{linf},\"first\":{first}}}",
            expected.len()
        );
        Ok(mismatch == 0)
    }
    pub fn run() -> Result<bool> {
        let args: Vec<_> = env::args_os().skip(1).collect();
        if args.len() != 3 {
            return Err("usage: v02_pair_parity FIXTURE_ROUND PAIR_PTX V02_PTX".into());
        }
        if env::var("CUDA_VISIBLE_DEVICES")?.as_str() != "GPU-8ba53e92-b92f-2e9a-b991-a2d8ed3d36c6"
        {
            return Err("expected the fenced experiment GPU".into());
        }
        let dir = Path::new(&args[0]);
        let bytes = fs::metadata(dir.join("q.bin"))?.len();
        if bytes == 0 || bytes % (32 * 4) != 0 || bytes > 64 * 32 * 4 {
            return Err("invalid query extent".into());
        }
        let rows = (bytes / (32 * 4)) as usize;
        let q = floats(dir, "q", rows * 32)?;
        let l = floats(dir, "left", rows * 96)?;
        let r = floats(dir, "right", rows * 96)?;
        let w = floats(dir, "w", 64 * 160)?;
        let cot = floats(dir, "up", rows * 64)?;
        if !cot.iter().any(|&v| v != 0.) {
            return Err("zero cotangent".into());
        }
        let device = Device::open_with_budget(0, 16 << 20)?;
        let pair = CString::new(fs::read(&args[1])?)?;
        let read = CString::new(fs::read(&args[2])?)?;
        // SAFETY: the caller supplies freshly compiled and hash-recorded project PTX.
        let out = unsafe {
            evaluate(
                &device,
                &pair,
                &read,
                &Operands {
                    rows,
                    query: &q,
                    left: &l,
                    right: &r,
                    weight: &w,
                    cotangent: &cot,
                },
            )
        }?;
        let ledger: Vec<_> = out.pairs.into_iter().map(|x| x as u32).collect();
        let mut exact = compare("pairs", &words(dir, "pairs", rows * 32)?, &ledger, false)?;
        for (name, values) in [
            ("prob", out.probabilities),
            ("read", out.output),
            ("dq", out.d_query),
            ("dl", out.d_left),
            ("dr", out.d_right),
            ("dw", out.d_weight),
        ] {
            let got: Vec<_> = values.into_iter().map(f32::to_bits).collect();
            exact &= compare(name, &words(dir, name, got.len())?, &got, true)?;
        }
        println!(
            "{{\"strict\":{exact},\"rows\":{rows},\"explicit_peak_bytes\":{}}}",
            device.peak_explicit_bytes()
        );
        Ok(exact)
    }
    #[cfg(test)]
    mod tests {
        use super::*;
        #[test]
        fn comparator_rejects_signed_zero_nonfinite_and_truncation() {
            assert!(!compare("x", &[0], &[(-0f32).to_bits()], true).unwrap());
            assert!(compare("x", &[0], &[], true).is_err());
            assert!(compare("x", &[0], &[f32::NAN.to_bits()], true).is_err());
            assert!(compare("ids", &[u32::MAX], &[u32::MAX], false).unwrap());
        }
    }
}
#[cfg(unix)]
fn main() {
    match unix::run() {
        Ok(true) => (),
        Ok(false) => std::process::exit(3),
        Err(e) => {
            eprintln!("{e}");
            std::process::exit(1);
        }
    }
}
#[cfg(not(unix))]
fn main() {
    panic!("requires Linux A100");
}
