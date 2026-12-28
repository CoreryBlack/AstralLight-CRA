//! Exact partial training of core.write_delta.weight for the V3 one-round
//! profile. The frozen read, gate, and projection factors are sufficient for
//! every step. Softmax and the four slot states are recomputed at each step.
use super::*;
use std::io::{BufRead, BufReader, Read};
use std::process::{Child, ChildStdin, ChildStdout, Command, Stdio};
pub const MATRIX: &str = "core.write_delta.weight";
pub const P: usize = 32 * 32;
const ROW: usize = 394;
pub type Row = [f64; ROW];
fn transposed(a: &[f64], v: &[f64]) -> [f64; 32] {
    std::array::from_fn(|k| v.iter().enumerate().map(|(j, &r)| a[j * 32 + k] * r).sum())
}
pub fn cache(m: &GeneralCraLm, ds: &[Sample]) -> Fallible<Vec<Row>> {
    if ds.is_empty() || ds.len() > 100_000 {
        return Err("unsupported batch size".into());
    }
    let w = |s: &str| m.weights().tensor(s).unwrap().data();
    let head = w("lm_head.weight");
    let diff: [f64; 32] = std::array::from_fn(|i| head[10 * 32 + i] - head[11 * 32 + i]);
    let readout = transposed(w("core.output.weight"), &diff);
    let state = transposed(w("core.state_payload.weight"), &readout);
    let mut out = Vec::with_capacity(ds.len());
    for chunk in ds.chunks(64) {
        let qs: Vec<_> = chunk.iter().map(|v| v.0).collect();
        let f = trace(m, &qs)?;
        let node = |s: &str| f.value(s).unwrap().data();
        for (b, ((_, z), gold)) in chunk.iter().enumerate() {
            let t = 3 * b + 2;
            let active = 2 * b + 1;
            let x = &node("clean_inputs")[32 * t..32 * t + 32];
            let query: Vec<_> = w("core.pool_query.weight")
                .chunks_exact(32)
                .map(|row| dot(row, x) / (32f64).sqrt())
                .collect();
            let pool = transposed(w("core.pool_state.weight"), &query);
            let mut row = [0.; ROW];
            let mut mix = 0.;
            for j in 0..4 {
                let off = (4 * t + j) * 32;
                let prev = &node("core.slot_state")[off..off + 32];
                let read = &node("core.read")[off..off + 32];
                let l = (active * 4 + j) * 32;
                let candidate = &node("core.candidate_state")[l..l + 32];
                let payload = &node("core.payload")[l..l + 32];
                row[384 + j] = dot(candidate, &pool);
                row[388 + j] = dot(payload, &readout);
                mix += node("core.pool_weights")[active * 4 + j] * row[388 + j];
                for i in 0..32 {
                    let g = &w("core.write_gate.weight")[96 * i..96 * i + 96];
                    let u = dot(x, &g[..32])
                        + dot(prev, &g[32..64])
                        + dot(read, &g[64..])
                        + w("core.write_gate.bias")[i];
                    let gate = 1. / (1. + (-u).exp());
                    row[j * 32 + i] = read[i];
                    row[128 + j * 32 + i] = pool[i] * gate;
                    row[256 + j * 32 + i] = state[i] * gate;
                }
            }
            row[392] = score(&f.logits().data()[b * 3 * V..]) - mix - (*gold - *z) as f64 / SCALE;
            row[393] = 1. / ds.len() as f64;
            if row.iter().any(|v| !v.is_finite()) {
                return Err("invalid prefix cache".into());
            }
            out.push(row);
        }
    }
    Ok(out)
}
pub fn adjusted(m: &GeneralCraLm, step: &[f64]) -> GeneralCraLm {
    let mut out = m.clone();
    add(
        out.weights_mut().tensor_mut(MATRIX).unwrap().data_mut(),
        1.,
        step,
    );
    out
}
pub fn cpu(rows: &[Row], step: &[f64]) -> Objective {
    let mut grad = vec![0.; P];
    let mut loss = 0.;
    for r in rows {
        let mut values = [0.; 4];
        let mut scores = [0.; 4];
        for j in 0..4 {
            let l = j * 32;
            let x = &r[l..l + 32];
            scores[j] = r[384 + j];
            values[j] = r[388 + j];
            for (i, w) in step.chunks_exact(32).enumerate() {
                let d = dot(w, x);
                scores[j] += r[128 + l + i] * d;
                values[j] += r[256 + l + i] * d;
            }
        }
        let max = scores.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let mass = scores.map(|s| (s - max).exp());
        let sum = mass.iter().sum::<f64>();
        let y = dot(&values, &mass) / sum;
        let e = y + r[392];
        loss += 0.5 * e * e * r[393];
        for j in 0..4 {
            let l = j * 32;
            let coeff = e * r[393] * mass[j] / sum;
            for (i, w) in grad.chunks_exact_mut(32).enumerate() {
                let d = coeff * (r[256 + l + i] + (values[j] - y) * r[128 + l + i]);
                add(w, d, &r[l..l + 32]);
            }
        }
    }
    Objective { grad, loss }
}
pub struct Metal {
    child: Child,
    write: Option<ChildStdin>,
    read: BufReader<ChildStdout>,
    buf: Vec<u8>,
    pub device: String,
    pub gpu_secs: f64,
    pub calls: usize,
}
impl Metal {
    pub fn new(data: &[Row]) -> Fallible<Self> {
        let bin = std::env::current_exe()?.with_file_name("primary_four_metal");
        let path = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("examples/primary_four/internal/shared/residual/paths/fit.metal");
        let mut child = Command::new(bin)
            .arg(path)
            .arg(data.len().to_string())
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .spawn()?;
        let write = child.stdin.take();
        let read = BufReader::new(child.stdout.take().unwrap());
        let mut m = Self {
            child,
            write,
            read,
            buf: vec![0; 4 * (P + data.len())],
            device: String::new(),
            gpu_secs: 0.,
            calls: 0,
        };
        let bytes: Vec<u8> = data
            .iter()
            .flatten()
            .flat_map(|&v| (v as f32).to_le_bytes())
            .collect();
        m.write.as_mut().unwrap().write_all(&bytes)?;
        m.read.read_line(&mut m.device)?;
        m.device = m.device.trim().to_owned();
        if m.device.is_empty() {
            return Err("Metal unavailable".into());
        }
        Ok(m)
    }
    pub fn eval(&mut self, step: &[f64]) -> Fallible<Objective> {
        if step.len() != P {
            return Err("wrong Metal update shape".into());
        }
        let mut send = [0u8; P * 4];
        for (a, &v) in send.chunks_exact_mut(4).zip(step) {
            a.copy_from_slice(&(v as f32).to_le_bytes());
        }
        self.write.as_mut().unwrap().write_all(&send)?;
        let mut time = [0u8; 8];
        self.read.read_exact(&mut time)?;
        self.gpu_secs += f64::from_le_bytes(time);
        self.calls += 1;
        self.read.read_exact(&mut self.buf)?;
        let mut data = self
            .buf
            .chunks_exact(4)
            .map(|v| f32::from_le_bytes(v.try_into().unwrap()) as f64);
        let grad: Vec<_> = data.by_ref().take(P).collect();
        let loss: f64 = data.sum();
        if !loss.is_finite() || grad.iter().any(|v| !v.is_finite()) {
            return Err("nonfinite Metal".into());
        }
        Ok(Objective { grad, loss })
    }
}
impl Drop for Metal {
    fn drop(&mut self) {
        drop(self.write.take());
        let _ = self.child.wait();
    }
}
pub fn compare(native: &Objective, fast: &Objective) -> serde_json::Value {
    let diff: Vec<_> = native
        .grad
        .iter()
        .zip(&fast.grad)
        .map(|(a, b)| a - b)
        .collect();
    let rel = (dot(&diff, &diff) / dot(&native.grad, &native.grad).max(1e-24)).sqrt();
    let abs = diff.iter().map(|v| v.abs()).fold(0., f64::max);
    json!({"relative_l2":rel,"max_abs":abs,"loss_delta":(native.loss-fast.loss).abs()})
}
pub fn bench(t: &Trainer) -> Fallible<()> {
    let (ds, _) = dataset(t.model(), true, 1)?;
    let clk = Instant::now();
    let rows = cache(t.model(), &ds)?;
    let cache_s = clk.elapsed().as_secs_f64();
    let clk = Instant::now();
    let mut gpu = Metal::new(&rows)?;
    let init_s = clk.elapsed().as_secs_f64();
    let mut rng = SplitMix64::new(12);
    let mut report = vec![];
    let mut probes = vec![];
    for amp in [0., 0.002, 0.02] {
        let step: Vec<_> = (0..P).map(|_| amp * (2. * rng.unit() - 1.)).collect();
        let m = adjusted(t.model(), &step);
        let start = Instant::now();
        let mut reference = objective(&m, &ds)?;
        let full_s = start.elapsed().as_secs_f64();
        let offset: usize = m
            .weights()
            .iter()
            .take_while(|(name, _)| name.as_str() != MATRIX)
            .map(|(_, w)| w.numel())
            .sum();
        reference.grad = reference.grad[offset..offset + P].to_vec();
        let reduced = compare(&reference, &cpu(&rows, &step));
        let device = compare(&reference, &gpu.eval(&step)?);
        report.push(json!({"amplitude":amp,"loss":reference.loss,"full_tape_s":full_s,"rust":reduced,"metal":device}));
        probes.push(step);
    }
    let mut timings = vec![];
    for _ in 0..5 {
        let start = Instant::now();
        for j in 0..30 {
            std::hint::black_box(cpu(&rows, &probes[j % 3]));
        }
        let cpu_s = start.elapsed().as_secs_f64() / 30.;
        let start = Instant::now();
        let before = gpu.gpu_secs;
        for j in 0..30 {
            std::hint::black_box(gpu.eval(&probes[j % 3])?);
        }
        let wall = start.elapsed().as_secs_f64() / 30.;
        timings.push(json!({"cpu_s":cpu_s,"metal_wall_s":wall,"gpu_s":(gpu.gpu_secs-before)/30.,"speedup":cpu_s/wall}));
    }
    println!(
        "{}",
        json!({"device":gpu.device,"cache_s":cache_s,"init_s":init_s,"n":ds.len(),"parity":report,"times":timings})
    );
    for probe in report {
        for backend in ["rust", "metal"] {
            if probe[backend]["relative_l2"].as_f64().unwrap() > 0.0001
                || probe[backend]["loss_delta"].as_f64().unwrap() > 1e-6
            {
                return Err("parity failed".into());
            }
        }
    }
    Ok(())
}
