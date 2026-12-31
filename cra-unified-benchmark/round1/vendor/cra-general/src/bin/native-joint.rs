//! Local small-model research probe. No official test sets or pretrained encoders.
#[path = "native_joint/adaptive.rs"]
mod adaptive;
#[path = "native_joint/planning.rs"]
mod planning;
use cra_general::{
    Tensor,
    multimodal::{Batch, Config, Decoder, Mixer},
    optim::AdamWConfig,
    rng::SplitMix64,
};
use serde_json::{Value, json};
use std::{
    fs,
    io::Write,
    path::{Path, PathBuf},
    time::Instant,
};
type Any<T> = Result<T, Box<dyn std::error::Error>>;
const B: usize = 16;
const T: usize = 16;
const D: usize = 24;
const P: usize = 196;
const DEV: usize = 320;
const STEPS: usize = 768;
struct Data {
    gain: f64,
    interleaved: bool,
    pixels: Vec<u8>,
    labels: Vec<u8>,
    train: Vec<usize>,
    dev: Vec<usize>,
    text: Vec<u8>,
    held: Vec<u8>,
}

fn shuffle<T>(xs: &mut [T], rng: &mut SplitMix64) {
    for i in (1..xs.len()).rev() {
        xs.swap(i, (rng.next_u64() % (i as u64 + 1)) as usize);
    }
}

impl Data {
    fn load(root: &Path, fresh: bool, confirm: bool) -> Any<Self> {
        let pixels = fs::read(root.join("fashion-mnist/train-images-idx3-ubyte"))?;
        let labels = fs::read(root.join("fashion-mnist/train-labels-idx1-ubyte"))?;
        if pixels.len() != 60000 * 784 + 16
            || labels.len() != 60008
            || pixels[..16] != [0, 0, 8, 3, 0, 0, 234, 96, 0, 0, 0, 28, 0, 0, 0, 28]
            || labels[..8] != [0, 0, 8, 1, 0, 0, 234, 96]
        {
            return Err("unexpected Fashion train IDX".into());
        }
        let labels = labels[8..].to_vec();
        let mut classes = Vec::new();
        for c in 0..10 {
            let mut ids: Vec<_> = (0..labels.len()).filter(|&i| labels[i] == c).collect();
            if ids.len() != 6000 {
                return Err("unbalanced training IDX".into());
            }
            shuffle(&mut ids, &mut SplitMix64::new(0x20261206 ^ c as u64));
            classes.push(ids);
        }
        let subset = |start: usize, n: usize| {
            (0..n)
                .map(|i| classes[i % 10][start + i / 10])
                .collect::<Vec<_>>()
        };
        let book = fs::read_to_string(root.join("text-eval/alice.txt"))?.replace("\r\n", "\n");
        // Keep the old character diagnostic and the final chapters out of training.
        let (_, after) = book
            .split_once("\nCHAPTER II.\n")
            .ok_or("missing training chapter")?;
        let (text, held) = after
            .split_once("\nCHAPTER XI.\n")
            .ok_or("missing dev chapter")?;
        let (held, n) = if confirm {
            let (earlier, last) = text.split_once("\nCHAPTER X.\n").ok_or("missing X")?;
            if earlier.len() < 32769 {
                return Err("text split overlap".into());
            }
            (last, 8193)
        } else if fresh {
            (
                held.split_once("\nCHAPTER XII.\n")
                    .ok_or("missing evaluation chapter")?
                    .1,
                8193,
            )
        } else {
            (held, 4097)
        };
        if text.len() < 32769 || held.len() < n {
            return Err("book too short".into());
        }
        Ok(Self {
            gain: 1.,
            interleaved: false,
            pixels,
            labels,
            train: subset(0, 1280),
            dev: if confirm {
                subset(5700, 2000)
            } else if fresh {
                subset(5500, 1600)
            } else {
                subset(5400, DEV)
            },
            text: text.as_bytes()[..32769].to_vec(),
            held: held.as_bytes()[..n].to_vec(),
        })
    }
    fn image(&self, id: usize, dst: &mut Vec<f64>) {
        let start = 16 + id * 784;
        patches(
            &self.pixels[start..start + 784],
            self.interleaved,
            self.gain,
            dst,
        );
    }
    fn vision(&self, ids: &[usize], pair: bool) -> (Batch, Vec<u8>) {
        let patches = if pair { 8 } else { 4 };
        let mut pixels = Vec::with_capacity(ids.len() * patches * P);
        let mut text = Vec::new();
        let mut targets = Vec::new();
        for (i, &id) in ids.iter().enumerate() {
            if pair {
                self.image(ids[i & !1], &mut pixels);
                self.image(ids[i | 1], &mut pixels);
                text.push(if i % 2 == 0 { b'L' } else { b'R' });
            } else {
                self.image(id, &mut pixels);
                text.push(b'?');
            }
            targets.push(b'0' + self.labels[id]);
        }
        (
            Batch {
                size: ids.len(),
                patches: Some(Tensor::from_vec(vec![ids.len(), patches, P], pixels).unwrap()),
                text,
                positions: vec![patches],
            },
            targets,
        )
    }
}

fn text_batch(source: &[u8], ids: &[usize]) -> (Batch, Vec<u8>) {
    let mut text = Vec::new();
    let mut y = Vec::new();
    for &i in ids {
        text.extend_from_slice(&source[i * T..i * T + T]);
        y.extend_from_slice(&source[i * T + 1..i * T + T + 1]);
    }
    (
        Batch {
            size: ids.len(),
            patches: None,
            text,
            positions: (0..T).collect(),
        },
        y,
    )
}

fn pairs(ids: &[usize], labels: &[u8], rng: &mut SplitMix64) -> Vec<usize> {
    let mut rows: Vec<_> = ids
        .chunks_exact(10)
        .map(|r| {
            let mut row = r.to_vec();
            shuffle(&mut row, rng);
            row
        })
        .collect();
    // Each group has all ten labels. Randomize the grouping across examples.
    for col in 0..10 {
        let mut column: Vec<_> = ids.iter().skip(col).step_by(10).copied().collect();
        shuffle(&mut column, rng);
        for (row, id) in rows.iter_mut().zip(column) {
            let j = row.iter().position(|&x| labels[x] == col as u8).unwrap();
            row[j] = id;
        }
    }
    let mut pairs: Vec<_> = rows
        .into_iter()
        .flatten()
        .collect::<Vec<_>>()
        .chunks_exact(2)
        .map(|a| [a[0], a[1]])
        .collect();
    shuffle(&mut pairs, rng);
    pairs.into_iter().flatten().collect()
}

struct Cursor {
    ids: Vec<usize>,
    pos: usize,
    rng: SplitMix64,
}
impl Cursor {
    fn new(seed: u64) -> Self {
        Self {
            ids: vec![],
            pos: 0,
            rng: SplitMix64::new(seed),
        }
    }
    fn next(&mut self, data: &Data, n: usize, kind: usize) -> &[usize] {
        if self.pos == self.ids.len() {
            self.ids = match kind {
                0 => data.train[..n].to_vec(),
                1 => pairs(&data.train[..n], &data.labels, &mut self.rng),
                _ => (0..n).collect(),
            };
            if kind != 1 {
                shuffle(&mut self.ids, &mut self.rng);
            }
            self.pos = 0;
        }
        self.pos += B;
        &self.ids[self.pos - B..self.pos]
    }
}

fn score(model: &Decoder, data: &Data) -> Any<Value> {
    let mut eval = Vec::new();
    let pair = pairs(&data.dev, &data.labels, &mut SplitMix64::new(811));
    for kind in 0..3 {
        let mut correct = Vec::new();
        let mut nll = 0.;
        let mut elapsed = 0.;
        let mut confusion = [[0usize; 11]; 10];
        let text: Vec<_> = (0..(data.held.len() - 1) / T).collect();
        let ids = match kind {
            0 => &data.dev,
            1 => &pair,
            _ => &text,
        };
        for chunk in ids.chunks_exact(B) {
            let (batch, targets) = if kind == 2 {
                text_batch(&data.held, chunk)
            } else {
                data.vision(chunk, kind == 1)
            };
            let now = Instant::now();
            let logits = model.logits(&batch)?;
            elapsed += now.elapsed().as_secs_f64();
            for (row, y) in logits.data().chunks_exact(256).zip(targets) {
                let best = (0..256).max_by(|&a, &b| row[a].total_cmp(&row[b])).unwrap();
                nll += row[best] - row[y as usize]
                    + row.iter().map(|x| (x - row[best]).exp()).sum::<f64>().ln();
                correct.push(best == y as usize);
                if kind < 2 {
                    confusion[(y - b'0') as usize][best.wrapping_sub(48).min(10)] += 1;
                }
            }
        }
        let mut result = json!({"correct":correct.iter().filter(|&&x|x).count(),"n":correct.len(),"bits":nll/(correct.len() as f64*std::f64::consts::LN_2),"ms":elapsed*1000.});
        if kind < 2 {
            let f1: f64 = (0..10)
                .map(|c| {
                    2. * confusion[c][c] as f64
                        / (confusion[c].iter().sum::<usize>()
                            + confusion.iter().map(|r| r[c]).sum::<usize>())
                            as f64
                })
                .sum::<f64>()
                / 10.;
            result["macro_f1"] = json!(f1);
            result["class_correct"] = json!((0..10).map(|c| confusion[c][c]).collect::<Vec<_>>());
        }
        if kind == 1 {
            result["both"] = json!(correct.chunks_exact(2).filter(|p| p[0] && p[1]).count());
            result["pairs"] = json!(ids.len() / 2);
        }
        eval.push(result);
    }
    Ok(json!({"image":eval[0],"pair":eval[1],"text":eval[2]}))
}

fn run(
    data: &Data,
    seed: u64,
    mixer: Mixer,
    ff: usize,
    scale: usize,
    out: Option<&Path>,
) -> Any<()> {
    let config = Config {
        mixer,
        width: D,
        ff,
        layers: 2,
        patch_width: P,
        context: 128,
    };
    let model = Decoder::new(config, seed)?;
    let params = model.parameters();
    let mut trainer = model.trainer(AdamWConfig::new(0.9, 0.98, 1e-8, 0.01, 1.)?)?;
    let mut cursors = [Cursor::new(18), Cursor::new(19), Cursor::new(20)];
    let mut elapsed = [0.; 3];
    let mut losses = [0.; 3];
    let mut curve = Vec::new();
    for step in 0..STEPS {
        let kind = step % 3;
        let n = if kind == 2 { 512 * scale } else { 320 * scale };
        let ids = cursors[kind].next(data, n, kind);
        let (batch, targets) = if kind == 2 {
            text_batch(&data.text, ids)
        } else {
            data.vision(ids, kind == 1)
        };
        let now = Instant::now();
        let loss = trainer.train(&batch, &targets, 0.003)?;
        elapsed[kind] += now.elapsed().as_secs_f64();
        losses[kind] += loss;
        if (step + 1) % 192 == 0 {
            curve.push(json!({"steps":step+1,"window_train_nll":losses.map(|x|x/64.),"dev":score(trainer.decoder(),data)?,"train_s":elapsed}));
            losses = [0.; 3];
        }
    }
    if let Some(dir) = out {
        let path = dir.join(format!(
            "{}-{ff}-{scale}-{seed}.json",
            if matches!(mixer, Mixer::Slots(_)) {
                "slots"
            } else {
                "transformer"
            }
        ));
        let encoded = trainer.decoder().to_json()?;
        let restored = Decoder::from_json(&encoded)?;
        let test = data.vision(&data.dev[..16], true).0;
        assert_eq!(trainer.decoder().logits(&test)?, restored.logits(&test)?);
        fs::File::create_new(path)?.write_all(encoded.as_bytes())?;
    }
    println!(
        "{}",
        json!({"interleaved":data.interleaved,"gain":data.gain,"config":config,"seed":seed,"params":params,"images":320*scale,"train_bytes":8192*scale+1,"curve":curve})
    );
    Ok(())
}

fn patches(raw: &[u8], interleaved: bool, gain: f64, dst: &mut Vec<f64>) {
    for y in 0..2 {
        for x in 0..2 {
            for i in 0..14 {
                for j in 0..14 {
                    let (r, c) = if interleaved {
                        (2 * i + y, 2 * j + x)
                    } else {
                        (14 * y + i, 14 * x + j)
                    };
                    let p = raw[r * 28 + c];
                    dst.push((p as f64 - 76.) / 96. * gain);
                }
            }
        }
    }
}

// Inference uses only the supplied snapshot and input, never the evaluation data.
fn infer(mut args: impl Iterator<Item = String>) -> Any<()> {
    let weights = args.next().ok_or("expected snapshot path")?;
    let (interleaved, gain) = match args.next().as_deref() {
        Some("compare") => (false, 1.),
        Some("scaled") => (false, 0.09),
        Some("interleaved") => (true, 0.09),
        _ => return Err("expected image preprocessing: compare, scaled or interleaved".into()),
    };
    let prompt = args.next().ok_or("expected byte prompt")?;
    let n: usize = args.next().ok_or("expected output length")?.parse()?;
    let model = Decoder::from_json(&fs::read_to_string(weights)?)?;
    let mut session = model.session();
    let mut count = prompt.len();
    let mut scores = Vec::new();
    let mut paths = args.peekable();
    while let Some(path) = paths.next() {
        let raw = fs::read(path)?;
        if raw.len() != 784 {
            return Err("expected a raw 28x28 u8 grayscale image".into());
        }
        let mut pixels = Vec::new();
        patches(&raw, interleaved, gain, &mut pixels);
        for (j, patch) in pixels.chunks_exact(P).enumerate() {
            if paths.peek().is_none() && prompt.is_empty() && j + 1 == pixels.len() / P {
                scores = session.patch(patch)?;
            } else {
                session.prefill_patch(patch)?;
            }
            count += 1;
        }
    }
    if count == 0
        || n == 0
        || count > model.config().context
        || n - 1 > model.config().context - count
    {
        return Err("empty input or generation outside configured context".into());
    }
    for (i, b) in prompt.bytes().enumerate() {
        if i + 1 == prompt.len() {
            scores = session.byte(b)?;
        } else {
            session.prefill_byte(b)?;
        }
    }
    let mut bytes = Vec::new();
    for i in 0..n {
        let next = (0..256)
            .max_by(|&a, &b| scores[a].total_cmp(&scores[b]))
            .unwrap() as u8;
        bytes.push(next);
        if i + 1 < n {
            scores = session.byte(next)?;
        }
    }
    println!(
        "{}",
        json!({"bytes":bytes,"text_lossy":String::from_utf8_lossy(&bytes)})
    );
    Ok(())
}

fn main() -> Any<()> {
    let mut args = std::env::args().skip(1);
    let mode = args
        .next()
        .ok_or("expected pilot, compare, scaled, interleaved, verify, confirm, paired, adaptive, adaptive-eval, lag, plan or infer")?;
    if mode == "infer" {
        return infer(args);
    }
    let root =
        PathBuf::from(std::env::var_os("HOME").ok_or("missing home")?).join(".cache/cra-vision");
    let mut data = Data::load(
        &root,
        mode == "verify",
        matches!(mode.as_str(), "adaptive-eval" | "plan"),
    )?;
    let out = args.next().map(PathBuf::from);
    if mode == "lag" {
        data.interleaved = true;
        data.gain = 0.09;
        let lag = |window, heads, slots| Mixer::Lag {
            window,
            heads,
            slots,
        };
        let arms = [
            Mixer::Transformer(3),
            Mixer::Slots(4),
            Mixer::Adaptive(4),
            lag(4, 2, 0),
            lag(8, 1, 0),
            lag(8, 2, 0),
            lag(8, 3, 0),
            lag(4, 2, 4),
        ];
        for scale in [2, 4] {
            for (i, seed) in [11, 23, 42].into_iter().enumerate() {
                for j in 0..arms.len() {
                    run(&data, seed, arms[(i + j) % arms.len()], 48, scale, None)?;
                }
            }
        }
        return Ok(());
    }
    if mode == "plan" {
        data.interleaved = true;
        data.gain = 0.09;
        return planning::probe(&data, &out.ok_or("expected adaptive model directory")?);
    }
    if mode == "adaptive" || mode == "adaptive-eval" {
        data.interleaved = true;
        data.gain = 0.09;
        return adaptive::probe(
            &mut data,
            &out.ok_or("expected checkpoint directory")?,
            mode == "adaptive",
        );
    }
    if mode == "paired" {
        data.interleaved = true;
        data.gain = 0.09;
        return paired(
            &data,
            &out.ok_or("expected confirmation checkpoint directory")?,
        );
    }
    if mode == "confirm" {
        let dir = out.ok_or("expected new checkpoint directory")?;
        return confirm(&root, &mut data, &dir);
    }
    if mode == "verify" {
        let first = out.ok_or("expected compare and scaled checkpoint directories")?;
        let second = PathBuf::from(args.next().ok_or("expected scaled checkpoint directory")?);
        let mut dirs = vec![(first, 1., false), (second, 0.09, false)];
        if let Some(path) = args.next() {
            dirs.push((PathBuf::from(path), 0.09, true));
        }
        return verify(&mut data, &dirs);
    }
    if !matches!(
        mode.as_str(),
        "pilot" | "compare" | "scaled" | "interleaved"
    ) {
        return Err(
            "expected pilot, compare, scaled, interleaved, verify, confirm, paired, adaptive, adaptive-eval, lag, plan or infer".into(),
        );
    }
    if let Some(dir) = &out {
        fs::create_dir(dir)?;
    }
    let arms = [
        (Mixer::Slots(4), 48),
        (Mixer::Transformer(3), 48),
        (Mixer::Slots(4), 68),
    ];
    match mode.as_str() {
        "pilot" => {
            for (arm, ff) in arms {
                run(&data, 7, arm, ff, 4, out.as_deref())?;
            }
        }
        "compare" | "scaled" | "interleaved" => {
            data.interleaved = mode == "interleaved";
            if mode != "compare" {
                data.gain = 0.09;
            }
            for scale in [1, 4] {
                for (idx, seed) in [11, 23, 42].into_iter().enumerate() {
                    for i in 0..3 {
                        let (arm, ff) = arms[(i + idx) % 3];
                        run(&data, seed, arm, ff, scale, out.as_deref())?;
                    }
                }
            }
        }
        _ => return Err("expected pilot or compare".into()),
    }
    Ok(())
}

// Validate the online state against complete causal prefill before timing.
// Replay identical byte streams for every model (no stochastic decoding).
fn stream_profile(model: &Decoder, data: &Data, t: usize) -> Any<Value> {
    let bytes = &data.held[..t];
    let batch = Batch {
        size: 1,
        patches: None,
        text: bytes.to_vec(),
        positions: (0..t).collect(),
    };
    let expected = model.logits(&batch)?;
    let mut cache = model.session();
    let mut diff = 0.0f64;
    for (&token, row) in bytes.iter().zip(expected.data().chunks_exact(256)) {
        for (&a, b) in row.iter().zip(cache.byte(token)?) {
            diff = diff.max((a - b).abs());
        }
    }
    if diff > 1e-10 {
        return Err("stream parity failed".into());
    }
    let mut timings = Vec::new();
    for _ in 0..9 {
        let mut run = model.session();
        let now = Instant::now();
        for &token in bytes {
            std::hint::black_box(run.byte(token)?);
        }
        timings.push(now.elapsed().as_secs_f64() * 1e6 / t as f64);
    }
    timings.sort_by(f64::total_cmp);
    Ok(
        json!({"tokens":t,"cache_bytes":cache.cached_scalars()*8,"max_error":diff,"median_us_per_byte":timings[4]}),
    )
}

fn verify(data: &mut Data, dirs: &[(PathBuf, f64, bool)]) -> Any<()> {
    let variants = [("slots", 48), ("transformer", 48), ("slots", 68)];
    for (dir, gain, interleaved) in dirs {
        data.gain = *gain;
        data.interleaved = *interleaved;
        for scale in [1, 4] {
            for (idx, seed) in [11, 23, 42].into_iter().enumerate() {
                for j in 0..3 {
                    let (arm, ff) = variants[(j + idx) % 3];
                    let path = dir.join(format!("{arm}-{ff}-{scale}-{seed}.json"));
                    let model = Decoder::from_json(&fs::read_to_string(path)?)?;
                    if (model.config().mixer, model.config().ff)
                        != (
                            if arm == "slots" {
                                Mixer::Slots(4)
                            } else {
                                Mixer::Transformer(3)
                            },
                            ff,
                        )
                    {
                        return Err("unexpected checkpoint configuration".into());
                    }
                    let eval = score(&model, data)?;
                    let profile = [16, 64, 128]
                        .into_iter()
                        .map(|t| stream_profile(&model, data, t))
                        .collect::<Any<Vec<_>>>()?;
                    println!(
                        "{}",
                        json!({"interleaved":interleaved,"arm":arm,"seed":seed,"ff":ff,"gain":gain,"images":scale*320,"params":model.parameters(),"eval":eval,"stream":profile})
                    );
                }
            }
        }
    }
    Ok(())
}

fn confirm(root: &Path, data: &mut Data, dir: &Path) -> Any<()> {
    fs::create_dir(dir)?;
    data.interleaved = true;
    data.gain = 0.09;
    let arms = [
        (Mixer::Slots(4), "slots"),
        (Mixer::Transformer(3), "transformer"),
    ];
    let seeds = [101, 211, 307, 401];
    for scale in [2, 4] {
        for (i, seed) in seeds.into_iter().enumerate() {
            for j in 0..2 {
                let (arm, _) = arms[(i + j) % 2];
                run(data, seed, arm, 48, scale, Some(dir))?;
            }
        }
    }
    let mut check = Data::load(root, false, true)?;
    check.interleaved = true;
    check.gain = 0.09;
    for scale in [2, 4] {
        for (i, seed) in seeds.into_iter().enumerate() {
            for j in 0..2 {
                let (mode, name) = arms[(i + j) % 2];
                let path = dir.join(format!("{name}-48-{scale}-{seed}.json"));
                let model = Decoder::from_json(&fs::read_to_string(path)?)?;
                assert_eq!(model.config().mixer, mode);
                let metrics = score(&model, &check)?;
                let profile = [16, 64, 128]
                    .into_iter()
                    .map(|t| stream_profile(&model, &check, t))
                    .collect::<Any<Vec<_>>>()?;
                println!(
                    "{}",
                    json!({"arm":name,"seed":seed,"images":scale*320,"eval":metrics,"stream":profile})
                );
            }
        }
    }
    Ok(())
}

// Follow-up timing control. Both models consume the very same batch in
// alternated execution order. Verify every final weight before reporting.
fn paired(data: &Data, dir: &Path) -> Any<()> {
    for (index, seed) in [101, 211, 307, 401].into_iter().enumerate() {
        let make = |mixer| {
            Decoder::new(
                Config {
                    mixer,
                    width: D,
                    ff: 48,
                    layers: 2,
                    patch_width: P,
                    context: 128,
                },
                seed,
            )?
            .trainer(AdamWConfig::new(0.9, 0.98, 1e-8, 0.01, 1.)?)
        };
        let mut trainers = [make(Mixer::Slots(4))?, make(Mixer::Transformer(3))?];
        let mut cursors = [Cursor::new(18), Cursor::new(19), Cursor::new(20)];
        let mut times = [[0.; 3]; 2];
        for step in 0..STEPS {
            let kind = step % 3;
            let ids = cursors[kind].next(data, if kind == 2 { 2048 } else { 1280 }, kind);
            let (batch, labels) = if kind == 2 {
                text_batch(&data.text, ids)
            } else {
                data.vision(ids, kind == 1)
            };
            for j in 0..2 {
                let a = (step + index + j) % 2;
                let now = Instant::now();
                trainers[a].train(&batch, &labels, 0.003)?;
                times[a][kind] += now.elapsed().as_secs_f64();
            }
        }
        for (a, arm) in ["slots", "transformer"].iter().enumerate() {
            let expected = fs::read_to_string(dir.join(format!("{arm}-48-4-{seed}.json")))?;
            if trainers[a].decoder().to_json()? != expected {
                return Err("paired final weights differ".into());
            }
        }
        println!(
            "{}",
            json!({"seed":seed,"slots":times[0],"transformer":times[1],"identical_weights":true})
        );
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn both_layouts_preserve_every_pixel() {
        for flag in [false, true] {
            let indices: Vec<usize> = (0..784).collect();
            let mut recovered = vec![0usize; 784];
            for shift in [0, 8] {
                let raw: Vec<_> = indices.iter().map(|i| (i >> shift) as u8).collect();
                let mut values = Vec::new();
                patches(&raw, flag, 0.09, &mut values);
                assert_eq!(values.len(), 784);
                for (id, x) in recovered.iter_mut().zip(values) {
                    *id |= (((x / 0.09 * 96. + 76.).round()) as usize) << shift;
                }
            }
            assert_eq!(recovered[1], if flag { 2 } else { 1 });
            recovered.sort_unstable();
            assert_eq!(indices, recovered);
        }
    }

    #[test]
    fn pair_sampler_uses_each_image_once_for_each_side_query_pair() {
        let ids: Vec<_> = (0..320).collect();
        let labels: Vec<_> = ids.iter().map(|&i| (i % 10) as u8).collect();
        let mut sampled = pairs(&ids, &labels, &mut SplitMix64::new(5));
        for p in sampled.chunks_exact(2) {
            assert_ne!(labels[p[0]], labels[p[1]]);
        }
        sampled.sort_unstable();
        assert_eq!(sampled, ids);
    }
}
