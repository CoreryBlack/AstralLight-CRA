//! Task sampling and encoding shared by every model in a comparison.
use super::{
    Any,
    books::Books,
    weather::{HEIGHT, WIDTH, Weather},
};
use cra_general::{Tensor, multimodal::Batch, rng::SplitMix64};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::{collections::BTreeSet, fs, path::Path};

pub const PATCH: usize = 196;
pub const WEATHER_BYTES: &[u8] = b"rsfcop";
pub const FASHION_BYTES: &[u8; 10] = b"0123456789";

#[derive(Clone, Copy, Debug, PartialEq, Eq, Deserialize, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Split {
    Dev,
    Confirm,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Ord, PartialOrd, Deserialize, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Kind {
    Fashion,
    Pair,
    English,
    Chinese,
    Weather,
    Name,
    Choose,
    WeatherName,
    Lookup,
    Compose,
    Code,
    Bind,
    Legend,
    PairBind,
    WeatherBind,
    Draw,
    CodeChain,
    WeatherChain,
    Spell,
    Sky,
    Tell,
    Locate,
}

impl Kind {
    pub fn source(self) -> Self {
        match self {
            Self::Name => Self::Fashion,
            Self::Choose | Self::Tell => Self::Pair,
            Self::WeatherName => Self::Weather,
            other => other,
        }
    }
    pub fn symbolic(self) -> bool {
        matches!(
            self,
            Self::Lookup | Self::Compose | Self::Code | Self::Legend
        ) || self.binding()
            || self.chain()
    }
    pub fn binding(self) -> bool {
        matches!(
            self,
            Self::Bind | Self::PairBind | Self::WeatherBind | Self::WeatherChain
        )
    }
    pub fn chain(self) -> bool {
        matches!(self, Self::CodeChain | Self::WeatherChain)
    }
    pub fn four(self) -> bool {
        self.chain() || matches!(self, Self::PairBind | Self::Locate)
    }
    pub fn paired(self) -> bool {
        self.visual_pair() || self.binding() || self.chain()
    }
    pub fn visual_pair(self) -> bool {
        self.source() == Self::Pair || self == Self::Locate
    }
    pub fn raster(self) -> bool {
        matches!(self, Self::Draw | Self::Sky)
    }
    pub fn named(self) -> bool {
        self == Self::Spell || self != self.source()
    }
    pub fn outputs(self) -> usize {
        if self.named() { super::names::SIZE } else { 1 }
    }
    pub fn text(self) -> bool {
        matches!(self, Self::English | Self::Chinese)
    }
    pub fn classes(self) -> &'static [u8] {
        match self.source() {
            Self::Fashion | Self::Pair | Self::Spell => FASHION_BYTES,
            Self::Weather => WEATHER_BYTES,
            Self::Locate => b"<>",
            Self::Lookup | Self::Compose => super::associations::VALUES,
            Self::Code | Self::Bind | Self::PairBind | Self::CodeChain | Self::WeatherChain => {
                super::binding::VALUES
            }
            Self::Legend | Self::WeatherBind => FASHION_BYTES,
            _ => &[],
        }
    }
    pub fn name(self) -> &'static str {
        match self {
            Self::Fashion => "fashion",
            Self::Pair => "pair",
            Self::English => "english",
            Self::Chinese => "chinese",
            Self::Weather => "weather",
            Self::Name => "name",
            Self::Choose => "choose",
            Self::WeatherName => "weather_name",
            Self::Lookup => "lookup",
            Self::Compose => "compose",
            Self::Code => "code",
            Self::Bind => "bind",
            Self::PairBind => "pair_bind",
            Self::Legend => "legend",
            Self::WeatherBind => "weather_bind",
            Self::Draw => "draw",
            Self::CodeChain => "code_chain",
            Self::WeatherChain => "weather_chain",
            Self::Spell => "spell",
            Self::Sky => "sky",
            Self::Tell => "tell",
            Self::Locate => "locate",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Deserialize, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Layout {
    Cells,
    Interleaved,
    Mean,
    Haar,
    Texture,
    Directional,
    Two,
    Quadrants,
}

impl Layout {
    pub fn tokens(self) -> usize {
        match self {
            Self::Cells | Self::Mean | Self::Haar | Self::Texture | Self::Directional => 1,
            Self::Two => 2,
            Self::Interleaved | Self::Quadrants => 4,
        }
    }
}

#[derive(Clone, Copy, Debug, Default, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum PairView {
    #[default]
    Independent,
    Swap,
    Cross,
}
impl PairView {
    fn size(self) -> usize {
        match self {
            Self::Independent => 2,
            Self::Swap => 4,
            Self::Cross => 8,
        }
    }
    pub fn links(self, k: Kind, n: usize) -> Vec<(usize, usize)> {
        if k.source() != Kind::Pair || self == Self::Independent {
            return vec![];
        }
        let links: &[(usize, usize)] = match self {
            Self::Swap => &[(0, 3), (1, 2)],
            Self::Cross => &[(0, 2), (1, 7), (3, 5), (4, 6)],
            Self::Independent => unreachable!(),
        };
        let mut result = Vec::new();
        for base in (0..n).step_by(self.size()) {
            for &(a, b) in links {
                for byte in 0..k.outputs() {
                    result.push((
                        (base + a) * k.outputs() + byte,
                        (base + b) * k.outputs() + byte,
                    ));
                }
            }
        }
        result
    }
    fn training(self, ids: &[usize], rng: &mut SplitMix64) -> Vec<usize> {
        let base = pairs(ids, false, rng);
        if self == Self::Independent {
            return base;
        }
        let mut expanded = Vec::new();
        let mut category = vec![0; 1 + ids.iter().max().unwrap()];
        for (i, &id) in ids.iter().enumerate() {
            category[id] = i % 10;
        }
        let mut pick = |limit| rng.next_u64() as usize % limit;
        for pair in base.chunks_exact(2) {
            let (a, b) = (pair[0], pair[1]);
            if self == Self::Swap {
                expanded.extend([a, b, b, a]);
            } else {
                // Construct a rectangle entirely inside training support.
                // Each row and column changes only the unqueried image.
                let a_class = category[a];
                let b_class = category[b];
                let ok = |left: usize, right: usize| (3..=7).contains(&((right + 10 - left) % 10));
                let mut choices = Vec::new();
                for c in 0..10 {
                    for d in 0..10 {
                        if c != a_class
                            && d != b_class
                            && ok(a_class, d)
                            && ok(c, d)
                            && ok(c, b_class)
                        {
                            choices.push((c, d));
                        }
                    }
                }
                let (c, d) = choices[pick(choices.len())];
                let c = ids[pick(ids.len() / 10) * 10 + c];
                let d = ids[pick(ids.len() / 10) * 10 + d];
                expanded.extend([a, b, a, d, c, d, c, b]);
            }
        }
        expanded
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Rgb {
    /// Area downsampling with RGB channels.
    #[default]
    Pixels,
    /// Coarse Haar detail from four area-averaged subcells.
    Haar,
    /// Mean absolute fine-scale Haar detail within the same region.
    Texture,
    /// Preserve the sign of the difference between diagonal magnitudes.
    Directional,
    /// Luma and two scaled color differences, then the same texture bands.
    Opponent,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct World {
    pub tasks: Vec<Kind>,
    /// Extra assessments never produce a training cursor, loss or gradient.
    pub eval_only: Vec<Kind>,
    /// Extra evaluation-only layouts for unseen compositions.
    pub chain_stress: bool,
    pub batch: usize,
    pub text_batch: usize,
    pub facts: usize,
    pub episodes: usize,
    pub text_span: usize,
    pub text_bytes: usize,
    pub eval_bytes: usize,
    pub fashion_images: usize,
    /// Exclude these classes only from visual rule supervision. If set,
    /// score that task only on the specified classes at evaluation.
    pub bind_transfer: Vec<u8>,
    /// Parity of the five classes absent from location supervision.
    pub locate_holdout: u8,
    /// Data-rich control; the evaluation queries remain the same.
    pub locate_all: bool,
    pub fashion_layout: Layout,
    pub patch_samples: usize,
    pub raster: super::raster::Raster,
    pub pair_view: PairView,
    pub role: super::names::Role,
    pub fashion_gain: f64,
    pub shift: usize,
    pub flip: bool,
    pub weather_per_class: usize,
    pub weather_tokens: usize,
    pub weather_gain: f64,
    pub weather_tiles: bool,
    pub weather_flip: bool,
    pub weather_balance: f64,
    pub weather_natural_dev: bool,
    pub rgb: Rgb,
}

impl Default for World {
    fn default() -> Self {
        Self {
            tasks: vec![Kind::Fashion, Kind::Pair, Kind::English],
            raster: Default::default(),
            eval_only: vec![],
            chain_stress: false,
            batch: 16,
            text_batch: 16,
            facts: 4,
            episodes: 32768,
            text_span: 16,
            text_bytes: 32768,
            eval_bytes: 4096,
            fashion_images: 640,
            bind_transfer: vec![],
            locate_holdout: 1,
            locate_all: false,
            fashion_layout: Layout::Interleaved,
            patch_samples: 0,
            pair_view: PairView::Independent,
            role: super::names::Role::Early,
            fashion_gain: 0.09,
            shift: 0,
            flip: false,
            weather_per_class: 1200,
            weather_tokens: 8,
            weather_gain: 0.09,
            weather_tiles: true,
            weather_flip: true,
            weather_balance: 1.,
            weather_natural_dev: false,
            rgb: Rgb::Pixels,
        }
    }
}

impl World {
    pub fn patch_width(&self) -> usize {
        PATCH * self.patch_samples.max(1)
    }
    pub fn validate(&self) -> Any<()> {
        if self.tasks.is_empty()
            || (self.chain_stress && !self.kinds().iter().any(|k| k.chain()))
            || self.tasks.iter().any(|k| {
                self.eval_only.contains(k)
                    || matches!(k, Kind::PairBind | Kind::WeatherBind | Kind::WeatherChain)
            })
            || self.eval_only.iter().collect::<BTreeSet<_>>().len() != self.eval_only.len()
            || !matches!(self.batch, 2..=4096)
            || self.batch % self.pair_view.size() != 0
            || (self.tasks.contains(&Kind::CodeChain)
                && (self.batch % 4 != 0 || self.episodes > 2_500_000))
            || !(1..=4096).contains(&self.text_batch)
            || !(2..=16).contains(&self.facts)
            || !(1..=10_000_000).contains(&self.episodes)
            || !(1..=4096).contains(&self.text_span)
            || self.text_bytes == 0
            || self.text_bytes % self.text_span != 0
            || self.eval_bytes == 0
            || self.eval_bytes % self.text_span != 0
            || self.eval_bytes >= 32768
            || !(10..=40000).contains(&self.fashion_images)
            || self.fashion_images % 10 != 0
            || self.locate_holdout > 1
            || self.bind_transfer.iter().any(|&v| v >= 10)
            || self.bind_transfer.len() >= 10
            || self.bind_transfer.iter().collect::<BTreeSet<_>>().len() != self.bind_transfer.len()
            || (self.fashion_layout == Layout::Cells) != (self.patch_samples > 0)
            || !matches!(self.patch_samples, 0 | 4 | 16)
            || (self.patch_samples > 0
                && (!matches!(self.rgb, Rgb::Pixels | Rgb::Opponent)
                    || (self.patch_samples == 4 && self.weather_tokens == 2)))
            || self.shift > 4
            || self.weather_per_class == 0
            || !matches!(self.weather_tokens, 2 | 8 | 32)
            || !(0.0..=1.).contains(&self.weather_balance)
            || ![self.fashion_gain, self.weather_gain]
                .iter()
                .all(|&v| v.is_finite() && v > 0.)
        {
            return Err("invalid task list, batch, data budget or encoding".into());
        }
        Ok(())
    }
    pub fn max_len(&self) -> usize {
        self.tasks
            .iter()
            .chain(&self.eval_only)
            .map(|k| match k {
                Kind::Fashion => self.fashion_layout.tokens() + 1,
                Kind::Tell | Kind::Locate => 2 * self.fashion_layout.tokens() + super::names::SIZE,
                Kind::Draw => self.raster.rows(),
                Kind::Sky => super::sky::ROWS,
                Kind::Spell => super::names::SIZE,
                Kind::CodeChain => super::binding::CHAIN_LEN,
                Kind::WeatherChain => super::binding::CHAIN_LEN + self.weather_tokens,
                Kind::Pair => 2 * self.fashion_layout.tokens() + 1,
                Kind::Weather => self.weather_tokens + 1,
                Kind::Name => self.fashion_layout.tokens() + "图中物品是".len() + k.outputs() - 1,
                Kind::Choose => {
                    2 * self.fashion_layout.tokens() + "左图物品是".len() + k.outputs() - 1
                }
                Kind::WeatherName => self.weather_tokens + "天气是".len() + k.outputs() - 1,
                Kind::Lookup | Kind::Compose => super::associations::length(*k, self.facts),
                Kind::Code | Kind::Legend => super::binding::LEN,
                Kind::Bind => super::binding::LEN + self.fashion_layout.tokens(),
                Kind::PairBind => super::binding::LEN + 2 * self.fashion_layout.tokens(),
                Kind::WeatherBind => super::binding::LEN + self.weather_tokens,
                _ => self.text_span,
            })
            .max()
            .unwrap_or(0)
    }
    pub fn kinds(&self) -> BTreeSet<Kind> {
        self.tasks.iter().chain(&self.eval_only).copied().collect()
    }
    pub fn batch_size(&self, kind: Kind) -> usize {
        if kind.text() || kind.raster() {
            self.text_batch
        } else {
            self.batch
        }
    }
}

pub fn shuffle<T>(xs: &mut [T], rng: &mut SplitMix64) {
    for i in (1..xs.len()).rev() {
        xs.swap(i, (rng.next_u64() % (i as u64 + 1)) as usize);
    }
}
fn trusted(root: &Path, name: &str, hash: &str) -> Any<Vec<u8>> {
    let data = fs::read(root.join(name))?;
    if format!("{:x}", Sha256::digest(&data)) != hash {
        return Err(format!("hash mismatch: {name}").into());
    }
    Ok(data)
}

struct Fashion {
    pixels: Vec<u8>,
    labels: Vec<u8>,
    train: Vec<usize>,
    held: Vec<usize>,
}
type GallerySet = Vec<(u8, super::raster::Pixels)>;
pub fn raster_references(world: &World, split: Split) -> Any<(GallerySet, GallerySet)> {
    let images = Fashion::local(world.fashion_images, split)?;
    let reduce = |ids: &[usize]| {
        ids.iter()
            .map(|&id| (images.labels[id], super::raster::reduce(images.raster(id))))
            .collect()
    };
    Ok((reduce(&images.train), reduce(&images.held)))
}

impl Fashion {
    fn local(count: usize, split: Split) -> Any<Self> {
        let root = std::path::PathBuf::from(std::env::var_os("HOME").ok_or("missing home")?)
            .join(".cache/cra-vision/fashion-mnist");
        Self::new(&root, count, split)
    }
    fn new(root: &Path, count: usize, split: Split) -> Any<Self> {
        let pixels = trusted(
            root,
            "train-images-idx3-ubyte",
            "c59f468a2f672dc815687fe0f83887768d799fd8a3f3276145d20f83aa44d888",
        )?;
        let labels = trusted(
            root,
            "train-labels-idx1-ubyte",
            "bad3541b69d912435c50bb6ba87bec294ff4f6a2e1246121d8633921760443d9",
        )?[8..]
            .to_vec();
        let mut by_class: [Vec<usize>; 10] = Default::default();
        for (i, &c) in labels.iter().enumerate() {
            by_class[c as usize].push(i);
        }
        for (c, ids) in by_class.iter_mut().enumerate() {
            shuffle(ids, &mut SplitMix64::new(0x20261206 ^ c as u64));
        }
        let subset =
            |start: usize, n: usize| (0..n).map(|i| by_class[i % 10][start + i / 10]).collect();
        let held = match split {
            Split::Dev => subset(4400, 800),
            Split::Confirm => subset(4800, 3200),
        };
        Ok(Self {
            pixels,
            labels,
            train: subset(0, count),
            held,
        })
    }
    fn binding_ids(&self, transfer: &[u8], eval: bool) -> Vec<usize> {
        let pool = if eval { &self.held } else { &self.train };
        pool.iter()
            .copied()
            .filter(|&id| transfer.is_empty() || transfer.contains(&self.labels[id]) == eval)
            .collect()
    }
    fn raster(&self, id: usize) -> &[u8] {
        let a = 16 + id * 784;
        &self.pixels[a..a + 784]
    }
    fn batch(
        &self,
        ids: &[usize],
        pair: bool,
        spec: &World,
        rng: Option<&mut SplitMix64>,
    ) -> Any<(Batch, Vec<u8>)> {
        let n = spec.fashion_layout.tokens();
        let p = if pair { n * 2 } else { n };
        let width = spec.patch_width();
        let mut data = Vec::with_capacity(ids.len() * p * width);
        let mut text = Vec::with_capacity(ids.len());
        let mut targets = Vec::with_capacity(ids.len());
        let mut rng = rng;
        for (j, &id) in ids.iter().enumerate() {
            encode_fashion(self.raster(id), spec, rng.as_deref_mut(), &mut data)?;
            targets.push(FASHION_BYTES[self.labels[id] as usize]);
            if pair {
                // Both queries receive byte-identical images even under augmentation.
                text.push(if j % 2 == 0 { b'L' } else { b'R' });
                if j % 2 == 1 {
                    data.extend_from_within(data.len() - p * width..);
                }
            } else {
                text.push(b'?');
            }
        }
        Ok((
            Batch {
                size: ids.len(),
                patches: Some(Tensor::from_vec(vec![ids.len(), p, width], data)?),
                text,
                positions: vec![p],
            },
            targets,
        ))
    }
}

pub fn encode_fashion(
    input: &[u8],
    spec: &World,
    rng: Option<&mut SplitMix64>,
    dst: &mut Vec<f64>,
) -> Any<()> {
    if input.len() != 784 {
        return Err("expected a 28x28 grayscale image".into());
    }
    let (dy, dx, mirror) = if let Some(rng) = rng {
        let mut delta =
            || (rng.next_u64() % (2 * spec.shift + 1) as u64) as i32 - spec.shift as i32;
        (delta(), delta(), spec.flip && rng.unit() < 0.5)
    } else {
        (0, 0, false)
    };
    let pixel = |y: usize, x: usize| {
        let r = y as i32 + dy;
        let c = if mirror { 27 - x as i32 } else { x as i32 } + dx;
        if (0..28).contains(&r) && (0..28).contains(&c) {
            input[(r * 28 + c) as usize] as f64
        } else {
            0.
        }
    };
    if spec.fashion_layout == Layout::Cells {
        for y in 0..7 {
            for x in 0..7 {
                raw_cell(dst, spec.patch_samples, 2, |i, j| {
                    (pixel(4 * y + i, 4 * x + j) - 76.) / 96. * spec.fashion_gain
                })?;
            }
        }
        return Ok(());
    }
    let mode = match spec.fashion_layout {
        Layout::Haar => Some(Rgb::Haar),
        Layout::Texture => Some(Rgb::Texture),
        Layout::Directional => Some(Rgb::Directional),
        _ => None,
    };
    if let Some(mode) = mode {
        for y in 0..7 {
            for x in 0..7 {
                let sums = cell_bands(2, mode, |i, j| pixel(4 * y + i, 4 * x + j) as i32);
                dst.push((sums[0] as f64 / 16. - 76.) / 96. * spec.fashion_gain);
                for &v in &sums[1..] {
                    dst.push(v as f64 / 16. / 38. * spec.fashion_gain);
                }
            }
        }
        return Ok(());
    }
    for j in 0..spec.fashion_layout.tokens() {
        for y in 0..14 {
            for x in 0..14 {
                let v = match spec.fashion_layout {
                    Layout::Cells | Layout::Haar | Layout::Texture | Layout::Directional => {
                        unreachable!()
                    }
                    Layout::Interleaved => pixel(y * 2 + j / 2, x * 2 + j % 2),
                    Layout::Quadrants => pixel(y + 14 * (j / 2), x + 14 * (j % 2)),
                    Layout::Mean => {
                        (pixel(y * 2, x * 2)
                            + pixel(y * 2 + 1, x * 2)
                            + pixel(y * 2, x * 2 + 1)
                            + pixel(y * 2 + 1, x * 2 + 1))
                            * 0.25
                    }
                    Layout::Two => {
                        (pixel(y * 2, x * 2 + j) + pixel(y * 2 + 1, x * 2 + 1 - j)) * 0.5
                    }
                };
                dst.push((v - 76.) / 96. * spec.fashion_gain);
            }
        }
    }
    Ok(())
}

// Each pair of queries uses two different classes. Distance 1 or 2
// modulo ten, including its reverse, never occurs in training.
fn pairs(ids: &[usize], novel: bool, rng: &mut SplitMix64) -> Vec<usize> {
    let offsets: &[usize] = if novel {
        &[1, 2, 8, 9]
    } else {
        &[3, 4, 5, 6, 7]
    };
    let mut rows = ids.chunks_exact(10).collect::<Vec<_>>();
    shuffle(&mut rows, rng);
    let mut out = Vec::new();
    for (i, row) in rows.iter().enumerate() {
        let offset = offsets[rng.next_u64() as usize % offsets.len()];
        for c in 0..10 {
            out.push([row[c], rows[(i + 1) % rows.len()][(c + offset) % 10]]);
        }
    }
    shuffle(&mut out, rng);
    out.into_iter().flatten().collect()
}

// All categories participate in forward naming, including the held-out
// five. For the inverse question use only pairs within the training parity.
// At evaluation ask both questions again with the same images exchanged.
fn locate_pairs(
    ids: &[usize],
    world: &World,
    eval: Option<bool>,
    rng: &mut SplitMix64,
) -> Vec<usize> {
    let novel = eval == Some(true);
    let mut rows = ids.chunks_exact(10).collect::<Vec<_>>();
    shuffle(&mut rows, rng);
    let mut out = vec![];
    for (i, row) in rows.iter().enumerate() {
        let step = if novel { 2 } else { 4 };
        let delta = if rng.next_u64() & 1 == 0 {
            step
        } else {
            10 - step
        };
        for c in 0..10 {
            if (eval.is_some() || !world.locate_all)
                && ((c % 2 == world.locate_holdout as usize) != novel)
            {
                continue;
            }
            let right = rows[(i + 1) % rows.len()][(c + delta) % 10];
            out.push([row[c], right]);
        }
    }
    shuffle(&mut out, rng);
    if eval.is_some() {
        out.into_iter().flat_map(|[a, b]| [a, b, b, a]).collect()
    } else {
        out.into_iter().flatten().collect()
    }
}

pub fn encode_weather(rgb: &[u8], spec: &World, flip: bool, dst: &mut Vec<f64>) -> Any<()> {
    if rgb.len() != WIDTH * HEIGHT * 3 {
        return Err("expected 64x32 RGB raster".into());
    }
    let stride = match spec.weather_tokens {
        2 => 4,
        8 => 2,
        32 => 1,
        _ => return Err("invalid RGB token count".into()),
    };
    let (cols, rows) = (WIDTH / (stride * 8), HEIGHT / (stride * 8));
    if spec.rgb != Rgb::Pixels || spec.patch_samples > 0 {
        return encode_bands(rgb, spec, flip, dst, stride, rows, cols);
    }
    for row in 0..rows {
        for col in 0..cols {
            for y in 0..8 {
                for x in 0..8 {
                    let (r, c) = if spec.weather_tiles {
                        (row * 8 + y, col * 8 + x)
                    } else {
                        (y * rows + row, x * cols + col)
                    };
                    let mut sum = [0.; 3];
                    for dy in 0..stride {
                        for dx in 0..stride {
                            let sy = r * stride + dy;
                            let sx = if flip {
                                WIDTH - 1 - (c * stride + dx)
                            } else {
                                c * stride + dx
                            };
                            let a = (sy * WIDTH + sx) * 3;
                            for ch in 0..3 {
                                sum[ch] += rgb[a + ch] as f64;
                            }
                        }
                    }
                    dst.extend(
                        sum.map(|v| {
                            (v / (stride * stride) as f64 - 100.) / 80. * spec.weather_gain
                        }),
                    );
                }
            }
            dst.extend([0.; 4]);
        }
    }
    Ok(())
}

// Every original pixel participates. If modalities have different
// patch sizes, uniformly repeat the smaller set of samples so averaging
// yields the same responses. No class or future token is used.
fn raw_cell(
    dst: &mut Vec<f64>,
    samples: usize,
    n: usize,
    read: impl Fn(usize, usize) -> f64,
) -> Any<()> {
    if !matches!(samples, 4 | 16) || n == 0 || samples % (n * n) != 0 {
        return Err("invalid cell shape".into());
    }
    for sample in 0..samples {
        let (y, x) = ((sample / n) % n, sample % n);
        for i in 0..4 {
            dst.push(read(2 * y + i / 2, 2 * x + i % 2));
        }
    }
    Ok(())
}

fn cell_bands(n: usize, features: Rgb, sample: impl Fn(usize, usize) -> i32) -> [i32; 4] {
    let bands = |[a, b, c, d]: [i32; 4]| {
        [
            a + b + c + d,
            (a - b + c - d).abs(),
            (a + b - c - d).abs(),
            if features == Rgb::Directional {
                (a - d).abs() - (b - c).abs()
            } else {
                (a - b - c + d).abs()
            },
        ]
    };
    let mut sums = [0; 4];
    for i in 0..n {
        for j in 0..n {
            let mut q = [0; 4];
            for (k, v) in q.iter_mut().enumerate() {
                let (dy, dx) = if features == Rgb::Haar {
                    (i + n * (k / 2), j + n * (k % 2))
                } else {
                    (2 * i + k / 2, 2 * j + k % 2)
                };
                *v = sample(dy, dx);
            }
            let values = if features == Rgb::Haar { q } else { bands(q) };
            for (z, v) in sums.iter_mut().zip(values) {
                *z += v;
            }
        }
    }
    if features == Rgb::Haar {
        sums = bands(sums);
    }

    sums
}

// Replace four RGB samples with their average and three band magnitudes.
// This keeps 192 numbers per patch. Both architectures see the same fixed
// transform. No trained encoder, label, or weather-specific mask is used.
fn encode_bands(
    rgb: &[u8],
    spec: &World,
    flip: bool,
    dst: &mut Vec<f64>,
    n: usize,
    rows: usize,
    cols: usize,
) -> Any<()> {
    let scale = spec.weather_gain / (4 * n * n) as f64;
    for row in 0..rows {
        for col in 0..cols {
            for y in 0..4 {
                for x in 0..4 {
                    let (r, c) = if spec.weather_tiles {
                        (row * 4 + y, col * 4 + x)
                    } else {
                        (y * rows + row, x * cols + col)
                    };
                    for channel in 0..3 {
                        let pixel = |dy: usize, dx: usize| {
                            let px = 2 * n * c + dx;
                            let sx = if flip { WIDTH - 1 - px } else { px };
                            let start = ((2 * n * r + dy) * WIDTH + sx) * 3;
                            if spec.rgb == Rgb::Opponent {
                                let red = rgb[start] as i32;
                                let green = rgb[start + 1] as i32;
                                let blue = rgb[start + 2] as i32;
                                match channel {
                                    0 => (red + 2 * green + blue + 2) / 4,
                                    1 => 100 + 3 * (red - green),
                                    _ => 100 + 3 * (blue - green),
                                }
                            } else {
                                rgb[start + channel] as i32
                            }
                        };
                        if spec.patch_samples > 0 {
                            raw_cell(dst, spec.patch_samples, n, |i, j| {
                                (pixel(i, j) as f64 - 100.) / 80. * spec.weather_gain
                            })?;
                            continue;
                        }
                        let sums = cell_bands(n, spec.rgb, pixel);
                        dst.push((sums[0] as f64 * scale - 100. * spec.weather_gain) / 80.);
                        for &v in &sums[1..] {
                            dst.push(v as f64 * scale / 24.);
                        }
                    }
                }
            }
            dst.resize(dst.len() + 4 * spec.patch_samples.max(1), 0.);
        }
    }
    Ok(())
}

pub struct Data {
    pub world: World,
    split: Split,
    fashion: Option<Fashion>,
    weather: Option<Weather>,
    books: std::collections::BTreeMap<Kind, Books>,
}

impl Data {
    pub fn load(cache: &Path, spec: World, split: Split) -> Any<Self> {
        spec.validate()?;
        let mut fashion = None;
        let mut weather = None;
        let mut books = std::collections::BTreeMap::new();
        for kind in spec.kinds() {
            match kind.source() {
                Kind::Sky | Kind::Weather | Kind::WeatherBind | Kind::WeatherChain
                    if weather.is_none() =>
                {
                    weather = Some(Weather::load(
                        &cache.join("weather.rgb"),
                        split == Split::Dev,
                        spec.weather_per_class,
                        spec.weather_natural_dev,
                    )?)
                }
                Kind::Fashion
                | Kind::Pair
                | Kind::Bind
                | Kind::PairBind
                | Kind::Draw
                | Kind::Locate
                    if fashion.is_none() =>
                {
                    fashion = Some(Fashion::local(spec.fashion_images, split)?);
                }
                Kind::Fashion
                | Kind::Draw
                | Kind::Sky
                | Kind::Locate
                | Kind::Pair
                | Kind::Weather
                | Kind::Lookup
                | Kind::Compose
                | Kind::Bind
                | Kind::PairBind
                | Kind::WeatherBind
                | Kind::WeatherChain
                | Kind::CodeChain
                | Kind::Code
                | Kind::Spell
                | Kind::Legend => {}
                _ => {
                    books.insert(kind, Books::load(&cache.join("books"), kind, &spec, split)?);
                }
            }
        }
        Ok(Self {
            world: spec,
            split,
            fashion,
            weather,
            books,
        })
    }

    // Draw new table sequences for confirmation even when the two image
    // pools have a common ordering by class. Support sets stay unchanged.
    pub fn eval_rng(&self, k: Kind) -> SplitMix64 {
        let seed = match (self.split, k) {
            (Split::Confirm, Kind::Bind) => 0x434f4e4642494e44,
            (Split::Confirm, Kind::Code) => 0x434f4e46434f4445,
            (Split::Confirm, Kind::PairBind) => 0x434f4e4650414952,
            (Split::Confirm, Kind::WeatherChain | Kind::CodeChain) => 0x434f4e4643484149 + k as u64,
            (Split::Dev, Kind::WeatherChain | Kind::CodeChain) => 0x646576636861696e + k as u64,
            (Split::Confirm, Kind::WeatherBind) => 0x434f4e465241494e,
            (Split::Confirm, Kind::Legend) => 0x434f4e464c454745,
            (Split::Dev, Kind::Legend | Kind::WeatherBind | Kind::PairBind) => 0xdec0de + k as u64,
            _ => 11072021,
        };
        SplitMix64::new(seed)
    }

    pub fn unique_bytes(&self, k: Kind, seen: &BTreeSet<usize>) -> usize {
        self.books[&k].unique_bytes(seen)
    }

    pub fn pool(&self, k: Kind, eval: Option<bool>, rng: &mut SplitMix64) -> Vec<usize> {
        if let Some(novel) = eval {
            return match k.source() {
                Kind::Fashion | Kind::Draw => self.fashion.as_ref().unwrap().held.clone(),
                Kind::Spell => (0..20).collect(),
                Kind::Bind => self
                    .fashion
                    .as_ref()
                    .unwrap()
                    .binding_ids(&self.world.bind_transfer, true)
                    .into_iter()
                    .flat_map(|i| [i, i])
                    .collect(),
                Kind::PairBind => pairs(&self.fashion.as_ref().unwrap().held, novel, rng)
                    .into_iter()
                    .flat_map(|i| [i, i])
                    .collect(),
                Kind::WeatherChain => self
                    .weather
                    .as_ref()
                    .unwrap()
                    .held
                    .iter()
                    .flat_map(|&id| [id; 4])
                    .collect(),
                Kind::CodeChain => (0..if self.split == Split::Dev { 1024 } else { 4096 })
                    .flat_map(|i| [i; 4])
                    .collect(),
                Kind::WeatherBind => self
                    .weather
                    .as_ref()
                    .unwrap()
                    .held
                    .iter()
                    .flat_map(|&i| [i, i])
                    .collect(),
                Kind::Locate => {
                    locate_pairs(&self.fashion.as_ref().unwrap().held, &self.world, eval, rng)
                }
                Kind::Pair => pairs(&self.fashion.as_ref().unwrap().held, novel, rng),
                Kind::Weather => self.weather.as_ref().unwrap().held.clone(),
                Kind::Sky => super::sky::held(self.weather.as_ref().unwrap()),
                Kind::Lookup | Kind::Compose | Kind::Code | Kind::Legend => {
                    (0..if self.split == Split::Dev { 1024 } else { 4096 }).collect()
                }
                _ => (0..self.books[&k].eval_len()).collect(),
            };
        }
        let mut ids: Vec<usize> = match k.source() {
            Kind::Fashion | Kind::Draw => self.fashion.as_ref().unwrap().train.clone(),
            Kind::Spell => (0..20).collect(),
            Kind::CodeChain => {
                let mut ids = (0..self.world.episodes).collect::<Vec<_>>();
                shuffle(&mut ids, rng);
                return ids.into_iter().flat_map(|i| [i; 4]).collect();
            }
            Kind::Bind => {
                let mut order = self
                    .fashion
                    .as_ref()
                    .unwrap()
                    .binding_ids(&self.world.bind_transfer, false);
                shuffle(&mut order, rng);
                return order.into_iter().flat_map(|i| [i, i]).collect();
            }
            Kind::Locate => {
                return locate_pairs(
                    &self.fashion.as_ref().unwrap().train,
                    &self.world,
                    None,
                    rng,
                );
            }
            Kind::Pair => {
                return self
                    .world
                    .pair_view
                    .training(&self.fashion.as_ref().unwrap().train, rng);
            }
            Kind::Weather | Kind::Sky => {
                let sets = &self.weather.as_ref().unwrap().train;
                let max = sets.iter().map(Vec::len).max().unwrap() as f64;
                let mut ids = Vec::new();
                for pool in sets {
                    let count = pool.len() as f64;
                    let n =
                        (count * (max / count).powf(self.world.weather_balance)).round() as usize;
                    let mut shuffled = pool.clone();
                    shuffle(&mut shuffled, rng);
                    ids.extend(shuffled.iter().copied().cycle().take(n));
                }
                ids
            }
            Kind::Lookup | Kind::Compose | Kind::Code | Kind::Legend => {
                (0..self.world.episodes).collect()
            }
            _ => (0..self.books[&k].train_len()).collect(),
        };
        shuffle(&mut ids, rng);
        ids
    }

    pub fn batch(
        &self,
        k: Kind,
        ids: &[usize],
        eval: Option<bool>,
        rng: &mut SplitMix64,
    ) -> Any<(Batch, Vec<u8>)> {
        if k == Kind::Spell {
            return super::names::spell(ids, eval.is_none());
        }
        if k.named() {
            let (batch, y) = self.batch(k.source(), ids, eval, rng)?;
            return super::names::encode(k, batch, y, eval.is_none(), self.world.role, rng);
        }
        match k {
            Kind::Sky => {
                let src = self.weather.as_ref().unwrap();
                Ok(super::sky::batch(
                    ids.iter().map(|&id| {
                        let (c, rgb) = src.image(id);
                        let flip = eval.is_none() && self.world.weather_flip && rng.unit() < 0.5;
                        (c, super::sky::pack(&super::sky::reduce(rgb, flip)))
                    }),
                    eval == Some(true),
                ))
            }
            Kind::Draw => {
                let src = self.fashion.as_ref().unwrap();
                Ok(self.world.raster.batch(
                    ids.iter()
                        .map(|&id| (src.labels[id], super::raster::reduce(src.raster(id)))),
                    eval == Some(true),
                ))
            }
            Kind::Locate => {
                let (batch, labels) = self.batch(Kind::Pair, ids, eval, rng)?;
                super::names::locate(batch, &labels, eval.is_some())
            }
            Kind::Fashion | Kind::Pair => self.fashion.as_ref().unwrap().batch(
                ids,
                k == Kind::Pair,
                &self.world,
                if eval.is_none() { Some(rng) } else { None },
            ),
            Kind::Weather => {
                let src = self.weather.as_ref().unwrap();
                let mut data = Vec::new();
                let mut targets = Vec::new();
                for &id in ids {
                    let (c, rgb) = src.image(id);
                    let flip = eval.is_none() && self.world.weather_flip && rng.unit() < 0.5;
                    encode_weather(rgb, &self.world, flip, &mut data)?;
                    targets.push(WEATHER_BYTES[c]);
                }
                let n = ids.len();
                let p = self.world.weather_tokens;
                Ok((
                    Batch {
                        size: n,
                        patches: Some(Tensor::from_vec(
                            vec![n, p, self.world.patch_width()],
                            data,
                        )?),
                        text: vec![b'!'; n],
                        positions: vec![p],
                    },
                    targets,
                ))
            }
            Kind::CodeChain | Kind::WeatherChain => {
                let images = if k == Kind::WeatherChain {
                    if eval.is_none() {
                        return Err("weather chains are held out".into());
                    }
                    let images = ids.iter().copied().step_by(4).collect::<Vec<_>>();
                    Some(self.batch(Kind::Weather, &images, eval, rng)?)
                } else {
                    None
                };
                super::binding::chain(ids, images, eval == Some(true), rng)
            }
            Kind::Code | Kind::Legend => Ok(super::binding::code(
                ids,
                eval == Some(true),
                rng,
                k == Kind::Legend,
            )),
            Kind::Bind | Kind::PairBind | Kind::WeatherBind => {
                if ids.len() % 2 != 0 || ids.chunks_exact(2).any(|x| x[0] != x[1]) {
                    return Err("unpaired visual binding cases".into());
                }
                let images = ids.iter().copied().step_by(2).collect::<Vec<_>>();
                let source = match k {
                    Kind::PairBind => Kind::Pair,
                    Kind::WeatherBind => Kind::Weather,
                    _ => Kind::Fashion,
                };
                if source == Kind::Pair && images.len() % 2 != 0 {
                    return Err("unpaired role intervention".into());
                }
                let (b, y) = self.batch(source, &images, eval, rng)?;
                super::binding::bind(b, &y, eval == Some(true), rng, source)
            }
            Kind::Lookup | Kind::Compose => Ok(super::associations::batch(
                k,
                self.world.facts,
                ids,
                self.split,
                eval,
            )),
            _ => Ok(self.books[&k].batch(ids, eval)),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn transfer_excludes_visual_rule_examples_but_keeps_single_image_training() {
        let f = Fashion {
            pixels: vec![],
            labels: (0..30).map(|i| i % 10).collect(),
            train: (0..20).collect(),
            held: (20..30).collect(),
        };
        assert_eq!(f.binding_ids(&[], false), f.train);
        assert_eq!(f.binding_ids(&[], true), f.held);
        assert_eq!(f.binding_ids(&[1, 7], true), vec![21, 27]);
        assert_eq!(f.binding_ids(&[1, 7], false).len(), 16);
        for id in f.binding_ids(&[1, 7], false) {
            assert!(!matches!(f.labels[id], 1 | 7));
        }
        assert_eq!(f.train.len(), 20);
        for invalid in [vec![10], vec![1, 1], (0..10).collect()] {
            assert!(
                World {
                    bind_transfer: invalid,
                    ..World::default()
                }
                .validate()
                .is_err()
            );
        }
    }
    #[test]
    fn disjoint_pair_support_with_each_image_in_both_roles() {
        let mut rng = SplitMix64::new(5);
        for size in [10, 20, 640, 3200] {
            for novel in [false, true] {
                let ids: Vec<_> = (0..size).collect();
                let ordered = pairs(&ids, novel, &mut rng);
                assert_eq!(ordered.len(), 2 * size);
                for pair in ordered.chunks_exact(2) {
                    let gap = (pair[1] + 10 - pair[0] % 10) % 10;
                    assert_ne!(gap, 0);
                    assert_eq!(matches!(gap, 1 | 2 | 8 | 9), novel);
                }
                for role in [0, 1] {
                    let mut actual: Vec<_> =
                        ordered.iter().skip(role).step_by(2).copied().collect();
                    actual.sort_unstable();
                    assert_eq!(actual, ids);
                }
            }
        }
    }

    #[test]
    fn pair_prompts_keep_identical_evidence_after_augmentation() {
        let src = Fashion {
            pixels: (0..16 + 784 * 4).map(|i| (i * 7) as u8).collect(),
            labels: vec![0, 7, 4, 9],
            train: vec![],
            held: vec![],
        };
        let mut rng = SplitMix64::new(33);
        for layout in [
            Layout::Mean,
            Layout::Haar,
            Layout::Texture,
            Layout::Directional,
            Layout::Two,
            Layout::Interleaved,
            Layout::Quadrants,
        ] {
            let spec = World {
                shift: 3,
                flip: true,
                fashion_layout: layout,
                ..Default::default()
            };
            let (b, y) = src
                .batch(&[3, 0, 1, 2], true, &spec, Some(&mut rng))
                .unwrap();
            assert_eq!(&b.text, b"LRLR");
            assert_eq!(&y, b"9074");
            let p = 2 * layout.tokens();
            assert_eq!(b.positions, vec![p]);
            let img = b.patches.unwrap();
            assert_eq!(img.shape(), [4, p, PATCH]);
            for pair in img.data().chunks_exact(2 * p * PATCH) {
                let (a, b) = pair.split_at(p * PATCH);
                assert_eq!(a, b);
                assert_ne!(a[..p * PATCH / 2], a[p * PATCH / 2..]);
            }
        }
    }

    #[test]
    fn haar_and_texture_preserve_dc_and_resolve_different_detail_scales() {
        let stripes = |y: usize, _: usize| if y % 2 == 0 { 255 } else { 0 };
        assert_eq!(cell_bands(2, Rgb::Texture, stripes), [2040, 0, 2040, 0]);
        assert_eq!(cell_bands(2, Rgb::Haar, stripes), [2040, 0, 0, 0]);
        let left = cell_bands(1, Rgb::Directional, |y, x| if x + y == 0 { 255 } else { 0 });
        let right = cell_bands(
            1,
            Rgb::Directional,
            |y, x| if y == 0 && x == 1 { 255 } else { 0 },
        );
        assert_eq!(left[3], 255);
        assert_eq!(right[3], -255);
        for mode in [Rgb::Haar, Rgb::Texture, Rgb::Directional] {
            assert_eq!(cell_bands(2, mode, |_, _| 41), [656, 0, 0, 0]);
        }
    }

    #[test]
    fn mean_preserves_mean_of_all_four_phases_and_rgb_flip_is_exact() {
        let mut spec = World::default();
        let mut phases = Vec::new();
        let mut means = Vec::new();
        let src: Vec<_> = (0..784).map(|i| i as u8).collect();
        encode_fashion(&src, &spec, None, &mut phases).unwrap();
        spec.fashion_layout = Layout::Mean;
        encode_fashion(&src, &spec, None, &mut means).unwrap();
        for (i, mean) in means.iter().enumerate() {
            let from_phases = phases.chunks_exact(PATCH).map(|p| p[i]).sum::<f64>() / 4.;
            assert!((mean - from_phases).abs() < 1e-14);
        }
        let rgb: Vec<_> = (0..WIDTH * HEIGHT * 3).map(|i| (i * 31) as u8).collect();
        let mirrored: Vec<_> = rgb
            .chunks_exact(WIDTH * 3)
            .flat_map(|row| row.chunks_exact(3).rev().flatten().copied())
            .collect();
        for features in [
            Rgb::Pixels,
            Rgb::Haar,
            Rgb::Texture,
            Rgb::Directional,
            Rgb::Opponent,
        ] {
            spec.rgb = features;
            for n in [2, 8, 32] {
                for tiles in [false, true] {
                    spec.weather_tokens = n;
                    spec.weather_tiles = tiles;
                    let mut a = Vec::new();
                    let mut b = Vec::new();
                    encode_weather(&rgb, &spec, true, &mut a).unwrap();
                    encode_weather(&mirrored, &spec, false, &mut b).unwrap();
                    assert_eq!(a.len(), n * PATCH);
                    assert_eq!(a, b);
                    if features != Rgb::Pixels {
                        let mut uniform = Vec::new();
                        encode_weather(&vec![100; WIDTH * HEIGHT * 3], &spec, false, &mut uniform)
                            .unwrap();
                        assert!(uniform.iter().all(|v| v.abs() < 1e-12));
                    }
                }
            }
        }
    }
}

#[cfg(test)]
mod view_tests {
    use super::*;
    #[test]
    fn paired_views_never_leak_an_unseen_combination() {
        for view in [PairView::Cross, PairView::Swap] {
            let ids: Vec<_> = (0..400).map(|i| i * 13 + 7).collect();
            let train = view.training(&ids, &mut SplitMix64::new(11));
            for block in train.chunks_exact(16) {
                for pair in block.chunks_exact(2) {
                    let class = |i| ((i - 7) / 13) % 10;
                    let gap = (class(pair[1]) + 10 - class(pair[0])) % 10;
                    assert!((3..=7).contains(&gap));
                }
                for k in [Kind::Pair, Kind::Choose] {
                    let links = view.links(k, block.len());
                    assert_eq!(links.len() * 2, block.len() * k.outputs());
                    for (a, b) in links {
                        assert_eq!(block[a / k.outputs()], block[b / k.outputs()]);
                        assert_eq!(a % k.outputs(), b % k.outputs());
                    }
                }
            }
        }
    }

    #[test]
    fn raw_cells_cover_every_pixel_with_the_same_multiplicity() -> Any<()> {
        let raw: Vec<u8> = (0..784).map(|x| (x * 5) as u8).collect();
        let rgb: Vec<u8> = (0..WIDTH * HEIGHT * 3).map(|x| (x * 19) as u8).collect();
        for (samples, tokens) in [(4, 8), (16, 2), (16, 8)] {
            let spec = World {
                fashion_layout: Layout::Cells,
                rgb: Rgb::Pixels,
                weather_tokens: tokens,
                patch_samples: samples,
                ..Default::default()
            };
            spec.validate()?;
            let mut x = vec![];
            encode_fashion(&raw, &spec, None, &mut x)?;
            assert_eq!(x.len(), spec.patch_width());
            let mut ids: Vec<_> = x
                .iter()
                .map(|v| (v * 96. / spec.fashion_gain + 76.).round() as u8)
                .collect();
            ids.sort_unstable();
            let mut expected = raw.repeat(samples / 4);
            expected.sort_unstable();
            assert_eq!(ids, expected);
            for flip in [false, true] {
                x.clear();
                encode_weather(&rgb, &spec, flip, &mut x)?;
                assert_eq!(x.len(), spec.patch_width() * tokens);
                let mut ids: Vec<_> = x
                    .chunks_exact(spec.patch_width())
                    .flat_map(|p| &p[..192 * samples])
                    .map(|v| (v * 80. / spec.weather_gain + 100.).round() as u8)
                    .collect();
                ids.sort_unstable();
                let mut expected = rgb.repeat(samples * tokens / 32);
                expected.sort_unstable();
                assert_eq!(ids, expected);
            }
        }
        let mut invalid = World {
            fashion_layout: Layout::Cells,
            patch_samples: 4,
            weather_tokens: 2,
            ..Default::default()
        };
        assert!(invalid.validate().is_err());
        invalid.weather_tokens = 8;
        invalid.patch_samples = 0;
        assert!(invalid.validate().is_err());
        Ok(())
    }
}

#[cfg(test)]
mod pointing_tests {
    use super::*;
    #[test]
    fn inverse_classes_and_pairs_are_held_out_in_both_roles() {
        let ids = (0..120).collect::<Vec<_>>();
        for parity in 0..=1 {
            for all in [false, true] {
                let w = World {
                    locate_holdout: parity,
                    locate_all: all,
                    ..Default::default()
                };
                for eval in [None, Some(false), Some(true)] {
                    let pool = locate_pairs(&ids, &w, eval, &mut SplitMix64::new(71));
                    let novel = eval == Some(true);
                    let n = if all && eval.is_none() { 120 } else { 60 };
                    assert_eq!(pool.len(), n * if eval.is_some() { 4 } else { 2 });
                    let mut counts = [[0; 120]; 2];
                    for pair in pool.chunks_exact(2) {
                        let (l, r) = (pair[0], pair[1]);
                        if eval.is_some() || !all {
                            assert_eq!(l % 2 == parity as usize, novel);
                            assert_eq!(r % 2 == parity as usize, novel);
                        }
                        counts[0][l] += 1;
                        counts[1][r] += 1;
                        let delta = (r + 120 - l) % 10;
                        assert!(if novel { [2, 8] } else { [4, 6] }.contains(&delta));
                    }
                    assert_eq!(counts[0], counts[1]);
                    assert_eq!(counts[0].iter().filter(|&&v| v != 0).count(), n);
                    if eval.is_some() {
                        assert!(pool.chunks_exact(4).all(|p| p[0] == p[3] && p[1] == p[2]));
                    }
                }
            }
        }
    }
}
