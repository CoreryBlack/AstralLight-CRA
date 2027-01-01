//! Local RGB cache. Only the two pinned manifests and train/*.jpg are
//! eligible. Do not enumerate the parent directory or follow image symlinks.
use super::Any;
use jpeg_decoder::{Decoder, PixelFormat};
use serde_json::json;
use sha2::{Digest, Sha256};
use std::{
    collections::HashSet,
    fs,
    io::{BufWriter, Write},
    path::Path,
    time::Instant,
};

pub const WIDTH: usize = 64;
pub const HEIGHT: usize = 32;
pub const BYTES: usize = WIDTH * HEIGHT * 3;
pub const LABELS: [&str; 6] = [
    "rainy",
    "snowy",
    "foggy",
    "clear",
    "overcast",
    "partly_cloudy",
];
const SPLITS: [(&str, &str, usize); 2] = [
    (
        "train",
        "f42bda2281a9cd71cab8d2d67356dfe714d74e20e29b2204694877f680bbfa81",
        49476,
    ),
    (
        "dev",
        "1862c136c152ac20de96272d3a2d3fc53253fc9fa80f2432303fe7b812664afd",
        12366,
    ),
];
const MAGIC: &[u8] = b"CRA-BDD-64x32-RGB-v1\n";

pub fn decode(bytes: &[u8]) -> Any<Vec<u8>> {
    let mut decoder = Decoder::new(bytes);
    decoder.set_max_decoding_buffer_size(64 * 1024 * 1024);
    let (w, h) = decoder.scale(WIDTH as u16, HEIGHT as u16)?;
    let pixels = decoder.decode()?;
    if decoder.info().ok_or("no JPEG metadata")?.pixel_format != PixelFormat::RGB24 {
        return Err("expected RGB JPEG".into());
    }
    resize(&pixels, w as usize, h as usize)
}

// Weighted area average with integer overlap units. Each destination
// pixel spans w*h such units, including at non-integral ratios.
fn resize(input: &[u8], w: usize, h: usize) -> Any<Vec<u8>> {
    if w == 0 || h == 0 || input.len() != w * h * 3 {
        return Err("invalid RGB raster".into());
    }
    let mut out = Vec::with_capacity(BYTES);
    for row in 0..HEIGHT {
        let (y0, y1) = (row * h, (row + 1) * h);
        for col in 0..WIDTH {
            let (x0, x1) = (col * w, (col + 1) * w);
            let mut sum = [0usize; 3];
            for y in y0 / HEIGHT..y1.div_ceil(HEIGHT) {
                let dy = y1.min((y + 1) * HEIGHT) - y0.max(y * HEIGHT);
                for x in x0 / WIDTH..x1.div_ceil(WIDTH) {
                    let dx = x1.min((x + 1) * WIDTH) - x0.max(x * WIDTH);
                    for c in 0..3 {
                        sum[c] += input[(y * w + x) * 3 + c] as usize * dx * dy;
                    }
                }
            }
            out.extend(sum.map(|v| ((v + w * h / 2) / (w * h)) as u8));
        }
    }
    Ok(out)
}

pub fn prepare(root: &Path, path: &Path) -> Any<()> {
    let now = Instant::now();
    let image_root = root.join("Compressed/100k").canonicalize()?.join("train");
    if image_root.canonicalize()? != image_root {
        return Err("train directory is a symlink".into());
    }
    let mut rows = Vec::new();
    let mut samples = HashSet::new();
    let mut digests = HashSet::new();
    for (name, sha, n) in SPLITS {
        let bytes = fs::read(root.join(format!("manifests/bdd100k/{name}.csv")))?;
        if format!("{:x}", Sha256::digest(&bytes)) != sha {
            return Err("unexpected BDD manifest".into());
        }
        let before = rows.len();
        // The exact pinned files have a fixed column order and no embedded commas.
        for line in std::str::from_utf8(&bytes)?.lines().skip(1) {
            let f = line.split(',').collect::<Vec<_>>();
            if f.len() != 11
                || f[0] != "bdd100k"
                || f[5] != "train"
                || f[6] != name
                || !f[1].bytes().all(|b| b.is_ascii_hexdigit() || b == b'-')
                || f[2] != format!("train/{}.jpg", f[1])
                || !samples.insert(f[1].to_owned())
                || !digests.insert(f[9].to_owned())
            {
                return Err("invalid row or repeated BDD source".into());
            }
            let label = LABELS
                .iter()
                .position(|&c| c == f[4])
                .ok_or("invalid BDD label")? as u8;
            rows.push((label, f[1].to_owned(), f[9].to_owned()));
        }
        if rows.len() - before != n {
            return Err("incomplete BDD split".into());
        }
    }
    let mut dst = BufWriter::new(fs::File::create_new(path)?);
    dst.write_all(MAGIC)?;
    let mut hash = Sha256::new();
    for (i, (label, id, sha)) in rows.iter().enumerate() {
        let file = image_root.join(format!("{id}.jpg"));
        if !fs::symlink_metadata(&file)?.is_file() {
            return Err("expected regular train image".into());
        }
        let raw = fs::read(&file)?;
        if format!("{:x}", Sha256::digest(&raw)) != *sha {
            return Err(format!("image hash mismatch at row {i}").into());
        }
        let rgb = decode(&raw)?;
        dst.write_all(&[*label])?;
        dst.write_all(&rgb)?;
        hash.update([*label]);
        hash.update(&rgb);
        if (i + 1) % 10000 == 0 {
            eprintln!("{} images in {:.1}s", i + 1, now.elapsed().as_secs_f64())
        }
    }
    let digest = hash.finalize();
    dst.write_all(&digest)?;
    dst.flush()?;
    println!(
        "{}",
        json!({"splits":SPLITS,"records":rows.len(),"bytes_per_image":BYTES,"payload_sha256":format!("{digest:x}"),"elapsed_s":now.elapsed().as_secs_f64()})
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn exact_area_preserves_channels_and_edges() {
        for (w, h) in [(1, 1), (65, 37), (160, 90)] {
            let input = [11, 78, 214].repeat(w * h);
            assert_eq!(
                resize(&input, w, h).unwrap(),
                [11, 78, 214].repeat(WIDTH * HEIGHT)
            );
        }
        let input = (0..BYTES).map(|i| i as u8).collect::<Vec<_>>();
        assert_eq!(resize(&input, WIDTH, HEIGHT).unwrap(), input);
    }
}

pub struct Weather {
    raw: Vec<u8>,
    pub train: [Vec<usize>; 6],
    pub held: Vec<usize>,
}

impl Weather {
    pub fn load(path: &Path, dev: bool, cap: usize, natural_dev: bool) -> Any<Self> {
        let raw = fs::read(path)?;
        let n = SPLITS[0].2 + SPLITS[1].2;
        let end = MAGIC.len() + n * (BYTES + 1);
        if raw.len() != end + 32 || !raw.starts_with(MAGIC) {
            return Err("weather cache header or length".into());
        }
        let digest = Sha256::digest(&raw[MAGIC.len()..end]);
        if digest[..] != raw[end..]
            || format!("{digest:x}")
                != "967b4790dd71a6a1ad1685c4256be2278964e7df78602b947e33990d14a21f5c"
        {
            return Err("weather cache payload hash".into());
        }
        let mut train: [Vec<usize>; 6] = Default::default();
        for i in 0..SPLITS[0].2 {
            train[raw[MAGIC.len() + i * (BYTES + 1)] as usize].push(i);
        }
        let mut held = Vec::new();
        for (i, ids) in train.iter_mut().enumerate() {
            super::data::shuffle(ids, &mut cra_general::rng::SplitMix64::new(9351 + i as u64));
            if dev {
                // Tune on a portion of the official train partition.
                let count = if natural_dev {
                    ids.len() / 8
                } else {
                    (ids.len() / 8).min(128)
                };
                held.extend(ids.split_off(ids.len() - count));
            }
            ids.truncate(cap);
        }
        if !dev {
            held.extend(SPLITS[0].2..n);
        }
        Ok(Self { raw, train, held })
    }
    pub fn image(&self, i: usize) -> (usize, &[u8]) {
        let a = MAGIC.len() + i * (BYTES + 1);
        (self.raw[a] as usize, &self.raw[a + 1..a + 1 + BYTES])
    }
}
