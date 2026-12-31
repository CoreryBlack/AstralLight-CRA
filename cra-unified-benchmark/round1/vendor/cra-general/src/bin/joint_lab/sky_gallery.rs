//! Independent, unconditional-on-pixels RGB decoding. All reference pixels
//! enter only the diagnostic scores. Training data supply a fixed 5-NN bank,
//! held out data supply a check on that diagnostic and a distribution metric.
use super::{
    gallery::{distance, generate, recognize},
    *,
};
use crate::{
    sky::{self, Rgb},
    weather::{LABELS, Weather},
};

const N: usize = LABELS.len();
const MAX_DISTANCE: usize = sky::AREA * 3 * 255 * 255;
type Clouds = [Vec<Rgb>; N];
type Bank = Vec<(u8, Rgb)>;

fn references(w: &Weather) -> (Bank, Clouds, f64) {
    // Each class contributes an equal number of candidates. Interleaving
    // prevents long runs of a single class when resolving equal distances.
    let count = w.train.iter().map(Vec::len).min().unwrap().min(256);
    let mut bank = Vec::with_capacity(count * N);
    let image = |id| sky::reduce(w.image(id).1, false);
    for i in 0..count {
        for (c, ids) in w.train.iter().enumerate() {
            bank.push((c as u8, sky::unpack(&sky::pack(&image(ids[i])))));
        }
    }
    let mut real: Clouds = Default::default();
    let mut codec = 0u64;
    let held = sky::held(w);
    for &id in &held {
        let rgb = image(id);
        let quantized = sky::unpack(&sky::pack(&rgb));
        codec += distance(&rgb, &quantized) as u64;
        real[w.image(id).0].push(quantized);
    }
    (
        bank,
        real,
        codec as f64 / (held.len() * MAX_DISTANCE) as f64,
    )
}

fn mean_distance(a: &[Rgb], b: &[Rgb]) -> f64 {
    let mut total = 0.;
    for x in a {
        for y in b {
            total += (distance(x, y) as f64 / MAX_DISTANCE as f64).sqrt();
        }
    }
    total / (a.len() * b.len()) as f64
}

/// Empirical energy distance including each sample's zero self-distance.
/// Equal class weighting. The mismatched mean uses every off-diagonal pair,
/// so real and synthetic marginals are identical to the matched control.
fn energy(fake: &Clouds, real: &Clouds, real_self: &[f64; N]) -> (f64, f64) {
    let mut same = 0.;
    let mut other = 0.;
    for (i, a) in fake.iter().enumerate() {
        let aa = mean_distance(a, a);
        for (j, b) in real.iter().enumerate() {
            let v = 2. * mean_distance(a, b) - aa - real_self[j];
            if i == j { same += v } else { other += v }
        }
    }
    (same / N as f64, other / (N * (N - 1)) as f64)
}
#[derive(Default)]
struct Scores {
    confusion: [[usize; N]; N],
    nearest: u64,
    matched: usize,
}
impl Scores {
    fn add(&mut self, c: usize, image: &Rgb, bank: &Bank) -> (u8, u32) {
        let (pred, d) = recognize(image, bank);
        self.confusion[c][pred as usize] += 1;
        self.nearest += d as u64;
        self.matched += usize::from(d == 0);
        (pred, d)
    }
    fn result(&self) -> Value {
        let n = self.confusion.iter().flatten().sum::<usize>();
        let mut correct = 0;
        let mut macro_recall = 0.;
        for (c, row) in self.confusion.iter().enumerate() {
            correct += row[c];
            macro_recall += row[c] as f64 / row.iter().sum::<usize>() as f64;
        }
        json!({"n":n,"confusion":self.confusion,"correct":correct,"macro_recall":macro_recall/N as f64,
            "matches_in_bank":self.matched,"mean_nearest_mse":self.nearest as f64/(n*MAX_DISTANCE)as f64})
    }
}

pub fn sky_gallery(spec: &Path, cache: &Path, dir: &Path, per_class: usize) -> Any<()> {
    if !(1..=1024).contains(&per_class) {
        return Err("samples per class must be 1..=1024".into());
    }
    for s in load_studies(spec)? {
        if !s.world.tasks.contains(&Kind::Sky) {
            return Err("sky-gallery needs a sky study".into());
        }
        let w = Weather::load(
            &cache.join("weather.rgb"),
            s.split == Split::Dev,
            s.world.weather_per_class,
            s.world.weather_natural_dev,
        )?;
        let (bank, real, codec_mse) = references(&w);
        if real.iter().any(Vec::is_empty) {
            return Err("missing held-out class".into());
        }
        let real_self = std::array::from_fn(|i| mean_distance(&real[i], &real[i]));
        let mut control = Scores::default();
        for (c, refs) in real.iter().enumerate() {
            for x in refs {
                control.add(c, x, &bank);
            }
        }
        println!(
            "{}",
            json!({"spec":s,"mode":"sky-gallery","backend":backend(),"reference_images":bank.len(),
            "neighbors":5,"held_real":control.result(),"per_class":per_class,"codec_mse":codec_mse,"labels":LABELS})
        );
        for &seed in &s.seeds {
            for arm in &s.arms {
                let (model, hash) = restore(&s, arm, seed, dir)?;
                for temperature in [0., 0.85, 1.] {
                    let count = if temperature == 0. { 1 } else { per_class };
                    let mut images: Clouds = Default::default();
                    let mut stats = Scores::default();
                    let mut samples = Vec::new();
                    let mut distinct = BTreeSet::new();
                    for (c, bucket) in images.iter_mut().enumerate() {
                        for i in 0..count {
                            // Pair random numbers across prompts and models.
                            let seed = 0x534b590000000000 | i as u64;
                            let (codes, opened, merged) =
                                generate(&model, &sky::prompt(c), sky::AREA, temperature, seed)?;
                            let rgb = sky::unpack(codes.as_slice().try_into()?);
                            distinct.insert(rgb);
                            let (pred, d) = stats.add(c, &rgb, &bank);
                            bucket.push(rgb);
                            samples
                                .push(json!({"class":c,"index":i,"bytes":codes,"predicted":pred,
                                "nearest_d2":d,"opened":opened,"merged":merged}));
                        }
                    }
                    let (matched, other) = energy(&images, &real, &real_self);
                    println!(
                        "{}",
                        json!({"study":s.id,"seed":seed,"arm":arm.name,"checkpoint_sha256":hash,
                        "temperature":temperature,"distinct":distinct.len(),"score":stats.result(),"samples":samples,
                        "energy":matched,"energy_other_prompts":other})
                    );
                }
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn energy_rewards_matching_and_detects_ignored_prompts() {
        let real: Clouds = std::array::from_fn(|i| vec![[(i * 32) as u8; sky::AREA * 3]; 2]);
        let (same, different) = energy(&real, &real, &[0.; N]);
        assert_eq!(same, 0.);
        assert!(different > 0.);
        let constant = std::array::from_fn(|_| real[0].clone());
        let (x, y) = energy(&constant, &real, &[0.; N]);
        assert!((x - y).abs() < 1e-12);
        let swapped = std::array::from_fn(|i| real[(i + 3) % N].clone());
        let (x, y) = energy(&swapped, &real, &[0.; N]);
        assert!(x > y);
    }
}
