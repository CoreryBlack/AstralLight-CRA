//! Free generation and an external, fixed 5-nearest-neighbor diagnostic.
//! No reference image, class label or decoder restriction enters sampling.
use super::*;
use crate::raster::{AREA, Pixels, prompt};

/// One repeatable draw over the complete byte vocabulary. No top-k,
/// rejection sampling or renormalization over valid image symbols.
pub(super) fn sample(scores: &[f64], temperature: f64, rng: &mut SplitMix64) -> u8 {
    let top = winner(scores);
    if temperature == 0. {
        return top;
    }
    let mut p = [0.; 256];
    for (weight, z) in p.iter_mut().zip(scores) {
        *weight = ((z - scores[top as usize]) / temperature).exp();
    }
    let mut u = rng.unit() * p.iter().sum::<f64>();
    for (i, w) in p.iter().enumerate() {
        u -= w;
        if u < 0. {
            return i as u8;
        }
    }
    top
}

pub(super) fn generate(
    model: &Decoder,
    prompt: &[u8],
    codes: usize,
    temperature: f64,
    seed: u64,
) -> Any<(Vec<u8>, usize, usize)> {
    let mut state = model.session();
    let mut rng = SplitMix64::new(seed);
    let (&mut_byte, prefix) = prompt.split_last().ok_or("empty image prompt")?;
    state.prefill(&[], prefix)?;
    let mut current = mut_byte;
    let mut result = Vec::with_capacity(codes);
    let (mut opened, mut merged) = (0, 0);
    for _ in 0..codes {
        let scores = if result.is_empty() {
            state.byte(current)?
        } else {
            state.feedback(current)?
        };
        current = sample(&scores, temperature, &mut rng);
        if let Some(d) = state.decision() {
            opened += usize::from(d.slot_count > 0);
            merged += usize::from(d.merged);
        }
        result.push(current);
    }
    Ok((result, opened, merged))
}

/// Unnormalised squared Euclidean distance over pixels (or RGB channels).
pub(super) fn distance<const N: usize>(a: &[u8; N], b: &[u8; N]) -> u32 {
    a.iter()
        .zip(b)
        .map(|(&x, &y)| {
            let d = x as i32 - y as i32;
            (d * d) as u32
        })
        .sum()
}

pub(super) fn recognize<const N: usize>(x: &[u8; N], bank: &[(u8, [u8; N])]) -> (u8, u32) {
    debug_assert!(bank.len() >= 5);
    let mut best = [(u32::MAX, 0u8); 5];
    for (label, ref_image) in bank {
        let d = distance(x, ref_image);
        if d >= best[4].0 {
            continue;
        }
        let a = best.partition_point(|z| z.0 <= d);
        best.copy_within(a..4, a + 1);
        best[a] = (d, *label);
    }
    let mut counts = [0; 10];
    for (_, label) in best {
        counts[label as usize] += 1;
    }
    let most = counts.into_iter().max().unwrap();
    // Equal votes go to the closest class. Equal distances use input
    // order, which is interleaved by label for the training pool.
    let chosen = best
        .iter()
        .find(|(_, k)| counts[*k as usize] == most)
        .unwrap()
        .1;
    (chosen, best[0].0)
}

#[derive(Default)]
struct Report {
    n: usize,
    correct: usize,
    valid: usize,
    exact: usize,
    nearest: u64,
    invalid_codes: usize,
    confusion: [[usize; 11]; 10],
}
impl Report {
    fn score(
        &mut self,
        label: u8,
        pixels: &Pixels,
        invalid: usize,
        bank: &[(u8, Pixels)],
    ) -> (u8, u32) {
        let (pred, d) = recognize(pixels, bank);
        let class = if invalid == 0 { pred } else { 10 };
        self.n += 1;
        self.valid += usize::from(invalid == 0);
        self.invalid_codes += invalid;
        self.correct += usize::from(class == label);
        self.exact += usize::from(d == 0 && invalid == 0);
        self.nearest += d as u64;
        self.confusion[label as usize][class as usize] += 1;
        (class, d)
    }
    fn result(&self) -> Value {
        json!({"n":self.n,"correct":self.correct,"valid":self.valid,
          "invalid_bytes":self.invalid_codes,"exact_matches":self.exact,
          "mean_nearest_mse":self.nearest as f64/(self.n*AREA*9)as f64,
          "confusion":self.confusion})
    }
}

pub fn gallery(spec: &Path, dir: &Path, per_class: usize) -> Any<()> {
    if !(1..=1024).contains(&per_class) {
        return Err("samples per class must be 1..=1024".into());
    }
    for s in load_studies(spec)? {
        if !s.world.tasks.contains(&Kind::Draw) {
            return Err("gallery needs a draw study".into());
        }
        let (bank, real) = super::super::data::raster_references(&s.world, s.split)?;
        let layout = s.world.raster;
        let mut control = Report::default();
        for (label, image) in &real {
            control.score(*label, image, 0, &bank);
        }
        println!(
            "{}",
            json!({"spec":s,"mode":"gallery","backend":backend(),"reference_images":bank.len(),
            "neighbors":5,"held_real":control.result(),"per_class":per_class})
        );
        for &seed in &s.seeds {
            for a in &s.arms {
                let (model, hash) = restore(&s, a, seed, dir)?;
                for temperature in [0., 0.85, 1.] {
                    let count = if temperature == 0. { 1 } else { per_class };
                    let mut stats = Report::default();
                    let mut rows = vec![];
                    let mut distinct = BTreeSet::new();
                    let mut diversity = 0u64;
                    let mut pairs = 0;
                    for c in 0..10 {
                        let input = prompt(c);
                        let mut previous = vec![];
                        for i in 0..count {
                            let sample_seed = 0x4452415700000000 | ((c as u64) << 32) | i as u64;
                            let (output, opened, merged) =
                                generate(&model, &input, layout.codes(), temperature, sample_seed)?;
                            let (image, invalid) = layout.unpack(&output);
                            let (prediction, d2) = stats.score(c, &image, invalid, &bank);
                            if invalid == 0 {
                                distinct.insert(output.clone());
                                for earlier in &previous {
                                    diversity += distance(&image, earlier) as u64;
                                    pairs += 1;
                                }
                                previous.push(image);
                            }
                            rows.push(json!({"class":c,"index":i,"bytes":output,"invalid":invalid,
                              "predicted":prediction,"nearest_d2":d2,"opened":opened,"merged":merged}));
                        }
                    }
                    let variability =
                        (pairs > 0).then(|| diversity as f64 / (pairs * AREA * 9) as f64);
                    println!(
                        "{}",
                        json!({"study":s.id,"seed":seed,"arm":a.name,"checkpoint_sha256":hash,
                      "raster":layout,"temperature":temperature,"distinct_valid":distinct.len(),
                      "within_class_mse":variability,"score":stats.result(),"samples":rows})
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
    fn classifier_marks_invalid_and_votes_by_distance() {
        let bank = [
            (1, [0; AREA]),
            (2, [1; AREA]),
            (1, [3; AREA]),
            (2, [2; AREA]),
            (3, [0; AREA]),
            (4, [3; AREA]),
        ];
        assert_eq!(recognize(&[0; AREA], &bank), (1, 0));
        let mut r = Report::default();
        r.score(1, &[0; AREA], 1, &bank);
        assert_eq!(
            (r.correct, r.valid, r.exact, r.confusion[1][10]),
            (0, 0, 0, 1)
        );
    }
    #[test]
    fn no_image_mask_or_teacher_is_used() {
        let mut scores = vec![-2000.; 256];
        scores[255] = 2000.;
        for temp in [0., 0.85, 1.] {
            assert_eq!(sample(&scores, temp, &mut SplitMix64::new(42)), 255);
        }
    }
}
