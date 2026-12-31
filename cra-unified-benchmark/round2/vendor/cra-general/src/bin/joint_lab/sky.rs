//! Fixed, byte-valued colour palette. No trainable or external visual codec.
//! The target is a thumbnail of the identical RGB source used for questions.
use super::{
    data::{Kind, WEATHER_BYTES},
    names,
    raster::{self, PROMPT},
    weather,
};
use cra_general::multimodal::Batch;

pub const WIDTH: usize = 16;
pub const HEIGHT: usize = 8;
pub const AREA: usize = WIDTH * HEIGHT;
pub const ROWS: usize = PROMPT - 1 + AREA;
pub const LIMIT_PER_CLASS: usize = 128;
pub type Codes = [u8; AREA];
pub type Rgb = [u8; AREA * 3];

pub fn prompt(class: usize) -> [u8; PROMPT] {
    let mut v = [0; PROMPT];
    v[..3].copy_from_slice("画".as_bytes());
    v[3..].copy_from_slice(&names::bytes(Kind::WeatherName, WEATHER_BYTES[class]));
    v
}

/// Average non-overlapping 4x4 cells, with no class-dependent preprocessing.
pub fn reduce(src: &[u8], flip: bool) -> Rgb {
    assert_eq!(src.len(), weather::BYTES);
    const { assert!(WIDTH * 4 == weather::WIDTH && HEIGHT * 4 == weather::HEIGHT) };
    let mut pixels = [0; AREA * 3];
    for i in 0..AREA {
        let x = if flip {
            WIDTH - 1 - i % WIDTH
        } else {
            i % WIDTH
        };
        let y = i / WIDTH;
        let mut sum = [0u32; 3];
        for dy in 0..4 {
            let p = ((4 * y + dy) * weather::WIDTH + 4 * x) * 3;
            for triplet in src[p..p + 12].chunks_exact(3) {
                for c in 0..3 {
                    sum[c] += triplet[c] as u32;
                }
            }
        }
        pixels[i * 3..i * 3 + 3].copy_from_slice(&sum.map(|x| ((x + 8) / 16) as u8));
    }
    pixels
}

// Mean intensity and a zero-sum colour offset. Neutral plus five
// strengths on each of the three opponent axes. Preserve all 16 grays.
fn offset(index: u8) -> [i32; 3] {
    if index == 0 {
        return [0; 3];
    }
    let i = (index - 1) as usize;
    let scale = [-18, -6, 6, 18, 42][i / 3];
    let mut v = [-scale; 3];
    v[i % 3] = 2 * scale;
    v
}
fn color(b: u8) -> [u8; 3] {
    let level = (b >> 4) as i32 * 17;
    offset(b & 15).map(|x| (level + x).clamp(0, 255) as u8)
}
pub fn unpack(bytes: &Codes) -> Rgb {
    let mut pixels = [0; AREA * 3];
    for (&b, dst) in bytes.iter().zip(pixels.chunks_exact_mut(3)) {
        dst.copy_from_slice(&color(b));
    }
    pixels
}

pub fn pack(rgb: &Rgb) -> Codes {
    std::array::from_fn(|i| {
        let x = &rgb[3 * i..3 * i + 3];
        let sum = x.iter().map(|&v| v as u32).sum::<u32>();
        let base = (((sum + 25) / 51) as u8) << 4;
        (base..=base + 15)
            .min_by_key(|&b| {
                x.iter()
                    .zip(color(b))
                    .map(|(&u, v)| (u as i32 - v as i32).pow(2))
                    .sum::<i32>()
            })
            .unwrap()
    })
}

/// Restrict teacher-forced scoring to the same per-class budget on all arms.
/// Pick the same source IDs in the matched and wrong-prompt conditions.
pub fn held(source: &weather::Weather) -> Vec<usize> {
    let mut counts = [0; WEATHER_BYTES.len()];
    source
        .held
        .iter()
        .copied()
        .filter(|&id| {
            let c = source.image(id).0;
            counts[c] += 1;
            counts[c] <= LIMIT_PER_CLASS
        })
        .collect()
}

pub fn batch(
    items: impl ExactSizeIterator<Item = (usize, Codes)>,
    wrong: bool,
) -> (Batch, Vec<u8>) {
    raster::teacher_forcing(
        AREA,
        items.map(|(c, v)| (prompt((c + usize::from(wrong)) % WEATHER_BYTES.len()), v)),
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn color_has_neutral_values_keeps_order_and_flips_by_cell() {
        for i in 0..16 {
            let rgb = [i * 17; 3 * AREA];
            assert_eq!(unpack(&pack(&rgb)), rgb);
        }
        let mut image = vec![0u8; weather::BYTES];
        for y in 0..4 {
            for x in 0..4 {
                let p = 3 * (y * weather::WIDTH + x);
                image[p..p + 3].copy_from_slice(&[176, 50, 50]);
            }
        }
        let rgb = reduce(&image, false);
        assert_eq!(&rgb[..3], &[176, 50, 50]);
        assert_eq!(&rgb[3..], &[0; 3 * AREA - 3]);
        let flipped = reduce(&image, true);
        assert_eq!(&flipped[3 * (WIDTH - 1)..3 * WIDTH], &[176, 50, 50]);
        let y = unpack(&pack(&flipped));
        assert!(y[3 * (WIDTH - 1)] > y[3 * (WIDTH - 1) + 1] + 100);
        for v in 0..=255 {
            assert!(unpack(&[v; AREA]).chunks_exact(3).all(|x| x == color(v)));
        }
    }
    #[test]
    fn paired_prompts_share_every_pixel_and_cannot_see_the_next_pixel() {
        let items = std::array::from_fn::<_, 6, _>(|c| (c, std::array::from_fn(|i| (c + i) as u8)));
        let (b, y) = batch(items.into_iter(), false);
        let (control, target) = batch(items.into_iter(), true);
        assert_eq!(target, y);
        assert_eq!(b.positions.len(), AREA);
        assert_eq!(&prompt(1), "画雪天\n".as_bytes());
        for i in 0..6 {
            let row = &b.text[i * ROWS..(i + 1) * ROWS];
            let swapped = &control.text[i * ROWS..(i + 1) * ROWS];
            assert_eq!(row[..PROMPT], prompt(i));
            assert_ne!(row[..PROMPT], swapped[..PROMPT]);
            assert_eq!(row[PROMPT..], swapped[PROMPT..]);
            for (j, &p) in b.positions.iter().enumerate() {
                assert_eq!(row[PROMPT..p + 1], y[i * AREA..i * AREA + j]);
                assert_eq!(y[i * AREA + j], items[i].1[j]);
            }
        }
    }
}
