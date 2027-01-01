//! A fixed, parameter-free byte representation for small grayscale images.
//! Every training example is a UTF-8 class prompt followed by pixel bytes.
//! The decoder uses the same vocabulary and loss as on a book.
use super::{data::Kind, names};
use cra_general::multimodal::Batch;
use serde::{Deserialize, Serialize};

pub const SIDE: usize = 14;
pub const AREA: usize = SIDE * SIDE;
pub const PROMPT: usize = "画".len() + names::SIZE;
pub type Pixels = [u8; AREA];

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Raster {
    /// Two horizontal neighbors per symbol. Invalid model outputs are
    /// counted, never prevented by a vocabulary mask.
    #[default]
    Pairs,
    /// Same horizontal pairs with a constant left-to-right scan.
    Rows,
    /// Four neighboring levels per byte. All 256 byte values are valid.
    Tiles,
}

pub fn prompt(class: u8) -> [u8; PROMPT] {
    let mut bytes = [0; PROMPT];
    bytes[..3].copy_from_slice("画".as_bytes());
    bytes[3..].copy_from_slice(&names::bytes(Kind::Name, b'0' + class));
    bytes
}

/// Area average and round to the nearest of 0, 85, 170, 255.
pub fn reduce(image: &[u8]) -> Pixels {
    std::array::from_fn(|i| {
        let j = (i / SIDE * 28 + i % SIDE) * 2;
        let t = [0, 1, 28, 29]
            .iter()
            .map(|a| image[j + a] as u32)
            .sum::<u32>();
        ((t + 170) / 340) as u8
    })
}

impl Raster {
    pub fn codes(self) -> usize {
        match self {
            Self::Pairs | Self::Rows => AREA / 2,
            Self::Tiles => AREA / 4,
        }
    }
    pub fn rows(self) -> usize {
        PROMPT - 1 + self.codes()
    }

    // Traverse consecutive rows in opposite directions so the start of
    // a row is close to the last region in the preceding row.
    fn index(self, i: usize, component: usize) -> usize {
        let h = if self == Self::Tiles { 2 } else { 1 };
        let y = i / (SIDE / 2);
        let x = i % (SIDE / 2);
        let x = if self == Self::Rows || y % 2 == 0 {
            x
        } else {
            SIDE / 2 - 1 - x
        };
        (y * h + component / 2) * SIDE + 2 * x + component % 2
    }
    fn pack(self, pixels: &Pixels) -> Vec<u8> {
        (0..self.codes())
            .map(|i| {
                let mut v = if self == Self::Tiles { 0 } else { 0x10 };
                for j in 0..AREA / self.codes() {
                    v |= pixels[self.index(i, j)] << (2 * j);
                }
                v
            })
            .collect()
    }
    pub fn unpack(self, bytes: &[u8]) -> (Pixels, usize) {
        assert_eq!(bytes.len(), self.codes());
        let mut pixels = [0; AREA];
        let mut invalid = 0;
        for (i, &code) in bytes.iter().enumerate() {
            if self != Self::Tiles && !(0x10..0x20).contains(&code) {
                invalid += 1;
                continue;
            }
            for j in 0..AREA / self.codes() {
                pixels[self.index(i, j)] = (code >> (2 * j)) & 3;
            }
        }
        (pixels, invalid)
    }

    /// In the wrong-prompt control, only the class name changes. Each
    /// predicted byte sees just the prompt and the preceding gold pixels.
    pub fn batch(
        self,
        items: impl ExactSizeIterator<Item = (u8, Pixels)>,
        wrong: bool,
    ) -> (Batch, Vec<u8>) {
        teacher_forcing(
            self.codes(),
            items.map(|(class, image)| (prompt((class + u8::from(wrong)) % 10), self.pack(&image))),
        )
    }
}

/// Both byte codecs share the same shift, supervision region and loss.
pub(super) fn teacher_forcing<C: AsRef<[u8]>>(
    width: usize,
    items: impl ExactSizeIterator<Item = ([u8; PROMPT], C)>,
) -> (Batch, Vec<u8>) {
    let size = items.len();
    let rows = PROMPT - 1 + width;
    let mut text = Vec::with_capacity(size * rows);
    let mut targets = Vec::with_capacity(size * width);
    for (prompt, codes) in items {
        let codes = codes.as_ref();
        assert_eq!(codes.len(), width);
        text.extend_from_slice(&prompt);
        text.extend_from_slice(&codes[..width - 1]);
        targets.extend_from_slice(codes);
    }
    (
        Batch {
            size,
            text,
            patches: None,
            positions: (PROMPT - 1..rows).collect(),
        },
        targets,
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn codec_roundtrip_and_out_of_range_bytes() {
        for value in [0, 1, 2, 3] {
            assert_eq!(reduce(&[85 * value; 784]), [value; AREA]);
        }
        let mut rng = cra_general::rng::SplitMix64::new(1);
        for layout in [Raster::Pairs, Raster::Rows, Raster::Tiles] {
            for _ in 0..100 {
                let x = std::array::from_fn(|_| (rng.next_u64() % 4) as u8);
                assert_eq!(layout.unpack(&layout.pack(&x)), (x, 0));
            }
        }
        let (x, n) = Raster::Pairs.unpack(&[0x42; AREA / 2]);
        assert_eq!((x, n), ([0; AREA], AREA / 2));
    }
    #[test]
    fn teacher_forcing_only_supplies_earlier_pixels_and_controls_keep_targets() {
        for layout in [Raster::Pairs, Raster::Rows, Raster::Tiles] {
            let items = [(1, [3; AREA]), (9, [0; AREA])];
            let (b, y) = layout.batch(items.into_iter(), false);
            let (control, wrong) = layout.batch(items.into_iter(), true);
            assert_eq!(y, wrong);
            assert_eq!(b.size, 2);
            for i in 0..2 {
                let start = i * layout.rows();
                assert_ne!(
                    b.text[start..start + PROMPT],
                    control.text[start..start + PROMPT]
                );
                assert_eq!(b.text[start..start + PROMPT], prompt(items[i].0));
                for (j, &p) in b.positions.iter().enumerate() {
                    assert_eq!(p, PROMPT - 1 + j);
                    assert_eq!(
                        b.text[start + PROMPT..start + p + 1],
                        y[i * layout.codes()..i * layout.codes() + j]
                    );
                }
            }
        }
    }
}
