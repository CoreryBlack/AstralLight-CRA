//! Temporary visual codebooks. Every key and every value occurs exactly
//! once. Neither an image-only B classifier nor a table-only prior can solve
//! the paired intervention without learning to combine the two sources.
use super::{
    Any,
    data::{FASHION_BYTES, Kind, shuffle},
};
use cra_general::{Tensor, multimodal::Batch, rng::SplitMix64};
use std::sync::OnceLock;

pub const VALUES: &[u8; 10] = b"abcdefghij";
pub const LEN: usize = 21;
type Map = [u8; 10];

// Exactly enumerate the permitted perfect matchings for a uniform draw.
// Matching constraints apply to the distractors too. Image labels never
// affect the choice or ordering of either permutation.
fn maps(novel: bool) -> &'static [Map] {
    static KNOWN: OnceLock<Vec<Map>> = OnceLock::new();
    static NEW: OnceLock<Vec<Map>> = OnceLock::new();
    fn visit(dst: &mut Vec<Map>, row: &mut Map, i: usize, used: u16, novel: bool) {
        if i == 10 {
            dst.push(*row);
            return;
        }
        let shifts: &[usize] = if novel {
            &[1, 2, 8, 9]
        } else {
            &[3, 4, 5, 6, 7]
        };
        for &shift in shifts {
            let v = (i + shift) % 10;
            if used & (1 << v) == 0 {
                row[i] = VALUES[v];
                visit(dst, row, i + 1, used | (1 << v), novel);
            }
        }
    }
    let pool = if novel { &NEW } else { &KNOWN };
    pool.get_or_init(|| {
        let mut v = vec![];
        visit(&mut v, &mut [0; 10], 0, 0, novel);
        v
    })
}
fn table(novel: bool, rng: &mut SplitMix64) -> &'static Map {
    let pool = maps(novel);
    &pool[rng.next_u64() as usize % pool.len()]
}
// The six single-image weather tokens and four distractor symbols.
// Legend is text-only. Visual weather + rule is held out entirely.
const WEATHER_KEYS: &[u8; 10] = b"rsfcoptuvw";
struct Alphabet {
    keys: &'static [u8; 10],
    values: &'static [u8; 10],
}
impl Alphabet {
    fn new(weather: bool) -> Self {
        if weather {
            Self {
                keys: WEATHER_KEYS,
                values: FASHION_BYTES,
            }
        } else {
            Self {
                keys: FASHION_BYTES,
                values: VALUES,
            }
        }
    }
    fn value(&self, m: &Map, i: usize) -> u8 {
        self.values[(m[i] - b'a') as usize]
    }
    fn append(&self, dst: &mut Vec<u8>, m: &Map, order: &[usize], query: u8) {
        for &i in order {
            dst.extend([self.keys[i], self.value(m, i)]);
        }
        dst.push(query);
    }
}

pub fn code(ids: &[usize], novel: bool, rng: &mut SplitMix64, weather: bool) -> (Batch, Vec<u8>) {
    let alphabet = Alphabet::new(weather);
    let mut text = Vec::with_capacity(ids.len() * LEN);
    let mut y = Vec::with_capacity(ids.len());
    for &id in ids {
        let key = id % 10;
        let mut order: [usize; 10] = std::array::from_fn(|i| i);
        shuffle(&mut order, rng);
        let m = table(novel, rng);
        alphabet.append(&mut text, m, &order, alphabet.keys[key]);
        y.push(alphabet.value(m, key));
    }
    (
        Batch {
            size: ids.len(),
            patches: None,
            text,
            positions: vec![LEN - 1],
        },
        y,
    )
}

// Paired rows receive the same image (including augmentation), the same
// order of keys, but a different value for EVERY key. A class never
// appears as the query. No external decoder is applied to the answer.
fn interventions(novel: bool, rng: &mut SplitMix64) -> [&'static Map; 2] {
    let first = table(novel, rng);
    let mut second = table(novel, rng);
    while first.iter().zip(second).any(|(a, b)| a == b) {
        second = table(novel, rng);
    }
    if rng.unit() < 0.5 {
        [first, second]
    } else {
        [second, first]
    }
}

pub fn bind(
    input: Batch,
    labels: &[u8],
    novel: bool,
    rng: &mut SplitMix64,
    source: Kind,
) -> Any<(Batch, Vec<u8>)> {
    let alphabet = Alphabet::new(source == Kind::Weather);
    let step = if source == Kind::Pair { 2 } else { 1 };
    if input.size % step != 0 || input.text.len() != input.size || labels.len() != input.size {
        return Err("incomplete visual query group".into());
    }
    let patches = input.patches.ok_or("image required")?;
    let (p, w) = (patches.shape()[1], patches.shape()[2]);
    let n = input.size * 2;
    let mut data = Vec::with_capacity(n * p * w);
    let mut text = Vec::with_capacity(n * LEN);
    let mut y = Vec::with_capacity(n);
    for start in (0..input.size).step_by(step) {
        let mut order: [usize; 10] = std::array::from_fn(|i| i);
        shuffle(&mut order, rng);
        let pair = interventions(novel, rng);
        // With two images, share both interventions between L and R.
        for (offset, &label) in labels[start..start + step].iter().enumerate() {
            let i = start + offset;
            let image = &patches.data()[i * p * w..(i + 1) * p * w];
            let key = alphabet
                .keys
                .iter()
                .position(|&x| x == label)
                .ok_or("invalid binding source")?;
            for m in pair {
                data.extend_from_slice(image);
                alphabet.append(&mut text, m, &order, input.text[i]);
                y.push(alphabet.value(m, key));
            }
        }
    }
    Ok((
        Batch {
            size: n,
            patches: Some(Tensor::from_vec(vec![n, p, w], data)?),
            text,
            positions: vec![p + LEN - 1],
        },
        y,
    ))
}

pub const CHAIN_LEN: usize = 2 * (LEN - 1) + 1;

/// A presentation change only. All four interventions share the same
/// permutation. Sampling the layouts never consumes the task RNG.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Order {
    Direct,
    Reversed,
    Interleaved,
    Shuffled,
}
impl Order {
    pub fn suffix(self) -> &'static str {
        match self {
            Self::Direct => "",
            Self::Reversed => "_reversed",
            Self::Interleaved => "_interleaved",
            Self::Shuffled => "_shuffled",
        }
    }

    pub fn apply(self, text: &mut [u8], rng: &mut SplitMix64) {
        if self == Self::Direct {
            return;
        }
        const PAIRS: usize = (CHAIN_LEN - 1) / 2;
        assert!(text.len() % (4 * CHAIN_LEN) == 0);
        for group in text.chunks_exact_mut(4 * CHAIN_LEN) {
            let mut positions: [usize; PAIRS] = std::array::from_fn(|i| i);
            match self {
                Self::Reversed => positions.rotate_left(PAIRS / 2),
                Self::Interleaved => {
                    positions = std::array::from_fn(|i| i / 2 + i % 2 * (PAIRS / 2));
                }
                Self::Shuffled => shuffle(&mut positions, rng),
                Self::Direct => unreachable!(),
            }
            for row in group.chunks_exact_mut(CHAIN_LEN) {
                let original = row.to_vec();
                for (pair, &i) in row.chunks_exact_mut(2).zip(&positions) {
                    pair.copy_from_slice(&original[2 * i..2 * i + 2]);
                }
            }
        }
    }
}

/// Two dictionaries in sequence. The first maps weather symbols to digits;
/// the second maps digits to letters. Change just one bijection at a time,
/// then evaluate all four combinations with identical query and row orders.
pub fn chain(
    ids: &[usize],
    images: Option<(Batch, Vec<u8>)>,
    novel: bool,
    rng: &mut SplitMix64,
) -> Any<(Batch, Vec<u8>)> {
    if ids.len() % 4 != 0 || ids.chunks_exact(4).any(|q| q.iter().any(|v| *v != q[0])) {
        return Err("expected four counterfactuals per chain".into());
    }
    let n = ids.len();
    let (mut patches, mut p) = (None, 0);
    let mut text = Vec::with_capacity(n * CHAIN_LEN);
    let mut targets = Vec::with_capacity(n);
    if let Some((b, labels)) = &images {
        let x = b.patches.as_ref().ok_or("weather chain requires patches")?;
        if labels.len() != n / 4 || b.size != n / 4 || b.text.len() != n / 4 {
            return Err("unpaired weather inputs".into());
        }
        p = x.shape()[1];
        let width = x.shape()[2];
        let pixels = x
            .data()
            .chunks_exact(p * width)
            .flat_map(|row| std::iter::repeat_n(row, 4).flatten().copied())
            .collect();
        patches = Some(Tensor::from_vec(vec![n, p, width], pixels)?);
    }
    let legend = Alphabet::new(true);
    let code = Alphabet::new(false);
    for (i, block) in ids.chunks_exact(4).enumerate() {
        let mut ai: [usize; 10] = std::array::from_fn(|j| j);
        let mut bi = ai;
        shuffle(&mut ai, rng);
        shuffle(&mut bi, rng);
        let first = interventions(novel, rng);
        let second = interventions(novel, rng);
        let (key, query) = if let Some((b, y)) = &images {
            (
                WEATHER_KEYS
                    .iter()
                    .position(|&v| v == y[i])
                    .ok_or("weather key")?,
                b.text[i],
            )
        } else {
            let key = block[0] % 10;
            (key, WEATHER_KEYS[key])
        };
        for m in first {
            let digit = (legend.value(m, key) - b'0') as usize;
            for z in second {
                legend.append(&mut text, m, &ai, query);
                text.pop();
                code.append(&mut text, z, &bi, query);
                targets.push(code.value(z, digit));
            }
        }
    }
    Ok((
        Batch {
            size: n,
            patches,
            text,
            positions: vec![p + CHAIN_LEN - 1],
        },
        targets,
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn changing_layout_preserves_all_links_and_shared_counterfactual_positions() {
        let row: Vec<_> = (0..CHAIN_LEN as u8).collect();
        for order in [Order::Reversed, Order::Shuffled, Order::Interleaved] {
            let mut rows = row.repeat(8);
            order.apply(&mut rows, &mut SplitMix64::new(143));
            for group in rows.chunks_exact(4 * CHAIN_LEN) {
                let first = &group[..CHAIN_LEN];
                assert_ne!(first, &row);
                assert_eq!(first.last(), row.last());
                for x in group.chunks_exact(CHAIN_LEN) {
                    assert_eq!(x, first);
                }
                let mut pairs: Vec<_> = first.chunks_exact(2).collect();
                pairs.sort_unstable();
                assert_eq!(pairs.concat(), &row[..CHAIN_LEN - 1]);
            }
        }
    }
    #[test]
    fn two_independent_interventions_require_both_links() -> Any<()> {
        let mut rng = SplitMix64::new(201);
        for novel in [false, true] {
            for weather in [false, true] {
                let image = weather.then(|| {
                    (
                        Batch {
                            size: 1,
                            patches: Some(Tensor::from_vec(vec![1, 1, 2], vec![2., 3.]).unwrap()),
                            text: vec![b'!'],
                            positions: vec![1],
                        },
                        vec![b'f'],
                    )
                });
                let (b, y) = chain(&[2; 4], image, novel, &mut rng)?;
                assert_eq!(b.positions[0], 40 + usize::from(weather));
                let rows = b.text.chunks_exact(CHAIN_LEN).collect::<Vec<_>>();
                for i in 0..4 {
                    assert_eq!(rows[i][40], if weather { b'!' } else { b'f' });
                    let lookup =
                        |row: &[u8], q| row.chunks_exact(2).find(|kv| kv[0] == q).unwrap()[1];
                    let digit = lookup(&rows[i][..20], b'f');
                    assert_eq!(y[i], lookup(&rows[i][20..40], digit));
                    assert_ne!(y[i], y[i ^ 1]);
                    assert_ne!(y[i], y[i ^ 2]);
                    assert_eq!(rows[i][..20], rows[i ^ 1][..20]);
                    assert_eq!(rows[i][20..40], rows[i ^ 2][20..40]);
                }
                if weather {
                    assert_eq!(b.patches.unwrap().data(), [2., 3., 2., 3., 2., 3., 2., 3.]);
                }
            }
        }
        assert!(chain(&[1, 2, 1, 1], None, false, &mut rng).is_err());
        Ok(())
    }
    #[test]
    fn every_matching_has_an_intervention_and_no_held_out_distractor() {
        for novel in [false, true] {
            let all = maps(novel);
            assert!(!all.is_empty());
            for row in all {
                let mut values = *row;
                values.sort_unstable();
                assert_eq!(values, *VALUES);
                for (i, &v) in row.iter().enumerate() {
                    let gap = (v as usize - b'a' as usize + 10 - i) % 10;
                    assert!(if novel {
                        matches!(gap, 1 | 2 | 8 | 9)
                    } else {
                        (3..=7).contains(&gap)
                    });
                }
                assert!(
                    all.iter()
                        .any(|other| other.iter().zip(row).all(|(a, b)| a != b))
                );
            }
        }
    }
    #[test]
    fn interventions_change_values_without_leaking_the_label() -> Any<()> {
        let input = || Batch {
            size: 2,
            patches: Some(Tensor::from_vec(vec![2, 1, 2], vec![1., 2., 3., 4.]).unwrap()),
            text: vec![b'?'; 2],
            positions: vec![1],
        };
        for novel in [false, true] {
            let (b, y) = bind(
                input(),
                b"27",
                novel,
                &mut SplitMix64::new(4),
                Kind::Fashion,
            )?;
            let (c, z) = bind(
                input(),
                b"39",
                novel,
                &mut SplitMix64::new(4),
                Kind::Fashion,
            )?;
            assert_eq!(b.text, c.text);
            assert_ne!(y, z);
            assert_eq!(b.patches.unwrap().data(), [1., 2., 1., 2., 3., 4., 3., 4.]);
            for (i, lines) in b.text.chunks_exact(2 * LEN).enumerate() {
                let (a, b) = lines.split_at(LEN);
                assert_eq!((a[20], b[20]), (b'?', b'?'));
                assert_ne!(y[2 * i], y[2 * i + 1]);
                for (x, w) in a.chunks_exact(2).zip(b.chunks_exact(2)) {
                    assert_eq!(x[0], w[0]);
                    assert_ne!(x[1], w[1]);
                    if x[0] == b"27"[i] {
                        assert_eq!(x[1], y[2 * i]);
                        assert_eq!(w[1], y[2 * i + 1]);
                    }
                }
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod transfer_tests {
    use super::*;
    use crate::data::WEATHER_BYTES;

    #[test]
    fn roles_share_both_tables_and_input_order_is_fixed() -> Any<()> {
        let input = Batch {
            size: 2,
            patches: Some(Tensor::from_vec(vec![2, 2, 1], vec![1., 2., 1., 2.])?),
            text: b"LR".to_vec(),
            positions: vec![2],
        };
        let (b, y) = bind(input, b"97", true, &mut SplitMix64::new(7), Kind::Pair)?;
        assert_eq!(b.size, 4);
        assert_eq!(b.patches.unwrap().data(), [1., 2., 1., 2., 1., 2., 1., 2.]);
        for (i, row) in b.text.chunks_exact(LEN).enumerate() {
            assert_eq!(row[20], b"LLRR"[i]);
            let base = (i % 2) * LEN;
            assert_eq!(&row[..20], &b.text[base..base + 20]);
            let key = b"9977"[i];
            assert_eq!(row.chunks_exact(2).find(|p| p[0] == key).unwrap()[1], y[i]);
        }
        for i in 0..2 {
            assert_ne!(y[i], y[i + 2]);
            assert_ne!(y[i * 2], y[i * 2 + 1]);
        }
        Ok(())
    }

    #[test]
    fn weather_legends_match_the_text_task_without_publishing_the_class() -> Any<()> {
        assert_eq!(&WEATHER_KEYS[..6], WEATHER_BYTES);
        for novel in [false, true] {
            let mut rng = SplitMix64::new(93);
            let input = Batch {
                size: 6,
                patches: Some(Tensor::from_vec(vec![6, 2, 1], vec![2.; 12])?),
                text: vec![b'!'; 6],
                positions: vec![2],
            };
            let (b, y) = bind(input, WEATHER_BYTES, novel, &mut rng, Kind::Weather)?;
            for (i, row) in b.text.chunks_exact(LEN).enumerate() {
                assert_eq!(row[20], b'!');
                let key = WEATHER_BYTES[i / 2];
                assert_eq!(row.chunks_exact(2).find(|p| p[0] == key).unwrap()[1], y[i]);
                assert_ne!(y[i], y[i ^ 1]);
            }
            let (b, y) = code(&(0..10).collect::<Vec<_>>(), novel, &mut rng, true);
            for (i, row) in b.text.chunks_exact(LEN).enumerate() {
                assert_eq!(row[20], WEATHER_KEYS[i]);
                for pair in row.chunks_exact(2) {
                    if pair[0] == WEATHER_KEYS[i] {
                        assert_eq!(pair[1], y[i]);
                    }
                    let source = WEATHER_KEYS.iter().position(|&x| x == pair[0]).unwrap();
                    let dest = (pair[1] - b'0') as usize;
                    assert_eq!(matches!((dest + 10 - source) % 10, 1 | 2 | 8 | 9), novel);
                }
            }
        }
        Ok(())
    }
}
