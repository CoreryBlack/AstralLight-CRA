//! Closed vocabulary visual questions, scored by unrestricted greedy byte
//! generation. No ground truth byte or class mask is supplied at evaluation.
use super::{Any, data::Kind};
use cra_general::{multimodal::Batch, rng::SplitMix64};

pub const SIZE: usize = 7;
const ITEMS: [&str; 10] = [
    "短袖", "长裤", "套衫", "裙子", "外套", "凉鞋", "衬衫", "球鞋", "提包", "短靴",
];
const SKY: [&str; 6] = ["雨天", "雪天", "雾天", "晴天", "阴天", "多云"];

pub fn bytes(kind: Kind, label: u8) -> [u8; SIZE] {
    let c = kind.classes().iter().position(|&v| v == label).unwrap();
    let name = if kind == Kind::WeatherName {
        SKY[c]
    } else {
        ITEMS[c]
    };
    let mut result = [b'\n'; SIZE];
    result[..SIZE - 1].copy_from_slice(name.as_bytes());
    result
}

/// Standalone lexical examples only. At inference the prefix is one
/// symbol, and no target bytes are supplied to the decoder.
pub fn spell(ids: &[usize], train: bool) -> Any<(Batch, Vec<u8>)> {
    if ids.is_empty() || ids.iter().any(|&i| i >= 20) {
        return Err("invalid lexical examples".into());
    }
    let mut text = Vec::new();
    let mut targets = Vec::new();
    for &i in ids {
        let label = b'0' + (i % 10) as u8;
        text.push(if i < 10 { label } else { b'a' + (i - 10) as u8 });
        if train {
            let answer = bytes(Kind::Spell, label);
            text.extend_from_slice(&answer[..SIZE - 1]);
            targets.extend(answer);
        } else {
            targets.push(label);
        }
    }
    let positions = if train { (0..SIZE).collect() } else { vec![0] };
    Ok((
        Batch {
            size: ids.len(),
            patches: None,
            text,
            positions,
        },
        targets,
    ))
}

#[derive(Clone, Copy, Debug, Default, serde::Serialize, serde::Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum Role {
    #[default]
    Early,
    Late,
    Mixed,
}
fn prompt(id: u8, alternate: bool, late: bool) -> &'static str {
    if late {
        return match (id, alternate) {
            (b'?', false) => "请描述图片",
            (b'?', true) => "请说明图片",
            (b'L', false) => "请描述左图",
            (b'L', true) => "请说明左图",
            (b'R', false) => "请描述右图",
            (b'R', true) => "请说明右图",
            (b'!', _) => "天气是",
            _ => unreachable!("image prompt"),
        };
    }
    match (id, alternate) {
        (b'?', false) => "图中物品是",
        (b'?', true) => "图中商品是",
        (b'L', false) => "左图物品是",
        (b'L', true) => "左图商品是",
        (b'R', false) => "右图物品是",
        (b'R', true) => "右图商品是",
        (b'!', _) => "天气是",
        _ => unreachable!("image prompt"),
    }
}

/// The same question on the swapped pair requires the opposite answer.
/// In particular the final byte of a name is always LF, never a role ID.
pub fn locate(mut b: Batch, labels: &[u8], evaluate: bool) -> Any<(Batch, Vec<u8>)> {
    if labels.len() != b.size
        || b.size % 2 != 0
        || labels.chunks_exact(2).any(|p| p[0] == p[1])
        || (evaluate
            && (b.size % 4 != 0 || labels.chunks_exact(4).any(|p| p[0] != p[3] || p[1] != p[2])))
    {
        return Err("unpaired location queries".into());
    }
    let mut y = Vec::with_capacity(b.size);
    let mut text = Vec::with_capacity(b.size * SIZE);
    for i in 0..b.size {
        let j = if evaluate && i % 4 >= 2 { i ^ 1 } else { i };
        text.extend_from_slice(&bytes(Kind::Name, labels[j]));
        y.push(Kind::Locate.classes()[j % 2]);
    }
    b.positions[0] += SIZE - 1;
    b.text = text;
    Ok((b, y))
}

/// The exact reverse conditional uses one input symbol and seven
/// unrestricted output bytes. No class name occurs in the test prefix.
fn tell(mut b: Batch, labels: Vec<u8>, train: bool) -> Any<(Batch, Vec<u8>)> {
    if b.size != labels.len() || b.size % 2 != 0 {
        return Err("unpaired names".into());
    }
    let mut text = vec![];
    let mut y = vec![];
    for (i, &label) in labels.iter().enumerate() {
        text.push(Kind::Locate.classes()[i % 2]);
        if train {
            let answer = bytes(Kind::Tell, label);
            text.extend_from_slice(&answer[..SIZE - 1]);
            y.extend(answer);
        }
    }
    let start = b.positions[0];
    if train {
        b.positions = (start..start + SIZE).collect();
    }
    b.text = text;
    Ok((b, if train { y } else { labels }))
}

pub fn encode(
    kind: Kind,
    mut batch: Batch,
    labels: Vec<u8>,
    train: bool,
    role: Role,
    rng: &mut SplitMix64,
) -> Any<(Batch, Vec<u8>)> {
    let mut text = Vec::new();
    let mut targets = Vec::new();
    if kind == Kind::Tell {
        return tell(batch, labels, train);
    }
    let prompt_len = prompt(batch.text[0], false, false).len();
    let mut late = role == Role::Late;
    for (i, (&query, &label)) in batch.text.iter().zip(&labels).enumerate() {
        if train && role == Role::Mixed && (kind != Kind::Choose || i % 2 == 0) {
            late = rng.unit() < 0.5;
        }
        // "商品" occurs in single-image training only. The pair rewording
        // tests whether this word transfers to left/right questions.
        let alternate = train && kind == Kind::Name && rng.unit() < 0.5;
        let prefix = prompt(query, alternate, late).as_bytes();
        if prefix.len() != prompt_len {
            return Err("unaligned naming prefixes".into());
        }
        text.extend_from_slice(prefix);
        if train {
            let answer = bytes(kind, label);
            text.extend_from_slice(&answer[..SIZE - 1]);
            targets.extend(answer);
        }
    }
    let start = batch.positions[0] + prompt_len - 1;
    batch.text = text;
    batch.positions = if train {
        (start..start + SIZE).collect()
    } else {
        vec![start]
    };
    Ok((batch, if train { targets } else { labels }))
}

pub fn reword(batch: &mut Batch, alternate: bool, late: bool) -> Any<()> {
    let width = prompt(b'L', false, false).len();
    if batch.text.len() != batch.size * width {
        return Err("expected prompt-only pair".into());
    }
    for text in batch.text.chunks_exact_mut(width) {
        let id = (*b"LR")
            .into_iter()
            .find(|&id| {
                [false, true]
                    .into_iter()
                    .any(|r| text == prompt(id, false, r).as_bytes())
            })
            .ok_or("unknown pair wording")?;
        text.copy_from_slice(prompt(id, alternate, late).as_bytes());
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn lexical_examples_omit_all_target_bytes_in_prompts() -> Any<()> {
        let (train, y) = spell(&[2, 12], true)?;
        assert_eq!(train.text, "2套衫c套衫".as_bytes());
        assert_eq!(y, "套衫\n套衫\n".as_bytes());
        assert_eq!(train.positions, (0..SIZE).collect::<Vec<_>>());
        let (eval, y) = spell(&[2, 12], false)?;
        assert_eq!(eval.text, b"2c");
        assert_eq!(eval.positions, [0]);
        assert_eq!(y, b"22");
        assert!(spell(&[20], false).is_err());
        Ok(())
    }
    fn pair() -> Batch {
        Batch {
            size: 2,
            patches: None,
            text: b"LR".to_vec(),
            positions: vec![2],
        }
    }
    #[test]
    fn labels_never_enter_inference_prefix() {
        let mut rng = SplitMix64::new(3);
        let (mut eval, labels) = encode(
            Kind::Choose,
            pair(),
            b"27".to_vec(),
            false,
            Role::Early,
            &mut rng,
        )
        .unwrap();
        let (other, _) = encode(
            Kind::Choose,
            pair(),
            b"91".to_vec(),
            false,
            Role::Early,
            &mut rng,
        )
        .unwrap();
        assert_eq!(eval.text, other.text);
        assert_eq!(eval.text, "左图物品是右图物品是".as_bytes());
        assert_eq!(eval.positions, vec![16]);
        reword(&mut eval, false, true).unwrap();
        assert_eq!(eval.text, "请描述左图请描述右图".as_bytes());
        assert_eq!(labels, b"27");
        reword(&mut eval, true, false).unwrap();
        assert_eq!(eval.text, "左图商品是右图商品是".as_bytes());
        let (train, targets) =
            encode(Kind::Choose, pair(), labels, true, Role::Early, &mut rng).unwrap();
        assert_eq!(train.text, "左图物品是套衫右图物品是球鞋".as_bytes());
        assert_eq!(targets, "套衫\n球鞋\n".as_bytes());
        assert_eq!(train.positions, (16..23).collect::<Vec<_>>());
    }
    #[test]
    fn name_table_is_one_to_one() {
        for kind in [Kind::Name, Kind::Choose, Kind::WeatherName] {
            let names: std::collections::BTreeSet<_> =
                kind.classes().iter().map(|&x| bytes(kind, x)).collect();
            assert_eq!(names.len(), kind.classes().len());
            for value in names {
                assert!(std::str::from_utf8(&value).unwrap().ends_with('\n'));
            }
        }
    }
}

#[cfg(test)]
mod reversible {
    use super::*;
    #[test]
    fn swapping_images_preserves_each_word_and_flips_its_answer() -> Any<()> {
        let make = |n| Batch {
            size: n,
            patches: None,
            text: b"LRLR"[..n].to_vec(),
            positions: vec![2],
        };
        let (q, y) = locate(make(4), b"2772", true)?;
        assert_eq!(q.positions, vec![8]);
        assert_eq!(q.text, "套衫\n球鞋\n套衫\n球鞋\n".as_bytes());
        assert_eq!(y, b"<>><");
        assert!(locate(make(4), b"2727", true).is_err());
        let (p, v) = tell(make(2), b"27".to_vec(), false)?;
        assert_eq!(p.text, b"<>");
        assert_eq!(v, b"27");
        assert_eq!(p.positions, vec![2]);
        let (p, v) = tell(make(2), b"27".to_vec(), true)?;
        assert_eq!(p.text, "<套衫>球鞋".as_bytes());
        assert_eq!(v, q.text[..2 * SIZE]);
        assert_eq!(p.positions, (2..9).collect::<Vec<_>>());
        Ok(())
    }
}
