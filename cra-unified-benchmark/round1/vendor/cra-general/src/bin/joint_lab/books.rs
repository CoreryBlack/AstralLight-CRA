//! Disjoint next-byte windows. A stream never straddles books or folds.
//! The UTF-8 byte objective uses raw boundaries, including partial codepoints.
use super::{
    Any,
    data::{Kind, Split, World},
};
use cra_general::multimodal::Batch;
use sha2::{Digest, Sha256};
use std::{fs, path::Path};

const SOURCE: &str = include_str!("gutenberg.tsv");

pub struct Books {
    texts: Vec<Vec<u8>>,
    train: Vec<(usize, usize)>,
    held: Vec<(usize, usize)>,
    external: Vec<(usize, usize)>,
    width: usize,
}

fn body(bytes: Vec<u8>) -> Any<Vec<u8>> {
    let text = String::from_utf8(bytes)?.replace("\r\n", "\n");
    let start = text.find("*** START OF ").ok_or("no start marker")?;
    let (_, rest) = text[start + 4..]
        .split_once("***")
        .ok_or("no end of start marker")?;
    let (document, _) = rest.split_once("*** END OF ").ok_or("no end marker")?;
    Ok(document.trim().as_bytes().to_vec())
}

impl Books {
    pub fn load(root: &Path, kind: Kind, world: &World, split: Split) -> Any<Self> {
        let language = match kind {
            Kind::English => "en",
            Kind::Chinese => "zh",
            _ => return Err("non-text task".into()),
        };
        let width = world.text_span;
        let window = 32768;
        let mut texts = Vec::new();
        let mut train = Vec::new();
        let mut held = Vec::new();
        let mut external = Vec::new();
        let mut lanes = Vec::new();
        for line in SOURCE.lines().skip(1) {
            let [lang, partition, id, digest, _title, _url] =
                line.split('\t').collect::<Vec<_>>()[..]
            else {
                return Err("source table".into());
            };
            if lang != language {
                continue;
            }
            let role = if split == Split::Dev {
                "dev"
            } else {
                "confirm"
            };
            if partition != "fit" && partition != role {
                continue;
            }
            let raw = fs::read(root.join(format!("{id}.txt")))?;
            if format!("{:x}", Sha256::digest(&raw)) != digest {
                return Err(format!("unexpected Gutenberg file {id}").into());
            }
            let data = body(raw)?;
            // Discard 4 KiB at each end for front/back matter. Reserve
            // the last two 32 KiB slices per fit book, with a 4 KiB gap.
            let book = texts.len();
            let first = 4096;
            let end = data.len().checked_sub(4096).ok_or("short book")?;

            if end <= first + 2 * window + 8192 {
                return Err("unexpected book length".into());
            }
            if partition == "fit" {
                let stop = end - 2 * window - 8192;
                lanes.push(
                    (first..stop - width)
                        .step_by(width)
                        .map(|offset| (book, offset))
                        .collect::<Vec<_>>(),
                );
                let start = if split == Split::Dev {
                    stop + 4096
                } else {
                    end - window
                };
                held.push((book, start));
            } else {
                external.push((book, first));
            }
            texts.push(data);
        }
        if lanes.is_empty() || external.is_empty() {
            return Err("missing books".into());
        }
        // Round-robin across books until the requested unique byte budget.
        let n = world.text_bytes / width;
        for j in 0..n {
            train.push(
                *lanes[j % lanes.len()]
                    .get(j / lanes.len())
                    .ok_or("byte budget exceeds shortest book")?,
            );
        }
        let count = world.eval_bytes / width;
        let expand = |seeds: &[(usize, usize)]| -> Any<Vec<(usize, usize)>> {
            let mut rows = Vec::new();
            for j in 0..count {
                let (book, start) = seeds[j % seeds.len()];
                let offset = j / seeds.len() * width;
                if offset + width >= window {
                    return Err("evaluation slice exceeds 32 KiB".into());
                }
                rows.push((book, start + offset));
            }
            Ok(rows)
        };
        let (held, external) = (expand(&held)?, expand(&external)?);
        Ok(Self {
            texts,
            train,
            held,
            external,
            width,
        })
    }
    // A window uses width targets and the preceding byte. Adjacent
    // windows share one boundary byte, never count it twice.
    pub fn unique_bytes(&self, seen: &std::collections::BTreeSet<usize>) -> usize {
        let mut ranges: Vec<_> = seen.iter().map(|&i| self.train[i]).collect();
        ranges.sort_unstable();
        let shared = ranges
            .windows(2)
            .filter(|pair| pair[0].0 == pair[1].0 && pair[1].1 == pair[0].1 + self.width)
            .count();
        ranges.len() * (self.width + 1) - shared
    }

    pub fn train_len(&self) -> usize {
        self.train.len()
    }
    pub fn eval_len(&self) -> usize {
        self.held.len()
    }
    pub fn batch(&self, ids: &[usize], eval: Option<bool>) -> (Batch, Vec<u8>) {
        let spans = match eval {
            None => &self.train,
            Some(false) => &self.held,
            Some(true) => &self.external,
        };
        let mut text = Vec::with_capacity(ids.len() * self.width);
        let mut targets = Vec::with_capacity(text.capacity());
        for &i in ids {
            let (book, offset) = spans[i];
            let row = &self.texts[book][offset..=offset + self.width];
            text.extend_from_slice(&row[..self.width]);
            targets.extend_from_slice(&row[1..]);
        }
        (
            Batch {
                size: ids.len(),
                patches: None,
                text,
                positions: (0..self.width).collect(),
            },
            targets,
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn count_source_bytes_without_shared_boundary_duplication() {
        let b = Books {
            texts: vec![],
            train: vec![(0, 0), (1, 0), (0, 8), (1, 8), (0, 16)],
            held: vec![],
            external: vec![],
            width: 8,
        };
        assert_eq!(
            b.unique_bytes(&[0, 1, 2, 3, 4].into_iter().collect()),
            34 + 8
        );
        assert_eq!(b.unique_bytes(&[0, 1, 4].into_iter().collect()), 27);
        assert_eq!(b.unique_bytes(&Default::default()), 0);
    }
    #[test]
    fn strip_wrapped_headers_and_licenses() {
        assert_eq!(body(b"Title\r\n*** START OF THE BOOK\r\nTITLE ***\n  abc\r\nx\n*** END OF THE BOOK ***\nlicense".to_vec()).unwrap(),b"abc\nx");
        assert!(body(b"*** START OF THIS ***\nmissing".to_vec()).is_err());
    }
}
