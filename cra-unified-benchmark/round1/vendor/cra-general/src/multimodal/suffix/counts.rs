//! On a conflict between longest matches, or a one-byte match only,
//! interpolate the empirical successor distribution with the neural exit.
//! Every successor is strictly observed. Persist only per-bin rewards.
use super::*;

struct Distribution {
    counts: [u16; 256],
    ids: [u8; 256],
    n: usize,
    total: usize,
    matched: usize,
    mode: u8,
}

impl Distribution {
    fn from_prefix(prefix: &[u8]) -> Option<Self> {
        let n = prefix.len();
        if n < 2 {
            return None;
        }
        let mut result = Self {
            counts: [0; 256],
            ids: [0; 256],
            n: 0,
            total: 0,
            matched: 0,
            mode: 0,
        };
        for end in (1..n).rev() {
            if prefix[end - 1] != prefix[n - 1] {
                continue;
            }
            let mut len = 1;
            while len < end.min(MAX_MATCH) && prefix[end - 1 - len] == prefix[n - 1 - len] {
                len += 1;
            }
            if len < result.matched {
                continue;
            }
            if len > result.matched {
                for &id in &result.ids[..result.n] {
                    result.counts[id as usize] = 0;
                }
                result.matched = len;
                result.total = 0;
                result.n = 0;
            }
            let id = prefix[end];
            let j = usize::from(id);
            if result.counts[j] == 0 {
                result.ids[result.n] = id;
                result.n += 1;
            }
            result.total += 1;
            result.counts[j] += 1;
            let top = usize::from(result.mode);
            if (result.counts[j], id) > (result.counts[top], result.mode) || result.total == 1 {
                result.mode = id;
            }
        }
        (result.total > 0).then_some(result)
    }
    fn probability(&self, id: u8) -> f64 {
        f64::from(self.counts[id as usize]) / self.total as f64
    }
    fn estimate(&self, scores: &[f64], prefix: &[u8], stratify: bool) -> (SuffixRead, Estimate) {
        let read = SuffixRead {
            matched: self.matched,
            support: self.total,
            alternatives: self.n,
            byte: self.mode,
            mixture: 0.,
            changed: false,
        };
        let mut e = read.estimate(scores);
        let length = (self.matched.min(4) - 1) as u8;
        let strong = u8::from(2 * usize::from(self.counts[self.mode as usize]) > self.total);
        let repeated = u8::from(self.total >= 4);
        e.key = length * 16 + strong * 8 + repeated * 4 + e.key % 4;
        if stratify {
            e.key += 64 * concentration(prefix);
        }
        (read, e)
    }
    // p'=(1-a)p+a*h. Outside the sparse support of h the order cannot
    // change, so only the original argmax and observed symbols compete.
    fn rewards(&self, scores: &[f64], e: &Estimate, label: u8) -> [f64; LEVELS.len()] {
        let neural = |id: u8| (scores[id as usize] - e.peak).exp() / e.z;
        let ratio = self.probability(label) / neural(label).max(1e-12);
        let mut best =
            LEVELS.map(|a| ((1. - a) * e.top + a * self.probability(e.argmax), e.argmax));
        for &id in &self.ids[..self.n] {
            let (q, p) = (self.probability(id), neural(id));
            for (winner, a) in best.iter_mut().zip(LEVELS) {
                let item = ((1. - a) * p + a * q, id);
                if item > *winner {
                    *winner = item;
                }
            }
        }
        std::array::from_fn(|i| {
            let a = LEVELS[i];
            (1. - a + a * ratio).ln() + f64::from(best[i].1 == label) - f64::from(e.argmax == label)
        })
    }
}

pub(super) fn observe(
    bins: &mut BTreeMap<u8, Bin>,
    prefix: &[u8],
    scores: &[f64],
    label: u8,
    stratify: bool,
) {
    let Some(dist) = Distribution::from_prefix(prefix) else {
        return;
    };
    let (_, e) = dist.estimate(scores, prefix, stratify);
    let bin = bins.entry(e.key).or_default();
    bin.observations = bin.observations.saturating_add(1);
    let rate = 1. / bin.observations.min(SMOOTH) as f64;
    for (avg, gain) in bin.gains.iter_mut().zip(dist.rewards(scores, &e, label)) {
        *avg += rate * (gain - *avg);
    }
}

pub(super) fn adjust(
    bins: &BTreeMap<u8, Bin>,
    prefix: &[u8],
    scores: &mut [f64],
    stratify: bool,
) -> Result<Option<SuffixRead>> {
    let Some(dist) = Distribution::from_prefix(prefix) else {
        return Ok(None);
    };
    let (mut read, e) = dist.estimate(scores, prefix, stratify);
    let Some(a) = bins.get(&e.key).and_then(Bin::mixture) else {
        return Ok(None);
    };
    let scale = e.z * a / (1. - a);
    for &id in &dist.ids[..dist.n] {
        let s = &mut scores[id as usize];
        *s = e.peak + ((*s - e.peak).exp() + scale * dist.probability(id)).ln();
        if !s.is_finite() {
            return Err(Error::NonFinite("suffix distribution".into()));
        }
    }
    read.mixture = a;
    read.changed = e.argmax != concept::winner(scores);
    Ok(Some(read))
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn only_longest_observed_groups_contribute() {
        let overlap = Distribution::from_prefix(b"bd_aba_abx_aba_ab").unwrap();
        assert_eq!(
            (overlap.n, overlap.total, overlap.mode, overlap.matched),
            (1, 1, b'x', 7)
        );
        let p = b"bd1_aba2_abx3_aba4_ab";
        let d = Distribution::from_prefix(p).unwrap();
        assert_eq!((d.n, d.total, d.mode, d.matched), (2, 3, b'a', 3));
        assert_eq!(d.probability(b'd'), 0.);
        assert_eq!(d.probability(b'x'), 1. / 3.);
        assert!(Distribution::from_prefix(b"xyz").is_none());
        let d = Distribution::from_prefix(b" xa xb x").unwrap();
        assert_eq!((d.n, d.total, d.mode, d.matched), (2, 2, b'b', 2));
        let d = Distribution::from_prefix(&[42; 4096]).unwrap();
        assert_eq!((d.n, d.total, d.mode, d.matched), (1, 4080, 42, 16));
    }
    #[test]
    fn counts_match_a_brute_force_prefix_scan() {
        let mut rng = SplitMix64::new(819413);
        for size in [2, 3, 7, 16, 256] {
            let bytes: Vec<_> = (0..192).map(|_| (rng.next_u64() % size) as u8).collect();
            for n in 1..=bytes.len() {
                let p = &bytes[..n];
                let expected = (1..=n.min(MAX_MATCH)).rev().find_map(|k| {
                    let mut counts = [0u16; 256];
                    for j in k..n {
                        if p[j - k..j] == p[n - k..] {
                            counts[p[j] as usize] += 1;
                        }
                    }
                    counts.iter().any(|&v| v > 0).then_some((k, counts))
                });
                let actual = Distribution::from_prefix(p);
                assert_eq!(expected, actual.as_ref().map(|v| (v.matched, v.counts)));
                if let Some(h) = actual {
                    assert_eq!(
                        h.mode as usize,
                        (0..256).max_by_key(|&i| h.counts[i]).unwrap()
                    );
                    assert_eq!(h.total, h.counts.iter().map(|v| *v as usize).sum::<usize>());
                    assert_eq!(h.n, h.counts.iter().filter(|&&v| v > 0).count());
                }
            }
        }
    }
    #[test]
    fn sparse_rewards_and_logits_match_dense_probability_mixtures() -> Result<()> {
        let prefix = b"xyzb#zyzb#zyzc#zyz";
        assert!(proposal(prefix).is_none());
        let h = Distribution::from_prefix(prefix).unwrap();
        let scores: Vec<f64> = (0..256).map(|i| (0.73 * i as f64).cos() * 2.).collect();
        let (_, e) = h.estimate(&scores, prefix, true);
        let p = math::softmax_forward(&scores)?;
        for y in [b'a', b'b', b'c', e.argmax] {
            let gains = h.rewards(&scores, &e, y);
            for (i, a) in LEVELS.iter().copied().enumerate() {
                let mut mix = scores.clone();
                let mut bin = Bin {
                    observations: 100,
                    ..Bin::default()
                };
                bin.gains[i] = 0.5;
                let bins = BTreeMap::from([(e.key, bin)]);
                let read = adjust(&bins, prefix, &mut mix, true)?.unwrap();
                assert_eq!(read.alternatives, 2);
                let actual = math::softmax_forward(&mix)?;
                for j in 0..256 {
                    assert!(
                        (actual[j] - ((1. - a) * p[j] + a * h.probability(j as u8))).abs() < 1e-12
                    );
                }
                let gold = (actual[y as usize] / p[y as usize]).ln()
                    + f64::from(concept::winner(&actual) == y)
                    - f64::from(e.argmax == y);
                assert!((gains[i] - gold).abs() < 1e-12);
            }
        }
        Ok(())
    }
    #[test]
    fn counts_do_not_change_training_or_original_bins_and_restore_exactly() -> Result<()> {
        let m = Decoder::new(
            Config {
                mixer: Mixer::Carry {
                    groups: 2,
                    slots: 0,
                },
                width: 8,
                ff: 16,
                context: 32,
                patch_width: 4,
                layers: 1,
            },
            8,
        )?;
        assert!(m.clone().with_suffix_counts(true).is_err());
        let m = m.with_suffix_window(16)?.with_suffix_concentration(true)?;
        let cfg = AdamWConfig::new(0.9, 0.99, 1e-8, 0., 1.)?;
        let mut t = m.clone().with_suffix_counts(true)?.trainer(cfg)?;
        let mut plain = m.trainer(cfg)?;
        let b = Batch {
            size: 1,
            patches: None,
            text: b"xyaxybxy".to_vec(),
            positions: (0..8).collect(),
        };
        for _ in 0..40 {
            assert_eq!(
                t.train(&b, b"yaxybxya", 0.002)?,
                plain.train(&b, b"yaxybxya", 0.002)?
            );
        }
        let restored = Decoder::from_json(&t.decoder().to_json()?)?;
        assert!(restored.suffix_counts());
        assert!(
            !restored
                .suffix
                .as_ref()
                .unwrap()
                .counts
                .as_ref()
                .unwrap()
                .is_empty()
        );
        assert_eq!(
            plain.decoder().to_json()?,
            restored.clone().with_suffix_counts(false)?.to_json()?
        );
        assert!(!restored.clone().with_suffix_window(0)?.suffix_counts());
        let mut state = restored.session();
        let scores = restored.logits(&b)?;
        for (&id, row) in b.text.iter().zip(scores.data().chunks_exact(256)) {
            for (a, b) in state.byte(id)?.iter().zip(row) {
                assert!((a - b).abs() < 1e-10);
            }
        }
        Ok(())
    }
}
