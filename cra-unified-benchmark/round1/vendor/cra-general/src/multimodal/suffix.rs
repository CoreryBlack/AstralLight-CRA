//! Optional short-term prediction from repeated byte sequences. The only
//! persistent training state is a small per-bucket calibration table. No
//! source bytes survive a session reset. Independent of the mixer and slots.
use super::*;
mod counts;

const LEVELS: [f64; 8] = [0.025, 0.06, 0.12, 0.22, 0.36, 0.55, 0.75, 0.9];
const SMOOTH: u64 = 512;
const MAX_MATCH: usize = 16;

#[derive(Clone, Copy, Debug, Serialize)]
pub struct SuffixRead {
    pub matched: usize,
    pub support: usize,
    /// Most frequent continuation. A calibrated distribution can
    /// spread its mass across more than one observed successor.
    pub byte: u8,
    pub alternatives: usize,
    pub mixture: f64,
    pub changed: bool,
}

#[derive(Clone, Debug, Default, Serialize, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
struct Bin {
    observations: u64,
    gains: [f64; LEVELS.len()],
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub(super) struct Calibration {
    window: usize,
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    concentration: bool,
    bins: BTreeMap<u8, Bin>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    counts: Option<BTreeMap<u8, Bin>>,
}

// The observed prefix includes the current byte. For each earlier occurrence
// of its suffix the following byte must already be visible. Skip ties with
// incompatible completions, even when only one symbol is more frequent.
fn proposal(prefix: &[u8]) -> Option<SuffixRead> {
    let n = prefix.len();
    if n < 3 {
        return None;
    }
    let mut best = 1;
    let mut support = 0;
    let mut byte = 0;
    let mut conflict = false;
    for end in (2..n).rev() {
        if prefix[end - 1] != prefix[n - 1] || prefix[end - 2] != prefix[n - 2] {
            continue;
        }
        let mut len = 2;
        while len < end.min(MAX_MATCH) && prefix[end - len - 1] == prefix[n - len - 1] {
            len += 1;
        }
        if len > best {
            best = len;
            byte = prefix[end];
            conflict = false;
            support = 1;
        } else if len == best {
            conflict |= byte != prefix[end];
            support += 1;
        }
    }
    (support > 0 && !conflict).then_some(SuffixRead {
        matched: best,
        support,
        byte,
        alternatives: 1,
        mixture: 0.,
        changed: false,
    })
}

struct Estimate {
    key: u8,
    argmax: u8,
    probability: f64,
    top: f64,
    peak: f64,
    z: f64,
}

impl SuffixRead {
    fn estimate(&self, scores: &[f64]) -> Estimate {
        let argmax = concept::winner(scores);
        let peak = scores[argmax as usize];
        let z = scores.iter().map(|s| (s - peak).exp()).sum::<f64>();
        let probability = (scores[self.byte as usize] - peak).exp() / z;
        let length: u8 = match self.matched {
            2 => 0,
            3 => 1,
            4..=5 => 2,
            6..=8 => 3,
            _ => 4,
        };
        let confidence = if argmax == self.byte {
            3
        } else if probability < 0.01 {
            0
        } else if probability < 0.1 {
            1
        } else {
            2
        };
        Estimate {
            key: 8 * length + 4 * u8::from(self.support > 1) + confidence,
            argmax,
            probability,
            top: 1. / z,
            peak,
            z,
        }
    }
}

impl Bin {
    // Detached reward for an exact distribution mixture. For another
    // target its probability simply scales by 1-alpha. Add the signed
    // top-one change to favour useful corrections over harmful overrides.
    fn observe(&mut self, read: SuffixRead, e: Estimate, label: u8) {
        self.observations = self.observations.saturating_add(1);
        let rate = 1. / self.observations.min(SMOOTH) as f64;
        let hit = read.byte == label;
        for (avg, a) in self.gains.iter_mut().zip(LEVELS) {
            let ratio = if hit {
                1. - a + a / e.probability.max(1e-12)
            } else {
                1. - a
            };
            let change = if read.byte != e.argmax && (1. - a) * e.probability + a > (1. - a) * e.top
            {
                f64::from(u8::from(hit)) - f64::from(u8::from(e.argmax == label))
            } else {
                0.
            };
            *avg += rate * (ratio.ln() + change - *avg);
        }
    }

    fn valid(&self) -> bool {
        self.observations > 0
            && self
                .gains
                .iter()
                .all(|v| v.is_finite() && (-4.0..=29.).contains(v))
    }
    fn mixture(&self) -> Option<f64> {
        if self.observations < 32 {
            return None;
        }
        let mut best = 2. / self.observations.min(SMOOTH) as f64;
        let mut chosen = None;
        for (gain, alpha) in self.gains.iter().zip(LEVELS) {
            if *gain > best {
                chosen = Some(alpha);
                best = *gain;
            }
        }
        chosen
    }
}

// Empirical probability of equal bytes in two distinct positions.
// Bound the extra work even on long contexts. Each range learns its
// own mixture, including whether to use the suffix prediction at all.
fn concentration(prefix: &[u8]) -> u8 {
    let sample = &prefix[prefix.len().saturating_sub(64)..];
    let mut counts = [0u8; 256];
    let mut collisions = 0;
    for &b in sample {
        let n = &mut counts[usize::from(b)];
        collisions += usize::from(*n);
        *n += 1;
    }
    let total = sample.len() * sample.len().saturating_sub(1) / 2;
    [16, 8, 4]
        .iter()
        .filter(|&&x| x * collisions > total)
        .count() as u8
}

impl Calibration {
    pub(super) fn concentration(&self) -> bool {
        self.concentration
    }
    fn estimate(&self, prefix: &[u8], read: &SuffixRead, scores: &[f64]) -> Estimate {
        let mut e = read.estimate(scores);
        if self.concentration {
            e.key += 40 * concentration(prefix);
        }
        e
    }
    pub(super) fn window(&self) -> usize {
        self.window
    }

    pub(super) fn counts(&self) -> bool {
        self.counts.is_some()
    }
    fn valid(&self, context: usize) -> bool {
        (3..=context.min(4096)).contains(&self.window)
            && self
                .bins
                .iter()
                .all(|(&id, b)| id < if self.concentration { 160 } else { 40 } && b.valid())
            && self.counts.as_ref().is_none_or(|bins| {
                bins.iter()
                    .all(|(&id, b)| (self.concentration || id < 64) && b.valid())
            })
    }

    pub(super) fn append(&self, history: &mut Vec<u8>, bytes: &[u8]) {
        let bytes = &bytes[bytes.len().saturating_sub(self.window)..];
        let overflow = (history.len() + bytes.len()).saturating_sub(self.window);
        if overflow > 0 {
            history.drain(..overflow);
        }
        history.extend_from_slice(bytes);
    }

    pub(super) fn adjust(&self, prefix: &[u8], scores: &mut [f64]) -> Result<Option<SuffixRead>> {
        let prefix = &prefix[prefix.len().saturating_sub(self.window)..];
        let Some(mut read) = proposal(prefix) else {
            if let Some(bins) = &self.counts {
                return counts::adjust(bins, prefix, scores, self.concentration);
            }
            return Ok(None);
        };
        let e = self.estimate(prefix, &read, scores);
        let Some(a) = self.bins.get(&e.key).and_then(Bin::mixture) else {
            return Ok(None);
        };
        // In logit space only one entry changes. After softmax this equals
        // (1-a)*p + a*one_hot(byte), including for a tiny original p.
        let s = &mut scores[read.byte as usize];
        *s = e.peak + ((*s - e.peak).exp() + e.z * a / (1. - a)).ln();
        if !s.is_finite() {
            return Err(Error::NonFinite("suffix blend".into()));
        }
        read.mixture = a;
        read.changed = e.argmax != concept::winner(scores);
        Ok(Some(read))
    }

    pub(super) fn calibrate(
        &self,
        batch: &Batch,
        graph: &Graph,
        targets: &[u8],
        dual: bool,
    ) -> Result<Self> {
        let scores = graph.tape.node_value(graph.logits).data();
        let stride = if dual { 512 } else { 256 };
        if scores.len() / stride != targets.len() {
            return Err(Error::Shape("invalid calibration targets".into()));
        }
        let mut updated = self.clone();
        for (i, (&y, row)) in targets.iter().zip(scores.chunks_exact(stride)).enumerate() {
            let prefix = text_prefix(batch, i);
            let prefix = &prefix[prefix.len().saturating_sub(self.window)..];
            if let Some(read) = proposal(prefix) {
                let e = self.estimate(prefix, &read, &row[..256]);
                updated.bins.entry(e.key).or_default().observe(read, e, y);
            } else if let Some(bins) = &mut updated.counts {
                counts::observe(bins, prefix, &row[..256], y, self.concentration);
            }
        }
        Ok(updated)
    }
}

// Called on a validated batch. Always slice at the selected position,
// including when queries are unsorted, repeated or inside the image.
pub(super) fn text_prefix(batch: &Batch, i: usize) -> &[u8] {
    let p = batch.patches.as_ref().map_or(0, |x| x.shape()[1]);
    let t = batch.text.len() / batch.size;
    let n = batch.positions.len();
    let start = i / n * t;
    let len = (batch.positions[i % n] + 1).saturating_sub(p);
    &batch.text[start..start + len]
}

impl Decoder {
    /// Augment the main exit with a bounded causal suffix cache. Zero
    /// disables it. A change in window discards any calibration for the
    /// previous window. Training counts only existing supervised positions.
    pub fn with_suffix_window(self, window: usize) -> Result<Self> {
        if window == self.suffix_window() {
            return Ok(self);
        }
        self.restore_suffix((window > 0).then_some(Calibration {
            window,
            concentration: false,
            bins: BTreeMap::new(),
            counts: None,
        }))
    }
    pub fn suffix_window(&self) -> usize {
        self.suffix.as_ref().map_or(0, Calibration::window)
    }
    /// Calibrate repeated fragments separately by causal prefix
    /// concentration. Changing the grouping discards old mixture estimates.
    pub fn with_suffix_concentration(mut self, enabled: bool) -> Result<Self> {
        if let Some(s) = &mut self.suffix {
            if s.concentration != enabled {
                s.bins.clear();
                if let Some(bins) = &mut s.counts {
                    bins.clear();
                }
                s.concentration = enabled;
            }
        } else if enabled {
            return Err(Error::Config("concentration needs a suffix window".into()));
        }
        Ok(self)
    }
    pub fn suffix_concentration(&self) -> bool {
        self.suffix.as_ref().is_some_and(Calibration::concentration)
    }
    /// Also calibrate mixtures over multiple historical successors and
    /// single-byte contexts. Removing them leaves the original unambiguous
    /// matches and their statistics intact.
    pub fn with_suffix_counts(mut self, enabled: bool) -> Result<Self> {
        if let Some(s) = &mut self.suffix {
            if enabled {
                s.counts.get_or_insert_with(BTreeMap::new);
            } else {
                s.counts = None;
            }
        } else if enabled {
            return Err(Error::Config("suffix counts require a window".into()));
        }
        Ok(self)
    }
    pub fn suffix_counts(&self) -> bool {
        self.suffix.as_ref().is_some_and(Calibration::counts)
    }
    pub fn suffix_profile_bytes(&self) -> usize {
        self.suffix.as_ref().map_or(0, |v| {
            serde_json::to_vec(v).expect("finite calibration").len()
        })
    }
    pub(super) fn restore_suffix(mut self, suffix: Option<Calibration>) -> Result<Self> {
        if suffix
            .as_ref()
            .is_some_and(|s| !s.valid(self.config.context))
        {
            return Err(Error::Config("invalid suffix calibration or window".into()));
        }
        self.suffix = suffix;
        Ok(self)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn enabled(mixer: Mixer) -> Result<Decoder> {
        let mut model = Decoder::new(
            Config {
                mixer,
                width: 16,
                ff: 32,
                layers: 2,
                context: 48,
                patch_width: 4,
            },
            21,
        )?
        .with_suffix_window(16)?;
        let calibration = model.suffix.as_mut().unwrap();
        for id in 0..40 {
            calibration.bins.insert(
                id,
                Bin {
                    observations: 64,
                    gains: [0., 0., 0., 0., 0., 0., 0., 0.7],
                },
            );
        }
        Ok(model)
    }

    #[test]
    fn compares_only_complete_observed_suffixes_and_rejects_conflicts() {
        assert!(proposal(b"xy").is_none());
        assert!(proposal(b"aa").is_none());
        assert!(proposal(b"ab0ab1ab").is_none());
        let read = proposal(b"aab0cab1aab").unwrap();
        assert_eq!((read.matched, read.byte, read.support), (3, b'0', 1));
        let read = proposal(b"fab0cab0dab").unwrap();
        assert_eq!((read.matched, read.byte, read.support), (2, b'0', 2));
        let read = proposal(b"aaaaaa").unwrap();
        assert_eq!((read.matched, read.byte), (5, b'a'));
        let mut cal = Bin::default();
        let mut scores = vec![0.; 256];
        scores[b'b' as usize] = 1.;
        for _ in 0..100 {
            cal.observe(read, read.estimate(&scores), b'a');
        }
        assert_eq!(cal.mixture(), Some(0.9));
        for _ in 0..4096 {
            cal.observe(read, read.estimate(&scores), b'b');
        }
        assert!(cal.mixture().is_none());
    }

    #[test]
    fn logits_mixture_has_the_claimed_probability_mass() -> Result<()> {
        let model = enabled(Mixer::Relative(2))?;
        let mut scores: Vec<_> = (0..256).map(|i| i as f64 / 50.).collect();
        let before = math::softmax_forward(&scores)?;
        let adjustment = model
            .suffix
            .unwrap()
            .adjust(b"abcabdabc", &mut scores)?
            .unwrap();
        assert_eq!(adjustment.byte, b'a');
        assert!(adjustment.changed);
        for (i, &after) in math::softmax_forward(&scores)?.iter().enumerate() {
            let expected = 0.1 * before[i] + if i == b'a' as usize { 0.9 } else { 0. };
            assert!((expected - after).abs() < 1e-12);
        }
        Ok(())
    }

    #[test]
    fn sparse_dense_prefill_and_batch_match_under_window_and_reset() -> Result<()> {
        for mix in [
            Mixer::Relative(2),
            Mixer::Filtered {
                groups: 2,
                window: 8,
                slots: 0,
            },
        ] {
            let m = enabled(mix)?;
            let m = Decoder::from_json(&m.to_json()?)?;
            let text = b"rs0qrstuvwxyz--abcd01234abcd";
            let mut batch = Batch {
                size: 1,
                patches: Some(Tensor::from_vec(vec![1, 2, 4], vec![1.; 8])?),
                text: text.to_vec(),
                positions: vec![text.len() + 1, 0, 9, text.len() + 1],
            };
            let scores = m.logits(&batch)?;
            let mut s = m.session();
            for prefill in [true, false] {
                s.reset();
                let last = text.len() - 1;
                if prefill {
                    s.prefill(&[1.; 8], &text[..last])?;
                } else {
                    s.prefill(&[1.; 8], &[])?;
                    for &id in &text[..last] {
                        s.byte(id)?;
                    }
                }
                let actual = s.byte(text[last])?;
                for (a, b) in actual.iter().zip(scores.data()) {
                    assert!((a - b).abs() < 1e-9);
                }
                assert_eq!(s.suffix_read().unwrap().byte, b'0');
                s.reset();
                s.prefill(&[], b"abc")?;
                s.byte(b'd')?;
                assert!(s.suffix_read().is_none());
                s.reset();
                s.prefill(&[], b"ab0------------------a")?;
                s.byte(b'b')?;
                assert!(s.suffix_read().is_none());
            }
            batch.text.extend_from_slice(b"wxyz");
            assert_eq!(text_prefix(&batch, 1), b"");
            assert_eq!(text_prefix(&batch, 2), &text[..8]);
            for (a, b) in m.logits(&batch)?.data().iter().zip(scores.data()) {
                assert!((a - b).abs() < 1e-9);
            }
        }
        Ok(())
    }

    #[test]
    fn calibrating_a_probed_batch_changes_no_gradients_and_respects_invalid_targets() -> Result<()>
    {
        let cfg = AdamWConfig::new(0.9, 0.98, 1e-8, 0., 1.)?;
        let model = enabled(Mixer::Adaptive(4))?.with_suffix_window(0)?;
        let mut plain = model.clone().trainer(cfg)?;
        assert!(model.clone().with_suffix_window(49).is_err());
        assert!(model.clone().with_suffix_window(2).is_err());
        let mut t = model.with_suffix_window(16)?.trainer(cfg)?;
        let b = Batch {
            size: 2,
            patches: None,
            text: b"ab0abxy1xy".to_vec(),
            positions: vec![4],
        };
        for probe in [None, Some(Utility::Hybrid)] {
            let loss = t.train_with_probe(&b, b"01", 0.002, probe)?;
            assert_eq!(loss, plain.train_with_probe(&b, b"01", 0.002, probe)?);
        }
        assert_eq!(
            t.decoder()
                .suffix
                .as_ref()
                .unwrap()
                .bins
                .values()
                .map(|v| v.observations)
                .sum::<u64>(),
            4
        );
        let before = t.decoder().to_json()?;
        assert!(t.train_with_probe(&b, b"0", 0.002, None).is_err());
        assert_eq!(t.decoder().to_json()?, before);
        assert_eq!(
            plain.decoder().to_json()?,
            t.decoder().clone().with_suffix_window(0)?.to_json()?
        );
        let mut bad: serde_json::Value = serde_json::from_str(&before).unwrap();
        bad["suffix"]["window"] = serde_json::json!(49);
        assert!(Decoder::from_json(&bad.to_string()).is_err());
        Ok(())
    }

    #[test]
    fn concentration_is_causal_and_preserves_only_compatible_bins() -> Result<()> {
        assert_eq!(concentration(b"abcdefghijklmnop"), 0);
        assert_eq!(concentration(b"abababababababab"), 3);
        assert_eq!(
            concentration(&[b"x".repeat(64), b"y".repeat(64)].concat()),
            3
        );
        let mut m = enabled(Mixer::Relative(2))?.with_suffix_concentration(true)?;
        let s = m.suffix.as_mut().unwrap();
        assert!(s.bins.is_empty());
        let mut scores = vec![0.; 256];
        let short = b"abcdefaabcaab";
        let dense = b"aaaaaaaabcaab";
        let read = proposal(short).unwrap();
        let other = proposal(dense).unwrap();
        assert_eq!((read.byte, read.matched), (other.byte, other.matched));
        assert_ne!(
            s.estimate(short, &read, &scores).key,
            s.estimate(dense, &other, &scores).key
        );
        let key = s.estimate(short, &read, &scores).key;
        s.bins.insert(
            key,
            Bin {
                observations: 64,
                gains: [0.8; 8],
            },
        );
        assert!(s.adjust(dense, &mut scores)?.is_none());
        assert!(s.adjust(short, &mut scores)?.is_some());
        let model = Decoder::from_json(&m.to_json()?)?;
        assert_eq!(model.suffix, m.suffix);
        assert!(model.suffix_concentration());
        assert!(
            model
                .with_suffix_concentration(false)?
                .suffix
                .unwrap()
                .bins
                .is_empty()
        );
        Ok(())
    }
}
