//! Learn when an observed relation can be queried in the opposite direction.
//!
//! A pair presents the same patches twice with two different one-byte
//! selectors and two different multi-byte answers. Learn the *set* of
//! selectors, answer support and reliability. Optional amortized reads also
//! learn a vector per phrase. An inverse query can score the observed phrase
//! under both forward hypotheses using this decoder's own weights.
use super::*;
mod association;
const MAX_FAMILIES: usize = 8;
const MAX_WORDS: usize = 128;
const MAX_LENGTH: usize = 32;
const PREFIX: usize = 8;

#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum InverseMode {
    /// Use the shortest prefix distinguishing this phrase in training.
    Adaptive,
    /// Same route, score the entire phrase.
    Full,
    /// Control: score every supported phrase even if already mastered.
    Always,
    /// Use the adaptive comparison and mix it into the entire model
    /// distribution with a reliability estimated during training.
    Mixture,
    /// Same mixture with a full-length comparison.
    MixtureFull,
    /// Use one learned vector per phrase whenever possible.
    Associative,
    /// Reuse only empirically reliable vector reads, otherwise run the
    /// original pair of forward hypotheses on a distinguishing prefix.
    Cascade,
}
impl InverseMode {
    pub(super) fn amortized(self) -> bool {
        matches!(self, Self::Associative | Self::Cascade)
    }
}

#[derive(Clone, Default, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Accuracy {
    n: u32,
    mean: f64,
}
impl Accuracy {
    fn update(&mut self, correct: bool) {
        self.n = self.n.saturating_add(1);
        self.mean += (f64::from(correct) - self.mean) / self.n.min(128) as f64;
    }
    fn valid(&self) -> bool {
        (0.0..=1.).contains(&self.mean) && (self.n != 0 || self.mean == 0.)
    }
}

#[derive(Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Phrase {
    prefixes: Vec<u64>,
    forward: Accuracy,
    reverse: Accuracy,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    readout: Option<association::Readout>,
}
#[derive(Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Family {
    patches: usize,
    length: usize,
    selectors: [u8; 2],
    #[serde(default, skip_serializing_if = "Option::is_none")]
    calibration: Option<association::Calibration>,
    phrases: BTreeMap<u64, Phrase>,
    overflow: bool,
}
#[derive(Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Profile {
    mode: InverseMode,
    families: Vec<Family>,
    overflow: bool,
}

impl Decoder {
    /// Collect aggregate support from paired training batches. Disabling
    /// this feature drops its statistics; changing mode retains them.
    pub fn with_inverse_read(mut self, mode: Option<InverseMode>) -> Self {
        if let Some(mode) = mode {
            self.inverse
                .get_or_insert_with(|| Profile {
                    mode,
                    families: vec![],
                    overflow: false,
                })
                .mode = mode;
        } else {
            self.inverse = None;
        }
        self
    }
    pub fn inverse_mode(&self) -> Option<InverseMode> {
        self.inverse.as_ref().map(|p| p.mode)
    }
    /// Learned coefficients and cumulative training dot products, including
    /// every amortized update. These coefficients are part of parameters().
    pub fn inverse_readout_size(&self) -> (usize, u64) {
        self.inverse.as_ref().map_or((0, 0), Profile::size)
    }
    pub fn inverse_profile_json_bytes(&self) -> usize {
        self.inverse.as_ref().map_or(0, |p| {
            serde_json::to_vec(p)
                .expect("valid inverse statistics")
                .len()
        })
    }
}

// Stable fingerprints are support tests, not a privacy guarantee. Colliding
// prefixes extend the comparison. A detected full collision retires the family.
fn digest(raw: &[u8]) -> u64 {
    raw.iter().fold(0xcbf29ce484222325, |z, &b| {
        (z ^ b as u64).wrapping_mul(0x100000001b3)
    })
}
fn prefixes(raw: &[u8]) -> Vec<u64> {
    (1..=raw.len().min(PREFIX))
        .map(|n| digest(&raw[..n]))
        .collect()
}
pub(super) struct Observation {
    patches: usize,
    selectors: [u8; 2],
    phrase: Vec<u8>,
    reverse: bool,
    exact: bool,
    association: Option<(Vec<f64>, bool)>,
}
/// Measure on the detached, main-path training scores, before the step.
/// No task identifiers, label strings, classes or human rules enter here.
pub(super) fn measure(
    b: &Batch,
    g: &Graph,
    targets: &[u8],
    dual: bool,
    mode: InverseMode,
) -> Result<Vec<Observation>> {
    let Some(pixels) = &b.patches else {
        return Ok(vec![]);
    };
    let p = pixels.shape()[1];
    let n = b.text.len() / b.size;
    if !(2..=MAX_LENGTH).contains(&n) || b.size % 2 != 0 {
        return Ok(vec![]);
    }
    let reverse = b.positions == [p + n - 1];
    if !reverse && b.positions.iter().copied().ne(p..p + n) {
        return Ok(vec![]);
    }
    let width = if reverse { 1 } else { n };
    let stride = if dual { 512 } else { 256 };
    let scores = g.tape.node_value(g.logits).data();
    if targets.len() != width * b.size || scores.len() / stride != targets.len() {
        return Err(Error::Shape("invalid inverse targets".into()));
    }
    let image_width = pixels.numel() / b.size;
    let mut obs = vec![];
    for (pair, images) in pixels.data().chunks_exact(2 * image_width).enumerate() {
        if images[..image_width] != images[image_width..] {
            continue;
        }
        let start = pair * 2;
        let question = |i| &b.text[i * n..(i + 1) * n];
        let answer = |i| &targets[i * width..(i + 1) * width];
        let phrase = |i| if reverse { question(i) } else { answer(i) };
        let role = |i| {
            if reverse {
                answer(i)[0]
            } else {
                question(i)[0]
            }
        };
        let mut selectors = [role(start), role(start + 1)];
        selectors.sort_unstable();
        if selectors[0] == selectors[1] || phrase(start) == phrase(start + 1) {
            continue;
        }
        if !reverse && (start..start + 2).any(|i| question(i)[1..] != answer(i)[..n - 1]) {
            continue;
        }
        for i in start..start + 2 {
            let exact = answer(i).iter().enumerate().all(|(j, &y)| {
                let offset = (i * width + j) * stride;
                concept::winner(&scores[offset..offset + 256]) == y
            });
            let association = if !reverse && mode.amortized() {
                let input = g.tape.node_value(g.inputs);
                let d = input.shape()[1];
                let start = i * (p + n) * d;
                association::features(&input.data()[start..start + p * d], p)
                    .map(|x| (x, role(i) == selectors[0]))
            } else {
                None
            };
            obs.push(Observation {
                association,
                patches: p,
                selectors,
                phrase: phrase(i).to_vec(),
                reverse,
                exact,
            });
        }
    }
    Ok(obs)
}

pub(super) struct Plan {
    pub selectors: [u8; 2],
    pub length: usize,
    pub gain: f64,
    pub weight: Option<f64>,
}
impl Profile {
    pub(super) fn observe(&mut self, obs: Vec<Observation>) {
        for x in obs {
            if self.overflow {
                return;
            }
            let n = x.phrase.len();
            let family = if let Some(f) = self
                .families
                .iter_mut()
                .find(|a| a.patches == x.patches && a.selectors == x.selectors && a.length == n)
            {
                f
            } else {
                if self.families.len() >= MAX_FAMILIES {
                    self.overflow = true;
                    return;
                }
                self.families.push(Family {
                    patches: x.patches,
                    length: n,
                    selectors: x.selectors,
                    phrases: BTreeMap::new(),
                    calibration: None,
                    overflow: false,
                });
                self.families.last_mut().unwrap()
            };
            if family.overflow {
                continue;
            }
            let key = digest(&x.phrase);
            if family.phrases.len() >= MAX_WORDS && !family.phrases.contains_key(&key) {
                family.overflow = true;
                continue;
            }
            let entry = family.phrases.entry(key).or_insert_with(|| Phrase {
                prefixes: prefixes(&x.phrase),
                forward: Accuracy::default(),
                reverse: Accuracy::default(),
                readout: None,
            });
            if entry
                .prefixes
                .iter()
                .enumerate()
                .any(|(i, &v)| v != digest(&x.phrase[..=i]))
            {
                family.overflow = true;
                continue;
            }
            if let Some((features, first)) = x.association {
                let r = entry.readout.get_or_insert_with(Default::default);
                r.train(
                    family.calibration.get_or_insert_with(Default::default),
                    &features,
                    first,
                );
            }
            let counter = if x.reverse {
                &mut entry.reverse
            } else {
                &mut entry.forward
            };
            counter.update(x.exact);
        }
    }
    pub(super) fn limit(&self) -> (usize, usize) {
        if self.overflow {
            return (0, 0);
        }
        self.families
            .iter()
            .filter(|f| !f.overflow)
            .fold((0, 0), |(p, n), f| (p.max(f.patches), n.max(f.length)))
    }
    pub(super) fn validate(&self, context: usize, width: usize) -> Result<()> {
        let mut seen = std::collections::BTreeSet::new();
        let bad = self.families.len() > MAX_FAMILIES
            || self.families.iter().any(|f| {
                !seen.insert((f.patches, f.length, f.selectors))
                    || f.selectors[0] >= f.selectors[1]
                    || f.patches == 0
                    || f.patches.checked_add(f.length).is_none_or(|i| i > context)
                    || !(2..=MAX_LENGTH).contains(&f.length)
                    || f.calibration.as_ref().is_some_and(|v| !v.valid())
                    || f.phrases.is_empty()
                    || f.phrases.len() > MAX_WORDS
                    || f.phrases.iter().any(|(&k, w)| {
                        w.prefixes.len() != f.length.min(PREFIX)
                            || (f.length <= PREFIX && w.prefixes.last() != Some(&k))
                            || w.readout.as_ref().is_some_and(|v| {
                                f.calibration.is_none()
                                    || !v.valid(f.patches.saturating_mul(width), w.forward.n)
                            })
                            || !w.forward.valid()
                            || !w.reverse.valid()
                            || w.forward.n.max(w.reverse.n) == 0
                    })
            });
        if bad {
            Err(Error::Config("invalid inverse profile".into()))
        } else {
            Ok(())
        }
    }
    pub(super) fn plan(&self, p: usize, bytes: &[u8], cost: f64) -> Option<Plan> {
        if self.overflow || bytes.is_empty() {
            return None;
        }
        let id = digest(bytes);
        let mut matching = self.families.iter().filter(|f| {
            !f.overflow && f.patches == p && f.length == bytes.len() && f.phrases.contains_key(&id)
        });
        let f = matching.next()?;
        if matching.next().is_some() {
            return None;
        }
        let w = &f.phrases[&id];
        // Require demonstrations in both directions, but do not require
        // this particular phrase to have been queried in reverse.
        if w.forward.n < 64
            || f.phrases.values().map(|t| t.reverse.n as u64).sum::<u64>() < 128
            || w.prefixes
                .iter()
                .enumerate()
                .any(|(i, &x)| x != digest(&bytes[..=i]))
        {
            return None;
        }
        let baseline = if w.reverse.n >= 32 {
            w.reverse.mean
        } else {
            0.5
        };
        let gain = w.forward.mean - baseline;
        if self.mode != InverseMode::Always && gain <= cost {
            return None;
        }
        let length = if self.mode.amortized()
            || matches!(self.mode, InverseMode::Adaptive | InverseMode::Mixture)
        {
            w.prefixes
                .iter()
                .enumerate()
                .find_map(|(i, x)| {
                    f.phrases
                        .values()
                        .filter(|v| v.prefixes[i] == *x)
                        .nth(1)
                        .is_none()
                        .then_some(i + 1)
                })
                .unwrap_or(f.length)
        } else {
            f.length
        };
        Some(Plan {
            selectors: f.selectors,
            length,
            gain,
            // A finite number of observations can never eliminate the
            // original model distribution. Two virtual misses smooth
            // even a perfectly predicted training phrase.
            weight: (self.mode.amortized()
                || matches!(self.mode, InverseMode::Mixture | InverseMode::MixtureFull))
            .then(|| {
                let n = f64::from(w.forward.n.min(128));
                w.forward.mean * n / (n + 2.)
            }),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    pub(super) fn calibrated(mixer: Mixer) -> Result<Decoder> {
        let mut m = Decoder::new(
            Config {
                mixer,
                width: 8,
                ff: 24,
                layers: 2,
                context: 32,
                patch_width: 4,
            },
            755,
        )?
        .with_inverse_read(Some(InverseMode::Adaptive));
        let profile = m.inverse.as_mut().unwrap();
        for _ in 0..128 {
            for word in [b"alphabet", b"alterego", b"pinkblue", b"goldstar"] {
                for reverse in [false, true] {
                    if reverse && word.starts_with(b"al") {
                        continue;
                    }
                    profile.observe(vec![Observation {
                        patches: 2,
                        selectors: *b"XY",
                        phrase: word.to_vec(),
                        reverse,
                        exact: true,
                        association: None,
                    }]);
                }
            }
        }
        Ok(m)
    }

    #[test]
    fn only_an_unfamiliar_direction_with_a_trained_forward_relation_opens() -> Result<()> {
        let model = calibrated(Mixer::Transformer(2))?;
        let p = model.inverse.as_ref().unwrap();
        assert!(p.plan(2, b"goldstar", 0.).is_none());
        assert!(p.plan(2, b"alphabet", 0.5).is_none());
        assert!(p.plan(1, b"alphabet", 0.).is_none());
        assert!(p.plan(2, b"unknown!", 0.).is_none());
        assert!(p.plan(2, b"alpha", 0.).is_none());
        let plan = p.plan(2, b"alphabet", 0.08).unwrap();
        assert_eq!(plan.length, 3);
        assert_eq!(plan.selectors, *b"XY");
        let mut bad: serde_json::Value = serde_json::from_str(&model.to_json()?).unwrap();
        bad["inverse"]["families"][0]["selectors"] = serde_json::json!([88, 88]);
        assert!(Decoder::from_json(&bad.to_string()).is_err());
        Ok(())
    }

    #[test]
    fn inverse_preserves_mass_future_and_direct_mode_under_any_prefill() -> Result<()> {
        for mixer in [
            Mixer::Transformer(2),
            Mixer::Filtered {
                groups: 2,
                slots: 0,
                window: 4,
            },
        ] {
            let m = calibrated(mixer)?;
            let mut model = Decoder::from_json(&m.to_json()?)?;
            // Keep both candidate sequences plausible. A third, unrelated
            // symbol must still be allowed to win even after a merge.
            let b = model.weights.tensor_mut("head.bias").unwrap().data_mut();
            for &c in b"alp" {
                b[c as usize] = 5.;
            }
            b[b'!' as usize] = 7.;
            let patches = [0.1, 0.4, 0.7, 0.8, -0.4, 0.1, 0.2, 0.3];
            let mut active = model.session();
            let mut direct = model.routed_session(Policy::Off)?;
            let mut step = model.session();
            active.prefill(&patches, b"alphabe")?;
            direct.prefill(&patches, b"alphabe")?;
            for row in patches.chunks_exact(4) {
                step.prefill_patch(row)?;
            }
            for &id in b"alphabe" {
                step.prefill_byte(id)?;
            }
            let a = active.byte(b't')?;
            let r = active.inverse_read().unwrap();
            assert_eq!((r.projections, r.patch_rows), (6, 4));
            assert!(r.merged);
            let plain = direct.byte(b't')?;
            assert!(direct.inverse_read().is_none());
            let sequential = step.byte(b't')?;
            assert_eq!(concept::winner(&a), concept::winner(&plain));
            for j in 0..256 {
                assert!((a[j] - sequential[j]).abs() < 1e-10);
                if !b"XY".contains(&(j as u8)) {
                    assert!((plain[j] - a[j]).abs() < 1e-10);
                }
            }
            let mass = |s: &[f64]| s.iter().map(|v| v.exp()).sum::<f64>();
            assert!((mass(&a) / mass(&plain) - 1.).abs() < 1e-12);
            assert_eq!(active.byte(b'z')?, direct.byte(b'z')?);
            assert!(active.inverse_read().is_none());
            active.reset();
            assert!(active.inverse_read().is_none());
            active.prefill(&patches, b"goldsta")?;
            active.byte(b'r')?;
            assert!(active.inverse_read().is_none());
        }
        Ok(())
    }
}

#[cfg(test)]
mod api_tests {
    use super::*;
    #[test]
    fn inverse_routing_needs_no_workspace_and_keeps_duplicate_outputs() -> Result<()> {
        let model = super::tests::calibrated(Mixer::Transformer(2))?
            .with_inverse_read(Some(InverseMode::Mixture));
        let data = vec![0.2, 0.3, 0.5, 0.7, 0.8, 0.9, 1., 0.1];
        let batch = Batch {
            size: 1,
            patches: Some(Tensor::from_vec(vec![1, 2, 4], data.clone())?),
            text: b"alphabet".to_vec(),
            positions: vec![9, 4, 9],
        };
        let routed = model.routed(&batch, Policy::default())?;
        let mut s = model.session();
        s.prefill(&data, b"alphabe")?;
        let scores = s.byte(b't')?;
        assert_eq!(model.logits(&batch)?, routed.logits);
        for (x, y) in routed.logits.data()[..256].iter().zip(scores) {
            assert!((x - y).abs() < 1e-10);
        }
        assert_eq!(&routed.logits.data()[..256], &routed.logits.data()[512..]);
        assert_eq!(routed.inverse_reads[0], routed.inverse_reads[2]);
        assert!(routed.inverse_reads[0].is_some_and(|r| r.projections == 6));
        assert!(routed.inverse_reads[1].is_none());
        let off = model.routed(&batch, Policy::Off)?;
        assert!(off.inverse_reads.iter().all(Option::is_none));
        assert!(model.routed(&batch, Policy::Always).is_err());
        Ok(())
    }
}
