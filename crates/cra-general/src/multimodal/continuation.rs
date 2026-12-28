//! Reuse a recognized symbol as a new starting state for the shared main
//! path. Only the training history of whole-sequence predictions is retained.
//! There is no vocabulary mask, answer table or second generation head.
use super::*;

#[derive(Clone, Default, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Accuracy {
    count: u32,
    exact: f64,
    // Exponent of the training sequence length. A letter starting an
    // ordinary long passage need not preclude a reliable short response.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    bands: BTreeMap<u32, (u32, f64)>,
}
#[derive(Clone, Default, Serialize, Deserialize)]
#[serde(transparent)]
pub(super) struct Profile(BTreeMap<u8, Accuracy>);

impl Decoder {
    /// Calibrate standalone continuations using dense causal training rows.
    /// Turning this off discards the history. Prediction is opt-in via
    /// Session::feedback so a caller can always append ordinary tokens.
    pub fn with_continuation(mut self, enabled: bool) -> Self {
        if enabled {
            self.continuation.get_or_insert_with(Profile::default);
        } else {
            self.continuation = None;
        }
        self
    }
    pub fn continuation_enabled(&self) -> bool {
        self.continuation.is_some()
    }
    /// Discard the length breakdown for a same-weights pooled control.
    pub fn pooled_continuation(mut self) -> Self {
        if let Some(p) = &mut self.continuation {
            for h in p.0.values_mut() {
                h.bands.clear();
            }
        }
        self
    }
    pub fn continuation_profile_bytes(&self) -> usize {
        self.continuation
            .as_ref()
            .map_or(0, |p| serde_json::to_vec(p).unwrap().len())
    }
    pub fn continuation_starts(&self) -> usize {
        self.continuation
            .as_ref()
            .map_or(0, |p| p.0.values().filter(|v| v.ready()).count())
    }
}
impl Accuracy {
    fn ready(&self) -> bool {
        if self.bands.is_empty() {
            self.count >= 64 && self.exact >= 0.9
        } else {
            self.bands
                .values()
                .any(|&(count, exact)| count >= 64 && exact >= 0.9)
        }
    }
}

impl Profile {
    pub(super) fn has_bands(&self) -> bool {
        self.0.values().any(|h| !h.bands.is_empty())
    }

    pub(super) fn validate(&self, context: usize) -> Result<()> {
        if self.0.values().any(|a| {
            a.count == 0
                || !(0.0..=1.).contains(&a.exact)
                || a.bands.iter().any(|(&band, &(count, exact))| {
                    band == 0
                        || band > context.ilog2()
                        || count == 0
                        || !(0.0..=1.).contains(&exact)
                })
                || a.bands.values().fold(0u32, |n, t| n.saturating_add(t.0)) > a.count
        }) {
            return Err(Error::Config("invalid continuation history".into()));
        }
        Ok(())
    }

    pub(super) fn observe(&mut self, observations: Vec<(u8, bool)>, length: usize) {
        for (id, correct) in observations {
            let a = self.0.entry(id).or_default();
            let update = |count: &mut u32, exact: &mut f64| {
                *count = count.saturating_add(1);
                *exact += (f64::from(correct) - *exact) / f64::from((*count).min(64));
            };
            update(&mut a.count, &mut a.exact);
            let (count, exact) = a.bands.entry(length.ilog2()).or_default();
            update(count, exact);
        }
    }

    pub(super) fn propose(&self, d: &Decision, scores: &[f64]) -> Option<u8> {
        if !d.transferred || !d.merged || d.ambiguous || !d.verified_gain.is_some_and(|g| g > 0.) {
            return None;
        }
        let id = concept::winner(scores);
        self.0.get(&id).is_some_and(Accuracy::ready).then_some(id)
    }
}

// Called only on a validated batch. For a genuine shifted sequence,
// matching every greedy decision on its given prefixes implies the same
// output under free generation from the first byte, for this main head.
pub(super) fn measure(
    batch: &Batch,
    graph: &Graph,
    targets: &[u8],
    dual: bool,
) -> Result<Vec<(u8, bool)>> {
    let len = batch.text.len() / batch.size;
    if batch.patches.is_some() || len < 2 || batch.positions.iter().copied().ne(0..len) {
        return Ok(vec![]);
    }
    let scores = graph.tape.node_value(graph.logits).data();
    let stride = if dual { 512 } else { 256 };
    if targets.len() != batch.text.len() || scores.len() / stride != targets.len() {
        return Err(Error::Shape("invalid continuation targets".into()));
    }
    let mut result = Vec::with_capacity(batch.size);
    for ((input, answer), rows) in batch
        .text
        .chunks_exact(len)
        .zip(targets.chunks_exact(len))
        .zip(scores.chunks_exact(stride * len))
    {
        if input[1..] == answer[..len - 1] {
            let exact = rows
                .chunks_exact(stride)
                .zip(answer)
                .all(|(pair, &y)| concept::winner(&pair[..256]) == y);
            result.push((input[0], exact));
        }
    }
    Ok(result)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn calibration_requires_competence_and_can_be_revoked() -> Result<()> {
        let mut p = Profile::default();
        let mut d = Decision {
            transferred: true,
            merged: true,
            verified_gain: Some(0.25),
            ..Decision::default()
        };
        let mut scores = vec![0.; 256];
        scores[97] = 1.;
        p.observe(vec![(97, true); 63], 7);
        assert_eq!(p.propose(&d, &scores), None);
        p.observe(vec![(97, true)], 7);
        assert_eq!(p.propose(&d, &scores), Some(97));
        d.ambiguous = true;
        assert_eq!(p.propose(&d, &scores), None);
        d.ambiguous = false;
        p.observe(vec![(97, false); 80], 64);
        assert_eq!(p.propose(&d, &scores), Some(97));
        assert!(p.0[&97].exact < 0.9);
        p.observe(vec![(97, false); 32], 6);
        assert_eq!(p.propose(&d, &scores), None);
        Ok(())
    }
    #[test]
    fn training_uses_only_dense_shifted_examples_and_commits_after_success() -> Result<()> {
        let m = Decoder::new(
            Config {
                mixer: Mixer::Adaptive(4),
                width: 8,
                ff: 16,
                layers: 1,
                context: 16,
                patch_width: 4,
            },
            42,
        )?;
        let cfg = AdamWConfig::new(0.9, 0.99, 1e-8, 0., 1.)?;
        let mut plain = m.clone().trainer(cfg)?;
        let mut t = m.with_continuation(true).trainer(cfg)?;
        let mut b = Batch {
            size: 2,
            patches: None,
            text: b"abcdxy".to_vec(),
            positions: vec![0, 1, 2],
        };
        for probe in [Some(Utility::Hybrid), None] {
            let y = b"bcdxxz";
            assert_eq!(
                plain.train_with_probe(&b, y, 0.001, probe)?,
                t.train_with_probe(&b, y, 0.001, probe)?
            );
        }
        let p = t.decoder().continuation.as_ref().unwrap();
        assert_eq!(p.0.len(), 1);
        assert_eq!(p.0[&b'a'].count, 2);
        assert_eq!(
            plain.decoder().to_json()?,
            t.decoder().clone().with_continuation(false).to_json()?
        );
        let before = t.decoder().to_json()?;
        assert!(t.train(&b, b"bc", 0.002).is_err());
        assert!(t.train(&b, b"bcdxyz", f64::NAN).is_err());
        assert_eq!(t.decoder().to_json()?, before);
        b.positions = vec![0, 2];
        t.train(&b, b"bdxz", 0.002)?;
        assert_eq!(t.decoder().continuation.as_ref().unwrap().0[&b'a'].count, 2);
        let mut bad: serde_json::Value = serde_json::from_str(&before).unwrap();
        assert_eq!(bad["version"], 17);
        let mut wrong = bad.clone();
        wrong["continuation"]["97"]["bands"]["90"] = serde_json::json!([1, 0.]);
        assert!(Decoder::from_json(&wrong.to_string()).is_err());
        let pooled = t.decoder().clone().pooled_continuation();
        let restored = Decoder::from_json(&pooled.to_json()?)?;
        assert_eq!(
            serde_json::from_str::<serde_json::Value>(&restored.to_json()?).unwrap()["version"],
            16
        );
        bad["continuation"]["97"]["exact"] = serde_json::json!(1.5);
        assert!(Decoder::from_json(&bad.to_string()).is_err());
        bad["continuation"]["97"]["exact"] = serde_json::json!(0.);
        bad["continuation"]["97"]["count"] = serde_json::json!(0);
        assert!(Decoder::from_json(&bad.to_string()).is_err());
        Ok(())
    }
}
