//! Bounded training statistics for optional replay of a learned read on
//! shorter pieces of a novel input. No stored examples, task IDs or answers.
use super::*;

mod records;
mod renaming;
mod transfer;
pub(super) use renaming::Permutation;
pub(super) use transfer::Partition;

const MAX_LAYOUTS: usize = 16;
const MAX_WIDTH: usize = 4096;
const HISTORY: u64 = 32;

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub(super) struct Profile {
    limit: usize,
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    group: bool,
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    sparse: bool,
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    adaptive: bool,
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    flexible: bool,
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    prior: bool,
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    supported_only: bool,
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    record_pairs: bool,
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    renaming: bool,
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub(super) anonymous_chains: bool,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub(super) background: BTreeMap<u8, u32>,
    #[serde(skip)]
    relative_log_p: Vec<f64>,
    #[serde(skip)]
    familiar: [u64; 4],
    // Deterministic, derived cache. Serialization contains only training statistics.
    #[serde(skip)]
    catalog: transfer::Catalog,
    layouts: BTreeMap<usize, Layout>,
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub(super) struct Layout {
    observations: u64,
    mean_gain: f64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    depth: Option<Depth>,
    // How often was this position equal to the last input symbol?
    hits: Vec<u32>,
    // One bit per byte observed at the same recurring role. No values,
    // predicted outputs, order or original sequences are retained.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    peers: BTreeMap<u8, [u64; 4]>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    alphabet: Option<renaming::Alphabet>,
}

/// Compare one read to the configured full depth on different probes of
/// the same width. Exploration uses training probes only, never inference.
#[derive(Clone, Debug, Default, Serialize, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
struct Depth {
    count: [u64; 2],
    gain: [f64; 2],
}
impl Depth {
    fn short(&self, train: bool) -> bool {
        let n = self.count[0].saturating_add(self.count[1]);
        let ready = self.count.iter().all(|&v| v >= HISTORY);
        let prefer = ready && self.gain[0] > 0.15 && self.gain[0] + 0.025 >= self.gain[1];
        if !train || n == 0 {
            return prefer;
        }
        // Balanced pairs to start, then one exploratory update per seven.
        // Randomize the within-block index so periodic curricula do not
        // assign a particular skill to only one depth.
        if n < 96 {
            return n == 1 || n > 1 && n % 2 == SplitMix64::new(0x64ac ^ (n / 2)).next_u64() % 2;
        }
        let explore = n % 7 == SplitMix64::new(0xd432 ^ (n / 7)).next_u64() % 7;
        prefer ^ explore
    }
    fn observe(&mut self, gain: f64) {
        let i = usize::from(!self.short(true));
        self.count[i] = self.count[i].saturating_add(1);
        self.gain[i] += (gain - self.gain[i]) / self.count[i].min(HISTORY) as f64;
    }
}

impl Profile {
    fn new(limit: usize) -> Self {
        Self {
            limit,
            group: false,
            sparse: false,
            adaptive: false,
            flexible: false,
            prior: false,
            supported_only: false,
            record_pairs: false,
            renaming: false,
            anonymous_chains: false,
            background: BTreeMap::new(),
            relative_log_p: vec![],
            familiar: [0; 4],
            catalog: Default::default(),
            layouts: BTreeMap::new(),
        }
    }

    pub(super) fn observe(&mut self, batch: &Batch, stats: ProbeStats) {
        if self.renaming
            && batch.patches.is_none()
            && batch.positions.len() > 1
            && batch
                .positions
                .iter()
                .copied()
                .eq(0..batch.text.len() / batch.size)
        {
            self.observe_background(&batch.text);
        }
        // Only single, final-position text probes describe a complete read.
        if batch.patches.is_some() || batch.positions.len() != 1 {
            return;
        }
        let len = batch.positions[0];
        if !(2..=MAX_WIDTH).contains(&len)
            || batch.text.len() / batch.size != len + 1
            || (self.layouts.len() >= MAX_LAYOUTS && !self.layouts.contains_key(&len))
        {
            return;
        }
        let layout = self.layouts.entry(len).or_insert_with(|| Layout {
            observations: 0,
            mean_gain: 0.,
            depth: None,
            hits: vec![0; len],
            peers: BTreeMap::new(),
            alphabet: None,
        });
        if self.adaptive {
            layout
                .depth
                .get_or_insert_with(Depth::default)
                .observe(stats.mean_gain);
        }
        layout.observations = layout.observations.saturating_add(1);
        layout.mean_gain +=
            (stats.mean_gain - layout.mean_gain) / layout.observations.min(HISTORY) as f64;
        for row in batch.text.chunks_exact(len + 1) {
            for (hit, &symbol) in layout.hits.iter_mut().zip(row) {
                *hit = hit.saturating_add(u32::from(symbol == row[len]));
            }
        }
        if let Some((step, at)) = (self.group && layout.observations >= HISTORY)
            .then(|| layout.period())
            .flatten()
        {
            for row in batch.text.chunks_exact(len + 1) {
                if self.renaming && at + 1 < step {
                    layout
                        .alphabet
                        .get_or_insert_with(Default::default)
                        .observe(&row[..len], step, at);
                }
                let peers = layout.peers.entry(row[len]).or_default();
                for &id in row[at..len].iter().step_by(step) {
                    peers[usize::from(id / 64)] |= 1 << (id % 64);
                }
            }
        }
        if self.flexible {
            self.compile();
        }
    }

    pub(super) fn supported_only(&self) -> bool {
        self.supported_only
    }

    pub(super) fn prior(&self) -> bool {
        self.prior
    }
    pub(super) fn adaptive(&self) -> bool {
        self.adaptive
    }
    pub(super) fn flexible(&self) -> bool {
        self.flexible
    }
    pub(super) fn sparse(&self) -> bool {
        self.sparse
    }

    pub(super) fn roles(&self, len: usize) -> Option<Roles> {
        if !self.sparse {
            return None;
        }
        let layout = self.layouts.get(&len)?;
        if layout.observations < HISTORY {
            return None;
        }
        let (step, at) = layout.period()?;
        // Linked values must be in the same unit and strictly before
        // the query. An incomplete or ambiguous role stays dense.
        if at + 1 >= step {
            return None;
        }
        Some(Roles { step, at, len })
    }

    pub(super) fn grouping(&self) -> bool {
        self.group
    }
    pub(super) fn capacity(&self) -> usize {
        self.layouts
            .last_key_value()
            .map_or(0, |(&max, _)| max * self.limit)
    }

    pub(super) fn plan(&self, n: usize) -> Option<&Layout> {
        // Never replace a directly trained length by repeated shorter reads.
        // Prefer the fewest passes among transposable learned widths.
        if n == 0 || self.layouts.contains_key(&n) {
            return None;
        }
        (2..=self.limit).find_map(|k| {
            if n % k != 0 {
                return None;
            }
            self.layouts
                .get(&(n / k))
                .filter(|layout| layout.observations >= HISTORY && layout.mean_gain > 0.15)
        })
    }

    fn valid(&self, decoder: &Decoder) -> bool {
        (2..=8).contains(&self.limit)
            && decoder.evidence_router
            && decoder.query_blend == 1.
            && (!self.adaptive || decoder.reads > 1)
            && (!self.anonymous_chains || self.renaming)
            && (self.background.is_empty()
                || self.renaming && self.background.values().all(|&v| v > 0))
            && (!self.renaming || self.prior)
            && (!self.supported_only || self.prior)
            && (!self.record_pairs || self.supported_only)
            && (!self.prior || self.flexible)
            && (!self.flexible || (self.group && self.sparse))
            && self.layouts.len() <= MAX_LAYOUTS
            && self.layouts.iter().all(|(&n, l)| {
                (2..=MAX_WIDTH).contains(&n)
                    && n < decoder.config.context
                    && l.hits.len() == n
                    && l.depth.as_ref().is_none_or(|d| {
                        self.adaptive
                            && d.count[0].saturating_add(d.count[1]) <= l.observations
                            && d.gain.iter().all(|v| v.abs() <= 1. + f64::EPSILON)
                    })
                    && l.alphabet
                        .as_ref()
                        .is_none_or(|a| self.renaming && a.valid(n))
                    && (self.group || l.peers.is_empty())
                    && l.observations > 0
                    && l.mean_gain.abs() <= 1. + f64::EPSILON
            })
    }
}

/// Non-overlapping source roles learned from input coincidences alone.
#[derive(Clone, Copy, Debug)]
pub(super) struct Roles {
    step: usize,
    at: usize,
    len: usize,
}
impl Roles {
    pub(super) fn count(self) -> usize {
        self.len / self.step
    }
    pub(super) fn keys(self) -> impl Iterator<Item = usize> {
        (self.at..self.len).step_by(self.step)
    }

    /// Explicit pairs, plus a trailing query row. Use the existing
    /// normalized prefix reduction on these aligned keys and successors.
    pub(super) fn indices(self, rows: usize, width: usize) -> (Vec<u32>, Vec<u32>, Vec<u32>) {
        let n = self.count() + 1;
        let mut keys = Vec::with_capacity(rows * n);
        let mut values = Vec::with_capacity(rows * n);
        let mut queries = Vec::with_capacity(rows);
        for i in 0..rows {
            let offset = (i + 1) * width - self.len - 1;
            for j in self.keys() {
                keys.push((offset + j) as u32);
                values.push((offset + j + 1) as u32);
            }
            keys.push((offset + self.len) as u32);
            values.push((offset + self.len) as u32);
            queries.push((keys.len() - 1) as u32);
        }
        (keys, values, queries)
    }
}

impl Layout {
    pub(super) fn width(&self) -> usize {
        self.hits.len()
    }

    // Infer the shortest recurring element from repeated query positions.
    // Non-periodic evidence stays in its original contiguous blocks.
    fn period(&self) -> Option<(usize, usize)> {
        let mut positions = self
            .hits
            .iter()
            .enumerate()
            .filter_map(|(i, &v)| (v > 0).then_some(i));
        let at = positions.next()?;
        let step = positions.next()? - at;
        if step < 2
            || at >= step
            || self.width() % step != 0
            || !positions.eq((at + 2 * step..self.width()).step_by(step))
        {
            return None;
        }
        Some((step, at))
    }

    /// Stable partition by learned co-occurrence, before seeing any
    /// intermediate result. Use it only for complete, unambiguous groups.
    pub(super) fn regroup(&self, prefix: &[u8]) -> Option<Vec<u8>> {
        if self.peers.is_empty() {
            return None;
        }
        let (step, at) = self.period()?;
        let groups = prefix.len() / self.width();
        let mut roles = Vec::with_capacity(groups);
        let mut filled = [0; 8];
        let mut output = vec![0; prefix.len()];
        for unit in prefix.chunks_exact(step) {
            let role = self.peers.get(&unit[at])?;
            let j = match roles.iter().position(|&p| p == role) {
                Some(j) => j,
                None if roles.len() < groups => {
                    roles.push(role);
                    roles.len() - 1
                }
                None => return None,
            };
            if filled[j] >= self.width() {
                return None;
            }
            let i = j * self.width() + filled[j];
            output[i..i + step].copy_from_slice(unit);
            filled[j] += step;
        }
        (output != prefix).then_some(output)
    }

    pub(super) fn select(&self, prefix: &[u8], query: u8, used: u16) -> Option<usize> {
        let mut best = None;
        let mut top = 0;
        for (index, piece) in prefix.chunks_exact(self.width()).enumerate() {
            if used & (1 << index) != 0 {
                continue;
            }
            let weight: u64 = piece
                .iter()
                .zip(&self.hits)
                .filter_map(|(&id, &count)| (id == query).then_some(u64::from(count)))
                .sum();
            if weight > top {
                best = Some(index);
                top = weight;
            }
        }
        best
    }
}

impl Decoder {
    /// Opt into reuse of reliable shorter reads on an unseen, divisible
    /// evidence length. The limit bounds the number of reads, including
    /// the last one. One disables the feature and drops its statistics.
    pub fn with_recomposition(mut self, limit: usize) -> Result<Self> {
        if limit == 1 {
            self.spans = None;
            return Ok(self);
        }
        let mut profile = self.spans.take().unwrap_or_else(|| Profile::new(limit));
        profile.limit = limit;
        self.restore_profile(Some(profile))
    }

    pub(super) fn restore_profile(mut self, profile: Option<Profile>) -> Result<Self> {
        if profile.as_ref().is_some_and(|p| !p.valid(&self)) {
            return Err(Error::Config("recomposition needs evidence routing, full query anchoring and a valid profile with 2..=8 stages".into()));
        }
        self.spans = profile;
        if let Some(p) = &mut self.spans {
            p.compile();
        }
        Ok(self)
    }

    /// Learn co-occurrence at recurring roles in the same short probes.
    /// Only the optional multi-stage path may reorder evidence this way.
    pub fn with_span_grouping(mut self, enabled: bool) -> Result<Self> {
        if let Some(p) = &mut self.spans {
            p.group = enabled;
            if !enabled {
                p.configure_transfer(false);
            }
            if !enabled {
                for layout in p.layouts.values_mut() {
                    layout.peers.clear();
                }
            }
        } else if enabled {
            return Err(Error::Config("span grouping requires recomposition".into()));
        }
        Ok(self)
    }

    /// When training has identified an unambiguous periodic role, project
    /// and write just those predecessors. Every retained link still competes
    /// via learned softmax over all selected sources for every slot.
    pub fn with_role_writes(mut self, enabled: bool) -> Result<Self> {
        if let Some(p) = &mut self.spans {
            p.sparse = enabled;
            if !enabled {
                p.configure_transfer(false);
            }
        } else if enabled {
            return Err(Error::Config("role writes require a span profile".into()));
        }
        Ok(self)
    }

    /// Transfer learned predecessor roles to differently sized groups. An
    /// unresolvable address on a recognized layout vetoes the learned merge.
    /// This switch changes inference only, never training or stored examples.
    pub fn with_flexible_spans(mut self, enabled: bool) -> Result<Self> {
        if enabled && !(self.span_grouping() && self.role_writes()) {
            return Err(Error::Config(
                "flexible spans need grouping and role writes".into(),
            ));
        }
        if let Some(p) = &mut self.spans {
            p.configure_transfer(enabled);
        }
        Ok(self)
    }

    pub fn flexible_spans(&self) -> bool {
        self.spans.as_ref().is_some_and(Profile::flexible)
    }

    /// For fully covered evidence, use the rolling probe gain as a lower
    /// bound on the opening estimate. The verifier still controls the merge.
    pub fn with_role_prior(mut self, enabled: bool) -> Result<Self> {
        if enabled && !self.flexible_spans() {
            return Err(Error::Config("role prior requires flexible spans".into()));
        }
        if let Some(p) = &mut self.spans {
            p.prior = enabled;
            p.supported_only &= enabled;
            p.record_pairs &= enabled;
            if !enabled {
                p.disable_renaming();
            }
        }
        Ok(self)
    }
    pub fn role_prior(&self) -> bool {
        self.spans.as_ref().is_some_and(Profile::prior)
    }

    /// Only allow learned reconstruction when a previously useful role
    /// covers this complete evidence prefix. Generalization to new lengths
    /// and role orders remains available. Off and Always stay independent.
    pub fn with_supported_routes(mut self, enabled: bool) -> Result<Self> {
        if enabled && !self.role_prior() {
            return Err(Error::Config(
                "supported routes require a role prior".into(),
            ));
        }
        if let Some(p) = &mut self.spans {
            p.supported_only = enabled;
            p.record_pairs &= enabled;
        }
        Ok(self)
    }
    pub fn supported_routes(&self) -> bool {
        self.spans.as_ref().is_some_and(Profile::supported_only)
    }

    /// Learn whether one or all configured reads are justified by previous
    /// probe rewards at this width. The main path still decides to open.
    pub fn with_adaptive_reads(mut self, enabled: bool) -> Result<Self> {
        if enabled && (self.spans.is_none() || self.reads < 2) {
            return Err(Error::Config(
                "adaptive reads require a span profile and at least two reads".into(),
            ));
        }
        if let Some(profile) = &mut self.spans {
            profile.adaptive = enabled;
            if !enabled {
                for layout in profile.layouts.values_mut() {
                    layout.depth = None;
                }
            }
        }
        Ok(self)
    }
    pub fn adaptive_reads(&self) -> bool {
        self.spans.as_ref().is_some_and(Profile::adaptive)
    }

    pub(super) fn depth(&self, len: usize, training: bool) -> usize {
        if self.adaptive_reads()
            && self
                .spans
                .as_ref()
                .and_then(|p| p.layouts.get(&len))
                .and_then(|l| l.depth.as_ref())
                .is_some_and(|d| d.short(training))
        {
            1
        } else {
            self.reads
        }
    }

    /// Read count per probed target on the next update. Does not advance
    /// the exploration clock or examine any targets.
    pub fn probe_depth(&self, batch: &Batch) -> usize {
        match batch.positions.as_slice() {
            [n] if self.adaptive_reads()
                && batch.patches.is_none()
                && batch.size > 0
                && batch.text.len() / batch.size == n.saturating_add(1) =>
            {
                self.depth(*n, true)
            }
            _ => self.reads,
        }
    }

    pub fn role_writes(&self) -> bool {
        self.spans.as_ref().is_some_and(Profile::sparse)
    }

    pub(super) fn roles(&self, n: usize) -> Option<Roles> {
        self.spans.as_ref()?.roles(n)
    }

    pub(super) fn training_roles(&self, batch: &Batch) -> Option<Roles> {
        if !self.role_writes() || batch.size == 0 {
            return None;
        }
        let patches = batch
            .patches
            .as_ref()
            .map_or(0, |x| x.shape().get(1).copied().unwrap_or(0));
        let n = (batch.text.len() / batch.size).checked_sub(1)?;
        if batch.positions != [patches + n] {
            return None;
        }
        self.roles(n)
    }

    /// For arithmetic accounting before an update. None means the regular
    /// prefix algorithm. The returned count is per example on a probed batch.
    pub fn selected_links(&self, batch: &Batch) -> Option<usize> {
        self.training_roles(batch).map(Roles::count)
    }

    pub fn span_grouping(&self) -> bool {
        self.spans.as_ref().is_some_and(|p| p.group)
    }

    pub fn recomposition(&self) -> usize {
        self.spans.as_ref().map_or(1, |p| p.limit)
    }

    /// Serialized statistics are learned state separate from trainable weights.
    pub fn profile_bytes(&self) -> usize {
        self.spans
            .as_ref()
            .map_or(0, |p| serde_json::to_vec(p).expect("finite profile").len())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    mod records;
    mod transfer;

    fn batch(prefix: &[u8], query: u8) -> Batch {
        let mut text = prefix.to_vec();
        text.push(query);
        Batch {
            size: 1,
            patches: None,
            text,
            positions: vec![prefix.len()],
        }
    }

    fn observe(p: &mut Profile, b: &Batch, mean_gain: f64, n: usize) {
        for _ in 0..n {
            p.observe(
                b,
                ProbeStats {
                    mean_gain,
                    primary_accuracy: 0.5,
                },
            );
        }
    }

    #[test]
    fn learns_roles_from_inputs_and_only_reuses_reliable_novel_lengths() {
        let mut p = Profile::new(4);
        let b = batch(b"xayb", b'x');
        observe(&mut p, &b, 0.4, 31);
        assert!(p.plan(8).is_none());
        observe(&mut p, &b, 0.4, 1);
        let layout = p.plan(8).unwrap();
        assert_eq!(layout.select(b"axxxxyzz", b'x', 0), Some(1));
        assert_eq!(layout.select(b"axxxxyzz", b'x', 2), None);
        assert_eq!(layout.select(b"xyzzxxQQ", b'x', 0), Some(0));
        assert_eq!(layout.select(b"xyzzxxQQ", b'x', 1), Some(1));
        assert!(p.plan(9).is_none());
        assert!(p.plan(20).is_none());
        assert_eq!(p.plan(16).unwrap().width(), 4);
        let mut dense = batch(b"xaybzzzz", b'y');
        dense.positions.push(1);
        observe(&mut p, &dense, 0.6, 64);
        assert!(p.plan(8).is_some());
        dense.positions.pop();
        observe(&mut p, &dense, 0.6, 64);
        assert!(p.plan(8).is_none());
        assert_eq!(p.plan(16).unwrap().width(), 8);
        observe(&mut p, &dense, -0.5, 80);
        assert_eq!(p.plan(16).unwrap().width(), 4);
        observe(&mut p, &b, -0.5, 80);
        assert!(p.plan(16).is_none());
    }

    #[test]
    fn grouping_learns_other_periods_and_rejects_partial_or_unknown_groups() -> Result<()> {
        let mut m = model()?.with_span_grouping(true)?;
        let p = m.spans.as_mut().unwrap();
        // Two roles, each of width three. Value symbols occur in both
        // vocabularies. Only the middle position can serve as an address.
        for _ in 0..64 {
            for &q in b"abcd" {
                let input = if q <= b'b' { b"xa1yb2" } else { b"zc1ad2" };
                observe(p, &batch(input, q), 0.7, 1);
            }
        }
        let l = p.plan(12).unwrap();
        assert_eq!(l.period(), Some((3, 1)));
        assert_eq!(l.regroup(b"xaazccybbadd").unwrap(), b"xaaybbzccadd");
        assert_eq!(l.regroup(b"zccxaaybbadd").unwrap(), b"zccaddxaaybb");
        assert_eq!(l.regroup(b"xaaxccybbqta"), None);
        assert_eq!(l.regroup(b"xaaxccybbyba"), None);
        assert_eq!(l.regroup(b"xaaybbzccadd"), None);
        // A symbol repeated at a different offset breaks the periodic
        // role. Retain the original order rather than forcing a split.
        observe(p, &batch(b"xaaybb", b'a'), 0.7, 1);
        assert!(p.plan(12).unwrap().period().is_none());
        let v = m.to_json()?;
        let reloaded = Decoder::from_json(&v)?;
        assert!(reloaded.span_grouping());
        assert_eq!(m.spans, reloaded.spans);
        let plain = reloaded.with_span_grouping(false)?;
        assert!(plain.profile_bytes() < m.profile_bytes());
        assert!(!plain.span_grouping());
        assert!(
            plain
                .with_recomposition(1)?
                .with_span_grouping(true)
                .is_err()
        );
        Ok(())
    }

    fn model() -> Result<Decoder> {
        Decoder::new(
            Config {
                mixer: Mixer::Carry {
                    groups: 2,
                    slots: 8,
                },
                width: 16,
                ff: 32,
                layers: 2,
                context: 64,
                patch_width: 4,
            },
            107,
        )?
        .with_write_rule(WriteRule::Linked)?
        .with_text_evidence(true)?
        .with_evidence_router(true)?
        .with_query_blend(1.)?
        .with_reconstruction_reads(2)?
        .compact_readout()?
        .with_recomposition(4)
    }

    #[test]
    fn observations_follow_successful_probes_and_preserve_gradient_updates() -> Result<()> {
        let cfg = AdamWConfig::new(0.9, 0.98, 1e-8, 0.01, 1.)?;
        let mut a = model()?.trainer(cfg)?;
        let mut plain = model()?.with_recomposition(1)?.trainer(cfg)?;
        let b = batch(b"fbbbcafa", b'f');
        for probe in [None, Some(Utility::Hybrid), Some(Utility::Accuracy)] {
            assert_eq!(
                a.train_with_probe(&b, b"m", 0.002, probe)?,
                plain.train_with_probe(&b, b"m", 0.002, probe)?
            );
        }
        assert!(
            a.train_with_probe(&b, b"", 0.002, Some(Utility::Hybrid))
                .is_err()
        );
        let profile = a.decoder().spans.as_ref().unwrap();
        assert_eq!(profile.layouts[&8].observations, 2);
        assert_eq!(&profile.layouts[&8].hits, &[2, 0, 0, 0, 0, 0, 2, 0]);
        assert_eq!(
            a.decoder().clone().with_recomposition(1)?.to_json()?,
            plain.decoder().to_json()?
        );
        let json = a.decoder().to_json()?;
        assert_eq!(&Decoder::from_json(&json)?.spans, &a.decoder().spans);
        let mut snap: serde_json::Value = serde_json::from_str(&json).unwrap();
        assert_eq!(snap["version"], 6);
        snap["spans"]["layouts"]["8"]["hits"] = serde_json::json!([1, 2]);
        assert!(Decoder::from_json(&snap.to_string()).is_err());
        assert!(model()?.with_evidence_router(false).is_err());
        assert!(model()?.with_query_blend(0.9).is_err());
        for limit in [0, 9] {
            assert!(model()?.with_recomposition(limit).is_err());
        }
        Ok(())
    }

    #[test]
    fn packed_links_are_causal_and_agree_with_the_tape_and_differences() -> Result<()> {
        let mut m = model()?.with_role_writes(true)?;
        for &q in b"abcd" {
            observe(m.spans.as_mut().unwrap(), &batch(b"a0b1c2d3", q), 0.6, 12);
        }
        let mut b = Batch {
            size: 2,
            patches: None,
            text: b"a0b1c2d3cb3c0d2a1a".to_vec(),
            positions: vec![8],
        };
        assert_eq!(m.selected_links(&b), Some(4));
        let m = Decoder::from_json(&m.to_json()?)?;
        assert!(m.role_writes());
        for image in [false, true] {
            let m = m.clone().with_concept_query(image)?;
            if image {
                b.patches = Some(Tensor::from_vec(
                    vec![2, 2, 4],
                    (0..16).map(|i| (i as f64).cos()).collect(),
                )?);
                b.positions = vec![10];
            }
            let graph = m.training_graph(&b, true)?;
            let both = graph.tape.node_value(graph.logits);
            let out = m.routed(&b, Policy::Always)?;
            for (i, d) in out.decisions.iter().enumerate() {
                assert_eq!(d.slot_writes, 4 * 8);
                assert_eq!(d.selected_links, 4);
                check(
                    &both.data()[i * 512 + 256..(i + 1) * 512],
                    &out.logits.data()[i * 256..(i + 1) * 256],
                );
            }
            if !image {
                let (_, grads) = graph.gradients(b"2211")?;
                for name in [
                    "rec.address.weight",
                    "rec.query.weight",
                    "bytes",
                    "rec.out.weight",
                ] {
                    let g = &grads[name];
                    let i = (0..g.len())
                        .max_by(|&i, &j| g[i].abs().total_cmp(&g[j].abs()))
                        .unwrap();
                    assert!(g[i].abs() > 1e-8);
                    let f = |delta| -> Result<f64> {
                        let mut test = m.clone();
                        test.weights.tensor_mut(name).unwrap().data_mut()[i] += delta;
                        Ok(test.graph(&b)?.gradients(b"2211")?.0)
                    };
                    let numeric = (f(1e-5)? - f(-1e-5)?) / 2e-5;
                    assert!((numeric - g[i]).abs() < 2e-6, "{name} {} {numeric}", g[i]);
                }
                let mut dense = batch(b"a0b1c2d3", b'c');
                dense.text.push(b'!');
                dense.positions = vec![9, 8, 3, 8];
                assert_eq!(m.selected_links(&dense), None);
                let scores = m.routed(&dense, Policy::Always)?;
                check(&scores.logits.data()[256..512], &out.logits.data()[..256]);
                check(&scores.logits.data()[768..], &out.logits.data()[..256]);
            }
        }
        Ok(())
    }

    #[test]
    fn chooses_depth_from_prior_rewards_and_accounts_for_actual_reads() -> Result<()> {
        let mut m = model()?.with_adaptive_reads(true)?.with_role_writes(true)?;
        assert!(m.clone().with_reconstruction_reads(1).is_err());
        assert!(
            m.clone()
                .with_recomposition(1)?
                .with_adaptive_reads(true)
                .is_err()
        );
        let a = batch(b"a0b1c2d3", b'a');
        let b = batch(b"e0f1g2h3i4", b'e');
        let mut tried = [0; 2];
        for i in 0..240 {
            for (bytes, truth) in [(b"a0b1c2d3".as_slice(), 1), (b"e0f1g2h3i4".as_slice(), 2)] {
                let sample = batch(bytes, bytes[2 * (i % (bytes.len() / 2))]);
                let requested = m.probe_depth(&sample);
                if truth == 1 {
                    tried[requested - 1] += 1;
                }
                let reward = if requested == truth { 0.85 } else { 0.3 };
                observe(m.spans.as_mut().unwrap(), &sample, reward, 1);
            }
        }
        let d = m.spans.as_ref().unwrap().layouts[&8]
            .depth
            .as_ref()
            .unwrap();
        assert_eq!(d.count, tried);
        assert!(tried[0] > tried[1] && tried[1] >= HISTORY);
        let m = Decoder::from_json(&m.to_json()?)?;
        assert_eq!(m.depth(8, false), 1);
        assert_eq!(m.depth(10, false), 2);
        assert_eq!(m.depth(9, false), 2);
        for (batch, n) in [(&a, 1), (&b, 2)] {
            assert_eq!(m.routed(batch, Policy::Always)?.decisions[0].reads, n);
            assert_eq!(m.routed(batch, Policy::Off)?.decisions[0].reads, 0);
        }
        let snapshot = m.to_json()?;
        let mut trainer = m.trainer(AdamWConfig::new(0.9, 0.98, 1e-8, 0., 1.)?)?;
        trainer.train_with_probe(&a, b"0", 0.001, None)?;
        assert_eq!(
            trainer.decoder().spans,
            Decoder::from_json(&snapshot)?.spans
        );
        Ok(())
    }

    fn reusable() -> Result<Decoder> {
        let mut m = model()?;
        for head in ["utility", "verify"] {
            m.weights
                .tensor_mut(&format!("{head}.weight"))
                .unwrap()
                .data_mut()
                .fill(0.);
            m.weights
                .tensor_mut(&format!("{head}.bias"))
                .unwrap()
                .data_mut()
                .fill(1.);
        }
        observe(
            m.spans.as_mut().unwrap(),
            &batch(b"abcdefgh", b'a'),
            0.8,
            64,
        );
        Ok(m)
    }

    fn check(a: &[f64], b: &[f64]) {
        assert_eq!(a.len(), 256);
        assert_eq!(b.len(), 256);
        for (x, y) in a.iter().zip(b) {
            assert!((x - y).abs() < 1e-10, "{x} vs {y}");
        }
    }

    #[test]
    fn shorter_reads_equal_two_independent_decisions_and_do_not_mutate_evidence() -> Result<()> {
        let m = Decoder::from_json(&reusable()?.to_json()?)?;
        let mut session = m.session();
        let a = *b"a1234567";
        session.prefill(&[], &a)?;
        let address = concept::winner(&session.byte(b'a')?);
        assert_ne!(address, b'a');
        let b = [address, b'a', b'z', 3, 7, 4, 2, 1];
        session.reset();
        session.prefill(&[], &b)?;
        let expected = session.byte(address)?;
        let ordinary = m.clone().with_recomposition(1)?;
        for input in [[a, b].concat(), [b, a].concat()] {
            for dense in [false, true] {
                session.reset();
                if dense {
                    for &id in &input {
                        session.byte(id)?;
                    }
                } else {
                    session.prefill(&[], &input)?;
                }
                check(&session.byte(b'a')?, &expected);
                let act = session.decision().unwrap();
                assert_eq!(
                    (act.segments, act.intermediate, act.slot_writes),
                    (2, 1, 14 * 8)
                );
                assert!(act.segment_cache_bytes > 0 && act.merged);
                let mut reference = ordinary.session();
                reference.prefill(&[], &input)?;
                reference.prefill_byte(b'a')?;
                check(&session.byte(b'Q')?, &reference.byte(b'Q')?);
                let mut off = m.routed_session(Policy::Off)?;
                off.prefill(&[], &input)?;
                off.byte(b'a')?;
                assert_eq!(off.decision().unwrap().slot_writes, 0);
            }
        }
        Ok(())
    }

    #[test]
    fn fallback_counts_failed_work_and_never_reads_overflow_as_a_new_prefix() -> Result<()> {
        let m = reusable()?;
        let ordinary = m.clone().with_recomposition(1)?;
        let a = *b"a1234567";
        let input = [a, a].concat();
        let mut session = m.session();
        session.prefill(&[], &input)?;
        let mut plain = ordinary.session();
        plain.prefill(&[], &input)?;
        check(&session.byte(b'a')?, &plain.byte(b'a')?);
        let act = session.decision().unwrap();
        assert_eq!(
            (act.segments, act.intermediate, act.slot_writes),
            (0, 1, (7 + 15) * 8)
        );
        session.reset();
        session.prefill(&[], &a.repeat(5))?;
        session.byte(b'a')?;
        let act = session.decision().unwrap();
        assert_eq!(
            (act.segments, act.intermediate, act.slot_writes),
            (0, 0, 39 * 8)
        );
        Ok(())
    }
}
