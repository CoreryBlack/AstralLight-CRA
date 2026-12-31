//! Apply the same learned read to shorter evidence, using each intermediate
//! vocabulary prediction solely as the address of the next read.
use super::*;
use crate::multimodal::{
    concept::winner,
    routing::normalized_sum,
    spans::{Layout, Partition, Roles},
};

enum Pieces<'a> {
    Flexible(Partition),
    Fixed {
        layout: &'a Layout,
        prefix: &'a [u8],
        roles: Option<Roles>,
    },
}

impl Pieces<'_> {
    fn stages(&self) -> usize {
        match self {
            Self::Flexible(p) => p.stages(),
            Self::Fixed { layout, prefix, .. } => prefix.len() / layout.width(),
        }
    }
    fn select(&self, address: u8, used: u16) -> Option<(usize, &[u8], Option<Roles>, usize)> {
        match self {
            Self::Flexible(p) => p
                .select(address, used)
                .map(|(i, b, r, n)| (i, b, Some(r), n)),
            Self::Fixed {
                layout,
                prefix,
                roles,
            } => {
                let i = layout.select(prefix, address, used)?;
                let n = layout.width();
                Some((i, &prefix[i * n..(i + 1) * n], *roles, n))
            }
        }
    }
}

pub(super) struct Proposal {
    pub(super) hidden: Vec<f64>,
    pub(super) gain: f64,
    pub(super) permutation: Option<crate::multimodal::spans::Permutation>,
}

impl Session<'_> {
    pub(super) fn clear_evidence(&mut self) {
        self.prefix.clear();
        self.images.clear();
        self.pending_bytes.clear();
        self.span_bytes.clear();
        self.bank.clear();
        self.log_mass.clear();
        self.previous_key.clear();
        self.source_sum.clear();
    }
    /// The ordinary lazy bank can consume its prefix on any earlier query.
    /// A short independent history makes segmentation causal and independent
    /// of which earlier scores a caller requested. One extra byte marks overflow.
    pub(super) fn retain_span(&mut self, bytes: &[u8]) {
        if self.viable_roles == 0 || matches!(self.route, Policy::Off) {
            return;
        }
        if let Some(profile) = &self.decoder.spans {
            if profile.supported_only() && matches!(self.route, Policy::Learned { .. }) {
                self.viable_roles = profile.advance(self.viable_roles, &self.span_bytes, bytes);
                if self.viable_roles == 0 {
                    // A deferred fallback may still need the exact original
                    // byte IDs and images. Release them after materialization.
                    if self.delay == 0 {
                        self.clear_evidence();
                    }
                    return;
                }
            }
            let room = (profile.capacity() + 1).saturating_sub(self.span_bytes.len());
            self.span_bytes
                .extend_from_slice(&bytes[..room.min(bytes.len())]);
        }
    }

    pub(super) fn recompose(
        &self,
        main: Option<(&[f64], &[f64])>,
        action: &mut Decision,
        partition: Option<Partition>,
    ) -> Result<Option<Proposal>> {
        let Some(profile) = self.decoder.spans.as_ref() else {
            return Ok(None);
        };
        let Some(mut address) = action
            .concept
            .or_else(|| self.pending_bytes.last().copied())
        else {
            return Ok(None);
        };
        let grouped;
        let mut permutations = vec![];
        let pieces =
            if let Some(mut plan) = partition.or_else(|| profile.transfer(&self.span_bytes)) {
                action.role_gain = profile.prior_gain(&plan, self.pending_bytes.last().copied());
                action.transferred = true;
                action.regrouped = plan.reordered(&self.span_bytes);
                permutations = std::mem::take(&mut plan.permutations)
                    .into_iter()
                    .map(Some)
                    .collect();
                action.renamed = !permutations.is_empty();
                Pieces::Flexible(plan)
            } else if let Some(layout) = profile.plan(self.span_bytes.len()) {
                grouped = layout.regroup(&self.span_bytes);
                action.regrouped = grouped.is_some();
                Pieces::Fixed {
                    layout,
                    prefix: grouped.as_deref().unwrap_or(&self.span_bytes),
                    roles: self.decoder.roles(layout.width()),
                }
            } else {
                return Ok(None);
            };
        let stages = pieces.stages();
        let readout = self.readout.as_ref().unwrap();
        let d = self.decoder.config.width;
        let mut used = 0u16;
        let mut weakest = f64::INFINITY;
        let mut scratch = matches!(pieces, Pieces::Fixed { roles: None, .. })
            .then(|| self.decoder.routed_session(Policy::Always))
            .transpose()?;
        let mut sum = vec![0.; d];
        for stage in 0..stages {
            let Some((i, piece, roles, prototype)) = pieces.select(address, used) else {
                action.ambiguous = action.transferred;
                if action.reads == 0 {
                    action.regrouped = false;
                }
                return Ok(None);
            };
            let permutation = permutations.get_mut(i).and_then(Option::take);
            used |= 1 << i;
            let len = piece.len();
            sum.fill(0.);
            for &id in piece {
                let j = id as usize * d;
                for (a, b) in sum.iter_mut().zip(&self.embeddings[j..j + d]) {
                    *a += b;
                }
            }
            // The same candidate must be available under forced and learned
            // outer policies, including when evaluating missed opportunities.
            let mut context = normalized_sum(&sum)?;
            let cost = self.decoder.route_cost.unwrap_or(0.08);
            if stages > 1
                && !action.role_gain.is_some_and(|v| v > cost)
                && readout.utility.score(&context)? <= cost
            {
                return Ok(None);
            }
            // The full query anchor and link-only writes make the read
            // independent of a separate backbone pass over this piece.
            let prepared = if stages == 1
                && action.role_gain.is_some()
                && !action.renamed
                && matches!(self.route, Policy::Learned { .. })
            {
                roles.and_then(|layout| self.single_read(piece, address, layout, prototype, action))
            } else {
                None
            };
            let hidden = if let Some(result) = prepared {
                result?
            } else if let Some(layout) = roles {
                self.read_roles(
                    piece,
                    permutation.as_ref().map_or(address, |p| p.encode(address)),
                    layout,
                    prototype,
                    action,
                )?
            } else {
                let scratch = scratch.as_mut().unwrap();
                scratch.reset();
                scratch.pending_bytes.extend_from_slice(piece);
                scratch.pending_bytes.push(address);
                scratch.offset = len;
                let depth = self.decoder.depth(len, false);
                action.reads += depth;
                let (x, query) =
                    main.ok_or_else(|| Error::Config("dense read requires main state".into()))?;
                let state = scratch.reconstruct(x, query, action.slot_count, None, depth)?;
                action.slot_writes += action.slot_count * (len - 1);
                action.segment_cache_bytes = action.segment_cache_bytes.max(scratch.cached_bytes());
                state
            };
            context.extend_from_slice(&hidden);
            let gain = readout.verify.score(&context)?;
            if !action.transferred && stages > 1 && gain <= 0. {
                return Ok(None);
            }
            weakest = weakest.min(gain);
            if stage + 1 == stages {
                action.segments = stages;
                return Ok(Some(Proposal {
                    hidden,
                    gain: weakest,
                    permutation,
                }));
            }
            let scores = self.head.project(&hidden, permutation);
            if !math::all_finite(&scores) {
                return Err(Error::NonFinite("intermediate prediction".into()));
            }
            address = winner(&scores);
            action.intermediate += 1;
        }
        Ok(None)
    }
}
