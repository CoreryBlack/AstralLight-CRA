//! A fully anchored read can be decided without computing the causal hidden
//! rows over the long input. Retain the actual inputs so that either a veto
//! or a subsequent token can still materialize the exact main path once.
use super::*;

impl Session<'_> {
    /// Main path rows not yet evaluated. At the end of a request these
    /// are net skipped rows. Image hypotheses and slot reads are separate.
    pub fn deferred_rows(&self) -> usize {
        self.prior_skipped + if self.delay == 0 { 0 } else { self.offset }
    }

    pub(super) fn try_defer(&mut self, patches: &[f64], bytes: &[u8], n: usize) -> Result<bool> {
        let Policy::Learned { cost } = self.route else {
            return Ok(false);
        };
        if self.offset != 0
            || n >= self.decoder.config.context
            || self.decoder.covered(n)
            || !self.decoder.role_prior()
            || bytes.len() < 2
        {
            return Ok(false);
        }
        // Require an opening decision already guaranteed by the past
        // alone, including the utility checks inside a multi-stage read.
        let p = self.decoder.spans.as_ref().unwrap();
        let Some(plan) = p.transfer(bytes) else {
            return Ok(false);
        };
        if !p
            .prior_gain(&plan, None)
            .is_some_and(|g| g > cost.max(self.decoder.route_cost.unwrap_or(0.08)))
        {
            return Ok(false);
        }
        self.failed = true;
        let cfg = self.decoder.config;
        for row in patches.chunks_exact(cfg.patch_width) {
            self.prefix.extend(self.project_patch(row));
        }
        if !math::all_finite(&self.prefix) {
            return Err(Error::NonFinite("image projection".into()));
        }
        self.source_sum.resize(cfg.width, 0.);
        for &id in bytes {
            let i = usize::from(id) * cfg.width;
            for (a, b) in self
                .source_sum
                .iter_mut()
                .zip(&self.embeddings[i..i + cfg.width])
            {
                *a += *b;
            }
        }
        if let Some(e) = &mut self.inverse {
            e.append(&self.prefix, bytes, cfg.width);
        }
        self.pending_bytes.extend_from_slice(bytes);
        self.retain_span(bytes);
        if let Some(suffix) = &self.decoder.suffix {
            suffix.append(&mut self.suffix_bytes, bytes);
        }
        self.text_started = true;
        self.delay = n;
        self.offset = n;
        self.failed = false;
        Ok(true)
    }

    // Only the per-layer caches have been delayed. Positions, source
    // histories, suffix and offset already refer to the consumed prefix.
    pub(super) fn materialize(&mut self) -> Result<()> {
        let n = std::mem::take(&mut self.delay);
        if n == 0 {
            return Ok(());
        }
        let d = self.decoder.config.width;
        let mut x = Vec::with_capacity(self.offset * d);
        x.extend_from_slice(&self.prefix);
        let count = self.offset - self.prefix.len() / d;
        for &id in &self.pending_bytes[..count] {
            let i = usize::from(id) * d;
            x.extend_from_slice(&self.embeddings[i..i + d]);
        }
        for (v, p) in x.iter_mut().zip(self.positions) {
            *v += p;
        }
        if !math::all_finite(&x) {
            return Err(Error::NonFinite("deferred positions".into()));
        }
        // Reproduce the same batch boundary as ordinary prefill. The
        // optional previously answered query always used a single step.
        let depth = self.layers.len();
        #[cfg(all(feature = "accelerate", target_os = "macos"))]
        let first = if self.can_batch(n) {
            for (i, layer) in self.layers.iter_mut().enumerate() {
                layer.prefill(&mut x[..n * d], self.decoder.config.mixer, n, i + 1 < depth)?;
            }
            n * d
        } else {
            0
        };
        #[cfg(not(all(feature = "accelerate", target_os = "macos")))]
        let first = 0;
        for (j, row) in x[first..].chunks_exact_mut(d).enumerate() {
            for (i, layer) in self.layers.iter_mut().enumerate() {
                layer.step(row, i + 1 < depth, &mut self.buffers, first / d + j)?;
            }
            if !math::all_finite(row) {
                return Err(Error::NonFinite("deferred hidden".into()));
            }
        }
        Ok(())
    }

    /// Called only for the first query of an eligible prefix. No main
    /// hidden state is substituted into the slot reader or the verifier.
    pub(super) fn answer_deferred(&mut self, x: &mut [f64]) -> Result<Vec<f64>> {
        let p = self.decoder.spans.as_ref().unwrap();
        let plan = p
            .transfer(&self.span_bytes)
            .ok_or_else(|| Error::Config("lost evidence plan".into()))?;
        let prior = p
            .prior_gain(&plan, None)
            .ok_or_else(|| Error::Config("lost role history".into()))?;
        let context = super::super::routing::normalized_sum(&self.source_sum)?;
        let raw = self.readout.as_ref().unwrap().utility.score(&context)?;
        let mut act = Decision {
            expected_gain: Some(raw.max(prior)),
            slot_count: self.decoder.config.mixer.workspace().unwrap(),
            concept: self.image_hypothesis()?,
            ..Decision::default()
        };
        let candidate = self.recompose(None, &mut act, Some(plan))?;
        self.queried = true;
        if let Some(super::recompose::Proposal {
            hidden,
            gain,
            permutation,
        }) = candidate
        {
            act.verified_gain = Some(gain);
            act.merged = gain > 0.;
            if act.merged {
                self.decision = Some(act);
                return Ok(self.head.project(&hidden, permutation));
            }
        } else if act.ambiguous {
            if act.reads == 0 && act.concept.is_none() {
                act.slot_count = 0;
            }
        } else {
            return Err(Error::Config("incomplete deferred read".into()));
        }
        self.decision = Some(act);
        self.materialize()?;
        for layer in &mut self.layers {
            layer.step(x, true, &mut self.buffers, self.offset)?;
        }
        if !math::all_finite(x) {
            return Err(Error::NonFinite("fallback hidden".into()));
        }
        Ok(self.head.linear(&self.norm.norm(x)))
    }
}
