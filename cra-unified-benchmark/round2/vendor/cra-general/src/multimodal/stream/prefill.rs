//! Fuse full-prefix projections, without recording a tape or producing
//! logits for unqueried rows. Only the final layer's cache has to survive
//! its prefill. The caller still decides which next row to predict.
use super::{Affine, History, Layer, Mixer, Policy, Session, math};
use crate::multimodal::{WriteRule, attention, dual};
use crate::{Error, Result};
use cra_accelerate::{Op::*, product};

impl Affine<'_> {
    pub(super) fn rows(&self, x: &[f64], n: usize) -> Result<Vec<f64>> {
        let out = self.bias.len();
        let mut y = product(x, Plain, self.weight, Transpose, n, out, x.len() / n)
            .ok_or_else(|| Error::Shape("prefill projection".into()))?;
        for row in y.chunks_exact_mut(out) {
            for (x, &v) in row.iter_mut().zip(self.bias) {
                *x += v;
            }
        }
        Ok(y)
    }
    fn normalized_rows(&self, x: &[f64]) -> Vec<f64> {
        let mut out = Vec::with_capacity(x.len());
        for row in x.chunks_exact(self.bias.len()) {
            self.append_norm(row, &mut out);
        }
        out
    }
}

fn finite(x: &[f64]) -> Result<()> {
    if math::all_finite(x) {
        Ok(())
    } else {
        Err(Error::NonFinite("prefill state".into()))
    }
}

impl Layer<'_> {
    pub(super) fn prefill(
        &mut self,
        x: &mut [f64],
        mixer: Mixer,
        n: usize,
        output: bool,
    ) -> Result<()> {
        let d = x.len() / n;
        let h = self.norm1.normalized_rows(x);
        let (query, address) = self.attention.as_ref().expect("prefill mixer");
        let mut q = if output { query.rows(&h, n)? } else { vec![] };
        let mut k = address.rows(&h, n)?;
        let v = match &self.content {
            Some(a) => a.rows(&h, n)?,
            None => h,
        };
        finite(&k)?;
        finite(&v)?;
        let mut mixed = if output { vec![0.; x.len()] } else { vec![] };
        match &mut self.history {
            History::Dual(state) => {
                if state.is_empty() {
                    state.resize(2 * d, 0.);
                }
                let g = k.len() / (2 * n);
                dual::gates(
                    &mut k,
                    2 * g,
                    &mut self.slow_mass,
                    self.ordered_writes.then_some(address.bias),
                    0,
                );
                for x in &mut q {
                    *x = math::sigmoid(*x);
                }
                if output {
                    let reads = q.len() / n;
                    for i in 0..n {
                        dual::step(
                            &q[i * reads..(i + 1) * reads],
                            &k[i * 2 * g..(i + 1) * 2 * g],
                            &v[i * d..(i + 1) * d],
                            state,
                            &mut mixed[i * d..(i + 1) * d],
                        );
                    }
                } else {
                    for (gates, values) in k.chunks_exact(2 * g).zip(v.chunks_exact(d)) {
                        dual::append(gates, values, state);
                    }
                }
                finite(state)?;
            }
            History::Kv(heads) => {
                let w = d / heads.len();
                if output {
                    attention::apply::<false>(
                        n,
                        &mixer.distance_slopes(heads.len()),
                        w,
                        (&q, &k, &v),
                        &mut mixed,
                    )?;
                }
                for (i, head) in heads.iter_mut().enumerate() {
                    for j in 0..n {
                        let start = j * d + i * w;
                        head.append(&k[start..start + w], &v[start..start + w]);
                    }
                }
            }
            _ => unreachable!("prefill mixer"),
        }
        if let Some(f) = self.filter.as_mut() {
            for (i, values) in v.chunks_exact(d).enumerate() {
                if output {
                    f.step(values, Some(&mut mixed[i * d..(i + 1) * d]), &mut q);
                } else {
                    f.step(values, None, &mut q);
                }
            }
        }
        if output {
            for (z, v) in x.iter_mut().zip(self.out.rows(&mixed, n)?) {
                *z += v;
            }
            let mut h = self.expand.rows(&self.norm2.normalized_rows(x), n)?;
            self.activation.apply(&mut h);
            for (z, v) in x.iter_mut().zip(self.contract.rows(&h, n)?) {
                *z += v;
            }
            finite(x)?;
        }
        Ok(())
    }
}

impl Session<'_> {
    pub(super) fn can_batch(&self, n: usize) -> bool {
        let cfg = self.decoder.config;
        (8..=1024).contains(&n)
            && n.saturating_mul(cfg.width.max(cfg.ff)) <= i32::MAX as usize
            && matches!(
                cfg.mixer,
                Mixer::Dual { .. }
                    | Mixer::Carry { .. }
                    | Mixer::Filtered { .. }
                    | Mixer::Selective { .. }
                    | Mixer::Bilinear { .. }
                    | Mixer::Transformer(_)
                    | Mixer::Relative(_)
                    | Mixer::RelativeSlots { .. }
            )
    }
    pub(super) fn initial_prefix(&mut self, patches: &[f64], bytes: &[u8], n: usize) -> Result<()> {
        self.failed = true;
        let cfg = self.decoder.config;
        let d = cfg.width;
        let mut x = Vec::with_capacity(n * d);
        // Preserve the exact patch projection for the deferred evidence bank.
        for patch in patches.chunks_exact(cfg.patch_width) {
            x.extend(self.project_patch(patch));
        }
        let image_len = x.len();
        if let Some(e) = &mut self.inverse {
            e.append(&x, bytes, d);
        }
        for &id in bytes {
            let i = id as usize * d;
            x.extend_from_slice(&self.embeddings[i..i + d]);
        }
        finite(&x)?;
        if (self.decoder.context_router || self.decoder.evidence_router)
            && matches!(self.route, Policy::Learned { .. })
        {
            self.source_sum.resize(d, 0.);
            let first = if self.decoder.evidence_router {
                image_len
            } else {
                0
            };
            for row in x[first..].chunks_exact(d) {
                for (u, v) in self.source_sum.iter_mut().zip(row) {
                    *u += v;
                }
            }
        }
        let retain = cfg.mixer.workspace().is_some() && !matches!(self.route, Policy::Off);
        if retain && self.decoder.rule == WriteRule::Linked {
            self.prefix.extend_from_slice(&x[..image_len]);
        }
        for (u, v) in x.iter_mut().zip(self.positions) {
            *u += v;
        }
        finite(&x)?;
        if retain {
            if self.decoder.rule != WriteRule::Linked {
                self.prefix.extend_from_slice(&x[..image_len]);
            }
            self.pending_bytes.extend_from_slice(bytes);
        }
        for (i, layer) in self.layers.iter_mut().enumerate() {
            layer.prefill(&mut x, cfg.mixer, n, i + 1 < cfg.layers)?;
        }
        self.retain_span(bytes);
        if let Some(suffix) = &self.decoder.suffix {
            suffix.append(&mut self.suffix_bytes, bytes);
        }
        self.suffix_read = None;
        self.offset = n;
        self.text_started = !bytes.is_empty();
        self.decision = None;
        self.failed = false;
        Ok(())
    }
}
