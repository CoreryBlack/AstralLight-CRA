//! An isolated read over learned periodic predecessor positions. The same
//! differentiable computation is used by the packed training graph.
use super::*;
use crate::multimodal::spans::Roles;
use crate::multimodal::workspace::links;

pub(super) enum Memory<'a> {
    Dense(&'a [f64]),
    Links {
        probabilities: &'a [f64],
        values: &'a [f64],
    },
}

impl Memory<'_> {
    pub(super) fn read(&self, q: &[f64], out: &mut [f64], scratch: &mut Vec<f64>) {
        match self {
            Self::Dense(rows) => links::combine(q, rows, out),
            Self::Links {
                probabilities,
                values,
            } => {
                scratch.resize(values.len() / out.len(), 0.);
                links::combine(q, probabilities, scratch);
                links::combine(scratch, values, out);
            }
        }
    }
    fn bytes(&self) -> usize {
        let count = match self {
            Self::Dense(rows) => rows.len(),
            Self::Links {
                probabilities,
                values,
            } => probabilities.len() + values.len(),
        };
        count * std::mem::size_of::<f64>()
    }
}

impl Session<'_> {
    pub(super) fn read_roles(
        &self,
        piece: &[u8],
        address: u8,
        roles: Roles,
        prototype: usize,
        action: &mut Decision,
    ) -> Result<Vec<f64>> {
        let Readout { norm, key, .. } = self.readout.as_ref().unwrap();
        let d = self.decoder.config.width;
        let s = action.slot_count;
        let n = roles.count();
        let mut values = Vec::with_capacity(n * d);
        let (keys, state) = if let Some(index) = self.role_rows {
            let mut keys = Vec::with_capacity((n + 1) * s);
            let mut push = |id: u8| {
                let offset = usize::from(id) * s;
                keys.extend_from_slice(&index.keys[offset..offset + s]);
            };
            for j in roles.keys() {
                push(piece[j]);
                let offset = usize::from(piece[j + 1]) * d;
                values.extend_from_slice(&index.normalized[offset..offset + d]);
            }
            push(address);
            let offset = usize::from(address) * d;
            (keys, index.normalized[offset..offset + d].to_vec())
        } else {
            let row = |id: u8| {
                let i = usize::from(id) * d;
                &self.embeddings[i..i + d]
            };
            let mut sources = Vec::with_capacity((n + 1) * d);
            for j in roles.keys() {
                norm.append_norm(row(piece[j]), &mut sources);
                norm.append_norm(row(piece[j + 1]), &mut values);
            }
            norm.append_norm(row(address), &mut sources);
            (key.role_keys(&sources, d)?, sources[n * d..].to_vec())
        };
        if !math::all_finite(&keys) || !math::all_finite(&values) {
            return Err(Error::NonFinite("selected links".into()));
        }
        let storage;
        let bank = if links::prefer(n, s, d) {
            let mut probabilities = vec![0.; n * s];
            links::weights(
                &keys[..n * s],
                s,
                crate::multimodal::WriteRule::Salient,
                &mut probabilities,
                None,
            )?;
            storage = probabilities;
            Memory::Links {
                probabilities: &storage,
                values: &values,
            }
        } else {
            storage = pool(&keys[..n * s], &values, n, s, d)?;
            if !math::all_finite(&storage) {
                return Err(Error::NonFinite("selected bank".into()));
            }
            Memory::Dense(&storage)
        };
        action.segment_cache_bytes = action.segment_cache_bytes.max(bank.bytes());
        action.slot_writes += s * n;
        action.selected_links += n;
        let normalized = self.norm.norm(&state);
        let depth = self.decoder.depth(prototype, false);
        action.reads += depth;
        self.finish_read(
            bank,
            state,
            normalized,
            keys[n * s..].to_vec(),
            false,
            depth,
        )
    }
}

fn pool(keys: &[f64], values: &[f64], n: usize, s: usize, d: usize) -> Result<Vec<f64>> {
    #[cfg(all(feature = "accelerate", target_os = "macos"))]
    if crate::multimodal::workspace::pool::supported(n, s, d) {
        use cra_accelerate::{Op::Plain, product};
        let mut weights = vec![0.; n * s];
        crate::multimodal::workspace::links::weights(
            keys,
            s,
            crate::multimodal::WriteRule::Salient,
            &mut weights,
            None,
        )?;
        return product(&weights, Plain, values, Plain, s, d, n)
            .ok_or_else(|| Error::Shape("selected bank".into()));
    }
    let mut mass = vec![f64::NEG_INFINITY; s];
    let mut bank = vec![0.; d * s];
    for (k, v) in keys.chunks_exact(s).zip(values.chunks_exact(d)).take(n) {
        for (j, slot) in bank.chunks_exact_mut(d).enumerate() {
            let w = crate::multimodal::workspace::normalized_gate(&mut mass[j], k[j]);
            for (z, &x) in slot.iter_mut().zip(v) {
                *z += w * (x - *z);
            }
        }
    }
    Ok(bank)
}
