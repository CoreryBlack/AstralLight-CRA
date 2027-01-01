//! For a complete, one-hop role the normal read is q(PV). The query q
//! depends only on the anchor and P only on the set of predecessor keys.
//! Prepare qP once for each supported anchor. Every value is still read
//! from the current request, in input order, with the usual output gate.
use super::*;
use crate::multimodal::{WriteRule, spans::Roles, workspace::links};

pub(super) struct Coefficients {
    positions: [u8; 256],
    n: usize,
    weights: Vec<f64>,
}

impl RoleRows {
    fn feature(&self, id: u8, width: usize) -> &[f64] {
        let at = usize::from(id) * width;
        &self.normalized[at..at + width]
    }
}

impl Decoder {
    /// Like `prepare_inference(true)`, additionally prepare complete,
    /// nonrepeating single-read roles. The ordinary path still handles
    /// partial sets, multistep reads and forced policies. Precomputing in
    /// canonical key order may change floating-point rounding.
    pub fn prepare_single_reads(&self) -> Result<PreparedDecoder<'_>> {
        let mut view = self.prepare_inference(true)?;
        let (Some(profile), Some(rows)) = (&self.spans, &mut view.roles) else {
            return Ok(view);
        };
        if !self.role_prior() {
            return Ok(view);
        }
        let norm = Affine::bind(&self.weights, "final");
        let r = Readout::bind(self);
        let d = self.config.width;
        let s = self.config.mixer.workspace().unwrap();
        let sets: std::collections::BTreeSet<_> = profile
            .complete_keys()
            .filter(|(prototype, _)| self.depth(*prototype, false) == 1)
            .map(|(_, ids)| ids)
            .collect();
        for ids in sets {
            let n = ids.len();
            let mut positions = [u8::MAX; 256];
            let mut keys = Vec::with_capacity(n * s);
            for (i, &id) in ids.iter().enumerate() {
                positions[usize::from(id)] = i as u8;
                let at = usize::from(id) * s;
                keys.extend_from_slice(&rows.keys[at..at + s]);
            }
            let mut p = vec![0.; s * n];
            links::weights(&keys, s, WriteRule::Salient, &mut p, None)?;
            let mut weights = vec![0.; n * n];
            for (i, &id) in ids.iter().enumerate() {
                let mut address = r.query.linear(&norm.norm(rows.feature(id, d)));
                for (x, k) in address.iter_mut().zip(&keys[i * s..(i + 1) * s]) {
                    *x += k;
                }
                let q = math::softmax_forward(&address)?;
                links::combine(&q, &p, &mut weights[i * n..(i + 1) * n]);
            }
            if !math::all_finite(&weights) {
                return Err(Error::NonFinite("prepared read coefficients".into()));
            }
            rows.tables.push(Coefficients {
                positions,
                n,
                weights,
            });
        }
        Ok(view)
    }
}

impl PreparedDecoder<'_> {
    /// Additional resident payload beyond role_bytes: byte-to-column map,
    /// coefficients and table descriptors. No allocator overhead.
    pub fn single_read_bytes(&self) -> usize {
        self.roles.as_ref().map_or(0, |r| {
            r.tables.capacity() * std::mem::size_of::<Coefficients>()
                + r.tables
                    .iter()
                    .map(|t| t.weights.capacity() * std::mem::size_of::<f64>())
                    .sum::<usize>()
        })
    }
}

impl Coefficients {
    fn coefficients(&self, piece: &[u8], query: u8, roles: Roles) -> Option<&[f64]> {
        let i = self.positions[usize::from(query)];
        if i == u8::MAX || roles.count() != self.n {
            return None;
        }
        // Distinct members + same cardinality implies exact coverage.
        let mut used = 0u64;
        for j in roles.keys() {
            let col = self.positions[usize::from(piece[j])];
            if col == u8::MAX || used & (1 << col) != 0 {
                return None;
            }
            used |= 1 << col;
        }
        let at = usize::from(i) * self.n;
        Some(&self.weights[at..at + self.n])
    }
}

impl Session<'_> {
    pub(in crate::multimodal::stream) fn single_read(
        &self,
        piece: &[u8],
        query: u8,
        roles: Roles,
        prototype: usize,
        action: &mut Decision,
    ) -> Option<Result<Vec<f64>>> {
        let rows = self.role_rows?;
        if rows.tables.is_empty() || self.decoder.depth(prototype, false) != 1 {
            return None;
        }
        let (table, coefficients) = rows
            .tables
            .iter()
            .find_map(|t| Some((t, t.coefficients(piece, query, roles)?)))?;
        let d = self.decoder.config.width;
        let mut read = vec![0.; d];
        for j in roles.keys() {
            let col = table.positions[usize::from(piece[j])];
            let weight = coefficients[usize::from(col)];
            for (a, v) in read.iter_mut().zip(rows.feature(piece[j + 1], d)) {
                *a += weight * v;
            }
        }
        action.slot_count = 0;
        action.selected_links = table.n;
        action.precomputed_links = table.n;
        let mut state = rows.feature(query, d).to_vec();
        let normalized = self.norm.norm(&state);
        Some(self.apply_read(&mut state, normalized, read))
    }
}
