//! Immutable inference view. Learned role writes use position-independent
//! byte embeddings. A table of their normalization and address projections
//! can be shared by every session on this exact set of weights.
use super::*;
mod single;
use single::Coefficients;

pub(super) struct RoleRows {
    pub(super) normalized: Vec<f64>,
    pub(super) keys: Vec<f64>,
    tables: Vec<Coefficients>,
}

/// Shares immutable input-side features, never a question or answer. The
/// borrow prevents parameter updates while the prepared view can be used.
/// No new parameters or checkpoint fields are introduced.
pub struct PreparedDecoder<'a> {
    decoder: &'a Decoder,
    roles: Option<RoleRows>,
}

impl Decoder {
    /// Precompute role keys and normalized byte rows once, if requested and
    /// enabled by the model. Otherwise retain the ordinary streaming path.
    pub fn prepare_inference(&self, index_roles: bool) -> Result<PreparedDecoder<'_>> {
        let roles = if index_roles && self.role_writes() {
            let Readout { norm, key, .. } = Readout::bind(self);
            let d = self.config.width;
            let embeddings = self.weights.tensor("bytes").unwrap().data();
            let mut normalized = Vec::with_capacity(embeddings.len());
            for row in embeddings.chunks_exact(d) {
                norm.append_norm(row, &mut normalized);
            }
            let keys = key.role_keys(&normalized, d)?;
            if !math::all_finite(&normalized) || !math::all_finite(&keys) {
                return Err(Error::NonFinite("prepared role rows".into()));
            }
            Some(RoleRows {
                normalized,
                keys,
                tables: Vec::new(),
            })
        } else {
            None
        };
        Ok(PreparedDecoder {
            decoder: self,
            roles,
        })
    }
}

impl PreparedDecoder<'_> {
    pub fn decoder(&self) -> &Decoder {
        self.decoder
    }
    /// Shared f64 table storage, separate from each session's live history.
    pub fn role_bytes(&self) -> usize {
        self.roles.as_ref().map_or(0, |t| {
            (t.normalized.len() + t.keys.len()) * std::mem::size_of::<f64>()
        })
    }
    pub fn session(&self) -> Session<'_> {
        let mut s = self.decoder.session();
        s.role_rows = self.roles.as_ref();
        s
    }
    pub fn routed_session(&self, policy: Policy) -> Result<Session<'_>> {
        let mut s = self.decoder.routed_session(policy)?;
        s.role_rows = self.roles.as_ref();
        Ok(s)
    }
}

impl Affine<'_> {
    pub(super) fn role_keys(&self, x: &[f64], width: usize) -> Result<Vec<f64>> {
        #[cfg(all(feature = "accelerate", target_os = "macos"))]
        return self.rows(x, x.len() / width);
        #[cfg(not(all(feature = "accelerate", target_os = "macos")))]
        Ok(x.chunks_exact(width)
            .flat_map(|row| self.linear(row))
            .collect())
    }
}
