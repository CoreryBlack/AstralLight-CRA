use std::collections::BTreeMap;

use crate::math::finite;
use crate::proposal::ProjectedToken;
use crate::{Error, FixedLayer, TokenTrace};

/// Single-sample, append-only inference. Stores projected K/V and ordered-pair
/// endpoints, not a previous position's candidate states or reads.
pub struct FixedStream<'a> {
    layer: &'a FixedLayer,
    per_head: Vec<BTreeMap<u32, Vec<ProjectedToken>>>,
    rows: usize,
    limit: usize,
    failed: bool,
}

impl FixedLayer {
    pub fn stream(&self, limit: usize) -> Result<FixedStream<'_>, Error> {
        if limit == 0 {
            return Err(Error::Config("stream limit must be positive"));
        }
        Ok(FixedStream {
            layer: self,
            per_head: (0..self.heads.len()).map(|_| BTreeMap::new()).collect(),
            rows: 0,
            limit,
            failed: false,
        })
    }
}

impl FixedStream<'_> {
    pub fn cached_rows_per_head(&self) -> Vec<usize> {
        self.per_head
            .iter()
            .map(|head| head.values().map(Vec::len).sum())
            .collect()
    }

    pub fn push(&mut self, token: Option<(u32, &[f64])>) -> Result<TokenTrace, Error> {
        self.push_row(token, true)
    }

    /// Compute the same increment without retaining diagnostic head traces.
    pub fn push_increment(&mut self, token: Option<(u32, &[f64])>) -> Result<Vec<f64>, Error> {
        self.push_row(token, false).map(|row| row.increment)
    }

    fn push_row(
        &mut self,
        token: Option<(u32, &[f64])>,
        traced: bool,
    ) -> Result<TokenTrace, Error> {
        if self.failed || self.rows == self.limit {
            return Err(Error::Config("stream failed or exceeded its row limit"));
        }
        let output = if let Some((segment, activation)) = token {
            if activation.len() != self.layer.width {
                return Err(Error::Shape("normalized activation"));
            }
            finite(activation, "normalized activation")?;
            match self.append(segment, activation, traced) {
                Ok(trace) => trace,
                Err(error) => {
                    self.failed = true;
                    return Err(error);
                }
            }
        } else {
            TokenTrace {
                increment: vec![0.0; self.layer.width],
                heads: Vec::new(),
            }
        };
        self.rows += 1;
        Ok(output)
    }

    fn append(
        &mut self,
        segment: u32,
        activation: &[f64],
        traced: bool,
    ) -> Result<TokenTrace, Error> {
        let config = self.layer.config;
        let mut heads = Vec::new();
        let mut concat = Vec::new();
        for (head, cache) in self.layer.heads.iter().zip(&mut self.per_head) {
            let prefix = cache.entry(segment).or_default();
            let projected = head.project(activation, self.rows, prefix.len(), config.rope_base)?;
            prefix.push(projected);
            let trace = head.forward_position(activation, prefix, config)?;
            concat.extend_from_slice(&trace.pooled);
            if traced {
                heads.push(trace);
            }
        }
        let increment = self.layer.output.apply(&concat);
        finite(&increment, "attention increment")?;
        Ok(TokenTrace { increment, heads })
    }
}
