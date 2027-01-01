//! Opaque symbol messages for either build.
use super::{
    GeneralCraLm, TokenBatch,
    working::{EventBatch, WorkingMode},
};
use crate::{Result, core::evolution::ReadMode};

pub const V: usize = 15;
pub const N: usize = 10;
pub const Z: usize = 2;
pub fn atoms() -> Vec<Vec<usize>> {
    (0..Z)
        .flat_map(|c| (0..N).map(move |i| vec![i, c + N, 14]))
        .collect()
}
pub fn events(seq: &[Vec<usize>]) -> Result<EventBatch> {
    Ok(EventBatch {
        events: TokenBatch::from_i64(vec![V, 1], (0..V as i64).collect(), None)?,
        steps: (0..seq[0].len())
            .map(|t| seq.iter().map(|r| r[t] as u32).collect())
            .collect(),
    })
}
impl GeneralCraLm {
    pub fn port_signals(&self, mode: WorkingMode) -> Result<Vec<f64>> {
        let b = events(&atoms())?;
        let f = self.forward_events(&b, ReadMode::Full, mode)?;
        Ok(f.logits().data().to_vec())
    }
}
