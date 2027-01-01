//! Candidate-only updates on reliable, fully anchored reads. The decision
//! uses input and previous probes only. No answer or task identifier can
//! enter the predicate. Periodic comparisons remain the caller's job.
use super::*;

#[derive(Clone, Copy, Debug)]
pub struct RoleUpdate {
    pub loss: f64,
    /// Total selected predecessor links across the whole batch.
    pub links: usize,
    /// Total reconstruction passes across the whole batch.
    pub reads: usize,
}

impl Trainer {
    /// If every example is covered by a reliable training role, differentiate
    /// only its reconstructed exit. Return None without changing anything
    /// otherwise, so the caller can train both exits. A direct update shares
    /// the normal AdamW clock and decay. Unused parameters have zero data
    /// gradient but their existing momentum is still applied. No main-path
    /// score, counterfactual reward or suffix calibration is fabricated.
    pub fn try_train_reconstruction(
        &mut self,
        batch: &Batch,
        targets: &[u8],
        lr: f64,
        objective: PairLoss<'_>,
    ) -> Result<Option<RoleUpdate>> {
        self.decoder.dimensions(batch)?;
        objective.validate(targets)?;
        let Some(depth) = self
            .decoder
            .spans
            .as_ref()
            .and_then(|p| p.direct_depth(&self.decoder, batch))
        else {
            return Ok(None);
        };
        let Some(n) = self.decoder.selected_links(batch) else {
            return Ok(None);
        };
        let graph = self
            .decoder
            .update_graph(batch, Exit::Reconstruction(depth))?;
        let (loss, grads) = graph.paired_gradients(targets, objective)?;
        self.apply_gradients(lr, &grads)?;
        self.last_probe = None;
        Ok(Some(RoleUpdate {
            loss,
            links: n * batch.size,
            reads: depth * batch.size,
        }))
    }

    pub(super) fn apply_gradients(
        &mut self,
        lr: f64,
        grads: &BTreeMap<String, Vec<f64>>,
    ) -> Result<()> {
        #[cfg(all(feature = "accelerate", target_os = "macos"))]
        self.optimizer
            .step_linked_vectorized(lr, grads, &mut self.decoder.weights)?;
        #[cfg(not(all(feature = "accelerate", target_os = "macos")))]
        self.optimizer
            .step_linked(lr, grads, &mut self.decoder.weights)?;
        Ok(())
    }
}
