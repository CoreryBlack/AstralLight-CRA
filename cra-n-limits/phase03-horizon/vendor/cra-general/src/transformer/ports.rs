//! Same arbitrary logit gradient API for a matched attention control.
use super::*;
impl TrainableTransformer {
    pub fn update_with<F: FnOnce(&[f64]) -> (f64, Vec<f64>)>(
        &mut self,
        seq: &[Vec<usize>],
        lr: f64,
        objective: F,
    ) -> Result<f64> {
        let values = self.optimizer.values();
        let mut gradients: BTreeMap<String, Vec<f64>> = values
            .iter()
            .map(|(name, v)| (name.clone(), vec![0.; v.len()]))
            .collect();
        let mut tapes = Vec::new();
        let mut x = Vec::new();
        for ids in seq {
            let (tape, logits, nodes) = forward_tape(self.config, values, ids, ids.len() - 1)?;
            x.extend_from_slice(tape.value(logits).expect("logits").data());
            tapes.push((tape, logits, nodes));
        }
        let (loss, grad) = objective(&x);
        assert_eq!(x.len(), grad.len());
        assert!(loss.is_finite());
        for ((tape, logits, nodes), g) in tapes
            .into_iter()
            .zip(grad.chunks_exact(self.config.vocab_size))
        {
            let ng = tape.backward(&[(logits, g.to_vec())])?;
            for (name, node) in nodes {
                if let Some(src) = &ng[node.index()] {
                    for (a, b) in gradients.get_mut(&name).unwrap().iter_mut().zip(src) {
                        *a += *b;
                    }
                }
            }
        }
        self.optimizer.step(lr, &gradients)?;
        Ok(loss)
    }
}
impl TrainableTransformer {
    pub fn import_ports(&mut self, values: BTreeMap<String, Vec<f64>>) -> Result<()> {
        if self.step_count() != 0 {
            return Err(Error::Shape("expected fresh optimizer".into()));
        }
        self.optimizer
            .restore_full_state(values, self.optimizer.moments().clone(), 0)
    }
}
