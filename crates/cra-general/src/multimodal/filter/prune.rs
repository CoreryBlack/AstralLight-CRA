//! Select the delays the trained model actually uses. Pool the squared
//! coefficient norm across channels and layers at a single training step.
//! No task identity, label, image width or validation metric enters here.
use super::super::*;

impl Config {
    pub fn filter_size(&self) -> Option<usize> {
        self.mixer.filter_window()
    }
    pub fn resized_filter(mut self, keep: usize) -> Result<Self> {
        match &mut self.mixer {
            Mixer::Filtered { window, .. }
            | Mixer::Selective { window, .. }
            | Mixer::Bilinear { window, .. }
                if keep > 0 && keep < *window =>
            {
                *window = keep
            }
            _ => {
                return Err(Error::Config(
                    "expected a smaller positive filter size".into(),
                ));
            }
        }
        Ok(self)
    }
}
impl Trainer {
    /// Retain the strongest lags, breaking ties in favor of more recent
    /// evidence. Returns the original lags' squared norms, in original
    /// order. Interaction coefficients, optimizer history, and the update
    /// clock are preserved along with all surviving filter coefficients.
    pub fn prune_filter(&mut self, keep: usize) -> Result<Vec<f64>> {
        let cfg = self.decoder.config;
        let compact = cfg.resized_filter(keep)?;
        let d = cfg.width;
        let window = cfg.filter_size().unwrap();
        let names: Vec<_> = (0..cfg.layers)
            .map(|i| format!("{i}.filter.weight"))
            .collect();
        let mut importance = vec![0.; window];
        for name in &names {
            let k = self.decoder.weights.tensor(name).unwrap();
            for (s, row) in importance.iter_mut().zip(k.data().chunks_exact(d)) {
                *s += row.iter().map(|x| x * x).sum::<f64>();
            }
        }
        if !math::all_finite(&importance) {
            return Err(Error::NonFinite("filter score".into()));
        }
        let mut rows: Vec<_> = (0..window).collect();
        rows.sort_unstable_by(|&a, &b| importance[b].total_cmp(&importance[a]).then(a.cmp(&b)));
        rows.truncate(keep);
        rows.sort_unstable();
        let delays: Vec<_> = rows
            .iter()
            .map(|&i| super::delay(&self.decoder.filter_lags, i))
            .collect();
        compact.validate_filter_lags(&delays)?;
        rows.extend(window..window + cfg.mixer.interaction_rows());
        self.optimizer
            .retain_linked_rows(&mut self.decoder.weights, &names, &rows)?;
        self.decoder.config = compact;
        self.decoder.filter_lags = delays;
        Ok(importance)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn training_continues_with_aligned_interactions_clocks_and_moments() -> Result<()> {
        let m = Decoder::new(
            Config {
                mixer: Mixer::Bilinear {
                    groups: 2,
                    read_groups: 4,
                    window: 6,
                    slots: 0,
                },
                width: 8,
                ff: 16,
                layers: 2,
                context: 32,
                patch_width: 4,
            },
            321,
        )?
        .with_filter_lags(vec![1, 2, 3, 5, 8, 13])?;
        let initial = m.parameters();
        let mut t = m.trainer(AdamWConfig::new(0.9, 0.99, 1e-8, 0., 1.)?)?;
        let batch = Batch {
            size: 1,
            text: (0..16).collect(),
            patches: None,
            positions: (0..16).collect(),
        };
        t.train(&batch, b"abcdefghijklmnop", 0.001)?;
        for i in 0..2 {
            let k = t
                .decoder
                .weights
                .tensor_mut(&format!("{i}.filter.weight"))
                .unwrap();
            for (j, row) in k.data_mut().chunks_exact_mut(8).take(6).enumerate() {
                row.fill([0., -2., 0.1, 1., 0.1, 4.][j])
            }
        }
        let state = t.optimizer.moments().clone();
        let w = t.decoder.weights.clone();
        assert!(t.prune_filter(6).is_err());
        assert!(t.prune_filter(0).is_err());
        assert_eq!(t.prune_filter(3)?[5], 256.);
        assert_eq!(t.decoder.filter_lags(), &[2, 5, 13]);
        assert_eq!(t.decoder.parameters(), initial - 48);
        assert_eq!(t.optimizer.step_count(), 1);
        for (name, old) in &state {
            let new = &t.optimizer.moments()[name];
            if name.ends_with(".filter.weight") {
                let select = |x: &[f64]| {
                    [1, 3, 5, 6, 7, 8]
                        .into_iter()
                        .flat_map(|j| x[j * 8..j * 8 + 8].iter().copied())
                        .collect::<Vec<_>>()
                };
                assert_eq!(new.m, select(&old.m));
                assert_eq!(new.v, select(&old.v));
                assert_eq!(
                    t.decoder.weights.tensor(name).unwrap().data(),
                    select(w.tensor(name).unwrap().data())
                );
            } else {
                assert_eq!(old, new);
            }
        }
        t.train(&batch, b"abcdefghijklmnop", 0.001)?;
        assert_eq!(t.optimizer.step_count(), 2);
        let restored = Decoder::from_json(&t.decoder.to_json()?)?;
        assert_eq!(restored.logits(&batch)?, t.decoder.logits(&batch)?);
        Ok(())
    }
}
