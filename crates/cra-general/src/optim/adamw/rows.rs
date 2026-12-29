//! Change row support of a set of linked matrices in one transaction.
//! Parameters, first and second moments must always index the same channels.
use super::*;
use crate::Tensor;
use std::collections::BTreeSet;

impl AdamW {
    pub(crate) fn retain_linked_rows(
        &mut self,
        weights: &mut Weights,
        names: &[String],
        rows: &[usize],
    ) -> Result<()> {
        if self.values.is_some()
            || names.is_empty()
            || rows.is_empty()
            || names.iter().collect::<BTreeSet<_>>().len() != names.len()
            || rows.windows(2).any(|r| r[0] >= r[1])
        {
            return Err(Error::Config(
                "expected linked matrices and sorted unique rows".into(),
            ));
        }
        let mut replacements = Vec::with_capacity(names.len());
        for name in names {
            let matrix = weights
                .tensor(name)
                .ok_or_else(|| Error::Shape(format!("missing matrix {name}")))?;
            let moment = self
                .moments
                .get(name)
                .ok_or_else(|| Error::Shape(format!("missing moments {name}")))?;
            let &[n, d] = matrix.shape() else {
                return Err(Error::Shape(format!("expected matrix {name}")));
            };
            let len = matrix.numel();
            if rows[rows.len() - 1] >= n
                || self.value_lengths.get(name) != Some(&len)
                || moment.m.len() != len
                || moment.v.len() != len
            {
                return Err(Error::Shape(format!("incompatible rows for {name}")));
            }
            let gather = |values: &[f64]| {
                let mut v = Vec::with_capacity(d * rows.len());
                for &i in rows {
                    v.extend_from_slice(&values[i * d..(i + 1) * d]);
                }
                v
            };
            let tensor = Tensor::from_vec(vec![rows.len(), d], gather(matrix.data()))?;
            replacements.push((
                name,
                tensor,
                Moments {
                    m: gather(&moment.m),
                    v: gather(&moment.v),
                },
            ));
        }
        // Validation and all fallible construction are complete. Nothing
        // can invalidate the checked keys during this exclusive borrow.
        for (name, tensor, moment) in replacements {
            *self.value_lengths.get_mut(name).unwrap() = tensor.numel();
            *weights.tensor_mut(name).unwrap() = tensor;
            *self.moments.get_mut(name).unwrap() = moment;
        }
        Ok(())
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn a_late_shape_error_does_not_partially_trim_an_earlier_matrix() -> Result<()> {
        let mut values = Weights::from_tensors(BTreeMap::from([
            (
                "a".to_owned(),
                Tensor::from_vec(vec![3, 2], vec![1., 2., 3., 4., 5., 6.])?,
            ),
            ("b".to_owned(), Tensor::from_vec(vec![2, 2], vec![1.; 4])?),
        ]));
        let mut a = AdamW::new_linked(AdamWConfig::new(0.9, 0.99, 1e-8, 0., 1.)?, &values)?;
        let moments = a.moments().clone();
        let names = ["a".to_owned(), "b".to_owned()];
        assert!(a.retain_linked_rows(&mut values, &names, &[0, 2]).is_err());
        assert_eq!(values.tensor("a").unwrap().shape(), &[3, 2]);
        assert_eq!(a.moments(), &moments);
        assert!(a.retain_linked_rows(&mut values, &names, &[1, 1]).is_err());
        a.retain_linked_rows(&mut values, &names, &[1])?;
        assert_eq!(values.tensor("a").unwrap().data(), &[3., 4.]);
        assert_eq!(a.moments()["a"].v.len(), 2);
        Ok(())
    }
}
