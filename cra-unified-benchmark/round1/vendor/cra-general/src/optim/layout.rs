//! Stable flat parameter layouts for optimizers that consume packed buffers.
//!
//! This module is deliberately independent of [`super::AdamW`] updates and
//! checkpoint encoding. It describes how named, row-major parameters map to a
//! single flat buffer and performs finite-safe conversions at the `f64`/`f32`
//! boundary.

use std::collections::BTreeMap;

use super::adamw::Parameter;
use crate::error::{Error, Result};
use crate::tensor::numel;
#[cfg(all(feature = "cuda", unix))]
use crate::weights::Weights;

/// Metadata used to construct a [`ParameterLayout`].
///
/// `len` must equal the checked product of `shape`. Specs must be supplied in
/// strictly ascending Rust string order so serialized or externally assembled
/// layouts cannot silently change their packed meaning.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ParameterLayoutSpec {
    pub name: String,
    pub shape: Vec<usize>,
    pub len: usize,
    pub decay: bool,
}

/// One named tensor's location and optimizer metadata in a packed buffer.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ParameterLayoutEntry {
    pub name: String,
    pub shape: Vec<usize>,
    pub offset: usize,
    pub len: usize,
    pub decay: bool,
}

/// A stable name-sorted map from named tensors to one flat parameter vector.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ParameterLayout {
    entries: Vec<ParameterLayoutEntry>,
    total_len: usize,
}

impl ParameterLayout {
    /// Build a layout from parameter metadata in strictly ascending name order.
    ///
    /// This validates duplicate names, ordering, each shape/length pair, and
    /// overflow in both shape products and cumulative offsets. Zero-length
    /// tensors are allowed, matching the general tensor shape rules.
    pub fn from_ordered_specs(
        specs: impl IntoIterator<Item = ParameterLayoutSpec>,
    ) -> Result<Self> {
        let mut entries = Vec::new();
        let mut previous_name: Option<String> = None;
        let mut total_len = 0usize;

        for spec in specs {
            if spec.name.is_empty() {
                return Err(Error::Shape(
                    "parameter layout names must not be empty".to_owned(),
                ));
            }
            if let Some(previous) = previous_name.as_deref() {
                if previous == spec.name {
                    return Err(Error::Shape(format!(
                        "duplicate parameter name {} in layout",
                        spec.name
                    )));
                }
                if previous > spec.name.as_str() {
                    return Err(Error::Shape(format!(
                        "parameter layout names are not in ascending order: {} before {}",
                        previous, spec.name
                    )));
                }
            }

            let expected_len = numel(&spec.shape)?;
            if spec.len != expected_len {
                return Err(Error::Shape(format!(
                    "parameter {} has length {}, expected {} for shape {:?}",
                    spec.name, spec.len, expected_len, spec.shape
                )));
            }
            let next_len = total_len.checked_add(spec.len).ok_or_else(|| {
                Error::Overflow(format!(
                    "packed parameter length overflows usize at {}",
                    spec.name
                ))
            })?;

            previous_name = Some(spec.name.clone());
            entries.push(ParameterLayoutEntry {
                name: spec.name,
                shape: spec.shape,
                offset: total_len,
                len: spec.len,
                decay: spec.decay,
            });
            total_len = next_len;
        }

        if entries.is_empty() {
            return Err(Error::Shape(
                "parameter layout must contain at least one parameter".to_owned(),
            ));
        }

        Ok(Self { entries, total_len })
    }

    /// Build the stable packed layout directly from the model's tensors,
    /// without materializing optimizer-owned parameter-value vectors.
    #[cfg(all(feature = "cuda", unix))]
    pub(crate) fn from_weights(weights: &Weights) -> Result<Self> {
        let specs = weights.iter().map(|(name, tensor)| ParameterLayoutSpec {
            name: name.clone(),
            shape: tensor.shape().to_vec(),
            len: tensor.data().len(),
            decay: tensor.shape().len() == 2,
        });
        Self::from_ordered_specs(specs)
    }

    /// Build a layout from an ordered named-parameter map.
    ///
    /// [`BTreeMap`] iteration supplies the stable name ordering. Parameter
    /// fields are revalidated because callers can construct `Parameter`
    /// literals without using `Parameter::new`.
    pub fn from_parameters(parameters: &BTreeMap<String, Parameter>) -> Result<Self> {
        let specs = parameters
            .iter()
            .map(|(name, parameter)| ParameterLayoutSpec {
                name: name.clone(),
                shape: parameter.shape.clone(),
                len: parameter.values.len(),
                decay: parameter.decay,
            });
        Self::from_ordered_specs(specs)
    }

    /// Entries in stable ascending parameter-name order.
    pub fn entries(&self) -> &[ParameterLayoutEntry] {
        &self.entries
    }

    /// Total number of scalar elements in the flat representation.
    pub fn total_len(&self) -> usize {
        self.total_len
    }

    /// Pack a complete name-to-values map as finite `f32` values.
    ///
    /// The map must contain exactly the layout's names, and each tensor must
    /// have the declared length. Non-finite `f64` values and finite `f64`
    /// values that overflow to non-finite `f32` are rejected.
    pub fn pack_f64(&self, values: &BTreeMap<String, Vec<f64>>) -> Result<Vec<f32>> {
        for entry in &self.entries {
            let tensor = values.get(&entry.name).ok_or_else(|| {
                Error::Shape(format!(
                    "packed values are missing parameter {}",
                    entry.name
                ))
            })?;
            if tensor.len() != entry.len {
                return Err(Error::Shape(format!(
                    "parameter {} has {} values, expected {}",
                    entry.name,
                    tensor.len(),
                    entry.len
                )));
            }
        }
        if let Some(name) = values.keys().find(|name| {
            self.entries
                .binary_search_by(|entry| entry.name.cmp(name))
                .is_err()
        }) {
            return Err(Error::Shape(format!(
                "packed values contain unexpected parameter {name}"
            )));
        }

        let mut packed = vec![0.0f32; self.total_len];
        for entry in &self.entries {
            let tensor = &values[&entry.name];
            for (index, &value) in tensor.iter().enumerate() {
                if !value.is_finite() {
                    return Err(Error::NonFiniteParam(entry.name.clone()));
                }
                let narrowed = value as f32;
                if !narrowed.is_finite() {
                    return Err(Error::Value(format!(
                        "parameter {} value at index {index} is not representable as finite f32",
                        entry.name
                    )));
                }
                packed[entry.offset + index] = narrowed;
            }
        }
        Ok(packed)
    }

    /// Pack the model's existing tensors directly, avoiding a temporary
    /// name-to-values copy when the Trainer migrates to the CUDA optimizer.
    #[cfg(all(feature = "cuda", unix))]
    pub(crate) fn pack_weights(&self, weights: &Weights) -> Result<Vec<f32>> {
        if weights.len() != self.entries.len() {
            return Err(Error::Shape(format!(
                "model has {} parameters but layout has {}",
                weights.len(),
                self.entries.len()
            )));
        }
        for entry in &self.entries {
            let tensor = weights.tensor(&entry.name).ok_or_else(|| {
                Error::Shape(format!("model is missing parameter {}", entry.name))
            })?;
            if tensor.shape() != entry.shape.as_slice() || tensor.data().len() != entry.len {
                return Err(Error::Shape(format!(
                    "model parameter {} does not match its packed layout",
                    entry.name
                )));
            }
        }
        if let Some(name) = weights.names().find(|name| {
            self.entries
                .binary_search_by(|entry| entry.name.cmp(name))
                .is_err()
        }) {
            return Err(Error::Shape(format!(
                "model contains unexpected parameter {name}"
            )));
        }

        let mut packed = vec![0.0f32; self.total_len];
        for entry in &self.entries {
            let tensor = weights
                .tensor(&entry.name)
                .expect("model layout names were validated");
            for (index, &value) in tensor.data().iter().enumerate() {
                if !value.is_finite() {
                    return Err(Error::NonFiniteParam(entry.name.clone()));
                }
                let narrowed = value as f32;
                if !narrowed.is_finite() {
                    return Err(Error::Value(format!(
                        "parameter {} value at index {index} is not representable as finite f32",
                        entry.name
                    )));
                }
                packed[entry.offset + index] = narrowed;
            }
        }
        Ok(packed)
    }

    /// Validate packed f32 values, then publish them directly into model
    /// tensors. All fallible checks finish before the first model write.
    #[cfg(all(feature = "cuda", unix))]
    pub(crate) fn unpack_f32_into_weights(
        &self,
        packed: &[f32],
        weights: &mut Weights,
    ) -> Result<()> {
        self.validate_packed_f32_for_weights(packed, weights)?;
        self.publish_packed_f32_into_weights(packed, weights);
        Ok(())
    }

    /// Validate packed parameters and their destination without publishing
    /// any values. CUDA migration uses this as part of a joint preflight so a
    /// later upload or optimizer-state check cannot leave weights half-moved.
    #[cfg(all(feature = "cuda", unix))]
    pub(crate) fn validate_packed_f32_for_weights(
        &self,
        packed: &[f32],
        weights: &Weights,
    ) -> Result<()> {
        if packed.len() != self.total_len {
            return Err(Error::Shape(format!(
                "packed vector has {} values, expected {}",
                packed.len(),
                self.total_len
            )));
        }
        if weights.len() != self.entries.len() {
            return Err(Error::Shape(format!(
                "model has {} parameters but layout has {}",
                weights.len(),
                self.entries.len()
            )));
        }
        for entry in &self.entries {
            let tensor = weights.tensor(&entry.name).ok_or_else(|| {
                Error::Shape(format!("model is missing parameter {}", entry.name))
            })?;
            if tensor.shape() != entry.shape.as_slice() || tensor.data().len() != entry.len {
                return Err(Error::Shape(format!(
                    "model parameter {} does not match its packed layout",
                    entry.name
                )));
            }
            for (index, &value) in packed[entry.offset..entry.offset + entry.len]
                .iter()
                .enumerate()
            {
                if !value.is_finite() {
                    return Err(Error::NonFinite(format!(
                        "packed f32 parameter {} at index {index}",
                        entry.name
                    )));
                }
            }
        }
        Ok(())
    }

    /// Publish values that have already passed
    /// [`Self::validate_packed_f32_for_weights`]. This contains no recoverable
    /// errors and writes through `Weights`' normal copy-on-write tensor access.
    #[cfg(all(feature = "cuda", unix))]
    pub(crate) fn publish_packed_f32_into_weights(&self, packed: &[f32], weights: &mut Weights) {
        for entry in &self.entries {
            let tensor = weights
                .tensor_mut(&entry.name)
                .expect("model layout names were validated");
            for (destination, &value) in tensor
                .data_mut()
                .iter_mut()
                .zip(&packed[entry.offset..entry.offset + entry.len])
            {
                *destination = f64::from(value);
            }
        }
    }

    /// Unpack a flat finite `f32` vector into named `f64` tensors.
    pub fn unpack_f32(&self, packed: &[f32]) -> Result<BTreeMap<String, Vec<f64>>> {
        if packed.len() != self.total_len {
            return Err(Error::Shape(format!(
                "packed vector has {} values, expected {}",
                packed.len(),
                self.total_len
            )));
        }

        let mut values = BTreeMap::new();
        for entry in &self.entries {
            let end = entry.offset + entry.len;
            let source = &packed[entry.offset..end];
            let mut tensor = Vec::with_capacity(entry.len);
            for (index, &value) in source.iter().enumerate() {
                if !value.is_finite() {
                    return Err(Error::NonFinite(format!(
                        "packed f32 parameter {} at index {index}",
                        entry.name
                    )));
                }
                tensor.push(f64::from(value));
            }
            values.insert(entry.name.clone(), tensor);
        }
        Ok(values)
    }
}

#[cfg(test)]
mod tests {
    use super::{ParameterLayout, ParameterLayoutEntry, ParameterLayoutSpec};
    use crate::error::Error;
    use std::collections::BTreeMap;

    fn spec(name: &str, shape: &[usize], len: usize, decay: bool) -> ParameterLayoutSpec {
        ParameterLayoutSpec {
            name: name.to_owned(),
            shape: shape.to_vec(),
            len,
            decay,
        }
    }

    fn layout() -> ParameterLayout {
        ParameterLayout::from_ordered_specs([
            spec("core.bias", &[2], 2, false),
            spec("core.weight", &[2, 2], 4, true),
        ])
        .unwrap()
    }

    #[test]
    fn layout_uses_stable_name_order_and_checked_offsets() {
        let layout = layout();
        assert_eq!(layout.total_len(), 6);
        assert_eq!(
            layout.entries(),
            &[
                ParameterLayoutEntry {
                    name: "core.bias".into(),
                    shape: vec![2],
                    offset: 0,
                    len: 2,
                    decay: false,
                },
                ParameterLayoutEntry {
                    name: "core.weight".into(),
                    shape: vec![2, 2],
                    offset: 2,
                    len: 4,
                    decay: true,
                },
            ]
        );
    }

    #[test]
    fn pack_and_unpack_round_trip_finite_values_and_preserve_signed_zero() {
        let layout = layout();
        let values = BTreeMap::from([
            ("core.bias".to_owned(), vec![1.25, -0.0]),
            (
                "core.weight".to_owned(),
                vec![-2.5, 0.125, 8.0, f64::from(f32::MAX)],
            ),
        ]);

        let packed = layout.pack_f64(&values).unwrap();
        assert_eq!(packed, [1.25f32, -0.0, -2.5, 0.125, 8.0, f32::MAX]);
        assert!(packed[1].is_sign_negative());
        let unpacked = layout.unpack_f32(&packed).unwrap();
        assert_eq!(
            unpacked,
            BTreeMap::from([
                ("core.bias".to_owned(), vec![1.25, -0.0]),
                (
                    "core.weight".to_owned(),
                    vec![-2.5, 0.125, 8.0, f64::from(f32::MAX)]
                ),
            ])
        );
        assert!(unpacked["core.bias"][1].is_sign_negative());
    }

    #[test]
    fn rejects_duplicate_and_out_of_order_names() {
        let duplicate = ParameterLayout::from_ordered_specs([
            spec("a", &[1], 1, false),
            spec("a", &[1], 1, true),
        ]);
        assert!(matches!(duplicate, Err(Error::Shape(message)) if message.contains("duplicate")));

        let out_of_order = ParameterLayout::from_ordered_specs([
            spec("b", &[1], 1, false),
            spec("a", &[1], 1, false),
        ]);
        assert!(
            matches!(out_of_order, Err(Error::Shape(message)) if message.contains("ascending order"))
        );
    }

    #[test]
    fn rejects_shape_length_and_packed_vector_length_mismatches() {
        let bad_spec = ParameterLayout::from_ordered_specs([spec("a", &[2], 1, false)]);
        assert!(matches!(bad_spec, Err(Error::Shape(message)) if message.contains("expected 2")));

        let layout = layout();
        let short = BTreeMap::from([
            ("core.bias".to_owned(), vec![1.0]),
            ("core.weight".to_owned(), vec![2.0; 4]),
        ]);
        assert!(
            matches!(layout.pack_f64(&short), Err(Error::Shape(message)) if message.contains("core.bias"))
        );
        assert!(
            matches!(layout.unpack_f32(&[0.0; 5]), Err(Error::Shape(message)) if message.contains("expected 6"))
        );

        let missing = BTreeMap::from([("core.bias".to_owned(), vec![1.0; 2])]);
        assert!(
            matches!(layout.pack_f64(&missing), Err(Error::Shape(message)) if message.contains("missing parameter core.weight"))
        );
        let extra = BTreeMap::from([
            ("core.bias".to_owned(), vec![1.0; 2]),
            ("core.weight".to_owned(), vec![2.0; 4]),
            ("other".to_owned(), vec![3.0]),
        ]);
        assert!(
            matches!(layout.pack_f64(&extra), Err(Error::Shape(message)) if message.contains("unexpected parameter other"))
        );
    }

    #[test]
    fn rejects_shape_and_cumulative_length_overflow() {
        let shape_overflow =
            ParameterLayout::from_ordered_specs([spec("a", &[usize::MAX, 2], 0, false)]);
        assert!(matches!(shape_overflow, Err(Error::Overflow(_))));

        let packed_overflow = ParameterLayout::from_ordered_specs([
            spec("a", &[usize::MAX], usize::MAX, false),
            spec("b", &[1], 1, false),
        ]);
        assert!(
            matches!(packed_overflow, Err(Error::Overflow(message)) if message.contains("packed parameter length"))
        );
    }

    #[test]
    fn rejects_non_finite_or_unrepresentable_values_in_both_directions() {
        let layout = layout();
        let nan = BTreeMap::from([
            ("core.bias".to_owned(), vec![f64::NAN, 0.0]),
            ("core.weight".to_owned(), vec![0.0; 4]),
        ]);
        assert!(
            matches!(layout.pack_f64(&nan), Err(Error::NonFiniteParam(name)) if name == "core.bias")
        );

        let overflow = BTreeMap::from([
            ("core.bias".to_owned(), vec![f64::from(f32::MAX) * 2.0, 0.0]),
            ("core.weight".to_owned(), vec![0.0; 4]),
        ]);
        assert!(
            matches!(layout.pack_f64(&overflow), Err(Error::Value(message)) if message.contains("not representable as finite f32"))
        );

        let mut non_finite_f32 = [0.0f32; 6];
        non_finite_f32[3] = f32::INFINITY;
        assert!(
            matches!(layout.unpack_f32(&non_finite_f32), Err(Error::NonFinite(message)) if message.contains("core.weight"))
        );
    }

    #[test]
    fn derives_layout_from_parameters_and_revalidates_public_fields() {
        use super::super::Parameter;

        let parameters = BTreeMap::from([
            (
                "b".to_owned(),
                Parameter {
                    shape: vec![1],
                    values: vec![2.0],
                    decay: true,
                },
            ),
            (
                "a".to_owned(),
                Parameter {
                    shape: vec![2],
                    values: vec![1.0, 3.0],
                    decay: false,
                },
            ),
        ]);
        let layout = ParameterLayout::from_parameters(&parameters).unwrap();
        assert_eq!(layout.entries()[0].name, "a");
        assert_eq!(layout.entries()[1].name, "b");
        assert_eq!(layout.entries()[1].decay, true);

        let malformed = BTreeMap::from([(
            "bad".to_owned(),
            Parameter {
                shape: vec![2],
                values: vec![1.0],
                decay: false,
            },
        )]);
        assert!(matches!(
            ParameterLayout::from_parameters(&malformed),
            Err(Error::Shape(message)) if message.contains("bad")
        ));
    }
}
