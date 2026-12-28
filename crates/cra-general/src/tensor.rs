//! Row-major `f64` tensors and boolean masks.
//!
//! The crate only supports `f64`, CPU, and row-major layout; there is no
//! `f32`, device, or dtype abstraction. A [`Tensor`] stores an explicit shape
//! and contiguous row-major values whose length is the checked product of the
//! shape. Internal reshape views may share that storage until mutation.
//! Internal reshape views promote that buffer to shared storage on demand;
//! mutable access detaches it first.
//!
//! Zero-element shapes are allowed (they back internal zero `Const` nodes and
//! all-padding rows). [`Tensor::zeros`] and [`Tensor::from_vec`] reject shapes
//! whose element count overflows `usize` with [`Error`](crate::error::Error).

use crate::error::{Error, Result};
use std::fmt::{Debug, Formatter};
use std::sync::Arc;

/// Checked element count of a row-major shape.
///
/// The empty shape denotes a scalar and has one element, matching NumPy/PyTorch
/// 0-d tensors.
pub(crate) fn numel(shape: &[usize]) -> Result<usize> {
    let mut total = 1usize;
    for &dim in shape {
        total = total.checked_mul(dim).ok_or_else(|| {
            Error::Overflow(format!("shape {shape:?} element count overflows usize"))
        })?;
    }
    Ok(total)
}

/// Row-major strides for `shape`.
pub(crate) fn strides(shape: &[usize]) -> Vec<usize> {
    let mut strides = vec![1usize; shape.len()];
    for index in (0..shape.len().saturating_sub(1)).rev() {
        strides[index] = strides[index + 1] * shape[index + 1];
    }
    strides
}

/// Offset of an index inside a row-major tensor, or `None` when out of bounds.
pub(crate) fn offset(shape: &[usize], index: &[usize]) -> Option<usize> {
    if shape.len() != index.len() {
        return None;
    }
    let mut flat = 0usize;
    let mut stride = 1usize;
    for position in (0..shape.len()).rev() {
        let coordinate = index[position];
        if coordinate >= shape[position] {
            return None;
        }
        flat += coordinate * stride;
        stride *= shape[position];
    }
    Some(flat)
}

/// A dense row-major `f64` tensor.
#[derive(Clone)]
pub struct Tensor {
    shape: Vec<usize>,
    data: TensorData,
}

impl Debug for Tensor {
    fn fmt(&self, formatter: &mut Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("Tensor")
            .field("shape", &self.shape)
            .field("data", &self.data())
            .finish()
    }
}

/// Ordinary tensors keep contiguous values inline in a Vec. Only tensors
/// participating in reshape views use Arc storage.
#[derive(Debug, Clone)]
enum TensorData {
    Owned(Vec<f64>),
    Shared(Arc<Vec<f64>>),
}

impl PartialEq for Tensor {
    fn eq(&self, other: &Self) -> bool {
        self.shape == other.shape && self.data() == other.data()
    }
}

impl Tensor {
    /// Allocate a zero-filled tensor.
    pub fn zeros(shape: Vec<usize>) -> Result<Self> {
        let count = numel(&shape)?;
        Ok(Self {
            shape,
            data: TensorData::Owned(vec![0.0; count]),
        })
    }

    /// Build a tensor from an explicit row-major buffer.
    pub fn from_vec(shape: Vec<usize>, data: Vec<f64>) -> Result<Self> {
        let count = numel(&shape)?;
        if data.len() != count {
            return Err(Error::Shape(format!(
                "tensor has {} values for shape {shape:?} (expected {count})",
                data.len()
            )));
        }
        Ok(Self {
            shape,
            data: TensorData::Owned(data),
        })
    }

    /// Shape, outermost dimension first.
    pub fn shape(&self) -> &[usize] {
        &self.shape
    }

    /// Flat row-major values.
    pub fn data(&self) -> &[f64] {
        match &self.data {
            TensorData::Owned(data) => data,
            TensorData::Shared(data) => data.as_slice(),
        }
    }

    /// Mutable flat row-major values.
    pub fn data_mut(&mut self) -> &mut [f64] {
        let storage = std::mem::replace(&mut self.data, TensorData::Owned(Vec::new()));
        let values = match storage {
            TensorData::Owned(values) => values,
            TensorData::Shared(shared) => {
                Arc::try_unwrap(shared).unwrap_or_else(|shared| shared.as_ref().clone())
            }
        };
        self.data = TensorData::Owned(values);
        match &mut self.data {
            TensorData::Owned(data) => data,
            TensorData::Shared(_) => unreachable!("mutable access always detaches shared storage"),
        }
    }

    /// Consume an internal tensor, moving its data when the backing buffer is unique.
    pub(crate) fn into_data(self) -> Vec<f64> {
        match self.data {
            TensorData::Owned(data) => data,
            TensorData::Shared(shared) => {
                Arc::try_unwrap(shared).unwrap_or_else(|shared| shared.as_ref().clone())
            }
        }
    }

    /// Build a contiguous reshape view that shares the immutable backing data.
    /// A later mutable access to either tensor detaches through copy-on-write.
    pub(crate) fn reshape_view(&mut self, shape: Vec<usize>) -> Result<Self> {
        let expected = numel(&shape)?;
        if expected != self.data().len() {
            return Err(Error::Shape(format!(
                "tensor has {} values for shape {shape:?} (expected {expected})",
                self.data().len()
            )));
        }
        let storage = std::mem::replace(&mut self.data, TensorData::Owned(Vec::new()));
        let shared = match storage {
            TensorData::Owned(values) => Arc::new(values),
            TensorData::Shared(shared) => shared,
        };
        let view = Arc::clone(&shared);
        self.data = TensorData::Shared(shared);
        Ok(Self {
            shape,
            data: TensorData::Shared(view),
        })
    }

    /// Reshape an immutable source. Owned model-parameter storage is copied;
    /// storage already shared internally keeps its Arc backing. Activation
    /// reshape paths use `reshape_view` and promote owned storage in place.
    pub(crate) fn reshape_from_shared_parent(&self, shape: Vec<usize>) -> Result<Self> {
        let expected = numel(&shape)?;
        if expected != self.data().len() {
            return Err(Error::Shape(format!(
                "tensor has {} values for shape {shape:?} (expected {expected})",
                self.data().len()
            )));
        }
        let data = match &self.data {
            TensorData::Owned(data) => TensorData::Owned(data.clone()),
            TensorData::Shared(data) => TensorData::Shared(Arc::clone(data)),
        };
        Ok(Self { shape, data })
    }

    /// Number of elements.
    pub fn numel(&self) -> usize {
        self.data().len()
    }

    /// Whether every element is finite (neither `NaN` nor `±Infinity`).
    pub fn is_finite(&self) -> bool {
        self.data().iter().all(|value| value.is_finite())
    }

    /// Read one element by multi-dimensional index.
    ///
    /// Returns `None` for a rank mismatch or any out-of-bounds coordinate,
    /// including every coordinate of a zero-element tensor.
    pub fn get(&self, index: &[usize]) -> Option<f64> {
        offset(&self.shape, index).map(|flat| self.data()[flat])
    }
}

/// A row-major boolean mask with the same shape semantics as [`Tensor`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Mask {
    shape: Vec<usize>,
    data: Vec<bool>,
}

impl Mask {
    /// Build a mask from an explicit row-major buffer.
    pub fn new(shape: Vec<usize>, data: Vec<bool>) -> Result<Self> {
        let count = numel(&shape)?;
        if data.len() != count {
            return Err(Error::Shape(format!(
                "mask has {} values for shape {shape:?} (expected {count})",
                data.len()
            )));
        }
        Ok(Self { shape, data })
    }

    /// Shape, outermost dimension first.
    pub fn shape(&self) -> &[usize] {
        &self.shape
    }

    /// Flat row-major values.
    pub fn data(&self) -> &[bool] {
        &self.data
    }

    /// Number of set entries.
    pub fn count(&self) -> usize {
        self.data.iter().filter(|value| **value).count()
    }

    /// Read one entry by multi-dimensional index.
    pub fn get(&self, index: &[usize]) -> Option<bool> {
        offset(&self.shape, index).map(|flat| self.data[flat])
    }
}

#[cfg(test)]
mod tests {
    use super::{Mask, Tensor, TensorData, numel, offset};
    use crate::error::Error;

    #[test]
    fn row_major_get_uses_expected_offsets() {
        let tensor = Tensor::from_vec(vec![2, 3, 4], (0..24).map(f64::from).collect()).unwrap();
        assert_eq!(tensor.get(&[0, 0, 0]), Some(0.0));
        assert_eq!(tensor.get(&[1, 2, 3]), Some(23.0));
        assert_eq!(tensor.get(&[0, 1, 2]), Some(6.0));
        assert_eq!(tensor.get(&[1, 0, 0]), Some(12.0));
        assert_eq!(tensor.get(&[2, 0, 0]), None);
        assert_eq!(tensor.get(&[0, 3, 0]), None);
        assert_eq!(tensor.get(&[0, 0, 4]), None);
        assert_eq!(tensor.get(&[0, 0]), None);
    }

    #[test]
    fn numel_reports_overflow() {
        assert_eq!(
            numel(&[usize::MAX, 2]),
            Err(Error::Overflow(
                "shape [18446744073709551615, 2] element count overflows usize".into()
            ))
        );
        assert_eq!(numel(&[]).unwrap(), 1);
        assert_eq!(numel(&[2, 0, 4]).unwrap(), 0);
    }

    #[test]
    fn zero_element_tensors_never_index() {
        let tensor = Tensor::zeros(vec![2, 0, 4]).unwrap();
        assert_eq!(tensor.numel(), 0);
        assert_eq!(tensor.get(&[0, 0, 0]), None);
        assert!(tensor.is_finite());
        let mask = Mask::new(vec![0], Vec::new()).unwrap();
        assert_eq!(mask.get(&[0]), None);
        assert_eq!(mask.count(), 0);
    }

    #[test]
    fn from_vec_rejects_length_mismatch() {
        assert!(matches!(
            Tensor::from_vec(vec![2, 2], vec![0.0, 1.0]),
            Err(Error::Shape(_))
        ));
        assert!(matches!(
            Mask::new(vec![3], vec![true, false]),
            Err(Error::Shape(_))
        ));
    }

    #[test]
    fn clones_and_reshape_views_share_until_mutated() {
        let mut original =
            Tensor::from_vec(vec![2, 3], vec![0.0, 1.0, 2.0, 3.0, 4.0, 5.0]).unwrap();
        let cloned = original.clone();
        let mut viewed = original.reshape_view(vec![3, 2]).unwrap();
        assert!(!matches!(&original.data, TensorData::Owned(_)));
        assert!(matches!(&cloned.data, TensorData::Owned(_)));
        let shared_storage = match (&original.data, &viewed.data) {
            (TensorData::Shared(original), TensorData::Shared(view)) => {
                std::sync::Arc::ptr_eq(original, view)
            }
            _ => false,
        };
        assert!(shared_storage);
        assert_eq!(original, cloned);

        let mut viewed_clone = viewed.clone();
        viewed_clone.data_mut()[1] = 8.0;
        assert_eq!(viewed.data()[1], 1.0);
        assert_eq!(original.data()[1], 1.0);

        viewed.data_mut()[0] = 9.0;
        assert_eq!(viewed.data(), &[9.0, 1.0, 2.0, 3.0, 4.0, 5.0]);
        assert_eq!(original.data(), &[0.0, 1.0, 2.0, 3.0, 4.0, 5.0]);
        assert_eq!(cloned.data(), original.data());
        assert!(matches!(&viewed.data, TensorData::Owned(_)));

        let mut cloned = cloned;
        cloned.data_mut()[1] = -1.0;
        assert_eq!(cloned.data()[1], -1.0);
        assert_eq!(original.data()[1], 1.0);
    }

    #[test]
    fn into_data_moves_unique_storage_and_copies_shared_storage() {
        let unique = Tensor::from_vec(vec![3], vec![1.0, 2.0, 3.0]).unwrap();
        let unique_ptr = unique.data().as_ptr();
        let moved = unique.into_data();
        assert_eq!(moved.as_ptr(), unique_ptr);

        let mut parent = Tensor::from_vec(vec![3], vec![4.0, 5.0, 6.0]).unwrap();
        let shared = parent.reshape_view(vec![1, 3]).unwrap();
        drop(parent);
        let shared_ptr = shared.data().as_ptr();
        let moved = shared.into_data();
        assert_eq!(moved.as_ptr(), shared_ptr);

        let mut parent = Tensor::from_vec(vec![3], vec![4.0, 5.0, 6.0]).unwrap();
        let shared = parent.reshape_view(vec![1, 3]).unwrap();
        let shared_ptr = shared.data().as_ptr();
        let other = shared.clone();
        let moved = shared.into_data();
        assert_ne!(moved.as_ptr(), shared_ptr);
        assert_eq!(other.data(), &[4.0, 5.0, 6.0]);
    }

    #[test]
    fn is_finite_detects_nan_and_infinity() {
        assert!(
            Tensor::from_vec(vec![3], vec![0.0, -1.0, f64::MAX])
                .unwrap()
                .is_finite()
        );
        assert!(
            !Tensor::from_vec(vec![2], vec![0.0, f64::NAN])
                .unwrap()
                .is_finite()
        );
        assert!(
            !Tensor::from_vec(vec![2], vec![0.0, f64::INFINITY])
                .unwrap()
                .is_finite()
        );
    }

    #[test]
    fn offset_is_consistent_with_get() {
        let shape = [2, 3, 4];
        assert_eq!(offset(&shape, &[1, 2, 3]), Some(23));
        assert_eq!(offset(&shape, &[0, 0, 1]), Some(1));
    }

    #[test]
    fn mask_count_and_get() {
        let mask = Mask::new(vec![2, 2], vec![true, false, true, true]).unwrap();
        assert_eq!(mask.count(), 3);
        assert_eq!(mask.get(&[0, 0]), Some(true));
        assert_eq!(mask.get(&[0, 1]), Some(false));
        assert_eq!(mask.get(&[1, 1]), Some(true));
        assert_eq!(mask.get(&[2, 0]), None);
    }
}
