//! Row-major `f64` tensors and boolean masks.
//!
//! The crate only supports `f64`, CPU, and row-major layout; there is no
//! `f32`, device, or dtype abstraction. A [`Tensor`] stores an explicit shape
//! and a flat `Vec<f64>` whose length is the checked product of the shape.
//!
//! Zero-element shapes are allowed (they back internal zero `Const` nodes and
//! all-padding rows). [`Tensor::zeros`] and [`Tensor::from_vec`] reject shapes
//! whose element count overflows `usize` with [`Error`](crate::error::Error).

use crate::error::{Error, Result};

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
#[derive(Debug, Clone, PartialEq)]
pub struct Tensor {
    shape: Vec<usize>,
    data: Vec<f64>,
}

impl Tensor {
    /// Allocate a zero-filled tensor.
    pub fn zeros(shape: Vec<usize>) -> Result<Self> {
        let count = numel(&shape)?;
        Ok(Self {
            shape,
            data: vec![0.0; count],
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
        Ok(Self { shape, data })
    }

    /// Shape, outermost dimension first.
    pub fn shape(&self) -> &[usize] {
        &self.shape
    }

    /// Flat row-major values.
    pub fn data(&self) -> &[f64] {
        &self.data
    }

    /// Mutable flat row-major values.
    pub fn data_mut(&mut self) -> &mut [f64] {
        &mut self.data
    }

    /// Number of elements.
    pub fn numel(&self) -> usize {
        self.data.len()
    }

    /// Whether every element is finite (neither `NaN` nor `±Infinity`).
    pub fn is_finite(&self) -> bool {
        self.data.iter().all(|value| value.is_finite())
    }

    /// Read one element by multi-dimensional index.
    ///
    /// Returns `None` for a rank mismatch or any out-of-bounds coordinate,
    /// including every coordinate of a zero-element tensor.
    pub fn get(&self, index: &[usize]) -> Option<f64> {
        offset(&self.shape, index).map(|flat| self.data[flat])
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
    use super::{Mask, Tensor, numel, offset};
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
