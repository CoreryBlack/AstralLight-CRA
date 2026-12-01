use crate::{Error, Result};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DType {
    F32,
    Bf16,
    I32,
}

impl DType {
    pub const fn bytes(self) -> usize {
        match self {
            Self::F32 | Self::I32 => 4,
            Self::Bf16 => 2,
        }
    }
}

/// Positive-stride layout in element units. A layout describes addressing, not
/// write ownership: arbitrary strided layouts may alias their own elements.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Layout {
    dims: Vec<usize>,
    strides: Vec<usize>,
    dtype: DType,
    storage_elements: usize,
}

impl Layout {
    pub fn contiguous(dims: &[usize], dtype: DType) -> Result<Self> {
        validate_dims(dims)?;
        let mut strides = vec![0; dims.len()];
        let mut length = 1usize;
        for (&n, stride) in dims.iter().zip(&mut strides).rev() {
            *stride = length;
            length = length.checked_mul(n).ok_or(Error::Overflow)?;
        }
        Self::strided(dims, &strides, dtype)
    }

    pub fn strided(dims: &[usize], strides: &[usize], dtype: DType) -> Result<Self> {
        validate_dims(dims)?;
        if strides.len() != dims.len() || strides.contains(&0) {
            return Err(Error::Invalid("stride rank or zero stride"));
        }
        let storage_elements = dims
            .iter()
            .zip(strides)
            .try_fold(1usize, |last, (&n, &s)| {
                let span = (n - 1).checked_mul(s).ok_or(Error::Overflow)?;
                last.checked_add(span).ok_or(Error::Overflow)
            })?;
        storage_elements
            .checked_mul(dtype.bytes())
            .ok_or(Error::Overflow)?;
        Ok(Self {
            dims: dims.into(),
            strides: strides.into(),
            dtype,
            storage_elements,
        })
    }

    pub fn dims(&self) -> &[usize] {
        &self.dims
    }
    pub fn strides(&self) -> &[usize] {
        &self.strides
    }
    pub fn dtype(&self) -> DType {
        self.dtype
    }
    pub fn storage_elements(&self) -> usize {
        self.storage_elements
    }
    pub fn storage_bytes(&self) -> usize {
        self.storage_elements * self.dtype.bytes()
    }

    pub fn is_contiguous(&self) -> bool {
        let mut expected = 1usize;
        for (&n, &s) in self.dims.iter().zip(&self.strides).rev() {
            if n > 1 && s != expected {
                return false;
            }
            let Some(next) = expected.checked_mul(n) else {
                return false;
            };
            expected = next;
        }
        true
    }
}

fn validate_dims(dims: &[usize]) -> Result<()> {
    if !(1..=8).contains(&dims.len()) || dims.contains(&0) {
        return Err(Error::Invalid("rank or empty dimension"));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn packed_and_strided_extents_are_exact() {
        let packed = Layout::contiguous(&[3, 7, 11], DType::F32).unwrap();
        assert_eq!(packed.strides(), [77, 11, 1]);
        assert_eq!(packed.storage_bytes(), 924);
        assert!(packed.is_contiguous());
        let transposed = Layout::strided(&[3, 11, 7], &[77, 1, 11], DType::Bf16).unwrap();
        assert_eq!(transposed.storage_elements(), 231);
        assert_eq!(transposed.storage_bytes(), 462);
        assert!(!transposed.is_contiguous());
        assert_eq!(
            Layout::strided(&[2, 3], &[8, 1], DType::I32)
                .unwrap()
                .storage_elements(),
            11
        );
    }

    #[test]
    fn invalid_and_overflowing_layouts_are_rejected() {
        assert_eq!(
            Layout::contiguous(&[usize::MAX, 2], DType::F32),
            Err(Error::Overflow)
        );
        assert_eq!(
            Layout::strided(&[2], &[usize::MAX], DType::F32),
            Err(Error::Overflow)
        );
        assert!(Layout::strided(&[2, 3], &[0, 1], DType::F32).is_err());
        assert!(Layout::contiguous(&[0], DType::F32).is_err());
        assert!(Layout::contiguous(&[], DType::F32).is_err());
    }
}
