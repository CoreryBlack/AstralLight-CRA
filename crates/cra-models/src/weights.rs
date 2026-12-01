use cra_reference::Matrix;
use serde::Serialize;

#[cfg(test)]
use std::collections::BTreeMap;

#[cfg(test)]
pub(crate) enum Probe {
    Record(BTreeMap<String, Vec<f64>>),
    Shift { tensor: String, delta: Vec<f64> },
}

#[derive(Debug, Serialize)]
pub struct TensorSpec {
    pub name: String,
    pub shape: Vec<usize>,
    pub elements: usize,
}

pub(crate) struct Factory {
    seed: u64,
    specs: Vec<TensorSpec>,
    #[cfg(test)]
    pub probe: Option<Probe>,
}

impl Factory {
    pub fn new(seed: u64) -> Self {
        Self {
            seed,
            specs: Vec::new(),
            #[cfg(test)]
            probe: None,
        }
    }

    pub fn finish(&mut self) -> Vec<TensorSpec> {
        std::mem::take(&mut self.specs)
    }

    fn create(
        &mut self,
        name: impl Into<String>,
        shape: Vec<usize>,
        scale: Option<f64>,
    ) -> Vec<f64> {
        let name = name.into();
        let count = shape.iter().product();
        let values: Vec<f64> = if let Some(scale) = scale {
            let mut state = name
                .bytes()
                .fold(self.seed ^ 0xcbf29ce484222325, |state, byte| {
                    (state ^ u64::from(byte)).wrapping_mul(0x100000001b3)
                });
            (0..count)
                .map(|_| {
                    state = state.wrapping_add(0x9e3779b97f4a7c15);
                    let mut z = state;
                    z = (z ^ (z >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
                    z = (z ^ (z >> 27)).wrapping_mul(0x94d049bb133111eb);
                    let fraction = ((z ^ (z >> 31)) >> 11) as f64 * (1.0 / (1u64 << 53) as f64);
                    (2.0 * fraction - 1.0) * scale
                })
                .collect()
        } else {
            vec![1.0; count]
        };
        #[cfg(test)]
        let values = {
            let mut values = values;
            match &mut self.probe {
                Some(Probe::Record(record)) => {
                    assert!(record.insert(name.clone(), values.clone()).is_none());
                }
                Some(Probe::Shift { tensor, delta }) if tensor == &name => {
                    assert_eq!(values.len(), delta.len());
                    for (value, delta) in values.iter_mut().zip(delta) {
                        *value += *delta;
                    }
                }
                _ => {}
            }
            values
        };
        self.specs.push(TensorSpec {
            name,
            shape,
            elements: values.len(),
        });
        values
    }

    pub fn linear(&mut self, name: impl Into<String>, rows: usize, cols: usize) -> Linear {
        Linear {
            values: self.create(name, vec![rows, cols], Some((3.0 / cols as f64).sqrt())),
            cols,
        }
    }

    pub fn vector(&mut self, name: impl Into<String>, width: usize, fan_in: usize) -> Vec<f64> {
        self.create(name, vec![width], Some((3.0 / fan_in as f64).sqrt()))
    }

    pub fn matrix(
        &mut self,
        name: impl Into<String>,
        rows: usize,
        cols: usize,
    ) -> Result<Matrix, cra_reference::Error> {
        let linear = self.linear(name, rows, cols);
        Matrix::new(rows, cols, linear.values)
    }

    pub fn norm(&mut self, name: impl Into<String>, width: usize) -> Norm {
        Norm(self.create(name, vec![width], None))
    }
}

pub(crate) struct Linear {
    values: Vec<f64>,
    cols: usize,
}

impl Linear {
    pub fn apply(&self, x: &[f64]) -> Vec<f64> {
        debug_assert_eq!(x.len(), self.cols);
        self.values
            .chunks_exact(self.cols)
            .map(|row| dot(row, x))
            .collect()
    }

    pub fn row(&self, index: usize) -> &[f64] {
        &self.values[index * self.cols..(index + 1) * self.cols]
    }
}

pub(crate) struct Norm(Vec<f64>);

impl Norm {
    pub fn apply(&self, x: &[f64]) -> Vec<f64> {
        let scale = (dot(x, x) / x.len() as f64 + 1e-5).sqrt().recip();
        x.iter().zip(&self.0).map(|(x, w)| x * w * scale).collect()
    }
}

pub(crate) fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(a, b)| a * b).sum()
}
