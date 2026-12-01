use crate::Error;

#[derive(Clone, Debug)]
pub struct Matrix {
    rows: usize,
    cols: usize,
    coefficients: Vec<f64>,
}

impl Matrix {
    pub fn new(rows: usize, cols: usize, coefficients: Vec<f64>) -> Result<Self, Error> {
        if rows == 0 || cols == 0 || rows.checked_mul(cols) != Some(coefficients.len()) {
            return Err(Error::Shape("matrix coefficients"));
        }
        finite(&coefficients, "matrix coefficients")?;
        Ok(Self {
            rows,
            cols,
            coefficients,
        })
    }

    pub(crate) fn rows(&self) -> usize {
        self.rows
    }

    pub(crate) fn coefficients(&self) -> &[f64] {
        &self.coefficients
    }

    pub(crate) fn validate(
        &self,
        rows: usize,
        cols: usize,
        field: &'static str,
    ) -> Result<(), Error> {
        if self.rows != rows || self.cols != cols {
            return Err(Error::Shape(field));
        }
        Ok(())
    }

    pub(crate) fn apply(&self, input: &[f64]) -> Vec<f64> {
        debug_assert_eq!(self.cols, input.len());
        self.coefficients
            .chunks_exact(self.cols)
            .map(|row| dot(row, input))
            .collect()
    }
}

pub(crate) fn finite(values: &[f64], field: &'static str) -> Result<(), Error> {
    if values.iter().any(|x| !x.is_finite()) {
        return Err(Error::NonFinite(field));
    }
    Ok(())
}

pub(crate) fn dot(a: &[f64], b: &[f64]) -> f64 {
    debug_assert_eq!(a.len(), b.len());
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

pub(crate) fn softmax(mut scores: Vec<f64>) -> Result<Vec<f64>, Error> {
    if scores.is_empty() {
        return Err(Error::Config("softmax requires a nonempty pool"));
    }
    finite(&scores, "softmax scores")?;
    let max = scores.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    for score in &mut scores {
        *score = (*score - max).exp();
    }
    let sum: f64 = scores.iter().sum();
    for score in &mut scores {
        *score /= sum;
    }
    Ok(scores)
}

pub(crate) fn accumulate(out: &mut [f64], weight: f64, values: &[f64]) {
    debug_assert_eq!(out.len(), values.len());
    for (out, value) in out.iter_mut().zip(values) {
        *out += weight * value;
    }
}

pub(crate) fn sigmoid(value: f64) -> f64 {
    if value >= 0.0 {
        1.0 / (1.0 + (-value).exp())
    } else {
        let exp = value.exp();
        exp / (1.0 + exp)
    }
}

pub(crate) fn rope(values: &mut [f64], ordinal: usize, base: Option<f64>) {
    let Some(base) = base else { return };
    let width = values.len() as f64;
    for (pair, xy) in values.chunks_exact_mut(2).enumerate() {
        let angle = ordinal as f64 / base.powf(2.0 * pair as f64 / width);
        let (sin, cos) = angle.sin_cos();
        let (x, y) = (xy[0], xy[1]);
        xy[0] = x * cos - y * sin;
        xy[1] = x * sin + y * cos;
    }
}
