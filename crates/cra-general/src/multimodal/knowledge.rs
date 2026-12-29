//! Optional structured relation evidence for one output position.
//! The caller supplies a bank and a path, never the true initial state.
use super::*;
use crate::relation::{CompiledReader, RelationBatch};

pub struct Knowledge<'a> {
    pub reader: &'a CompiledReader,
    /// One distinct decoder byte per reader state.
    pub alphabet: &'a [u8],
    /// [facts, states + relations]
    pub keys: &'a Tensor,
    /// [facts, states]
    pub values: &'a Tensor,
    /// One relation feature vector [relations] per hop.
    pub steps: &'a [Tensor],
}

impl Knowledge<'_> {
    /// Expand the smallest high-probability set covering 'coverage' of
    /// conditional state mass. Pool the predicted endpoints and redistribute
    /// only the alphabet's mass. Other byte logits remain bitwise unchanged.
    /// Returns the actual number of paths evaluated. No mutation on error.
    pub fn merge(&self, logits: &mut [f64], coverage: f64) -> Result<usize> {
        let v = self.alphabet.len();
        if logits.len() != 256
            || !(2..=256).contains(&v)
            || !math::all_finite(logits)
            || !(coverage > 0. && coverage <= 1.)
            || self.steps.is_empty()
        {
            return Err(Error::Value("invalid knowledge input or coverage".into()));
        }
        let &[f, k] = self.keys.shape() else {
            return Err(Error::Shape("expected a fact matrix".into()));
        };
        if k <= v
            || f == 0
            || self.values.shape() != [f, v]
            || self.steps.iter().any(|x| x.shape() != [k - v])
        {
            return Err(Error::Shape("inconsistent fact or path dimensions".into()));
        }
        let mut seen = [false; 256];
        let mut prior = Vec::new();
        for &byte in self.alphabet {
            if std::mem::replace(&mut seen[byte as usize], true) {
                return Err(Error::Value("duplicate state byte".into()));
            }
            prior.push(logits[byte as usize]);
        }
        let prob = math::softmax_forward(&prior)?;
        let mut order: Vec<_> = (0..v).collect();
        order.sort_by(|&a, &b| prior[b].total_cmp(&prior[a]));
        let mut mass = 0.;
        let mut n = 0;
        for &id in &order {
            n += 1;
            mass += prob[id];
            if mass >= coverage {
                break;
            }
        }
        let max = order[0];
        let log_total = prior[max] - prob[max].ln();
        let mut start = Tensor::zeros(vec![n, v])?;
        for (i, &id) in order[..n].iter().enumerate() {
            start.data_mut()[i * v + id] = 1.;
        }
        let repeat = |x: &Tensor| {
            let mut shape = vec![n];
            shape.extend(x.shape());
            crate::tensor::numel(&shape)?;
            Tensor::from_vec(shape, x.data().repeat(n))
        };
        let paths = RelationBatch {
            keys: repeat(self.keys)?,
            values: repeat(self.values)?,
            start,
            steps: self.steps.iter().map(repeat).collect::<Result<_>>()?,
        };
        let endpoints = self.reader.logits(&paths)?;
        let mut merged = vec![0f64; v];
        for (&id, row) in order.iter().zip(endpoints.data().chunks_exact(v)) {
            let weight = prob[id] / mass;
            for (y, p) in merged.iter_mut().zip(math::softmax_forward(row)?) {
                *y += weight * p;
            }
        }
        for value in &mut merged {
            *value = log_total + value.max(f64::MIN_POSITIVE).ln();
        }
        if !math::all_finite(&merged) {
            return Err(Error::NonFinite("knowledge merge".into()));
        }
        for (&byte, value) in self.alphabet.iter().zip(merged) {
            logits[byte as usize] = value;
        }
        Ok(n)
    }
}
