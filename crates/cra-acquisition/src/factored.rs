//! Execution using the existing frozen three-relation, four-state CRA reader.
//! The planner handles coordinate selection. Verified maps supply facts.
//! Neither the teacher nor the answer trace is available here.
use crate::{
    language::{Rule, Transform, digits, pack},
    memory::Archive,
};
use anyhow::{Result, ensure};
use cra_general::{
    Error, Tensor,
    relation::{CompiledReader, RelationBatch},
};
use sha2::{Digest, Sha256};

const READER: &str = include_str!(
    "../../../experiments/verification/cra-relation-reader-v1/factored-w8-seed101.json"
);
pub const SNAPSHOT: &str = "62b6c6e52fffc550214b0feea26ca5cef82f32bbf2f65df64bcd5928099fb5ef";
pub struct Executor(CompiledReader);

impl Executor {
    pub fn frozen() -> Result<Self> {
        ensure!(
            format!("{:x}", Sha256::digest(READER)) == SNAPSHOT,
            "unexpected Factored weights"
        );
        Ok(Self(CompiledReader::from_json(READER)?))
    }
    /// Each of the three output coordinates follows its source through
    /// the same sequence of level maps. Keep the soft probability state
    /// throughout, and abstain on ties rather than using a symbolic fallback.
    pub fn infer(&self, memory: &Archive, world: u8, x: u8, path: &[u8]) -> Result<Option<u8>> {
        let Some(steps) = memory.resolve(world, x, path)? else {
            return Ok(None);
        };
        let batch = relation_batch(x, &steps, memory.bindings(world)?)?;
        Ok(self.read(&batch)?.map(pack))
    }

    /// Read three independently selected four-state functions in one hop.
    /// Every query sees the same twelve facts. The relation feature selects
    /// the row, and the state feature selects the argument within that row.
    pub(crate) fn read_rows(&self, input: [u8; 3], rows: [[u8; 4]; 3]) -> Result<Option<[u8; 3]>> {
        let step = Tensor::from_vec(vec![3, 3], vec![1., 0., 0., 0., 1., 0., 0., 0., 1.])?;
        self.read(&build_batch(input, rows.map(Some), vec![step])?)
    }

    fn read(&self, batch: &RelationBatch) -> Result<Option<[u8; 3]>> {
        let logits = match self.0.logits(batch) {
            Ok(tensor) => tensor,
            Err(Error::NonFinite(_)) => return Ok(None),
            Err(error) => return Err(error.into()),
        };
        ensure!(logits.shape() == [3, 4], "unexpected Factored output shape");
        let mut out = [0u8; 3];
        for (dest, scores) in out.iter_mut().zip(logits.data().chunks_exact(4)) {
            let Some(best) = unique_best(scores) else {
                return Ok(None);
            };
            *dest = best;
        }
        Ok(Some(out))
    }
}

fn unique_best(scores: &[f64]) -> Option<u8> {
    if !scores.iter().all(|x| x.is_finite()) {
        return None;
    }
    let best = scores.iter().copied().reduce(f64::max)?;
    let mut winners = scores.iter().enumerate().filter(|&(_, &s)| s == best);
    let (index, _) = winners.next()?;
    winners.next().is_none().then_some(index as u8)
}

fn relation_batch(
    x: u8,
    steps: &[(u8, Transform)],
    rules: &[Option<Rule>; 5],
) -> Result<RelationBatch> {
    let mut reorder = digits(x);
    let mut queries = Vec::new();
    for &(id, t) in steps {
        reorder = t.sources.map(|i| reorder[i as usize]);
        let mut op = [0.; 3];
        op[id as usize] = 1.;
        queries.push(Tensor::from_vec(vec![3, 3], op.repeat(3))?);
    }
    let mut rows = [None; 3];
    for (id, rule) in rules[..3].iter().enumerate() {
        if let Some(Rule::Primitive(t)) = rule {
            rows[id] = Some([0, 1, 2, 3].map(|source| t.level.apply(source)));
        }
    }
    build_batch(reorder, rows, queries)
}

fn build_batch(
    input: [u8; 3],
    rows: [Option<[u8; 4]>; 3],
    queries: Vec<Tensor>,
) -> Result<RelationBatch> {
    ensure!(input.iter().all(|&x| x < 4), "invalid Factored argument");
    let mut keys = Vec::with_capacity(12 * 7);
    let mut values = Vec::with_capacity(12 * 4);
    for (id, row) in rows.into_iter().enumerate() {
        let Some(row) = row else { continue };
        for (source, target) in row.into_iter().enumerate() {
            ensure!(target < 4, "invalid Factored row value");
            let mut key = [0.; 7];
            key[source] = 1.;
            key[4 + id] = 1.;
            keys.extend(key);
            let mut value = [0.; 4];
            value[target as usize] = 1.;
            values.extend(value);
        }
    }
    let n = values.len() / 4;
    let mut start = [0.; 12];
    for (i, v) in input.iter().enumerate() {
        start[4 * i + *v as usize] = 1.;
    }
    Ok(RelationBatch {
        keys: Tensor::from_vec(vec![3, n, 7], keys.repeat(3))?,
        values: Tensor::from_vec(vec![3, n, 4], values.repeat(3))?,
        start: Tensor::from_vec(vec![3, 4], start.to_vec())?,
        steps: queries,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn frozen_rows_cover_every_four_state_map_and_argument() -> Result<()> {
        let reader = Executor::frozen()?;
        for code in 0..=u8::MAX {
            // Each relation spans all 256 maps, with competing facts in the bank.
            let rows = [code, code.rotate_left(2), !code]
                .map(|n| [0, 2, 4, 6].map(|shift| (n >> shift) & 3));
            for x in 0..4 {
                let input = [x, (x + 1) % 4, (x + 2) % 4];
                let expected = std::array::from_fn(|i| rows[i][input[i] as usize]);
                assert_eq!(reader.read_rows(input, rows)?, Some(expected));
            }
        }
        Ok(())
    }

    #[test]
    fn invalid_query_or_fact_is_an_error_even_for_unread_values() -> Result<()> {
        let reader = Executor::frozen()?;
        let mut rows = [[0; 4]; 3];
        assert!(reader.read_rows([4, 0, 0], rows).is_err());
        rows[2][3] = u8::MAX;
        assert!(reader.read_rows([0; 3], rows).is_err());
        Ok(())
    }

    #[test]
    fn tied_or_nonfinite_logits_abstain() {
        assert_eq!(unique_best(&[1., 0., 1., -1.]), None);
        for invalid in [f64::INFINITY, f64::NEG_INFINITY, f64::NAN] {
            assert_eq!(unique_best(&[0., invalid, 1., -1.]), None);
        }
    }
}
