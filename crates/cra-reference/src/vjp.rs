mod head;
mod tape;

use std::collections::BTreeMap;

use crate::math::finite;
use crate::{Error, FixedLayer, Matrix, Token};
use head::HeadGraph;
use tape::{Id, Tape};

/// Scalar-FP64 reference gradients at the forward-selected ordered pairs.
/// Names use `output` and `h{index}.{field}`; matrix entries and slot IDs are
/// flattened row-major. Padding and unreachable input rows have zero VJP.
#[derive(Debug)]
pub struct FixedVjp {
    pub parameters: BTreeMap<String, Vec<f64>>,
    pub inputs: Vec<Vec<Vec<f64>>>,
}

fn matrix(tape: &mut Tape, matrix: &Matrix) -> Vec<Id> {
    matrix
        .coefficients()
        .iter()
        .map(|&x| tape.leaf(x))
        .collect()
}

fn apply(tape: &mut Tape, matrix: &[Id], input: &[Id]) -> Vec<Id> {
    matrix
        .chunks_exact(input.len())
        .map(|row| tape.dot(row, input))
        .collect()
}

impl FixedLayer {
    /// Reference-only analytic reverse pass for small correctness fixtures.
    /// The discrete selection in the ordinary Rust forward is fixed; no VJP
    /// is defined for changes in shortlist membership or the sorted pair IDs.
    pub fn vjp(&self, samples: &[&[Token]], cotangent: &[&[Vec<f64>]]) -> Result<FixedVjp, Error> {
        if samples.len() != cotangent.len() {
            return Err(Error::Shape("VJP cotangent batch"));
        }
        if samples.len() > 8
            || samples.iter().map(|row| row.len()).sum::<usize>() > 32
            || self.width > 16
            || self.heads.len() > 4
            || self.config.rounds > 4
            || self.heads.iter().any(|head| {
                head.slot_ids.len() > 4
                    || [
                        head.key.rows(),
                        head.value.rows(),
                        head.init.rows(),
                        head.pool.input.rows(),
                    ]
                    .into_iter()
                    .any(|n| n > 16)
                    || head
                        .pair
                        .as_ref()
                        .is_some_and(|pair| pair.left.rows() > 16 || pair.max_pairs > 16)
            })
        {
            return Err(Error::Config("scalar VJP fixture limit exceeded"));
        }
        for (sample, delta) in samples.iter().zip(cotangent) {
            if sample.len() != delta.len() || delta.iter().any(|d| d.len() != self.width) {
                return Err(Error::Shape("VJP cotangent rows"));
            }
            for row in *delta {
                finite(row, "VJP cotangent")?;
            }
        }

        let traces = self.forward(samples)?;
        let mut tape = Tape::default();
        let output = matrix(&mut tape, &self.output);
        let heads = self
            .heads
            .iter()
            .map(|h| HeadGraph::new(&mut tape, h))
            .collect::<Vec<_>>();
        let mut inputs = Vec::new();
        let mut seeds = Vec::new();
        for ((sample, cotangent), trace) in samples.iter().zip(cotangent).zip(traces) {
            let rows: Vec<Vec<_>> = sample
                .iter()
                .map(|token| match token {
                    Token::Valid { activation, .. } => {
                        activation.iter().map(|&x| tape.leaf(x)).collect()
                    }
                    Token::Padding => Vec::new(),
                })
                .collect();
            let mut projected: Vec<BTreeMap<u32, Vec<_>>> =
                (0..heads.len()).map(|_| BTreeMap::new()).collect();
            for (index, (token, nodes)) in sample.iter().zip(&rows).enumerate() {
                let Token::Valid { segment, .. } = token else {
                    continue;
                };
                let mut embedded = Vec::new();
                for ((head, cache), trace) in heads
                    .iter()
                    .zip(&mut projected)
                    .zip(&trace.tokens[index].heads)
                {
                    let prefix = cache.entry(*segment).or_default();
                    let item =
                        head.project(&mut tape, nodes, index, prefix.len(), self.config.rope_base);
                    prefix.push(item);
                    embedded.extend(head.read(
                        &mut tape,
                        nodes,
                        prefix,
                        trace,
                        self.config.rope_base,
                    ));
                }
                let increment = apply(&mut tape, &output, &embedded);
                seeds.extend(increment.into_iter().zip(cotangent[index].iter().copied()));
            }
            inputs.push(rows);
        }
        let adjoints = tape.backward(&seeds)?;
        let mut parameters = BTreeMap::from([(
            "output".into(),
            output.iter().map(|&id| id.grad(&adjoints)).collect(),
        )]);
        for (index, head) in heads.into_iter().enumerate() {
            for (field, value) in head.nodes {
                parameters.insert(
                    format!("h{index}.{field}"),
                    value.into_iter().map(|id| id.grad(&adjoints)).collect(),
                );
            }
        }
        let inputs = inputs
            .into_iter()
            .map(|rows| {
                rows.into_iter()
                    .map(|row| {
                        if row.is_empty() {
                            vec![0.0; self.width]
                        } else {
                            row.into_iter().map(|id| id.grad(&adjoints)).collect()
                        }
                    })
                    .collect()
            })
            .collect();
        Ok(FixedVjp { parameters, inputs })
    }
}
