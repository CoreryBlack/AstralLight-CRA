use std::collections::BTreeMap;

use crate::{HeadTrace, HeadWeights, Matrix, ReadTrace};

use super::tape::{Id, Tape};
use super::{apply, matrix};

pub(super) struct HeadGraph {
    pub nodes: BTreeMap<&'static str, Vec<Id>>,
    slot_width: usize,
}

pub(super) struct Projection {
    index: usize,
    key: Vec<Id>,
    value: Vec<Id>,
    left: Vec<Id>,
    right: Vec<Id>,
}

impl HeadGraph {
    pub fn new(tape: &mut Tape, head: &HeadWeights) -> Self {
        let mut nodes = BTreeMap::new();
        let mut mat = |name, weights: &Matrix| {
            nodes.insert(name, matrix(tape, weights));
        };
        for (name, weights) in [
            ("query", &head.query),
            ("key", &head.key),
            ("value", &head.value),
            ("state_query", &head.state_query),
            ("init", &head.init),
            ("write_gate", &head.write.gate),
            ("delta", &head.write.delta),
            ("pool_input", &head.pool.input),
            ("pool_state", &head.pool.state),
        ] {
            mat(name, weights);
        }
        if let Some(pair) = &head.pair {
            for (name, weights) in [
                ("left", &pair.left),
                ("right", &pair.right),
                ("pair_query", &pair.query),
                ("pair_value", &pair.value),
                ("pair_gate", &pair.gate),
            ] {
                mat(name, weights);
            }
            nodes.insert("pair_bias", vec![tape.leaf(pair.gate_bias)]);
        }
        nodes.insert(
            "slot_ids",
            head.slot_ids
                .iter()
                .flatten()
                .map(|&x| tape.leaf(x))
                .collect(),
        );
        nodes.insert(
            "write_bias",
            head.write.gate_bias.iter().map(|&x| tape.leaf(x)).collect(),
        );
        Self {
            nodes,
            slot_width: head.init.rows(),
        }
    }

    fn project_named(&self, tape: &mut Tape, name: &str, input: &[Id]) -> Vec<Id> {
        apply(tape, &self.nodes[name], input)
    }

    pub fn project(
        &self,
        tape: &mut Tape,
        input: &[Id],
        index: usize,
        ordinal: usize,
        base: Option<f64>,
    ) -> Projection {
        let mut key = self.project_named(tape, "key", input);
        tape.rope(&mut key, ordinal, base);
        let value = self.project_named(tape, "value", input);
        let (left, right) = if self.nodes.contains_key("left") {
            (
                self.project_named(tape, "left", &key),
                self.project_named(tape, "right", &key),
            )
        } else {
            (Vec::new(), Vec::new())
        };
        Projection {
            index,
            key,
            value,
            left,
            right,
        }
    }

    pub fn read(
        &self,
        tape: &mut Tape,
        x: &[Id],
        prefix: &[Projection],
        trace: &HeadTrace,
        rope_base: Option<f64>,
    ) -> Vec<Id> {
        let init = self.project_named(tape, "init", x);
        let mut states: Vec<Vec<Id>> = self.nodes["slot_ids"]
            .chunks_exact(self.slot_width)
            .map(|slot| {
                init.iter()
                    .zip(slot)
                    .map(|(&p, &id)| {
                        let start = tape.add(p, id);
                        tape.tanh(start)
                    })
                    .collect()
            })
            .collect();
        let mut latest_reads = Vec::new();
        let base = self.project_named(tape, "query", x);
        for round in &trace.rounds {
            latest_reads.clear();
            for (state, recorded) in states.iter_mut().zip(round) {
                let mut query = self.project_named(tape, "state_query", state);
                for (q, &b) in query.iter_mut().zip(&base) {
                    *q = tape.add(*q, b);
                }
                tape.rope(&mut query, prefix.len() - 1, rope_base);
                let inputs = [x, state.as_slice()].concat();
                let read = self.mixed(tape, &inputs, &query, prefix, recorded);
                let write_input = [inputs.as_slice(), read.as_slice()].concat();
                let gate = self.project_named(tape, "write_gate", &write_input);
                let delta = self.project_named(tape, "delta", &read);
                for (i, x) in state.iter_mut().enumerate() {
                    let g = tape.add(gate[i], self.nodes["write_bias"][i]);
                    let g = tape.sigmoid(g);
                    let change = tape.mul(g, delta[i]);
                    *x = tape.add(*x, change);
                }
                latest_reads.push(read);
            }
        }
        let pool_query = self.project_named(tape, "pool_input", x);
        let logits = states
            .iter()
            .map(|state| {
                let pooled_state = self.project_named(tape, "pool_state", state);
                tape.dot(&pool_query, &pooled_state)
            })
            .collect();
        let weights = tape.softmax(logits);
        tape.weighted(&weights, &latest_reads)
    }

    fn mixed(
        &self,
        tape: &mut Tape,
        input_state: &[Id],
        query: &[Id],
        prefix: &[Projection],
        recorded: &ReadTrace,
    ) -> Vec<Id> {
        let scale = (query.len() as f64).sqrt().recip();
        let logits = prefix
            .iter()
            .map(|p| {
                let dot = tape.dot(query, &p.key);
                tape.scale(dot, scale)
            })
            .collect();
        let weight = tape.softmax(logits);
        let values = prefix.iter().map(|r| r.value.clone()).collect::<Vec<_>>();
        let positions = tape.weighted(&weight, &values);
        // No relation softmax or gate exists for an empty selected pool.
        if recorded.pairs.is_empty() {
            return positions;
        }
        let relation_query = self.project_named(tape, "pair_query", input_state);
        let scale = (relation_query.len() as f64).sqrt().recip();
        let find = |index| {
            &prefix[prefix
                .binary_search_by_key(&index, |row| row.index)
                .expect("pair selected inside legal prefix")]
        };
        let mut pair_scores = Vec::new();
        let mut pair_values = Vec::new();
        for &(i, j) in &recorded.pairs {
            let (l, r) = (find(i), find(j));
            let relation = l
                .left
                .iter()
                .zip(&r.right)
                .map(|(&a, &b)| tape.mul(a, b))
                .collect::<Vec<_>>();
            let score = tape.dot(&relation, &relation_query);
            pair_scores.push(tape.scale(score, scale));
            let value = [&l.value, &r.value, &relation]
                .into_iter()
                .flat_map(|row| row.iter().copied())
                .collect::<Vec<_>>();
            pair_values.push(self.project_named(tape, "pair_value", &value));
        }
        let pair_weights = tape.softmax(pair_scores);
        let pairs = tape.weighted(&pair_weights, &pair_values);
        let gate = self.project_named(tape, "pair_gate", input_state)[0];
        let pre_gate = tape.add(gate, self.nodes["pair_bias"][0]);
        let gate = tape.sigmoid(pre_gate);
        let complement = tape.scale(gate, -1.0);
        let one = tape.leaf(1.0);
        let complement = tape.add(one, complement);
        positions
            .into_iter()
            .zip(pairs)
            .map(|(p, r)| {
                let p = tape.mul(complement, p);
                let r = tape.mul(gate, r);
                tape.add(p, r)
            })
            .collect()
    }
}
