//! The discrete decisions in field.rs select rows. Every selected contrast
//! read, internal edge, emitted value and competition with the original slots
//! stays on the same tape as the rest of the CRA forward.
use super::{PairValue, Pulses, ReadMode, geometry::Read, memory::Unit};
use crate::{
    Result, math,
    tape::{
        Check, NodeId, Tape,
        ops_elementwise::{add, broadcast_mul, concat_last, scale, softmax},
        ops_index::{gather_last, reshape, sum_axis},
        ops_linear::linear,
    },
};

pub(super) fn join(tape: &mut Tape, parts: &[NodeId]) -> Result<NodeId> {
    if let [single] = parts {
        return Ok(*single);
    }
    let half = parts.len() / 2;
    let a = join(tape, &parts[..half])?;
    let b = join(tape, &parts[half..])?;
    concat_last(tape, "population concatenation", &Check::Full, a, b)
}

pub(crate) fn rows(tape: &mut Tape, parts: &[NodeId], width: usize) -> Result<NodeId> {
    let flat = join(tape, parts)?;
    reshape(
        tape,
        "population rows",
        &Check::Full,
        flat,
        vec![parts.len(), width],
    )
}

#[derive(Clone, Copy)]
pub(super) struct Attention {
    pair: Option<PairValue>,
    contrast: NodeId,
    bias: NodeId,
    keys: NodeId,
    values: NodeId,
}

impl Attention {
    pub fn prepare(tape: &mut Tape, unit: &Unit, mode: ReadMode, pair: PairValue) -> Result<Self> {
        let n = unit.rows.len();
        let linear;
        let read = if mode == ReadMode::LinearOnly && unit.read.uses_pair {
            linear = Read::linear(&unit.rows, unit.read.roles.clone());
            &linear
        } else {
            &unit.read
        };
        let w = unit.rows[0].width;
        let d = unit.rows[0].effect.len() - w;
        let channels = |start: usize, end: usize| {
            (start..end)
                .flat_map(|i| unit.rows.iter().map(move |r| r.effect[i]))
                .collect()
        };
        Ok(Self {
            pair: read.uses_pair.then_some(pair),
            contrast: tape.constant(vec![n, read.contrast.len() / n], read.contrast.clone())?,
            bias: tape.constant(vec![n], read.bias.clone())?,
            keys: tape.constant(vec![w, n], channels(0, w))?,
            values: tape.constant(vec![d, n], channels(w, w + d))?,
        })
    }

    pub fn read(self, tape: &mut Tape, ports: &[NodeId]) -> Result<(NodeId, NodeId)> {
        let mut query = join(tape, ports)?;
        if let Some(shared) = self.pair {
            let pair = shared.apply(tape, ports[0], ports[1])?;
            query = concat_last(tape, "neural interaction", &Check::Full, query, pair)?;
        }
        let a = linear(
            tape,
            "contrast attention",
            &Check::Full,
            query,
            self.contrast,
            Some(self.bias),
        )?;
        let k = linear(tape, "emitted address", &Check::Full, a, self.keys, None)?;
        let v = linear(
            tape,
            "emitted activation",
            &Check::Full,
            a,
            self.values,
            None,
        )?;
        Ok((k, v))
    }
}

impl Pulses {
    /// Relative precision of a complete observation against a unit prior for
    /// the recurrent state. No fixed slots, competing logits or vocabulary.
    pub(crate) fn confidence(&self, tape: &mut Tape) -> Result<NodeId> {
        let n = tape.node_shape(self.enabled)[0];
        let log_p = reshape(
            tape,
            "log precision",
            &Check::Full,
            self.log_prior,
            vec![n, 1],
        )?;
        let p = crate::tape::ops_elementwise::sigmoid(
            tape,
            "experience confidence",
            &Check::Full,
            log_p,
        )?;
        broadcast_mul(tape, "population gate", &Check::Full, p, self.enabled)
    }

    /// Compute one softmax across the original pool scores and a dynamic slot.
    /// This reformulation preserves the exact original pool on inactive rows.
    pub(crate) fn gate(
        &self,
        tape: &mut Tape,
        query: NodeId,
        scores: NodeId,
        projection: NodeId,
    ) -> Result<NodeId> {
        let n = tape.node_shape(scores)[0];
        let slots = tape.node_shape(scores)[1];
        let width = tape.node_shape(query)[2];
        let z = linear(
            tape,
            "population pool state",
            &Check::Full,
            self.keys,
            projection,
            None,
        )?;
        let q = reshape(
            tape,
            "population pool query",
            &Check::Full,
            query,
            vec![n, width],
        )?;
        let product = broadcast_mul(tape, "population pool dot", &Check::Full, z, q)?;
        let sums = sum_axis(tape, "population scores", &Check::Full, product, -1)?;
        let s = scale(
            tape,
            "population scores",
            &Check::Full,
            sums,
            math::inv_sqrt(width),
        )?;
        let s = add(
            tape,
            "population precision",
            &Check::Full,
            s,
            self.log_prior,
        )?;
        let last = reshape(tape, "population scores", &Check::Full, s, vec![n, 1])?;
        let all = concat_last(tape, "joint slot scores", &Check::Full, scores, last)?;
        let probability = softmax(tape, "joint slot probability", &Check::Full, all)?;
        let p = gather_last(
            tape,
            "population gate",
            &Check::Full,
            probability,
            &vec![slots as u32; n],
            1,
        )?;
        broadcast_mul(tape, "population gate", &Check::Full, p, self.enabled)
    }

    /// Mix the current neural result and the emitted value in a shared
    /// hidden coordinate system, returning a residual relative to x. The LM
    /// head, if present, is downstream and is never accessed here.
    pub(crate) fn pool(
        &self,
        tape: &mut Tape,
        x: NodeId,
        base: NodeId,
        gate: NodeId,
    ) -> Result<NodeId> {
        let old = add(tape, "provisional hidden", &Check::Full, x, base)?;
        let neg = scale(tape, "population difference", &Check::Full, old, -1.)?;
        let diff = add(
            tape,
            "population difference",
            &Check::Full,
            self.values,
            neg,
        )?;
        let delta = broadcast_mul(tape, "population write", &Check::Full, gate, diff)?;
        add(tape, "population residual", &Check::Full, base, delta)
    }
}
