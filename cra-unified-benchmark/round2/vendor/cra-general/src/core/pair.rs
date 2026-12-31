//! The same parameter leaves and tensor operations for ordinary selected
//! pairs and experience-driven interactions. No second network.
use crate::{
    Error, Result,
    tape::{
        Check, NodeId, Tape,
        ops_elementwise::{broadcast_add, concat_last, gelu},
        ops_linear::linear,
    },
};
use std::collections::BTreeMap;

#[derive(Clone, Copy)]
pub(crate) struct PairValue {
    l: NodeId,
    r: NodeId,
    w0: NodeId,
    b0: NodeId,
    w2: NodeId,
    b2: NodeId,
}

impl PairValue {
    pub fn from_params(params: &BTreeMap<String, NodeId>, prefix: &str) -> Result<Self> {
        let get = |name: &str| {
            params
                .get(&format!("{prefix}{name}"))
                .copied()
                .ok_or_else(|| Error::Value(format!("missing pair parameter {name}")))
        };
        Ok(Self {
            l: get("pair_left_role")?,
            r: get("pair_right_role")?,
            w0: get("pair_value.0.weight")?,
            b0: get("pair_value.0.bias")?,
            w2: get("pair_value.2.weight")?,
            b2: get("pair_value.2.bias")?,
        })
    }
    pub fn apply(self, tape: &mut Tape, left: NodeId, right: NodeId) -> Result<NodeId> {
        let left_role = broadcast_add(
            tape,
            "pair value pre-activation",
            &Check::Full,
            left,
            self.l,
        )?;
        let right_role = broadcast_add(
            tape,
            "pair value pre-activation",
            &Check::Full,
            right,
            self.r,
        )?;
        let ordered = concat_last(
            tape,
            "pair value pre-activation",
            &Check::Full,
            left_role,
            right_role,
        )?;
        let hidden = linear(
            tape,
            "pair value pre-activation",
            &Check::Full,
            ordered,
            self.w0,
            Some(self.b0),
        )?;
        let hidden = gelu(tape, "pair value activation", &Check::Full, hidden)?;
        let values = linear(
            tape,
            "pair value output",
            &Check::Full,
            hidden,
            self.w2,
            Some(self.b2),
        )?;

        Ok(values)
    }
}
