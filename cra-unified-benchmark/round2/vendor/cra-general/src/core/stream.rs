//! Slot-free CRA. Each valid position contributes one temporary activity to
//! a recurrent computation. Persistent unit identities belong to Evolution,
//! never to a parameter axis. The same ordered-pair MLP transforms both
//! transient neighbours and the bound ports of persistent units.

use super::{
    build::{Built, Options, parameter_leaves},
    evolution,
    pair::PairValue,
};
use crate::{
    CoreConfig, Error, Mask, Result, Selection, Weights,
    tape::{
        Check::Full,
        NodeId, Tape,
        ops_elementwise::{add, affine, broadcast_mul, scale, sigmoid, tanh},
        ops_index::{gather_rows, reshape, scatter_add_rows},
        ops_linear::linear,
    },
};
use std::collections::BTreeMap;

/// A scan never crosses a batch boundary. Padding has no transition. Each
/// round refines the current activity against the same incoming neighbour.
struct Scan<'a> {
    valid: &'a [u32],
    tokens: usize,
    rounds: usize,
    pair: PairValue,
    content: NodeId,
    addresses: NodeId,
    zero: NodeId,
    silence_transient: bool,
}

impl Scan<'_> {
    fn step(
        &self,
        tape: &mut Tape,
        i: usize,
        carry: NodeId,
        injection: Option<(NodeId, NodeId)>,
    ) -> Result<NodeId> {
        let at = &[i as u32];
        let content = gather_rows(tape, "current content", &Full, self.content, at)?;
        let mut state = gather_rows(tape, "current address", &Full, self.addresses, at)?;
        for _ in 0..self.rounds {
            let message = self.pair.apply(tape, carry, state)?;
            let sum = add(tape, "local interaction", &Full, content, message)?;
            state = tanh(tape, "stream activation", &Full, sum)?;
        }
        // An emitted address can alter later computation even if those
        // later positions have no applicable persistent unit of their own.
        if let Some((k, g)) = injection {
            // A unit contributes a neural interaction, not a copy of its
            // stored address. The same cell drives the scan and its contacts.
            if self.silence_transient {
                state = self.zero;
            }
            let interaction = self.pair.apply(tape, state, k)?;
            let cell = tanh(tape, "unit interaction", &Full, interaction)?;
            let complement = affine(tape, "transient weight", &Full, g, -1., 1.)?;
            let old = broadcast_mul(tape, "transient contribution", &Full, state, complement)?;
            let new = broadcast_mul(tape, "experience contribution", &Full, cell, g)?;
            state = add(tape, "recurrent activity", &Full, old, new)?;
        }
        Ok(state)
    }

    fn neighbours(&self, i: usize, j: usize) -> bool {
        self.valid[i] as usize / self.tokens == self.valid[j] as usize / self.tokens
    }

    // The optional reverse pass uses only the already selected addresses.
    // It never writes through to the causal contacts.
    fn reverse(&self, tape: &mut Tape, injection: Option<(NodeId, NodeId)>) -> Result<Vec<NodeId>> {
        let n = self.valid.len();
        let mut states = vec![self.zero; n];
        for i in (0..n).rev() {
            let carry = if i + 1 < n && self.neighbours(i, i + 1) {
                states[i + 1]
            } else {
                self.zero
            };
            let hit = if let Some((keys, gate)) =
                injection.filter(|&(_, gate)| tape.node_value(gate).data()[i] != 0.)
            {
                let at = &[i as u32];
                Some((
                    gather_rows(tape, "activated address", &Full, keys, at)?,
                    gather_rows(tape, "activated precision", &Full, gate, at)?,
                ))
            } else {
                None
            };
            states[i] = self.step(tape, i, carry, hit)?;
        }
        Ok(states)
    }
}

pub(super) fn build(
    tape: &mut Tape,
    weights: &Weights,
    config: &CoreConfig,
    input: NodeId,
    mask: &Mask,
    rounds: usize,
    options: Options<'_>,
) -> Result<Built> {
    config.validate()?;
    if options.slot_message.is_some() || options.feedback_seen.is_some() {
        return Err(Error::Config(
            "fixed-slot inputs cannot enter the dynamic core".into(),
        ));
    }
    let [batch, tokens] = *mask.shape() else {
        return Err(Error::Shape("stream mask must have shape [B,T]".into()));
    };
    let (w, d) = (config.width, config.input_width);
    if batch == 0 || tokens == 0 || tape.node_shape(input) != [batch, tokens, d] {
        return Err(Error::Shape("stream input must match [B,T,D]".into()));
    }
    let valid = mask
        .data()
        .iter()
        .enumerate()
        .filter_map(|(i, v)| v.then_some(i))
        .map(|i| u32::try_from(i).map_err(|_| Error::Overflow("stream row".into())))
        .collect::<Result<Vec<_>>>()?;
    let params = parameter_leaves(tape, weights, config, options.prefix)?;
    let mut names = BTreeMap::new();
    let mut register = |tape: &mut Tape, name: &str, id: NodeId| -> Result<()> {
        let name = format!("{}{name}", options.prefix);
        tape.register_name(&name, id)?;
        names.insert(name, id);
        Ok(())
    };
    let flat = reshape(
        tape,
        "stream input",
        &Full,
        input,
        vec![mask.data().len(), d],
    )?;
    let mut pulses = None;
    let output = if valid.is_empty() {
        tape.constant(vec![batch, tokens, d], vec![0.; mask.data().len() * d])?
    } else {
        let x = gather_rows(tape, "stream stimuli", &Full, flat, &valid)?;
        let addresses = linear(
            tape,
            "stream addresses",
            &Full,
            x,
            params["address.weight"],
            None,
        )?;
        let content = linear(
            tape,
            "stream content",
            &Full,
            x,
            params["content.weight"],
            None,
        )?;
        let scan = Scan {
            valid: &valid,
            tokens,
            rounds,
            pair: PairValue::from_params(&params, "")?,
            content,
            addresses,
            silence_transient: options
                .evolution
                .is_some_and(|c| c.mode == evolution::ReadMode::KeyOnly),
            zero: tape.constant(vec![1, w], vec![0.; w])?,
        };
        let mut forward = Vec::with_capacity(valid.len());
        let mut advance = |tape: &mut Tape, i: usize, hit: Option<(NodeId, f64)>| {
            let carry = if i > 0 && scan.neighbours(i - 1, i) {
                forward[i - 1]
            } else {
                scan.zero
            };
            let injection = if let Some((key, log_p)) = hit {
                let logit = tape.constant(vec![1, 1], vec![log_p])?;
                Some((key, sigmoid(tape, "current confidence", &Full, logit)?))
            } else {
                None
            };
            let h = scan.step(tape, i, carry, injection)?;
            forward.push(h);
            Ok(h)
        };
        if let Some(context) = options.evolution {
            pulses = context.activate(tape, mask, flat, &params, &valid, Some(&mut advance))?;
        } else {
            for i in 0..valid.len() {
                advance(tape, i, None)?;
            }
        }
        let active = if let Some(p) = &pulses {
            let gate = p.confidence(tape)?;
            register(tape, "population_address", p.keys)?;
            register(tape, "population_value", p.values)?;
            register(tape, "population_gate", gate)?;
            Some((p, gate))
        } else {
            None
        };
        let injection = active
            .filter(|(p, _)| p.modulates())
            .map(|(p, g)| (p.keys, g));
        let mut state = evolution::rows(tape, &forward, w)?;
        if !options.causal {
            let reverse = scan.reverse(tape, injection)?;
            let back = evolution::rows(tape, &reverse, w)?;
            let both = add(tape, "bidirectional activity", &Full, state, back)?;
            state = scale(tape, "bidirectional mean", &Full, both, 0.5)?;
        }
        register(tape, "stream_state", state)?;
        let base = linear(
            tape,
            "stream readout",
            &Full,
            state,
            params["stream_output.weight"],
            None,
        )?;
        let residual = if let Some((p, gate)) = active.filter(|(p, _)| p.writes()) {
            p.pool(tape, x, base, gate)?
        } else {
            base
        };
        let y = add(tape, "stream result", &Full, x, residual)?;
        let grid = scatter_add_rows(tape, "stream rows", &Full, y, &valid, mask.data().len())?;
        reshape(tape, "stream output", &Full, grid, vec![batch, tokens, d])?
    };
    register(tape, "output", output)?;
    // Empty public trace for the legacy discrete selector. No slot tensors,
    // pair-score grid, candidate bank or fixed-layout mask are constructed.
    let selection = Selection {
        k: 0,
        n: 0,
        indices: vec![],
        valid: vec![],
        scores: vec![],
        weights: vec![],
    };
    Ok(Built {
        pulses,
        output,
        names,
        selection,
        round_selections: vec![],
        candidate_state: None,
        round_params: vec![],
        params,
    })
}
