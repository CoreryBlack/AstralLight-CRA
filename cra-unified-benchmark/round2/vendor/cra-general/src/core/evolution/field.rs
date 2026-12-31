//! Sparse, synchronous propagation. A receptive field binds by activity,
//! never by a supplied graph, opcode, or task ID. Preferring broad support
//! is an explicit competition prior. It does not guarantee a correct path.

use super::{
    Circuit, Edge, Evolution, Firing, Projection, ReadMode, Source,
    memory::{Coverage, Forecast, MAX_ROLES, Population, Unit, affinity},
    ops::{self, Attention},
};
use crate::{
    Error, Mask, Result,
    tape::{Check, NodeId, Tape, ops_index::gather_rows, ops_linear::linear},
};
use std::{
    collections::{BTreeMap, BTreeSet},
    sync::Arc,
};

#[path = "diffusion.rs"]
mod diffusion;
use super::discovery::Trial;
const MAX_FIRINGS: usize = 48;

#[derive(Debug, Clone, Copy)]
pub(crate) struct Context<'a> {
    pub state: &'a Evolution,
    pub mode: ReadMode,
    /// Optional packed, position-free sensory embeddings in valid-row order.
    pub sensory: Option<NodeId>,
}

#[derive(Debug)]
pub(crate) struct Pulses {
    pub keys: NodeId,
    pub values: NodeId,
    pub(super) enabled: NodeId,
    pub(super) log_prior: NodeId,
    tokens: usize,
    paths: Vec<Option<Circuit>>,
    mode: ReadMode,
    pub(super) trial: Option<Trial>,
    alternatives: Vec<Prediction>,
}

#[derive(Debug)]
struct Prediction {
    roots: BTreeSet<(u64, usize, usize)>,
    value: NodeId,
    edges: BTreeSet<Edge>,
    activity: Option<BTreeMap<Edge, NodeId>>,
    complete: bool,
}

struct Emission {
    key: NodeId,
    value: NodeId,
    circuit: Circuit,
    alternatives: Vec<Prediction>,
}

impl Pulses {
    pub fn circuit(&self, row: usize, token: usize) -> Option<&Circuit> {
        if token >= self.tokens {
            return None;
        }
        self.paths
            .get(row.checked_mul(self.tokens)?.checked_add(token)?)?
            .as_ref()
    }
    pub(crate) fn modulates(&self) -> bool {
        self.mode != ReadMode::ValueOnly
    }
    pub(crate) fn writes(&self) -> bool {
        self.mode != ReadMode::AddressOnly
    }
    pub(super) fn forecasts<'a>(
        &'a self,
        tape: &'a Tape,
        population: &Population,
    ) -> Vec<Forecast<'a>> {
        self.alternatives
            .iter()
            .map(|p| Forecast {
                edges: &p.edges,
                activity: p.activity.as_ref().map(|xs| {
                    xs.iter()
                        .map(|(&edge, &id)| {
                            (
                                edge,
                                population.links[&edge].reaction(tape.node_value(id).data()),
                            )
                        })
                        .collect()
                }),
                complete: p.complete,
                predicted: tape.node_value(p.value).data(),
            })
            .collect()
    }
}

#[derive(Clone, Copy)]
struct Signal {
    address: NodeId,
    activity: Option<Activity>,
    source: Source,
    cover: Coverage,
}

struct Binding {
    ports: Vec<usize>,
    cover: Coverage,
    precision: f64,
}

#[derive(Clone, Copy)]
struct Activity {
    position: usize,
    hidden: NodeId,
}

#[derive(Clone, Copy)]
struct Fragment {
    address: NodeId,
    value: NodeId,
    activity: Option<Activity>,
}

// A validated result can be an input to a subsequent unit. Only the
// terminal address is visible, while its precise lineage remains auditable.
struct Relay {
    prefix: Vec<NodeId>,
    path: Vec<Firing>,
    key: NodeId,
    activity: Option<Activity>,
}

struct Field<'a> {
    relay: Option<Relay>,
    // Node identity preserves the complete ordered dependency tree. Two
    // objects with coincident values never share a fragment. Carry only
    // computations still present in the immediately preceding prefix.
    fragments: BTreeMap<(u64, Vec<NodeId>), Fragment>,
    population: &'a Population,
    mode: ReadMode,
    matrices: Vec<Option<Attention>>,
    projection: Projection,
}

fn ancestry(fired: &[Firing], winner: usize) -> Vec<bool> {
    let mut keep = vec![false; fired.len()];
    keep[winner] = true;
    for i in (0..=winner).rev() {
        if keep[i] {
            for &(_, source) in &fired[i].inputs {
                if let Source::Internal(j) = source {
                    keep[j] = true;
                }
            }
        }
    }
    keep
}

fn lineage(fired: &[Firing], winner: usize) -> Vec<Firing> {
    let keep = ancestry(fired, winner);
    let mut index = vec![0; fired.len()];
    let mut path = Vec::new();
    for (i, fire) in fired.iter().enumerate() {
        if !keep[i] {
            continue;
        }
        index[i] = path.len();
        let mut copy = fire.clone();
        for (_, source) in &mut copy.inputs {
            if let Source::Internal(j) = source {
                *j = index[*j];
            }
        }
        path.push(copy);
    }
    path
}

impl Field<'_> {
    // Record only contacts that actually contributed to this prediction.
    // A silent source is distinguishable from a disabled recurrent stream.
    fn prediction(
        &self,
        fired: &[Firing],
        value: NodeId,
        internal: &[Signal],
        i: usize,
        complete: bool,
        driven: bool,
    ) -> Prediction {
        let mut edges = BTreeSet::new();
        let mut roots = BTreeSet::new();
        let mut activity = driven.then(BTreeMap::new);
        for (f, used) in fired.iter().zip(ancestry(fired, i)) {
            if !used {
                continue;
            }
            for &(role, src) in &f.inputs {
                if let Source::Input(x) = src {
                    roots.insert((f.unit, role, x));
                }
                if let Source::Internal(p) = src {
                    let edge = Edge {
                        from: fired[p].unit,
                        to: f.unit,
                        role,
                    };
                    edges.insert(edge);
                    let parent = internal.iter().find(|s| s.source == Source::Internal(p));
                    if let (Some(map), Some(id)) = (&mut activity, parent.and_then(|s| s.activity))
                    {
                        map.insert(edge, id.hidden);
                    }
                }
            }
        }
        Prediction {
            roots,
            value,
            edges,
            activity,
            complete,
        }
    }

    fn bind(
        &self,
        tape: &Tape,
        unit: &Unit,
        signals: &[Signal],
        fired: &[Firing],
        prior: Option<&BTreeSet<(u64, Coverage)>>,
    ) -> Option<Binding> {
        let read = &unit.read;
        if signals.len() < read.ports.len() {
            return None;
        }
        let mut used = Coverage::default();
        let mut precision = unit.strength();
        let mut ports = vec![0; read.roles.len()];
        let mut order = (0..ports.len()).collect::<Vec<_>>();
        // Narrow fields compete for bindings first. Equal values still
        // belong to distinct sources, even if their addresses coincide.
        order.sort_by_key(|&i| read.ports[i].rank());
        for (step, i) in order.into_iter().enumerate() {
            let mut best: Option<usize> = None;
            let mut score = 0.;
            let mut preference = 0.;
            for (j, s) in signals.iter().enumerate() {
                if used & s.cover != 0 {
                    continue;
                }
                // A duplicate cannot fire. Let a weaker untried binding
                // compete instead of dropping the whole unit after selection.
                if step + 1 == ports.len()
                    && prior.is_some_and(|seen| seen.contains(&(unit.id, used | s.cover)))
                {
                    continue;
                }
                let mut gain = 1.;
                if let Source::Internal(parent) = s.source {
                    let edge = Edge {
                        from: fired[parent].unit,
                        to: unit.id,
                        role: read.roles[i],
                    };
                    if self.mode == ReadMode::NoLinks || self.mode == ReadMode::WithoutEdge(edge) {
                        continue;
                    }
                    let Some(synapse) = self.population.links.get(&edge) else {
                        continue;
                    };
                    let activity = s.activity.map(|h| tape.node_value(h.hidden).data());
                    let mode = if self.mode == ReadMode::WithoutContext(edge) {
                        ReadMode::NoContext
                    } else if self.mode == ReadMode::WithoutRecall(edge) {
                        ReadMode::NoRecall
                    } else {
                        self.mode
                    };
                    gain = synapse.gain(mode, activity);
                }
                let key = tape.node_value(s.address).data();
                let mut a = affinity(read.ports[i].mismatch(key)) * gain;
                // A port can individually recognize several objects. Before
                // binding the final one, check it in the context of the
                // other bound ports, not merely as an isolated address.
                if a > 0. && step + 1 == ports.len() {
                    ports[i] = j;
                    let context = ports
                        .iter()
                        .flat_map(|&p| tape.node_value(signals[p].address).data().iter().copied())
                        .collect::<Vec<_>>();
                    a *= affinity(read.joint.mismatch(&context));
                }
                // Local refractoriness: a recently consumed source is less
                // likely to win this same port again. An unchanged cue is
                // still usable. Confidence is independent of habituation.
                let used_here = fired
                    .iter()
                    .filter(|f| f.unit == unit.id && f.inputs.contains(&(read.roles[i], s.source)))
                    .count();
                let salience = a / (1 + used_here) as f64;
                // Among equally compatible explanations of the very same
                // sources, continue the one that actually fired earlier.
                let continues = self.mode != ReadMode::NoRelay
                    && s.activity.is_some()
                    && best.is_some_and(|prev| {
                        signals[prev].cover == s.cover && signals[prev].activity.is_none()
                    });
                if salience > preference || (salience == preference && continues) {
                    preference = salience;
                    score = a;
                    best = Some(j);
                }
            }
            let j = best?;
            used |= signals[j].cover;
            precision *= score;
            ports[i] = j;
        }
        (precision > 0.).then_some(Binding {
            ports,
            cover: used,
            precision,
        })
    }

    /// Internal fragments may propagate freely. A terminal write needs
    /// to account for the context. A previously discarded nuisance port
    /// can explain at most one additional source with matching activity.
    fn in_scope(&self, tape: &Tape, raw: &[Signal], cover: Coverage, path: &Circuit) -> bool {
        if cover.count_ones() as usize == raw.len() {
            return true;
        }
        let mut ignored = path
            .firings
            .iter()
            .flat_map(|f| {
                self.population
                    .units
                    .iter()
                    .find(|u| u.id == f.unit)
                    .into_iter()
                    .flat_map(|u| &u.read.ignored)
            })
            .collect::<Vec<_>>();
        for x in raw.iter().filter(|s| s.cover & cover == 0) {
            let key = tape.node_value(x.address).data();
            let Some(i) = ignored
                .iter()
                .position(|span| affinity(span.mismatch(key)) > 0.)
            else {
                return false;
            };
            ignored.swap_remove(i);
        }
        true
    }

    fn spread(
        &mut self,
        tape: &mut Tape,
        mut signals: Vec<Signal>,
        record: bool,
        driven: bool,
    ) -> Result<Option<Emission>> {
        let mut previous = std::mem::take(&mut self.fragments);
        let sources = signals.len() as u32;
        let mut emitted = Vec::new();
        let mut fired: Vec<Firing> = vec![];
        let mut prior = BTreeSet::new();
        // Absolute tape identities avoid leaking a relay across rows or
        // after its witnesses slide outside the bounded sensory suffix.
        if let Some(r) = &self.relay {
            if self.mode != ReadMode::NoContinuation
                && r.prefix.len() < signals.len()
                && r.prefix.iter().zip(&signals).all(|(x, s)| *x == s.address)
            {
                fired.clone_from(&r.path);
                let k = fired.len() - 1;
                fired[k].prior_position = r.activity.map(|h| h.position);
                let cover = (1u32 << r.prefix.len()) - 1;
                prior.insert((fired[k].unit, cover));
                signals.push(Signal {
                    address: r.key,
                    activity: r.activity,
                    source: Source::Internal(k),
                    cover,
                });
            } else {
                self.relay = None;
            }
        }
        let prefix = fired.len();
        let mut winner = None;
        let mut support = 0;
        let mut strength = 0.;
        let mut probes = 0;
        let mut truncated = false;
        'pulse: loop {
            let available = signals.len();
            for (i, u) in self.population.units.iter().enumerate() {
                if self.mode == ReadMode::WithoutUnit(u.id) {
                    continue;
                }
                probes += 1;
                let tried = (driven && self.mode != ReadMode::GreedyBinding).then_some(&prior);
                let Some(b) = self.bind(tape, u, &signals[..available], &fired, tried) else {
                    continue;
                };
                if !prior.insert((u.id, b.cover)) {
                    continue;
                }
                if fired.len() >= MAX_FIRINGS {
                    truncated = true;
                    break 'pulse;
                }
                let op = if let Some(op) = self.matrices[i] {
                    op
                } else {
                    let op = Attention::prepare(tape, u, self.mode, self.projection.pair)?;
                    self.matrices[i] = Some(op);
                    op
                };
                let parts = b
                    .ports
                    .iter()
                    .map(|&j| signals[j].address)
                    .collect::<Vec<_>>();
                let key = (u.id, parts);
                let fragment = if let Some(old) = previous.remove(&key) {
                    old
                } else {
                    let (address, value) = op.read(tape, &key.1)?;
                    Fragment {
                        address,
                        value,
                        activity: None,
                    }
                };
                if driven {
                    self.fragments.insert(key, fragment);
                }
                let Fragment {
                    address,
                    value,
                    activity,
                } = fragment;
                let inputs = u
                    .read
                    .roles
                    .iter()
                    .copied()
                    .zip(b.ports.iter().map(|&j| signals[j].source))
                    .collect();
                let index = fired.len();
                fired.push(Firing {
                    prior_position: activity.map(|s| s.position),
                    unit: u.id,
                    inputs,
                    precision: b.precision,
                    recalled: vec![],
                });
                signals.push(Signal {
                    address,
                    activity,
                    source: Source::Internal(index),
                    cover: b.cover,
                });
                emitted.push((b.cover, value));
                let count = b.cover.count_ones();
                if count > support || (count == support && b.precision > strength) {
                    support = count;
                    strength = b.precision;
                    winner = Some((address, value, index));
                }
            }
            if available == signals.len() {
                break;
            }
        }
        Ok(winner.and_then(|(key, value, k)| {
            // A local replay is unnecessary: only outputs already emitted
            // in this forward, using the same actual sources, are comparable.
            let cover = emitted[k - prefix].0;
            let path = |i| Circuit {
                firings: lineage(&fired, i),
                probes,
                truncated,
                competing: 0,
                survey: None,
            };
            let mut circuit = path(k);
            let raw = &signals[..sources as usize];
            if self.mode != ReadMode::AllowPartial && !self.in_scope(tape, raw, cover, &circuit) {
                return None;
            }
            let mut alternatives = vec![];
            for (offset, &(mask, activation)) in emitted.iter().enumerate() {
                let i = prefix + offset;
                if mask != cover {
                    continue;
                }
                circuit.competing += 1;
                if record {
                    alternatives.push(self.prediction(
                        &fired,
                        activation,
                        &signals[sources as usize..],
                        i,
                        support == sources,
                        driven,
                    ));
                    if i == k {
                        let last = alternatives.len() - 1;
                        alternatives.swap(0, last);
                    }
                }
            }
            Some(Emission {
                key,
                value,
                circuit,
                alternatives,
            })
        }))
    }
}

type StreamStep<'a> = dyn FnMut(&mut Tape, usize, Option<(NodeId, f64)>) -> Result<NodeId> + 'a;

impl Context<'_> {
    // The stream returns its actual post-interaction state before the next
    // prefix can bind. The fixed-layout reference has no stream callback.
    pub(crate) fn activate(
        &self,
        tape: &mut Tape,
        mask: &Mask,
        input: NodeId,
        params: &BTreeMap<String, NodeId>,
        targets: &[u32],
        mut step: Option<&mut StreamStep<'_>>,
    ) -> Result<Option<Arc<Pulses>>> {
        if targets.is_empty() {
            return Ok(None);
        }
        let projection = Projection::new(params, "")?;
        let [width, input_width]: [usize; 2] = tape
            .node_shape(projection.address)
            .try_into()
            .map_err(|_| Error::Shape("address matrix".into()))?;
        let population = &self.state.population;
        let mut field = Field {
            relay: None,
            fragments: BTreeMap::new(),
            population,
            mode: self.mode,
            matrices: vec![None; population.units.len()],
            projection,
        };
        let valid = mask
            .data()
            .iter()
            .enumerate()
            .filter_map(|(i, &v)| v.then_some(i as u32))
            .collect::<Vec<_>>();
        let rows = if let Some(x) = self.sensory {
            x
        } else {
            gather_rows(tape, "population stimuli", &Check::Full, input, &valid)?
        };
        let addresses = linear(
            tape,
            "population addresses",
            &Check::Full,
            rows,
            projection.address,
            None,
        )?;
        let tokens = mask.shape()[1];
        let mut paths = vec![None; mask.data().len()];
        let mut keys = Vec::with_capacity(targets.len());
        let mut values = Vec::with_capacity(targets.len());
        let mut log_prior = Vec::with_capacity(targets.len());
        let mut enabled = Vec::with_capacity(targets.len());
        let mut active = false;
        let mut alternatives = vec![];
        let zero_key = tape.constant(vec![1, width], vec![0.; width])?;
        let zero_value = tape.constant(vec![1, input_width], vec![0.; input_width])?;
        let mut cache = vec![None; valid.len()];
        let mut last_row = None;
        let retained = population.inquiry.stats().retained > 0;
        let mut trial = None;
        for (index, &target) in targets.iter().enumerate() {
            let end = valid.partition_point(|&i| i <= target);
            let row = (target as usize / tokens) * tokens;
            if last_row != Some(row) {
                field.fragments.clear();
                field.relay = None;
                last_row = Some(row);
            }
            let start = valid
                .partition_point(|&i| (i as usize) < row)
                .max(end.saturating_sub(MAX_ROLES));
            let mut inputs = Vec::with_capacity(end - start);
            for i in start..end {
                let address = if let Some(id) = cache[i] {
                    id
                } else {
                    let id = gather_rows(
                        tape,
                        "population address",
                        &Check::Full,
                        addresses,
                        &[i as u32],
                    )?;
                    cache[i] = Some(id);
                    id
                };
                inputs.push(Signal {
                    address,
                    activity: None,
                    source: Source::Input(valid[i] as usize - row),
                    cover: 1 << (i - start),
                });
            }
            let record = mask.shape()[0] == 1 && target == targets[targets.len() - 1];
            let discover = step.is_some()
                && population.inquiry.policy != super::Discovery::Disabled
                && !matches!(self.mode, ReadMode::NoDiscovery | ReadMode::NoLinks);
            let check = discover && (record || retained);
            let raw = check.then(|| inputs.clone());
            if let Some(mut emission) =
                field.spread(tape, inputs, record || check, step.is_some())?
            {
                if let Some(raw) = raw {
                    let test = field.reassociate(tape, &raw, &mut emission, record)?;
                    if record {
                        trial = test;
                    }
                }
                let Emission {
                    key,
                    value,
                    circuit: path,
                    alternatives: compared,
                } = emission;
                if record {
                    alternatives = compared;
                }
                let last = path.firings.last().expect("winner emits a path");
                let log_p = last.precision.ln();
                if let Some(advance) = &mut step {
                    let hit = (self.mode != ReadMode::ValueOnly).then_some((key, log_p));
                    let state = advance(tape, index, hit)?;
                    if hit.is_some() {
                        let activity = Some(Activity {
                            position: target as usize - row,
                            hidden: state,
                        });
                        if let Some(r) = field.relay.as_mut().filter(|r| r.key == key) {
                            r.activity = activity;
                        } else {
                            field
                                .fragments
                                .values_mut()
                                .find(|f| f.address == key)
                                .expect("emission comes from this prefix")
                                .activity = activity;
                        }
                    }
                }
                log_prior.push(log_p);
                enabled.push(1.);
                keys.push(key);
                values.push(value);
                paths[target as usize] = Some(path);
                active = true;
            } else {
                if let Some(advance) = &mut step {
                    advance(tape, index, None)?;
                }
                enabled.push(0.);
                log_prior.push(0.);
                keys.push(zero_key);
                values.push(zero_value);
            }
        }
        if !active {
            return Ok(None);
        }
        Ok(Some(Arc::new(Pulses {
            keys: ops::rows(tape, &keys, width)?,
            values: ops::rows(tape, &values, input_width)?,
            log_prior: tape.constant(vec![targets.len()], log_prior)?,
            enabled: tape.constant(vec![targets.len(), 1], enabled)?,
            paths,
            tokens,
            mode: self.mode,
            trial,
            alternatives,
        })))
    }
}
