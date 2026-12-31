//! Alternative observations in the native field. A wave can fan out from
//! one sensory object and join several views of it. Old constant ports come
//! from actual witnesses, never from a caller-provided operation dictionary.
use super::super::{
    Discovery, Survey,
    discovery::{MAX_WAVE, Route, Scope, Step, Trial, agrees, relative},
    hnsw::Index,
};
use super::{
    Attention, Edge, Emission, Field, Firing, NodeId, ReadMode, Relay, Signal, Source, affinity,
};
use crate::{Result, tape::Tape};
use sha2::{Digest, Sha256};
use std::collections::BTreeSet;

struct View {
    step: Step,
    key: NodeId,
    value: NodeId,
    precision: f64,
    recalled: Vec<usize>,
    ancestors: u32,
}

// Copy only the winning dependencies, preserving shared subcomputations.
fn extract(wave: &[View], k: usize) -> Route {
    let mut remap = [0; MAX_WAVE];
    let mut route = vec![];
    for (i, v) in wave[..=k].iter().enumerate() {
        if i != k && wave[k].ancestors & (1 << i) == 0 {
            continue;
        }
        remap[i] = route.len();
        let mut step = v.step.clone();
        for source in &mut step.sources {
            if let Source::Internal(j) = source {
                *j = remap[*j];
            }
        }
        route.push(step);
    }
    route
}

impl Field<'_> {
    // Execute both exploratory and retained observations with exactly the
    // same attention matrices as ordinary binding. No shadow enters the stream.
    fn fire_view(
        &mut self,
        tape: &mut Tape,
        raw: &[Signal],
        wave: &mut Vec<View>,
        step: Step,
    ) -> Result<bool> {
        if wave.len() >= MAX_WAVE
            || wave.iter().any(|v| v.step == step)
            || self.mode == ReadMode::WithoutUnit(step.unit)
        {
            return Ok(false);
        }
        let Some(i) = self.population.units.iter().position(|u| u.id == step.unit) else {
            return Ok(false);
        };
        let unit = &self.population.units[i];
        let mut ports = vec![];
        let mut joint = vec![];
        let mut recalled = vec![];
        let mut live = step.sources.iter();
        let mut ancestors = 0u32;
        let mut precision = unit.strength();
        for (&role, span) in unit.read.roles.iter().zip(&unit.read.ports) {
            let key = if span.rank() == 0 {
                recalled.push(role);
                let v = unit.rows[0].part(role);
                tape.constant(vec![1, v.len()], v.to_vec())?
            } else {
                match live.next() {
                    Some(&Source::Input(x)) => raw[x].address,
                    Some(&Source::Internal(x)) => {
                        let parent = &wave[x];
                        let edge = Edge {
                            from: parent.step.unit,
                            to: unit.id,
                            role,
                        };
                        if self.mode == ReadMode::WithoutEdge(edge)
                            || !self.population.links.contains_key(&edge)
                        {
                            return Ok(false);
                        }
                        ancestors |= parent.ancestors | (1 << x);
                        parent.key
                    }
                    None => return Ok(false),
                }
            };
            let x = tape.node_value(key).data();
            precision *= affinity(span.mismatch(x));
            if precision <= 0. {
                return Ok(false);
            }
            joint.extend_from_slice(x);
            ports.push(key);
        }
        precision *= affinity(unit.read.joint.mismatch(&joint));
        if precision <= 0.
            || live.next().is_some()
            || wave
                .iter()
                .enumerate()
                .any(|(j, v)| ancestors & (1 << j) != 0 && v.step.unit == unit.id)
        {
            return Ok(false);
        }
        let op = if let Some(op) = self.matrices[i] {
            op
        } else {
            let a = Attention::prepare(tape, unit, self.mode, self.projection.pair)?;
            self.matrices[i] = Some(a);
            a
        };
        let (key, value) = op.read(tape, &ports)?;
        if [key, value].iter().any(|&id| {
            tape.node_value(id)
                .data()
                .iter()
                .any(|x| !x.is_finite() || x.abs() > 1e60)
        }) {
            return Ok(false);
        }
        wave.push(View {
            key,
            value,
            step,
            recalled,
            ancestors,
            precision,
        });
        Ok(true)
    }

    fn diffuse(
        &mut self,
        tape: &mut Tape,
        raw: &[Signal],
        scope: &Scope,
        survey: &mut Survey,
    ) -> Result<Vec<View>> {
        let p = self.population;
        let index = p.index.get_or_init(|| Index::build(p));
        survey.indexed = index.len();
        let mut wave = vec![];
        let positions = scope
            .roots
            .iter()
            .filter_map(|&(id, r, x)| {
                let u = p.units.iter().find(|u| u.id == id)?;
                u.live_roles().contains(&r).then_some(x)
            })
            .collect::<BTreeSet<_>>();
        for x in positions {
            let q = tape.node_value(raw[x].address).data();
            let ports = match p.inquiry.policy {
                Discovery::Random(seed) => index.random(seed ^ p.clock.rotate_left(9) ^ x as u64),
                Discovery::Exact => {
                    survey.distances += index.len();
                    index.exact(p, q)
                }
                _ => index.search(p, q, &mut survey.distances),
            };
            survey.retrieved += ports.len();
            for hit in ports {
                self.fire_view(
                    tape,
                    raw,
                    &mut wave,
                    Step {
                        unit: p.units[hit.unit].id,
                        sources: vec![Source::Input(x)],
                    },
                )?;
            }
        }
        survey.seeds = wave.len();
        if p.inquiry.policy == Discovery::SeedsOnly {
            return Ok(wave);
        }
        // An address must arrive at every varying port of a receiver.
        // Expand from the newest arrival, optionally joining an earlier one.
        let mut head = 0;
        let mut attempts = 0;
        while head < wave.len() && wave.len() < MAX_WAVE {
            let from = wave[head].step.unit;
            for e in p
                .links
                .range(
                    Edge {
                        from,
                        to: 0,
                        role: 0,
                    }..,
                )
                .map(|(e, _)| e)
                .take_while(|e| e.from == from)
            {
                let u = p.units.iter().find(|u| u.id == e.to).unwrap();
                let roles = u.live_roles();
                let Some(j) = roles.iter().position(|&r| r == e.role) else {
                    continue;
                };
                if roles.len() > 2 {
                    continue;
                }
                for other in 0..if roles.len() == 1 { 1 } else { head } {
                    if attempts >= MAX_WAVE * MAX_WAVE || wave.len() == MAX_WAVE {
                        return Ok(wave);
                    }
                    attempts += 1;
                    let mut src = vec![Source::Internal(other); roles.len()];
                    src[j] = Source::Internal(head);
                    self.fire_view(
                        tape,
                        raw,
                        &mut wave,
                        Step {
                            unit: u.id,
                            sources: src,
                        },
                    )?;
                }
            }
            head += 1;
        }
        Ok(wave)
    }

    fn replay(
        &mut self,
        tape: &mut Tape,
        raw: &[Signal],
        wave: &[View],
        stimulus: &[f64],
        answer: &[f64],
    ) -> Result<Vec<f64>> {
        let mut errors = vec![f64::INFINITY; wave.len()];
        let width = stimulus.len() / raw.len();
        let mut original = raw.to_vec();
        for (s, key) in original.iter_mut().zip(stimulus.chunks_exact(width)) {
            s.address = tape.constant(vec![1, width], key.to_vec())?;
        }
        let mut replay = vec![];
        let mut map = [None; MAX_WAVE];
        'branch: for (k, view) in wave.iter().enumerate() {
            let mut step = view.step.clone();
            for src in &mut step.sources {
                if let Source::Internal(j) = src {
                    let Some(n) = map[*j] else { continue 'branch };
                    *j = n;
                }
            }
            if !self.fire_view(tape, &original, &mut replay, step)? {
                continue;
            }
            map[k] = Some(replay.len() - 1);
            let err = relative(tape.node_value(replay.last().unwrap().value).data(), answer);
            errors[k] = err;
        }
        Ok(errors)
    }

    pub(super) fn reassociate(
        &mut self,
        tape: &mut Tape,
        raw: &[Signal],
        out: &mut Emission,
        record: bool,
    ) -> Result<Option<Trial>> {
        let a = &out.alternatives;
        if a.len() < 2
            || out.circuit.truncated
            || a.iter().any(|f| !f.complete || f.edges.is_empty())
            || !a.iter().any(|f| f.edges != a[0].edges)
        {
            return Ok(None);
        }
        let base = tape.node_value(a[0].value).data();
        if a.iter()
            .skip(1)
            .any(|f| !agrees(base, tape.node_value(f.value).data()))
        {
            return Ok(None);
        }
        let scope = Scope {
            arity: raw.len(),
            edges: a.iter().flat_map(|f| f.edges.iter().copied()).collect(),
            roots: a
                .iter()
                .flat_map(|f| {
                    f.roots.iter().map(|&(id, r, x)| {
                        let pos = raw
                            .iter()
                            .position(|s| s.source == Source::Input(x))
                            .unwrap();
                        (id, r, pos)
                    })
                })
                .collect(),
        };
        // A re-used prefix can have implicit recalled cues. Do not open
        // a second question with an incomplete description of its inputs.
        if (0..scope.arity).any(|i| !scope.roots.iter().any(|r| r.2 == i)) {
            return Ok(None);
        }
        let inquiry = &self.population.inquiry;
        let mut stamp = Sha256::new();
        for s in raw {
            for v in tape.node_value(s.address).data() {
                stamp.update(v.to_le_bytes());
            }
        }
        let donor = inquiry.donor(&scope, self.mode);
        let direct = inquiry.lookup(&scope);
        let mut trial = Trial {
            analogy: None,
            ticket: direct
                .map(|c| c.when)
                .or_else(|| donor.as_ref().map(|(c, _, _)| c.when)),
            scope,
            stamp: stamp.finalize().into(),
            stimulus: vec![],
            proposals: vec![],
            applied: false,
        };
        if direct.is_none() && record {
            trial.stimulus = raw
                .iter()
                .flat_map(|s| tape.node_value(s.address).data().iter().copied())
                .collect();
        }
        let Some(case) = direct.or_else(|| donor.as_ref().map(|d| d.0)) else {
            return Ok(Some(trial));
        };
        if !record && !case.active() {
            return Ok(None);
        }
        let mut survey = Survey {
            checks: case.checks(),
            ..Default::default()
        };
        if case.route.is_empty() {
            let wave = self.diffuse(tape, raw, &trial.scope, &mut survey)?;
            // Re-execute the same dependencies on the triggering observation.
            // A failed branch must not suppress an unrelated one. Nothing
            // from this replay becomes an independent confirmation.
            survey.candidates = wave.len();
            let mut errors = self.replay(tape, raw, &wave, &case.stimulus, &case.answer)?;
            if let Some(second) = &case.counterexample {
                let other = self.replay(tape, raw, &wave, &second.stimulus, &second.answer)?;
                for (err, e) in errors.iter_mut().zip(other) {
                    if e >= relative(&case.anchor, &second.answer) {
                        *err = f64::INFINITY
                    } else {
                        *err = err.max(e)
                    }
                }
            } else {
                trial.stimulus = raw
                    .iter()
                    .flat_map(|s| tape.node_value(s.address).data().iter().copied())
                    .collect();
            }
            for (k, err) in errors.into_iter().enumerate() {
                if err <= super::super::discovery::MAX_ERROR
                    && err < relative(&case.anchor, &case.answer)
                {
                    trial.proposals.push((
                        extract(&wave, k),
                        tape.node_value(wave[k].value).data().to_vec(),
                        err,
                    ));
                }
            }
            survey.revisited = trial.proposals.len();
        } else {
            let route = donor
                .as_ref()
                .map(|(_, layout, _)| layout.rebind(&case.route));
            let route = route.as_ref().unwrap_or(&case.route);
            let mut wave = vec![];
            for step in route {
                if !self.fire_view(tape, raw, &mut wave, step.clone())? {
                    return Ok(Some(trial));
                }
            }
            let last = wave.last().unwrap();
            let y = tape.node_value(last.value).data();
            let apply = if let Some((_, layout, status)) = donor {
                let mut h = Sha256::new();
                for source in route.iter().flat_map(|s| &s.sources) {
                    if let Source::Input(i) = *source {
                        for x in tape.node_value(raw[i].address).data() {
                            h.update(x.to_le_bytes());
                        }
                    }
                }
                let gap = relative(y, tape.node_value(a[0].value).data());
                let mut material = Sha256::new();
                for &i in &layout.0 {
                    for x in tape.node_value(raw[i].address).data() {
                        material.update(x.to_le_bytes());
                    }
                }
                let context = case.partition.inspect(&layout);
                trial.analogy = Some(super::super::transfer::Analogy {
                    material: material.finalize().into(),
                    forecast: context.as_ref().and_then(|c| c.seal()),
                    layout,
                    object: h.finalize().into(),
                    status,
                    gap,
                });
                survey.context = context;
                survey.transfer = Some(status);
                status.writes()
            } else {
                case.active()
            };
            trial.proposals.push((route.clone(), y.to_vec(), 0.));
            survey.candidates = 1;
            if apply {
                trial.applied = true;
                out.key = last.key;
                out.value = last.value;
                // The reassociated signal participates in the ordinary
                // recurrent gate and value pool before the next token.
                out.circuit.firings = wave
                    .iter()
                    .map(|v| {
                        let roles = self
                            .population
                            .units
                            .iter()
                            .find(|u| u.id == v.step.unit)
                            .unwrap()
                            .live_roles();
                        Firing {
                            unit: v.step.unit,
                            prior_position: None,
                            precision: v.precision,
                            recalled: v.recalled.clone(),
                            inputs: roles
                                .into_iter()
                                .zip(v.step.sources.iter().map(|s| match s {
                                    Source::Input(x) => raw[*x].source,
                                    Source::Internal(_) => *s,
                                }))
                                .collect(),
                        }
                    })
                    .collect();
                self.relay = Some(Relay {
                    prefix: raw.iter().map(|s| s.address).collect(),
                    path: out.circuit.firings.clone(),
                    key: last.key,
                    activity: None,
                });
                out.circuit.competing += 1;
                if record {
                    // Credit the actual action. Keep the ordinary consensus
                    // at index one as the independent comparison.
                    out.alternatives.insert(
                        0,
                        super::Prediction {
                            roots: Default::default(),
                            value: last.value,
                            edges: out.circuit.edges(),
                            activity: Some(Default::default()),
                            complete: true,
                        },
                    );
                }
            }
        }
        survey.applied = trial.applied;
        out.circuit.survey = Some(survey);
        Ok(Some(trial))
    }
}
