//! Experience-dependent computation inside the shared CRA core.
//!
//! A model owns a bounded population. A forward is read-only and produces a
//! single-use receipt tied to the model revision. Explicitly deferring an
//! eligible competition freezes its predictions before any feedback. Only
//! real observations change contacts. Reads share the neural address
//! projection and tensor tape with the current stream.
//! Frozen parameters, discrete structural state and current activations have
//! separate lifetimes. No optimizer or external program interpreter is used.
mod contact;
mod contrast;
pub use contrast::{ContextReport, Distinction, Relation, Representation};
mod delayed;
mod discovery;
mod transfer;
pub use transfer::{Challenge, Transfer, TransferStats};
mod hnsw;
pub use delayed::{DelayedReport, Pending, Question};
pub use discovery::{Discovery, DiscoveryStats, Finding, Survey};
mod field;
mod geometry;
mod memory;
mod ops;
mod recall;
pub use recall::RecallStats;
mod snapshot;
pub(crate) use snapshot::{LIMIT, identity};

use super::pair::PairValue;
use crate::{
    Error, Result,
    tape::{Check, NodeId, Tape, ops_index::gather_rows, ops_linear::linear},
};
use memory::{MAX_ROLES, MAX_VALUES, Population, Trace};
use serde::{Deserialize, Serialize};
use std::{collections::BTreeSet, sync::Arc};

pub(crate) use field::{Context, Pulses};
pub(crate) use ops::rows;

/// A directed connection to a specific receptive field of another unit.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Edge {
    pub from: u64,
    pub to: u64,
    pub role: usize,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum Source {
    /// Absolute token position in the same batch row.
    Input(usize),
    /// Index of an earlier firing in this causal path.
    Internal(usize),
}
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct Firing {
    /// Last position where this exact computation drove the recurrent stream.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub prior_position: Option<usize>,
    pub unit: u64,
    pub inputs: Vec<(usize, Source)>,
    /// Extra constant ports reactivated from this unit's own witnesses.
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub recalled: Vec<usize>,
    pub precision: f64,
}
/// Ancestors of the winning pulse, in execution order.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct Circuit {
    pub firings: Vec<Firing>,
    pub probes: usize,
    pub truncated: bool,
    /// Number of simultaneous explanations with equally broad support.
    pub competing: usize,
    /// Shadow computations have no influence on this path until validated.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub survey: Option<Survey>,
}

impl Circuit {
    pub fn edges(&self) -> BTreeSet<Edge> {
        let mut edges = BTreeSet::new();
        for f in &self.firings {
            for &(role, source) in &f.inputs {
                if let Source::Internal(i) = source {
                    if let Some(parent) = self.firings.get(i) {
                        edges.insert(Edge {
                            from: parent.unit,
                            to: f.unit,
                            role,
                        });
                    }
                }
            }
        }
        edges
    }
}

#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct UnitInfo {
    pub id: u64,
    pub witnesses: usize,
    pub arity: usize,
    pub roles: Vec<usize>,
    pub rank: usize,
    pub uses_pair: bool,
    pub surprise: f64,
}
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub enum Change {
    Born(u64),
    Split { parent: u64, child: u64 },
    Merged { retained: u64, absorbed: u64 },
    Expired(u64),
}
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct Report {
    pub event: u64,
    /// Number of sensory inputs used from the end of the valid prefix.
    pub observed_inputs: usize,
    pub changes: Vec<Change>,
    pub formed: Vec<Edge>,
    pub lost: Vec<Edge>,
    /// Credited contacts on the winning path. Local applicability
    /// evidence does not change the reliability of the underlying edges.
    pub credited: Vec<Edge>,
    /// A successful composite did not suppress feedback for an existing direct input.
    pub refreshed_direct: bool,
    pub compared: usize,
    pub agreement: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub finding: Option<Finding>,
}

/// Read-only interventions on a frozen population. Never used for updates.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum ReadMode {
    #[default]
    Full,
    Off,
    NoLinks,
    /// Retain the same population but withhold learned reassociations.
    NoDiscovery,
    /// Require the original sensory order even if variants were verified.
    ExactScope,
    /// Transfer only to exact presentations backed by two actual outcomes.
    ObservedOnly,
    /// Use only V6 order constraints on the very same history.
    Pairwise,
    /// Withhold the local decision only on paths requiring this relation.
    WithoutRelation(Relation),
    /// Ignore order evidence for the purpose of a read-only control.
    ForceTransfer,
    /// Preserve the confirmed computation, withhold its terminal as a later input.
    NoContinuation,
    /// Control: permit a matching fragment to write into an unfamiliar context.
    AllowPartial,
    /// Preserve the graph but ignore evidence about relative reliability.
    NeutralLinks,
    /// Keep unconditional edge reliability but remove state-dependent transmission.
    NoContext,
    /// Read the running moments without consulting past competing episodes.
    NoRecall,
    /// Consult the same episodes without comparing their predictive track record.
    UncheckedRecall,
    /// Remove the local evidence of only this edge at read time.
    WithoutRecall(Edge),
    /// Keep a particular edge and its mean credit, silencing only its state coupling.
    WithoutContext(Edge),
    /// Keep evidence of a prior firing but silence its continuous coordinates.
    PresenceOnly,
    /// Silence the incoming transient only during a successful unit interaction.
    KeyOnly,
    /// Disable continuation preference between equally supported alternatives.
    NoRelay,
    /// Let an already used binding suppress untried competitors.
    GreedyBinding,
    /// Allow addresses to affect hidden activity, disable the direct value write.
    AddressOnly,
    /// Suppress address injection into recurrent state or fixed slots, keep the direct write.
    ValueOnly,
    /// Use the same sensory evidence without the shared neural pair channel.
    LinearOnly,
    WithoutUnit(u64),
    WithoutEdge(Edge),
}

/// State owned by the model itself. Cloning forks the history while keeping
/// pending feedback isolated even between two bit-identical individuals.
#[derive(Debug, Default)]
pub struct Evolution {
    population: Population,
    individual: Arc<()>,
    revision: Arc<()>,
}

impl Clone for Evolution {
    fn clone(&self) -> Self {
        Self {
            population: self.population.clone(),
            individual: Arc::new(()),
            revision: Arc::new(()),
        }
    }
}

#[derive(Debug)]
pub(crate) struct History {
    revision: Option<Arc<()>>,
    pub(crate) pulses: Option<Arc<Pulses>>,
}

impl History {
    pub(crate) fn has_transfer(&self) -> bool {
        self.pulses
            .as_ref()
            .and_then(|p| p.trial.as_ref())
            .is_some_and(|t| t.analogy.is_some())
    }
    pub fn circuit(&self, row: usize, token: usize) -> Option<&Circuit> {
        self.pulses.as_ref()?.circuit(row, token)
    }
}

#[derive(Clone, Copy)]
pub(crate) struct Projection {
    address: NodeId,
    pair: PairValue,
}

impl Projection {
    pub fn new(params: &std::collections::BTreeMap<String, NodeId>, prefix: &str) -> Result<Self> {
        Ok(Self {
            address: *params
                .get(&format!("{prefix}address.weight"))
                .ok_or_else(|| Error::Value("missing address parameter".into()))?,
            pair: PairValue::from_params(params, prefix)?,
        })
    }
}

impl Evolution {
    /// Pending and retained questions together, observed collisions, active methods.
    pub fn discoveries(&self) -> DiscoveryStats {
        self.population.inquiry.stats()
    }
    pub(crate) fn discovery_policy(&mut self, policy: Discovery) -> Result<()> {
        if self.observations() != 0 {
            return Err(Error::Value(
                "select discovery controls before observation".into(),
            ));
        }
        self.population.inquiry.policy = policy;
        self.revision = Arc::new(());
        Ok(())
    }
    pub fn transfers(&self) -> TransferStats {
        self.population.inquiry.transfer_stats()
    }
    pub fn observations(&self) -> u64 {
        self.population.clock
    }
    pub fn units(&self) -> Vec<UnitInfo> {
        self.population.units.iter().map(|x| x.info()).collect()
    }
    pub fn edges(&self) -> impl Iterator<Item = Edge> + '_ {
        self.population.links.keys().copied()
    }
    pub fn credit(&self, edge: Edge) -> Option<(u64, f64)> {
        self.population
            .links
            .get(&edge)
            .map(|x| (x.observations, x.agreement))
    }
    /// Number of conditional comparisons, separate from unconditional credit.
    pub fn context_observations(&self, edge: Edge) -> Option<u64> {
        self.population.links.get(&edge).map(|s| s.samples())
    }
    /// Floating-point storage for conditional contacts, excluding sensory witnesses.
    pub fn context_scalars(&self) -> usize {
        self.population.context_values()
    }
    /// Extra storage for local, outcome-backed comparisons (excludes integer metadata).
    pub fn recall_scalars(&self) -> usize {
        self.population.recall_values()
    }
    pub fn recall(&self, edge: Edge) -> Option<RecallStats> {
        self.population.links.get(&edge).map(|s| s.recall.stats())
    }
    /// Floating-point storage for sensory witnesses.
    pub fn retained_scalars(&self) -> usize {
        self.population.stored_values()
    }
    pub(crate) fn active(&self) -> bool {
        !self.population.units.is_empty()
    }
    pub(crate) fn history(&self, pulses: Option<Arc<Pulses>>, commit: bool) -> History {
        History {
            revision: commit.then(|| self.revision.clone()),
            pulses,
        }
    }
    pub(crate) fn context(
        &self,
        mode: ReadMode,
        sensory: Option<crate::tape::NodeId>,
    ) -> Option<Context<'_>> {
        (self.active() && mode != ReadMode::Off).then_some(Context {
            state: self,
            mode,
            sensory,
        })
    }
    fn check_revision(&self, history: &History) -> Result<()> {
        if !history
            .revision
            .as_ref()
            .is_some_and(|v| Arc::ptr_eq(&self.revision, v))
        {
            return Err(Error::Value("foreign, intervened or stale forward".into()));
        }
        Ok(())
    }
    pub(crate) fn observe(
        &mut self,
        history: &History,
        stimulus: &[f64],
        projection: Projection,
        sensory: &[f64],
        motor: &[f64],
        tape: &mut Tape,
    ) -> Result<Report> {
        self.check_revision(history)?;
        let [width, d]: [usize; 2] = tape
            .node_shape(projection.address)
            .try_into()
            .map_err(|_| Error::Shape("address matrix".into()))?;
        // Observe the same bounded prefix suffix that could have fired.
        let arity = (stimulus.len() / d).min(MAX_ROLES);
        if stimulus.len() % d != 0
            || !(2..=MAX_ROLES).contains(&arity)
            || sensory.len() != d
            || motor.len() != d
            || (arity + 1 + usize::from(arity == 2))
                .saturating_mul(width)
                .saturating_add(d)
                > MAX_VALUES
        {
            return Err(Error::Shape(
                "invalid observation size or native evidence budget".into(),
            ));
        }
        // Encode actual experience with the same tensor operations and
        // frozen parameter leaves as a subsequent inference. The outcome
        // is not an input to the pair operation.
        let stimulus = &stimulus[stimulus.len() - arity * d..];
        let raw = tape.constant(vec![arity + 1, d], [stimulus, sensory].concat())?;
        let rows = linear(
            tape,
            "observed addresses",
            &Check::Full,
            raw,
            projection.address,
            None,
        )?;
        let pair = if arity == 2 {
            let l = gather_rows(tape, "observed left", &Check::Full, rows, &[0])?;
            let r = gather_rows(tape, "observed right", &Check::Full, rows, &[1])?;
            let v = projection.pair.apply(tape, l, r)?;
            tape.node_value(v).data().to_vec()
        } else {
            vec![]
        };
        let mut keys = tape.node_value(rows).data().to_vec();
        let mut effect = keys.split_off(arity * width);
        effect.extend_from_slice(motor);
        if keys
            .iter()
            .chain(&pair)
            .chain(&effect)
            .any(|v| !v.is_finite() || v.abs() > 1e60)
        {
            return Err(Error::NonFinite("native observation".into()));
        }
        let t = Trace {
            when: self.population.clock + 1,
            width,
            keys,
            pair,
            effect,
        };
        let mut next = self.population.clone();
        let forecasts = history
            .pulses
            .as_ref()
            .map(|p| p.forecasts(tape, &self.population))
            .unwrap_or_default();
        let trial = history.pulses.as_ref().and_then(|p| p.trial.as_ref());
        let result = next.receive(t, &forecasts, trial)?;
        self.population = next;
        self.revision = Arc::new(());
        Ok(result)
    }
}
