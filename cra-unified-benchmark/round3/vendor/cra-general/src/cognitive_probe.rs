//! A bounded, deterministic probe environment for testing candidate generation,
//! evidence gathering, and policy composition.
//!
//! The language-model-facing [`PublicObservation`] contains only the remaining
//! budget, legal operations, and measurements returned by probes the model
//! requested. Scenario family, exact curves, evaluation workloads, switching
//! costs, and the oracle are kept inside [`Episode`] and are available only to
//! [`Episode::evaluate_final`] after the episode terminates.

use std::collections::{BTreeMap, BTreeSet};

use serde::{Deserialize, Serialize};

use crate::error::{Error, Result};

const MAX_SCALE: u32 = 255;
const MAX_CANDIDATES: usize = 8;
const RESIDUAL_PENALTY: f64 = 60.0;
const FAILED_EPISODE_PENALTY: f64 = 1_000_000.0;

/// Data split metadata. It is never included in a public observation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Split {
    Train,
    Dev,
    HeldOut,
}

/// Hidden curve family used by the deterministic scenario generator.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ScenarioFamily {
    LinearCrossover,
    SaturatingCrossover,
    SequentialComplement,
    ConditionalSequence,
    HighHandoffCost,
    ReversedCrossover,
    AdversarialProbeTrap,
    HeldOutConditionalSequence,
    ControlledComplementary,
    ControlledNoComplement,
    ControlledHighRoutingCost,
    ControlledNoisyComplementary,
}

/// Neutral operation identifiers. Their names carry no information about
/// which operation is preferable at any workload size.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum OperationId {
    A,
    B,
    C,
}

/// Scale interval accepted by probes and scale-conditioned policies.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct ScaleDomain {
    pub min: u32,
    pub max: u32,
}

impl ScaleDomain {
    pub fn contains(self, scale: u32) -> bool {
        self.min <= scale && scale <= self.max
    }

    fn validate(self) -> Result<()> {
        if self.min == 0 || self.min > self.max || self.max > MAX_SCALE {
            return Err(Error::Config(format!(
                "scale domain must be within 1..={MAX_SCALE} and nonempty"
            )));
        }
        Ok(())
    }
}

/// Hard per-episode action and probe limits. Invalid and repeated actions
/// consume the action budget; every admitted probe request also consumes one
/// probe unit, even if it is a duplicate or names an invalid candidate.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct ProbeBudget {
    pub max_actions: u32,
    pub max_probes: u32,
    pub action_cost: f64,
    pub probe_cost: f64,
}

impl Default for ProbeBudget {
    fn default() -> Self {
        Self {
            max_actions: 16,
            max_probes: 4,
            action_cost: 0.01,
            probe_cost: 0.1,
        }
    }
}

impl ProbeBudget {
    fn validate(self) -> Result<()> {
        if self.max_actions == 0
            || !self.action_cost.is_finite()
            || self.action_cost < 0.0
            || !self.probe_cost.is_finite()
            || self.probe_cost < 0.0
        {
            return Err(Error::Config(
                "action budget must be positive and action/probe costs finite and nonnegative"
                    .to_owned(),
            ));
        }
        Ok(())
    }
}

/// Public objective contract. The residual-work penalty applies to the
/// remaining fraction of the initial workload; curve parameters and transition
/// effects are hidden.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct ObjectiveSpec {
    pub minimize_total_cost: bool,
    pub residual_work_penalty: f64,
    /// Public deployment horizon used to amortize actual CPU probe work into
    /// the same per-task units as confirmation work. Absent in legacy tasks.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cpu_work_horizon: Option<u32>,
}

/// Number of future task executions over which one-time CPU validation work
/// is amortized in the controlled conditional environment.
pub const CONDITIONAL_CPU_PRODUCTION_HORIZON: u32 = 64;

/// Public operation signature. It deliberately contains no curve parameters,
/// rankings, or size-specific recommendations.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct OperationSpec {
    pub id: OperationId,
    pub scale_domain: ScaleDomain,
    pub can_run_alone: bool,
    pub can_run_in_sequence: bool,
}

/// Legal actions and public workload/objective contract.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct LegalOperations {
    pub scale_domain: ScaleDomain,
    pub objective: ObjectiveSpec,
    pub operations: Vec<OperationSpec>,
    pub supported_policies: Vec<PolicyForm>,
    /// Whether this task contract admits repeated probes at the same condition
    /// as independent measurements. False for all legacy environments.
    #[serde(default, skip_serializing_if = "is_false")]
    pub allow_repeated_probes: bool,
    /// Public, equal-weight confirmation conditions. Legacy environments leave
    /// this empty and preserve their historical token stream.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub evaluation_scales: Vec<u32>,
}

fn is_false(value: &bool) -> bool {
    !*value
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PolicyForm {
    Single,
    ByScale,
    Sequence,
    ByScaleSequence,
}

/// Public accounting for hard limits and costs.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct BudgetView {
    pub max_actions: u32,
    pub actions_used: u32,
    pub actions_remaining: u32,
    pub max_probes: u32,
    pub probes_used: u32,
    pub probes_remaining: u32,
    pub action_cost: f64,
    pub probe_cost: f64,
    pub invalid_actions: u32,
    pub duplicate_actions: u32,
    pub accumulated_interaction_cost: f64,
}

/// Policy grammar used for proposals, acceptance, and finalization.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum CandidatePolicy {
    Single {
        operation: OperationId,
    },
    ByScale {
        threshold: u32,
        below: OperationId,
        at_or_above: OperationId,
    },
    /// Run `first` on a task, pass its private residual-work state to `second`,
    /// and charge the hidden handoff cost. This is same-task sequential
    /// composition, distinct from [`Self::ByScale`].
    Sequence {
        first: OperationId,
        second: OperationId,
    },
    /// One size range runs a single strategy and the other runs a two-stage
    /// sequence on the same task state.
    ByScaleSequence {
        threshold: u32,
        single: OperationId,
        first: OperationId,
        second: OperationId,
        sequence_below: bool,
    },
}

/// A model-proposed, executable strategy hypothesis. Parents record lineage;
/// they are not filtered by local probe performance.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Candidate {
    pub id: String,
    pub policy: CandidatePolicy,
    #[serde(default)]
    pub parents: Vec<String>,
}

/// Candidate lifecycle. Confirmation means only that the model explicitly
/// accepted a candidate after observing at least one probe receipt.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CandidateStatus {
    Unverified,
    ProbedNotConfirmed,
    ConfirmedOnObservedProbes,
    RolledBack,
}

/// The only measurement returned for a probe: one candidate at one scale.
/// No other operation, scale, or final-evaluation point is included.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ProbeFeedback {
    pub candidate_id: String,
    pub scale: u32,
    pub objective_cost: f64,
    /// Legacy simulator work or (for CPU tasks) the counted kernel objective
    /// plus reproducibly weighted preparation/correctness loop units.
    pub work_cost: f64,
    pub residual_work: f64,
    /// Wall time for the exact CPU kernel invocation, when this episode uses
    /// the controlled CPU environment. The model token codec intentionally
    /// omits this noisy diagnostic; trace/report consumers retain it.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cpu_wall_ns: Option<u64>,
    /// Workload construction + kernel + output-check wall time, excluding
    /// action parsing, accounting, and model inference.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cpu_task_wall_ns: Option<u64>,
    /// Route + algorithm kernel only; excludes input preparation and checking.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cpu_kernel_wall_ns: Option<u64>,
}

/// Exact model-facing information boundary: budget, legal operations, and
/// measurements from probes already executed.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PublicObservation {
    pub budget: BudgetView,
    pub legal_operations: LegalOperations,
    pub probe_feedback: Vec<ProbeFeedback>,
}

/// JSON-compatible actions. The compact-token runner can map these same
/// variants to its semantic vocabulary before calling [`Episode::step`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum Action {
    Propose { candidate: Candidate },
    Probe { candidate_id: String, scale: u32 },
    Accept { candidate_id: String },
    Reject { candidate_id: String },
    Finalize { candidate_id: String },
    Stop,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ActionEvent {
    CandidateProposed { candidate_id: String },
    ProbeObserved { candidate_id: String, scale: u32 },
    CandidateAccepted { candidate_id: String },
    CandidateRejected { candidate_id: String },
    Finalized { candidate_id: String },
    Stopped,
    HarnessAborted,
    Invalid { code: InvalidActionCode },
    Duplicate { code: DuplicateActionCode },
    BudgetExhausted,
    AlreadyTerminated,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum InvalidActionCode {
    Parse,
    CandidateId,
    UnknownCandidate,
    InvalidParent,
    InvalidPolicy,
    ProbeBudget,
    ProbeScale,
    ProbeUnverifiedPolicy,
    AcceptWithoutProbe,
    RolledBackCandidate,
    FinalizeUnconfirmed,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DuplicateActionCode {
    CandidateId,
    CandidatePolicy,
    Probe,
    Accept,
    Reject,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum EvaluationFailure {
    StoppedWithoutFinal,
    ActionBudgetExhausted,
    ContextExhausted,
}

/// Result of one action. Event details contain action acknowledgements or one
/// requested probe only; hidden scenario metadata is never returned.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct StepOutcome {
    pub event: ActionEvent,
    pub observation: PublicObservation,
    pub terminal: bool,
}

#[derive(Debug, Clone, Copy)]
enum CostCurve {
    Flat(f64),
    Linear {
        low: f64,
        high: f64,
    },
    Saturating {
        low: f64,
        high: f64,
        rate: f64,
    },
    Quadratic {
        low: f64,
        high: f64,
    },
    ProbeTrap {
        at: u32,
        at_cost: f64,
        elsewhere: f64,
    },
}

impl CostCurve {
    fn at(self, scale: u32, domain: ScaleDomain) -> f64 {
        let span = (domain.max - domain.min).max(1) as f64;
        let x = (scale.saturating_sub(domain.min)) as f64 / span;
        match self {
            Self::Flat(value) => value,
            Self::Linear { low, high } => low + (high - low) * x,
            Self::Saturating { low, high, rate } => {
                let numerator = 1.0 - (-f64::from(scale) / rate).exp();
                let denominator = 1.0 - (-f64::from(domain.max) / rate).exp();
                low + (high - low) * numerator / denominator.max(f64::MIN_POSITIVE)
            }
            Self::Quadratic { low, high } => low + (high - low) * x * x,
            Self::ProbeTrap {
                at,
                at_cost,
                elsewhere,
            } => {
                if scale == at {
                    at_cost
                } else {
                    elsewhere
                }
            }
        }
    }
}

#[derive(Debug, Clone, Copy)]
struct HiddenOperation {
    cost: CostCurve,
    progress: f64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum RouteSignature {
    Single(OperationId),
    Sequence(OperationId, OperationId),
}

#[derive(Debug, Clone)]
struct HiddenScenario {
    split: Split,
    family: ScenarioFamily,
    seed: u64,
    scale_domain: ScaleDomain,
    evaluation_scales: Vec<u32>,
    operations: BTreeMap<OperationId, HiddenOperation>,
    handoff_cost: f64,
    dispatch_switch_cost: f64,
    cpu: Option<CpuScenario>,
}

#[derive(Debug, Clone)]
struct CpuScenario {
    family: crate::conditional_env::ConditionalFamily,
    world: crate::conditional_env::ConditionalWorld,
    /// A logical profile-scan length used by the actual route kernel.
    route_profile_len: usize,
    allow_repeated_noisy_probes: bool,
}

impl HiddenScenario {
    fn generated(split: Split, seed: u64, index: usize) -> Self {
        let family = family_for_split(split, index);
        // Every split draws from the same public support. The scale range does
        // not identify the split; held-out size extrapolation is a separate,
        // explicit index/seed stratum for the experiment driver to select.
        const DOMAIN_MAXIMA: [u32; 5] = [32, 64, 96, 128, 255];
        let domain_index = (mix64(seed ^ index as u64) as usize) % DOMAIN_MAXIMA.len();
        let scale_domain = ScaleDomain {
            min: 1,
            max: DOMAIN_MAXIMA[domain_index],
        };
        let reverse = seed.wrapping_add(index as u64) % 2 == 1;
        Self::new(
            family,
            split,
            scale_domain,
            reverse,
            seed ^ (index as u64).rotate_left(17),
        )
    }

    fn new(
        family: ScenarioFamily,
        split: Split,
        scale_domain: ScaleDomain,
        reverse: bool,
        seed: u64,
    ) -> Self {
        let (a_cost, b_cost, c_cost, a_progress, b_progress, c_progress, handoff, switch) =
            match family {
                ScenarioFamily::ControlledComplementary
                | ScenarioFamily::ControlledNoComplement
                | ScenarioFamily::ControlledHighRoutingCost
                | ScenarioFamily::ControlledNoisyComplementary => (
                    CostCurve::Flat(8.0),
                    CostCurve::Flat(8.0),
                    CostCurve::Flat(16.0),
                    1.0,
                    1.0,
                    1.0,
                    0.0,
                    0.0,
                ),
                ScenarioFamily::LinearCrossover | ScenarioFamily::ReversedCrossover => {
                    let (a, b) = if reverse ^ (family == ScenarioFamily::ReversedCrossover) {
                        (
                            CostCurve::Linear {
                                low: 13.0,
                                high: 3.0,
                            },
                            CostCurve::Linear {
                                low: 3.0,
                                high: 13.0,
                            },
                        )
                    } else {
                        (
                            CostCurve::Linear {
                                low: 3.0,
                                high: 13.0,
                            },
                            CostCurve::Linear {
                                low: 13.0,
                                high: 3.0,
                            },
                        )
                    };
                    (a, b, CostCurve::Flat(9.0), 1.0, 1.0, 1.0, 0.5, 0.0)
                }
                ScenarioFamily::SaturatingCrossover => {
                    let (a, b) = if reverse {
                        (
                            CostCurve::Linear {
                                low: 13.0,
                                high: 3.0,
                            },
                            CostCurve::Saturating {
                                low: 3.0,
                                high: 13.0,
                                rate: 18.0,
                            },
                        )
                    } else {
                        (
                            CostCurve::Saturating {
                                low: 3.0,
                                high: 13.0,
                                rate: 18.0,
                            },
                            CostCurve::Linear {
                                low: 13.0,
                                high: 3.0,
                            },
                        )
                    };
                    (a, b, CostCurve::Flat(8.5), 1.0, 1.0, 1.0, 0.5, 0.0)
                }
                ScenarioFamily::SequentialComplement => (
                    CostCurve::Flat(8.0),
                    CostCurve::Flat(14.0),
                    CostCurve::Flat(24.0),
                    0.7,
                    0.5,
                    1.0,
                    0.1,
                    0.0,
                ),
                ScenarioFamily::ConditionalSequence => (
                    CostCurve::Flat(10.0),
                    CostCurve::Flat(10.0),
                    CostCurve::Linear {
                        low: 5.0,
                        high: 32.0,
                    },
                    0.6,
                    0.7,
                    1.0,
                    0.1,
                    0.0,
                ),
                ScenarioFamily::HighHandoffCost => {
                    let (a, b) = if reverse {
                        (
                            CostCurve::Linear {
                                low: 13.0,
                                high: 3.0,
                            },
                            CostCurve::Linear {
                                low: 3.0,
                                high: 13.0,
                            },
                        )
                    } else {
                        (
                            CostCurve::Linear {
                                low: 3.0,
                                high: 13.0,
                            },
                            CostCurve::Linear {
                                low: 13.0,
                                high: 3.0,
                            },
                        )
                    };
                    (a, b, CostCurve::Flat(8.5), 1.0, 1.0, 1.0, 70.0, 70.0)
                }
                ScenarioFamily::AdversarialProbeTrap => (
                    CostCurve::ProbeTrap {
                        at: scale_domain.min,
                        at_cost: 2.0,
                        elsewhere: 15.0,
                    },
                    CostCurve::Flat(9.0),
                    CostCurve::Flat(9.5),
                    1.0,
                    1.0,
                    1.0,
                    0.5,
                    0.0,
                ),
                ScenarioFamily::HeldOutConditionalSequence => {
                    let (a, b, a_progress, b_progress) = if reverse {
                        (CostCurve::Flat(13.0), CostCurve::Flat(9.0), 0.5, 0.7)
                    } else {
                        (CostCurve::Flat(9.0), CostCurve::Flat(13.0), 0.7, 0.5)
                    };
                    (
                        a,
                        b,
                        CostCurve::Quadratic {
                            low: 7.0,
                            high: 33.0,
                        },
                        a_progress,
                        b_progress,
                        1.0,
                        0.3,
                        0.0,
                    )
                }
            };
        let operations = BTreeMap::from([
            (
                OperationId::A,
                HiddenOperation {
                    cost: a_cost,
                    progress: a_progress,
                },
            ),
            (
                OperationId::B,
                HiddenOperation {
                    cost: b_cost,
                    progress: b_progress,
                },
            ),
            (
                OperationId::C,
                HiddenOperation {
                    cost: c_cost,
                    progress: c_progress,
                },
            ),
        ]);
        let mut evaluation_scales: Vec<u32> = match split {
            Split::Train => vec![1, 2, 4, 8, 16, 24, 32],
            Split::Dev => vec![1, 4, 8, 16, 32, 48, 64, 96],
            Split::HeldOut => vec![1, 2, 4, 8, 16, 32, 64, 128, 255],
        }
        .into_iter()
        .filter(|scale| scale_domain.contains(*scale))
        .collect();
        evaluation_scales.push(scale_domain.max);
        evaluation_scales.sort_unstable();
        evaluation_scales.dedup();
        Self {
            split,
            family,
            seed,
            scale_domain,
            evaluation_scales,
            operations,
            handoff_cost: handoff,
            dispatch_switch_cost: switch,
            cpu: None,
        }
    }

    fn operation(&self, id: OperationId) -> HiddenOperation {
        self.operations[&id]
    }

    fn full_cost(&self, id: OperationId, scale: u32) -> f64 {
        // Seeded parameter variation keeps each episode distinct while
        // preserving its latent curve family and crossover direction.
        let code = operation_code(id);
        let multiplier = 0.98 + unit_interval(mix64(self.seed ^ code)) * 0.04;
        let offset = (unit_interval(mix64(self.seed ^ code ^ 0x0a71_5e29)) - 0.5) * 0.15;
        (self.operation(id).cost.at(scale, self.scale_domain) * multiplier + offset).max(0.1)
    }

    fn run_sequence(&self, operations: &[OperationId], scale: u32) -> ProbeMeasurement {
        let initial = f64::from(scale);
        let mut remaining = initial;
        let mut work_cost = 0.0;
        let mut handoff_cost = 0.0;
        for (index, id) in operations.iter().enumerate() {
            let operation = self.operation(*id);
            work_cost += self.full_cost(*id, scale) * (remaining / initial);
            remaining *= 1.0 - operation.progress;
            if index > 0 && operations[index - 1] != *id {
                work_cost += self.handoff_cost;
                handoff_cost += self.handoff_cost;
            }
        }
        ProbeMeasurement {
            work_cost,
            residual_work: remaining,
            objective_cost: work_cost + RESIDUAL_PENALTY * (remaining / initial),
            handoff_cost,
            cpu_work_operations: None,
            cpu_probe_work_units: None,
            cpu_wall_ns: None,
            cpu_kernel_wall_ns: None,
        }
    }

    fn run_policy_at(&self, policy: &CandidatePolicy, scale: u32) -> ProbeMeasurement {
        if self.cpu.is_some() {
            return self.run_cpu_policy_at(policy, scale, 0);
        }
        match policy {
            CandidatePolicy::Single { operation } => self.run_sequence(&[*operation], scale),
            CandidatePolicy::ByScale {
                threshold,
                below,
                at_or_above,
            } => {
                let id = if scale < *threshold {
                    *below
                } else {
                    *at_or_above
                };
                self.run_sequence(&[id], scale)
            }
            CandidatePolicy::Sequence { first, second } => {
                self.run_sequence(&[*first, *second], scale)
            }
            CandidatePolicy::ByScaleSequence {
                threshold,
                single,
                first,
                second,
                sequence_below,
            } => {
                let sequence_branch = (scale < *threshold) == *sequence_below;
                if sequence_branch {
                    self.run_sequence(&[*first, *second], scale)
                } else {
                    self.run_sequence(&[*single], scale)
                }
            }
        }
    }

    fn route_signature(policy: &CandidatePolicy, scale: u32) -> Option<RouteSignature> {
        match policy {
            CandidatePolicy::Single { operation } => Some(RouteSignature::Single(*operation)),
            CandidatePolicy::ByScale {
                threshold,
                below,
                at_or_above,
            } => Some(RouteSignature::Single(if scale < *threshold {
                *below
            } else {
                *at_or_above
            })),
            CandidatePolicy::Sequence { .. } => None,
            CandidatePolicy::ByScaleSequence {
                threshold,
                single,
                first,
                second,
                sequence_below,
            } => {
                let sequence_branch = (scale < *threshold) == *sequence_below;
                Some(if sequence_branch {
                    RouteSignature::Sequence(*first, *second)
                } else {
                    RouteSignature::Single(*single)
                })
            }
        }
    }

    fn evaluate_policy(&self, policy: &CandidatePolicy) -> PolicyEvaluation {
        let mut total = 0.0;
        let mut rows = Vec::with_capacity(self.evaluation_scales.len());
        let mut previous_route = None;
        let mut switch_cost = 0.0;
        let mut handoff_cost = 0.0;
        let mut cpu_work_operations = self.cpu.as_ref().map(|_| 0_u64);
        let mut cpu_wall_ns = self.cpu.as_ref().map(|_| 0_u64);
        let mut cpu_kernel_wall_ns = self.cpu.as_ref().map(|_| 0_u64);
        for (sample_index, &scale) in self.evaluation_scales.iter().enumerate() {
            // Final samples use a separate hidden sample stream from probes.
            let mut measurement =
                self.sampled_policy_at(policy, scale, 0xe1a1_0000_u64 ^ sample_index as u64);
            if let Some(route) = Self::route_signature(policy, scale) {
                if previous_route.is_some_and(|previous| previous != route) {
                    measurement.objective_cost += self.dispatch_switch_cost;
                    switch_cost += self.dispatch_switch_cost;
                }
                previous_route = Some(route);
            }
            total += measurement.objective_cost;
            handoff_cost += measurement.handoff_cost;
            if let (Some(total), Some(value)) = (
                cpu_work_operations.as_mut(),
                measurement.cpu_work_operations,
            ) {
                *total = total.saturating_add(value);
            }
            if let (Some(total), Some(value)) = (cpu_wall_ns.as_mut(), measurement.cpu_wall_ns) {
                *total = total.saturating_add(value);
            }
            if let (Some(total), Some(value)) =
                (cpu_kernel_wall_ns.as_mut(), measurement.cpu_kernel_wall_ns)
            {
                *total = total.saturating_add(value);
            }
            rows.push((scale, measurement));
        }
        let count = self.evaluation_scales.len().max(1) as f64;
        PolicyEvaluation {
            mean_objective: total / count,
            switch_cost: switch_cost / count,
            handoff_cost: handoff_cost / count,
            cpu_work_operations,
            cpu_wall_ns,
            cpu_kernel_wall_ns,
            rows,
        }
    }

    fn probe_measurement(
        &self,
        policy: &CandidatePolicy,
        scale: u32,
        replicate: u32,
    ) -> ProbeMeasurement {
        let phase = if self
            .cpu
            .as_ref()
            .is_some_and(|cpu| cpu.allow_repeated_noisy_probes)
        {
            0x9b0b_0000_u64 ^ u64::from(replicate)
        } else {
            0x9b0b_0000_u64
        };
        self.sampled_policy_at(policy, scale, phase)
    }

    fn sampled_policy_at(
        &self,
        policy: &CandidatePolicy,
        scale: u32,
        phase: u64,
    ) -> ProbeMeasurement {
        if self.cpu.is_some() {
            return self.run_cpu_policy_at(policy, scale, phase);
        }
        let raw = self.run_policy_at(policy, scale);
        // A common workload/phase noise draw keeps policy comparisons on the
        // same final samples. It is independent of policy identity, so an
        // exhaustive oracle cannot win by searching for favorable noise.
        let sample_seed = mix64(self.seed ^ phase ^ u64::from(scale));
        let work_noise = (unit_interval(mix64(sample_seed ^ 0x31)) - 0.5) * 0.2;
        let work_cost = (raw.work_cost + work_noise).max(0.0);
        ProbeMeasurement {
            work_cost,
            residual_work: raw.residual_work,
            objective_cost: raw.objective_cost + work_noise,
            handoff_cost: raw.handoff_cost,
            cpu_work_operations: raw.cpu_work_operations,
            cpu_probe_work_units: raw.cpu_probe_work_units,
            cpu_wall_ns: raw.cpu_wall_ns,
            cpu_kernel_wall_ns: raw.cpu_kernel_wall_ns,
        }
    }

    fn run_cpu_policy_at(
        &self,
        policy: &CandidatePolicy,
        scale: u32,
        phase: u64,
    ) -> ProbeMeasurement {
        let cpu = self.cpu.as_ref().expect("CPU scenario checked by caller");
        let task_started = std::time::Instant::now();
        let routed = matches!(policy, CandidatePolicy::ByScale { .. });
        if !matches!(
            policy,
            CandidatePolicy::Single { .. } | CandidatePolicy::ByScale { .. }
        ) {
            return ProbeMeasurement {
                objective_cost: FAILED_EPISODE_PENALTY,
                work_cost: FAILED_EPISODE_PENALTY,
                residual_work: 0.0,
                handoff_cost: 0.0,
                cpu_work_operations: None,
                cpu_probe_work_units: None,
                cpu_wall_ns: None,
                cpu_kernel_wall_ns: None,
            };
        }

        let workload_seed = mix64(self.seed ^ phase ^ u64::from(scale));
        let workload = CpuWorkload::generated(
            workload_seed,
            scale as usize,
            cpu.family == crate::conditional_env::ConditionalFamily::NoComplement,
            if routed { cpu.route_profile_len } else { 0 },
        );
        let kernel_started = std::time::Instant::now();
        let operations = match policy {
            CandidatePolicy::Single { operation } => vec![*operation],
            CandidatePolicy::ByScale {
                threshold,
                below,
                at_or_above,
            } => vec![if scale < *threshold {
                *below
            } else {
                *at_or_above
            }],
            CandidatePolicy::Sequence { .. } | CandidatePolicy::ByScaleSequence { .. } => {
                unreachable!("unsupported policies return above")
            }
        };
        let mut work_operations = 0_u64;
        if routed {
            // The route requires inspecting the task profile. This is an
            // executed CPU loop, and the same loop runs in probe and final
            // evaluation; high-routing worlds use a larger hidden profile.
            work_operations = work_operations.saturating_add(1); // condition comparison
            work_operations = work_operations.saturating_add(scan_profile(&workload.route_profile));
        }
        let mut expected_output: Option<Vec<bool>> = None;
        for operation in operations {
            let kernel = cpu_kernel(cpu.family, cpu.world, operation);
            let (actual, kernel_operations) = execute_cpu_kernel(kernel, &workload);
            expected_output = Some(actual);
            work_operations = work_operations.saturating_add(kernel_operations);
        }
        let kernel_wall_ns = kernel_started
            .elapsed()
            .as_nanos()
            .min(u128::from(u64::MAX)) as u64;
        assert_eq!(
            expected_output.as_deref().unwrap_or_default(),
            workload.expected,
            "controlled CPU kernel returned an incorrect membership result"
        );
        std::hint::black_box(&expected_output);

        let total_work_units = workload
            .preparation_work_units
            .saturating_add(work_operations)
            .saturating_add(scale as u64); // output equality checks
        let task_wall_ns = task_started.elapsed().as_nanos().min(u128::from(u64::MAX)) as u64;
        let work_cost = total_work_units as f64;
        ProbeMeasurement {
            objective_cost: work_operations as f64,
            work_cost,
            residual_work: 0.0,
            handoff_cost: 0.0,
            cpu_work_operations: Some(work_operations),
            cpu_probe_work_units: Some(total_work_units),
            cpu_wall_ns: Some(task_wall_ns),
            cpu_kernel_wall_ns: Some(kernel_wall_ns),
        }
    }

    fn best_fixed(&self) -> (OperationId, f64) {
        [OperationId::A, OperationId::B, OperationId::C]
            .into_iter()
            .map(|operation| {
                let score = self
                    .evaluate_policy(&CandidatePolicy::Single { operation })
                    .mean_objective;
                (operation, score)
            })
            .min_by(|left, right| left.1.total_cmp(&right.1))
            .expect("three fixed operations")
    }

    fn oracle_objective(&self) -> f64 {
        if let Some(cpu) = &self.cpu {
            // Offline, linear-time dynamic baseline over the fixed confirmation
            // workload. It does not run inside the policy or training reward.
            let phases: Vec<u64> = (0..self.evaluation_scales.len())
                .map(|index| 0xe1a1_0000_u64 ^ index as u64)
                .collect();
            let costs = |operation| {
                self.evaluation_scales
                    .iter()
                    .zip(phases.iter())
                    .map(|(&scale, &phase)| {
                        self.sampled_policy_at(&CandidatePolicy::Single { operation }, scale, phase)
                            .objective_cost
                    })
                    .collect::<Vec<_>>()
            };
            let a = costs(OperationId::A);
            let b = costs(OperationId::B);
            let c = costs(OperationId::C);
            let count = self.evaluation_scales.len().max(1) as f64;
            let mut best = a
                .iter()
                .sum::<f64>()
                .min(b.iter().sum())
                .min(c.iter().sum())
                / count;
            let route_per_workload = (cpu.route_profile_len as f64) + 1.0;
            for split in 0..self.evaluation_scales.len() {
                let routed_ab = a[..split].iter().sum::<f64>()
                    + b[split..].iter().sum::<f64>()
                    + route_per_workload * count;
                let routed_ba = b[..split].iter().sum::<f64>()
                    + a[split..].iter().sum::<f64>()
                    + route_per_workload * count;
                best = best.min(routed_ab / count).min(routed_ba / count);
            }
            return best;
        }
        let operations = [OperationId::A, OperationId::B, OperationId::C];
        let mut best = f64::INFINITY;
        for operation in operations {
            best = best.min(
                self.evaluate_policy(&CandidatePolicy::Single { operation })
                    .mean_objective,
            );
        }
        for first in operations {
            for second in operations {
                best = best.min(
                    self.evaluate_policy(&CandidatePolicy::Sequence { first, second })
                        .mean_objective,
                );
            }
        }
        for threshold in self.scale_domain.min..self.scale_domain.max {
            for below in operations {
                for at_or_above in operations {
                    best = best.min(
                        self.evaluate_policy(&CandidatePolicy::ByScale {
                            threshold,
                            below,
                            at_or_above,
                        })
                        .mean_objective,
                    );
                }
            }
            for single in operations {
                for first in operations {
                    for second in operations {
                        for sequence_below in [false, true] {
                            best = best.min(
                                self.evaluate_policy(&CandidatePolicy::ByScaleSequence {
                                    threshold,
                                    single,
                                    first,
                                    second,
                                    sequence_below,
                                })
                                .mean_objective,
                            );
                        }
                    }
                }
            }
        }
        best
    }
}

fn family_for_split(split: Split, index: usize) -> ScenarioFamily {
    match split {
        Split::Train => match index % 3 {
            0 => ScenarioFamily::LinearCrossover,
            1 => ScenarioFamily::SequentialComplement,
            _ => ScenarioFamily::ConditionalSequence,
        },
        Split::Dev => {
            if index % 2 == 1 {
                ScenarioFamily::HighHandoffCost
            } else {
                ScenarioFamily::SaturatingCrossover
            }
        }
        Split::HeldOut => match index % 3 {
            0 => ScenarioFamily::ReversedCrossover,
            1 => ScenarioFamily::AdversarialProbeTrap,
            _ => ScenarioFamily::HeldOutConditionalSequence,
        },
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
struct ProbeMeasurement {
    objective_cost: f64,
    work_cost: f64,
    residual_work: f64,
    handoff_cost: f64,
    cpu_work_operations: Option<u64>,
    cpu_probe_work_units: Option<u64>,
    cpu_wall_ns: Option<u64>,
    cpu_kernel_wall_ns: Option<u64>,
}

#[derive(Debug, Clone)]
struct PolicyEvaluation {
    mean_objective: f64,
    switch_cost: f64,
    handoff_cost: f64,
    cpu_work_operations: Option<u64>,
    cpu_wall_ns: Option<u64>,
    cpu_kernel_wall_ns: Option<u64>,
    rows: Vec<(u32, ProbeMeasurement)>,
}

#[derive(Debug, Clone)]
struct CandidateRecord {
    candidate: Candidate,
    status: CandidateStatus,
    successful_probes: u32,
    probe_points: BTreeSet<u32>,
}

/// Private environment state. There is intentionally no public accessor for
/// the hidden scenario; evaluation is only available after termination.
pub struct Episode {
    hidden: HiddenScenario,
    budget: ProbeBudget,
    observation: PublicObservation,
    candidates: BTreeMap<String, CandidateRecord>,
    probe_keys: BTreeSet<(String, u32)>,
    probe_replicates: BTreeMap<(String, u32), u32>,
    finalized: Option<String>,
    terminal: bool,
    termination_failure: Option<EvaluationFailure>,
    actions_used: u32,
    probes_used: u32,
    invalid_actions: u32,
    duplicate_actions: u32,
    interaction_cost: f64,
    cpu_probe_work_units: u64,
    cpu_probe_kernel_work_operations: u64,
    cpu_probe_wall_ns: u64,
    cpu_probe_task_wall_ns: u64,
    cpu_probe_kernel_wall_ns: u64,
}

/// Per-evaluation workload score. This exists only in the offline result.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct WorkloadScore {
    pub scale: u32,
    pub policy_objective: f64,
    pub best_fixed_at_scale: f64,
    pub regression_vs_best_fixed: f64,
    /// Actual counted CPU operations and measured wall time for each side of
    /// this workload point. Both are absent for the legacy analytic simulator.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub policy_cpu_work_operations: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub policy_cpu_wall_ns: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub policy_cpu_kernel_wall_ns: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub best_fixed_cpu_work_operations: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub best_fixed_cpu_wall_ns: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub best_fixed_cpu_kernel_wall_ns: Option<u64>,
}

/// Offline score for one proposed candidate, including candidates that were
/// rejected. These assessments are never returned by `observe` or `step`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CandidateAssessment {
    pub candidate_id: String,
    pub status: CandidateStatus,
    pub policy_objective: f64,
    pub improvement_over_best_fixed: f64,
}

/// Independent final report, constructed only after finalization/termination.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Evaluation {
    pub split: Split,
    pub family: ScenarioFamily,
    pub selected_candidate_id: String,
    pub failure: Option<EvaluationFailure>,
    pub policy_objective: f64,
    pub best_fixed_objective: f64,
    /// Positive values mean the selected policy beats the best fixed policy.
    pub improvement_over_best_fixed: f64,
    pub oracle_objective: f64,
    pub oracle_regret: f64,
    /// Mean per-task cost for a same-task sequential handoff.
    pub handoff_cost_paid: f64,
    /// Mean per-task dispatch cost across the evaluated workload stream.
    pub switch_cost_paid: f64,
    pub interaction_cost: f64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cpu_probe_work_units: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cpu_probe_kernel_work_operations: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cpu_probe_wall_ns: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cpu_probe_task_wall_ns: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cpu_probe_kernel_wall_ns: Option<u64>,
    pub end_to_end_objective: f64,
    pub net_improvement_over_best_fixed: f64,
    pub actions_used: u32,
    pub probes_used: u32,
    pub successful_probes: u32,
    pub invalid_actions: u32,
    pub duplicate_actions: u32,
    pub false_accepts: u32,
    pub false_rejections: u32,
    pub workloads: Vec<WorkloadScore>,
    pub candidates: Vec<CandidateAssessment>,
}

/// Outcome for the policy actually selected in a completed episode.
///
/// Unlike [`Evaluation`], this does not compare or enumerate other policies.
/// Its cost covers the simulator workload and interaction charges only; model
/// computation and energy must be accounted for separately.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SelectedOutcome {
    pub failure: Option<EvaluationFailure>,
    pub policy_objective: f64,
    pub interaction_cost: f64,
    pub objective_with_interaction_cost: f64,
    /// Aggregate counters from the same CPU kernels used for probes and
    /// independent evaluation. Wall time is diagnostic and hardware noisy.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cpu_work_operations: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cpu_wall_ns: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cpu_kernel_wall_ns: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cpu_probe_work_units: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cpu_probe_kernel_work_operations: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cpu_probe_wall_ns: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cpu_probe_task_wall_ns: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cpu_probe_kernel_wall_ns: Option<u64>,
}

/// Offline comparison of the actually finalized candidate with the best
/// publicly supported single operation. This evaluates at most the three
/// named single-operation baselines and the one selected candidate. It never
/// searches the candidate DSL, and must not be used by training rewards,
/// action masking, or model-facing prompts.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct OfflineCandidateBenefit {
    /// Failed runs have no selected-policy or baseline objective values.
    pub failure: Option<EvaluationFailure>,
    pub selected_candidate_id: Option<String>,
    pub selected_policy: Option<CandidatePolicy>,
    pub selected_is_composite: Option<bool>,
    /// Mean hidden-evaluation objective before interaction charges.
    pub selected_policy_objective: Option<f64>,
    pub interaction_cost: f64,
    /// Selected objective plus the real action and probe costs incurred.
    pub selected_total_objective: Option<f64>,
    pub supported_single_operations: Vec<OperationId>,
    pub best_single_operation: Option<OperationId>,
    pub best_single_objective: Option<f64>,
    /// Positive means the selected policy improves on the best fixed single
    /// operation, before interaction costs.
    pub improvement_over_best_single: Option<f64>,
    /// Positive means the selected policy still improves after its interaction
    /// costs; the single-operation reference has no interaction charge.
    pub net_improvement_over_best_single: Option<f64>,
    /// Per-condition evaluation of only the selected strategy and fixed-single
    /// reference. Empty on failure; never enumerates candidate policies.
    #[serde(default)]
    pub workloads: Vec<WorkloadScore>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cpu_probe_work_units: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cpu_probe_kernel_work_operations: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cpu_probe_wall_ns: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cpu_probe_task_wall_ns: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cpu_probe_kernel_wall_ns: Option<u64>,
}

/// Build a deterministic episode. Scenario families are partitioned by split;
/// public scale maxima are drawn from the same overlapping support for every
/// split and do not identify the split. Seeds vary curve parameters and may
/// reverse a crossover or the effective order of a held-out sequence.
pub fn make_episode(split: Split, seed: u64, index: usize, budget: ProbeBudget) -> Result<Episode> {
    budget.validate()?;
    let hidden = HiddenScenario::generated(split, seed, index);
    hidden.scale_domain.validate()?;
    let legal_operations = LegalOperations {
        scale_domain: hidden.scale_domain,
        objective: ObjectiveSpec {
            minimize_total_cost: true,
            residual_work_penalty: RESIDUAL_PENALTY,
            cpu_work_horizon: None,
        },
        operations: [OperationId::A, OperationId::B, OperationId::C]
            .into_iter()
            .map(|id| OperationSpec {
                id,
                scale_domain: hidden.scale_domain,
                can_run_alone: true,
                can_run_in_sequence: true,
            })
            .collect(),
        supported_policies: vec![
            PolicyForm::Single,
            PolicyForm::ByScale,
            PolicyForm::Sequence,
            PolicyForm::ByScaleSequence,
        ],
        allow_repeated_probes: false,
        evaluation_scales: Vec::new(),
    };
    let view = BudgetView {
        max_actions: budget.max_actions,
        actions_used: 0,
        actions_remaining: budget.max_actions,
        max_probes: budget.max_probes,
        probes_used: 0,
        probes_remaining: budget.max_probes,
        action_cost: budget.action_cost,
        probe_cost: budget.probe_cost,
        invalid_actions: 0,
        duplicate_actions: 0,
        accumulated_interaction_cost: 0.0,
    };
    Ok(Episode {
        hidden,
        budget,
        observation: PublicObservation {
            budget: view,
            legal_operations,
            probe_feedback: Vec::new(),
        },
        candidates: BTreeMap::new(),
        probe_keys: BTreeSet::new(),
        probe_replicates: BTreeMap::new(),
        finalized: None,
        terminal: false,
        termination_failure: None,
        actions_used: 0,
        probes_used: 0,
        invalid_actions: 0,
        duplicate_actions: 0,
        interaction_cost: 0.0,
        cpu_probe_work_units: 0,
        cpu_probe_kernel_work_operations: 0,
        cpu_probe_wall_ns: 0,
        cpu_probe_task_wall_ns: 0,
        cpu_probe_kernel_wall_ns: 0,
    })
}

/// Build an episode with an explicitly assigned public scale range. The
/// experiment driver can use this to hold out size bands independently from
/// family; the range is still the only size information visible to the model.
pub fn make_episode_with_scale_domain(
    split: Split,
    seed: u64,
    index: usize,
    budget: ProbeBudget,
    scale_domain: ScaleDomain,
) -> Result<Episode> {
    scale_domain.validate()?;
    let mut episode = make_episode(split, seed, index, budget)?;
    let family = family_for_split(split, index);
    let reverse = seed.wrapping_add(index as u64) % 2 == 1;
    episode.hidden = HiddenScenario::new(
        family,
        split,
        scale_domain,
        reverse,
        seed ^ (index as u64).rotate_left(17),
    );
    episode.observation.legal_operations.scale_domain = scale_domain;
    for operation in &mut episode.observation.legal_operations.operations {
        operation.scale_domain = scale_domain;
    }
    Ok(episode)
}

/// Harness factory for the controlled, CPU-executed conditional task. It is
/// crate-visible so the public wrapper can keep hidden-world construction out
/// of the model-facing API.
pub(crate) fn make_conditional_cpu_episode(
    split: Split,
    seed: u64,
    pair_index: usize,
    budget: ProbeBudget,
    family: crate::conditional_env::ConditionalFamily,
    world: crate::conditional_env::ConditionalWorld,
    scale_domain: ScaleDomain,
) -> Result<Episode> {
    let mut episode =
        make_episode_with_scale_domain(split, seed, pair_index, budget, scale_domain)?;
    let scenario_family = match family {
        crate::conditional_env::ConditionalFamily::Complementary => {
            ScenarioFamily::ControlledComplementary
        }
        crate::conditional_env::ConditionalFamily::NoComplement => {
            ScenarioFamily::ControlledNoComplement
        }
        crate::conditional_env::ConditionalFamily::HighRoutingCost => {
            ScenarioFamily::ControlledHighRoutingCost
        }
        crate::conditional_env::ConditionalFamily::NoisyComplementary => {
            ScenarioFamily::ControlledNoisyComplementary
        }
    };
    let reverse = world == crate::conditional_env::ConditionalWorld::Reversed;
    let hidden_seed = seed ^ (pair_index as u64).rotate_left(17);
    let mut hidden =
        HiddenScenario::new(scenario_family, split, scale_domain, reverse, hidden_seed);
    hidden.evaluation_scales = [1, 2, 4, 8, 16, 32, 64, 128, 255]
        .into_iter()
        .filter(|scale| scale_domain.contains(*scale))
        .chain([scale_domain.min, scale_domain.max])
        .collect();
    hidden.evaluation_scales.sort_unstable();
    hidden.evaluation_scales.dedup();
    hidden.dispatch_switch_cost = 0.0;
    hidden.cpu = Some(CpuScenario {
        family,
        world,
        route_profile_len: if family == crate::conditional_env::ConditionalFamily::HighRoutingCost {
            16_384
        } else {
            4
        },
        allow_repeated_noisy_probes: family
            == crate::conditional_env::ConditionalFamily::NoisyComplementary,
    });
    episode.hidden = hidden;

    let legal = &mut episode.observation.legal_operations;
    legal.objective.cpu_work_horizon = Some(CONDITIONAL_CPU_PRODUCTION_HORIZON);
    legal.allow_repeated_probes = true;
    legal.evaluation_scales = episode.hidden.evaluation_scales.clone();
    // This task studies conditional division only. These operations compute
    // final membership answers and do not expose a composable intermediate
    // state, so sequential chaining is a safety negative control throughout.
    legal.supported_policies = vec![PolicyForm::Single, PolicyForm::ByScale];
    for operation in &mut legal.operations {
        operation.can_run_in_sequence = false;
    }
    Ok(episode)
}

impl Episode {
    /// Current model-facing observation. Hidden curve fields never appear here.
    pub fn observe(&self) -> &PublicObservation {
        &self.observation
    }

    pub fn is_terminal(&self) -> bool {
        self.terminal
    }

    /// Score only the chosen policy after termination, without enumerating an
    /// oracle or evaluating alternatives. The result is intended for an
    /// out-of-band training reward; it must not be inserted into the action
    /// transcript before the episode has ended.
    pub fn selected_outcome(&self) -> Result<SelectedOutcome> {
        if !self.terminal {
            return Err(Error::Value(
                "selected outcome requires a terminated episode".to_owned(),
            ));
        }
        let policy_evaluation = self.finalized.as_deref().map(|id| {
            self.hidden
                .evaluate_policy(&self.candidates[id].candidate.policy)
        });
        let policy_objective = policy_evaluation
            .as_ref()
            .map_or(FAILED_EPISODE_PENALTY, |evaluation| {
                evaluation.mean_objective
            });
        Ok(SelectedOutcome {
            failure: self.termination_failure,
            policy_objective,
            interaction_cost: self.interaction_cost,
            objective_with_interaction_cost: policy_objective + self.interaction_cost,
            cpu_work_operations: policy_evaluation
                .as_ref()
                .and_then(|evaluation| evaluation.cpu_work_operations),
            cpu_wall_ns: policy_evaluation
                .as_ref()
                .and_then(|evaluation| evaluation.cpu_wall_ns),
            cpu_kernel_wall_ns: policy_evaluation
                .as_ref()
                .and_then(|evaluation| evaluation.cpu_kernel_wall_ns),
            cpu_probe_work_units: self.hidden.cpu.as_ref().map(|_| self.cpu_probe_work_units),
            cpu_probe_kernel_work_operations: self
                .hidden
                .cpu
                .as_ref()
                .map(|_| self.cpu_probe_kernel_work_operations),
            cpu_probe_wall_ns: self.hidden.cpu.as_ref().map(|_| self.cpu_probe_wall_ns),
            cpu_probe_task_wall_ns: self
                .hidden
                .cpu
                .as_ref()
                .map(|_| self.cpu_probe_task_wall_ns),
            cpu_probe_kernel_wall_ns: self
                .hidden
                .cpu
                .as_ref()
                .map(|_| self.cpu_probe_kernel_wall_ns),
        })
    }

    /// Compare the actual final choice with a constant, low-cost reference set
    /// containing only the publicly supported single operations. This is an
    /// explicitly offline metric: it requires a terminated episode, returns
    /// no scores on failure, and must never be called inside rollout, training,
    /// sampling, or action-mask code.
    pub fn selected_candidate_benefit_offline(&self) -> Result<OfflineCandidateBenefit> {
        if !self.terminal {
            return Err(Error::Value(
                "offline candidate benefit requires a terminated episode".to_owned(),
            ));
        }

        let supported_single_operations: Vec<_> = self
            .observation
            .legal_operations
            .operations
            .iter()
            .filter(|operation| operation.can_run_alone)
            .map(|operation| operation.id)
            .collect();
        if let Some(failure) = self.termination_failure {
            return Ok(OfflineCandidateBenefit {
                failure: Some(failure),
                selected_candidate_id: None,
                selected_policy: None,
                selected_is_composite: None,
                selected_policy_objective: None,
                interaction_cost: self.interaction_cost,
                selected_total_objective: None,
                supported_single_operations,
                best_single_operation: None,
                best_single_objective: None,
                improvement_over_best_single: None,
                net_improvement_over_best_single: None,
                workloads: Vec::new(),
                cpu_probe_work_units: self.hidden.cpu.as_ref().map(|_| self.cpu_probe_work_units),
                cpu_probe_kernel_work_operations: self
                    .hidden
                    .cpu
                    .as_ref()
                    .map(|_| self.cpu_probe_kernel_work_operations),
                cpu_probe_wall_ns: self.hidden.cpu.as_ref().map(|_| self.cpu_probe_wall_ns),
                cpu_probe_task_wall_ns: self
                    .hidden
                    .cpu
                    .as_ref()
                    .map(|_| self.cpu_probe_task_wall_ns),
                cpu_probe_kernel_wall_ns: self
                    .hidden
                    .cpu
                    .as_ref()
                    .map(|_| self.cpu_probe_kernel_wall_ns),
            });
        }

        let selected_id = self.finalized.as_deref().ok_or_else(|| {
            Error::Value("terminated episode has neither a final choice nor a failure".to_owned())
        })?;
        let selected_policy = self.candidates[selected_id].candidate.policy.clone();
        let selected_evaluation = self.hidden.evaluate_policy(&selected_policy);
        let selected_policy_objective = selected_evaluation.mean_objective;

        let best_single = supported_single_operations
            .iter()
            .copied()
            .map(|operation| {
                let policy = CandidatePolicy::Single { operation };
                (operation, self.hidden.evaluate_policy(&policy))
            })
            .min_by(|left, right| left.1.mean_objective.total_cmp(&right.1.mean_objective));

        let (best_single_operation, best_single_eval) = match best_single {
            Some((operation, evaluation)) => (Some(operation), Some(evaluation)),
            None => (None, None),
        };
        let best_single_objective = best_single_eval
            .as_ref()
            .map(|evaluation| evaluation.mean_objective);
        let improvement_over_best_single =
            best_single_objective.map(|best| best - selected_policy_objective);
        let selected_total_objective = selected_policy_objective + self.interaction_cost;
        let net_improvement_over_best_single =
            best_single_objective.map(|best| best - selected_total_objective);
        let workloads = best_single_eval
            .as_ref()
            .map(|best| {
                selected_evaluation
                    .rows
                    .iter()
                    .zip(best.rows.iter())
                    .map(|((scale, selected), (_, fixed))| WorkloadScore {
                        scale: *scale,
                        policy_objective: selected.objective_cost,
                        best_fixed_at_scale: fixed.objective_cost,
                        regression_vs_best_fixed: selected.objective_cost - fixed.objective_cost,
                        policy_cpu_work_operations: selected.cpu_work_operations,
                        policy_cpu_wall_ns: selected.cpu_wall_ns,
                        policy_cpu_kernel_wall_ns: selected.cpu_kernel_wall_ns,
                        best_fixed_cpu_work_operations: fixed.cpu_work_operations,
                        best_fixed_cpu_wall_ns: fixed.cpu_wall_ns,
                        best_fixed_cpu_kernel_wall_ns: fixed.cpu_kernel_wall_ns,
                    })
                    .collect()
            })
            .unwrap_or_default();

        Ok(OfflineCandidateBenefit {
            failure: None,
            selected_candidate_id: Some(selected_id.to_owned()),
            selected_is_composite: Some(!matches!(selected_policy, CandidatePolicy::Single { .. })),
            selected_policy: Some(selected_policy),
            selected_policy_objective: Some(selected_policy_objective),
            interaction_cost: self.interaction_cost,
            selected_total_objective: Some(selected_total_objective),
            supported_single_operations,
            best_single_operation,
            best_single_objective,
            improvement_over_best_single,
            net_improvement_over_best_single,
            workloads,
            cpu_probe_work_units: self.hidden.cpu.as_ref().map(|_| self.cpu_probe_work_units),
            cpu_probe_kernel_work_operations: self
                .hidden
                .cpu
                .as_ref()
                .map(|_| self.cpu_probe_kernel_work_operations),
            cpu_probe_wall_ns: self.hidden.cpu.as_ref().map(|_| self.cpu_probe_wall_ns),
            cpu_probe_task_wall_ns: self
                .hidden
                .cpu
                .as_ref()
                .map(|_| self.cpu_probe_task_wall_ns),
            cpu_probe_kernel_wall_ns: self
                .hidden
                .cpu
                .as_ref()
                .map(|_| self.cpu_probe_kernel_wall_ns),
        })
    }

    /// Harness-only candidate status. Do not encode this map into the model
    /// prompt; the model receives its own action history and probe feedback.
    pub fn candidate_status(&self, id: &str) -> Option<CandidateStatus> {
        self.candidates.get(id).map(|record| record.status)
    }

    /// Apply one model action. Every admitted action consumes action budget and
    /// cost, including invalid and duplicate actions.
    pub fn step(&mut self, action: Action) -> StepOutcome {
        if self.terminal {
            return self.outcome(ActionEvent::AlreadyTerminated);
        }
        if self.actions_used >= self.budget.max_actions {
            self.terminal = true;
            self.termination_failure = Some(EvaluationFailure::ActionBudgetExhausted);
            return self.outcome(ActionEvent::BudgetExhausted);
        }
        let action_started = std::time::Instant::now();
        let is_probe_action = matches!(&action, Action::Probe { .. });
        self.actions_used += 1;
        self.interaction_cost += self.budget.action_cost;

        let event = match action {
            Action::Propose { candidate } => self.propose(candidate),
            Action::Probe {
                candidate_id,
                scale,
            } => self.probe(candidate_id, scale),
            Action::Accept { candidate_id } => self.accept(&candidate_id),
            Action::Reject { candidate_id } => self.reject(&candidate_id),
            Action::Finalize { candidate_id } => self.finalize(&candidate_id),
            Action::Stop => {
                self.terminal = true;
                self.termination_failure = Some(EvaluationFailure::StoppedWithoutFinal);
                ActionEvent::Stopped
            }
        };
        self.sync_budget();
        if self.actions_used >= self.budget.max_actions && !self.terminal {
            self.terminal = true;
            self.termination_failure = Some(EvaluationFailure::ActionBudgetExhausted);
        }
        if is_probe_action
            && matches!(&event, ActionEvent::ProbeObserved { .. })
            && self.hidden.cpu.is_some()
        {
            let step_wall_ns = action_started
                .elapsed()
                .as_nanos()
                .min(u128::from(u64::MAX)) as u64;
            self.cpu_probe_wall_ns = self.cpu_probe_wall_ns.saturating_add(step_wall_ns);
            if let Some(feedback) = self.observation.probe_feedback.last_mut() {
                feedback.cpu_wall_ns = Some(step_wall_ns);
            }
        }
        self.outcome(event)
    }

    /// Record a failed parser/decode action as an invalid attempt. Raw model
    /// text is intentionally not returned in the observation.
    pub fn step_invalid(&mut self, _raw: &str) -> StepOutcome {
        if self.terminal {
            return self.outcome(ActionEvent::AlreadyTerminated);
        }
        if self.actions_used >= self.budget.max_actions {
            self.terminal = true;
            self.termination_failure = Some(EvaluationFailure::ActionBudgetExhausted);
            return self.outcome(ActionEvent::BudgetExhausted);
        }
        self.actions_used += 1;
        self.invalid_actions += 1;
        self.interaction_cost += self.budget.action_cost;
        self.sync_budget();
        if self.actions_used >= self.budget.max_actions {
            self.terminal = true;
            self.termination_failure = Some(EvaluationFailure::ActionBudgetExhausted);
        }
        self.outcome(ActionEvent::Invalid {
            code: InvalidActionCode::Parse,
        })
    }

    /// End a run when the harness exhausts model context. This is not an
    /// action and adds no action/probe cost or model-call count.
    pub fn abort(&mut self) -> StepOutcome {
        if self.terminal {
            return self.outcome(ActionEvent::AlreadyTerminated);
        }
        self.terminal = true;
        self.termination_failure = Some(EvaluationFailure::ContextExhausted);
        self.outcome(ActionEvent::HarnessAborted)
    }

    /// Score a finalized candidate or a failed/aborted run on hidden evaluation
    /// workloads. Failures receive a finite penalty so they remain in the
    /// denominator instead of being silently dropped.
    pub fn evaluate_final(&self) -> Result<Evaluation> {
        if !self.terminal {
            return Err(Error::Value(
                "final evaluation requires a terminated episode".to_owned(),
            ));
        }
        let failure = self.termination_failure;
        let selected_id = self.finalized.as_deref().unwrap_or("");
        let selected_evaluation = if let Some(candidate_id) = self.finalized.as_deref() {
            self.hidden
                .evaluate_policy(&self.candidates[candidate_id].candidate.policy)
        } else {
            PolicyEvaluation {
                mean_objective: FAILED_EPISODE_PENALTY,
                switch_cost: 0.0,
                handoff_cost: 0.0,
                cpu_work_operations: self.hidden.cpu.as_ref().map(|_| 0),
                cpu_wall_ns: self.hidden.cpu.as_ref().map(|_| 0),
                cpu_kernel_wall_ns: self.hidden.cpu.as_ref().map(|_| 0),
                rows: self
                    .hidden
                    .evaluation_scales
                    .iter()
                    .map(|scale| {
                        (
                            *scale,
                            ProbeMeasurement {
                                objective_cost: FAILED_EPISODE_PENALTY,
                                work_cost: FAILED_EPISODE_PENALTY,
                                residual_work: 0.0,
                                handoff_cost: 0.0,
                                cpu_work_operations: self.hidden.cpu.as_ref().map(|_| 0),
                                cpu_probe_work_units: self.hidden.cpu.as_ref().map(|_| 0),
                                cpu_wall_ns: self.hidden.cpu.as_ref().map(|_| 0),
                                cpu_kernel_wall_ns: self.hidden.cpu.as_ref().map(|_| 0),
                            },
                        )
                    })
                    .collect(),
            }
        };
        let (best_operation, best_fixed_objective) = self.hidden.best_fixed();
        let best_fixed_policy = CandidatePolicy::Single {
            operation: best_operation,
        };
        let best_fixed_eval = self.hidden.evaluate_policy(&best_fixed_policy);
        let oracle_objective = self.hidden.oracle_objective();
        let policy_objective = selected_evaluation.mean_objective;
        let successful_probes: u32 = self
            .candidates
            .values()
            .map(|record| record.successful_probes)
            .sum();
        let mut false_accepts = 0;
        let mut false_rejections = 0;
        let mut candidate_assessments = Vec::with_capacity(self.candidates.len());
        for (id, record) in &self.candidates {
            let objective = self
                .hidden
                .evaluate_policy(&record.candidate.policy)
                .mean_objective;
            let improvement = best_fixed_objective - objective;
            if record.status == CandidateStatus::ConfirmedOnObservedProbes && improvement <= 0.0 {
                false_accepts += 1;
            }
            if record.status == CandidateStatus::RolledBack && improvement > 0.0 {
                false_rejections += 1;
            }
            candidate_assessments.push(CandidateAssessment {
                candidate_id: id.clone(),
                status: record.status,
                policy_objective: objective,
                improvement_over_best_fixed: improvement,
            });
        }
        let workloads = selected_evaluation
            .rows
            .iter()
            .zip(best_fixed_eval.rows.iter())
            .map(|((scale, selected), (_, fixed))| WorkloadScore {
                scale: *scale,
                policy_objective: selected.objective_cost,
                best_fixed_at_scale: fixed.objective_cost,
                regression_vs_best_fixed: selected.objective_cost - fixed.objective_cost,
                policy_cpu_work_operations: selected.cpu_work_operations,
                policy_cpu_wall_ns: selected.cpu_wall_ns,
                policy_cpu_kernel_wall_ns: selected.cpu_kernel_wall_ns,
                best_fixed_cpu_work_operations: fixed.cpu_work_operations,
                best_fixed_cpu_wall_ns: fixed.cpu_wall_ns,
                best_fixed_cpu_kernel_wall_ns: fixed.cpu_kernel_wall_ns,
            })
            .collect();
        Ok(Evaluation {
            split: self.hidden.split,
            family: self.hidden.family,
            selected_candidate_id: selected_id.to_owned(),
            failure,
            policy_objective,
            best_fixed_objective,
            improvement_over_best_fixed: best_fixed_objective - policy_objective,
            oracle_objective,
            oracle_regret: policy_objective - oracle_objective,
            handoff_cost_paid: selected_evaluation.handoff_cost,
            switch_cost_paid: selected_evaluation.switch_cost,
            interaction_cost: self.interaction_cost,
            cpu_probe_work_units: self.hidden.cpu.as_ref().map(|_| self.cpu_probe_work_units),
            cpu_probe_kernel_work_operations: self
                .hidden
                .cpu
                .as_ref()
                .map(|_| self.cpu_probe_kernel_work_operations),
            cpu_probe_wall_ns: self.hidden.cpu.as_ref().map(|_| self.cpu_probe_wall_ns),
            cpu_probe_task_wall_ns: self
                .hidden
                .cpu
                .as_ref()
                .map(|_| self.cpu_probe_task_wall_ns),
            cpu_probe_kernel_wall_ns: self
                .hidden
                .cpu
                .as_ref()
                .map(|_| self.cpu_probe_kernel_wall_ns),
            end_to_end_objective: policy_objective + self.interaction_cost,
            net_improvement_over_best_fixed: best_fixed_objective
                - (policy_objective + self.interaction_cost),
            actions_used: self.actions_used,
            probes_used: self.probes_used,
            successful_probes,
            invalid_actions: self.invalid_actions,
            duplicate_actions: self.duplicate_actions,
            false_accepts,
            false_rejections,
            workloads,
            candidates: candidate_assessments,
        })
    }

    fn propose(&mut self, candidate: Candidate) -> ActionEvent {
        if !valid_candidate_id(&candidate.id) {
            return self.invalid(InvalidActionCode::CandidateId);
        }
        if self.candidates.contains_key(&candidate.id) {
            return self.duplicate(DuplicateActionCode::CandidateId);
        }
        if self.candidates.len() >= MAX_CANDIDATES {
            return self.invalid(InvalidActionCode::CandidateId);
        }
        if self
            .candidates
            .values()
            .any(|record| record.candidate.policy == candidate.policy)
        {
            return self.duplicate(DuplicateActionCode::CandidatePolicy);
        }
        if !self.policy_supported(&candidate.policy) {
            return self.invalid(InvalidActionCode::InvalidPolicy);
        }
        if !candidate.policy.is_valid(self.hidden.scale_domain)
            || candidate.parents.iter().any(|parent| {
                self.candidates
                    .get(parent)
                    .is_none_or(|record| record.status == CandidateStatus::RolledBack)
            })
            || candidate.parents.iter().collect::<BTreeSet<_>>().len() != candidate.parents.len()
            || !self.parents_match_policy(&candidate)
        {
            return self.invalid(InvalidActionCode::InvalidParent);
        }
        let id = candidate.id.clone();
        self.candidates.insert(
            id.clone(),
            CandidateRecord {
                candidate,
                status: CandidateStatus::Unverified,
                successful_probes: 0,
                probe_points: BTreeSet::new(),
            },
        );
        ActionEvent::CandidateProposed { candidate_id: id }
    }

    fn policy_supported(&self, policy: &CandidatePolicy) -> bool {
        let legal = &self.observation.legal_operations;
        let supports = |form| legal.supported_policies.contains(&form);
        let operation = |id: OperationId, predicate: fn(&OperationSpec) -> bool| {
            legal
                .operations
                .iter()
                .find(|spec| spec.id == id)
                .is_some_and(predicate)
        };
        match policy {
            CandidatePolicy::Single { operation: id } => {
                supports(PolicyForm::Single) && operation(*id, |spec| spec.can_run_alone)
            }
            CandidatePolicy::ByScale {
                below, at_or_above, ..
            } => {
                supports(PolicyForm::ByScale)
                    && operation(*below, |spec| spec.can_run_alone)
                    && operation(*at_or_above, |spec| spec.can_run_alone)
            }
            CandidatePolicy::Sequence { first, second } => {
                supports(PolicyForm::Sequence)
                    && operation(*first, |spec| spec.can_run_in_sequence)
                    && operation(*second, |spec| spec.can_run_in_sequence)
            }
            CandidatePolicy::ByScaleSequence {
                single,
                first,
                second,
                ..
            } => {
                supports(PolicyForm::ByScaleSequence)
                    && operation(*single, |spec| spec.can_run_alone)
                    && operation(*first, |spec| spec.can_run_in_sequence)
                    && operation(*second, |spec| spec.can_run_in_sequence)
            }
        }
    }

    fn parents_match_policy(&self, candidate: &Candidate) -> bool {
        if candidate.parents.is_empty() {
            return true;
        }
        let expected: Vec<OperationId> = match candidate.policy {
            CandidatePolicy::Single { .. } => return false,
            CandidatePolicy::ByScale {
                below, at_or_above, ..
            } => vec![below, at_or_above],
            CandidatePolicy::Sequence { first, second } => vec![first, second],
            CandidatePolicy::ByScaleSequence {
                single,
                first,
                second,
                ..
            } => vec![single, first, second],
        };
        expected.len() == candidate.parents.len()
            && expected
                .iter()
                .zip(candidate.parents.iter())
                .all(|(operation, parent)| {
                    self.candidates.get(parent).is_some_and(|record| {
                        record.candidate.policy
                            == CandidatePolicy::Single {
                                operation: *operation,
                            }
                    })
                })
    }

    fn probe(&mut self, candidate_id: String, scale: u32) -> ActionEvent {
        if self.probes_used >= self.budget.max_probes {
            return self.invalid(InvalidActionCode::ProbeBudget);
        }
        self.probes_used += 1;
        self.interaction_cost += self.budget.probe_cost;
        if !self.hidden.scale_domain.contains(scale) {
            return self.invalid(InvalidActionCode::ProbeScale);
        }
        let Some(record) = self.candidates.get(&candidate_id) else {
            return self.invalid(InvalidActionCode::UnknownCandidate);
        };
        if record.status == CandidateStatus::RolledBack {
            return self.invalid(InvalidActionCode::RolledBackCandidate);
        }
        let key = (candidate_id.clone(), scale);
        let replicate = self.probe_replicates.get(&key).copied().unwrap_or(0);
        if self.probe_keys.contains(&key)
            && !self.observation.legal_operations.allow_repeated_probes
        {
            return self.duplicate(DuplicateActionCode::Probe);
        }
        self.probe_keys.insert(key.clone());
        self.probe_replicates
            .insert(key, replicate.saturating_add(1));
        let policy = self.candidates[&candidate_id].candidate.policy.clone();
        let measurement = self.hidden.probe_measurement(&policy, scale, replicate);
        if let Some(work_units) = measurement.cpu_probe_work_units {
            self.cpu_probe_work_units = self.cpu_probe_work_units.saturating_add(work_units);
            let horizon = self
                .observation
                .legal_operations
                .objective
                .cpu_work_horizon
                .unwrap_or(1)
                .max(1);
            self.interaction_cost += work_units as f64 / f64::from(horizon);
        }
        if let Some(work_operations) = measurement.cpu_work_operations {
            self.cpu_probe_kernel_work_operations = self
                .cpu_probe_kernel_work_operations
                .saturating_add(work_operations);
        }
        if let Some(wall_ns) = measurement.cpu_wall_ns {
            self.cpu_probe_task_wall_ns = self.cpu_probe_task_wall_ns.saturating_add(wall_ns);
        }
        if let Some(wall_ns) = measurement.cpu_kernel_wall_ns {
            self.cpu_probe_kernel_wall_ns = self.cpu_probe_kernel_wall_ns.saturating_add(wall_ns);
        }
        let feedback = ProbeFeedback {
            candidate_id: candidate_id.clone(),
            scale,
            objective_cost: measurement.objective_cost,
            work_cost: measurement.work_cost,
            residual_work: measurement.residual_work,
            cpu_wall_ns: None,
            cpu_task_wall_ns: measurement.cpu_wall_ns,
            cpu_kernel_wall_ns: measurement.cpu_kernel_wall_ns,
        };
        let record = self
            .candidates
            .get_mut(&candidate_id)
            .expect("candidate was checked above");
        record.successful_probes += 1;
        record.probe_points.insert(scale);
        record.status = CandidateStatus::ProbedNotConfirmed;
        self.observation.probe_feedback.push(feedback);
        ActionEvent::ProbeObserved {
            candidate_id,
            scale,
        }
    }

    fn accept(&mut self, candidate_id: &str) -> ActionEvent {
        let Some(record) = self.candidates.get_mut(candidate_id) else {
            return self.invalid(InvalidActionCode::UnknownCandidate);
        };
        if record.status == CandidateStatus::RolledBack {
            return self.invalid(InvalidActionCode::RolledBackCandidate);
        }
        if record.successful_probes == 0 || record.status != CandidateStatus::ProbedNotConfirmed {
            return self.invalid(InvalidActionCode::AcceptWithoutProbe);
        }
        record.status = CandidateStatus::ConfirmedOnObservedProbes;
        ActionEvent::CandidateAccepted {
            candidate_id: candidate_id.to_owned(),
        }
    }

    fn reject(&mut self, candidate_id: &str) -> ActionEvent {
        let Some(record) = self.candidates.get_mut(candidate_id) else {
            return self.invalid(InvalidActionCode::UnknownCandidate);
        };
        if record.status == CandidateStatus::RolledBack {
            return self.duplicate(DuplicateActionCode::Reject);
        }
        record.status = CandidateStatus::RolledBack;
        ActionEvent::CandidateRejected {
            candidate_id: candidate_id.to_owned(),
        }
    }

    fn finalize(&mut self, candidate_id: &str) -> ActionEvent {
        let Some(record) = self.candidates.get(candidate_id) else {
            return self.invalid(InvalidActionCode::UnknownCandidate);
        };
        if record.status != CandidateStatus::ConfirmedOnObservedProbes {
            return self.invalid(InvalidActionCode::FinalizeUnconfirmed);
        }
        self.finalized = Some(candidate_id.to_owned());
        self.terminal = true;
        ActionEvent::Finalized {
            candidate_id: candidate_id.to_owned(),
        }
    }

    fn invalid(&mut self, code: InvalidActionCode) -> ActionEvent {
        self.invalid_actions += 1;
        ActionEvent::Invalid { code }
    }

    fn duplicate(&mut self, code: DuplicateActionCode) -> ActionEvent {
        self.duplicate_actions += 1;
        ActionEvent::Duplicate { code }
    }

    fn sync_budget(&mut self) {
        let view = &mut self.observation.budget;
        view.actions_used = self.actions_used;
        view.actions_remaining = self.budget.max_actions.saturating_sub(self.actions_used);
        view.probes_used = self.probes_used;
        view.probes_remaining = self.budget.max_probes.saturating_sub(self.probes_used);
        view.invalid_actions = self.invalid_actions;
        view.duplicate_actions = self.duplicate_actions;
        view.accumulated_interaction_cost = self.interaction_cost;
    }

    fn outcome(&self, event: ActionEvent) -> StepOutcome {
        StepOutcome {
            event,
            observation: self.observation.clone(),
            terminal: self.terminal,
        }
    }
}

impl CandidatePolicy {
    fn is_valid(&self, domain: ScaleDomain) -> bool {
        match self {
            Self::Single { .. } | Self::Sequence { .. } => true,
            Self::ByScale { threshold, .. } | Self::ByScaleSequence { threshold, .. } => {
                domain.min <= *threshold && *threshold < domain.max
            }
        }
    }
}

#[derive(Debug)]
struct CpuWorkload {
    keys: Vec<u64>,
    queries: Vec<u64>,
    expected: Vec<bool>,
    route_profile: Vec<u64>,
    preparation_work_units: u64,
}

impl CpuWorkload {
    fn generated(seed: u64, query_count: usize, hot_key: bool, route_profile_len: usize) -> Self {
        const KEY_COUNT: usize = 64;
        let mut keys: Vec<u64> = (0..KEY_COUNT as u64).collect();
        for index in (1..KEY_COUNT).rev() {
            let swap_with = (mix64(seed ^ index as u64) as usize) % (index + 1);
            keys.swap(index, swap_with);
        }
        let mut queries = Vec::with_capacity(query_count);
        let mut expected = Vec::with_capacity(query_count);
        for index in 0..query_count {
            let is_miss = if hot_key {
                index % 32 == 31
            } else {
                index % 4 == 3
            };
            if is_miss {
                queries.push(1_000_000_u64.wrapping_add(index as u64));
                expected.push(false);
            } else {
                let key_index = if hot_key {
                    0
                } else {
                    (mix64(seed ^ 0x71aa_90f3 ^ index as u64) as usize) % KEY_COUNT
                };
                queries.push(keys[key_index]);
                expected.push(true);
            }
        }
        let route_profile = (0..route_profile_len)
            .map(|index| mix64(seed ^ 0x22fa_c831 ^ index as u64))
            .collect();
        Self {
            keys,
            queries,
            expected,
            route_profile,
            preparation_work_units: (KEY_COUNT as u64)
                .saturating_add((KEY_COUNT.saturating_sub(1) as u64).saturating_mul(3))
                .saturating_add((query_count as u64).saturating_mul(3))
                .saturating_add(route_profile_len as u64),
        }
    }
}

#[derive(Debug, Clone, Copy)]
enum CpuKernel {
    Linear,
    SortBinary,
    RedundantLinear,
}

fn cpu_kernel(
    _family: crate::conditional_env::ConditionalFamily,
    world: crate::conditional_env::ConditionalWorld,
    operation: OperationId,
) -> CpuKernel {
    match operation {
        OperationId::A => match world {
            crate::conditional_env::ConditionalWorld::Forward => CpuKernel::Linear,
            crate::conditional_env::ConditionalWorld::Reversed => CpuKernel::SortBinary,
        },
        OperationId::B => match world {
            crate::conditional_env::ConditionalWorld::Forward => CpuKernel::SortBinary,
            crate::conditional_env::ConditionalWorld::Reversed => CpuKernel::Linear,
        },
        OperationId::C => CpuKernel::RedundantLinear,
    }
}

fn execute_cpu_kernel(kernel: CpuKernel, workload: &CpuWorkload) -> (Vec<bool>, u64) {
    let keys = std::hint::black_box(&workload.keys);
    let queries = std::hint::black_box(&workload.queries);
    let mut work_operations = 0_u64;
    let mut output = Vec::with_capacity(queries.len());
    match kernel {
        CpuKernel::Linear => {
            for query in queries {
                let mut found = false;
                for key in keys {
                    work_operations = work_operations.saturating_add(1);
                    if std::hint::black_box(key) == std::hint::black_box(query) {
                        found = true;
                        break;
                    }
                }
                output.push(found);
            }
        }
        CpuKernel::SortBinary => {
            let mut sorted = keys.clone();
            let mut scratch = vec![0_u64; sorted.len()];
            merge_sort_counted(&mut sorted, &mut scratch, &mut work_operations);
            for query in queries {
                output.push(binary_search_counted(
                    std::hint::black_box(&sorted),
                    *query,
                    &mut work_operations,
                ));
            }
        }
        CpuKernel::RedundantLinear => {
            for query in queries {
                let mut first = false;
                for key in keys {
                    work_operations = work_operations.saturating_add(1);
                    if std::hint::black_box(key) == std::hint::black_box(query) {
                        first = true;
                        break;
                    }
                }
                let mut second = false;
                for key in keys {
                    work_operations = work_operations.saturating_add(1);
                    if std::hint::black_box(key) == std::hint::black_box(query) {
                        second = true;
                        break;
                    }
                }
                output.push(first && second);
            }
        }
    }
    std::hint::black_box(&output);
    (output, work_operations)
}

fn merge_sort_counted(values: &mut [u64], scratch: &mut [u64], work: &mut u64) {
    if values.len() < 2 {
        return;
    }
    let middle = values.len() / 2;
    merge_sort_counted(&mut values[..middle], &mut scratch[..middle], work);
    merge_sort_counted(&mut values[middle..], &mut scratch[middle..], work);

    let (left, right) = values.split_at(middle);
    let (scratch_left, scratch_right) = scratch.split_at_mut(middle);
    let _ = (scratch_left, scratch_right);
    let mut left_index = 0;
    let mut right_index = middle;
    let mut output_index = 0;
    while left_index < middle && right_index < values.len() {
        *work = work.saturating_add(1);
        if left[left_index] <= right[right_index - middle] {
            scratch[output_index] = left[left_index];
            left_index += 1;
        } else {
            scratch[output_index] = right[right_index - middle];
            right_index += 1;
        }
        *work = work.saturating_add(1);
        output_index += 1;
    }
    while left_index < middle {
        scratch[output_index] = left[left_index];
        *work = work.saturating_add(1);
        left_index += 1;
        output_index += 1;
    }
    while right_index < values.len() {
        scratch[output_index] = right[right_index - middle];
        *work = work.saturating_add(1);
        right_index += 1;
        output_index += 1;
    }
    values.copy_from_slice(&scratch[..values.len()]);
    *work = work.saturating_add(values.len() as u64);
}

fn binary_search_counted(values: &[u64], query: u64, work: &mut u64) -> bool {
    let mut low = 0;
    let mut high = values.len();
    while low < high {
        let middle = low + (high - low) / 2;
        *work = work.saturating_add(1);
        match values[middle].cmp(&query) {
            std::cmp::Ordering::Less => low = middle + 1,
            std::cmp::Ordering::Greater => high = middle,
            std::cmp::Ordering::Equal => return true,
        }
    }
    false
}

fn scan_profile(profile: &[u64]) -> u64 {
    let mut checksum = 0_u64;
    for value in std::hint::black_box(profile) {
        checksum = checksum.wrapping_add(std::hint::black_box(*value));
    }
    std::hint::black_box(checksum);
    profile.len() as u64
}

fn valid_candidate_id(id: &str) -> bool {
    matches!(id, "c0" | "c1" | "c2" | "c3" | "c4" | "c5" | "c6" | "c7")
}

fn operation_code(operation: OperationId) -> u64 {
    match operation {
        OperationId::A => 0x41,
        OperationId::B => 0x42,
        OperationId::C => 0x43,
    }
}

fn mix64(mut value: u64) -> u64 {
    value = value.wrapping_add(0x9e37_79b9_7f4a_7c15);
    value = (value ^ (value >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    value = (value ^ (value >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    value ^ (value >> 31)
}

fn unit_interval(value: u64) -> f64 {
    (value >> 11) as f64 / ((1_u64 << 53) as f64)
}

pub mod relevance;
