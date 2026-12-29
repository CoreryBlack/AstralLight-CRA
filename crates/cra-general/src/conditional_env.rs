//! Controlled, CPU-executed conditional-complement experiments.
//!
//! The hidden world and family are harness inputs, never model observations.
//! Forward/reversed worlds share the same public descriptor, workload seed,
//! split, and evaluation points; only the hidden mapping from neutral
//! operations to CPU kernels changes.
//!
//! Cost accounting separates the exact kernel's counted comparisons/moves and
//! route-profile visits from workload-preparation work units. Preparation
//! units use documented loop-body weights and are a reproducible proxy, not a
//! machine-instruction or FLOP count. Measured task, kernel, and complete
//! `Episode::step(Probe)` wall times are recorded independently; wall time is
//! not used in the stable training reward.

use serde::{Deserialize, Serialize};

use crate::cognitive_probe::{Episode, ProbeBudget, ScaleDomain, Split};
use crate::error::Result;

/// Minimum probe count for a nonparametric A/B by low/high 2x2 comparison.
/// Omitting any cell leaves at least one condition-operation outcome
/// unobserved, so a world that reverses only in that cell remains consistent
/// with the transcript. This bound supports identifiability; it is not a
/// teacher schedule and the policy may choose fewer or different probes.
pub const MIN_CONDITIONAL_EVIDENCE_PROBES: u32 = 4;

/// Two candidate proposals plus the four measurements in the evidence matrix.
pub const MIN_CONDITIONAL_EVIDENCE_ACTIONS: u32 = 6;

/// Minimum full route confirmation after the four-cell evidence matrix:
/// propose A, B, and the route; probe each method at low/high and the route at
/// low/high; then accept and finalize.
pub const MIN_CONDITIONAL_ACCEPTANCE_PROBES: u32 = 6;
pub const MIN_CONDITIONAL_ACCEPTANCE_ACTIONS: u32 = 11;

/// Hidden task mechanism selected by the experiment harness.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ConditionalFamily {
    /// Linear lookup is useful at low query counts; sort plus binary lookup
    /// becomes useful as the workload grows.
    Complementary,
    /// Queries hit a hot key, so the linear method remains preferable across
    /// the public condition range.
    NoComplement,
    /// Routing requires a real CPU scan of a large task profile on each call.
    HighRoutingCost,
    /// Same complementary mechanism, with a new deterministic workload sample
    /// on each repeated probe to expose measurement variability.
    NoisyComplementary,
}

/// One member of a matched hidden-world pair. World identity is not public.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ConditionalWorld {
    Forward,
    Reversed,
}

/// Create one controlled CPU episode using the existing CRA action and
/// observation contract. The harness chooses the hidden family/world; the
/// policy still chooses candidates, thresholds, and probe conditions itself.
pub fn make_conditional_episode(
    split: Split,
    seed: u64,
    pair_index: usize,
    budget: ProbeBudget,
    family: ConditionalFamily,
    world: ConditionalWorld,
    scale_domain: ScaleDomain,
) -> Result<Episode> {
    crate::cognitive_probe::make_conditional_cpu_episode(
        split,
        seed,
        pair_index,
        budget,
        family,
        world,
        scale_domain,
    )
}

/// Construct a strict forward/reversed counterfactual pair. Only the hidden
/// operation mapping differs between the two episodes.
pub fn make_conditional_pair(
    split: Split,
    seed: u64,
    pair_index: usize,
    budget: ProbeBudget,
    family: ConditionalFamily,
    scale_domain: ScaleDomain,
) -> Result<(Episode, Episode)> {
    let forward = make_conditional_episode(
        split,
        seed,
        pair_index,
        budget,
        family,
        ConditionalWorld::Forward,
        scale_domain,
    )?;
    let reversed = make_conditional_episode(
        split,
        seed,
        pair_index,
        budget,
        family,
        ConditionalWorld::Reversed,
        scale_domain,
    )?;
    Ok((forward, reversed))
}
