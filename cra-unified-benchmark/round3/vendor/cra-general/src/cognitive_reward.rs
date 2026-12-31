//! Terminal rewards shared by the cognitive policy runner and its audits.
//!
//! These functions deliberately use the actual selected outcome and accrued
//! interaction cost; offline reference strategies do not enter the reward.

use crate::cognitive_probe::SelectedOutcome;

pub const CONDITIONAL_WORK_REWARD_SCALE: f64 = 100_000.0;

pub fn legacy_terminal_reward(outcome: &SelectedOutcome) -> f64 {
    if outcome.failure.is_some() {
        -1.0 - 0.01 * (outcome.interaction_cost / (1.0 + outcome.interaction_cost))
    } else {
        1.0 / (1.0 + outcome.objective_with_interaction_cost)
    }
}

pub fn conditional_terminal_reward(outcome: &SelectedOutcome) -> f64 {
    if outcome.failure.is_some() {
        legacy_terminal_reward(outcome)
    } else {
        1.0 - outcome.objective_with_interaction_cost / CONDITIONAL_WORK_REWARD_SCALE
    }
}

pub mod outcomes;
