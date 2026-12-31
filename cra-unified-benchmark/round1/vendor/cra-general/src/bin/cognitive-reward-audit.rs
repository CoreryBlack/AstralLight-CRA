//! Compare the policy runner's actual terminal reward on one matched task.
//! This is an offline diagnostic, never a policy or a source of training labels.

use cra_general::cognitive_probe::{
    Action, ActionEvent, Candidate, CandidatePolicy, Episode, OperationId, ProbeBudget,
    ScaleDomain, Split,
};
use cra_general::cognitive_reward::conditional_terminal_reward;
use cra_general::conditional_env::{ConditionalFamily, ConditionalWorld, make_conditional_episode};
use serde_json::{Value, json};

fn episode() -> Episode {
    make_conditional_episode(
        Split::HeldOut,
        5_207_652_400_396_325_959,
        0,
        ProbeBudget {
            max_actions: 15,
            max_probes: 6,
            action_cost: 0.01,
            probe_cost: 0.1,
        },
        ConditionalFamily::Complementary,
        ConditionalWorld::Forward,
        ScaleDomain { min: 1, max: 192 },
    )
    .unwrap()
}

fn step(episode: &mut Episode, action: Action, trace: &mut Vec<Value>) -> ActionEvent {
    let result = episode.step(action.clone());
    trace.push(
        json!({"action": action, "event": result.event, "public_observation": result.observation}),
    );
    result.event
}

fn scenario(name: &str, policy: Option<CandidatePolicy>, scales: &[u32], unprobed: bool) -> Value {
    let mut task = episode();
    let mut trace = Vec::new();
    if let Some(policy) = policy {
        assert!(matches!(
            step(
                &mut task,
                Action::Propose {
                    candidate: Candidate {
                        id: "c0".into(),
                        policy,
                        parents: Vec::new(),
                    }
                },
                &mut trace,
            ),
            ActionEvent::CandidateProposed { .. }
        ));
        for &scale in scales {
            assert!(matches!(
                step(
                    &mut task,
                    Action::Probe {
                        candidate_id: "c0".into(),
                        scale,
                    },
                    &mut trace,
                ),
                ActionEvent::ProbeObserved { .. }
            ));
        }
        let accepted = step(
            &mut task,
            Action::Accept {
                candidate_id: "c0".into(),
            },
            &mut trace,
        );
        if unprobed {
            assert!(matches!(accepted, ActionEvent::Invalid { .. }));
        } else {
            assert!(matches!(accepted, ActionEvent::CandidateAccepted { .. }));
            assert!(matches!(
                step(
                    &mut task,
                    Action::Finalize {
                        candidate_id: "c0".into(),
                    },
                    &mut trace,
                ),
                ActionEvent::Finalized { .. }
            ));
        }
    }
    if !task.is_terminal() {
        assert!(matches!(
            step(&mut task, Action::Stop, &mut trace),
            ActionEvent::Stopped
        ));
    }
    let outcome = task.selected_outcome().unwrap();
    let reward = conditional_terminal_reward(&outcome);
    let offline = task.selected_candidate_benefit_offline().unwrap();
    json!({"name": name, "actions": trace, "outcome": outcome, "task_reward": reward,
        "offline_benefit": offline})
}

fn main() {
    let single = CandidatePolicy::Single {
        operation: OperationId::B,
    };
    let good_route = CandidatePolicy::ByScale {
        threshold: 97,
        below: OperationId::A,
        at_or_above: OperationId::B,
    };
    let bad_route = CandidatePolicy::ByScale {
        threshold: 97,
        below: OperationId::B,
        at_or_above: OperationId::A,
    };
    let mut cases = vec![
        scenario("stop", None, &[], false),
        scenario("accept_unprobed_then_stop", Some(single.clone()), &[], true),
        scenario("single_one_probe", Some(single.clone()), &[1], false),
        scenario("single_two_probes", Some(single), &[1, 192], false),
        scenario("beneficial_route", Some(good_route), &[1, 192], false),
        scenario("harmful_route", Some(bad_route), &[1, 192], false),
    ];
    let total: f64 = cases
        .iter()
        .map(|case| case["task_reward"].as_f64().unwrap())
        .sum();
    let n = cases.len();
    for case in &mut cases {
        let reward = case["task_reward"].as_f64().unwrap();
        case["illustrative_leave_one_out_advantage"] =
            json!(reward - (total - reward) / (n - 1) as f64);
    }
    println!("{}", serde_json::to_string_pretty(&json!({
        "schema": "cra-conditional-reward-audit-v1",
        "scenario": "same held-out complementary world, seed and public contract for every arm",
        "contract": "accept without a prior probe is invalid; no zero-probe submission exists in this contract",
        "scope": "actual terminal task reward and illustrative leave-one-out advantages over these six scripted outcomes; no LM was sampled, no token-cost shaping is included, and the advantages are not an observed training batch",
        "cases": cases,
    })).unwrap());
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn matched_real_outcomes_rank_success_and_charge_probe_work() {
        let stop = scenario("stop", None, &[], false);
        let single = CandidatePolicy::Single {
            operation: OperationId::B,
        };
        let one = scenario("one", Some(single.clone()), &[1], false);
        let two = scenario("two", Some(single), &[1, 192], false);
        let good = scenario(
            "good",
            Some(CandidatePolicy::ByScale {
                threshold: 97,
                below: OperationId::A,
                at_or_above: OperationId::B,
            }),
            &[1, 192],
            false,
        );
        let bad = scenario(
            "bad",
            Some(CandidatePolicy::ByScale {
                threshold: 97,
                below: OperationId::B,
                at_or_above: OperationId::A,
            }),
            &[1, 192],
            false,
        );
        let reward = |v: &Value| v["task_reward"].as_f64().unwrap();
        assert!(reward(&good) > reward(&one));
        assert!(reward(&one) > reward(&two));
        assert!(reward(&two) > reward(&bad));
        assert!(reward(&bad) > reward(&stop));
        assert!(
            good["offline_benefit"]["net_improvement_over_best_single"]
                .as_f64()
                .unwrap()
                > 0.0
        );
        assert!(
            bad["offline_benefit"]["net_improvement_over_best_single"]
                .as_f64()
                .unwrap()
                < 0.0
        );
        let invalid = scenario(
            "unprobed",
            Some(CandidatePolicy::Single {
                operation: OperationId::B,
            }),
            &[],
            true,
        );
        assert!(invalid["outcome"]["failure"].is_string());
        assert!(
            invalid["actions"]
                .to_string()
                .contains("accept_without_probe")
        );
    }
}
