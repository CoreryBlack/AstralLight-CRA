use cra_general::cognitive_probe::{
    Action, ActionEvent, Candidate, CandidatePolicy, OperationId, ProbeBudget, ProbeFeedback,
    ScaleDomain, Split,
};
use cra_general::conditional_env::{
    ConditionalFamily, make_conditional_episode, make_conditional_pair,
};

const FULL_DOMAIN: ScaleDomain = ScaleDomain { min: 1, max: 255 };

fn budget() -> ProbeBudget {
    ProbeBudget {
        max_actions: 16,
        max_probes: 8,
        action_cost: 0.0,
        probe_cost: 0.0,
    }
}

fn propose(episode: &mut cra_general::cognitive_probe::Episode, id: &str, policy: CandidatePolicy) {
    let result = episode.step(Action::Propose {
        candidate: Candidate {
            id: id.to_owned(),
            policy,
            parents: Vec::new(),
        },
    });
    assert!(matches!(
        result.event,
        ActionEvent::CandidateProposed { .. }
    ));
}

fn probe(
    episode: &mut cra_general::cognitive_probe::Episode,
    id: &str,
    scale: u32,
) -> ProbeFeedback {
    let result = episode.step(Action::Probe {
        candidate_id: id.to_owned(),
        scale,
    });
    assert!(matches!(result.event, ActionEvent::ProbeObserved { .. }));
    result
        .observation
        .probe_feedback
        .last()
        .expect("probe feedback")
        .clone()
}

fn single_pair_metrics(family: ConditionalFamily, seed: u64) -> ([f64; 4], [f64; 4]) {
    let (mut forward, mut reversed) =
        make_conditional_pair(Split::HeldOut, seed, 0, budget(), family, FULL_DOMAIN).unwrap();
    assert_eq!(
        serde_json::to_vec(forward.observe()).unwrap(),
        serde_json::to_vec(reversed.observe()).unwrap(),
        "counterfactual worlds must start with byte-identical observations"
    );
    for episode in [&mut forward, &mut reversed] {
        propose(
            episode,
            "c0",
            CandidatePolicy::Single {
                operation: OperationId::A,
            },
        );
        propose(
            episode,
            "c1",
            CandidatePolicy::Single {
                operation: OperationId::B,
            },
        );
    }
    let mut forward_costs = [0.0; 4];
    let mut reversed_costs = [0.0; 4];
    for (episode, costs) in [
        (&mut forward, &mut forward_costs),
        (&mut reversed, &mut reversed_costs),
    ] {
        costs[0] = probe(episode, "c0", 1).objective_cost;
        costs[1] = probe(episode, "c1", 1).objective_cost;
        costs[2] = probe(episode, "c0", 255).objective_cost;
        costs[3] = probe(episode, "c1", 255).objective_cost;
    }
    (forward_costs, reversed_costs)
}

fn route_benefit(
    family: ConditionalFamily,
    seed: u64,
    world_reversed: bool,
    below: OperationId,
    at_or_above: OperationId,
    scale_domain: ScaleDomain,
) -> cra_general::cognitive_probe::OfflineCandidateBenefit {
    let world = if world_reversed {
        cra_general::conditional_env::ConditionalWorld::Reversed
    } else {
        cra_general::conditional_env::ConditionalWorld::Forward
    };
    let mut episode = make_conditional_episode(
        Split::HeldOut,
        seed,
        0,
        budget(),
        family,
        world,
        scale_domain,
    )
    .unwrap();
    propose(
        &mut episode,
        "c0",
        CandidatePolicy::ByScale {
            threshold: 32,
            below,
            at_or_above,
        },
    );
    probe(&mut episode, "c0", scale_domain.min);
    probe(&mut episode, "c0", scale_domain.max);
    assert!(matches!(
        episode
            .step(Action::Accept {
                candidate_id: "c0".to_owned(),
            })
            .event,
        ActionEvent::CandidateAccepted { .. }
    ));
    assert!(matches!(
        episode
            .step(Action::Finalize {
                candidate_id: "c0".to_owned(),
            })
            .event,
        ActionEvent::Finalized { .. }
    ));
    episode.selected_candidate_benefit_offline().unwrap()
}

#[test]
fn counterfactual_worlds_are_identical_until_requested_feedback() {
    let (mut forward, mut reversed) = make_conditional_pair(
        Split::Train,
        91,
        7,
        budget(),
        ConditionalFamily::Complementary,
        FULL_DOMAIN,
    )
    .unwrap();
    assert_eq!(
        serde_json::to_vec(forward.observe()).unwrap(),
        serde_json::to_vec(reversed.observe()).unwrap()
    );
    assert_eq!(
        forward.observe().legal_operations.evaluation_scales,
        vec![1, 2, 4, 8, 16, 32, 64, 128, 255]
    );
    assert_eq!(
        forward
            .observe()
            .legal_operations
            .objective
            .cpu_work_horizon,
        Some(cra_general::cognitive_probe::CONDITIONAL_CPU_PRODUCTION_HORIZON)
    );
    let candidate = Candidate {
        id: "c0".into(),
        policy: CandidatePolicy::Single {
            operation: OperationId::A,
        },
        parents: Vec::new(),
    };
    let f = forward.step(Action::Propose {
        candidate: candidate.clone(),
    });
    let r = reversed.step(Action::Propose { candidate });
    assert_eq!(f.event, r.event);
    assert_eq!(
        serde_json::to_vec(&f.observation).unwrap(),
        serde_json::to_vec(&r.observation).unwrap()
    );
    let f = probe(&mut forward, "c0", 255);
    let r = probe(&mut reversed, "c0", 255);
    assert_ne!(f.objective_cost, r.objective_cost);
    assert_eq!(f.cpu_task_wall_ns.is_some(), true);
    assert_eq!(f.cpu_kernel_wall_ns.is_some(), true);
    assert_eq!(f.cpu_wall_ns.is_some(), true);
}

#[test]
fn real_cpu_kernels_reverse_conditional_advantage_across_many_seeds() {
    for seed in 0..12 {
        let (forward, reversed) = single_pair_metrics(ConditionalFamily::Complementary, seed);
        assert!(forward[0] < forward[1], "seed {seed}: {forward:?}");
        assert!(forward[2] > forward[3], "seed {seed}: {forward:?}");
        assert!(reversed[0] > reversed[1], "seed {seed}: {reversed:?}");
        assert!(reversed[2] < reversed[3], "seed {seed}: {reversed:?}");
    }
}

#[test]
fn a_condition_policy_beats_fixed_methods_but_negative_controls_do_not() {
    for seed in 0..8 {
        for max in [64, 128, 192, 255] {
            let domain = ScaleDomain { min: 1, max };
            for reversed in [false, true] {
                let (below, at_or_above) = if reversed {
                    (OperationId::B, OperationId::A)
                } else {
                    (OperationId::A, OperationId::B)
                };
                for family in [
                    ConditionalFamily::Complementary,
                    ConditionalFamily::NoisyComplementary,
                ] {
                    let routed = route_benefit(family, seed, reversed, below, at_or_above, domain);
                    assert!(
                        routed.improvement_over_best_single.unwrap() > 0.0,
                        "positive family={family:?} seed={seed} reversed={reversed} max={max}: {routed:?}"
                    );
                    assert!(
                        routed.net_improvement_over_best_single.unwrap() > 0.0,
                        "net positive family={family:?} seed={seed} reversed={reversed} max={max}: {routed:?}"
                    );
                    let expected_conditions =
                        (0..=7).filter(|power| (1_u32 << power) <= max).count()
                            + usize::from(!max.is_power_of_two());
                    assert_eq!(routed.workloads.len(), expected_conditions);
                    assert!(
                        routed
                            .workloads
                            .iter()
                            .all(|row| row.policy_cpu_work_operations.is_some())
                    );
                }

                let linear = if reversed {
                    OperationId::B
                } else {
                    OperationId::A
                };
                let no_complement = route_benefit(
                    ConditionalFamily::NoComplement,
                    seed,
                    reversed,
                    linear,
                    linear,
                    domain,
                );
                assert!(
                    no_complement.improvement_over_best_single.unwrap() <= 0.0,
                    "no-complement family seed={seed} reversed={reversed} max={max}: {no_complement:?}"
                );
                assert!(no_complement.net_improvement_over_best_single.unwrap() <= 0.0);

                let high_route = route_benefit(
                    ConditionalFamily::HighRoutingCost,
                    seed,
                    reversed,
                    below,
                    at_or_above,
                    domain,
                );
                assert!(
                    high_route.net_improvement_over_best_single.unwrap() < 0.0,
                    "high-route family seed={seed} reversed={reversed} max={max}: {high_route:?}"
                );
                assert!(high_route.cpu_probe_work_units.unwrap() > 0);
                assert!(high_route.cpu_probe_kernel_work_operations.unwrap() > 0);
            }
        }
    }
}

#[test]
fn route_cost_is_hidden_from_single_probes_and_measured_by_route_probes() {
    let mut complementary = make_conditional_episode(
        Split::Dev,
        204,
        0,
        budget(),
        ConditionalFamily::Complementary,
        cra_general::conditional_env::ConditionalWorld::Forward,
        FULL_DOMAIN,
    )
    .unwrap();
    let mut high_route = make_conditional_episode(
        Split::Dev,
        204,
        0,
        budget(),
        ConditionalFamily::HighRoutingCost,
        cra_general::conditional_env::ConditionalWorld::Forward,
        FULL_DOMAIN,
    )
    .unwrap();
    for episode in [&mut complementary, &mut high_route] {
        propose(
            episode,
            "c0",
            CandidatePolicy::Single {
                operation: OperationId::A,
            },
        );
    }
    let normal = probe(&mut complementary, "c0", 128);
    let hidden = probe(&mut high_route, "c0", 128);
    assert_eq!(normal.objective_cost, hidden.objective_cost);
    assert_eq!(normal.work_cost, hidden.work_cost);

    let normal = route_benefit(
        ConditionalFamily::Complementary,
        204,
        false,
        OperationId::A,
        OperationId::B,
        FULL_DOMAIN,
    );
    let high = route_benefit(
        ConditionalFamily::HighRoutingCost,
        204,
        false,
        OperationId::A,
        OperationId::B,
        FULL_DOMAIN,
    );
    assert!(high.selected_policy_objective.unwrap() > normal.selected_policy_objective.unwrap());
}

#[test]
fn confirmation_uses_a_distinct_workload_sample_and_public_scale_grid() {
    let mut found_distinct_sample = false;
    for seed in 0..16 {
        let mut episode = make_conditional_episode(
            Split::HeldOut,
            seed,
            0,
            budget(),
            ConditionalFamily::Complementary,
            cra_general::conditional_env::ConditionalWorld::Forward,
            FULL_DOMAIN,
        )
        .unwrap();
        propose(
            &mut episode,
            "c0",
            CandidatePolicy::Single {
                operation: OperationId::A,
            },
        );
        let receipt = probe(&mut episode, "c0", 32);
        assert!(matches!(
            episode
                .step(Action::Accept {
                    candidate_id: "c0".to_owned(),
                })
                .event,
            ActionEvent::CandidateAccepted { .. }
        ));
        assert!(matches!(
            episode
                .step(Action::Finalize {
                    candidate_id: "c0".to_owned(),
                })
                .event,
            ActionEvent::Finalized { .. }
        ));
        let report = episode.selected_candidate_benefit_offline().unwrap();
        let confirmed = report
            .workloads
            .iter()
            .find(|row| row.scale == 32)
            .unwrap()
            .policy_cpu_work_operations
            .unwrap();
        if (receipt.objective_cost as u64) != confirmed {
            found_distinct_sample = true;
        }
        assert_eq!(report.workloads.len(), 9);
        assert!(report.cpu_probe_work_units.unwrap() > 0);
    }
    assert!(
        found_distinct_sample,
        "confirmation reused every probe sample"
    );
}

#[test]
fn noisy_probes_can_repeat_and_sequence_actions_are_rejected() {
    let mut noisy = make_conditional_episode(
        Split::Train,
        55,
        0,
        budget(),
        ConditionalFamily::NoisyComplementary,
        cra_general::conditional_env::ConditionalWorld::Forward,
        FULL_DOMAIN,
    )
    .unwrap();
    assert!(noisy.observe().legal_operations.allow_repeated_probes);
    propose(
        &mut noisy,
        "c0",
        CandidatePolicy::Single {
            operation: OperationId::A,
        },
    );
    let samples: Vec<_> = (0..4)
        .map(|_| probe(&mut noisy, "c0", 64).objective_cost)
        .collect();
    assert!(
        samples.windows(2).any(|pair| pair[0] != pair[1]),
        "{samples:?}"
    );

    let mut incompatible = make_conditional_episode(
        Split::Train,
        55,
        0,
        budget(),
        ConditionalFamily::Complementary,
        cra_general::conditional_env::ConditionalWorld::Forward,
        FULL_DOMAIN,
    )
    .unwrap();
    assert!(
        incompatible
            .observe()
            .legal_operations
            .supported_policies
            .contains(&cra_general::cognitive_probe::PolicyForm::ByScale)
    );
    assert!(
        incompatible
            .observe()
            .legal_operations
            .operations
            .iter()
            .all(|operation| !operation.can_run_in_sequence)
    );
    let result = incompatible.step(Action::Propose {
        candidate: Candidate {
            id: "c0".into(),
            policy: CandidatePolicy::Sequence {
                first: OperationId::A,
                second: OperationId::B,
            },
            parents: Vec::new(),
        },
    });
    assert_eq!(
        result.event,
        ActionEvent::Invalid {
            code: cra_general::cognitive_probe::InvalidActionCode::InvalidPolicy,
        }
    );
}
