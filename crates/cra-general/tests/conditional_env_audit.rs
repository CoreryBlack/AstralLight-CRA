#[path = "../src/bin/cognitive_probe/codec.rs"]
#[allow(dead_code)]
mod codec;

use cra_general::cognitive_probe::{
    Action, ActionEvent, CONDITIONAL_CPU_PRODUCTION_HORIZON, Candidate, CandidatePolicy,
    OperationId, ProbeBudget, ScaleDomain, Split, StepOutcome, make_episode,
};
use cra_general::conditional_env::{
    ConditionalFamily, ConditionalWorld, make_conditional_episode, make_conditional_pair,
};

const DOMAIN: ScaleDomain = ScaleDomain { min: 1, max: 64 };

fn budget() -> ProbeBudget {
    ProbeBudget {
        max_actions: 15,
        max_probes: 8,
        action_cost: 0.01,
        probe_cost: 0.1,
    }
}

fn propose_single(
    episode: &mut cra_general::cognitive_probe::Episode,
    op: OperationId,
) -> StepOutcome {
    episode.step(Action::Propose {
        candidate: Candidate {
            id: "c0".into(),
            policy: CandidatePolicy::Single { operation: op },
            parents: vec![],
        },
    })
}

fn probe(episode: &mut cra_general::cognitive_probe::Episode, scale: u32) -> StepOutcome {
    episode.step(Action::Probe {
        candidate_id: "c0".into(),
        scale,
    })
}

fn single_cost(
    family: ConditionalFamily,
    world: ConditionalWorld,
    seed: u64,
    scale: u32,
    operation: OperationId,
) -> f64 {
    let mut episode =
        make_conditional_episode(Split::HeldOut, seed, 0, budget(), family, world, DOMAIN).unwrap();
    assert!(matches!(
        propose_single(&mut episode, operation).event,
        ActionEvent::CandidateProposed { .. }
    ));
    let outcome = probe(&mut episode, scale);
    assert!(matches!(outcome.event, ActionEvent::ProbeObserved { .. }));
    outcome
        .observation
        .probe_feedback
        .last()
        .unwrap()
        .objective_cost
}

fn complete_candidate(
    episode: &mut cra_general::cognitive_probe::Episode,
    policy: CandidatePolicy,
    probe_scale: u32,
) -> ActionEvent {
    let proposed = episode.step(Action::Propose {
        candidate: Candidate {
            id: "c0".into(),
            policy,
            parents: vec![],
        },
    });
    if !matches!(proposed.event, ActionEvent::CandidateProposed { .. }) {
        return proposed.event;
    }
    let probed = probe(episode, probe_scale);
    if !matches!(probed.event, ActionEvent::ProbeObserved { .. }) {
        return probed.event;
    }
    let accepted = episode.step(Action::Accept {
        candidate_id: "c0".into(),
    });
    if !matches!(accepted.event, ActionEvent::CandidateAccepted { .. }) {
        return accepted.event;
    }
    episode
        .step(Action::Finalize {
            candidate_id: "c0".into(),
        })
        .event
}

#[test]
fn mirrored_worlds_have_identical_public_tokens_until_an_informative_receipt() {
    let (mut forward, mut reversed) = make_conditional_pair(
        Split::HeldOut,
        73,
        0,
        budget(),
        ConditionalFamily::Complementary,
        DOMAIN,
    )
    .unwrap();
    assert_eq!(forward.observe(), reversed.observe());
    assert_eq!(
        codec::encode_observation(forward.observe()).unwrap(),
        codec::encode_observation(reversed.observe()).unwrap()
    );
    assert_eq!(
        forward
            .observe()
            .legal_operations
            .objective
            .cpu_work_horizon,
        Some(CONDITIONAL_CPU_PRODUCTION_HORIZON)
    );
    assert_eq!(
        forward.observe().legal_operations.evaluation_scales,
        vec![1, 2, 4, 8, 16, 32, 64]
    );
    assert!(forward.observe().legal_operations.allow_repeated_probes);

    let a = propose_single(&mut forward, OperationId::A);
    let b = propose_single(&mut reversed, OperationId::A);
    assert_eq!(a.event, b.event);
    assert_eq!(
        codec::encode_step_outcome(&a, 0).unwrap(),
        codec::encode_step_outcome(&b, 0).unwrap()
    );
    let a = probe(&mut forward, 1);
    let b = probe(&mut reversed, 1);
    assert_eq!(a.event, b.event);
    assert_ne!(
        codec::encode_step_outcome(&a, 0).unwrap(),
        codec::encode_step_outcome(&b, 0).unwrap(),
        "same action and public state should separate only after operation feedback"
    );
}

#[test]
fn first_single_probe_has_no_route_family_or_wall_clock_token_side_channel() {
    let families = [
        ConditionalFamily::Complementary,
        ConditionalFamily::HighRoutingCost,
        ConditionalFamily::NoisyComplementary,
    ];
    let mut initial = None;
    let mut first_probe_tokens = None;
    let mut probe_step = None;
    for family in families {
        let mut episode = make_conditional_episode(
            Split::HeldOut,
            91,
            1,
            budget(),
            family,
            ConditionalWorld::Forward,
            DOMAIN,
        )
        .unwrap();
        let observation = codec::encode_observation(episode.observe()).unwrap();
        if let Some(previous) = &initial {
            assert_eq!(
                &observation, previous,
                "hidden family leaked into initial tokens"
            );
        } else {
            initial = Some(observation);
        }
        let proposed = propose_single(&mut episode, OperationId::A);
        assert!(matches!(
            proposed.event,
            ActionEvent::CandidateProposed { .. }
        ));
        let measured = probe(&mut episode, 1);
        assert!(matches!(measured.event, ActionEvent::ProbeObserved { .. }));
        assert!(measured.observation.probe_feedback[0].cpu_wall_ns.is_some());
        let encoded = codec::encode_step_outcome(&measured, 0).unwrap();
        if let Some(previous) = &first_probe_tokens {
            assert_eq!(
                &encoded, previous,
                "a single operation must not pay for or reveal an unused route profile"
            );
        } else {
            first_probe_tokens = Some(encoded);
        }
        probe_step = Some(measured);
    }

    let mut changed_wall_only = probe_step.unwrap();
    changed_wall_only.observation.probe_feedback[0].cpu_wall_ns = Some(u64::MAX);
    let original_wall_tokens = first_probe_tokens.unwrap();
    assert_eq!(
        codec::encode_step_outcome(&changed_wall_only, 0).unwrap(),
        original_wall_tokens,
        "diagnostic wall time must not enter LM input"
    );
}

#[test]
fn routed_probe_executes_and_exposes_the_high_route_cost() {
    let policy = CandidatePolicy::ByScale {
        threshold: 32,
        below: OperationId::A,
        at_or_above: OperationId::B,
    };
    let mut costs = Vec::new();
    for family in [
        ConditionalFamily::Complementary,
        ConditionalFamily::HighRoutingCost,
    ] {
        let mut episode = make_conditional_episode(
            Split::HeldOut,
            19,
            0,
            budget(),
            family,
            ConditionalWorld::Forward,
            DOMAIN,
        )
        .unwrap();
        let proposed = episode.step(Action::Propose {
            candidate: Candidate {
                id: "c0".into(),
                policy: policy.clone(),
                parents: vec![],
            },
        });
        assert!(matches!(
            proposed.event,
            ActionEvent::CandidateProposed { .. }
        ));
        let measured = probe(&mut episode, 1);
        assert!(matches!(measured.event, ActionEvent::ProbeObserved { .. }));
        costs.push(measured.observation.probe_feedback[0].objective_cost);
    }
    assert!(costs[1] > costs[0] + 16_000.0);
}

#[test]
fn cpu_families_have_the_intended_positive_and_negative_controls() {
    let seed = 0x5eed;
    let low_forward_a = single_cost(
        ConditionalFamily::Complementary,
        ConditionalWorld::Forward,
        seed,
        1,
        OperationId::A,
    );
    let low_forward_b = single_cost(
        ConditionalFamily::Complementary,
        ConditionalWorld::Forward,
        seed,
        1,
        OperationId::B,
    );
    let high_forward_a = single_cost(
        ConditionalFamily::Complementary,
        ConditionalWorld::Forward,
        seed,
        64,
        OperationId::A,
    );
    let high_forward_b = single_cost(
        ConditionalFamily::Complementary,
        ConditionalWorld::Forward,
        seed,
        64,
        OperationId::B,
    );
    assert!(low_forward_a < low_forward_b);
    assert!(high_forward_b < high_forward_a);

    let low_reversed_a = single_cost(
        ConditionalFamily::Complementary,
        ConditionalWorld::Reversed,
        seed,
        1,
        OperationId::A,
    );
    let low_reversed_b = single_cost(
        ConditionalFamily::Complementary,
        ConditionalWorld::Reversed,
        seed,
        1,
        OperationId::B,
    );
    let high_reversed_a = single_cost(
        ConditionalFamily::Complementary,
        ConditionalWorld::Reversed,
        seed,
        64,
        OperationId::A,
    );
    let high_reversed_b = single_cost(
        ConditionalFamily::Complementary,
        ConditionalWorld::Reversed,
        seed,
        64,
        OperationId::B,
    );
    assert!(low_reversed_b < low_reversed_a);
    assert!(high_reversed_a < high_reversed_b);

    for world in [ConditionalWorld::Forward, ConditionalWorld::Reversed] {
        let (low_linear, low_sort) = if world == ConditionalWorld::Forward {
            (OperationId::A, OperationId::B)
        } else {
            (OperationId::B, OperationId::A)
        };
        assert!(
            single_cost(ConditionalFamily::NoComplement, world, seed, 1, low_linear)
                < single_cost(ConditionalFamily::NoComplement, world, seed, 1, low_sort)
        );
        assert!(
            single_cost(ConditionalFamily::NoComplement, world, seed, 64, low_linear)
                < single_cost(ConditionalFamily::NoComplement, world, seed, 64, low_sort)
        );
    }

    let mut complementary = make_conditional_episode(
        Split::HeldOut,
        seed,
        0,
        budget(),
        ConditionalFamily::Complementary,
        ConditionalWorld::Forward,
        DOMAIN,
    )
    .unwrap();
    let mut high_route = make_conditional_episode(
        Split::HeldOut,
        seed,
        0,
        budget(),
        ConditionalFamily::HighRoutingCost,
        ConditionalWorld::Forward,
        DOMAIN,
    )
    .unwrap();
    let policy = CandidatePolicy::ByScale {
        threshold: 32,
        below: OperationId::A,
        at_or_above: OperationId::B,
    };
    assert!(matches!(
        complete_candidate(&mut complementary, policy.clone(), 1),
        ActionEvent::Finalized { .. }
    ));
    assert!(matches!(
        complete_candidate(&mut high_route, policy, 1),
        ActionEvent::Finalized { .. }
    ));
    let complementary_benefit = complementary.selected_candidate_benefit_offline().unwrap();
    let high_route_benefit = high_route.selected_candidate_benefit_offline().unwrap();
    assert!(
        complementary_benefit
            .net_improvement_over_best_single
            .unwrap()
            > 0.0
    );
    assert!(high_route_benefit.net_improvement_over_best_single.unwrap() < 0.0);
}

#[test]
fn sequence_is_uniformly_invalid_and_noisy_repeat_is_actual_remeasurement() {
    for family in [
        ConditionalFamily::Complementary,
        ConditionalFamily::NoComplement,
        ConditionalFamily::HighRoutingCost,
        ConditionalFamily::NoisyComplementary,
    ] {
        let mut episode = make_conditional_episode(
            Split::HeldOut,
            11,
            0,
            budget(),
            family,
            ConditionalWorld::Forward,
            DOMAIN,
        )
        .unwrap();
        let outcome = episode.step(Action::Propose {
            candidate: Candidate {
                id: "c0".into(),
                policy: CandidatePolicy::Sequence {
                    first: OperationId::A,
                    second: OperationId::B,
                },
                parents: vec![],
            },
        });
        assert_eq!(
            outcome.event,
            ActionEvent::Invalid {
                code: cra_general::cognitive_probe::InvalidActionCode::InvalidPolicy
            }
        );
        assert_eq!(
            outcome
                .observation
                .legal_operations
                .supported_policies
                .len(),
            2
        );
    }

    let mut noisy = make_conditional_episode(
        Split::HeldOut,
        43,
        0,
        budget(),
        ConditionalFamily::NoisyComplementary,
        ConditionalWorld::Forward,
        DOMAIN,
    )
    .unwrap();
    assert!(matches!(
        propose_single(&mut noisy, OperationId::A).event,
        ActionEvent::CandidateProposed { .. }
    ));
    let mut measured = Vec::new();
    for _ in 0..6 {
        let outcome = probe(&mut noisy, 32);
        assert!(matches!(outcome.event, ActionEvent::ProbeObserved { .. }));
        measured.push(
            outcome
                .observation
                .probe_feedback
                .last()
                .unwrap()
                .objective_cost,
        );
    }
    assert!(
        measured.windows(2).any(|pair| pair[0] != pair[1]),
        "repeated noisy probes should rerun a different query sample: {measured:?}"
    );
}

#[test]
fn legacy_observation_token_stream_is_unchanged_without_conditional_contract_fields() {
    let episode = make_episode(Split::Train, 7, 0, ProbeBudget::default()).unwrap();
    assert_eq!(
        episode
            .observe()
            .legal_operations
            .objective
            .cpu_work_horizon,
        None
    );
    assert!(!episode.observe().legal_operations.allow_repeated_probes);
    assert!(
        episode
            .observe()
            .legal_operations
            .evaluation_scales
            .is_empty()
    );
    let encoded = codec::encode_observation(episode.observe()).unwrap();
    let mut no_extra_contract = episode.observe().clone();
    no_extra_contract
        .legal_operations
        .objective
        .cpu_work_horizon = None;
    no_extra_contract.legal_operations.allow_repeated_probes = false;
    no_extra_contract.legal_operations.evaluation_scales.clear();
    assert_eq!(
        encoded,
        codec::encode_observation(&no_extra_contract).unwrap()
    );
}
