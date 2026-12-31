use cra_general::cognitive_probe::{
    Action, ActionEvent, Candidate, CandidatePolicy, CandidateStatus, EvaluationFailure,
    OperationId, ProbeBudget, ScaleDomain, Split, make_episode, make_episode_with_scale_domain,
};

fn budget(max_actions: u32, max_probes: u32, action_cost: f64, probe_cost: f64) -> ProbeBudget {
    ProbeBudget {
        max_actions,
        max_probes,
        action_cost,
        probe_cost,
    }
}

fn single(id: &str, operation: OperationId) -> Candidate {
    Candidate {
        id: id.to_owned(),
        policy: CandidatePolicy::Single { operation },
        parents: Vec::new(),
    }
}

fn propose(episode: &mut cra_general::cognitive_probe::Episode, candidate: Candidate) {
    let outcome = episode.step(Action::Propose { candidate });
    assert!(matches!(
        outcome.event,
        ActionEvent::CandidateProposed { .. }
    ));
}

fn probe(
    episode: &mut cra_general::cognitive_probe::Episode,
    candidate_id: &str,
    scale: u32,
) -> f64 {
    let outcome = episode.step(Action::Probe {
        candidate_id: candidate_id.to_owned(),
        scale,
    });
    assert!(matches!(outcome.event, ActionEvent::ProbeObserved { .. }));
    outcome
        .observation
        .probe_feedback
        .last()
        .expect("one probe receipt")
        .objective_cost
}

fn accept_and_finalize(episode: &mut cra_general::cognitive_probe::Episode, candidate_id: &str) {
    assert!(matches!(
        episode
            .step(Action::Accept {
                candidate_id: candidate_id.to_owned(),
            })
            .event,
        ActionEvent::CandidateAccepted { .. }
    ));
    assert!(matches!(
        episode
            .step(Action::Finalize {
                candidate_id: candidate_id.to_owned(),
            })
            .event,
        ActionEvent::Finalized { .. }
    ));
}

fn candidate_score<'a>(
    evaluation: &'a cra_general::cognitive_probe::Evaluation,
    id: &str,
) -> &'a cra_general::cognitive_probe::CandidateAssessment {
    evaluation
        .candidates
        .iter()
        .find(|candidate| candidate.candidate_id == id)
        .expect("candidate was recorded")
}

#[test]
fn public_observation_is_bounded_and_invalid_duplicate_calls_cost_budget() {
    let mut episode = make_episode(Split::Train, 13, 0, budget(8, 2, 0.1, 0.3)).unwrap();
    let initial = serde_json::to_value(episode.observe()).unwrap();
    let object = initial.as_object().expect("observation object");
    assert_eq!(object.len(), 3);
    assert!(object.contains_key("budget"));
    assert!(object.contains_key("legal_operations"));
    assert!(object.contains_key("probe_feedback"));
    for hidden_key in ["family", "split", "curve", "oracle", "best_fixed"] {
        assert!(!initial.to_string().contains(hidden_key));
    }

    propose(&mut episode, single("c0", OperationId::A));
    let premature_accept = episode.step(Action::Accept {
        candidate_id: "c0".to_owned(),
    });
    assert!(matches!(
        premature_accept.event,
        ActionEvent::Invalid { .. }
    ));
    let scale = episode.observe().legal_operations.scale_domain.min;
    probe(&mut episode, "c0", scale);
    let duplicate = episode.step(Action::Probe {
        candidate_id: "c0".to_owned(),
        scale,
    });
    assert!(matches!(duplicate.event, ActionEvent::Duplicate { .. }));
    assert_eq!(
        episode.candidate_status("c0"),
        Some(CandidateStatus::ProbedNotConfirmed)
    );
    assert_eq!(episode.observe().probe_feedback.len(), 1);
    assert!(
        episode.evaluate_final().is_err(),
        "final results stay sealed until termination"
    );
    assert!(episode.selected_outcome().is_err());

    accept_and_finalize(&mut episode, "c0");
    let selected = episode.selected_outcome().unwrap();
    let evaluation = episode.evaluate_final().unwrap();
    assert_eq!(selected.failure, evaluation.failure);
    assert_eq!(
        selected.policy_objective.to_bits(),
        evaluation.policy_objective.to_bits()
    );
    assert_eq!(
        selected.objective_with_interaction_cost.to_bits(),
        evaluation.end_to_end_objective.to_bits()
    );
    assert_eq!(evaluation.invalid_actions, 1);
    assert_eq!(evaluation.duplicate_actions, 1);
    assert_eq!(evaluation.actions_used, 6);
    assert_eq!(evaluation.probes_used, 2);
    assert!((evaluation.interaction_cost - 1.2).abs() < 1e-12);
}

#[test]
fn weak_unverified_components_can_be_composed_into_a_better_sequence() {
    let mut episode = make_episode_with_scale_domain(
        Split::Train,
        42,
        1,
        budget(16, 4, 0.0, 0.0),
        ScaleDomain { min: 1, max: 32 },
    )
    .unwrap();
    propose(&mut episode, single("c0", OperationId::A));
    propose(&mut episode, single("c1", OperationId::B));
    propose(&mut episode, single("c2", OperationId::C));
    probe(&mut episode, "c0", 8);
    probe(&mut episode, "c1", 8);
    probe(&mut episode, "c2", 8);

    let wrong_lineage = episode.step(Action::Propose {
        candidate: Candidate {
            id: "c3".to_owned(),
            policy: CandidatePolicy::Sequence {
                first: OperationId::A,
                second: OperationId::B,
            },
            parents: vec!["c1".to_owned(), "c0".to_owned()],
        },
    });
    assert!(matches!(wrong_lineage.event, ActionEvent::Invalid { .. }));

    propose(
        &mut episode,
        Candidate {
            id: "c4".to_owned(),
            policy: CandidatePolicy::Sequence {
                first: OperationId::A,
                second: OperationId::B,
            },
            parents: vec!["c0".to_owned(), "c1".to_owned()],
        },
    );
    propose(
        &mut episode,
        Candidate {
            id: "c5".to_owned(),
            policy: CandidatePolicy::Sequence {
                first: OperationId::B,
                second: OperationId::A,
            },
            parents: vec!["c1".to_owned(), "c0".to_owned()],
        },
    );
    probe(&mut episode, "c4", 8);
    accept_and_finalize(&mut episode, "c4");
    let evaluation = episode.evaluate_final().unwrap();

    let a = candidate_score(&evaluation, "c0");
    let b = candidate_score(&evaluation, "c1");
    let baseline = candidate_score(&evaluation, "c2");
    let composed = candidate_score(&evaluation, "c4");
    let reversed = candidate_score(&evaluation, "c5");
    assert!(a.improvement_over_best_fixed < 0.0);
    assert!(b.improvement_over_best_fixed < 0.0);
    assert!(
        composed.improvement_over_best_fixed > 0.0,
        "composed={composed:?}; baseline={baseline:?}; eval={evaluation:?}"
    );
    assert!(reversed.policy_objective > baseline.policy_objective);
    assert_eq!(a.status, CandidateStatus::ProbedNotConfirmed);
    assert_eq!(b.status, CandidateStatus::ProbedNotConfirmed);
    assert_eq!(composed.status, CandidateStatus::ConfirmedOnObservedProbes);
    assert!(
        evaluation.invalid_actions >= 1,
        "bad parent order is counted"
    );
}

#[test]
fn scale_conditioned_handoff_can_win_but_high_switch_cost_can_erase_it() {
    let mut positive = make_episode_with_scale_domain(
        Split::Train,
        42,
        2,
        budget(12, 2, 0.0, 0.0),
        ScaleDomain { min: 1, max: 32 },
    )
    .unwrap();
    propose(&mut positive, single("c0", OperationId::C));
    propose(&mut positive, single("c1", OperationId::A));
    propose(&mut positive, single("c2", OperationId::B));
    propose(
        &mut positive,
        Candidate {
            id: "c3".to_owned(),
            policy: CandidatePolicy::ByScaleSequence {
                threshold: 16,
                single: OperationId::C,
                first: OperationId::A,
                second: OperationId::B,
                sequence_below: false,
            },
            parents: vec!["c0".to_owned(), "c1".to_owned(), "c2".to_owned()],
        },
    );
    probe(&mut positive, "c3", 1);
    probe(&mut positive, "c3", 32);
    accept_and_finalize(&mut positive, "c3");
    let positive_eval = positive.evaluate_final().unwrap();
    assert!(
        positive_eval.improvement_over_best_fixed > 0.0,
        "positive eval={positive_eval:?}"
    );
    assert!(positive_eval.handoff_cost_paid > 0.0);
    assert!(positive_eval.workloads.iter().any(|row| row.scale < 16));
    assert!(positive_eval.workloads.iter().any(|row| row.scale >= 16));

    let mut costly = make_episode_with_scale_domain(
        Split::Dev,
        7,
        1,
        budget(12, 3, 0.0, 0.0),
        ScaleDomain { min: 1, max: 64 },
    )
    .unwrap();
    propose(
        &mut costly,
        Candidate {
            id: "c0".to_owned(),
            policy: CandidatePolicy::ByScale {
                threshold: 32,
                below: OperationId::A,
                at_or_above: OperationId::B,
            },
            parents: Vec::new(),
        },
    );
    propose(&mut costly, single("c1", OperationId::A));
    propose(&mut costly, single("c2", OperationId::B));
    propose(
        &mut costly,
        Candidate {
            id: "c3".to_owned(),
            policy: CandidatePolicy::Sequence {
                first: OperationId::A,
                second: OperationId::B,
            },
            parents: vec!["c1".to_owned(), "c2".to_owned()],
        },
    );
    probe(&mut costly, "c0", 1);
    probe(&mut costly, "c0", 64);
    probe(&mut costly, "c3", 32);
    accept_and_finalize(&mut costly, "c0");
    let costly_eval = costly.evaluate_final().unwrap();
    assert!(costly_eval.improvement_over_best_fixed < 0.0);
    assert!(costly_eval.switch_cost_paid > 0.0);
    assert!(
        candidate_score(&costly_eval, "c3").policy_objective > costly_eval.best_fixed_objective
    );
}

#[test]
fn one_probe_can_mislead_but_cannot_reveal_final_evaluation_sample() {
    let mut episode = make_episode_with_scale_domain(
        Split::HeldOut,
        7,
        1,
        budget(10, 2, 0.0, 0.0),
        ScaleDomain { min: 1, max: 32 },
    )
    .unwrap();
    propose(&mut episode, single("c0", OperationId::A));
    propose(&mut episode, single("c1", OperationId::B));
    let a_at_one = probe(&mut episode, "c0", 1);
    let b_at_one = probe(&mut episode, "c1", 1);
    assert!(a_at_one < b_at_one, "the single probe point favors A");
    let observed = serde_json::to_value(episode.observe()).unwrap();
    for hidden_key in ["family", "split", "oracle", "evaluation_scales", "curve"] {
        assert!(!observed.to_string().contains(hidden_key));
    }
    accept_and_finalize(&mut episode, "c0");
    let evaluation = episode.evaluate_final().unwrap();
    let selected = candidate_score(&evaluation, "c0");
    assert!(selected.policy_objective > evaluation.best_fixed_objective);
    assert_eq!(evaluation.false_accepts, 1);
    let final_at_one = evaluation
        .workloads
        .iter()
        .find(|row| row.scale == 1)
        .unwrap()
        .policy_objective;
    assert!((a_at_one - final_at_one).abs() > 1e-9);
}

#[test]
fn held_out_conditional_sequence_uses_seeded_valid_order_and_failure_runs_are_scored() {
    for (seed, first, second) in [
        (42, OperationId::A, OperationId::B),
        (43, OperationId::B, OperationId::A),
    ] {
        let mut episode = make_episode_with_scale_domain(
            Split::HeldOut,
            seed,
            2,
            budget(12, 2, 0.0, 0.0),
            ScaleDomain { min: 1, max: 64 },
        )
        .unwrap();
        propose(&mut episode, single("c0", OperationId::C));
        propose(&mut episode, single("c1", first));
        propose(&mut episode, single("c2", second));
        propose(
            &mut episode,
            Candidate {
                id: "c3".to_owned(),
                policy: CandidatePolicy::ByScaleSequence {
                    threshold: 48,
                    single: OperationId::C,
                    first,
                    second,
                    sequence_below: false,
                },
                parents: vec!["c0".to_owned(), "c1".to_owned(), "c2".to_owned()],
            },
        );
        probe(&mut episode, "c3", 1);
        probe(&mut episode, "c3", 64);
        accept_and_finalize(&mut episode, "c3");
        let evaluation = episode.evaluate_final().unwrap();
        assert!(
            evaluation.improvement_over_best_fixed > 0.0,
            "heldout seed={seed}, eval={evaluation:?}"
        );
        assert_eq!(evaluation.failure, None);
    }

    let mut stopped = make_episode(Split::Train, 1, 0, budget(4, 2, 0.25, 0.5)).unwrap();
    stopped.step(Action::Stop);
    let stopped_eval = stopped.evaluate_final().unwrap();
    assert_eq!(
        stopped_eval.failure,
        Some(EvaluationFailure::StoppedWithoutFinal)
    );
    assert!(stopped_eval.policy_objective.is_finite());
    assert_eq!(stopped_eval.actions_used, 1);

    let mut context_exhausted = make_episode(Split::Train, 1, 0, budget(4, 2, 0.25, 0.5)).unwrap();
    let abort = context_exhausted.abort();
    assert!(matches!(abort.event, ActionEvent::HarnessAborted));
    let aborted_eval = context_exhausted.evaluate_final().unwrap();
    assert_eq!(
        aborted_eval.failure,
        Some(EvaluationFailure::ContextExhausted)
    );
    assert_eq!(aborted_eval.actions_used, 0);
    assert_eq!(aborted_eval.interaction_cost, 0.0);

    let mut exhausted = make_episode(Split::Train, 1, 0, budget(1, 2, 0.25, 0.5)).unwrap();
    propose(&mut exhausted, single("c0", OperationId::A));
    let exhausted_eval = exhausted.evaluate_final().unwrap();
    assert_eq!(
        exhausted_eval.failure,
        Some(EvaluationFailure::ActionBudgetExhausted)
    );
    assert_eq!(exhausted_eval.actions_used, 1);
    assert_eq!(exhausted_eval.interaction_cost, 0.25);
}

#[test]
fn split_is_not_inferable_from_the_initial_scale_domain() {
    let probe_budget = budget(8, 2, 0.0, 0.0);
    let train = make_episode(Split::Train, 99, 3, probe_budget).unwrap();
    let dev = make_episode(Split::Dev, 99, 3, probe_budget).unwrap();
    let heldout = make_episode(Split::HeldOut, 99, 3, probe_budget).unwrap();
    assert_eq!(train.observe(), dev.observe());
    assert_eq!(train.observe(), heldout.observe());
}

#[test]
fn selected_outcome_keeps_failure_penalty_without_needing_a_policy_or_oracle() {
    let mut episode = make_episode(Split::Train, 41, 0, budget(2, 1, 0.2, 0.4)).unwrap();
    episode.step(Action::Stop);
    let selected = episode.selected_outcome().unwrap();
    let full = episode.evaluate_final().unwrap();
    assert_eq!(
        selected.failure,
        Some(EvaluationFailure::StoppedWithoutFinal)
    );
    assert_eq!(
        selected.policy_objective.to_bits(),
        full.policy_objective.to_bits()
    );
    assert_eq!(
        selected.objective_with_interaction_cost.to_bits(),
        full.end_to_end_objective.to_bits()
    );
}

#[test]
fn offline_candidate_benefit_compares_only_selected_policy_to_supported_singles() {
    let mut episode = make_episode_with_scale_domain(
        Split::HeldOut,
        197,
        0,
        budget(10, 2, 0.01, 0.1),
        ScaleDomain { min: 1, max: 32 },
    )
    .unwrap();
    assert!(episode.selected_candidate_benefit_offline().is_err());

    propose(&mut episode, single("c0", OperationId::A));
    propose(&mut episode, single("c1", OperationId::B));
    propose(&mut episode, single("c2", OperationId::C));
    propose(
        &mut episode,
        Candidate {
            id: "c3".to_owned(),
            policy: CandidatePolicy::ByScale {
                threshold: 16,
                below: OperationId::A,
                at_or_above: OperationId::B,
            },
            parents: vec!["c0".to_owned(), "c1".to_owned()],
        },
    );
    probe(&mut episode, "c3", 1);
    accept_and_finalize(&mut episode, "c3");

    let benefit = episode.selected_candidate_benefit_offline().unwrap();
    let full = episode.evaluate_final().unwrap();
    assert_eq!(benefit.failure, None);
    assert_eq!(benefit.selected_candidate_id.as_deref(), Some("c3"));
    assert!(benefit.selected_is_composite.unwrap());
    assert_eq!(
        benefit.supported_single_operations,
        vec![OperationId::A, OperationId::B, OperationId::C]
    );
    assert!(benefit.best_single_operation.is_some());
    assert_eq!(
        benefit.selected_policy_objective.unwrap().to_bits(),
        full.policy_objective.to_bits()
    );
    assert_eq!(
        benefit.best_single_objective.unwrap().to_bits(),
        full.best_fixed_objective.to_bits()
    );
    assert!((benefit.interaction_cost - 0.17).abs() < 1e-12);
    assert_eq!(
        benefit.selected_total_objective.unwrap().to_bits(),
        full.end_to_end_objective.to_bits()
    );
    assert_eq!(
        benefit.improvement_over_best_single.unwrap().to_bits(),
        (full.best_fixed_objective - full.policy_objective).to_bits()
    );
    assert_eq!(
        benefit.net_improvement_over_best_single.unwrap().to_bits(),
        full.net_improvement_over_best_fixed.to_bits()
    );
}

#[test]
fn offline_candidate_benefit_keeps_failures_separate_from_objective_quality() {
    let mut episode = make_episode(Split::Train, 41, 0, budget(2, 1, 0.2, 0.4)).unwrap();
    episode.step(Action::Stop);

    let benefit = episode.selected_candidate_benefit_offline().unwrap();
    assert_eq!(
        benefit.failure,
        Some(EvaluationFailure::StoppedWithoutFinal)
    );
    assert_eq!(benefit.selected_candidate_id, None);
    assert_eq!(benefit.selected_policy_objective, None);
    assert_eq!(benefit.best_single_objective, None);
    assert_eq!(benefit.improvement_over_best_single, None);
    assert_eq!(benefit.interaction_cost, 0.2);
}
