use cra_general::config::LmConfig;
use cra_general::lm::{CandidateMemoryEvent, CandidateMemoryPlan, GeneralCraLm, TokenBatch};
use cra_general::policy_gradient::{masked_log_probability, masked_probabilities};
use cra_general::tensor::Tensor;
use cra_general::weights::init_lm;

fn fixture() -> (GeneralCraLm, Vec<i64>, CandidateMemoryPlan) {
    let config = LmConfig::new(128, 4, 2, 2, 16).unwrap();
    let model = GeneralCraLm::new(config, init_lm(&config, 812)).unwrap();
    let token_ids = vec![1, 4, 16, 28, 6, 7, 8];
    let mut reads = vec![Vec::new(); token_ids.len()];
    reads[5] = vec![0, 1];
    let mut scores = vec![false; token_ids.len()];
    scores[5] = true;
    let mut events = vec![None; token_ids.len()];
    events[2] = Some(CandidateMemoryEvent::Proposed {
        candidate_id: 0,
        parent_ids: Vec::new(),
    });
    events[3] = Some(CandidateMemoryEvent::Proposed {
        candidate_id: 1,
        parent_ids: Vec::new(),
    });
    events[4] = Some(CandidateMemoryEvent::ProbeObserved { candidate_id: 0 });
    let plan = CandidateMemoryPlan::new(
        token_ids.clone(),
        vec![50, 51, 52],
        0,
        reads,
        scores,
        events,
    )
    .unwrap();
    (model, token_ids, plan)
}

fn combined_loss(model: &GeneralCraLm, token_ids: &[i64], plan: &CandidateMemoryPlan) -> f64 {
    let batch = TokenBatch::from_i64(vec![1, token_ids.len()], token_ids.to_vec(), None).unwrap();
    let forward = model
        .forward_low_memory_with_candidate_memory(&batch, std::slice::from_ref(plan), None)
        .unwrap();
    let vocab = model.config().vocab_size;
    let logits = &forward.logits().data()[5 * vocab..6 * vocab];
    let candidate_scores = forward.value("candidate_memory.candidate_scores").unwrap();
    let score_row = &candidate_scores.data()[5 * 3..5 * 3 + 3];
    -masked_log_probability(logits, &[50, 51], 51, 1.0).unwrap()
        - masked_log_probability(score_row, &[0, 1], 1, 1.0).unwrap()
}

#[test]
fn output_and_existing_candidate_score_seeds_match_combined_finite_difference() {
    let (model, token_ids, plan) = fixture();
    let batch = TokenBatch::from_i64(vec![1, token_ids.len()], token_ids.clone(), None).unwrap();
    let forward = model
        .forward_low_memory_with_candidate_memory(&batch, std::slice::from_ref(&plan), None)
        .unwrap();
    let vocab = model.config().vocab_size;
    let logits = &forward.logits().data()[5 * vocab..6 * vocab];
    let output_probabilities = masked_probabilities(logits, &[50, 51], 1.0).unwrap();
    let mut output_cotangent = vec![0.0; token_ids.len() * vocab];
    output_cotangent[5 * vocab + 50] = output_probabilities[0];
    output_cotangent[5 * vocab + 51] = output_probabilities[1] - 1.0;
    let output_cotangent =
        Tensor::from_vec(vec![1, token_ids.len(), vocab], output_cotangent).unwrap();

    let scores = forward.value("candidate_memory.candidate_scores").unwrap();
    let score_row = &scores.data()[5 * 3..5 * 3 + 3];
    let auxiliary_probabilities = masked_probabilities(score_row, &[0, 1], 1.0).unwrap();
    let mut auxiliary_cotangent = vec![0.0; scores.numel()];
    auxiliary_cotangent[5 * 3] = auxiliary_probabilities[0];
    auxiliary_cotangent[5 * 3 + 1] = auxiliary_probabilities[1] - 1.0;
    let auxiliary_cotangent =
        Tensor::from_vec(scores.shape().to_vec(), auxiliary_cotangent).unwrap();

    let gradients = forward
        .backward_with_named_cotangents(
            &output_cotangent,
            &[("candidate_memory.candidate_scores", &auxiliary_cotangent)],
        )
        .unwrap();
    let parameter_name = "core.write_delta.weight";
    let analytic = gradients.params()[parameter_name][0];
    let epsilon = 1e-6;
    let perturb = |direction: f64| {
        let mut weights = model.weights().clone();
        weights.tensor_mut(parameter_name).unwrap().data_mut()[0] += direction * epsilon;
        GeneralCraLm::new(model.config().clone(), weights).unwrap()
    };
    let numeric = (combined_loss(&perturb(1.0), &token_ids, &plan)
        - combined_loss(&perturb(-1.0), &token_ids, &plan))
        / (2.0 * epsilon);
    assert!(
        analytic.abs() > 1e-8,
        "auxiliary path did not reach slot writes"
    );
    assert!(
        (analytic - numeric).abs() < 1e-6,
        "combined analytic gradient={analytic}, numeric={numeric}"
    );
}
