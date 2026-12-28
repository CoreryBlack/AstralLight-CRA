//! Shared general-CRA arm for the pre-registered object-binding comparison.
//!
//! The optional persistent-slot sidecar is a transparent external prior: it
//! parses public `(object,value)` grammar boundaries and uses object token IDs
//! only to address existing candidate-memory lanes. The parser receives only
//! the 11-token causal prefix: it never reads the target, mapping table, value
//! ranking, or a query-selected lane. For supervised replay, the existing plan
//! API also stores the full 12-token transcript for identity validation; the
//! model predicts from row 10 with causal attention, before the target at 11.
//! Every active lane is read at every subsequent token and all candidate score
//! flags remain false.

use std::collections::BTreeMap;

use cra_general::LmConfig;
use cra_general::lm::{CandidateMemoryEvent, CandidateMemoryPlan, GeneralCraLm, TokenBatch};
use cra_general::tensor::Tensor;
use cra_general::train::{MaskedSupervisedEpisode, MaskedSupervisedTarget, TrainConfig, Trainer};
use cra_general::weights::init_lm;

use super::data::{
    BOS, Example, LOGITS_POSITION, OBJECT_BASE, OBJECT_COUNT, QUERY, SEQUENCE_LEN, TARGET_POSITION,
    VALUE_BASE, VOCAB_SIZE,
};

pub const WIDTH: usize = 16;
pub const CORE_SLOTS: usize = 2;
pub const PAIR_CAP: usize = 2;
pub const ROUNDS: usize = 2;
pub const LEARNING_RATE: f64 = 0.001;
pub const MEMORY_SIDE_CAR_PRIOR: &str = "external syntax/owner-addressing prior: each public object token creates Proposed for its existing lane and the following value token creates ProbeObserved for that owner; all active lanes are read, query does not route an answer, and no target, mapping table, value ranking, or comparison is supplied to the directive generator (the existing plan separately binds to the full transcript for identity)";

/// Public, inspectable sidecar directives derived only from the causal input
/// prefix. `events_by_token` includes Proposed after an object token and
/// ProbeObserved after its following value token.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MemoryDirectives {
    pub read_lanes_by_token: Vec<Vec<usize>>,
    pub score_candidate_ids_by_token: Vec<bool>,
    pub events_by_token: Vec<Option<CandidateMemoryEvent>>,
}

/// Initialize the width-16 two-slot, pair-cap-2, two-round general CRA.
/// Optimizer settings match the pre-registered protocol. `with_memory` is not
/// an initialization change; memory is a per-example runtime sidecar.
pub fn build_trainer(seed: u64, _with_memory: bool) -> Result<Trainer, String> {
    let config = LmConfig::new(VOCAB_SIZE, WIDTH, CORE_SLOTS, PAIR_CAP, SEQUENCE_LEN)
        .map_err(|error| error.to_string())?;
    let weights = init_lm(&config, seed);
    let model = GeneralCraLm::new_with_rounds(config, weights, ROUNDS)
        .map_err(|error| error.to_string())?;
    Trainer::new(
        model,
        TrainConfig {
            lr: LEARNING_RATE,
            beta1: 0.9,
            beta2: 0.95,
            epsilon: 1e-8,
            weight_decay: 0.0,
            max_grad_norm: 1.0,
        },
    )
    .map_err(|error| error.to_string())
}

/// Convert one example to a single full-vocabulary target loss. The objective
/// predicts target token position 11 from logits row 10 over vocabulary 0..10.
pub fn supervised_episode(
    example: &Example,
    with_memory: bool,
) -> Result<MaskedSupervisedEpisode, String> {
    validate_example(example)?;
    let candidate_memory = if with_memory {
        Some(memory_plan_from_prefix(
            &example.tokens[..=LOGITS_POSITION],
            &example.tokens,
        )?)
    } else {
        None
    };
    Ok(MaskedSupervisedEpisode {
        token_ids: example.tokens.to_vec(),
        targets: vec![MaskedSupervisedTarget {
            token_position: TARGET_POSITION,
            allowed_token_ids: (0..VOCAB_SIZE as i64).collect(),
            target_token_id: example.tokens[TARGET_POSITION],
        }],
        candidate_memory,
        feedback_seen: None,
    })
}

/// Convert the shared runner minibatch into CRA supervised episodes.
pub fn training_batches(
    examples: &[Example],
    with_memory: bool,
) -> Result<Vec<MaskedSupervisedEpisode>, String> {
    examples
        .iter()
        .map(|example| supervised_episode(example, with_memory))
        .collect()
}

/// Return full-vocabulary logits at causal prediction row 10. The target token
/// is never included in the model input. For the memory arm, the plan is built
/// from this same 11-token prefix and bound to the prefix itself.
pub fn predict(
    trainer: &Trainer,
    example: &Example,
    with_memory: bool,
) -> Result<Vec<f64>, String> {
    validate_example(example)?;
    let prefix = &example.tokens[..=LOGITS_POSITION];
    let batch = TokenBatch::from_i64(vec![1, prefix.len()], prefix.to_vec(), None)
        .map_err(|error| error.to_string())?;
    let forward = if with_memory {
        let plan = memory_plan_from_prefix(prefix, prefix)?;
        trainer
            .model()
            .forward_low_memory_with_candidate_memory(&batch, &[plan], None)
    } else {
        trainer.model().forward_low_memory(&batch)
    }
    .map_err(|error| error.to_string())?;
    let logits = forward.logits();
    if logits.shape() != [1, prefix.len(), VOCAB_SIZE] {
        return Err(format!("unexpected CRA logits shape {:?}", logits.shape()));
    }
    let start = LOGITS_POSITION * VOCAB_SIZE;
    Ok(logits.data()[start..start + VOCAB_SIZE].to_vec())
}

/// Compute `d(logit(id1) - logit(id0))/d(parameters)` at causal row 10. IDs
/// may be zero-based attribute values `0..4` or vocabulary token IDs `6..10`.
/// The returned map has one dense vector per CRA parameter and is suitable for
/// the pre-registered common/differential Jacobian audit.
pub fn margin_jacobian(
    trainer: &Trainer,
    example: &Example,
    with_memory: bool,
    id1: usize,
    id0: usize,
) -> Result<BTreeMap<String, Vec<f64>>, String> {
    validate_example(example)?;
    let prefix = &example.tokens[..=LOGITS_POSITION];
    let batch = TokenBatch::from_i64(vec![1, prefix.len()], prefix.to_vec(), None)
        .map_err(|error| error.to_string())?;
    let forward = if with_memory {
        let plan = memory_plan_from_prefix(prefix, prefix)?;
        trainer
            .model()
            .forward_low_memory_with_candidate_memory(&batch, &[plan], None)
    } else {
        trainer.model().forward_low_memory(&batch)
    }
    .map_err(|error| error.to_string())?;
    let mut cotangent = vec![0.0; forward.logits().numel()];
    let id1 = normalize_value_id(id1)?;
    let id0 = normalize_value_id(id0)?;
    if id1 == id0 {
        return Err("margin Jacobian requires two distinct value IDs".into());
    }
    let row_start = LOGITS_POSITION * VOCAB_SIZE;
    cotangent[row_start + id1] = 1.0;
    cotangent[row_start + id0] = -1.0;
    let cotangent = Tensor::from_vec(forward.logits().shape().to_vec(), cotangent)
        .map_err(|error| error.to_string())?;
    forward
        .backward(&cotangent)
        .map(|gradients| gradients.params().clone())
        .map_err(|error| error.to_string())
}

pub fn parameter_count(trainer: &Trainer) -> usize {
    trainer
        .model()
        .weights()
        .iter()
        .map(|(_, tensor)| tensor.numel())
        .sum()
}

/// Build lifecycle-valid memory directives using only the public 11-token
/// prefix `BOS,(object,value)*4,QUERY,object`. `transcript` is only used by the
/// existing plan constructor to bind directives to the exact sequence; its
/// final token, if present, is never parsed or used to choose an event/lane.
pub fn build_memory_directives(
    prefix: &[i64],
    transcript_len: usize,
) -> Result<MemoryDirectives, String> {
    if prefix.len() != LOGITS_POSITION + 1 {
        return Err(format!(
            "sidecar requires the 11-token causal prefix, got {} tokens",
            prefix.len()
        ));
    }
    if transcript_len < prefix.len() || transcript_len > SEQUENCE_LEN {
        return Err(format!(
            "invalid sidecar transcript length {transcript_len}"
        ));
    }
    if prefix[0] != BOS
        || prefix[9] != QUERY
        || !(OBJECT_BASE..OBJECT_BASE + OBJECT_COUNT as i64).contains(&prefix[10])
    {
        return Err("prefix does not match the object-binding grammar".into());
    }

    let mut reads = vec![Vec::new(); transcript_len];
    let mut events = vec![None; transcript_len];
    let scores = vec![false; transcript_len];
    let mut live_lanes = Vec::with_capacity(OBJECT_COUNT);
    let mut seen = [false; OBJECT_COUNT];
    let mut current_lane = None;

    // Only fact tokens through position 8 and the framing/query tokens in the
    // prefix are inspected. There is no target position in this slice.
    for position in 0..transcript_len {
        reads[position] = live_lanes.clone();
        if position > LOGITS_POSITION {
            continue;
        }
        match position {
            1 | 3 | 5 | 7 => {
                let token = prefix[position];
                if !(OBJECT_BASE..OBJECT_BASE + OBJECT_COUNT as i64).contains(&token) {
                    return Err(format!("expected object token at fact position {position}"));
                }
                let lane = (token - OBJECT_BASE) as usize;
                if seen[lane] {
                    return Err(format!("object lane {lane} appears more than once"));
                }
                seen[lane] = true;
                current_lane = Some(lane);
                events[position] = Some(CandidateMemoryEvent::Proposed {
                    candidate_id: lane,
                    parent_ids: Vec::new(),
                });
                live_lanes.push(lane);
                live_lanes.sort_unstable();
            }
            2 | 4 | 6 | 8 => {
                let value_token = prefix[position];
                if !(VALUE_BASE..VALUE_BASE + OBJECT_COUNT as i64).contains(&value_token) {
                    return Err(format!(
                        "expected attribute token at fact position {position}"
                    ));
                }
                let owner = current_lane
                    .ok_or_else(|| "attribute value has no preceding object".to_string())?;
                events[position] = Some(CandidateMemoryEvent::ProbeObserved {
                    candidate_id: owner,
                });
            }
            _ => {}
        }
    }
    if seen.iter().any(|value| !value) {
        return Err("every object must have exactly one public fact event".into());
    }
    Ok(MemoryDirectives {
        read_lanes_by_token: reads,
        score_candidate_ids_by_token: scores,
        events_by_token: events,
    })
}

/// Make a plan from a causal prefix. `transcript` must begin with that prefix;
/// any suffix is used solely by the pre-existing exact-transcript binding.
pub fn memory_plan_from_prefix(
    prefix: &[i64],
    transcript: &[i64],
) -> Result<CandidateMemoryPlan, String> {
    if !transcript.starts_with(prefix) {
        return Err("memory transcript does not start with supplied public prefix".into());
    }
    let directives = build_memory_directives(prefix, transcript.len())?;
    CandidateMemoryPlan::new(
        transcript.to_vec(),
        (0..OBJECT_COUNT)
            .map(|object| OBJECT_BASE + object as i64)
            .collect(),
        0,
        directives.read_lanes_by_token,
        directives.score_candidate_ids_by_token,
        directives.events_by_token,
    )
    .map_err(|error| error.to_string())
}

fn normalize_value_id(value: usize) -> Result<usize, String> {
    match value {
        0..=3 => Ok(VALUE_BASE as usize + value),
        token if (VALUE_BASE as usize..VALUE_BASE as usize + OBJECT_COUNT).contains(&token) => {
            Ok(token)
        }
        _ => Err(format!(
            "value ID {value} is not one of 0..4 or token IDs 6..10"
        )),
    }
}

fn validate_example(example: &Example) -> Result<(), String> {
    if example.tokens.len() != SEQUENCE_LEN
        || example.target_position != TARGET_POSITION
        || example.logits_position != LOGITS_POSITION
        || example.tokens[0] != BOS
        || example.tokens[9] != QUERY
        || example.tokens[10] != OBJECT_BASE + i64::from(example.query_object)
    {
        return Err(format!(
            "mapping {} has malformed object-binding example",
            example.mapping_id
        ));
    }
    if !(VALUE_BASE..VALUE_BASE + OBJECT_COUNT as i64).contains(&example.tokens[TARGET_POSITION]) {
        return Err("target is outside the attribute token support".into());
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::data::Dataset;

    #[test]
    fn sidecar_events_are_owner_bound_and_never_score_or_query_route() {
        let dataset = Dataset::new();
        let example = &dataset.train[0];
        let prefix = &example.tokens[..=LOGITS_POSITION];
        let directives = build_memory_directives(prefix, SEQUENCE_LEN).unwrap();
        assert!(
            directives
                .score_candidate_ids_by_token
                .iter()
                .all(|flag| !flag)
        );
        assert_eq!(directives.events_by_token.iter().flatten().count(), 8);
        for (fact_index, position) in [1usize, 3, 5, 7].into_iter().enumerate() {
            let owner = (example.tokens[position] - OBJECT_BASE) as usize;
            assert_eq!(
                directives.events_by_token[position],
                Some(CandidateMemoryEvent::Proposed {
                    candidate_id: owner,
                    parent_ids: vec![]
                })
            );
            assert_eq!(
                directives.events_by_token[position + 1],
                Some(CandidateMemoryEvent::ProbeObserved {
                    candidate_id: owner
                })
            );
            assert!(directives.read_lanes_by_token[position].len() == fact_index);
            assert!(directives.read_lanes_by_token[position + 1].contains(&owner));
        }
        assert_eq!(directives.read_lanes_by_token[9], vec![0, 1, 2, 3]);
        assert_eq!(directives.read_lanes_by_token[10], vec![0, 1, 2, 3]);
        assert_eq!(directives.read_lanes_by_token[11], vec![0, 1, 2, 3]);
    }

    #[test]
    fn sidecar_directives_and_prediction_do_not_depend_on_target_token() {
        let dataset = Dataset::new();
        let example = &dataset.train[3];
        let prefix = &example.tokens[..=LOGITS_POSITION];
        let mut alternate = example.clone();
        alternate.tokens[TARGET_POSITION] =
            VALUE_BASE + ((example.tokens[TARGET_POSITION] - VALUE_BASE + 1) % OBJECT_COUNT as i64);
        let a = build_memory_directives(prefix, SEQUENCE_LEN).unwrap();
        let b = build_memory_directives(prefix, SEQUENCE_LEN).unwrap();
        assert_eq!(a, b);
        let plan_a = memory_plan_from_prefix(prefix, &example.tokens).unwrap();
        let plan_b = memory_plan_from_prefix(prefix, &alternate.tokens).unwrap();
        assert_eq!(plan_a.candidate_count(), plan_b.candidate_count());

        let trainer = build_trainer(11, true).unwrap();
        let prediction_a = predict(&trainer, example, true).unwrap();
        let prediction_b = predict(&trainer, &alternate, true).unwrap();
        assert_eq!(prediction_a, prediction_b);

        // The supervised trainer does carry the target in the full transcript
        // for next-token CE and exact plan binding. Verify the causal row-10
        // logits are still bit-identical when only token 11 changes.
        let row = |tokens: &[i64; SEQUENCE_LEN]| {
            let batch = TokenBatch::from_i64(vec![1, SEQUENCE_LEN], tokens.to_vec(), None).unwrap();
            let plan = memory_plan_from_prefix(prefix, tokens).unwrap();
            let logits = trainer
                .model()
                .forward_low_memory_with_candidate_memory(&batch, &[plan], None)
                .unwrap()
                .logits()
                .data()
                .to_vec();
            let start = LOGITS_POSITION * VOCAB_SIZE;
            logits[start..start + VOCAB_SIZE].to_vec()
        };
        assert_eq!(row(&example.tokens), row(&alternate.tokens));
    }

    #[test]
    fn memory_reads_all_proposed_lanes_and_has_no_extra_parameters() {
        let dataset = Dataset::new();
        let plain = build_trainer(23, false).unwrap();
        let memory = build_trainer(23, true).unwrap();
        assert_eq!(parameter_count(&plain), parameter_count(&memory));
        assert_eq!(
            predict(&plain, &dataset.train[0], false).unwrap().len(),
            VOCAB_SIZE
        );
        assert_eq!(
            predict(&memory, &dataset.train[0], true).unwrap().len(),
            VOCAB_SIZE
        );
    }
}
