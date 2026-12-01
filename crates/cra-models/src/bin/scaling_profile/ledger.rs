use cra_models::Config;
use serde::Serialize;
use serde_json::json;

use super::counts::{Count, Stages, product, sum};
use super::{Options, Result};

const F32: u64 = 4;
const BF16: u64 = 2;
const U32: u64 = 4;
const U8: u64 = 1;

#[derive(Clone, Copy)]
struct Shape {
    rows: u64,
    prefix_cells: u64,
    pair_cells_cap: u64,
    width: u64,
    ffn: u64,
    vocab: u64,
    heads: u64,
    head_width: u64,
    slot_width: u64,
    relation: u64,
    slots: u64,
    rounds: u64,
    shortlist: u64,
}

impl Shape {
    fn new(cfg: Config, batch: u64) -> Result<Self> {
        let n = cfg.context as u64;
        let heads = cfg.heads as u64;
        let width = cfg.width as u64;
        let shortlist = cfg.shortlist as u64;
        let records = (1..=n).try_fold(0, |acc, prefix| {
            let depth = prefix.min(shortlist);
            // Minimum intersection of two same-depth shortlists within this prefix.
            let overlap = product(&[2, depth])?.saturating_sub(prefix);
            let legal = product(&[depth, depth])?
                .checked_sub(overlap)
                .ok_or_else(|| "invalid shortlist overlap".to_owned())?;
            sum(&[acc, legal.min(cfg.pair_cap as u64)])
        })?;
        Ok(Self {
            rows: product(&[batch, n])?,
            prefix_cells: product(&[batch, n, sum(&[n, 1])?])? / 2,
            pair_cells_cap: product(&[batch, records])?,
            width,
            ffn: cfg.ffn as u64,
            vocab: cfg.vocab as u64,
            heads,
            head_width: width / heads,
            slot_width: cfg.slot_width as u64,
            relation: cfg.relation as u64,
            slots: cfg.slots as u64,
            rounds: cfg.rounds as u64,
            shortlist,
        })
    }
}

#[derive(Serialize)]
struct Persistent {
    fp32_master_weights: u64,
    fp32_gradient_accumulator: u64,
    fp32_adamw_first_moment: u64,
    fp32_adamw_second_moment: u64,
    bf16_shadow_weights_if_enabled_separate_storage: u64,
    fp32_only_subtotal: u64,
    fp32_plus_bf16_shadow_subtotal: u64,
}

impl Persistent {
    fn new(count: Count) -> Result<Self> {
        let fp32_tensor = product(&[count.total, F32])?;
        let shadow = product(&[count.total, BF16])?;
        let fp32_only_subtotal = product(&[4, fp32_tensor])?;
        Ok(Self {
            fp32_master_weights: fp32_tensor,
            fp32_gradient_accumulator: fp32_tensor,
            fp32_adamw_first_moment: fp32_tensor,
            fp32_adamw_second_moment: fp32_tensor,
            bf16_shadow_weights_if_enabled_separate_storage: shadow,
            fp32_only_subtotal,
            fp32_plus_bf16_shadow_subtotal: sum(&[fp32_only_subtotal, shadow])?,
        })
    }
}

#[derive(Serialize)]
struct Tokens {
    token_rows_per_microbatch: u64,
    token_rows_per_update: u64,
    next_token_targets_per_update_if_unpadded_single_segment: u64,
    token_ids_u32: u64,
    segment_ids_u32: u64,
    target_ids_u32: u64,
    valid_and_loss_masks_u8: u64,
    subtotal: u64,
}

impl Tokens {
    fn new(shape: Shape, cfg: Config, batch: u64, grad_accum: u64) -> Result<Self> {
        let ids = product(&[shape.rows, U32])?;
        let masks = product(&[shape.rows, 2, U8])?;
        let supervised_per_sample = (cfg.context as u64)
            .checked_sub(1)
            .ok_or_else(|| "zero context".to_owned())?;
        Ok(Self {
            token_rows_per_microbatch: shape.rows,
            token_rows_per_update: product(&[shape.rows, grad_accum])?,
            next_token_targets_per_update_if_unpadded_single_segment: product(&[
                batch,
                grad_accum,
                supervised_per_sample,
            ])?,
            token_ids_u32: ids,
            segment_ids_u32: ids,
            target_ids_u32: ids,
            valid_and_loss_masks_u8: masks,
            subtotal: sum(&[ids, ids, ids, masks])?,
        })
    }
}

#[derive(Serialize)]
struct Saved {
    residual_rmsnorm_states_and_statistics: u64,
    qkv_and_attention_outputs: u64,
    swiglu_intermediates: u64,
    dense_causal_scores_and_weights: u64,
    cra_projected_endpoints: u64,
    cra_causal_scores_weights_and_source_indices: u64,
    cra_initial_round_and_pooling_states: u64,
    cra_retained_pair_ids_scores_weights_features_and_values_at_cap: u64,
    lm_logits_fp32: u64,
    subtotal: u64,
}

impl Saved {
    fn new(s: Shape, stages: Stages) -> Result<Self> {
        let exec = stages.block_executions;
        let cra = stages.cra_executions;
        // Allow six D-wide vectors and two RMS stats per execution; final input,
        // output and statistics are separate. These are chosen envelopes, not a trace.
        let residual_rows = sum(&[
            product(&[exec, sum(&[product(&[6, s.width])?, 2])?])?,
            product(&[2, s.width])?,
            1,
        ])?;
        let residual_rmsnorm_states_and_statistics = product(&[F32, s.rows, residual_rows])?;
        let qkv_and_attention_outputs = product(&[F32, s.rows, exec, s.width, 5])?;
        let swiglu_intermediates = product(&[F32, s.rows, exec, s.ffn, 4])?;
        let dense_causal_scores_and_weights =
            product(&[2, F32, s.prefix_cells, s.heads, stages.dense_executions])?;
        let cra_projected_endpoints = product(&[2, F32, s.rows, cra, s.heads, s.relation])?;
        let cra_causal_scores_weights_and_source_indices = product(&[
            sum(&[F32, F32, U32])?,
            s.prefix_cells,
            cra,
            s.heads,
            s.slots,
            s.rounds,
        ])?;
        let round_state = sum(&[
            product(&[4, s.slot_width])?,
            product(&[4, s.head_width])?,
            s.relation,
            3,
        ])?;
        let slot_state = sum(&[
            product(&[s.rounds, round_state])?,
            product(&[3, s.slot_width])?,
            s.head_width,
            1,
        ])?;
        let cra_initial_round_and_pooling_states =
            product(&[F32, s.rows, cra, s.heads, s.slots, slot_state])?;
        let per_pair = sum(&[
            product(&[2, U32])?,
            product(&[F32, sum(&[2, s.relation, s.head_width])?])?,
        ])?;
        let cra_retained_pair_ids_scores_weights_features_and_values_at_cap =
            product(&[per_pair, s.pair_cells_cap, cra, s.heads, s.slots, s.rounds])?;
        let lm_logits_fp32 = product(&[F32, s.rows, s.vocab])?;
        let subtotal = sum(&[
            residual_rmsnorm_states_and_statistics,
            qkv_and_attention_outputs,
            swiglu_intermediates,
            dense_causal_scores_and_weights,
            cra_projected_endpoints,
            cra_causal_scores_weights_and_source_indices,
            cra_initial_round_and_pooling_states,
            cra_retained_pair_ids_scores_weights_features_and_values_at_cap,
            lm_logits_fp32,
        ])?;
        Ok(Self {
            residual_rmsnorm_states_and_statistics,
            qkv_and_attention_outputs,
            swiglu_intermediates,
            dense_causal_scores_and_weights,
            cra_projected_endpoints,
            cra_causal_scores_weights_and_source_indices,
            cra_initial_round_and_pooling_states,
            cra_retained_pair_ids_scores_weights_features_and_values_at_cap,
            lm_logits_fp32,
            subtotal,
        })
    }
}

#[derive(Serialize)]
struct Workspace {
    fp32_transient_parameter_gradients: u64,
    fp32_logit_adjoint: u64,
    fp32_hidden_and_ffn_adjoints: u64,
    dense_prefix_adjoint_one_stage: u64,
    cra_prefix_adjoint_one_stage: u64,
    cra_endpoint_and_shortlist_scratch_one_stage: u64,
    reused_attention_scratch_max: u64,
    subtotal: u64,
}

impl Workspace {
    fn new(s: Shape, count: Count, stages: Stages) -> Result<Self> {
        let fp32_transient_parameter_gradients = product(&[F32, count.total])?;
        let fp32_logit_adjoint = product(&[F32, s.rows, s.vocab])?;
        let fp32_hidden_and_ffn_adjoints = product(&[
            F32,
            s.rows,
            sum(&[product(&[3, s.width])?, product(&[3, s.ffn])?])?,
        ])?;
        let dense_prefix_adjoint_one_stage = product(&[
            u64::from(stages.dense_executions > 0),
            F32,
            s.prefix_cells,
            s.heads,
            2,
        ])?;
        let cra_stage = u64::from(stages.cra_executions > 0);
        let cra_prefix_adjoint_one_stage = product(&[
            cra_stage,
            F32,
            s.prefix_cells,
            s.heads,
            s.slots,
            s.rounds,
            2,
        ])?;
        // Budget two endpoint rank arrays plus two shortlists per slot-round for one stage.
        let endpoint_scores = product(&[2, s.prefix_cells, sum(&[F32, U32])?])?;
        let shortlists = product(&[2, U32, s.rows, s.shortlist])?;
        let cra_endpoint_and_shortlist_scratch_one_stage = product(&[
            cra_stage,
            s.heads,
            s.slots,
            s.rounds,
            sum(&[endpoint_scores, shortlists])?,
        ])?;
        let cra_scratch = sum(&[
            cra_prefix_adjoint_one_stage,
            cra_endpoint_and_shortlist_scratch_one_stage,
        ])?;
        let reused_attention_scratch_max = dense_prefix_adjoint_one_stage.max(cra_scratch);
        let subtotal = sum(&[
            fp32_transient_parameter_gradients,
            fp32_logit_adjoint,
            fp32_hidden_and_ffn_adjoints,
            reused_attention_scratch_max,
        ])?;
        Ok(Self {
            fp32_transient_parameter_gradients,
            fp32_logit_adjoint,
            fp32_hidden_and_ffn_adjoints,
            dense_prefix_adjoint_one_stage,
            cra_prefix_adjoint_one_stage,
            cra_endpoint_and_shortlist_scratch_one_stage,
            reused_attention_scratch_max,
            subtotal,
        })
    }
}

#[derive(Serialize)]
struct ModeTotals {
    fp32_only: u64,
    fp32_plus_bf16_shadow: u64,
}

#[derive(Serialize)]
pub(super) struct Memory {
    persistent_bytes: Persistent,
    token_payload: Tokens,
    saved_activation_budget_bytes: Saved,
    workspace_budget_bytes: Workspace,
    modeled_persistent_plus_token_payload_lower_bound_bytes: ModeTotals,
    static_budgeted_subtotal_bytes_not_peak: ModeTotals,
}

impl Memory {
    pub(super) fn new(cfg: Config, count: Count, stages: Stages, opts: &Options) -> Result<Self> {
        let batch = opts.batch as u64;
        let shape = Shape::new(cfg, batch)?;
        let persistent = Persistent::new(count)?;
        let tokens = Tokens::new(shape, cfg, batch, opts.grad_accum as u64)?;
        let saved = Saved::new(shape, stages)?;
        let workspace = Workspace::new(shape, count, stages)?;
        let lower_bound = ModeTotals {
            fp32_only: sum(&[persistent.fp32_only_subtotal, tokens.subtotal])?,
            fp32_plus_bf16_shadow: sum(&[
                persistent.fp32_plus_bf16_shadow_subtotal,
                tokens.subtotal,
            ])?,
        };
        let static_subtotal = ModeTotals {
            fp32_only: sum(&[lower_bound.fp32_only, saved.subtotal, workspace.subtotal])?,
            fp32_plus_bf16_shadow: sum(&[
                lower_bound.fp32_plus_bf16_shadow,
                saved.subtotal,
                workspace.subtotal,
            ])?,
        };
        Ok(Self {
            persistent_bytes: persistent,
            token_payload: tokens,
            saved_activation_budget_bytes: saved,
            workspace_budget_bytes: workspace,
            modeled_persistent_plus_token_payload_lower_bound_bytes: lower_bound,
            static_budgeted_subtotal_bytes_not_peak: static_subtotal,
        })
    }
}

#[derive(Serialize)]
pub(super) struct Work {
    standard_qkv_and_output_projection_macs: u64,
    swiglu_projection_macs: u64,
    tied_lm_head_projection_macs: u64,
    projection_mac_subtotal_excluding_cra_specific_projections: u64,
    dense_prefix_positions_per_head_query_summed: u64,
    cra_prefix_positions_per_head_slot_round_summed: u64,
    cra_role_ranking_endpoint_score_count: u64,
    cra_retained_pair_count_upper_bound: u64,
}

impl Work {
    pub(super) fn new(cfg: Config, stages: Stages, batch: u64) -> Result<Self> {
        let s = Shape::new(cfg, batch)?;
        let standard = product(&[4, s.rows, stages.block_executions, s.width, s.width])?;
        let swiglu = product(&[3, s.rows, stages.block_executions, s.width, s.ffn])?;
        let lm_head = product(&[s.rows, s.width, s.vocab])?;
        let dense = product(&[s.prefix_cells, s.heads, stages.dense_executions])?;
        let cra = product(&[
            s.prefix_cells,
            s.heads,
            stages.cra_executions,
            s.slots,
            s.rounds,
        ])?;
        let pairs = product(&[
            s.pair_cells_cap,
            s.heads,
            stages.cra_executions,
            s.slots,
            s.rounds,
        ])?;
        Ok(Self {
            standard_qkv_and_output_projection_macs: standard,
            swiglu_projection_macs: swiglu,
            tied_lm_head_projection_macs: lm_head,
            projection_mac_subtotal_excluding_cra_specific_projections: sum(&[
                standard, swiglu, lm_head,
            ])?,
            dense_prefix_positions_per_head_query_summed: dense,
            cra_prefix_positions_per_head_slot_round_summed: cra,
            cra_role_ranking_endpoint_score_count: product(&[2, cra])?,
            cra_retained_pair_count_upper_bound: pairs,
        })
    }
}

pub(super) fn accounting_notes() -> serde_json::Value {
    json!({
        "units": "bytes unless labeled rows, targets, scores, positions, pairs or MACs",
        "batch_geometry": "One unpadded segment of full context per sample; maximizes legal prefix cells for fixed batch/context. Packed or padded execution and supervision may differ. Context 1 has zero next-token targets.",
        "persistent": "FP32 master weights, gradient accumulator and both FP32 AdamW moments are distinct. Optional full BF16 weight shadow adds 2 bytes per parameter, does not alias the master, and is not a claim about an implemented mixed-precision schedule.",
        "accumulation": "Sequential microbatches immediately run backward into one shared FP32 accumulator. Only one microbatch's token/activation payload is live; grad_accum scales rows and targets per update, not retained storage.",
        "activation_budget": "Illustrative conservative materialization: no checkpointing, fusion or buffer reuse among saved fields; FP32 activations even with BF16 shadow. All executions (including L0 repeats) retain states. Store two triangular arrays for dense scores/weights, analogous per-head/slot/round CRA arrays plus source indices, round states, retained pairs at their legal cap and full FP32 logits.",
        "workspace_budget": "One separate full FP32 transient parameter gradient, full logit adjoint, hidden and FFN adjoints; takes the larger of dense and CRA scratch under a single-stage scheduling assumption. Does not bound actual backend scratch.",
        "lower_bound_scope": "Persistent plus one token microbatch is a tensor-payload floor only for this storage and residency policy, not a lower bound for differently sharded, offloaded or fused implementations. Static subtotal includes the modeled floor and selected materialized activation/workspace budgets; it is not a peak bound, fit guarantee, or measurement.",
        "unbudgeted": [
            "Implementation-specific forward/backward tape, tiling, kernel library scratch, precision casts/FP32 selection copies beyond the named buffers, optimizer-step/clipping scratch and updates",
            "Alignment, padded tile shapes, memory pool fragmentation, runtime/graph metadata, allocator overhead, communication buffers, staging/prefetch, checkpoint copies and host/data-loader memory",
            "Actual activation lifetime, implementation-specific recomputation/fusion/offload, device VRAM, elapsed time, power and utilization"
        ],
        "forward_work": "Projection MAC subtotal only: no CRA-specific projections or relation/attention contractions, sorting, softmax, elementwise, backward or optimizer work. Prefix counters are work-shape counts, not MACs/FLOPs. With fixed heads/slots/rounds, a full unpadded segment visits n(n+1)/2 prefix positions; CRA additionally scores both endpoint roles over each legal prefix and the reference sorts each role. Shortlist/pair caps do not make full prefix scanning linear.",
        "no_cost_extrapolation": "No full-device measurements; no throughput, pricing, runtime, power or training-cost extrapolation."
    })
}
