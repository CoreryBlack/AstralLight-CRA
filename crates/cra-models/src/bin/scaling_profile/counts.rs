use cra_models::{Arm, Config, Decoder};
use serde::Serialize;

use super::{Result, S0, S4};

pub(super) fn product(values: &[u64]) -> Result<u64> {
    values.iter().try_fold(1u64, |acc, &value| {
        acc.checked_mul(value)
            .ok_or_else(|| "arithmetic product overflow".into())
    })
}

pub(super) fn sum(values: &[u64]) -> Result<u64> {
    values.iter().try_fold(0u64, |acc, &value| {
        acc.checked_add(value)
            .ok_or_else(|| "arithmetic sum overflow".into())
    })
}

// Mirrors the private decoder bounds without allocating any candidate weights.
// The live S0 fixture and archived S4 tests check this static path against real inventories.
pub(super) fn validate(cfg: Config) -> Result<()> {
    if !(1..=1024).contains(&cfg.width)
        || cfg.heads == 0
        || cfg.width % cfg.heads != 0
        || (cfg.width / cfg.heads) % 2 != 0
        || !(1..=4096).contains(&cfg.ffn)
        || !(3..=24).contains(&cfg.blocks)
        || !(2..=32768).contains(&cfg.vocab)
        || !(1..=1024).contains(&cfg.context)
        || cfg.selected[0] == 0
        || cfg.selected[2] > cfg.blocks
        || !cfg.selected.windows(2).all(|pair| pair[0] < pair[1])
        || !(1..=128).contains(&cfg.relation)
        || !(1..=128).contains(&cfg.slot_width)
        || !(1..=16).contains(&cfg.slots)
        || !(1..=32).contains(&cfg.shortlist)
        || !(1..=128).contains(&cfg.pair_cap)
        || !(1..=8).contains(&cfg.rounds)
    {
        return Err("invalid decoder configuration".into());
    }
    Ok(())
}

#[derive(Clone, Copy, Debug, Serialize)]
pub(super) struct Count {
    pub tied_embedding_and_lm_head: u64,
    pub final_norm: u64,
    pub block_norms: u64,
    pub swiglu: u64,
    pub standard_qkv_and_output: u64,
    pub cra_extra: u64,
    pub total: u64,
}

impl Count {
    pub(super) fn new(cfg: Config, arm: Arm) -> Result<Self> {
        validate(cfg)?;
        let d = cfg.width as u64;
        let b = cfg.blocks as u64;
        let heads = cfg.heads as u64;
        let k = d / heads;
        let h = cfg.slot_width as u64;
        let a = cfg.relation as u64;
        let m = cfg.slots as u64;
        let tied_embedding_and_lm_head = product(&[cfg.vocab as u64, d])?;
        let block_norms = product(&[2, b, d])?;
        let swiglu = product(&[3, b, d, cfg.ffn as u64])?;
        let standard_qkv_and_output = product(&[4, b, d, d])?;
        let cra_extra = if arm == Arm::Cra {
            let input_state = sum(&[d, h])?;
            let relation_input = sum(&[product(&[2, k])?, a])?;
            let per_head = sum(&[
                product(&[k, h])?,              // state query
                product(&[h, d])?,              // slot initialization
                product(&[m, h])?,              // slot IDs
                product(&[2, a, k])?,           // two endpoint projections
                product(&[a, input_state])?,    // pair query
                product(&[k, relation_input])?, // pair value
                input_state,
                1,                                       // pair gate and bias
                product(&[h, sum(&[input_state, k])?])?, // write gate
                product(&[h, k])?,
                h, // write delta and write bias
                product(&[h, d])?,
                product(&[h, h])?, // pool input and state
            ])?;
            product(&[cfg.selected.len() as u64, heads, per_head])?
        } else {
            0
        };
        let total = sum(&[
            tied_embedding_and_lm_head,
            d,
            block_norms,
            swiglu,
            standard_qkv_and_output,
            cra_extra,
        ])?;
        Ok(Self {
            tied_embedding_and_lm_head,
            final_norm: d,
            block_norms,
            swiglu,
            standard_qkv_and_output,
            cra_extra,
            total,
        })
    }
}

#[derive(Clone, Copy, Debug, Serialize)]
pub(super) struct Stages {
    pub unique_block_owners: u64,
    pub block_executions: u64,
    pub dense_executions: u64,
    pub cra_executions: u64,
}

impl Stages {
    pub(super) fn new(cfg: Config, arm: Arm) -> Result<Self> {
        let unique_block_owners = cfg.blocks as u64;
        let selected = cfg.selected.len() as u64;
        let cra_executions = if arm == Arm::Cra { selected } else { 0 };
        let repeat = if arm == Arm::Loop { selected } else { 0 };
        let block_executions = sum(&[unique_block_owners, repeat])?;
        let dense_executions = block_executions
            .checked_sub(cra_executions)
            .ok_or_else(|| "invalid number of CRA stages".to_owned())?;
        Ok(Self {
            unique_block_owners,
            block_executions,
            dense_executions,
            cra_executions,
        })
    }
}

#[derive(Serialize)]
pub(super) struct CountCheck {
    arm: Arm,
    formula: u64,
    reference: u64,
    block_executions: u64,
}

fn check(arm: Arm, cfg: Config, reference: u64, block_executions: u64) -> Result<CountCheck> {
    let formula = Count::new(cfg, arm)?.total;
    if formula != reference || Stages::new(cfg, arm)?.block_executions != block_executions {
        return Err(format!(
            "count or stage disagreement for {arm:?} at width {} with FFN {}",
            cfg.width, cfg.ffn
        ));
    }
    Ok(CountCheck {
        arm,
        formula,
        reference,
        block_executions,
    })
}

pub(super) fn verify_live_fixture() -> Result<Vec<CountCheck>> {
    const FIXTURE: [(u64, u64); 3] = [(2_864, 4), (2_864, 7), (4_718, 4)];
    Arm::ALL
        .into_iter()
        .zip(FIXTURE)
        .map(|(arm, (pin, expected_stages))| {
            let live = Decoder::new(S0, arm, 42).map_err(|e| e.to_string())?;
            let scalars = live.parameter_count() as u64;
            if scalars != pin || live.stages().len() as u64 != expected_stages {
                return Err(format!("live S0 fixture drift for {arm:?}"));
            }
            check(arm, S0, scalars, expected_stages)
        })
        .collect()
}

#[derive(Serialize)]
pub(super) struct ArchiveChecks {
    inventory_paths: [&'static str; 2],
    same_backbone: Vec<CountCheck>,
    ffn_only_parameter_control: Vec<CountCheck>,
}

pub(super) fn verify_s4_pins() -> Result<ArchiveChecks> {
    let same_backbone = Arm::ALL
        .into_iter()
        .zip([(45_101_568, 12), (45_101_568, 15), (48_758_808, 12)])
        .map(|(arm, (pin, stages))| check(arm, S4, pin, stages))
        .collect::<Result<_>>()?;
    let mut ffn_only_parameter_control = Arm::ALL[..2]
        .iter()
        .copied()
        .zip([(45_101_568, 12), (45_101_568, 15)])
        .map(|(arm, (pin, stages))| check(arm, S4, pin, stages))
        .collect::<Result<Vec<_>>>()?;
    ffn_only_parameter_control.push(check(Arm::Cra, Config { ffn: 1344, ..S4 }, 45_219_864, 12)?);
    Ok(ArchiveChecks {
        inventory_paths: [
            "experiments/verification/forward/three-arm-cpu-v1/model-inventory.json",
            "experiments/verification/forward/three-arm-parameter-control-cpu-v1/parameter-control.json",
        ],
        same_backbone,
        ffn_only_parameter_control,
    })
}
