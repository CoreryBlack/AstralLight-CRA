#![forbid(unsafe_code)]

use std::io::{self, Write};

use cra_models::{Arm, Config};
use serde::Serialize;
use serde_json::json;

#[path = "scaling_profile/counts.rs"]
mod counts;
#[path = "scaling_profile/ledger.rs"]
mod ledger;

use counts::{Count, Stages, product};
use ledger::{Memory, Work};

type Result<T> = std::result::Result<T, String>;
const TOLERANCE_PERCENT: u64 = 2;
const S4: Config = Config::CANDIDATE_45M;
const S0: Config = Config {
    width: 8,
    heads: 2,
    ffn: 16,
    blocks: 4,
    vocab: 29,
    context: 9,
    selected: [1, 2, 4],
    relation: 3,
    slot_width: 4,
    slots: 3,
    shortlist: 3,
    pair_cap: 4,
    rounds: 2,
};

#[derive(Clone, Copy)]
struct Profile {
    id: &'static str,
    backbone: Config,
    contexts: &'static [usize],
    target: Option<u64>,
    ffn_alignment: usize,
}

const fn backbone(width: usize, heads: usize, ffn: usize) -> Config {
    Config {
        width,
        heads,
        ffn,
        ..S4
    }
}

const fn ladder(id: &'static str, backbone: Config, contexts: &'static [usize]) -> Profile {
    Profile {
        id,
        backbone,
        contexts,
        target: None,
        ffn_alignment: 32,
    }
}

const fn capacity(id: &'static str, backbone: Config, target: u64) -> Profile {
    Profile {
        id,
        backbone,
        contexts: &[1024],
        target: Some(target),
        ffn_alignment: 32,
    }
}

const PROFILES: [Profile; 8] = [
    Profile {
        ffn_alignment: 1,
        ..ladder("S0", S0, &[9])
    },
    ladder("S1", backbone(64, 1, 192), &[64, 128]),
    ladder("S2", backbone(128, 2, 384), &[128, 256]),
    ladder("S3", backbone(256, 4, 768), &[256, 512]),
    ladder("S4", S4, &[512, 1024]),
    capacity("15M", backbone(256, 4, 1056), 15_000_000),
    capacity("45M", S4, 45_000_000),
    capacity("135M", backbone(896, 14, 2752), 135_000_000),
];

const HELP: &str = "\
Usage: scaling-profile [--profile all|S0|S1|S2|S3|S4|15M|45M|135M]
                       [--context N] [--batch N] [--grad-accum N]
                       [--slots N] [--rounds N] [--vocab N]
Prints one static planning JSON document to stdout; no files or device jobs.
Defaults to all profiles, both ladder contexts where supplied, and batch/grad-accum 1.
--context 1..1024 requires one named profile; --batch 1..256; --grad-accum 1..1024.
--slots 1..16; --rounds 1..8; --vocab 2..32768 (defaults from each profile).
Slots/rounds overrides apply to C0 in both comparisons; only C0's FFN changes
between comparisons. Other shapes and the selected blocks are not overrideable.\n";

#[derive(Debug, Serialize)]
struct Options {
    profile: String,
    context: Option<usize>,
    batch: usize,
    grad_accum: usize,
    slots: Option<usize>,
    rounds: Option<usize>,
    vocab: Option<usize>,
}

impl Options {
    fn parse(args: impl IntoIterator<Item = String>) -> Result<Option<Self>> {
        let mut opts = Self {
            profile: "all".into(),
            context: None,
            batch: 1,
            grad_accum: 1,
            slots: None,
            rounds: None,
            vocab: None,
        };
        let mut args = args.into_iter();
        let mut seen = std::collections::BTreeSet::new();
        while let Some(flag) = args.next() {
            if flag == "--help" || flag == "-h" {
                return Ok(None);
            }
            if !seen.insert(flag.clone()) {
                return Err(format!("duplicate option: {flag}"));
            }
            let value = args
                .next()
                .ok_or_else(|| format!("missing value for {flag}"))?;
            match flag.as_str() {
                "--profile" if value == "all" || PROFILES.iter().any(|p| p.id == value) => {
                    opts.profile = value;
                }
                "--profile" => return Err(format!("unknown profile: {value}")),
                "--context" => opts.context = Some(bounded(&flag, &value, 1, 1024)?),
                "--batch" => opts.batch = bounded(&flag, &value, 1, 256)?,
                "--grad-accum" => opts.grad_accum = bounded(&flag, &value, 1, 1024)?,
                "--slots" => opts.slots = Some(bounded(&flag, &value, 1, 16)?),
                "--rounds" => opts.rounds = Some(bounded(&flag, &value, 1, 8)?),
                "--vocab" => opts.vocab = Some(bounded(&flag, &value, 2, 32768)?),
                _ => return Err(format!("unknown option: {flag}")),
            }
        }
        if opts.profile == "all" && opts.context.is_some() {
            return Err("--context requires one named --profile".into());
        }
        Ok(Some(opts))
    }
}

fn bounded(flag: &str, input: &str, min: usize, max: usize) -> Result<usize> {
    input
        .parse::<usize>()
        .ok()
        .filter(|n| (min..=max).contains(n))
        .ok_or_else(|| format!("{flag} must be an integer in {min}..={max}"))
}

#[derive(Serialize)]
struct Row {
    arm: Arm,
    config: Config,
    unique_trainable_parameters: Count,
    stages: Stages,
    relative_parameter_delta_vs_t0: f64,
    memory: Memory,
    analytic_forward_work_per_microbatch: Work,
}

fn rows(base: Config, cra: Config, opts: &Options, reference: u64) -> Result<Vec<Row>> {
    Arm::ALL
        .into_iter()
        .map(|arm| {
            let config = if arm == Arm::Cra { cra } else { base };
            let count = Count::new(config, arm)?;
            let stages = Stages::new(config, arm)?;
            Ok(Row {
                arm,
                config,
                unique_trainable_parameters: count,
                stages,
                relative_parameter_delta_vs_t0: relative_delta(count.total, reference),
                memory: Memory::new(config, count, stages, opts)?,
                analytic_forward_work_per_microbatch: Work::new(config, stages, opts.batch as u64)?,
            })
        })
        .collect()
}

fn relative_delta(value: u64, reference: u64) -> f64 {
    (value as f64 - reference as f64) / reference as f64
}

fn closest_ffn(base: Config, reference: u64, alignment: usize) -> Result<Config> {
    let mut closest = None;
    // Search only productive aligned FFNs, no wider than the unchanged backbone.
    // Iterating downward prefers the wider FFN on a tie.
    for ffn in (alignment..=base.ffn)
        .rev()
        .filter(|ffn| ffn % alignment == 0)
    {
        let candidate = Config { ffn, ..base };
        let distance = Count::new(candidate, Arm::Cra)?.total.abs_diff(reference);
        if closest.is_none_or(|(best, _)| distance < best) {
            closest = Some((distance, candidate));
        }
    }
    closest
        .map(|(_, config)| config)
        .ok_or_else(|| "no aligned C0 FFN".into())
}

fn report_profile(profile: Profile, context: usize, opts: &Options) -> Result<serde_json::Value> {
    let base = Config {
        context,
        vocab: opts.vocab.unwrap_or(profile.backbone.vocab),
        ..profile.backbone
    };
    let cra = Config {
        slots: opts.slots.unwrap_or(base.slots),
        rounds: opts.rounds.unwrap_or(base.rounds),
        ..base
    };
    counts::validate(base)?;
    counts::validate(cra)?;
    let t0 = Count::new(base, Arm::Transformer)?.total;
    let narrowed = closest_ffn(cra, t0, profile.ffn_alignment)?;
    let matched_count = Count::new(narrowed, Arm::Cra)?.total;
    let within = product(&[matched_count.abs_diff(t0), 100])? <= product(&[t0, TOLERANCE_PERCENT])?;
    Ok(json!({
        "profile": profile.id,
        "context": context,
        "capacity_target_parameters": profile.target,
        "capacity_target_relative_delta_of_t0_and_l0": profile.target.map(|target| relative_delta(t0, target)),
        "same_backbone": {
            "models": rows(base, cra, opts, t0)?,
        },
        "ffn_only_parameter_control": {
            "status": if within { "parameter_matched_within_tolerance" } else { "closest_candidate_outside_tolerance" },
            "tolerance_percent_vs_t0": TOLERANCE_PERCENT,
            "absolute_parameter_gap_vs_t0": matched_count.abs_diff(t0),
            "c0_ffn_alignment": profile.ffn_alignment,
            "models": rows(base, narrowed, opts, t0)?,
        },
    }))
}

fn report(opts: &Options) -> Result<serde_json::Value> {
    let live = counts::verify_live_fixture()?;
    let archived = counts::verify_s4_pins()?;
    let mut profiles = Vec::new();
    for profile in PROFILES
        .into_iter()
        .filter(|p| opts.profile == "all" || p.id == opts.profile)
    {
        let contexts = opts.context.as_slice();
        let contexts = if contexts.is_empty() {
            profile.contexts
        } else {
            contexts
        };
        for &context in contexts {
            profiles.push(report_profile(profile, context, opts)?);
        }
    }
    Ok(json!({
        "schema_version": 1,
        "status": "static_planning_only",
        "inputs": opts,
        "profile_notes": [
            "S0 is the existing width-8 fixture. S1-S4 and capacity candidates use the S4 selected-layer positions and CRA dimensions; context/vocab overrides are planning choices, not tokenizer or data decisions.",
            "Capacity labels target the default T0/L0 parameter counts; C0 same-backbone and FFN-only controls are separate comparisons. Parameter matching is not compute matching.",
            "L0 executes the selected blocks twice using the same weights; tied embedding and LM head are counted once. Selected layers and CRA operator structure are unchanged by parameter control."
        ],
        "count_validation": { "live_s0": live, "default_s4_archive_pins": archived },
        "accounting": ledger::accounting_notes(),
        "profiles": profiles,
    }))
}

fn main() -> Result<()> {
    let mut output = io::stdout().lock();
    if let Some(opts) = Options::parse(std::env::args().skip(1))? {
        serde_json::to_writer_pretty(&mut output, &report(&opts)?).map_err(|e| e.to_string())?;
        writeln!(output).map_err(|e| e.to_string())?;
    } else {
        write!(output, "{HELP}").map_err(|e| e.to_string())?;
    }
    Ok(())
}

#[cfg(test)]
#[path = "scaling_profile/tests.rs"]
mod tests;
