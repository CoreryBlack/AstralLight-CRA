use std::collections::BTreeSet;

use cra_models::Decoder;
use serde_json::Value;

use super::*;

fn options(args: &[&str]) -> Options {
    Options::parse(args.iter().map(|s| (*s).to_owned()))
        .unwrap()
        .unwrap()
}

fn model<'a>(profile: &'a Value, comparison: &str, arm: &str) -> &'a Value {
    profile[comparison]["models"]
        .as_array()
        .unwrap()
        .iter()
        .find(|row| row["arm"] == arm)
        .unwrap()
}

#[test]
fn archived_s4_tensor_stages_and_formula_agree() {
    let report = report(&options(&["--profile", "S4", "--context", "1024"])).unwrap();
    let profile = &report["profiles"][0];
    let archives = [
        (
            "same_backbone",
            include_str!(
                "../../../../../experiments/verification/forward/three-arm-cpu-v1/model-inventory.json"
            ),
        ),
        (
            "ffn_only_parameter_control",
            include_str!(
                "../../../../../experiments/verification/forward/three-arm-parameter-control-cpu-v1/parameter-control.json"
            ),
        ),
    ];
    for (comparison, archive) in archives {
        let archive: Value = serde_json::from_str(archive).unwrap();
        for archived in archive["models"].as_array().unwrap() {
            let row = model(profile, comparison, archived["arm"].as_str().unwrap());
            let tensors = archived["tensors"].as_array().unwrap();
            let unique: BTreeSet<_> = tensors
                .iter()
                .map(|t| t["name"].as_str().unwrap())
                .collect();
            assert_eq!(unique.len(), tensors.len());
            assert!(unique.contains("embedding.weight"));
            let inventory_total: u64 = tensors
                .iter()
                .map(|t| t["elements"].as_u64().unwrap())
                .sum();
            assert_eq!(archived["parameter_count"], inventory_total);
            assert_eq!(row["unique_trainable_parameters"]["total"], inventory_total);
            assert_eq!(
                row["stages"]["block_executions"],
                archived["stages"].as_array().unwrap().len()
            );
            let cfg = archived.get("config").unwrap_or(&archive["config"]);
            assert_eq!(&row["config"], cfg);
        }
    }
    assert_eq!(
        profile["ffn_only_parameter_control"]["status"],
        "parameter_matched_within_tolerance"
    );
    assert_eq!(
        model(profile, "ffn_only_parameter_control", "C0")["config"]["ffn"],
        1_344
    );
}

#[test]
fn live_s0_has_unique_owners_and_the_expected_selected_executions() {
    counts::verify_live_fixture().unwrap();
    for arm in Arm::ALL {
        let model = Decoder::new(S0, arm, 42).unwrap();
        let planned = Stages::new(S0, arm).unwrap();
        let tensors = model.tensor_inventory();
        assert_eq!(
            tensors
                .iter()
                .map(|t| t.name.as_str())
                .collect::<BTreeSet<_>>()
                .len(),
            tensors.len()
        );
        let cra: Vec<_> = model
            .stages()
            .iter()
            .filter(|stage| stage.attention == "cra_fixed")
            .map(|stage| stage.block)
            .collect();
        let repeated: Vec<_> = model
            .stages()
            .iter()
            .filter(|stage| stage.execution == 2)
            .map(|stage| stage.block)
            .collect();
        assert_eq!(cra.len() as u64, planned.cra_executions);
        let owners = model
            .stages()
            .iter()
            .map(|s| s.block)
            .collect::<BTreeSet<_>>();
        assert_eq!(owners.len() as u64, planned.unique_block_owners);
        if arm == Arm::Cra {
            assert_eq!(cra, S0.selected);
        } else {
            assert!(cra.is_empty());
        }
        if arm == Arm::Loop {
            assert_eq!(repeated, S0.selected);
        } else {
            assert!(repeated.is_empty());
        }
    }
    let profile = report_profile(PROFILES[0], S0.context, &options(&[])).unwrap();
    assert_eq!(
        profile["ffn_only_parameter_control"]["status"],
        "closest_candidate_outside_tolerance"
    );
}

#[test]
fn all_rungs_and_capacity_targets_are_present() {
    let report = report(&options(&[])).unwrap();
    let profiles = report["profiles"].as_array().unwrap();
    let dimensions: Vec<_> = profiles
        .iter()
        .map(|profile| {
            let cfg = &model(profile, "same_backbone", "T0")["config"];
            (
                profile["profile"].as_str().unwrap(),
                cfg["width"].as_u64().unwrap(),
                cfg["context"].as_u64().unwrap(),
            )
        })
        .collect();
    assert_eq!(
        dimensions,
        [
            ("S0", 8, 9),
            ("S1", 64, 64),
            ("S1", 64, 128),
            ("S2", 128, 128),
            ("S2", 128, 256),
            ("S3", 256, 256),
            ("S3", 256, 512),
            ("S4", 512, 512),
            ("S4", 512, 1024),
            ("15M", 256, 1024),
            ("45M", 512, 1024),
            ("135M", 896, 1024),
        ]
    );
    for profile in &profiles[9..] {
        assert!(
            profile["capacity_target_relative_delta_of_t0_and_l0"]
                .as_f64()
                .unwrap()
                .abs()
                <= 0.02
        );
    }
}

#[test]
fn memory_distinguishes_shadow_and_accumulation_from_live_microbatch() {
    let profile = PROFILES[4];
    let base = report_profile(profile, 512, &options(&["--batch", "2"])).unwrap();
    let accum = report_profile(
        profile,
        512,
        &options(&["--batch", "2", "--grad-accum", "4"]),
    )
    .unwrap();
    let m0 = &model(&base, "same_backbone", "C0")["memory"];
    let m1 = &model(&accum, "same_backbone", "C0")["memory"];
    assert_eq!(m1["token_payload"]["token_rows_per_microbatch"], 1024);
    assert_eq!(m1["token_payload"]["token_rows_per_update"], 4096);
    assert_eq!(
        m1["token_payload"]["next_token_targets_per_update_if_unpadded_single_segment"],
        4088
    );
    assert_eq!(m1["token_payload"]["subtotal"], 14_336);
    assert_eq!(
        m0["saved_activation_budget_bytes"],
        m1["saved_activation_budget_bytes"]
    );
    assert_eq!(
        m0["static_budgeted_subtotal_bytes_not_peak"],
        m1["static_budgeted_subtotal_bytes_not_peak"]
    );
    let p = 48_758_808u64;
    let persistent = &m1["persistent_bytes"];
    assert_eq!(persistent["fp32_master_weights"], 4 * p);
    assert_eq!(persistent["fp32_gradient_accumulator"], 4 * p);
    assert_eq!(persistent["fp32_adamw_first_moment"], 4 * p);
    assert_eq!(persistent["fp32_adamw_second_moment"], 4 * p);
    assert_eq!(
        persistent["bf16_shadow_weights_if_enabled_separate_storage"],
        2 * p
    );
    assert_eq!(persistent["fp32_plus_bf16_shadow_subtotal"], 18 * p);
}

#[test]
fn prefix_work_is_triangular_and_rounds_change_work_not_parameters() {
    let profile = PROFILES[4];
    let base = report_profile(profile, 512, &options(&[])).unwrap();
    let twice_ctx = report_profile(profile, 1024, &options(&[])).unwrap();
    let twice_rounds = report_profile(profile, 512, &options(&["--rounds", "4"])).unwrap();
    for (json, n, rounds) in [
        (&base, 512u64, 2),
        (&twice_ctx, 1024, 2),
        (&twice_rounds, 512, 4),
    ] {
        let c0 = model(json, "same_backbone", "C0");
        assert_eq!(c0["unique_trainable_parameters"]["total"], 48_758_808);
        let work = &c0["analytic_forward_work_per_microbatch"];
        let positions = n * (n + 1) / 2 * 8 * 3 * 3 * rounds;
        assert_eq!(
            work["cra_prefix_positions_per_head_slot_round_summed"],
            positions
        );
        assert_eq!(work["cra_role_ranking_endpoint_score_count"], 2 * positions);
        assert_eq!(
            work["dense_prefix_positions_per_head_query_summed"],
            n * (n + 1) / 2 * 8 * 9
        );
    }
}

#[test]
fn parsing_bounds_and_checked_arithmetic() {
    for args in [
        vec!["--batch", "0"],
        vec!["--batch", "257"],
        vec!["--grad-accum", "1025"],
        vec!["--slots", "17"],
        vec!["--rounds", "9"],
        vec!["--vocab", "1"],
        vec!["--context", "64"],
        vec!["--profile", "S4", "--context", "0"],
        vec!["--profile", "S4", "--context", "1025"],
        vec!["--profile", "missing"],
        vec!["--batch"],
        vec!["--batch", "-1"],
        vec!["--batch", "1", "--batch", "2"],
        vec!["--foo", "1"],
        vec!["--rounds", "18446744073709551616"],
    ] {
        assert!(Options::parse(args.into_iter().map(str::to_owned)).is_err());
    }
    assert!(product(&[u64::MAX, 2]).is_err());
    assert!(counts::sum(&[u64::MAX, 1]).is_err());
    let max = report(&options(&[
        "--profile",
        "135M",
        "--batch",
        "256",
        "--grad-accum",
        "1024",
        "--slots",
        "16",
        "--rounds",
        "8",
        "--vocab",
        "32768",
    ]))
    .unwrap();
    let row = model(&max["profiles"][0], "same_backbone", "C0");
    assert_eq!(row["config"]["slots"], 16);
    assert_eq!(row["config"]["rounds"], 8);
    assert_eq!(
        row["memory"]["token_payload"]["token_rows_per_update"],
        268_435_456
    );
}
