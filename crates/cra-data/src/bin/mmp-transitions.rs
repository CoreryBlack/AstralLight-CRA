#![forbid(unsafe_code)]

use serde_json::{Value, json};
use std::collections::{BTreeMap, BTreeSet};
use std::fs::{self, File};
use std::io::{BufRead, BufReader, BufWriter, Write};
use std::path::Path;

type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;

fn rows(path: &Path) -> Result<Vec<Value>> {
    let mut out = Vec::new();
    for line in BufReader::new(File::open(path)?).lines() {
        let line = line?;
        if !line.trim().is_empty() {
            out.push(serde_json::from_str(&line)?);
        }
    }
    Ok(out)
}

fn value_text(value: &Value) -> String {
    match (
        value.get("num").and_then(Value::as_i64),
        value.get("den").and_then(Value::as_i64),
    ) {
        (Some(n), Some(d)) if d != 1 => format!("{n}/{d}"),
        (Some(n), _) => n.to_string(),
        _ => value.to_string(),
    }
}

fn derived_nodes(path: &Value) -> Vec<(String, String, String)> {
    path["nodes"]
        .as_array()
        .into_iter()
        .flatten()
        .filter(|node| node["kind"] != "given")
        .map(|node| {
            (
                node["label"].as_str().unwrap_or("").to_string(),
                value_text(&node["value"]),
                node["id"].as_str().unwrap_or("").to_string(),
            )
        })
        .collect()
}

fn primitives(path: &Value) -> BTreeSet<String> {
    path["primitive_ids"]
        .as_array()
        .into_iter()
        .flatten()
        .filter_map(Value::as_str)
        .map(str::to_owned)
        .collect()
}

fn weighted_cost(path: &Value) -> i64 {
    let calls = path["cost"]["primitive_calls"].as_i64().unwrap_or(0);
    let ops = path["cost"]["arithmetic_ops"].as_i64().unwrap_or(0);
    40 * calls + ops
}

fn cost_view(path: &Value) -> Value {
    json!({
        "weighted": weighted_cost(path),
        "primitive_calls": path["cost"]["primitive_calls"],
        "arithmetic_ops": path["cost"]["arithmetic_ops"],
        "dependency_depth": path["cost"]["dependency_depth"],
    })
}

fn givens(problem: &Value) -> Value {
    let values = problem["known"]
        .as_array()
        .into_iter()
        .flatten()
        .map(|known| json!({"label": known["name"], "value": known["value"]}))
        .collect::<Vec<_>>();
    json!({"givens": values, "answer": problem["answer"]})
}

#[allow(clippy::too_many_arguments)]
fn transition(
    id: String,
    kind: &str,
    problem: &Value,
    from: Option<&Value>,
    to: &Value,
    shared: &[(String, String, String, String)],
    base_prefix: usize,
) -> Value {
    let from_prims = from.map(primitives).unwrap_or_default();
    let to_prims = primitives(to);
    let new_primitives = to_prims
        .difference(&from_prims)
        .cloned()
        .collect::<Vec<_>>();
    let abandoned = from
        .map(derived_nodes)
        .unwrap_or_default()
        .into_iter()
        .skip(base_prefix)
        .map(|(label, _, _)| label)
        .collect::<Vec<_>>();
    let retained = shared
        .iter()
        .map(|(label, value, _, _)| json!({"label": label, "value": value}))
        .collect::<Vec<_>>();
    let reused_steps = shared.len() as i64;
    let total = weighted_cost(to);
    let incremental = (total - reused_steps).max(0);
    json!({
        "schema": "cra-mmp-strategy-transition-v1", "transition_id": id, "kind": kind,
        "problem_id": problem["problem_id"], "split": problem["split"],
        "from_path": from.map(|path| path["path_id"].clone()),
        "to_path": to["path_id"],
        "original_state": givens(problem),
        "shared_prefix": shared.iter().map(|(label, value, from_node, to_node)| json!({
            "label": label, "value": value, "from_node": from_node, "to_node": to_node
        })).collect::<Vec<_>>(),
        "shared_prefix_length": reused_steps,
        "retained_conclusions": retained,
        "abandoned_conclusions": abandoned,
        "new_primitives": new_primitives,
        "transition_preconditions": ["same_problem", "same_answer", "to_path_target_reached"],
        "transition_cost": {
            "total_weighted": total, "reused_prefix_steps": reused_steps,
            "incremental_weighted": incremental, "switch_cost": if from.is_some() { 1 } else { 0 },
            "cost_model": {"primitive_calls_weight": 40, "arithmetic_ops_weight": 1}
        },
        "verification": {"status": "UNVERIFIED", "independent": true,
                         "method": "independent replay of shared prefix, retained conclusions and costs"},
    })
}

fn main() -> Result<()> {
    let args = std::env::args().skip(1).collect::<Vec<_>>();
    let [pilot] = args.as_slice() else {
        return Err("usage: mmp-transitions PILOT_DIR".into());
    };
    let pilot = Path::new(pilot);
    let output = pilot.join("strategy-transitions.jsonl");
    if output.exists() {
        return Err("strategy-transitions.jsonl already exists".into());
    }
    let problems = rows(&pilot.join("problem-ir.jsonl"))?;
    let paths = rows(&pilot.join("solution-graphs.jsonl"))?;
    let counterfactuals = rows(&pilot.join("counterfactuals.jsonl"))?;
    let problem_by_id: BTreeMap<String, Value> = problems
        .iter()
        .map(|problem| {
            (
                problem["problem_id"].as_str().unwrap_or("").to_owned(),
                problem.clone(),
            )
        })
        .collect();
    let mut paths_by_problem: BTreeMap<String, Vec<Value>> = BTreeMap::new();
    for path in &paths {
        paths_by_problem
            .entry(path["problem_id"].as_str().unwrap_or("").to_owned())
            .or_default()
            .push(path.clone());
    }
    for values in paths_by_problem.values_mut() {
        values.sort_by_key(|path| path["strategy_id"].as_str().unwrap_or("").to_owned());
    }
    let mut out = BufWriter::new(File::create(&output)?);
    let mut count = 0usize;
    let mut kinds = BTreeMap::<String, usize>::new();
    for (problem_id, values) in &paths_by_problem {
        let problem = problem_by_id
            .get(problem_id)
            .ok_or("path without problem")?;
        for path in values {
            count += 1;
            *kinds.entry("solve".into()).or_default() += 1;
            writeln!(
                out,
                "{}",
                transition(
                    format!("mmp-tr-solve-{count:06}"),
                    "solve",
                    problem,
                    None,
                    path,
                    &[],
                    0,
                )
            )?;
        }
        for (i, from) in values.iter().enumerate() {
            for to in values.iter().skip(i + 1) {
                if from["strategy_cluster"] == to["strategy_cluster"] {
                    continue;
                }
                let from_nodes = derived_nodes(from);
                let to_nodes = derived_nodes(to);
                let mut shared = Vec::new();
                for (index, (label, value, from_node)) in from_nodes.iter().enumerate() {
                    if let Some((to_label, to_value, to_node)) = to_nodes.get(index) {
                        if to_label == label && to_value == value {
                            shared.push((
                                label.clone(),
                                value.clone(),
                                from_node.clone(),
                                to_node.clone(),
                            ));
                        } else {
                            break;
                        }
                    } else {
                        break;
                    }
                }
                count += 1;
                *kinds.entry("full_to_alternative".into()).or_default() += 1;
                writeln!(
                    out,
                    "{}",
                    transition(
                        format!("mmp-tr-full-{count:06}"),
                        "full_to_alternative",
                        problem,
                        Some(from),
                        to,
                        &shared,
                        shared.len(),
                    )
                )?;
                if shared.is_empty() {
                    count += 1;
                    *kinds.entry("no_reusable_prefix".into()).or_default() += 1;
                    writeln!(
                        out,
                        "{}",
                        transition(
                            format!("mmp-tr-noprefix-{count:06}"),
                            "no_reusable_prefix",
                            problem,
                            Some(from),
                            to,
                            &[],
                            0,
                        )
                    )?;
                } else {
                    count += 1;
                    *kinds.entry("prefix_to_alternative".into()).or_default() += 1;
                    writeln!(
                        out,
                        "{}",
                        transition(
                            format!("mmp-tr-prefix-{count:06}"),
                            "prefix_to_alternative",
                            problem,
                            Some(from),
                            to,
                            &shared,
                            shared.len(),
                        )
                    )?;
                }
                count += 1;
                *kinds.entry("cost_comparison".into()).or_default() += 1;
                let a = cost_view(from);
                let b = cost_view(to);
                let vector = |view: &Value| {
                    [
                        view["primitive_calls"].as_i64().unwrap_or(0),
                        view["arithmetic_ops"].as_i64().unwrap_or(0),
                        view["dependency_depth"].as_i64().unwrap_or(0),
                    ]
                };
                let (left, right) = (vector(&a), vector(&b));
                let dominates = |x: &[i64; 3], y: &[i64; 3]| {
                    (0..3).all(|i| x[i] <= y[i]) && (0..3).any(|i| x[i] < y[i])
                };
                let from_dominates = dominates(&left, &right);
                let to_dominates = dominates(&right, &left);
                writeln!(
                    out,
                    "{}",
                    json!({
                        "schema": "cra-mmp-strategy-transition-v1",
                        "transition_id": format!("mmp-tr-cost-{count:06}"), "kind": "cost_comparison",
                        "problem_id": problem_id, "split": problem["split"],
                        "from_path": from["path_id"], "to_path": to["path_id"],
                        "costs": {"from": a, "to": b},
                        "pareto": {
                            "dimensions": ["primitive_calls", "arithmetic_ops", "dependency_depth"],
                            "from_vector": left, "to_vector": right,
                            "from_dominates": from_dominates,
                            "to_dominates": to_dominates,
                            "incomparable": !from_dominates && !to_dominates,
                        },
                        "verification": {"status": "UNVERIFIED", "independent": true},
                    })
                )?;
            }
        }
    }
    // Failed-path transitions derived from counterfactual strategy sensitivity rows.
    for cf in &counterfactuals {
        if cf["kind"] != "strategy_sensitivity" {
            continue;
        }
        let base_id = cf["base_problem"].as_str().unwrap_or("");
        let variant_id = cf["variant_problem"].as_str().unwrap_or("");
        let (Some(base_paths), Some(variant_paths)) = (
            paths_by_problem.get(base_id),
            paths_by_problem.get(variant_id),
        ) else {
            continue;
        };
        let base_clusters: BTreeSet<&str> = base_paths
            .iter()
            .filter_map(|p| p["strategy_cluster"].as_str())
            .collect();
        let variant_clusters: BTreeSet<&str> = variant_paths
            .iter()
            .filter_map(|p| p["strategy_cluster"].as_str())
            .collect();
        let failed_cluster = base_clusters.difference(&variant_clusters).next().copied();
        let alternative = variant_paths.iter().find(|p| {
            p["strategy_cluster"]
                .as_str()
                .is_some_and(|c| variant_clusters.contains(c))
        });
        if let (Some(failed_cluster), Some(alternative)) = (failed_cluster, alternative) {
            let failed_path = base_paths
                .iter()
                .find(|p| p["strategy_cluster"] == failed_cluster);
            let problem = problem_by_id
                .get(variant_id)
                .ok_or("variant problem missing")?;
            count += 1;
            *kinds.entry("failed_to_alternative".into()).or_default() += 1;
            let mut row = transition(
                format!("mmp-tr-failed-{count:06}"),
                "failed_to_alternative",
                problem,
                None,
                alternative,
                &[],
                0,
            );
            row["failed_path"] = json!({
                "path_id": failed_path.map(|p| p["path_id"].clone()),
                "strategy_cluster": failed_cluster,
                "reason": "precondition_violated_under_changed_conditions",
                "source_problem": base_id,
            });
            row["verified_state"] = json!(
                problem["known"]
                    .as_array()
                    .into_iter()
                    .flatten()
                    .map(|known| json!({"label": known["name"], "value": known["value"]}))
                    .collect::<Vec<_>>()
            );
            writeln!(out, "{}", row)?;
        }
    }
    out.flush()?;
    println!(
        "{}",
        json!({"status": "generated", "rows": count, "kinds": kinds})
    );
    fs::metadata(&output)?;
    Ok(())
}
