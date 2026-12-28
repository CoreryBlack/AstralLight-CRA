use std::collections::{BTreeMap, BTreeSet};
use std::env;
use std::fs::{self, File, OpenOptions};
use std::io::{BufRead, BufReader, Write};
use std::path::Path;

use serde_json::{Value, json};
use sha2::{Digest, Sha256};

const DEV_ROWS_PER_FAMILY: usize = 100;
const RESEARCH_ROWS_PER_FAMILY: usize = 167;
const DAG_EDGES: [(&str, &str); 9] = [
    ("S", "V1"),
    ("S", "V2"),
    ("V1", "V3"),
    ("V2", "V3"),
    ("V3", "V4"),
    ("V4", "T"),
    ("V1", "V5"),
    ("V5", "T"),
    ("V2", "V4"),
];

type Edge = (String, String, i64);

struct Rng {
    state: u64,
}

impl Rng {
    fn new(seed: u64) -> Self {
        Self { state: seed }
    }

    fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9e3779b97f4a7c15);
        let mut value = self.state;
        value = (value ^ (value >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
        value = (value ^ (value >> 27)).wrapping_mul(0x94d049bb133111eb);
        value ^ (value >> 31)
    }

    fn range(&mut self, low: i64, high: i64) -> i64 {
        let width = (high - low + 1) as u64;
        low + (self.next_u64() % width) as i64
    }
}

fn digest(value: &Value) -> String {
    let bytes = serde_json::to_vec(value).expect("JSON values serialize");
    format!("{:x}", Sha256::digest(bytes))
}

fn feature_range(values: &[i64], training_min: i64, training_max: i64) -> Value {
    let observed_min = values.iter().copied().min().unwrap_or(0);
    let observed_max = values.iter().copied().max().unwrap_or(0);
    json!({
        "training_min": training_min,
        "training_max": training_max,
        "observed_min": observed_min,
        "observed_max": observed_max,
        "out_of_range": observed_min < training_min || observed_max > training_max
    })
}

#[allow(clippy::too_many_arguments)]
fn row(
    split: &str,
    id: String,
    family: &str,
    stratum: &str,
    prompt: String,
    answer: String,
    answer_kind: &str,
    steps: BTreeMap<String, String>,
    canonical_instance: Value,
    topology: Value,
    range_evidence: BTreeMap<String, Value>,
    numeric_ood: bool,
    numeric_range_shift: bool,
    relation_change: bool,
    role: &str,
    diagnostic_class: &str,
    match_group: &str,
) -> Value {
    let key = digest(&canonical_instance);
    let result = json!({
        "id": id,
        "split": if split == "dev" { "dev-ood" } else { "research" },
        "group": "numeric",
        "stratum": stratum,
        "prompt": prompt,
        "answer": answer,
        "answer_kind": answer_kind,
        "steps": steps,
        "cluster": match_group,
        "structure": {
            "family": family,
            "source_recipe": family,
            "canonical_instance": canonical_instance,
            "canonical_math_key": format!("{family}:{key}"),
            "instance_key": format!("hv2-num-instance-{key}"),
            "topology": topology,
            "training_range_evidence": range_evidence,
            "numeric_ood": numeric_ood,
            "numeric_range_shift": numeric_range_shift,
            "relation_change": relation_change
        },
        "annotations": {
            "eligibility": if numeric_ood { "eligible" } else { "excluded" },
            "role": role,
            "diagnostic_class": diagnostic_class,
            "match_group": match_group,
            "d06_dag_status": if family == "dag" { "PARTIAL" } else { "N/A" }
        }
    });
    result
}

fn row_key(row: &Value) -> String {
    row["structure"]["canonical_math_key"]
        .as_str()
        .expect("row contains canonical math key")
        .to_owned()
}

fn claim_pair(
    seen: &mut BTreeSet<String>,
    forbidden: &BTreeSet<String>,
    first: &Value,
    second: &Value,
) -> bool {
    let first_key = row_key(first);
    let second_key = row_key(second);
    if first_key == second_key
        || seen.contains(&first_key)
        || seen.contains(&second_key)
        || forbidden.contains(&first_key)
        || forbidden.contains(&second_key)
    {
        return false;
    }
    seen.insert(first_key);
    seen.insert(second_key);
    true
}

fn load_forbidden(paths: &[String]) -> Result<BTreeSet<String>, String> {
    let mut keys = BTreeSet::new();
    for path in paths {
        let reader = BufReader::new(
            File::open(path).map_err(|error| format!("cannot open {path}: {error}"))?,
        );
        for line in reader.lines() {
            let line = line.map_err(|error| format!("cannot read {path}: {error}"))?;
            let line = line.trim();
            if line.is_empty() || line.starts_with('#') {
                continue;
            }
            if !line.contains(':') {
                return Err(format!("invalid forbidden key in {path}: {line}"));
            }
            keys.insert(line.to_owned());
        }
    }
    Ok(keys)
}

fn interval_answer(low: i64, high: i64, divisor: i64) -> i64 {
    (low..=high).filter(|value| value % divisor != 0).count() as i64
}

fn interval_pair(
    split: &str,
    index: usize,
    rng: &mut Rng,
    seen: &mut BTreeSet<String>,
    forbidden: &BTreeSet<String>,
) -> (Value, Value) {
    loop {
        let span = rng.range(20, 80);
        let divisor = rng.range(2, 9);
        let (low, high) = if rng.range(0, 1) == 0 {
            let low = rng.range(-110, -41);
            (low, low + span)
        } else {
            let high = rng.range(90, 145);
            (high - span, high)
        };

        let control_low_min = (-40_i64).max(-19 - span);
        let control_low_max = 10_i64.min(89 - span);
        let control_low = rng.range(control_low_min, control_low_max);
        let control_high = control_low + span;
        let match_group = format!("hv2-num-{split}-interval-match-{index:03}");
        let mut extrap_steps = BTreeMap::new();
        extrap_steps.insert(
            "count".to_string(),
            interval_answer(low, high, divisor).to_string(),
        );
        let mut control_steps = BTreeMap::new();
        control_steps.insert(
            "count".to_string(),
            interval_answer(control_low, control_high, divisor).to_string(),
        );
        let extrap = row(
            split,
            format!("hv2-num-{split}-interval-extrapolation-{index:03}"),
            "interval",
            "interval-extrapolation",
            format!(
                "Problem: Count the integers from {low} through {high}, inclusive, that are not divisible by {divisor}."
            ),
            interval_answer(low, high, divisor).to_string(),
            "scalar",
            extrap_steps,
            json!(["interval", [low, high, divisor]]),
            json!({"dimension": 1, "closed_interval": true}),
            BTreeMap::from([
                ("low".into(), feature_range(&[low], -40, 10)),
                ("high".into(), feature_range(&[high], -19, 89)),
                ("divisor".into(), feature_range(&[divisor], 2, 9)),
                ("span".into(), feature_range(&[span], 20, 80)),
            ]),
            true,
            true,
            false,
            "extrapolation",
            "answer-relevant-numeric-range",
            &match_group,
        );
        let control = row(
            split,
            format!("hv2-num-{split}-interval-control-{index:03}"),
            "interval",
            "interval-control",
            format!(
                "Problem: Count the integers from {control_low} through {control_high}, inclusive, that are not divisible by {divisor}."
            ),
            interval_answer(control_low, control_high, divisor).to_string(),
            "scalar",
            control_steps,
            json!(["interval", [control_low, control_high, divisor]]),
            json!({"dimension": 1, "closed_interval": true}),
            BTreeMap::from([
                ("low".into(), feature_range(&[control_low], -40, 10)),
                ("high".into(), feature_range(&[control_high], -19, 89)),
                ("divisor".into(), feature_range(&[divisor], 2, 9)),
                ("span".into(), feature_range(&[span], 20, 80)),
            ]),
            false,
            false,
            false,
            "control",
            "matched-in-range-control",
            &match_group,
        );
        if claim_pair(seen, forbidden, &extrap, &control) {
            return (extrap, control);
        }
    }
}

fn sample_set(rng: &mut Rng, size: usize, low: i64, high: i64) -> Vec<i64> {
    let mut values = BTreeSet::new();
    while values.len() < size {
        values.insert(rng.range(low, high));
    }
    values.into_iter().collect()
}

fn set_text(values: &[i64]) -> String {
    format!(
        "{{{}}}",
        values
            .iter()
            .map(i64::to_string)
            .collect::<Vec<_>>()
            .join(", ")
    )
}

fn set_result(a: &[i64], b: &[i64], operation: &str) -> Vec<i64> {
    let a: BTreeSet<_> = a.iter().copied().collect();
    let b: BTreeSet<_> = b.iter().copied().collect();
    match operation {
        "intersection" => a.intersection(&b).copied().collect(),
        "union" => a.union(&b).copied().collect(),
        _ => a.difference(&b).copied().collect(),
    }
}

fn set_pair(
    split: &str,
    index: usize,
    rng: &mut Rng,
    seen: &mut BTreeSet<String>,
    forbidden: &BTreeSet<String>,
) -> (Value, Value) {
    loop {
        let a_size = rng.range(4, 7) as usize;
        let b_size = rng.range(4, 7) as usize;
        let operation = ["intersection", "union", "difference"][rng.range(0, 2) as usize];
        let a = sample_set(rng, a_size, 16, 35);
        let b = sample_set(rng, b_size, 16, 35);
        let control_a = sample_set(rng, a_size, 1, 15);
        let control_b = sample_set(rng, b_size, 1, 15);
        let output = set_result(&a, &b, operation);
        let control_output = set_result(&control_a, &control_b, operation);
        let match_group = format!("hv2-num-{split}-sets-match-{index:03}");
        let make_steps = |result: &[i64]| {
            BTreeMap::from([
                ("result".into(), set_text(result)),
                ("cardinality".into(), result.len().to_string()),
            ])
        };
        let make_prompt = |left: &[i64], right: &[i64]| {
            format!(
                "Problem: Let A = {} and B = {}. Find the number of elements in A {operation} B.",
                set_text(left),
                set_text(right)
            )
        };
        let extrap = row(
            split,
            format!("hv2-num-{split}-sets-extrapolation-{index:03}"),
            "sets",
            "sets-extrapolation",
            make_prompt(&a, &b),
            output.len().to_string(),
            "scalar",
            make_steps(&output),
            json!(["sets", [operation, a, b]]),
            json!({"set_count": 2, "a_cardinality": a_size, "b_cardinality": b_size}),
            BTreeMap::from([
                (
                    "set_elements".into(),
                    feature_range(&a.iter().chain(&b).copied().collect::<Vec<_>>(), 1, 15),
                ),
                (
                    "set_cardinality".into(),
                    feature_range(&[a_size as i64, b_size as i64], 1, 13),
                ),
                (
                    "result_cardinality".into(),
                    feature_range(&[output.len() as i64], 0, 15),
                ),
            ]),
            true,
            true,
            false,
            "extrapolation",
            "answer-relevant-numeric-range",
            &match_group,
        );
        let control = row(
            split,
            format!("hv2-num-{split}-sets-control-{index:03}"),
            "sets",
            "sets-control",
            make_prompt(&control_a, &control_b),
            control_output.len().to_string(),
            "scalar",
            make_steps(&control_output),
            json!(["sets", [operation, control_a, control_b]]),
            json!({"set_count": 2, "a_cardinality": a_size, "b_cardinality": b_size}),
            BTreeMap::from([
                (
                    "set_elements".into(),
                    feature_range(
                        &control_a
                            .iter()
                            .chain(&control_b)
                            .copied()
                            .collect::<Vec<_>>(),
                        1,
                        15,
                    ),
                ),
                (
                    "set_cardinality".into(),
                    feature_range(&[a_size as i64, b_size as i64], 1, 13),
                ),
                (
                    "result_cardinality".into(),
                    feature_range(&[control_output.len() as i64], 0, 15),
                ),
            ]),
            false,
            false,
            false,
            "control",
            "matched-in-range-control",
            &match_group,
        );
        if claim_pair(seen, forbidden, &extrap, &control) {
            return (extrap, control);
        }
    }
}

type Matrix = [[i64; 2]; 2];
type Vector = [i64; 2];

fn multiply_matrices(left: Matrix, right: Matrix) -> Matrix {
    let mut product = [[0; 2]; 2];
    for row in 0..2 {
        for column in 0..2 {
            product[row][column] = (0..2).map(|i| left[row][i] * right[i][column]).sum();
        }
    }
    product
}

fn multiply_vector(matrix: Matrix, vector: Vector) -> Vector {
    [
        matrix[0][0] * vector[0] + matrix[0][1] * vector[1],
        matrix[1][0] * vector[0] + matrix[1][1] * vector[1],
    ]
}

fn matrix_text(matrix: Matrix) -> String {
    format!(
        "[[{}, {}], [{}, {}]]",
        matrix[0][0], matrix[0][1], matrix[1][0], matrix[1][1]
    )
}

fn vector_text(vector: Vector) -> String {
    format!("({}, {})", vector[0], vector[1])
}

fn matrix_prompt(left: Matrix, right: Matrix, vector: Vector) -> String {
    format!(
        "Problem: Let M = {}, N = {}, and v = {}. Compute (M × N)v.",
        matrix_text(left),
        matrix_text(right),
        vector_text(vector)
    )
}

fn random_matrix(rng: &mut Rng) -> Matrix {
    [
        [rng.range(-6, 6), rng.range(-6, 6)],
        [rng.range(-6, 6), rng.range(-6, 6)],
    ]
}

fn matrix_pair(
    split: &str,
    index: usize,
    rng: &mut Rng,
    seen: &mut BTreeSet<String>,
    forbidden: &BTreeSet<String>,
) -> (Value, Value) {
    loop {
        let mut left = random_matrix(rng);
        let right = random_matrix(rng);
        let vector = [rng.range(-5, 5), rng.range(-5, 5)];
        let row_index = rng.range(0, 1) as usize;
        let column_index = rng.range(0, 1) as usize;
        left[row_index][column_index] = if rng.range(0, 1) == 0 {
            rng.range(-14, -7)
        } else {
            rng.range(7, 14)
        };
        let control_left = random_matrix(rng);
        let control_right = random_matrix(rng);
        let control_vector = [rng.range(-5, 5), rng.range(-5, 5)];
        let product = multiply_matrices(left, right);
        let result = multiply_vector(product, vector);
        let control_product = multiply_matrices(control_left, control_right);
        let control_result = multiply_vector(control_product, control_vector);
        if control_product
            .iter()
            .flatten()
            .any(|value| !(-66..=72).contains(value))
            || control_result
                .iter()
                .any(|value| !(-420..=530).contains(value))
        {
            continue;
        }
        let match_group = format!("hv2-num-{split}-matrix-match-{index:03}");
        let answer = |value: Vector| format!("({}, {})", value[0], value[1]);
        let steps = |product: Matrix, result: Vector| {
            BTreeMap::from([
                ("product".into(), matrix_text(product)),
                ("result".into(), answer(result)),
            ])
        };
        let matrix_values = |a: Matrix, b: Matrix, v: Vector| {
            vec![
                a[0][0], a[0][1], a[1][0], a[1][1], b[0][0], b[0][1], b[1][0], b[1][1], v[0], v[1],
            ]
        };
        let extrap_values = matrix_values(left, right, vector);
        let control_values = matrix_values(control_left, control_right, control_vector);
        let extrap = row(
            split,
            format!("hv2-num-{split}-matrix-extrapolation-{index:03}"),
            "matrix",
            "matrix-extrapolation",
            matrix_prompt(left, right, vector),
            answer(result),
            "pair",
            steps(product, result),
            json!(["matrix", [left, right, vector]]),
            json!({"matrix_shape": [2, 2], "vector_length": 2, "operation": "(M*N)*v"}),
            BTreeMap::from([
                (
                    "matrix_elements".into(),
                    feature_range(&extrap_values[..8], -6, 6),
                ),
                (
                    "vector_elements".into(),
                    feature_range(&extrap_values[8..], -5, 5),
                ),
                (
                    "product_elements".into(),
                    feature_range(
                        &product.iter().flatten().copied().collect::<Vec<_>>(),
                        -66,
                        72,
                    ),
                ),
                (
                    "output_components".into(),
                    feature_range(&result, -420, 530),
                ),
            ]),
            true,
            true,
            false,
            "extrapolation",
            "answer-relevant-numeric-range",
            &match_group,
        );
        let control = row(
            split,
            format!("hv2-num-{split}-matrix-control-{index:03}"),
            "matrix",
            "matrix-control",
            matrix_prompt(control_left, control_right, control_vector),
            answer(control_result),
            "pair",
            steps(control_product, control_result),
            json!(["matrix", [control_left, control_right, control_vector]]),
            json!({"matrix_shape": [2, 2], "vector_length": 2, "operation": "(M*N)*v"}),
            BTreeMap::from([
                (
                    "matrix_elements".into(),
                    feature_range(&control_values[..8], -6, 6),
                ),
                (
                    "vector_elements".into(),
                    feature_range(&control_values[8..], -5, 5),
                ),
                (
                    "product_elements".into(),
                    feature_range(
                        &control_product
                            .iter()
                            .flatten()
                            .copied()
                            .collect::<Vec<_>>(),
                        -66,
                        72,
                    ),
                ),
                (
                    "output_components".into(),
                    feature_range(&control_result, -420, 530),
                ),
            ]),
            false,
            false,
            false,
            "control",
            "matched-in-range-control",
            &match_group,
        );
        if claim_pair(seen, forbidden, &extrap, &control) {
            return (extrap, control);
        }
    }
}

fn make_edges(rng: &mut Rng, low: i64, high: i64) -> Vec<Edge> {
    DAG_EDGES
        .iter()
        .map(|(from, to)| (from.to_string(), to.to_string(), rng.range(low, high)))
        .collect()
}

fn enumerate_paths(
    current: &str,
    target: &str,
    edges: &[Edge],
    cost: i64,
    nodes: &mut Vec<String>,
    paths: &mut Vec<(i64, Vec<String>)>,
) {
    if current == target {
        paths.push((cost, nodes.clone()));
        return;
    }
    for (_from, to, weight) in edges.iter().filter(|(from, _, _)| from == current) {
        nodes.push(to.clone());
        enumerate_paths(to, target, edges, cost + weight, nodes, paths);
        nodes.pop();
    }
}

fn all_paths(edges: &[Edge]) -> Vec<(i64, Vec<String>)> {
    let mut paths = Vec::new();
    enumerate_paths("S", "T", edges, 0, &mut vec!["S".into()], &mut paths);
    paths
}

fn minimum_path(edges: &[Edge]) -> (i64, Vec<String>, bool) {
    let mut paths = all_paths(edges);
    paths.sort_by_key(|(cost, _)| *cost);
    let unique = paths.get(1).is_none_or(|next| next.0 != paths[0].0);
    let (cost, nodes) = paths.remove(0);
    (cost, nodes, unique)
}

fn edge_text(edges: &[Edge]) -> String {
    edges
        .iter()
        .map(|(from, to, weight)| format!("{from} -> {to} ({weight})"))
        .collect::<Vec<_>>()
        .join("\n")
}

fn canonical_edges(edges: &[Edge]) -> Vec<Value> {
    let mut sorted = edges.to_vec();
    sorted.sort_by(|left, right| (&left.0, &left.1).cmp(&(&right.0, &right.1)));
    sorted
        .into_iter()
        .map(|(from, to, weight)| json!([from, to, weight]))
        .collect()
}

#[allow(clippy::too_many_arguments)]
fn dag_row(
    split: &str,
    id: String,
    stratum: &str,
    edges: &[Edge],
    target: &str,
    answer: i64,
    path_nodes: Option<&[String]>,
    role: &str,
    diagnostic_class: &str,
    match_group: &str,
    relation_change: bool,
    numeric_range_shift: bool,
) -> Value {
    let prompt = if target == "route-count" {
        format!(
            "Problem: A directed graph has the weighted edges below. How many distinct directed routes lead from S to T?\nEdges:\n{}",
            edge_text(edges)
        )
    } else {
        format!(
            "Problem: A directed graph has the weighted edges below. Find the minimum total weight of any directed route from S to T.\nEdges:\n{}",
            edge_text(edges)
        )
    };
    let mut steps = BTreeMap::new();
    if target == "route-count" {
        steps.insert("route_count".into(), answer.to_string());
    } else {
        steps.insert("minimum_total_weight".into(), answer.to_string());
    }
    let weights: Vec<i64> = edges.iter().map(|edge| edge.2).collect();
    let mut evidence = BTreeMap::new();
    evidence.insert("edge_weights".into(), feature_range(&weights, 1, 9));
    let canonical = json!(["dag", [target, canonical_edges(edges)]]);
    let mut result = row(
        split,
        id,
        "dag",
        stratum,
        prompt,
        answer.to_string(),
        "scalar",
        steps,
        canonical,
        json!({"node_count": 7, "edge_count": 9, "topology": DAG_EDGES}),
        evidence,
        false,
        numeric_range_shift,
        relation_change,
        role,
        diagnostic_class,
        match_group,
    );
    if let Some(nodes) = path_nodes {
        result["annotations"]["witness_path"] = json!(nodes.join(" -> "));
    }
    result
}

fn dag_pairs(
    split: &str,
    index: usize,
    rng: &mut Rng,
    seen: &mut BTreeSet<String>,
    forbidden: &BTreeSet<String>,
) -> Vec<Value> {
    loop {
        let in_range = make_edges(rng, 1, 9);
        let mut out_range = in_range.clone();
        let changed_index = rng.range(0, 8) as usize;
        out_range[changed_index].2 = rng.range(10, 18);
        let count_group = format!("hv2-num-{split}-dag-route-match-{index:03}");
        let in_route = dag_row(
            split,
            format!("hv2-num-{split}-dag-route-count-control-{index:03}"),
            "dag-route-count-control",
            &in_range,
            "route-count",
            all_paths(&in_range).len() as i64,
            None,
            "answer-invariance-base",
            "route-count-answer-invariance-control",
            &count_group,
            false,
            false,
        );
        let out_route = dag_row(
            split,
            format!("hv2-num-{split}-dag-weight-invariance-control-{index:03}"),
            "dag-weight-invariance-control",
            &out_range,
            "route-count",
            all_paths(&out_range).len() as i64,
            None,
            "answer-preserving-counterfactual",
            "route-count-ood-weight-negative-control",
            &count_group,
            false,
            true,
        );

        let mut result = vec![in_route, out_route];
        if split == "research" {
            let (base_edges, changed_edges, base_cost, changed_cost, base_path, changed_path) = loop {
                let base = make_edges(rng, 1, 5);
                let (base_cost, base_path, unique) = minimum_path(&base);
                if !unique {
                    continue;
                }
                let mut changed = base.clone();
                let path_nodes: BTreeSet<_> = base_path.iter().map(String::as_str).collect();
                let candidates: Vec<usize> = changed
                    .iter()
                    .enumerate()
                    .filter(|(_, (from, to, _))| {
                        path_nodes.contains(from.as_str()) && path_nodes.contains(to.as_str())
                    })
                    .map(|(position, _)| position)
                    .collect();
                let selected = candidates[rng.range(0, candidates.len() as i64 - 1) as usize];
                changed[selected].2 = rng.range(20, 35);
                let (changed_cost, changed_path, _) = minimum_path(&changed);
                if changed_cost != base_cost {
                    break (
                        base,
                        changed,
                        base_cost,
                        changed_cost,
                        base_path,
                        changed_path,
                    );
                }
            };
            let relation_group = format!("hv2-num-{split}-dag-relation-match-{index:03}");
            result.push(dag_row(
                split,
                format!("hv2-num-{split}-dag-relation-in-range-{index:03}"),
                "dag-relation-in-range",
                &base_edges,
                "shortest-path",
                base_cost,
                Some(&base_path),
                "new-relation-in-range-baseline",
                "research-new-relation-range-contrast",
                &relation_group,
                true,
                false,
            ));
            result.push(dag_row(
                split,
                format!("hv2-num-{split}-dag-relation-out-of-range-{index:03}"),
                "dag-relation-out-of-range",
                &changed_edges,
                "shortest-path",
                changed_cost,
                Some(&changed_path),
                "new-relation-range-stress-counterfactual",
                "research-new-relation-range-contrast",
                &relation_group,
                true,
                true,
            ));
        }
        let mut keys = BTreeSet::new();
        let unique = result.iter().all(|candidate| {
            let key = row_key(candidate);
            !seen.contains(&key) && !forbidden.contains(&key) && keys.insert(key)
        });
        if unique {
            seen.extend(keys);
            return result;
        }
    }
}

fn generate(split: &str, seed: u64, forbidden: &BTreeSet<String>) -> Vec<Value> {
    let count = if split == "dev" {
        DEV_ROWS_PER_FAMILY
    } else {
        RESEARCH_ROWS_PER_FAMILY
    };
    let mut rng = Rng::new(seed);
    let mut seen = BTreeSet::new();
    let mut rows = Vec::new();
    for index in 0..count {
        let (extrap, control) = interval_pair(split, index, &mut rng, &mut seen, forbidden);
        rows.extend([extrap, control]);
    }
    for index in 0..count {
        let (extrap, control) = set_pair(split, index, &mut rng, &mut seen, forbidden);
        rows.extend([extrap, control]);
    }
    for index in 0..count {
        let (extrap, control) = matrix_pair(split, index, &mut rng, &mut seen, forbidden);
        rows.extend([extrap, control]);
    }
    for index in 0..count {
        rows.extend(dag_pairs(split, index, &mut rng, &mut seen, forbidden));
    }
    rows
}

fn run() -> Result<(), String> {
    let args: Vec<String> = env::args().skip(1).collect();
    if args.as_slice() == ["--help"] || args.as_slice() == ["-h"] {
        println!(
            "Usage: hv2-numeric <dev|research> <seed> <new-output-jsonl> [--forbid-keys FILE ...]"
        );
        println!("Recommended seeds: dev=2026120403 research=2026120404");
        println!(
            "Each forbid file contains newline-separated canonical_math_key values that must not be generated."
        );
        return Ok(());
    }
    let mut positional = Vec::new();
    let mut forbid_files = Vec::new();
    let mut index = 0;
    while index < args.len() {
        match args[index].as_str() {
            "--forbid-keys" => {
                let path = args
                    .get(index + 1)
                    .ok_or("--forbid-keys requires a file path")?;
                forbid_files.push(path.clone());
                index += 2;
            }
            other if other.starts_with("--") => {
                return Err(format!("unknown argument {other}"));
            }
            _ => {
                positional.push(args[index].clone());
                index += 1;
            }
        }
    }
    if positional.len() != 3 {
        return Err(
            "expected: hv2-numeric <dev|research> <seed> <new-output-jsonl> [--forbid-keys FILE ...]"
                .into(),
        );
    }
    let forbidden = load_forbidden(&forbid_files)?;
    let split = positional[0].as_str();
    if !matches!(split, "dev" | "research") {
        return Err("split must be `dev` or `research`".into());
    }
    let seed = positional[1]
        .parse::<u64>()
        .map_err(|_| "seed must be an unsigned 64-bit integer".to_string())?;
    let output_path = Path::new(&positional[2]);
    if output_path.exists() {
        return Err(format!(
            "refusing to overwrite existing output: {}",
            output_path.display()
        ));
    }

    let rows = generate(split, seed, &forbidden);
    let mut contents = Vec::with_capacity(rows.len() * 800);
    for row in &rows {
        serde_json::to_writer(&mut contents, row).map_err(|error| error.to_string())?;
        contents.push(b'\n');
    }
    let mut file = OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(output_path)
        .map_err(|error| format!("cannot create {}: {error}", output_path.display()))?;
    if let Err(error) = file.write_all(&contents).and_then(|()| file.sync_all()) {
        drop(file);
        let _ = fs::remove_file(output_path);
        return Err(format!(
            "failed writing output; partial file removed: {error}"
        ));
    }

    let eligible = rows
        .iter()
        .filter(|row| row["structure"]["numeric_ood"] == true)
        .count();
    let dag_route_controls = rows
        .iter()
        .filter(|row| {
            row["annotations"]["diagnostic_class"] == "route-count-answer-invariance-control"
        })
        .count();
    let dag_relation_rows = rows
        .iter()
        .filter(|row| {
            row["annotations"]["diagnostic_class"] == "research-new-relation-range-contrast"
        })
        .count();
    println!(
        "{}",
        json!({
            "status": "generated",
            "split": split,
            "seed": seed,
            "output": output_path,
            "rows": rows.len(),
            "eligible_numeric_extrapolations": eligible,
            "dag_route_count_invariance_rows": dag_route_controls,
            "dag_new_relation_rows": dag_relation_rows,
            "d06_dag_status": "PARTIAL"
        })
    );
    Ok(())
}

fn main() {
    if let Err(error) = run() {
        eprintln!("hv2-numeric: {error}");
        std::process::exit(2);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn generation_is_deterministic_and_keeps_dag_out_of_eligible_counts() {
        let first = generate("dev", 2_026_120_403, &BTreeSet::new());
        let second = generate("dev", 2_026_120_403, &BTreeSet::new());
        assert_eq!(first, second);
        assert_eq!(first.len(), DEV_ROWS_PER_FAMILY * 8);
        assert_eq!(
            first
                .iter()
                .filter(|row| row["structure"]["numeric_ood"] == true)
                .count(),
            DEV_ROWS_PER_FAMILY * 3
        );
        assert!(
            first
                .iter()
                .filter(|row| row["structure"]["family"] == "dag")
                .all(|row| row["structure"]["numeric_ood"] == false
                    && row["annotations"]["d06_dag_status"] == "PARTIAL")
        );
    }

    #[test]
    fn research_shortest_path_pairs_change_answer_on_the_same_topology() {
        let rows = generate("research", 2_026_120_404, &BTreeSet::new());
        let mut pairs = BTreeMap::<String, Vec<&Value>>::new();
        for row in &rows {
            if row["annotations"]["diagnostic_class"] == "research-new-relation-range-contrast" {
                pairs
                    .entry(
                        row["annotations"]["match_group"]
                            .as_str()
                            .unwrap()
                            .to_owned(),
                    )
                    .or_default()
                    .push(row);
            }
        }
        assert_eq!(pairs.len(), RESEARCH_ROWS_PER_FAMILY);
        for pair in pairs.values() {
            assert_eq!(pair.len(), 2);
            assert_ne!(pair[0]["answer"], pair[1]["answer"]);
            assert_eq!(
                pair[0]["structure"]["topology"],
                pair[1]["structure"]["topology"]
            );
        }
    }
}
