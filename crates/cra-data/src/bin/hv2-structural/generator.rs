use std::collections::{BTreeSet, HashMap};

use serde_json::{Value, json};

pub fn generate(split: &str, seed: u64) -> Vec<Value> {
    let binding_clusters = if split == "dev-ood" { 100 } else { 167 };
    let width_clusters = if split == "dev-ood" { 100 } else { 167 };
    let mut rows = Vec::with_capacity(binding_clusters * 3 + width_clusters * 4 + 24);

    for index in 0..binding_clusters {
        rows.extend(binding_cluster(split, seed, index));
    }
    for index in 0..width_clusters {
        rows.extend(width_cluster(split, seed, index));
    }
    rows.extend(role_permutation_pairs(split, seed));
    rows.extend(named_shape_examples(split, seed));
    rows
}

pub fn cluster_count(rows: &[Value], group: &str) -> usize {
    rows.iter()
        .filter(|row| row["group"] == group)
        .filter_map(|row| row["cluster"].as_str())
        .collect::<BTreeSet<_>>()
        .len()
}

fn binding_cluster(split: &str, seed: u64, index: usize) -> Vec<Value> {
    let offset = (seed % 89) as i64;
    let outer_offset = 3 + ((index * 7) % 13) as i64;
    // Reserve disjoint outcome residues for this template, including its +1 counterfactual.
    let split_lane = if split == "dev-ood" { 0 } else { 2 };
    let outer = 24 + index as i64 * 12 + offset / 4 * 4 + split_lane - outer_offset;
    let inner = 41 + index as i64 * 17 + (seed % 73) as i64;
    let inner_offset = 2 + (index % 11) as i64;
    let cluster = format!("{split}-{seed}-binding-{index:04}");
    let variants = [
        ("base", outer, inner),
        ("sensitivity", outer + 1, inner),
        ("invariance", outer, inner + 1),
    ];

    variants
        .into_iter()
        .map(|(variant, selected_outer, selected_inner)| {
            let answer = selected_outer + outer_offset;
            let prompt = format!(
                "Outer scope: x = {selected_outer}. Nested scope shadows it with x = {selected_inner}. In the nested scope, evaluate y = x + {inner_offset}. After leaving that scope, evaluate z = x + {outer_offset}. What is z?"
            );
            let mut specs = vec![
                SpanSpec::new("variable", "x", "outer"),
                SpanSpec::new("outer_value", selected_outer.to_string(), "outer"),
                SpanSpec::new("variable", "x", "inner"),
                SpanSpec::new("inner_value", selected_inner.to_string(), "inner"),
                SpanSpec::new("variable", "x", "inner"),
                SpanSpec::new("inner_offset", inner_offset.to_string(), "nested_expression"),
                SpanSpec::new("variable", "x", "outer"),
                SpanSpec::new("outer_offset", outer_offset.to_string(), "outer_expression"),
            ];
            let annotations = annotations(&prompt, &mut specs, json!({
                "scope_resolution": {
                    "symbol": "x",
                    "occurrence_scopes": ["outer", "inner", "inner", "outer"],
                    "lookup_after_nested_close": "outer"
                }
            }));
            let steps = json!({
                "nested_binding": selected_inner.to_string(),
                "nested_value": (selected_inner + inner_offset).to_string(),
                "outer_binding_after_close": selected_outer.to_string(),
                "result": answer.to_string()
            });
            let structure = json!({
                "canonical_instance": {
                    "family": "lexical-shadow-add",
                    "operator": "add",
                    "operands": [selected_outer, outer_offset],
                    "result": answer
                },
                "math": {
                    "family": "lexical_shadow",
                    "outer_value": selected_outer,
                    "inner_value": selected_inner,
                    "inner_offset": inner_offset,
                    "outer_offset": outer_offset,
                    "result": answer
                },
                "topology": graph_topology(&[
                    json!({"name":"outer", "kind":"const", "value": selected_outer}),
                    json!({"name":"inner", "kind":"const", "value": selected_inner}),
                    json!({"name":"inner_offset", "kind":"const", "value": inner_offset}),
                    json!({"name":"outer_offset", "kind":"const", "value": outer_offset}),
                    json!({"name":"nested", "kind":"op", "op":"add", "inputs":["inner", "inner_offset"]}),
                    json!({"name":"result", "kind":"op", "op":"add", "inputs":["outer", "outer_offset"]}),
                ], "lexical_scope_shadow")
            });
            row(
                (split, "binding", "lexical-shadow-scope-resolution", &cluster, Some(variant)),
                &prompt,
                answer,
                steps,
                structure,
                annotations,
            )
        })
        .collect()
}

fn width_cluster(split: &str, seed: u64, index: usize) -> Vec<Value> {
    let cluster = format!("{split}-{seed}-width-{index:04}");
    let base = 101 + index as i64 * 23 + (seed % 97) as i64;
    let adjustment = 1 + ((index * 7 + seed as usize) % 17) as i64;
    let mut readings = Vec::with_capacity(5);
    readings.push(base);
    for role in 1..5 {
        readings.push(2 + ((index * 3 + role * 5 + (seed as usize % 17)) % 19) as i64);
    }
    (2..=5)
        .map(|width| {
            let total: i64 = readings.iter().take(width).sum();
            let answer = total + adjustment;
            let prompt = format!(
                "Five readings are declared: R1={:05}, R2={:05}, R3={:05}, R4={:05}, and R5={:05}. Use only the first {width} readings; leave the rest unused. Sum them and then add {:03}. What is the result?",
                readings[0], readings[1], readings[2], readings[3], readings[4], adjustment
            );
            let mut specs = readings
                .iter()
                .enumerate()
                .map(|(role, value)| {
                    let annotation_role = if role < width {
                        format!("input_{role}")
                    } else {
                        format!("unused_{role}")
                    };
                    SpanSpec::new("reading", format!("{value:05}"), annotation_role)
                })
                .collect::<Vec<_>>();
            specs.push(SpanSpec::new("adjustment", format!("{adjustment:03}"), "final_add"));
            let annotations = annotations(&prompt, &mut specs, json!({
                "active_fan_in": width,
                "declared_reading_count": 5,
                "matched_dimensions": ["operation_count", "dependency_depth", "prompt_utf8_bytes"]
            }));

            let mut nodes = readings
                .iter()
                .take(width)
                .enumerate()
                .map(|(role, value)| json!({"name": format!("input_{role}"), "kind": "const", "value": value}))
                .collect::<Vec<_>>();
            nodes.push(json!({"name": "adjustment", "kind": "const", "value": adjustment}));
            nodes.push(json!({
                "name": "aggregate",
                "kind": "op",
                "op": "sum",
                "inputs": (0..width).map(|role| format!("input_{role}")).collect::<Vec<_>>()
            }));
            nodes.push(json!({"name": "result", "kind": "op", "op": "add", "inputs": ["aggregate", "adjustment"]}));
            let topology = graph_topology(&nodes, "fan_in_then_chain");
            let active_readings = readings.iter().take(width).copied().collect::<Vec<_>>();
            let structure = json!({
                "canonical_instance": {
                    "family": "fanin-sum-then-add",
                    "operator": "sum_then_add",
                    "operands": active_readings,
                    "adjustment": adjustment,
                    "result": answer
                },
                "math": {
                    "family": "fanin_sum_then_add",
                    "operator": "sum_then_add",
                    "declared_readings": readings,
                    "active_readings": active_readings,
                    "adjustment": adjustment,
                    "result": answer
                },
                "named_shape": "fan_in_then_chain",
                "topology": topology,
                "matching": {
                    "match_group": cluster,
                    "matched_dimensions": ["operation_count", "dependency_depth", "prompt_utf8_bytes"],
                    "operation_count": 2,
                    "dependency_depth": 2,
                    "active_fan_in": width,
                    "declared_reading_count": 5,
                    "prompt_utf8_bytes": prompt.len(),
                    "unmatched_dimensions": ["sum_arity"],
                    "confound_note": "The sum operation arity equals active_fan_in and is therefore not matched."
                }
            });
            let steps = json!({
                "aggregate": total.to_string(),
                "result": answer.to_string(),
                "operation_count": "2",
                "dependency_depth": "2"
            });
            row(
                (split, "width", &format!("active-fan-in-{width}"), &cluster, None),
                &prompt,
                answer,
                steps,
                structure,
                annotations,
            )
        })
        .collect()
}

fn role_permutation_pairs(split: &str, seed: u64) -> Vec<Value> {
    (0..8)
        .flat_map(|index| {
            let a = 31 + index as i64 * 19 + (seed % 31) as i64;
            let b = a + 7;
            let c = a + 16;
            let answer = a + b + c;
            let cluster = format!("{split}-{seed}-role-permutation-{index:02}");
            [("base", ["A", "B", "C"]), ("invariance", ["C", "A", "B"])]
                .into_iter()
                .map(move |(variant, order)| {
                    let prompt = format!(
                        "Three role values are A={a}, B={b}, and C={c}. Add in role order {}, {}, {}. What is the result?",
                        order[0], order[1], order[2]
                    );
                    let role_values = json!({"A": a, "B": b, "C": c});
                    let role_order = order.iter().map(|role| role.to_string()).collect::<Vec<_>>();
                    let ordered_operands = order
                        .iter()
                        .map(|role| match *role { "A" => a, "B" => b, _ => c })
                        .collect::<Vec<_>>();
                    let mut specs = vec![
                        SpanSpec::new("role", "A", "assignment"),
                        SpanSpec::new("role_value", a.to_string(), "A"),
                        SpanSpec::new("role", "B", "assignment"),
                        SpanSpec::new("role_value", b.to_string(), "B"),
                        SpanSpec::new("role", "C", "assignment"),
                        SpanSpec::new("role_value", c.to_string(), "C"),
                        SpanSpec::new("role", order[0], "input_0"),
                        SpanSpec::new("role", order[1], "input_1"),
                        SpanSpec::new("role", order[2], "input_2"),
                    ];
                    let annotations = annotations(&prompt, &mut specs, json!({
                        "role_order": role_order,
                        "commutative_operation": true
                    }));
                    let mut nodes = vec![
                        json!({"name": "role_A", "kind": "const", "value": a}),
                        json!({"name": "role_B", "kind": "const", "value": b}),
                        json!({"name": "role_C", "kind": "const", "value": c}),
                    ];
                    nodes.push(json!({"name": "result", "kind": "op", "op": "sum", "inputs": order.iter().map(|role| format!("role_{role}")).collect::<Vec<_>>() }));
                    let topology = graph_topology(&nodes, "role_permutation_sum");
                    let structure = json!({
                        "canonical_instance": {
                            "family": "role-permutation-sum",
                            "operator": "sum",
                            "operands": [a, b, c],
                            "result": answer
                        },
                        "math": {
                            "family": "role_permutation_sum",
                            "operator": "sum",
                            "role_values": role_values,
                            "role_order": role_order,
                            "operands": ordered_operands,
                            "result": answer
                        },
                        "named_shape": "role_permutation_sum",
                        "topology": topology
                    });
                    let steps = json!({
                        "input_0": ordered_operands[0].to_string(),
                        "input_1": ordered_operands[1].to_string(),
                        "input_2": ordered_operands[2].to_string(),
                        "result": answer.to_string(),
                        "operation_count": "1",
                        "dependency_depth": "1"
                    });
                    row(
                        (split, "width", "role-permutation-sum", &cluster, Some(variant)),
                        &prompt,
                        answer,
                        steps,
                        structure,
                        annotations,
                    )
                })
        })
        .collect()
}

fn named_shape_examples(split: &str, seed: u64) -> Vec<Value> {
    let mut rng = SplitMix64(seed ^ 0x6876_322d_7368_6170);
    let values = (0..12)
        .map(|_| 3 + (rng.next() % 37) as i64)
        .collect::<Vec<_>>();
    let definitions = [
        (
            "linear_chain",
            "shape-linear-chain",
            format!(
                "The four values are {}, {}, {}, and {}. Add the first two, then add the third, and finally add the fourth. What is the result?",
                values[0], values[1], values[2], values[3]
            ),
            vec![
                json!({"name": "input_0", "kind": "const", "value": values[0]}),
                json!({"name": "input_1", "kind": "const", "value": values[1]}),
                json!({"name": "input_2", "kind": "const", "value": values[2]}),
                json!({"name": "input_3", "kind": "const", "value": values[3]}),
                json!({"name": "partial_1", "kind": "op", "op": "add", "inputs": ["input_0", "input_1"]}),
                json!({"name": "partial_2", "kind": "op", "op": "add", "inputs": ["partial_1", "input_2"]}),
                json!({"name": "result", "kind": "op", "op": "add", "inputs": ["partial_2", "input_3"]}),
            ],
            values[0..4].iter().sum::<i64>(),
            values[0..4].to_vec(),
        ),
        (
            "balanced_tree",
            "shape-balanced-tree",
            format!(
                "The four values are {}, {}, {}, and {}. Add the first two as the left subtotal and the last two as the right subtotal, then add the subtotals. What is the result?",
                values[4], values[5], values[6], values[7]
            ),
            vec![
                json!({"name": "input_0", "kind": "const", "value": values[4]}),
                json!({"name": "input_1", "kind": "const", "value": values[5]}),
                json!({"name": "input_2", "kind": "const", "value": values[6]}),
                json!({"name": "input_3", "kind": "const", "value": values[7]}),
                json!({"name": "left", "kind": "op", "op": "add", "inputs": ["input_0", "input_1"]}),
                json!({"name": "right", "kind": "op", "op": "add", "inputs": ["input_2", "input_3"]}),
                json!({"name": "result", "kind": "op", "op": "add", "inputs": ["left", "right"]}),
            ],
            values[4..8].iter().sum::<i64>(),
            values[4..8].to_vec(),
        ),
        (
            "diamond_reuse",
            "shape-diamond-reuse",
            format!(
                "In a diamond calculation, s is the sum of {} and {}. One branch adds {} to s, and another branch adds {} to s. Add the branch results. What is the result?",
                values[8], values[9], values[10], values[11]
            ),
            vec![
                json!({"name": "input_0", "kind": "const", "value": values[8]}),
                json!({"name": "input_1", "kind": "const", "value": values[9]}),
                json!({"name": "input_2", "kind": "const", "value": values[10]}),
                json!({"name": "input_3", "kind": "const", "value": values[11]}),
                json!({"name": "shared", "kind": "op", "op": "sum", "inputs": ["input_0", "input_1"]}),
                json!({"name": "left", "kind": "op", "op": "add", "inputs": ["shared", "input_2"]}),
                json!({"name": "right", "kind": "op", "op": "add", "inputs": ["shared", "input_3"]}),
                json!({"name": "result", "kind": "op", "op": "add", "inputs": ["left", "right"]}),
            ],
            2 * (values[8] + values[9]) + values[10] + values[11],
            values[8..12].to_vec(),
        ),
    ];

    definitions
        .into_iter()
        .enumerate()
        .map(|(index, (shape, stratum, prompt, nodes, answer, operands))| {
            let cluster = format!("{split}-{seed}-{stratum}");
            let tokens = operands.iter().map(i64::to_string).collect::<Vec<_>>();
            let mut specs = tokens
                .iter()
                .enumerate()
                .map(|(position, token)| SpanSpec::new("operand", token.clone(), format!("input_{position}")))
                .collect::<Vec<_>>();
            let annotations = annotations(&prompt, &mut specs, json!({"named_shape": shape}));
            let topology = graph_topology(&nodes, shape);
            let structure = json!({
                "canonical_instance": {
                    "family": shape,
                    "operator": "additive_graph",
                    "operands": operands,
                    "result": answer
                },
                "math": {"family": shape, "operands": operands, "result": answer},
                "named_shape": shape,
                "topology": topology
            });
            let steps = json!({
                "result": answer.to_string(),
                "operation_count": structure["topology"]["relation_count"].as_u64().unwrap().to_string(),
                "dependency_depth": structure["topology"]["dependency_depth"].as_u64().unwrap().to_string()
            });
            let _ = index;
            row(
                (split, "width", stratum, &cluster, None),
                &prompt,
                answer,
                steps,
                structure,
                annotations,
            )
        })
        .collect()
}

fn graph_topology(nodes: &[Value], shape: &str) -> Value {
    let mut depths: HashMap<String, usize> = HashMap::new();
    let mut consumers: HashMap<String, usize> = HashMap::new();
    let mut pending = Vec::new();
    let mut edge_count = 0usize;
    let mut max_fan_in = 0usize;
    let mut relation_count = 0usize;

    for node in nodes {
        let name = node["name"].as_str().unwrap().to_string();
        if node["kind"] == "const" {
            depths.insert(name, 0);
        } else {
            relation_count += 1;
            let inputs = node["inputs"].as_array().unwrap();
            edge_count += inputs.len();
            max_fan_in = max_fan_in.max(inputs.len());
            for input in inputs {
                *consumers
                    .entry(input.as_str().unwrap().to_string())
                    .or_default() += 1;
            }
            pending.push((
                name,
                inputs
                    .iter()
                    .map(|input| input.as_str().unwrap().to_string())
                    .collect::<Vec<_>>(),
            ));
        }
    }

    while !pending.is_empty() {
        let before = pending.len();
        let mut rest = Vec::new();
        for (name, inputs) in pending {
            if inputs.iter().all(|input| depths.contains_key(input)) {
                let depth = inputs
                    .iter()
                    .filter_map(|input| depths.get(input))
                    .max()
                    .copied()
                    .unwrap_or(0)
                    + 1;
                depths.insert(name, depth);
            } else {
                rest.push((name, inputs));
            }
        }
        pending = rest;
        if pending.len() == before {
            break;
        }
    }
    let dependency_depth = depths.values().copied().max().unwrap_or(0);
    let max_fan_out = consumers.values().copied().max().unwrap_or(0);
    json!({
        "shape": shape,
        "nodes": nodes,
        "node_count": nodes.len(),
        "edge_count": edge_count,
        "relation_count": relation_count,
        "dependency_depth": dependency_depth,
        "max_fan_in": max_fan_in,
        "max_fan_out": max_fan_out,
        "acyclic": pending.is_empty()
    })
}

fn row(
    (split, group, stratum, cluster, variant): (&str, &str, &str, &str, Option<&str>),
    prompt: &str,
    answer: i64,
    steps: Value,
    structure: Value,
    annotations: Value,
) -> Value {
    let variant_field = variant
        .map(|value| json!({"variant": value}))
        .unwrap_or_else(|| json!({}));
    let variant_suffix = variant.map(|value| format!("-{value}")).unwrap_or_default();
    let mut result = json!({
        "id": format!("hv2-struct-{cluster}-{stratum}{variant_suffix}"),
        "split": split,
        "group": group,
        "stratum": stratum,
        "prompt": prompt,
        "answer": answer.to_string(),
        "answer_kind": "scalar",
        "steps": steps,
        "cluster": cluster,
        "structure": structure,
        "annotations": annotations
    });
    if let Some(variant) = variant_field.get("variant") {
        result["variant"] = variant.clone();
    }
    result
}

struct SpanSpec {
    label: String,
    text: String,
    role: String,
}

impl SpanSpec {
    fn new(label: &str, text: impl Into<String>, role: impl Into<String>) -> Self {
        Self {
            label: label.to_string(),
            text: text.into(),
            role: role.into(),
        }
    }
}

fn annotations(prompt: &str, specs: &mut [SpanSpec], extra: Value) -> Value {
    let mut cursor = 0usize;
    let mut spans = Vec::with_capacity(specs.len());
    for spec in specs {
        let relative = prompt[cursor..]
            .find(&spec.text)
            .unwrap_or_else(|| panic!("annotation token {:?} missing from prompt", spec.text));
        let start = cursor + relative;
        let end = start + spec.text.len();
        spans.push(json!({
            "label": spec.label,
            "text": spec.text,
            "role": spec.role,
            "start_byte": start,
            "end_byte": end
        }));
        cursor = end;
    }
    let mut result = json!({
        "prefix_byte_len": prompt.len(),
        "spans": spans
    });
    if let Some(map) = extra.as_object() {
        for (key, value) in map {
            result[key] = value.clone();
        }
    }
    result
}

struct SplitMix64(u64);

impl SplitMix64 {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut value = self.0;
        value = (value ^ (value >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        value = (value ^ (value >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        value ^ (value >> 31)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn split_generation_is_deterministic_and_meets_axis_floors() {
        for (split, expected_binding, expected_wide) in
            [("dev-ood", 300, 300), ("research", 501, 501)]
        {
            let rows = generate(split, 2026120401);
            assert_eq!(rows, generate(split, 2026120401));
            let binding = rows.iter().filter(|row| row["group"] == "binding").count();
            let wide = rows
                .iter()
                .filter(|row| {
                    row["group"] == "width"
                        && row["structure"]["topology"]["max_fan_in"]
                            .as_u64()
                            .unwrap_or(0)
                            >= 3
                })
                .count();
            assert!(
                binding >= expected_binding,
                "{split}: binding rows={binding}"
            );
            assert!(wide >= expected_wide, "{split}: width rows={wide}");
        }
    }

    #[test]
    fn binding_counterfactuals_have_scope_reuse_and_expected_pair_semantics() {
        let rows = binding_cluster("dev-ood", 17, 0);
        assert_eq!(rows.len(), 3);
        assert_eq!(rows[0]["variant"], "base");
        assert_eq!(rows[1]["variant"], "sensitivity");
        assert_eq!(rows[2]["variant"], "invariance");
        assert_ne!(rows[0]["answer"], rows[1]["answer"]);
        assert_eq!(rows[0]["answer"], rows[2]["answer"]);
        assert_eq!(
            rows[0]["annotations"]["scope_resolution"]["occurrence_scopes"]
                .as_array()
                .unwrap()
                .len(),
            4
        );
        assert_eq!(
            rows[0]["steps"]["result"].as_str(),
            Some(rows[0]["answer"].as_str().unwrap())
        );
        assert!(
            rows[0]["steps"]
                .as_object()
                .unwrap()
                .values()
                .all(Value::is_string)
        );
    }

    #[test]
    fn fanin_rows_recompute_and_report_actual_matching_dimensions() {
        let rows = width_cluster("dev-ood", 23, 2);
        assert_eq!(rows.len(), 4);
        let widths = rows
            .iter()
            .map(|row| row["structure"]["topology"]["max_fan_in"].as_u64().unwrap())
            .collect::<Vec<_>>();
        assert_eq!(widths, vec![2, 3, 4, 5]);
        let prompt_lengths = rows
            .iter()
            .map(|row| row["prompt"].as_str().unwrap().len())
            .collect::<BTreeSet<_>>();
        assert_eq!(prompt_lengths.len(), 1);
        for (row, width) in rows.iter().zip(2..=5) {
            assert_eq!(row["structure"]["matching"]["operation_count"], 2);
            assert_eq!(row["structure"]["matching"]["dependency_depth"], 2);
            assert_eq!(row["structure"]["matching"]["declared_reading_count"], 5);
            assert_eq!(
                row["structure"]["matching"]["unmatched_dimensions"][0],
                "sum_arity"
            );
            assert_eq!(
                row["structure"]["topology"]["nodes"][width]["name"],
                "adjustment"
            );
            assert_eq!(
                row["structure"]["topology"]["nodes"][width + 1]["inputs"]
                    .as_array()
                    .unwrap()
                    .len(),
                width
            );
            assert_eq!(
                row["annotations"]["prefix_byte_len"],
                row["prompt"].as_str().unwrap().len()
            );
            assert!(
                row["steps"]
                    .as_object()
                    .unwrap()
                    .values()
                    .all(Value::is_string)
            );
        }
    }

    #[test]
    fn named_shapes_expose_graph_invariants_and_role_permutation_is_invariant() {
        let examples = named_shape_examples("dev-ood", 31);
        assert_eq!(examples.len(), 3);
        assert_eq!(
            examples[0]["structure"]["topology"]["shape"],
            "linear_chain"
        );
        assert_eq!(examples[1]["structure"]["topology"]["dependency_depth"], 2);
        assert_eq!(examples[2]["structure"]["topology"]["max_fan_out"], 2);
        let pair = role_permutation_pairs("dev-ood", 31);
        assert_eq!(pair[0]["answer"], pair[1]["answer"]);
        assert_eq!(
            pair[0]["structure"]["canonical_instance"],
            pair[1]["structure"]["canonical_instance"]
        );
        assert_ne!(
            pair[0]["structure"]["math"]["role_order"],
            pair[1]["structure"]["math"]["role_order"]
        );
    }
}
