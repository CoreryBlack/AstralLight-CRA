use super::*;

pub struct BaseInfo {
    pub family: &'static str,
    pub params: BTreeMap<&'static str, String>,
    pub answer: String,
    pub split: &'static str,
    pub cluster: String,
    pub problem_id: String,
}

fn int_of(params: &BTreeMap<&'static str, String>, key: &str) -> i64 {
    params
        .get(key)
        .and_then(|value| value.parse().ok())
        .unwrap_or(0)
}

fn sym_variant(
    base: &BaseInfo,
    kind: &str,
) -> Option<(
    &'static str,
    BTreeMap<&'static str, String>,
    String,
    String,
    Vec<StrategyPath>,
)> {
    let x = int_of(&base.params, "x");
    let y = int_of(&base.params, "y");
    let (x2, suffix) = match kind {
        "answer_sensitivity" => (x + 1, ""),
        "strategy_invariance" => (x + 2, ""),
        _ => (
            x,
            " A separate unrelated note says that a drawer holds 7 pens.",
        ),
    };
    let s = x2 + y;
    let p = x2 * y;
    let answer = (x2 * x2 + y * y).to_string();
    let mut params = BTreeMap::new();
    for (key, value) in [("x", x2), ("y", y), ("s", s), ("prod", p)] {
        params.insert(key, value.to_string());
    }
    let text = format!("{}{}", problem_text("sym_sq", &params), suffix);
    Some(("sym_sq", params, text, answer, sym_paths(x2, y, true)))
}

fn linear_answer(params: &BTreeMap<&'static str, String>) -> (i64, i64, i64, Rat) {
    let a = int_of(params, "a");
    let b = int_of(params, "b");
    let c = int_of(params, "c");
    let d = int_of(params, "d");
    let e = int_of(params, "e");
    let f = int_of(params, "f");
    let alpha = int_of(params, "alpha");
    let beta = int_of(params, "beta");
    let det = a * d - b * c;
    let x = Rat::new((e * d - b * f) as i128, det as i128);
    let y = Rat::new((a * f - e * c) as i128, det as i128);
    let answer = Rat::new(
        (alpha * (e * d - b * f) + beta * (a * f - e * c)) as i128,
        det as i128,
    );
    (
        det,
        x.num as i64 / x.den as i64,
        y.num as i64 / y.den as i64,
        answer,
    )
}

fn linear_variant(
    base: &BaseInfo,
    kind: &str,
) -> Option<(
    &'static str,
    BTreeMap<&'static str, String>,
    String,
    String,
    Vec<StrategyPath>,
)> {
    let mut params = base.params.clone();
    let mut suffix = "";
    match kind {
        "answer_sensitivity" | "strategy_invariance" => {
            let e = int_of(&params, "e");
            params.insert("e", (e + 1).to_string());
        }
        "strategy_sensitivity" => {
            if base.split != "dev-strategy-ood" || int_of(&params, "b") == 0 {
                return None;
            }
            let a = int_of(&params, "a");
            let b = int_of(&params, "b");
            let c = int_of(&params, "c");
            let d = int_of(&params, "d");
            let e = int_of(&params, "e");
            let f = int_of(&params, "f");
            let det = a * d - b * c;
            let x_num = e * d - b * f;
            if det == 0 || x_num % det != 0 {
                return None;
            }
            let x0 = x_num / det;
            params.insert("b", "0".to_string());
            params.insert("e", (a * x0).to_string());
            let a = int_of(&params, "a");
            let c = int_of(&params, "c");
            let d = int_of(&params, "d");
            let e = int_of(&params, "e");
            let f = int_of(&params, "f");
            let alpha = int_of(&params, "alpha");
            let beta = int_of(&params, "beta");
            let det = a * d;
            let x = Rat::new(e as i128, a as i128);
            let y = Rat::new(
                f as i128 * a as i128 - c as i128 * e as i128,
                (a * d) as i128,
            );
            let answer = Rat::new(
                alpha as i128 * e as i128 * d as i128
                    + beta as i128 * (f as i128 * a as i128 - c as i128 * e as i128),
                (a * d) as i128,
            );
            let _ = (x, y, det);
            let text = problem_text("linear_system", &params);
            return Some((
                "linear_system",
                params.clone(),
                text,
                answer.text(),
                linear_paths(a, 0, c, d, e, f, alpha, beta),
            ));
        }
        _ => suffix = " A separate unrelated note says that a shelf holds 9 books.",
    }
    let text = format!("{}{}", problem_text("linear_system", &params), suffix);
    let (_, _, _, answer) = linear_answer(&params);
    if matches!(kind, "answer_sensitivity" | "strategy_invariance") && answer.text() == base.answer
    {
        return None;
    }
    let a = int_of(&params, "a");
    let b = int_of(&params, "b");
    let c = int_of(&params, "c");
    let d = int_of(&params, "d");
    let e = int_of(&params, "e");
    let f = int_of(&params, "f");
    let alpha = int_of(&params, "alpha");
    let beta = int_of(&params, "beta");
    Some((
        "linear_system",
        params,
        text,
        answer.text(),
        linear_paths(a, b, c, d, e, f, alpha, beta),
    ))
}

fn interval_variant(
    base: &BaseInfo,
    kind: &str,
) -> Option<(
    &'static str,
    BTreeMap<&'static str, String>,
    String,
    String,
    Vec<StrategyPath>,
)> {
    let low = int_of(&base.params, "low");
    let high = int_of(&base.params, "high");
    let a = int_of(&base.params, "a");
    let b = int_of(&base.params, "b");
    let (low2, high2, a2, b2, suffix) = match kind {
        "answer_sensitivity" => {
            let (base_count, _) = interval_count(low, high, a, b);
            let mut candidate = high + 1;
            while interval_count(low, candidate, a, b).0 == base_count && candidate < high + 5 {
                candidate += 1;
            }
            (low, candidate, a, b, "")
        }
        "strategy_sensitivity" => {
            if high - low + 1 > 60 {
                return None;
            }
            (low, low + 400, a, b, "")
        }
        "strategy_invariance" => {
            if high - low + 1 > 60 {
                return None;
            }
            let a2 = if a == 2 { 3 } else { 2 };
            (low, high, a2, b, "")
        }
        _ => (
            low,
            high,
            a,
            b,
            " A separate unrelated note says that a cabinet holds 12 folders.",
        ),
    };
    let mut params = BTreeMap::new();
    for (key, value) in [("low", low2), ("high", high2), ("a", a2), ("b", b2)] {
        params.insert(key, value.to_string());
    }
    let text = format!("{}{}", problem_text("interval_count", &params), suffix);
    let (count, _) = interval_count(low2, high2, a2, b2);
    Some((
        "interval_count",
        params,
        text,
        count.to_string(),
        interval_paths(low2, high2, a2, b2),
    ))
}

fn composite_inverse_path(a: i64, m: i64) -> StrategyPath {
    let (g, x, _) = eea(a, m);
    assert_eq!(g, 1);
    let inv = x.rem_euclid(m);
    StrategyPath {
        strategy_id: "extended_euclid_route",
        cluster: "MOD-INVERSE-BEZOUT-CLUSTER",
        theorem_ids: vec!["THM-BEZOUT"],
        primitive_ids: vec!["NUM-EGCD-INVERSE", "NUM-LCM-GCD-EUCLID", "AR-DIV"],
        nodes: vec![
            node(
                "n0",
                "derived",
                "bezout_coefficient",
                Rat::int(inv).value(),
                "int",
                "NUM-EGCD-INVERSE",
                Some("THM-BEZOUT"),
                "run the extended Euclidean algorithm",
                1,
            ),
            node(
                "n1",
                "target",
                "inverse",
                Rat::int(inv).value(),
                "int",
                "NUM-EGCD-INVERSE",
                None,
                "reduce to the canonical residue",
                2,
            ),
        ],
        edges: vec![edge("n0", "n1", "derives")],
        target: "n1".into(),
        answer: inv.to_string(),
        cost: json!({"primitive_calls": 3, "derivation_steps": 2, "dependency_depth": 1, "branch_count": 0, "arithmetic_ops": 6, "max_intermediate_size": 4, "expression_complexity": 2, "verification_ops": 2, "nl_tokens": null, "strategy_switch_cost": 0}),
        proof_status: "asserted_unverified",
    }
}

fn mod_variant(
    base: &BaseInfo,
    kind: &str,
) -> Option<(
    &'static str,
    BTreeMap<&'static str, String>,
    String,
    String,
    Vec<StrategyPath>,
)> {
    let a = int_of(&base.params, "a");
    let p = int_of(&base.params, "prime");
    let (a2, m, suffix) = match kind {
        "answer_sensitivity" | "strategy_invariance" => {
            let mut candidate = a + 1;
            while candidate < p && gcd(candidate as i128, p as i128) != 1 {
                candidate += 1;
            }
            if candidate >= p {
                return None;
            }
            (candidate, p, "")
        }
        "strategy_sensitivity" => {
            let m = p * 3;
            let mut candidate = a;
            while gcd(candidate as i128, m as i128) != 1 {
                candidate += 1;
            }
            (candidate, m, "")
        }
        _ => (
            a,
            p,
            " A separate unrelated note says that a box holds 15 tokens.",
        ),
    };
    let mut params = BTreeMap::new();
    params.insert("a", a2.to_string());
    params.insert("prime", m.to_string());
    let text = format!("{}{}", problem_text("mod_inverse", &params), suffix);
    let paths = if is_prime(m) {
        inverse_paths(a2, m)
    } else {
        vec![composite_inverse_path(a2, m)]
    };
    let (g, x, _) = eea(a2, m);
    if g != 1 {
        return None;
    }
    let inv = x.rem_euclid(m);
    if matches!(kind, "answer_sensitivity" | "strategy_invariance")
        && inv.to_string() == base.answer
    {
        return None;
    }
    Some(("mod_inverse", params, text, inv.to_string(), paths))
}

#[allow(clippy::too_many_arguments)]
pub fn emit_variants(
    bases: &[BaseInfo],
    problems: &mut BufWriter<File>,
    paths_out: &mut BufWriter<File>,
    sidecars: &mut BufWriter<File>,
    clusters_out: &mut BufWriter<File>,
    cf_out: &mut BufWriter<File>,
    seen_texts: &BTreeSet<String>,
    paths_total: &mut usize,
    problems_total: &mut usize,
) -> super::Result<()> {
    let mut local_seen = seen_texts.clone();
    let mut counter = 10_000usize;
    let mut emitted_kinds = BTreeMap::<String, usize>::new();
    for base in bases {
        let kinds: &[&str] = match base.family {
            "sym_sq" => &[
                "answer_sensitivity",
                "answer_invariance",
                "strategy_invariance",
            ],
            "linear_system" => &[
                "answer_sensitivity",
                "answer_invariance",
                "strategy_sensitivity",
                "strategy_invariance",
            ],
            "interval_count" => &[
                "answer_sensitivity",
                "answer_invariance",
                "strategy_sensitivity",
                "strategy_invariance",
            ],
            _ => &[
                "answer_sensitivity",
                "answer_invariance",
                "strategy_sensitivity",
                "strategy_invariance",
            ],
        };
        for kind in kinds {
            let key = format!("{}:{}", base.family, kind);
            if emitted_kinds.get(&key).copied().unwrap_or(0) >= 8 {
                continue;
            }
            let variant = match base.family {
                "sym_sq" => sym_variant(base, kind),
                "linear_system" => linear_variant(base, kind),
                "interval_count" => interval_variant(base, kind),
                _ => mod_variant(base, kind),
            };
            let Some((family, params, text, answer, mut paths)) = variant else {
                continue;
            };
            if matches!(base.split, "train" | "dev-iid") {
                paths.retain(|path| path.strategy_id != "cramer_route");
            }
            if !local_seen.insert(text.clone()) {
                continue;
            }
            counter += 1;
            let problem_id = format!("mmp-{family}-cf{counter:04}");
            let cluster = format!("mmp-cluster-{family}-cf{counter:04}");
            let cf_group = base.cluster.clone();
            let split = base.split;
            let mut cluster_paths = Vec::new();
            for path in &paths {
                let path_id = format!("mmp-path-{family}-cf{counter:04}-{}", path.strategy_id);
                let solution = path.render(&text, &answer);
                let variable_free = path
                    .nodes
                    .iter()
                    .map(|n| n.value_text())
                    .collect::<Vec<_>>()
                    .join("|");
                let sigs = path.signatures(&solution, &variable_free);
                let mut cost = path.cost.clone();
                cost["primitive_calls"] = json!(path.primitive_ids.len());
                cost["derivation_steps"] =
                    json!(path.nodes.iter().filter(|n| n.kind != "given").count());
                let mut depth: BTreeMap<String, usize> =
                    path.nodes.iter().map(|n| (n.id.clone(), 0)).collect();
                for _ in 0..path.nodes.len() {
                    for (from, to, _) in &path.edges {
                        let candidate = depth.get(from).copied().unwrap_or(0) + 1;
                        let entry = depth.entry(to.clone()).or_insert(0);
                        if candidate > *entry {
                            *entry = candidate;
                        }
                    }
                }
                cost["dependency_depth"] = json!(depth.values().copied().max().unwrap_or(1).max(1));
                let edges = path
                    .edges
                    .iter()
                    .map(|(f, t, r)| json!({"from": f, "to": t, "relation": r}))
                    .collect::<Vec<_>>();
                let nodes = path.nodes.iter().map(|n| {
                    json!({"id": n.id, "kind": n.kind, "label": n.label, "value": n.value, "value_type": n.value_type,
                           "primitive_id": n.primitive, "theorem_id": n.theorem, "clause": n.clause, "visible_after_step": n.step})
                }).collect::<Vec<_>>();
                writeln!(
                    paths_out,
                    "{}",
                    json!({
                        "schema": "cra-mmp-solution-graph-v1", "path_id": path_id, "problem_id": problem_id,
                        "strategy_id": path.strategy_id, "strategy_cluster": path.cluster,
                        "theorem_ids": path.theorem_ids, "primitive_ids": path.primitive_ids,
                        "nodes": nodes, "edges": edges, "target_node": path.target,
                        "answer": path.answer, "cost": cost, "signatures": sigs,
                        "verification": {"status": "UNVERIFIED", "method": "pending independent Python replay", "independent": true},
                        "solution_text": solution,
                    })
                )?;
                *paths_total += 1;
                let mut entities = Vec::new();
                let mut cursor = solution.find("Solution (").unwrap_or(0) + "Solution (".len();
                for node in &path.nodes {
                    if node.kind == "given" {
                        continue;
                    }
                    let needle = format!("{} = {}", node.label, node.value_text());
                    if let Some(offset) = solution[cursor..].find(&needle) {
                        let start = cursor + offset;
                        let end = start + needle.len();
                        entities.push(json!({
                            "entity_id": format!("{problem_id}:{}", node.id), "label": node.label,
                            "text": needle, "start_byte": start, "end_byte": end,
                            "visible_after_step": node.step, "binding_id": node.id,
                            "scope": path.strategy_id, "primitive_id": node.primitive,
                        }));
                        cursor = end;
                    }
                }
                let dependency_edges = path
                    .edges
                    .iter()
                    .map(|(f, t, r)| json!({"from": f, "to": t, "relation": r}))
                    .collect::<Vec<_>>();
                writeln!(
                    sidecars,
                    "{}",
                    json!({
                        "path_id": path_id, "problem_id": problem_id, "strategy_id": path.strategy_id,
                        "strategy_cluster_id": path.cluster, "entities": entities,
                        "variable_bindings": [], "primitive_ids": path.primitive_ids,
                        "proof_node_ids": path.nodes.iter().map(|n| n.id.clone()).collect::<Vec<_>>(),
                        "dependency_edges": dependency_edges,
                        "prerequisite_nodes": path.nodes.iter().filter(|n| n.kind == "given").map(|n| n.id.clone()).collect::<Vec<_>>(),
                        "valid_relation_pairs": [], "alternative_relation_pairs": [],
                        "visibility_boundary": {"mode": "prefix_visible", "unit": "step"},
                        "shared_verified_prefix": [], "state_transition": [], "proof_status": path.proof_status,
                        "token_spans": [],
                    })
                )?;
                cluster_paths.push(json!({"path_id": path_id, "strategy_id": path.strategy_id, "strategy_cluster": path.cluster, "cost": cost}));
            }
            if cluster_paths.is_empty() {
                continue;
            }
            let known = params.iter().map(|(k, v)| json!({"name": k, "type": "int", "value": v.parse::<i64>().unwrap_or(0)})).collect::<Vec<_>>();
            writeln!(
                problems,
                "{}",
                json!({
                    "schema": "cra-mmp-problem-ir-v1", "problem_id": problem_id, "family": family,
                    "known": known, "constraints": [], "unknown": [{"name": "answer", "type": "int", "quantity": "requested value"}],
                    "goal": {"target": "answer", "relation": "evaluate", "output_type": "int"},
                    "answer": answer, "answer_kind": "scalar", "text": text,
                    "source": "counterfactual", "split": split,
                    "cf_group": cf_group, "variant_of": base.problem_id, "cf_kind": kind,
                })
            )?;
            writeln!(
                clusters_out,
                "{}",
                json!({
                    "cluster_id": cluster, "problem_id": problem_id, "family": family, "split": split,
                    "tags": [kind], "path_ids": cluster_paths.iter().map(|p| p["path_id"].clone()).collect::<Vec<_>>(),
                    "cf_group": cf_group, "variant_of": base.problem_id,
                })
            )?;
            writeln!(
                cf_out,
                "{}",
                json!({
                    "counterfactual_id": format!("mmp-cf-{counter:04}"), "kind": kind,
                    "cluster_id": cf_group, "base_problem": base.problem_id, "variant_problem": problem_id,
                    "split": split, "verified": false,
                    "note": "independent verification required before this row counts",
                })
            )?;
            *problems_total += 1;
            *emitted_kinds.entry(key).or_default() += 1;
        }
    }
    // strategy replacement pairs on interval counting (declared weighted cost objective)
    for index in 0..5usize {
        let low = 200 + index as i64 * 10;
        let a = 2;
        let b = 3;
        let mut pair: Vec<(String, Vec<Value>)> = Vec::new();
        for (kind_span, role) in [
            (20i64, "strategy_replacement_base"),
            (50i64, "strategy_replacement_variant"),
        ] {
            let high = low + kind_span - 1;
            let mut params = BTreeMap::new();
            for (k, v) in [("low", low), ("high", high), ("a", a), ("b", b)] {
                params.insert(k, v.to_string());
            }
            let text = problem_text("interval_count", &params);
            if !local_seen.insert(text.clone()) {
                continue;
            }
            counter += 1;
            let problem_id = format!("mmp-interval_count-cf{counter:04}");
            let cluster = format!("mmp-cluster-interval_count-cf{counter:04}");
            let (count, _) = interval_count(low, high, a, b);
            let answer = count.to_string();
            let paths = interval_paths(low, high, a, b);
            let mut cluster_paths = Vec::new();
            for path in &paths {
                let path_id = format!(
                    "mmp-path-interval_count-cf{counter:04}-{}",
                    path.strategy_id
                );
                let solution = path.render(&text, &answer);
                let variable_free = path
                    .nodes
                    .iter()
                    .map(|n| n.value_text())
                    .collect::<Vec<_>>()
                    .join("|");
                let sigs = path.signatures(&solution, &variable_free);
                let mut cost = path.cost.clone();
                cost["primitive_calls"] = json!(path.primitive_ids.len());
                cost["derivation_steps"] =
                    json!(path.nodes.iter().filter(|n| n.kind != "given").count());
                let edges = path
                    .edges
                    .iter()
                    .map(|(f, t, r)| json!({"from": f, "to": t, "relation": r}))
                    .collect::<Vec<_>>();
                let nodes = path.nodes.iter().map(|n| {
                    json!({"id": n.id, "kind": n.kind, "label": n.label, "value": n.value, "value_type": n.value_type,
                           "primitive_id": n.primitive, "theorem_id": n.theorem, "clause": n.clause, "visible_after_step": n.step})
                }).collect::<Vec<_>>();
                writeln!(
                    paths_out,
                    "{}",
                    json!({
                        "schema": "cra-mmp-solution-graph-v1", "path_id": path_id, "problem_id": problem_id,
                        "strategy_id": path.strategy_id, "strategy_cluster": path.cluster,
                        "theorem_ids": path.theorem_ids, "primitive_ids": path.primitive_ids,
                        "nodes": nodes, "edges": edges, "target_node": path.target,
                        "answer": path.answer, "cost": cost, "signatures": sigs,
                        "verification": {"status": "UNVERIFIED", "method": "pending independent Python replay", "independent": true},
                        "solution_text": solution,
                    })
                )?;
                *paths_total += 1;
                let entities: Vec<Value> = Vec::new();
                let dependency_edges = path
                    .edges
                    .iter()
                    .map(|(f, t, r)| json!({"from": f, "to": t, "relation": r}))
                    .collect::<Vec<_>>();
                writeln!(
                    sidecars,
                    "{}",
                    json!({
                        "path_id": path_id, "problem_id": problem_id, "strategy_id": path.strategy_id,
                        "strategy_cluster_id": path.cluster, "entities": entities,
                        "variable_bindings": [], "primitive_ids": path.primitive_ids,
                        "proof_node_ids": path.nodes.iter().map(|n| n.id.clone()).collect::<Vec<_>>(),
                        "dependency_edges": dependency_edges,
                        "prerequisite_nodes": [], "valid_relation_pairs": [], "alternative_relation_pairs": [],
                        "visibility_boundary": {"mode": "prefix_visible", "unit": "step"},
                        "shared_verified_prefix": [], "state_transition": [], "proof_status": path.proof_status,
                        "token_spans": [],
                    })
                )?;
                cluster_paths.push(json!({"path_id": path_id, "strategy_id": path.strategy_id, "strategy_cluster": path.cluster, "cost": cost}));
            }
            if cluster_paths.is_empty() {
                continue;
            }
            let known = params.iter().map(|(k, v)| json!({"name": k, "type": "int", "value": v.parse::<i64>().unwrap_or(0)})).collect::<Vec<_>>();
            writeln!(
                problems,
                "{}",
                json!({
                    "schema": "cra-mmp-problem-ir-v1", "problem_id": problem_id, "family": "interval_count",
                    "known": known, "constraints": [], "unknown": [{"name": "answer", "type": "int", "quantity": "requested value"}],
                    "goal": {"target": "answer", "relation": "evaluate", "output_type": "int"},
                    "answer": answer, "answer_kind": "scalar", "text": text,
                    "source": "counterfactual", "split": "dev-iid", "cf_group": format!("mmp-cf-replacement-{index}"),
                    "cf_kind": role,
                })
            )?;
            writeln!(
                clusters_out,
                "{}",
                json!({
                    "cluster_id": cluster, "problem_id": problem_id, "family": "interval_count", "split": "dev-iid",
                    "tags": ["strategy_replacement"], "path_ids": cluster_paths.iter().map(|p| p["path_id"].clone()).collect::<Vec<_>>(),
                    "cf_group": format!("mmp-cf-replacement-{index}"),
                })
            )?;
            *problems_total += 1;
            pair.push((problem_id, cluster_paths));
        }
        if pair.len() == 2 {
            writeln!(
                cf_out,
                "{}",
                json!({
                    "counterfactual_id": format!("mmp-cf-replacement-{index}"), "kind": "strategy_replacement",
                    "cluster_id": format!("mmp-cf-replacement-{index}"),
                    "base_problem": pair[0].0, "variant_problem": pair[1].0, "split": "dev-iid",
                    "cost_model": {"primitive_calls_weight": 40, "arithmetic_ops_weight": 1},
                    "strategies": ["inclusion_exclusion_route", "enumeration_route"],
                    "verified": false,
                    "note": "independent cost recomputation required; the weighted objective is a declared synthetic cost, not a mathematical claim",
                })
            )?;
        }
    }
    Ok(())
}
