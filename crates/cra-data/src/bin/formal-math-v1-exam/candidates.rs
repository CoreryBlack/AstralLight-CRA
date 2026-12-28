use super::exact;
use super::graph::{DISTRACTORS, Graph, NODE_NAMES, SOURCE, TARGET};
use super::{Result, artifact::digest};
use serde_json::{Value, json};
use std::collections::{BTreeMap, BTreeSet, HashSet};

pub const E_CODES: [&str; 8] = ["E01", "E02", "E03", "E04", "E05", "E06", "E07", "E08"];
pub const SPLITS: [&str; 2] = ["development", "research-v1"];

#[derive(Clone, Debug, Eq, Ord, PartialEq, PartialOrd)]
pub struct GraphMetrics {
    pub order: usize,
    pub edge_count: usize,
    pub depth: usize,
    pub shortest_distance: usize,
    pub shortest_path_count: usize,
    pub all_route_count: usize,
    pub distractor_count: usize,
}

#[derive(Clone, Debug)]
pub struct Candidate {
    pub id: String,
    pub prompt: String,
    pub answer: String,
    pub split: &'static str,
    pub e_code: &'static str,
    pub group_id: String,
    pub match_group_id: String,
    pub task_template_id: String,
    pub normalized_question_sha256: String,
    pub query_signature: String,
    pub query_signature_sha256: String,
    pub prompt_sha256: String,
    pub canonical_graph_sha256: String,
    pub rendered_instance_sha256: String,
    pub source_id: String,
    pub graph: Graph,
    pub graph_metrics: GraphMetrics,
}

#[derive(Clone, Debug)]
pub struct Group {
    pub group_id: String,
    pub match_group_id: String,
    pub split: &'static str,
    pub e_code: &'static str,
    pub task_template_id: String,
    pub query_signature: String,
    pub query_signature_sha256: String,
    pub item_ids: [String; 2],
    pub graph_metrics: GraphMetrics,
}

#[derive(Clone, Debug, Eq, Ord, PartialEq, PartialOrd)]
struct MatchSignature {
    graph_metrics: GraphMetrics,
    answer: String,
}

#[derive(Clone, Debug)]
struct GraphCandidate {
    graph: Graph,
    metrics: GraphMetrics,
    answer: String,
    graph_sha256: String,
}

pub fn build() -> Result<(Vec<Candidate>, Vec<Group>)> {
    let graph_pool = graph_pool()?;
    let mut used_graphs = HashSet::new();
    let mut candidates = Vec::with_capacity(32);
    let mut groups = Vec::with_capacity(16);

    for split in SPLITS {
        for e_code in E_CODES {
            let (first, second) =
                choose_matched_graphs(&graph_pool, split, e_code, &mut used_graphs)?;
            let group_id = format!("cra-math-v1-{split}-{e_code}-pair-01");
            let template_id = task_template_id(e_code)?.to_owned();
            let query_signature = query_signature(e_code)?;
            let query_signature_sha256 = digest(query_signature.as_bytes());
            let mut pair_ids = Vec::with_capacity(2);
            for (member_index, graph_candidate) in [first, second].into_iter().enumerate() {
                let dynamic_answer =
                    exact::solve_dynamic_programming(&graph_candidate.graph, e_code)?;
                require(
                    dynamic_answer == graph_candidate.answer,
                    format!(
                        "enumeration and dynamic-programming answers differ for {split}/{e_code}"
                    ),
                )?;
                let question = render_question(e_code, &graph_candidate.graph)?;
                let prompt = render_prompt(&graph_candidate.graph, &question);
                let prompt_sha256 = digest(prompt.as_bytes());
                let normalized_question_sha256 = normalized_whitespace_sha256(&prompt);
                let source_id = format!(
                    "cra-math-v1/generated/{split}/{e_code}/pair-01/instance-{:02}",
                    member_index + 1
                );
                let rendered_instance = serde_json::to_vec(&json!({
                    "vertices": NODE_NAMES,
                    "edges": graph_candidate.graph.edge_text(),
                    "edge_order": "canonical_vertex_order"
                }))?;
                let candidate = Candidate {
                    id: prompt_sha256.clone(),
                    prompt,
                    answer: graph_candidate.answer,
                    split,
                    e_code,
                    group_id: group_id.clone(),
                    match_group_id: group_id.clone(),
                    task_template_id: template_id.clone(),
                    normalized_question_sha256,
                    query_signature: query_signature.clone(),
                    query_signature_sha256: query_signature_sha256.clone(),
                    prompt_sha256,
                    canonical_graph_sha256: graph_candidate.graph_sha256,
                    rendered_instance_sha256: digest(&rendered_instance),
                    source_id,
                    graph: graph_candidate.graph,
                    graph_metrics: graph_candidate.metrics,
                };
                pair_ids.push(candidate.id.clone());
                candidates.push(candidate);
            }
            require(pair_ids.len() == 2, "matched group must contain two items")?;
            let pair: [String; 2] = pair_ids.try_into().map_err(|_| "bad pair size")?;
            let group = Group {
                group_id: group_id.clone(),
                match_group_id: group_id,
                split,
                e_code,
                task_template_id: template_id,
                query_signature,
                query_signature_sha256,
                item_ids: pair,
                graph_metrics: graph_pool_metrics_for_pair(
                    &candidates[candidates.len() - 2],
                    &candidates[candidates.len() - 1],
                )?,
            };
            groups.push(group);
        }
    }

    require(candidates.len() == 32, "unexpected candidate point count")?;
    require(groups.len() == 16, "unexpected matched-group count")?;
    require(
        candidates
            .iter()
            .map(|candidate| candidate.canonical_graph_sha256.as_str())
            .collect::<HashSet<_>>()
            .len()
            == candidates.len(),
        "graph topology reused across development/research or groups",
    )?;
    Ok((candidates, groups))
}

fn graph_pool() -> Result<Vec<GraphCandidate>> {
    let masks = Graph::matrix_masks();
    let mut pool = Vec::new();
    let mut seen = BTreeSet::new();
    for matrix_1_mask in &masks {
        for matrix_2_mask in &masks {
            for detour_source in 4..=6 {
                let graph = Graph::new(*matrix_1_mask, *matrix_2_mask, detour_source);
                if !seen.insert(graph.canonical_bytes()) {
                    continue;
                }
                require(graph.is_dag(), "generated graph contains a cycle")?;
                let paths = exact::enumerate_paths(&graph, None, None);
                require(!paths.is_empty(), "generated graph has no target path")?;
                let shortest_distance = paths.iter().map(|path| path.len() - 1).min().unwrap();
                let shortest_path_count = paths
                    .iter()
                    .filter(|path| path.len() - 1 == shortest_distance)
                    .count();
                let depth = paths.iter().map(|path| path.len() - 1).max().unwrap();
                let route_nodes = paths
                    .iter()
                    .flat_map(|path| path.iter().copied())
                    .collect::<BTreeSet<_>>();
                let distractor_count = DISTRACTORS
                    .iter()
                    .filter(|node| !route_nodes.contains(node))
                    .count();
                let metrics = GraphMetrics {
                    order: NODE_NAMES.len(),
                    edge_count: graph.edges.len(),
                    depth,
                    shortest_distance,
                    shortest_path_count,
                    all_route_count: paths.len(),
                    distractor_count,
                };
                let dynamic_metrics =
                    exact::shortest_distance_and_count(&graph, SOURCE, TARGET, None, None)
                        .ok_or("dynamic solver found no generated route")?;
                require(
                    dynamic_metrics == (shortest_distance, shortest_path_count)
                        && exact::all_route_count(&graph) == paths.len(),
                    "enumeration and dynamic graph metrics disagree",
                )?;
                require(
                    metrics.order == 17
                        && metrics.edge_count == 23
                        && metrics.depth == 5
                        && metrics.shortest_distance == 4
                        && metrics.distractor_count == 4,
                    "generated graph escaped predeclared metric envelope",
                )?;
                pool.push(GraphCandidate {
                    graph_sha256: digest(&graph.canonical_bytes()),
                    answer: String::new(),
                    graph,
                    metrics,
                });
            }
        }
    }
    require(
        pool.len() > 1000,
        "graph parameter space is unexpectedly small",
    )?;
    Ok(pool)
}

fn choose_matched_graphs(
    pool: &[GraphCandidate],
    split: &'static str,
    e_code: &'static str,
    used_graphs: &mut HashSet<String>,
) -> Result<(GraphCandidate, GraphCandidate)> {
    let mut by_signature = BTreeMap::<MatchSignature, Vec<GraphCandidate>>::new();
    for candidate in pool {
        let mut candidate = candidate.clone();
        if e_code == "E05" && !candidate.graph.edges.contains(&(1, 4)) {
            continue;
        }
        candidate.answer = exact::solve_enumeration(&candidate.graph, e_code)?;
        let signature = MatchSignature {
            graph_metrics: candidate.metrics.clone(),
            answer: candidate.answer.clone(),
        };
        by_signature.entry(signature).or_default().push(candidate);
    }

    let mut options = Vec::new();
    for (signature, mut graphs) in by_signature {
        graphs.retain(|candidate| !used_graphs.contains(&candidate.graph_sha256));
        graphs.sort_by_cached_key(|candidate| {
            digest(
                format!(
                    "cra-math-v1-exam-candidate-r1|{split}|{e_code}|{}",
                    candidate.graph_sha256
                )
                .as_bytes(),
            )
        });
        if graphs.len() >= 2 {
            options.push((signature, graphs));
        }
    }
    options.sort_by_key(|(signature, graphs)| {
        digest(
            format!(
                "cra-math-v1-exam-candidate-r1|{split}|{e_code}|{}|{}|{}",
                signature.graph_metrics.shortest_path_count,
                signature.graph_metrics.all_route_count,
                graphs[0].graph_sha256
            )
            .as_bytes(),
        )
    });
    let (_, graphs) = options
        .into_iter()
        .next()
        .ok_or_else(|| format!("no matched graph pair found for {split} {e_code}"))?;
    let first = graphs[0].clone();
    let second = graphs[1].clone();
    require(
        first.graph_sha256 != second.graph_sha256,
        "matched pair reused a graph",
    )?;
    used_graphs.insert(first.graph_sha256.clone());
    used_graphs.insert(second.graph_sha256.clone());
    Ok((first, second))
}

fn graph_pool_metrics_for_pair(first: &Candidate, second: &Candidate) -> Result<GraphMetrics> {
    require(
        first.graph_metrics == second.graph_metrics,
        "matched graph metrics differ",
    )?;
    require(first.answer == second.answer, "matched item answers differ")?;
    Ok(first.graph_metrics.clone())
}

pub fn task_template_id(e_code: &str) -> Result<&'static str> {
    match e_code {
        "E01" => Ok("cra-math-v1/exact-dag/minimum-distance-v1"),
        "E02" => Ok("cra-math-v1/exact-dag/shortest-route-count-v1"),
        "E03" => Ok("cra-math-v1/exact-dag/all-simple-route-count-v1"),
        "E04" => Ok("cra-math-v1/exact-dag/shortest-routes-through-vertex-v1"),
        "E05" => Ok("cra-math-v1/exact-dag/shortest-routes-through-edge-v1"),
        "E06" => Ok("cra-math-v1/exact-dag/edge-deletion-shortest-route-count-v1"),
        "E07" => Ok("cra-math-v1/exact-dag/vertex-avoidance-shortest-route-count-v1"),
        "E08" => Ok("cra-math-v1/exact-dag/distractor-on-route-count-v1"),
        _ => Err(format!("unknown E code {e_code}").into()),
    }
}

fn query_signature(e_code: &str) -> Result<String> {
    Ok(match e_code {
        "E01" => "What is the minimum number of directed edges in a route from {source} to {target}?".to_owned(),
        "E02" => "How many distinct routes from {source} to {target} attain the minimum number of edges?".to_owned(),
        "E03" => "How many distinct simple directed routes from {source} to {target} exist, including longer routes?".to_owned(),
        "E04" => "Among the shortest routes from {source} to {target}, how many include vertex {pivot}?".to_owned(),
        "E05" => "Among the shortest routes from {source} to {target}, how many use directed edge {edge}?".to_owned(),
        "E06" => "After deleting the selected first-to-second-layer edge, how many shortest routes from {source} to {target} remain?".to_owned(),
        "E07" => "If visits to vertex {blocked} are forbidden, how many shortest routes from {source} to {target} remain?".to_owned(),
        "E08" => "How many listed distractor vertices lie on at least one simple directed route from {source} to {target}?".to_owned(),
        _ => return Err(format!("unknown E code {e_code}").into()),
    })
}

pub(super) fn render_question(e_code: &str, graph: &Graph) -> Result<String> {
    let selected = exact::selected_edge(graph)?;
    Ok(match e_code {
        "E01" => "What is the minimum number of directed edges in any route from S to T? Give one integer.".into(),
        "E02" => "How many distinct routes from S to T attain the minimum number of edges? Give one integer.".into(),
        "E03" => "How many distinct simple directed routes from S to T exist, counting both shortest and longer routes? Give one integer.".into(),
        "E04" => "Among the shortest routes from S to T, how many include vertex D? Give one integer.".into(),
        "E05" => "Among the shortest routes from S to T, how many use the directed edge A -> D? Give one integer.".into(),
        "E06" => format!("Delete the directed edge {} -> {}. How many shortest routes from S to T remain? Give one integer.", NODE_NAMES[selected.0], NODE_NAMES[selected.1]),
        "E07" => "Forbid visits to vertex D. How many shortest routes from S to T remain? Give one integer.".into(),
        "E08" => "How many of the listed distractor vertices Z, U, V, and W lie on at least one simple directed route from S to T? Give one integer.".into(),
        _ => return Err(format!("unknown E code {e_code}").into()),
    })
}

fn render_prompt(graph: &Graph, question: &str) -> String {
    let edges = graph.edge_text().join("\n");
    format!(
        "Use the directed graph below. Each listed edge can be followed only from its left endpoint to its right endpoint. A route is simple, so no vertex may repeat.\n\nEdges:\n{edges}\n\n{question}"
    )
}

pub fn graph_json(graph: &Graph) -> Value {
    json!({
        "vertices": NODE_NAMES,
        "edges": graph.edge_text(),
        "topological_order": graph.topological_order(),
        "edge_order_policy": "canonical_vertex_order",
        "parameterization": {
            "matrix_1_mask": graph.matrix_1_mask,
            "matrix_2_mask": graph.matrix_2_mask,
            "detour_source": NODE_NAMES[graph.detour_source]
        }
    })
}

pub fn metrics_json(metrics: &GraphMetrics) -> Value {
    json!({
        "order": metrics.order,
        "edge_count": metrics.edge_count,
        "depth": metrics.depth,
        "shortest_distance": metrics.shortest_distance,
        "shortest_path_count": metrics.shortest_path_count,
        "all_route_count": metrics.all_route_count,
        "distractor_count": metrics.distractor_count
    })
}

pub fn normalized_whitespace_sha256(text: &str) -> String {
    let normalized = text.split_whitespace().collect::<Vec<_>>().join(" ");
    digest(normalized.as_bytes())
}

pub fn exclusion_json(candidate: &Candidate, public_exact_hit: bool) -> Value {
    json!({
        "schema_version": 1,
        "id": candidate.id,
        "split": candidate.split,
        "e_code": candidate.e_code,
        "group_id": candidate.group_id,
        "match_group_id": candidate.match_group_id,
        "item_index_within_group": candidate.source_id.rsplit("instance-").next(),
        "task_template_id": candidate.task_template_id,
        "normalized_question_sha256": candidate.normalized_question_sha256,
        "query_signature": candidate.query_signature,
        "query_signature_sha256": candidate.query_signature_sha256,
        "prompt_sha256": candidate.prompt_sha256,
        "canonical_graph_sha256": candidate.canonical_graph_sha256,
        "canonical_instance_sha256": candidate.canonical_graph_sha256,
        "rendered_instance_sha256": candidate.rendered_instance_sha256,
        "source_id": candidate.source_id,
        "canonical_graph": graph_json(&candidate.graph),
        "graph_metrics": metrics_json(&candidate.graph_metrics),
        "iid_allowed_shared_templates": [candidate.task_template_id],
        "iid_claim": false,
        "iid_status": "not_sampled",
        "exclusion_unit": "match_group_id",
        "public_512_exact_prompt_hit": public_exact_hit,
        "training_source_exclusion": {
            "status": "not_checked",
            "reason": "no frozen training-source bundle or authoritative exclusion index was supplied"
        }
    })
}

pub fn group_json(group: &Group) -> Value {
    json!({
        "schema_version": 1,
        "group_id": group.group_id,
        "match_group_id": group.match_group_id,
        "split": group.split,
        "e_code": group.e_code,
        "task_template_id": group.task_template_id,
        "query_signature": group.query_signature,
        "query_signature_sha256": group.query_signature_sha256,
        "item_ids": group.item_ids,
        "graph_metrics": metrics_json(&group.graph_metrics),
        "within_split_matched_pair": true,
        "cross_split_counterpart": false,
        "iid_allowed_shared_templates": [group.task_template_id],
        "iid_claim": false,
        "iid_status": "not_sampled",
        "exclusion_unit": "match_group_id"
    })
}

fn require(ok: bool, message: impl Into<String>) -> Result<()> {
    if !ok {
        let message: String = message.into();
        return Err(message.into());
    }
    Ok(())
}
