use super::Result;
use super::graph::{DISTRACTORS, Graph, NODE_NAMES, SOURCE, TARGET};
use std::collections::VecDeque;

pub fn solve_enumeration(graph: &Graph, e_code: &str) -> Result<String> {
    let paths = enumerate_paths(graph, None, None);
    let shortest_len = paths
        .iter()
        .map(|path| path.len() - 1)
        .min()
        .ok_or("graph has no source-to-target route")?;
    let shortest = paths
        .iter()
        .filter(|path| path.len() - 1 == shortest_len)
        .collect::<Vec<_>>();
    let answer = match e_code {
        "E01" => shortest_len,
        "E02" => shortest.len(),
        "E03" => paths.len(),
        "E04" => shortest.iter().filter(|path| path.contains(&4)).count(),
        "E05" => shortest
            .iter()
            .filter(|path| path.windows(2).any(|pair| pair == [1, 4]))
            .count(),
        "E06" => {
            let removed = selected_edge(graph)?;
            let paths = enumerate_paths(graph, None, Some(removed));
            let distance = paths
                .iter()
                .map(|path| path.len() - 1)
                .min()
                .ok_or("edge removal disconnected source and target")?;
            paths
                .iter()
                .filter(|path| path.len() - 1 == distance)
                .count()
        }
        "E07" => {
            let paths = enumerate_paths(graph, Some(4), None);
            let distance = paths
                .iter()
                .map(|path| path.len() - 1)
                .min()
                .ok_or("banned-vertex graph has no source-to-target route")?;
            paths
                .iter()
                .filter(|path| path.len() - 1 == distance)
                .count()
        }
        "E08" => {
            let distractor_set = DISTRACTORS.into_iter().collect::<Vec<_>>();
            paths
                .iter()
                .flat_map(|path| path.iter().copied())
                .collect::<Vec<_>>()
                .into_iter()
                .filter(|node| distractor_set.contains(node))
                .collect::<std::collections::BTreeSet<_>>()
                .len()
        }
        _ => return Err(format!("unknown E code {e_code}").into()),
    };
    Ok(answer.to_string())
}

pub fn solve_dynamic_programming(graph: &Graph, e_code: &str) -> Result<String> {
    let (distance, shortest_count) = shortest_distance_and_count(graph, SOURCE, TARGET, None, None)
        .ok_or("graph has no source-to-target route")?;
    let answer = match e_code {
        "E01" => distance,
        "E02" => shortest_count,
        "E03" => all_route_count(graph),
        "E04" => shortest_routes_through_node(graph, 4, distance),
        "E05" => shortest_routes_through_edge(graph, (1, 4), distance),
        "E06" => {
            let removed = selected_edge(graph)?;
            shortest_distance_and_count(graph, SOURCE, TARGET, None, Some(removed))
                .ok_or("edge removal disconnected source and target")?
                .1
        }
        "E07" => {
            shortest_distance_and_count(graph, SOURCE, TARGET, Some(4), None)
                .ok_or("banned-vertex graph has no source-to-target route")?
                .1
        }
        "E08" => DISTRACTORS
            .into_iter()
            .filter(|node| {
                reachable(graph, SOURCE, *node, None, None)
                    && reachable(graph, *node, TARGET, None, None)
            })
            .count(),
        _ => return Err(format!("unknown E code {e_code}").into()),
    };
    Ok(answer.to_string())
}

pub fn enumerate_paths(
    graph: &Graph,
    blocked_node: Option<usize>,
    blocked_edge: Option<(usize, usize)>,
) -> Vec<Vec<usize>> {
    fn visit(
        graph: &Graph,
        node: usize,
        blocked_node: Option<usize>,
        blocked_edge: Option<(usize, usize)>,
        path: &mut Vec<usize>,
        output: &mut Vec<Vec<usize>>,
    ) {
        if node == TARGET {
            output.push(path.clone());
            return;
        }
        for &(from, to) in &graph.edges {
            if from != node
                || blocked_edge == Some((from, to))
                || blocked_node == Some(to)
                || path.contains(&to)
            {
                continue;
            }
            path.push(to);
            visit(graph, to, blocked_node, blocked_edge, path, output);
            path.pop();
        }
    }

    if blocked_node == Some(SOURCE) || blocked_node == Some(TARGET) {
        return Vec::new();
    }
    let mut output = Vec::new();
    visit(
        graph,
        SOURCE,
        blocked_node,
        blocked_edge,
        &mut vec![SOURCE],
        &mut output,
    );
    output
}

pub fn selected_edge(graph: &Graph) -> Result<(usize, usize)> {
    graph
        .edges
        .iter()
        .copied()
        .find(|(from, to)| (1..=3).contains(from) && (4..=6).contains(to))
        .ok_or_else(|| "no selectable first-to-second-layer edge".into())
}

pub fn shortest_distance_and_count(
    graph: &Graph,
    source: usize,
    target: usize,
    blocked_node: Option<usize>,
    blocked_edge: Option<(usize, usize)>,
) -> Option<(usize, usize)> {
    if blocked_node == Some(source) || blocked_node == Some(target) {
        return None;
    }
    let mut distances = vec![usize::MAX; NODE_NAMES.len()];
    let mut counts = vec![0usize; NODE_NAMES.len()];
    distances[source] = 0;
    counts[source] = 1;
    let mut queue = VecDeque::from([source]);
    while let Some(node) = queue.pop_front() {
        for &(from, to) in &graph.edges {
            if from != node || blocked_edge == Some((from, to)) || blocked_node == Some(to) {
                continue;
            }
            let next_distance = distances[node] + 1;
            if distances[to] == usize::MAX {
                distances[to] = next_distance;
                counts[to] = counts[node];
                queue.push_back(to);
            } else if distances[to] == next_distance {
                counts[to] += counts[node];
            }
        }
    }
    (distances[target] != usize::MAX).then_some((distances[target], counts[target]))
}

pub fn all_route_count(graph: &Graph) -> usize {
    let topological = [
        0usize, 1, 2, 3, 4, 5, 6, 7, 8, 9, 11, 12, 10, 13, 14, 15, 16,
    ];
    let mut count = vec![0usize; NODE_NAMES.len()];
    count[SOURCE] = 1;
    for node in topological {
        for &(from, to) in &graph.edges {
            if from == node {
                count[to] += count[node];
            }
        }
    }
    count[TARGET]
}

fn shortest_routes_through_node(graph: &Graph, pivot: usize, total_distance: usize) -> usize {
    let left = shortest_distance_and_count(graph, SOURCE, pivot, None, None);
    let right = shortest_distance_and_count(graph, pivot, TARGET, None, None);
    match (left, right) {
        (Some((left_distance, left_count)), Some((right_distance, right_count)))
            if left_distance + right_distance == total_distance =>
        {
            left_count * right_count
        }
        _ => 0,
    }
}

fn shortest_routes_through_edge(
    graph: &Graph,
    edge: (usize, usize),
    total_distance: usize,
) -> usize {
    if !graph.edges.contains(&edge) {
        return 0;
    }
    let left = shortest_distance_and_count(graph, SOURCE, edge.0, None, None);
    let right = shortest_distance_and_count(graph, edge.1, TARGET, None, None);
    match (left, right) {
        (Some((left_distance, left_count)), Some((right_distance, right_count)))
            if left_distance + 1 + right_distance == total_distance =>
        {
            left_count * right_count
        }
        _ => 0,
    }
}

fn reachable(
    graph: &Graph,
    source: usize,
    target: usize,
    blocked_node: Option<usize>,
    blocked_edge: Option<(usize, usize)>,
) -> bool {
    if blocked_node == Some(source) || blocked_node == Some(target) {
        return false;
    }
    let mut visited = vec![false; NODE_NAMES.len()];
    visited[source] = true;
    let mut queue = VecDeque::from([source]);
    while let Some(node) = queue.pop_front() {
        if node == target {
            return true;
        }
        for &(from, to) in &graph.edges {
            if from == node
                && blocked_edge != Some((from, to))
                && blocked_node != Some(to)
                && !visited[to]
            {
                visited[to] = true;
                queue.push_back(to);
            }
        }
    }
    false
}
