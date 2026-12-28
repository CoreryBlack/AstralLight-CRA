use crate::ir::{Dims, Edge, Node, Path, Task, compute_dims, sha};
use crate::rng::Rng;
use crate::stages::Stage;
use crate::value::{Value, add, checked_add, checked_mul_add, mod_positive, mul, sub};

pub const TRAIN_TEMPLATES: [&str; 3] = ["t0", "t1", "t2"];
pub const RESERVED_TEMPLATES: [&str; 3] = ["t3", "t4", "t5"];

fn id_for(seed: u64, body: &str) -> String {
    sha(format!("{seed}/{body}"))
}

fn answer_text(value: &Value) -> String {
    match value {
        Value::Rat(n, d) => format!("{n}/{d}"),
        other => other.to_string(),
    }
}

fn finish(mut task: Task, constraints: u64, novelty: u64) -> Task {
    let spans = task
        .nodes
        .iter()
        .filter_map(|node| {
            task.problem
                .find(&node.clause)
                .map(|start| (node.id.clone(), start, start + node.clause.len()))
        })
        .collect::<Vec<_>>();
    task.aux_entity_spans = spans;
    task.id = id_for(
        task.seed,
        &format!(
            "{}/{}/{}/{}/{}/{}",
            task.recipe,
            task.renderer,
            task.template_id,
            task.problem,
            task.solution,
            task.answer_text
        ),
    );
    compute_dims(&mut task, novelty, constraints);
    for node in &task.nodes {
        if node.kind == "op" {
            if let Some(position) = task.problem.find(&node.clause) {
                let _ = position;
            }
        }
    }
    task
}

fn numbered(steps: &[String]) -> String {
    steps
        .iter()
        .enumerate()
        .map(|(i, step)| format!("{}. {step}", i + 1))
        .collect::<Vec<_>>()
        .join("\n")
}

fn capitalize(text: &str) -> String {
    let mut chars = text.chars();
    match chars.next() {
        Some(first) => first.to_uppercase().collect::<String>() + chars.as_str(),
        None => String::new(),
    }
}

#[derive(Clone, Debug)]
pub struct ChainPlan {
    pub start: i64,
    pub stages: Vec<Stage>,
    pub template: &'static str,
    pub renderer: &'static str,
}

impl ChainPlan {
    #[cfg(test)]
    pub fn random(
        seed: u64,
        max_stages: usize,
        kinds: &[&'static str],
        template: &'static str,
        renderer: &'static str,
    ) -> Option<Self> {
        for attempt in 0..200u64 {
            let mut rng = Rng::new(seed.wrapping_add(attempt.wrapping_mul(0x9e37)));
            let count = rng.range(1, max_stages as i64) as usize;
            let start = rng.range(2, 30);
            let mut stages = Vec::with_capacity(count);
            let mut value = start;
            let mut ok = true;
            for _ in 0..count {
                let kind = *rng.choose(kinds);
                let Some(stage) = Stage::random(kind, &mut rng) else {
                    ok = false;
                    break;
                };
                match stage.apply(value) {
                    Ok(next) if next.abs() <= 1_000_000 => {
                        value = next;
                        stages.push(stage);
                    }
                    _ => {
                        ok = false;
                        break;
                    }
                }
            }
            if ok && !stages.is_empty() {
                return Some(Self {
                    start,
                    stages,
                    template,
                    renderer,
                });
            }
        }
        None
    }

    pub fn run(&self) -> Option<i64> {
        let mut value = self.start;
        for stage in &self.stages {
            value = stage.apply(value).ok()?;
        }
        Some(value)
    }
}

fn chain_question(template: &str) -> &'static str {
    match template {
        "t0" => "What is the value after all the steps?",
        "t1" => "Report the final value.",
        "t2" => "What is the final value of the state?",
        "t3" => "Give the amount that remains at the end.",
        "t4" => "State the final quantity.",
        _ => "What is the resulting value?",
    }
}

pub fn chain(plan: &ChainPlan, seed: u64, cluster: &str, novelty: u64) -> Option<Task> {
    let final_value = plan.run()?;
    let mut nodes = vec![Node {
        id: "x".into(),
        kind: "entity",
        op: "initial",
        inputs: vec![],
        value: Value::Int(plan.start),
        params: vec![],
        clause: format!("The initial value is {}.", plan.start),
        marker: String::new(),
        state_update: false,
    }];
    let mut value = plan.start;
    let mut steps = vec![format!("Begin with the initial value {}.", plan.start)];
    let mut clauses = Vec::new();
    for (index, stage) in plan.stages.iter().enumerate() {
        let next = stage.apply(value).ok()?;
        let clause = if index == 0 {
            capitalize(&stage.clause(false))
        } else {
            stage.clause(true)
        };
        clauses.push(clause.clone());
        let id = format!("s{}", index + 1);
        nodes.push(Node {
            id: id.clone(),
            kind: "op",
            op: stage.kind,
            inputs: vec![if index == 0 {
                "x".into()
            } else {
                format!("s{index}")
            }],
            value: Value::Int(next),
            params: stage.params.to_vec(),
            clause,
            marker: stage.marker(value, next),
            state_update: true,
        });
        steps.push(format!(
            "{}. The value becomes {next}.",
            stage.marker(value, next)
        ));
        value = next;
    }
    if value != final_value {
        return None;
    }
    steps.push(format!(
        "Reapplying every step from {} reproduces {final_value}.",
        plan.start
    ));
    let question = chain_question(plan.template);
    let problem = format!(
        "Problem: A process uses whole numbers only. The initial value is {}. {} {}",
        plan.start,
        clauses.join(" "),
        question
    );
    let solution = format!(
        "Solution:\n{}\nAnswer: {}",
        numbered(&steps),
        answer_text(&Value::Int(final_value))
    );
    let target = nodes.last()?.id.clone();
    let mut task = Task {
        id: String::new(),
        cluster: cluster.to_owned(),
        recipe: "chain",
        category: if plan.stages.len() == 1 {
            "base"
        } else {
            "composition"
        },
        renderer: plan.renderer,
        template_id: plan.template,
        stratum: "iid",
        seed,
        nodes,
        edges: Vec::new(),
        target,
        answer: Value::Int(final_value),
        checks: (1..=plan.stages.len()).map(|i| format!("s{i}")).collect(),
        dims: Dims::default(),
        paths: vec![Path {
            id: "p1",
            ops: (1..=plan.stages.len()).map(|i| format!("s{i}")).collect(),
            kind: "standard",
        }],
        problem,
        solution,
        answer_text: answer_text(&Value::Int(final_value)),
        question: question.to_owned(),
        irrelevant: Vec::new(),
        pair: None,
        aux_entity_spans: Vec::new(),
        aux_candidates: Vec::new(),
        aux_state: Vec::new(),
    };
    for edge_index in 0..plan.stages.len() {
        task.edges.push(Edge {
            from: if edge_index == 0 {
                "x".into()
            } else {
                format!("s{edge_index}")
            },
            to: format!("s{}", edge_index + 1),
            relation: "state_depends_on_previous",
        });
    }
    Some(finish(task, 0, novelty))
}

#[derive(Clone, Debug)]
pub struct TreePlan {
    pub start: i64,
    pub branch_a: Vec<Stage>,
    pub branch_b: Vec<Stage>,
    pub combine: char,
    pub template: &'static str,
}

impl TreePlan {
    pub fn random(seed: u64, kinds: &[&'static str], template: &'static str) -> Option<Self> {
        for attempt in 0..300u64 {
            let mut rng = Rng::new(seed.wrapping_add(attempt.wrapping_mul(0x51ed)));
            let start = rng.range(2, 24);
            let make = |rng: &mut Rng| -> Option<Vec<Stage>> {
                let count = rng.range(1, 2) as usize;
                let mut stages = Vec::new();
                let mut value = start;
                for _ in 0..count {
                    let stage = Stage::random(rng.choose::<&str>(kinds), rng)?;
                    value = stage.apply(value).ok()?;
                    if value.abs() > 1_000_000 {
                        return None;
                    }
                    stages.push(stage);
                }
                Some(stages)
            };
            let Some(a) = make(&mut rng) else { continue };
            let Some(b) = make(&mut rng) else { continue };
            let combine = *rng.choose(&['+', '*', '-']);
            return Some(Self {
                start,
                branch_a: a,
                branch_b: b,
                combine,
                template,
            });
        }
        None
    }

    fn values(&self) -> Option<(i64, i64, i64)> {
        let apply = |stages: &[Stage]| {
            let mut value = self.start;
            for stage in stages {
                value = stage.apply(value).ok()?;
            }
            Some(value)
        };
        let a = apply(&self.branch_a)?;
        let b = apply(&self.branch_b)?;
        let result = match self.combine {
            '+' => checked_add(a, b).ok()?,
            '*' => checked_mul_add(a, b).ok()?,
            '-' => checked_add(a, -b).ok()?,
            _ => return None,
        };
        if result.abs() > 1_000_000 {
            return None;
        }
        Some((a, b, result))
    }
}

pub fn tree(plan: &TreePlan, seed: u64, cluster: &str, novelty: u64) -> Option<Task> {
    let (a_value, b_value, result) = plan.values()?;
    let mut nodes = vec![Node {
        id: "x".into(),
        kind: "entity",
        op: "initial",
        inputs: vec![],
        value: Value::Int(plan.start),
        params: vec![],
        clause: format!("The initial value is {}.", plan.start),
        marker: String::new(),
        state_update: false,
    }];
    let branch = |prefix: &str, stages: &[Stage], nodes: &mut Vec<Node>| -> Option<i64> {
        let mut value = plan.start;
        for (index, stage) in stages.iter().enumerate() {
            let next = stage.apply(value).ok()?;
            let input = if index == 0 {
                "x".to_string()
            } else {
                format!("{prefix}{index}")
            };
            let id = format!("{prefix}{}", index + 1);
            nodes.push(Node {
                id,
                kind: "op",
                op: stage.kind,
                inputs: vec![input],
                value: Value::Int(next),
                params: stage.params.to_vec(),
                clause: stage.clause(index != 0),
                marker: stage.marker(value, next),
                state_update: true,
            });
            value = next;
        }
        Some(value)
    };
    let a_check = branch("a", &plan.branch_a, &mut nodes)?;
    let b_check = branch("b", &plan.branch_b, &mut nodes)?;
    if (a_check, b_check) != (a_value, b_value) {
        return None;
    }
    let combine_clause = match plan.combine {
        '+' => "add the value of branch B to the value of branch A.",
        '*' => "multiply the value of branch A by the value of branch B.",
        _ => "subtract the value of branch B from the value of branch A.",
    };
    let combine_marker = match plan.combine {
        '+' => format!("{a_value} + {b_value} = {result}"),
        '*' => format!("{a_value} × {b_value} = {result}"),
        _ => format!("{a_value} - {b_value} = {result}"),
    };
    nodes.push(Node {
        id: "combine".into(),
        kind: "op",
        op: match plan.combine {
            '+' => "combine_add",
            '*' => "combine_mul",
            _ => "combine_sub",
        },
        inputs: vec![
            format!("a{}", plan.branch_a.len()),
            format!("b{}", plan.branch_b.len()),
        ],
        value: Value::Int(result),
        params: vec![],
        clause: combine_clause.to_owned(),
        marker: combine_marker.clone(),
        state_update: false,
    });
    let a_clauses = plan
        .branch_a
        .iter()
        .enumerate()
        .map(|(i, s)| s.clause(i != 0))
        .collect::<Vec<_>>()
        .join(" ");
    let b_clauses = plan
        .branch_b
        .iter()
        .enumerate()
        .map(|(i, s)| s.clause(i != 0))
        .collect::<Vec<_>>()
        .join(" ");
    let question = match plan.template {
        "t0" => "What is the final value?",
        "t1" => "Report the value produced by the two branches together.",
        "t2" => "What is the combined result?",
        "t3" => "State the final amount after both branches are combined.",
        _ => "Give the combined value.",
    };
    let problem = format!(
        "Problem: The initial value is {}. In branch A, {a_clauses} In branch B, {b_clauses} Then {combine_clause} {question}",
        plan.start
    );
    let steps = vec![
        format!(
            "Branch A: {} = {a_value}.",
            marker_chain(&plan.branch_a, plan.start, a_value)
        ),
        format!(
            "Branch B: {} = {b_value}.",
            marker_chain(&plan.branch_b, plan.start, b_value)
        ),
        format!("Combine: {combine_marker}."),
        format!(
            "Recomputing both branches from {} gives the same combined value {result}.",
            plan.start
        ),
    ];
    let solution = format!(
        "Solution:\n{}\nAnswer: {}",
        numbered(&steps),
        answer_text(&Value::Int(result))
    );
    let mut task = Task {
        id: String::new(),
        cluster: cluster.to_owned(),
        recipe: "tree",
        category: "composition",
        renderer: "tree",
        template_id: plan.template,
        stratum: "iid",
        seed,
        nodes,
        edges: Vec::new(),
        target: "combine".into(),
        answer: Value::Int(result),
        checks: vec![
            format!("a{}", plan.branch_a.len()),
            format!("b{}", plan.branch_b.len()),
            "combine".into(),
        ],
        dims: Dims::default(),
        paths: vec![
            Path {
                id: "a",
                ops: (1..=plan.branch_a.len()).map(|i| format!("a{i}")).collect(),
                kind: "branch",
            },
            Path {
                id: "b",
                ops: (1..=plan.branch_b.len()).map(|i| format!("b{i}")).collect(),
                kind: "branch",
            },
        ],
        problem,
        solution,
        answer_text: answer_text(&Value::Int(result)),
        question: question.to_owned(),
        irrelevant: Vec::new(),
        pair: None,
        aux_entity_spans: Vec::new(),
        aux_candidates: Vec::new(),
        aux_state: Vec::new(),
    };
    for stage_index in 0..plan.branch_a.len() {
        task.edges.push(Edge {
            from: if stage_index == 0 {
                "x".into()
            } else {
                format!("a{stage_index}")
            },
            to: format!("a{}", stage_index + 1),
            relation: "branch_a_dependency",
        });
    }
    for stage_index in 0..plan.branch_b.len() {
        task.edges.push(Edge {
            from: if stage_index == 0 {
                "x".into()
            } else {
                format!("b{stage_index}")
            },
            to: format!("b{}", stage_index + 1),
            relation: "branch_b_dependency",
        });
    }
    Some(finish(task, 0, novelty))
}

fn marker_chain(stages: &[Stage], start: i64, end: i64) -> String {
    if stages.is_empty() {
        return start.to_string();
    }
    let mut parts = Vec::new();
    let mut value = start;
    for stage in stages {
        let next = stage.apply(value).unwrap_or(value);
        parts.push(stage.marker(value, next));
        value = next;
    }
    debug_assert_eq!(value, end);
    parts.join("; ")
}

#[derive(Clone, Debug)]
pub struct RecurrencePlan {
    pub start: i64,
    pub add: i64,
    pub modulus: i64,
    pub steps: usize,
    pub template: &'static str,
}

impl RecurrencePlan {
    pub fn random(seed: u64, min_steps: usize, max_steps: usize, modulus_max: i64) -> Option<Self> {
        for attempt in 0..100u64 {
            let mut rng = Rng::new(seed.wrapping_add(attempt.wrapping_mul(0x2f1d)));
            let plan = Self {
                start: rng.range(2, 60),
                add: rng.range(0, 40),
                modulus: rng.range(17, modulus_max),
                steps: rng.range(min_steps as i64, max_steps as i64) as usize,
                template: *rng.choose(&TRAIN_TEMPLATES),
            };
            if plan.run().is_some() {
                return Some(plan);
            }
        }
        None
    }

    pub fn trace(&self) -> Option<Vec<i64>> {
        let mut values = vec![self.start];
        for _ in 0..self.steps {
            let last = *values.last()?;
            let square = checked_mul_add(last, last).ok()?;
            let shifted = checked_add(square, self.add).ok()?;
            values.push(mod_positive(shifted, self.modulus).ok()?);
        }
        Some(values)
    }

    pub fn run(&self) -> Option<i64> {
        self.trace()?.last().copied()
    }
}

pub fn recurrence(
    plan: &RecurrencePlan,
    seed: u64,
    cluster: &str,
    stratum: &'static str,
) -> Option<Task> {
    let trace = plan.trace()?;
    let rule = format!(
        "For every integer t at least 0, s(t+1) = (s(t)^2 + {}) mod {}.",
        plan.add, plan.modulus
    );
    let mut nodes = vec![Node {
        id: "s0".into(),
        kind: "entity",
        op: "initial",
        inputs: vec![],
        value: Value::Int(plan.start),
        params: vec![],
        clause: format!("Let s(0) = {}.", plan.start),
        marker: String::new(),
        state_update: false,
    }];
    let mut steps = vec![format!("Start from s(0) = {}.", plan.start)];
    for t in 1..=plan.steps {
        let previous = trace[t - 1];
        let next = trace[t];
        let square = previous * previous + plan.add;
        nodes.push(Node {
            id: format!("s{t}"),
            kind: "op",
            op: "state_step",
            inputs: vec![format!("s{}", t - 1)],
            value: Value::Int(next),
            params: vec![plan.add, plan.modulus],
            clause: rule.clone(),
            marker: format!(
                "s({t}) = ({previous}^2 + {}) mod {} = {next}",
                plan.add, plan.modulus
            ),
            state_update: true,
        });
        steps.push(format!(
            "At t = {t}: {previous}^2 + {} = {square}; {square} mod {} = {next}.",
            plan.add, plan.modulus
        ));
    }
    let answer = trace[plan.steps];
    steps.push(format!(
        "Recomputing the same {0} updates from {1} gives s({0}) = {answer}.",
        plan.steps, plan.start
    ));
    let question = format!("What is s({})?", plan.steps);
    let problem = format!("Problem: Let s(0) = {}. {rule} {question}", plan.start);
    let solution = format!(
        "Solution:\n{}\nAnswer: {}",
        numbered(&steps),
        answer_text(&Value::Int(answer))
    );
    let mut task = Task {
        id: String::new(),
        cluster: cluster.to_owned(),
        recipe: "recurrence",
        category: "recursive",
        renderer: "state",
        template_id: plan.template,
        stratum,
        seed,
        nodes,
        edges: Vec::new(),
        target: format!("s{}", plan.steps),
        answer: Value::Int(answer),
        checks: (1..=plan.steps).map(|t| format!("s{t}")).collect(),
        dims: Dims::default(),
        paths: vec![Path {
            id: "p1",
            ops: (1..=plan.steps).map(|t| format!("s{t}")).collect(),
            kind: "iterative",
        }],
        problem,
        solution,
        answer_text: answer_text(&Value::Int(answer)),
        question,
        irrelevant: Vec::new(),
        pair: None,
        aux_entity_spans: Vec::new(),
        aux_candidates: Vec::new(),
        aux_state: (1..=plan.steps)
            .map(|t| (format!("s{}", t - 1), format!("s{t}"), "state_step".into()))
            .collect(),
    };
    for t in 1..=plan.steps {
        task.edges.push(Edge {
            from: format!("s{}", t - 1),
            to: format!("s{t}"),
            relation: "state_transition",
        });
    }
    Some(finish(task, 0, 2))
}

#[derive(Clone, Debug)]
pub struct DagPlan {
    pub weights: Vec<(usize, usize, i64)>,
    pub count_routes: bool,
    pub template: &'static str,
}

pub const DAG_NODES: [&str; 7] = ["S", "V1", "V2", "V3", "V4", "V5", "T"];

impl DagPlan {
    pub fn random(seed: u64, count_routes: bool) -> Option<Self> {
        let mut rng = Rng::new(seed);
        let base = [
            (0, 1),
            (0, 2),
            (1, 3),
            (2, 3),
            (3, 4),
            (4, 6),
            (1, 5),
            (5, 6),
            (2, 4),
        ];
        let mut weights = base
            .iter()
            .map(|(a, b)| (*a, *b, rng.range(1, 9)))
            .collect::<Vec<_>>();
        rng.shuffle(&mut weights);
        Some(Self {
            weights,
            count_routes,
            template: *rng.choose(&TRAIN_TEMPLATES),
        })
    }

    pub fn routes(&self) -> Vec<Vec<usize>> {
        let mut routes = Vec::new();
        let mut stack = vec![(0usize, vec![0usize])];
        while let Some((node, path)) = stack.pop() {
            if node == 6 {
                routes.push(path);
                continue;
            }
            for (a, b, _) in &self.weights {
                if *a == node {
                    let mut next = path.clone();
                    next.push(*b);
                    stack.push((*b, next));
                }
            }
        }
        routes
    }

    pub fn shortest(&self) -> Option<(i64, Vec<usize>)> {
        let mut best: Option<(i64, Vec<usize>)> = None;
        for route in self.routes() {
            let mut total = 0i64;
            for pair in route.windows(2) {
                let weight = self
                    .weights
                    .iter()
                    .find(|(a, b, _)| *a == pair[0] && *b == pair[1])
                    .map(|(_, _, w)| *w)?;
                total += weight;
            }
            if best.as_ref().is_none_or(|(current, _)| total < *current) {
                best = Some((total, route));
            }
        }
        best
    }
}

pub fn dag(
    plan: &DagPlan,
    seed: u64,
    cluster: &str,
    stratum: &'static str,
    irrelevant: &[String],
) -> Option<Task> {
    let (answer, route) = if plan.count_routes {
        (plan.routes().len() as i64, Vec::new())
    } else {
        plan.shortest()?
    };
    let mut nodes = vec![Node {
        id: "S".into(),
        kind: "entity",
        op: "source",
        inputs: vec![],
        value: Value::Int(0),
        params: vec![],
        clause: "The route starts at S and ends at T.".to_owned(),
        marker: String::new(),
        state_update: false,
    }];
    let mut edges = Vec::new();
    let mut lines = Vec::new();
    for (a, b, w) in &plan.weights {
        lines.push(format!("{} -> {} ({w})", DAG_NODES[*a], DAG_NODES[*b]));
        edges.push(Edge {
            from: DAG_NODES[*a].to_owned(),
            to: DAG_NODES[*b].to_owned(),
            relation: "weighted_edge",
        });
    }
    let question = if plan.count_routes {
        match plan.template {
            "t0" => "How many directed routes from S to T are there?",
            "t1" => "Count the routes that begin at S and end at T.",
            "t2" => "What is the number of routes from S to T?",
            _ => "Give the number of directed routes from S to T.",
        }
    } else {
        match plan.template {
            "t0" => "What is the minimum total weight of a route from S to T?",
            "t1" => "Find the smallest possible total weight of a route from S to T.",
            "t2" => "Among all routes from S to T, what is the minimum total weight?",
            _ => "Give the minimum total weight of a route from S to T.",
        }
    };
    let ask = if plan.count_routes {
        "Ask: route count."
    } else {
        "Ask: minimum weight."
    };
    let problem = format!(
        "Problem: A directed network has the following weighted edges. Each edge may be followed only from its left endpoint to its right endpoint. {question} {ask}\nEdges:\n{}\n{}",
        lines.join("\n"),
        irrelevant.join(" ")
    );
    let solution = if plan.count_routes {
        let count = plan.routes().len();
        format!(
            "Solution:\n{}\nAnswer: {count}",
            numbered(&[
                "List the routes from S to T by extending each partial route only along outgoing edges.".into(),
                format!("There are {count} distinct routes from S to T."),
                format!("Re-enumerating the same edges gives the same count {count}."),
            ])
        )
    } else {
        let mut steps = Vec::new();
        let route_text = route
            .iter()
            .map(|n| DAG_NODES[*n])
            .collect::<Vec<_>>()
            .join(" -> ");
        steps.push(format!(
            "Inspect the routes from S to T; one shortest route is {route_text}."
        ));
        let mut total = 0;
        for pair in route.windows(2) {
            let weight = plan
                .weights
                .iter()
                .find(|(a, b, _)| {
                    DAG_NODES[*a] == DAG_NODES[pair[0]] && DAG_NODES[*b] == DAG_NODES[pair[1]]
                })
                .map(|(_, _, w)| *w)?;
            total += weight;
            steps.push(format!(
                "Add the weight {weight} on {} -> {}; the running total is {total}.",
                DAG_NODES[pair[0]], DAG_NODES[pair[1]]
            ));
        }
        steps.push(format!("No other route has a smaller total than {total}."));
        format!("Solution:\n{}\nAnswer: {total}", numbered(&steps))
    };
    nodes.push(Node {
        id: "T".into(),
        kind: "entity",
        op: "target",
        inputs: vec!["S".into()],
        value: Value::Int(answer),
        params: vec![],
        clause: "The route starts at S and ends at T.".to_owned(),
        marker: String::new(),
        state_update: false,
    });
    let task = Task {
        id: String::new(),
        cluster: cluster.to_owned(),
        recipe: "dag",
        category: "constraint",
        renderer: "dag",
        template_id: plan.template,
        stratum,
        seed,
        nodes: {
            nodes[0].marker = "Start at S with total 0.".to_owned();
            nodes
        },
        edges,
        target: "T".into(),
        answer: Value::Int(answer),
        checks: Vec::new(),
        dims: Dims::default(),
        paths: if plan.count_routes {
            Vec::new()
        } else {
            vec![Path {
                id: "p1",
                ops: route.iter().map(|n| DAG_NODES[*n].to_owned()).collect(),
                kind: "shortest_discovered",
            }]
        },
        problem,
        solution,
        answer_text: answer_text(&Value::Int(answer)),
        question: question.to_owned(),
        irrelevant: irrelevant.to_vec(),
        pair: None,
        aux_entity_spans: Vec::new(),
        aux_candidates: Vec::new(),
        aux_state: Vec::new(),
    };
    Some(finish(task, 0, 1))
}

#[derive(Clone, Debug)]
pub struct SetsPlan {
    pub a: Vec<i64>,
    pub b: Vec<i64>,
    pub op: char,
    pub template: &'static str,
}

impl SetsPlan {
    pub fn random(seed: u64) -> Self {
        let mut rng = Rng::new(seed);
        let mut a = (1..=15).filter(|_| rng.chance(45)).collect::<Vec<_>>();
        let mut b = (1..=15).filter(|_| rng.chance(45)).collect::<Vec<_>>();
        for set in [&mut a, &mut b] {
            if set.is_empty() {
                set.push(rng.range(1, 15));
            }
            set.sort_unstable();
            set.dedup();
        }
        Self {
            a,
            b,
            op: *rng.choose(&['i', 'u', 'd']),
            template: *rng.choose(&TRAIN_TEMPLATES),
        }
    }

    fn answer(&self) -> (i64, Vec<i64>) {
        let a = self
            .a
            .iter()
            .copied()
            .collect::<std::collections::BTreeSet<_>>();
        let b = self
            .b
            .iter()
            .copied()
            .collect::<std::collections::BTreeSet<_>>();
        let values = match self.op {
            'i' => a.intersection(&b).copied().collect::<Vec<_>>(),
            'u' => a.union(&b).copied().collect::<Vec<_>>(),
            _ => a.difference(&b).copied().collect::<Vec<_>>(),
        };
        (values.len() as i64, values)
    }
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

pub fn sets(plan: &SetsPlan, seed: u64, cluster: &str, stratum: &'static str) -> Option<Task> {
    let (answer, values) = plan.answer();
    let symbol = match plan.op {
        'i' => "∩",
        'u' => "∪",
        _ => "\\",
    };
    let name = match plan.op {
        'i' => "intersection",
        'u' => "union",
        _ => "set difference",
    };
    let question = match plan.template {
        "t0" => format!("How many elements are in A {symbol} B?"),
        "t1" => format!("What is the size of the {name} of A and B?"),
        "t2" => format!("Count the elements of A {symbol} B."),
        "t3" => format!("State the number of items in A {symbol} B."),
        _ => format!("Give |A {symbol} B|."),
    };
    let question = format!("{question} Compute A {symbol} B.");
    let problem = format!(
        "Problem: Consider the two sets A = {} and B = {}. {question}",
        set_text(&plan.a),
        set_text(&plan.b)
    );
    let steps = vec![
        format!(
            "Compare the listed elements: the {name} is {}.",
            set_text(&values)
        ),
        format!("The {name} contains {answer} elements."),
        format!(
            "Recomputing membership from A = {} and B = {} gives the same set.",
            set_text(&plan.a),
            set_text(&plan.b)
        ),
    ];
    let solution = format!("Solution:\n{}\nAnswer: {answer}", numbered(&steps));
    let task = Task {
        id: String::new(),
        cluster: cluster.to_owned(),
        recipe: "sets",
        category: "base",
        renderer: "sets",
        template_id: plan.template,
        stratum,
        seed,
        nodes: vec![
            Node {
                id: "A".into(),
                kind: "entity",
                op: "set_literal",
                inputs: vec![],
                value: Value::Set(plan.a.clone()),
                params: plan.a.clone(),
                clause: format!("A = {}", set_text(&plan.a)),
                marker: String::new(),
                state_update: false,
            },
            Node {
                id: "B".into(),
                kind: "entity",
                op: "set_literal",
                inputs: vec![],
                value: Value::Set(plan.b.clone()),
                params: plan.b.clone(),
                clause: format!("B = {}", set_text(&plan.b)),
                marker: String::new(),
                state_update: false,
            },
            Node {
                id: "result".into(),
                kind: "op",
                op: match plan.op {
                    'i' => "intersect",
                    'u' => "union",
                    _ => "difference",
                },
                inputs: vec!["A".into(), "B".into()],
                value: Value::Int(answer),
                params: vec![],
                clause: question.clone(),
                marker: format!("|A {symbol} B| = {answer}"),
                state_update: false,
            },
        ],
        edges: vec![
            Edge {
                from: "A".into(),
                to: "result".into(),
                relation: "set_operand",
            },
            Edge {
                from: "B".into(),
                to: "result".into(),
                relation: "set_operand",
            },
        ],
        target: "result".into(),
        answer: Value::Int(answer),
        checks: vec!["result".into()],
        dims: Dims::default(),
        paths: vec![Path {
            id: "p1",
            ops: vec!["result".into()],
            kind: "standard",
        }],
        problem,
        solution,
        answer_text: answer_text(&Value::Int(answer)),
        question,
        irrelevant: Vec::new(),
        pair: None,
        aux_entity_spans: Vec::new(),
        aux_candidates: Vec::new(),
        aux_state: Vec::new(),
    };
    Some(finish(task, 2, 0))
}

#[derive(Clone, Debug)]
pub struct IntervalPlan {
    pub low: i64,
    pub high: i64,
    pub divisor: i64,
    pub template: &'static str,
}

impl IntervalPlan {
    pub fn random(seed: u64) -> Self {
        let mut rng = Rng::new(seed);
        let low = rng.range(-40, 10);
        let high = low + rng.range(20, 80);
        Self {
            low,
            high,
            divisor: rng.range(2, 9),
            template: *rng.choose(&TRAIN_TEMPLATES),
        }
    }

    pub fn answer(&self) -> i64 {
        (self.low..=self.high)
            .filter(|x| x % self.divisor != 0)
            .count() as i64
    }
}

pub fn interval(
    plan: &IntervalPlan,
    seed: u64,
    cluster: &str,
    stratum: &'static str,
) -> Option<Task> {
    let total = plan.high - plan.low + 1;
    let excluded = plan.high.div_euclid(plan.divisor) - (plan.low - 1).div_euclid(plan.divisor);
    let answer = total - excluded;
    if answer != plan.answer() {
        return None;
    }
    let question = match plan.template {
        "t0" => format!(
            "How many integers x satisfy both x ≥ {} and x ≤ {} while x is not a multiple of {}?",
            plan.low, plan.high, plan.divisor
        ),
        "t1" => format!(
            "Count the integers from {} through {} that are not multiples of {}.",
            plan.low, plan.high, plan.divisor
        ),
        "t2" => format!(
            "Among the integers between {} and {} inclusive, how many are not divisible by {}?",
            plan.low, plan.high, plan.divisor
        ),
        "t3" => format!(
            "State how many integers x satisfy {} ≤ x ≤ {} and {} does not divide x.",
            plan.low, plan.high, plan.divisor
        ),
        _ => format!(
            "Give the count of integers in [{}, {}] not divisible by {}.",
            plan.low, plan.high, plan.divisor
        ),
    };
    let canonical = format!(
        " Constraints: x ≥ {}, x ≤ {}, and x is not a multiple of {}.",
        plan.low, plan.high, plan.divisor
    );
    let question = format!("{question}{canonical}");
    let problem = format!("Problem: {question}");
    let steps = vec![
        format!(
            "The interval contains {} - {} + 1 = {total} integers.",
            plan.high, plan.low
        ),
        format!(
            "Multiples of {} in the interval: {} of them.",
            plan.divisor, excluded
        ),
        format!("So the count is {total} - {excluded} = {answer}."),
        format!(
            "Enumerating every integer from {} to {} gives the same count {answer}.",
            plan.low, plan.high
        ),
    ];
    let solution = format!("Solution:\n{}\nAnswer: {answer}", numbered(&steps));
    let task = Task {
        id: String::new(),
        cluster: cluster.to_owned(),
        recipe: "interval",
        category: "constraint",
        renderer: "interval",
        template_id: plan.template,
        stratum,
        seed,
        nodes: vec![Node {
            id: "count".into(),
            kind: "op",
            op: "count_interval_excluding_multiples",
            inputs: vec![],
            value: Value::Int(answer),
            params: vec![plan.low, plan.high, plan.divisor],
            clause: question.clone(),
            marker: format!("{total} - {excluded} = {answer}"),
            state_update: false,
        }],
        edges: Vec::new(),
        target: "count".into(),
        answer: Value::Int(answer),
        checks: vec!["count".into()],
        dims: Dims::default(),
        paths: vec![Path {
            id: "p1",
            ops: vec!["count".into()],
            kind: "standard",
        }],
        problem,
        solution,
        answer_text: answer_text(&Value::Int(answer)),
        question,
        irrelevant: Vec::new(),
        pair: None,
        aux_entity_spans: Vec::new(),
        aux_candidates: Vec::new(),
        aux_state: Vec::new(),
    };
    Some(finish(task, 2, 0))
}

#[derive(Clone, Debug)]
pub struct MultipathPlan {
    pub p: i64,
    pub q: i64,
    pub power: u8,
    pub difference: bool,
}

impl MultipathPlan {
    pub fn random(seed: u64) -> Option<Self> {
        let mut rng = Rng::new(seed);
        for _ in 0..200 {
            let p = rng.range(2, 12);
            let q = rng.range(2, 12);
            if p != q && gcd(p, q) == 1 {
                let difference = rng.chance(30);
                let power = if difference {
                    2
                } else {
                    *rng.choose(&[2u8, 3, 4])
                };
                return Some(Self {
                    p,
                    q,
                    power,
                    difference,
                });
            }
        }
        None
    }

    pub fn k(&self) -> (i64, i64) {
        let n = if self.difference {
            self.p * self.p - self.q * self.q
        } else {
            self.p * self.p + self.q * self.q
        };
        let d = self.p * self.q;
        let g = gcd(n, d);
        (n / g, d / g)
    }

    pub fn answer(&self) -> (i64, i64) {
        let (kn, kd) = self.k();
        let k = Value::rational(kn, kd).ok().unwrap();
        if self.difference {
            let square = mul(&k, &k).unwrap();
            let value = add(&square, &Value::Int(2)).unwrap();
            return value.require_rat().unwrap();
        }
        // Power sums S_n = k*S_{n-1} - S_{n-2} with S_0 = 2, S_1 = k.
        let mut previous = Value::Int(2);
        let mut current = k.clone();
        for _ in 1..self.power {
            let next = sub(&mul(&k, &current).unwrap(), &previous).unwrap();
            previous = current;
            current = next;
        }
        current.require_rat().unwrap()
    }

    pub fn sum(&self) -> (i64, i64) {
        self.k()
    }
}

fn gcd(mut a: i64, mut b: i64) -> i64 {
    a = a.abs();
    b = b.abs();
    while b != 0 {
        (a, b) = (b, a % b);
    }
    a.max(1)
}

pub fn multipath(
    plan: &MultipathPlan,
    seed: u64,
    cluster: &str,
    stratum: &'static str,
) -> Option<Task> {
    let (sn, sd) = plan.sum();
    let (an, ad) = plan.answer();
    let operation = if plan.difference { "-" } else { "+" };
    let question = format!(
        "A positive rational number x satisfies x {operation} 1/x = {sn}/{sd}. What is x^{0} + 1/x^{0}? Give the exact rational.",
        plan.power
    );
    let problem = format!("Problem: {question}");
    let answer = Value::rational(an, ad).ok()?;
    let steps = if plan.difference {
        vec![
            "Square the given relation: (x - 1/x)^2 = x^2 - 2 + 1/x^2.".to_owned(),
            format!("Therefore x^2 + 1/x^2 = ({sn}/{sd})^2 + 2 = {an}/{ad}."),
            format!(
                "Independently, x = {}/{} and x = {}/{} both satisfy the given relation.",
                plan.p, plan.q, plan.q, plan.p
            ),
            format!("Substituting either root gives the same value {an}/{ad}."),
        ]
    } else {
        let mut power_sum_steps = vec![format!(
            "Write S_1 = x + 1/x = {sn}/{sd} and S_0 = x^0 + 1/x^0 = 2."
        )];
        for power in 2..=plan.power {
            power_sum_steps.push(format!(
                "Use S_{power} = S_1 * S_{} - S_{}: the value is {an}/{ad}.",
                power - 1,
                power.saturating_sub(2)
            ));
        }
        power_sum_steps.push(format!(
            "Independently, x = {}/{} and x = {}/{} both satisfy the given relation.",
            plan.p, plan.q, plan.q, plan.p
        ));
        power_sum_steps.push(format!(
            "Substituting either root gives the same value {an}/{ad}."
        ));
        power_sum_steps
    };
    let solution = format!("Solution:\n{}\nAnswer: {an}/{ad}", numbered(&steps));
    let task = Task {
        id: String::new(),
        cluster: cluster.to_owned(),
        recipe: "multipath",
        category: "multipath",
        renderer: "identity",
        template_id: "m0",
        stratum,
        seed,
        nodes: vec![
            Node {
                id: "given".into(),
                kind: "entity",
                op: "input_relation",
                inputs: vec![],
                value: Value::rational(sn, sd).ok()?,
                params: vec![sn, sd],
                clause: question.clone(),
                marker: String::new(),
                state_update: false,
            },
            Node {
                id: "identity".into(),
                kind: "op",
                op: "power_sum",
                inputs: vec!["given".into()],
                value: answer.clone(),
                params: vec![sn, sd, i64::from(plan.power), i64::from(plan.difference)],
                clause: "Use the power-sum recurrence.".into(),
                marker: format!(
                    "power sum of order {} from {sn}/{sd} = {an}/{ad}",
                    plan.power
                ),
                state_update: false,
            },
            Node {
                id: "solve".into(),
                kind: "op",
                op: "solve_quadratic_and_substitute",
                inputs: vec!["given".into()],
                value: answer.clone(),
                params: vec![
                    plan.p,
                    plan.q,
                    i64::from(plan.power),
                    i64::from(plan.difference),
                ],
                clause: "Solve for x and substitute.".into(),
                marker: format!(
                    "x = {}/{} or {}/{} -> {an}/{ad}",
                    plan.p, plan.q, plan.q, plan.p
                ),
                state_update: false,
            },
        ],
        edges: vec![
            Edge {
                from: "given".into(),
                to: "identity".into(),
                relation: "equivalent_transform",
            },
            Edge {
                from: "given".into(),
                to: "solve".into(),
                relation: "alternative_path",
            },
        ],
        target: "identity".into(),
        answer,
        checks: vec!["identity".into(), "solve".into()],
        dims: Dims::default(),
        paths: vec![
            Path {
                id: "identity",
                ops: vec!["identity".into()],
                kind: "shortest_discovered",
            },
            Path {
                id: "solve",
                ops: vec!["solve".into()],
                kind: "standard",
            },
        ],
        problem,
        solution,
        answer_text: format!("{an}/{ad}"),
        question,
        irrelevant: Vec::new(),
        pair: None,
        aux_entity_spans: Vec::new(),
        aux_candidates: vec![vec![
            "power_sum".into(),
            "solve_quadratic_and_substitute".into(),
        ]],
        aux_state: Vec::new(),
    };
    Some(finish(task, 1, 3))
}

#[derive(Clone, Debug)]
pub struct MatrixPlan {
    pub m: [[i64; 2]; 2],
    pub n: [[i64; 2]; 2],
    pub v: [i64; 2],
}

impl MatrixPlan {
    pub fn random(seed: u64) -> Self {
        let mut rng = Rng::new(seed);
        let matrix =
            |rng: &mut Rng| std::array::from_fn(|_| std::array::from_fn(|_| rng.range(-6, 6)));
        Self {
            m: matrix(&mut rng),
            n: matrix(&mut rng),
            v: [rng.range(-5, 5), rng.range(-5, 5)],
        }
    }

    pub fn product(&self) -> [[i64; 2]; 2] {
        let m = self.m;
        let n = self.n;
        [
            [
                m[0][0] * n[0][0] + m[0][1] * n[1][0],
                m[0][0] * n[0][1] + m[0][1] * n[1][1],
            ],
            [
                m[1][0] * n[0][0] + m[1][1] * n[1][0],
                m[1][0] * n[0][1] + m[1][1] * n[1][1],
            ],
        ]
    }

    pub fn apply(&self) -> [i64; 2] {
        let p = self.product();
        [
            p[0][0] * self.v[0] + p[0][1] * self.v[1],
            p[1][0] * self.v[0] + p[1][1] * self.v[1],
        ]
    }
}

pub fn matrix(plan: &MatrixPlan, seed: u64, cluster: &str, stratum: &'static str) -> Option<Task> {
    let product = plan.product();
    let answer = plan.apply();
    let question = "Compute the vector (M × N) v.".to_owned();
    let problem = format!(
        "Problem: Let M = [[{}, {}], [{}, {}]], N = [[{}, {}], [{}, {}]], and v = ({}, {}). First compute the product M × N. {question}",
        plan.m[0][0],
        plan.m[0][1],
        plan.m[1][0],
        plan.m[1][1],
        plan.n[0][0],
        plan.n[0][1],
        plan.n[1][0],
        plan.n[1][1],
        plan.v[0],
        plan.v[1]
    );
    let steps = vec![
        format!(
            "M × N = [[{}, {}], [{}, {}]].",
            product[0][0], product[0][1], product[1][0], product[1][1]
        ),
        format!("Apply the product to v: ({}, {}).", answer[0], answer[1]),
        format!(
            "Computing M(Nv) first also gives ({}, {}).",
            answer[0], answer[1]
        ),
    ];
    let solution = format!(
        "Solution:\n{}\nAnswer: {}, {}",
        numbered(&steps),
        answer[0],
        answer[1]
    );
    let task = Task {
        id: String::new(),
        cluster: cluster.to_owned(),
        recipe: "matrix",
        category: "base",
        renderer: "matrix",
        template_id: "x0",
        stratum,
        seed,
        nodes: vec![
            Node {
                id: "M".into(),
                kind: "entity",
                op: "matrix_literal",
                inputs: vec![],
                value: Value::Mat2(plan.m),
                params: vec![],
                clause: format!(
                    "M = [[{}, {}], [{}, {}]]",
                    plan.m[0][0], plan.m[0][1], plan.m[1][0], plan.m[1][1]
                ),
                marker: String::new(),
                state_update: false,
            },
            Node {
                id: "N".into(),
                kind: "entity",
                op: "matrix_literal",
                inputs: vec![],
                value: Value::Mat2(plan.n),
                params: vec![],
                clause: format!(
                    "N = [[{}, {}], [{}, {}]]",
                    plan.n[0][0], plan.n[0][1], plan.n[1][0], plan.n[1][1]
                ),
                marker: String::new(),
                state_update: false,
            },
            Node {
                id: "v".into(),
                kind: "entity",
                op: "vector_literal",
                inputs: vec![],
                value: Value::Pair(plan.v[0], plan.v[1]),
                params: vec![],
                clause: format!("v = ({}, {})", plan.v[0], plan.v[1]),
                marker: String::new(),
                state_update: false,
            },
            Node {
                id: "product".into(),
                kind: "op",
                op: "matmul2",
                inputs: vec!["M".into(), "N".into()],
                value: Value::Mat2(product),
                params: vec![],
                clause: "First compute the product M × N.".into(),
                marker: format!(
                    "M × N = [[{}, {}], [{}, {}]]",
                    product[0][0], product[0][1], product[1][0], product[1][1]
                ),
                state_update: false,
            },
            Node {
                id: "result".into(),
                kind: "op",
                op: "matvec2",
                inputs: vec!["product".into(), "v".into()],
                value: Value::Pair(answer[0], answer[1]),
                params: vec![],
                clause: question.clone(),
                marker: format!("({}, {})", answer[0], answer[1]),
                state_update: false,
            },
        ],
        edges: vec![
            Edge {
                from: "M".into(),
                to: "product".into(),
                relation: "matrix_operand",
            },
            Edge {
                from: "N".into(),
                to: "product".into(),
                relation: "matrix_operand",
            },
            Edge {
                from: "product".into(),
                to: "result".into(),
                relation: "vector_operand",
            },
            Edge {
                from: "v".into(),
                to: "result".into(),
                relation: "vector_operand",
            },
        ],
        target: "result".into(),
        answer: Value::Pair(answer[0], answer[1]),
        checks: vec!["product".into(), "result".into()],
        dims: Dims::default(),
        paths: vec![Path {
            id: "p1",
            ops: vec!["product".into(), "result".into()],
            kind: "standard",
        }],
        problem,
        solution,
        answer_text: format!("{}, {}", answer[0], answer[1]),
        question,
        irrelevant: Vec::new(),
        pair: None,
        aux_entity_spans: Vec::new(),
        aux_candidates: Vec::new(),
        aux_state: Vec::new(),
    };
    Some(finish(task, 0, 2))
}

pub fn add_irrelevant(mut task: Task, facts: &[String]) -> Task {
    if facts.is_empty() {
        return task;
    }
    let insert = format!("Note: {} ", facts.join(" "));
    if let Some(position) = task.problem.find(&task.question) {
        task.problem.insert_str(position, &insert);
    }
    task.irrelevant.extend(facts.iter().cloned());
    task.id = id_for(
        task.seed,
        &format!(
            "{}/{}/{}/{}/{}/{}",
            task.recipe,
            task.renderer,
            task.template_id,
            task.problem,
            task.solution,
            task.answer_text
        ),
    );
    let k = task.dims.k;
    let c = task.dims.c;
    compute_dims(&mut task, k, c);
    task
}

pub fn chain_variant(base: &ChainPlan, seed: u64, change: usize, cluster: &str) -> Option<Task> {
    let mut plan = base.clone();
    if change >= plan.stages.len() {
        return None;
    }
    let stage = &mut plan.stages[change];
    let mutated = match stage.kind {
        "scale" => Stage {
            kind: "scale",
            params: [
                if stage.params[0] == 9 {
                    4
                } else {
                    stage.params[0] + 1
                },
                0,
                0,
            ],
        },
        "shift" => Stage {
            kind: "shift",
            params: [
                if stage.params[0] == 30 {
                    -12
                } else {
                    stage.params[0] + 3
                },
                0,
                0,
            ],
        },
        "percent" => Stage {
            kind: "percent",
            params: [if stage.params[0] == 25 { 50 } else { 25 }, 0, 0],
        },
        "share" => Stage {
            kind: "share",
            params: [stage.params[0] + 1, stage.params[1], 0],
        },
        "modsq" => Stage {
            kind: "modsq",
            params: [stage.params[0] + 1, stage.params[1], 0],
        },
        "multiples" => Stage {
            kind: "multiples",
            params: [
                if stage.params[0] == 9 {
                    3
                } else {
                    stage.params[0] + 1
                },
                0,
                0,
            ],
        },
        "dist" => Stage {
            kind: "dist",
            params: [stage.params[0] + 2, 0, 0],
        },
        "maxc" => Stage {
            kind: "maxc",
            params: [stage.params[0] + 2, 0, 0],
        },
        "minc" => Stage {
            kind: "minc",
            params: [stage.params[0] + 2, 0, 0],
        },
        _ => Stage {
            kind: "branch",
            params: [stage.params[0] + 2, 0, 0],
        },
    };
    *stage = mutated;
    chain(&plan, seed, cluster, 2)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn chain_tree_and_recurrence_recompute() {
        let plan = ChainPlan::random(
            11,
            4,
            &[
                "scale",
                "shift",
                "dist",
                "percent",
                "share",
                "modsq",
                "multiples",
                "maxc",
                "minc",
                "branch",
            ],
            "t0",
            "r",
        )
        .unwrap();
        let start = plan.start;
        let expected = plan.run().unwrap();
        let task = chain(&plan, 11, "c", 0).unwrap();
        assert_eq!(task.answer, Value::Int(expected));
        let text_value = task
            .nodes
            .iter()
            .find(|n| n.id == task.target)
            .map(|n| n.value.clone())
            .unwrap();
        assert_eq!(text_value, Value::Int(expected));
        assert!(
            task.problem
                .contains(&format!("The initial value is {start}."))
        );
        assert!(task.solution.contains(&format!("Answer: {expected}")));

        let tree_plan = TreePlan::random(19, &["scale", "shift"], "t1").unwrap();
        let tree_task = tree(&tree_plan, 19, "c", 0).unwrap();
        assert!(matches!(tree_task.answer, Value::Int(_)));

        let recurring = RecurrencePlan::random(23, 3, 8, 97).unwrap();
        let trace = recurring.trace().unwrap();
        let task = recurrence(&recurring, 23, "c", "iid").unwrap();
        assert_eq!(trace.len(), recurring.steps + 1);
        assert_eq!(
            task.nodes.last().unwrap().value,
            Value::Int(trace[recurring.steps])
        );
    }

    #[test]
    fn sets_interval_dag_and_multipath_agree() {
        let sets_plan = SetsPlan::random(31);
        let (count, _) = sets_plan.answer();
        assert_eq!(
            sets(&sets_plan, 31, "c", "iid").unwrap().answer,
            Value::Int(count)
        );

        let interval_plan = IntervalPlan::random(37);
        let expected = interval_plan.answer();
        assert_eq!(
            interval(&interval_plan, 37, "c", "iid").unwrap().answer,
            Value::Int(expected)
        );

        let dag_plan = DagPlan::random(41, false).unwrap();
        let (best, _) = dag_plan.shortest().unwrap();
        assert_eq!(
            dag(&dag_plan, 41, "c", "iid", &[]).unwrap().answer,
            Value::Int(best)
        );

        let multi = MultipathPlan::random(43).unwrap();
        let (n, d) = multi.answer();
        assert_eq!(
            multipath(&multi, 43, "c", "iid").unwrap().answer,
            Value::rational(n, d).unwrap()
        );

        let matrix_plan = MatrixPlan::random(47);
        let [a, b] = matrix_plan.apply();
        assert_eq!(
            matrix(&matrix_plan, 47, "c", "iid").unwrap().answer,
            Value::Pair(a, b)
        );
    }
}

#[cfg(test)]
mod structural_verification {
    use super::*;
    use crate::verify;
    #[test]
    fn every_structural_recipe_passes_independent_recomputation() {
        for seed in [31u64, 37, 41, 43, 47, 53] {
            let sets_plan = SetsPlan::random(seed);
            let task = sets(&sets_plan, seed, "c", "iid").unwrap();
            assert!(verify::verify(&task).is_ok(), "sets {seed}");
            let matrix_plan = MatrixPlan::random(seed);
            let task = matrix(&matrix_plan, seed, "c", "iid").unwrap();
            assert!(verify::verify(&task).is_ok(), "matrix {seed}");
            let dag_plan = DagPlan::random(seed, false).unwrap();
            let task = dag(&dag_plan, seed, "c", "iid", &[]).unwrap();
            assert!(verify::verify(&task).is_ok(), "dag {seed}");
            let dag_plan = DagPlan::random(seed, true).unwrap();
            let task = dag(&dag_plan, seed, "c", "iid", &[]).unwrap();
            assert!(verify::verify(&task).is_ok(), "dag-count {seed}");
        }
    }
}
