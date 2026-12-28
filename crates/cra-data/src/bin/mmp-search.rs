#![forbid(unsafe_code)]

use serde_json::{Value, json};
use std::collections::{HashMap, HashSet, VecDeque};
use std::fs::{self, File};
use std::io::{BufWriter, Write};
use std::path::Path;
use std::time::{Duration, Instant};

type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;

const DEPTH_LIMIT: usize = 8;
const NODE_BUDGET: usize = 20_000;
const COST_BUDGET: i64 = 40;
const BRANCH_LIMIT: usize = 6;
const TIMEOUT_MS: u64 = 50;
const CONSTANTS: [i64; 3] = [2, 3, 5];

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Op {
    Add(i64),
    Sub(i64),
    Mul(i64),
    Div(i64),
}

impl Op {
    fn apply(self, state: i64) -> Option<i64> {
        match self {
            Op::Add(k) => state.checked_add(k),
            Op::Sub(k) => state.checked_sub(k),
            Op::Mul(k) => state.checked_mul(k),
            Op::Div(k) => (k != 0 && state % k == 0).then(|| state / k),
        }
    }
    fn inverse(self) -> Op {
        match self {
            Op::Add(k) => Op::Sub(k),
            Op::Sub(k) => Op::Add(k),
            Op::Mul(k) => Op::Div(k),
            Op::Div(k) => Op::Mul(k),
        }
    }
    fn cost(self) -> i64 {
        match self {
            Op::Add(_) | Op::Sub(_) => 1,
            Op::Mul(_) | Op::Div(_) => 2,
        }
    }
    fn text(self) -> String {
        match self {
            Op::Add(k) => format!("add {k}"),
            Op::Sub(k) => format!("subtract {k}"),
            Op::Mul(k) => format!("multiply by {k}"),
            Op::Div(k) => format!("divide exactly by {k}"),
        }
    }
    fn code(self) -> String {
        match self {
            Op::Add(k) => format!("add:{k}"),
            Op::Sub(k) => format!("sub:{k}"),
            Op::Mul(k) => format!("mul:{k}"),
            Op::Div(k) => format!("div:{k}"),
        }
    }
}

fn ops() -> Vec<Op> {
    let mut list = Vec::new();
    for k in CONSTANTS {
        list.push(Op::Add(k));
        list.push(Op::Sub(k));
        list.push(Op::Mul(k));
        list.push(Op::Div(k));
    }
    list.truncate(BRANCH_LIMIT);
    list
}

#[derive(Default)]
struct Stats {
    nodes: usize,
    dedup: usize,
    merged: usize,
    cycles: usize,
    max_depth: usize,
    timeout: bool,
}

struct Found {
    steps: Vec<(Op, i64, i64)>,
    cost: i64,
}

fn reconstruct(
    parents: &HashMap<i64, (i64, Op)>,
    start: i64,
    target: i64,
) -> Option<Vec<(Op, i64, i64)>> {
    let mut steps = Vec::new();
    let mut state = target;
    while state != start {
        let (prev, op) = *parents.get(&state)?;
        steps.push((op, prev, state));
        state = prev;
    }
    steps.reverse();
    Some(steps)
}

fn forward_bfs(start: i64, target: i64, limit: Duration) -> (Option<Found>, Stats, &'static str) {
    let started = Instant::now();
    let mut stats = Stats::default();
    let mut seen = HashSet::from([start]);
    let mut parents = HashMap::<i64, (i64, Op)>::new();
    let mut queue = VecDeque::from([(start, 0usize, 0i64)]);
    let ops = ops();
    while let Some((state, depth, cost)) = queue.pop_front() {
        if started.elapsed() > limit {
            stats.timeout = true;
            break;
        }
        if state == target {
            let steps = reconstruct(&parents, start, target).unwrap_or_default();
            let total = steps.iter().map(|(op, _, _)| op.cost()).sum();
            return (Some(Found { steps, cost: total }), stats, "solved");
        }
        if depth >= DEPTH_LIMIT {
            continue;
        }
        stats.max_depth = stats.max_depth.max(depth);
        for op in &ops {
            stats.nodes += 1;
            if stats.nodes > NODE_BUDGET {
                return (None, stats, "node_budget_exhausted");
            }
            if cost + op.cost() > COST_BUDGET {
                continue;
            }
            let Some(next) = op.apply(state) else {
                continue;
            };
            if seen.contains(&next) {
                stats.dedup += 1;
                stats.merged += 1;
                stats.cycles += 1;
                continue;
            }
            seen.insert(next);
            parents.insert(next, (state, *op));
            queue.push_back((next, depth + 1, cost + op.cost()));
        }
    }
    let reason = if stats.timeout { "timeout" } else { "no_path" };
    (None, stats, reason)
}

fn reverse_bfs(start: i64, target: i64, limit: Duration) -> (Option<Found>, Stats, &'static str) {
    // Search from target using inverse operations, then invert to a forward path.
    let started = Instant::now();
    let mut stats = Stats::default();
    let mut seen = HashSet::from([target]);
    let mut parents = HashMap::<i64, (i64, Op)>::new();
    let mut queue = VecDeque::from([(target, 0usize, 0i64)]);
    let ops = ops();
    while let Some((state, depth, cost)) = queue.pop_front() {
        if started.elapsed() > limit {
            stats.timeout = true;
            break;
        }
        if state == start {
            let reverse_steps = reconstruct(&parents, target, start).unwrap_or_default();
            let steps = reverse_steps
                .into_iter()
                .rev()
                .map(|(op, from, to)| (op.inverse(), to, from))
                .collect::<Vec<_>>();
            let total = steps.iter().map(|(op, _, _)| op.cost()).sum();
            return (Some(Found { steps, cost: total }), stats, "solved");
        }
        if depth >= DEPTH_LIMIT {
            continue;
        }
        stats.max_depth = stats.max_depth.max(depth);
        for op in &ops {
            stats.nodes += 1;
            if stats.nodes > NODE_BUDGET {
                return (None, stats, "node_budget_exhausted");
            }
            let inverse = op.inverse();
            if cost + inverse.cost() > COST_BUDGET {
                continue;
            }
            let Some(next) = inverse.apply(state) else {
                continue;
            };
            if seen.contains(&next) {
                stats.dedup += 1;
                stats.merged += 1;
                stats.cycles += 1;
                continue;
            }
            seen.insert(next);
            parents.insert(next, (state, inverse));
            queue.push_back((next, depth + 1, cost + inverse.cost()));
        }
    }
    let reason = if stats.timeout { "timeout" } else { "no_path" };
    (None, stats, reason)
}

fn bidirectional(start: i64, target: i64, limit: Duration) -> (Option<Found>, Stats, &'static str) {
    let started = Instant::now();
    let mut stats = Stats::default();
    let mut front_seen = HashSet::from([start]);
    let mut back_seen = HashSet::from([target]);
    let mut front_parents = HashMap::<i64, (i64, Op)>::new();
    let mut back_parents = HashMap::<i64, (i64, Op)>::new();
    let mut front = VecDeque::from([(start, 0usize, 0i64)]);
    let mut back = VecDeque::from([(target, 0usize, 0i64)]);
    let ops = ops();
    loop {
        if started.elapsed() > limit {
            stats.timeout = true;
            return (None, stats, "timeout");
        }
        // Expand one forward layer.
        for _ in 0..front.len() {
            let Some((state, depth, cost)) = front.pop_front() else {
                break;
            };
            if back_seen.contains(&state) {
                if let Some(found) = build_join(state, start, target, &front_parents, &back_parents)
                {
                    return (Some(found), stats, "solved");
                }
            }
            if depth >= DEPTH_LIMIT {
                continue;
            }
            stats.max_depth = stats.max_depth.max(depth);
            for op in &ops {
                stats.nodes += 1;
                if stats.nodes > NODE_BUDGET {
                    return (None, stats, "node_budget_exhausted");
                }
                if cost + op.cost() > COST_BUDGET {
                    continue;
                }
                let Some(next) = op.apply(state) else {
                    continue;
                };
                if front_seen.contains(&next) {
                    stats.dedup += 1;
                    stats.merged += 1;
                    stats.cycles += 1;
                    continue;
                }
                front_seen.insert(next);
                front_parents.insert(next, (state, *op));
                front.push_back((next, depth + 1, cost + op.cost()));
            }
        }
        // Expand one reverse layer.
        for _ in 0..back.len() {
            let Some((state, depth, cost)) = back.pop_front() else {
                break;
            };
            if front_seen.contains(&state) {
                if let Some(found) = build_join(state, start, target, &front_parents, &back_parents)
                {
                    return (Some(found), stats, "solved");
                }
            }
            if depth >= DEPTH_LIMIT {
                continue;
            }
            stats.max_depth = stats.max_depth.max(depth);
            for op in &ops {
                stats.nodes += 1;
                if stats.nodes > NODE_BUDGET {
                    return (None, stats, "node_budget_exhausted");
                }
                let inverse = op.inverse();
                if cost + inverse.cost() > COST_BUDGET {
                    continue;
                }
                let Some(next) = inverse.apply(state) else {
                    continue;
                };
                if back_seen.contains(&next) {
                    stats.dedup += 1;
                    stats.merged += 1;
                    stats.cycles += 1;
                    continue;
                }
                back_seen.insert(next);
                back_parents.insert(next, (state, inverse));
                back.push_back((next, depth + 1, cost + inverse.cost()));
            }
        }
        if front.is_empty() && back.is_empty() {
            return (None, stats, "no_path");
        }
    }
}

fn build_join(
    meet: i64,
    start: i64,
    target: i64,
    front_parents: &HashMap<i64, (i64, Op)>,
    back_parents: &HashMap<i64, (i64, Op)>,
) -> Option<Found> {
    let left = reconstruct(front_parents, start, meet)?;
    let right_reverse = reconstruct(back_parents, target, meet)?;
    let right = right_reverse
        .into_iter()
        .rev()
        .map(|(op, from, to)| (op.inverse(), to, from))
        .collect::<Vec<_>>();
    let steps = left.into_iter().chain(right).collect::<Vec<_>>();
    if steps.len() > DEPTH_LIMIT {
        return None;
    }
    let cost = steps.iter().map(|(op, _, _)| op.cost()).sum();
    Some(Found { steps, cost })
}

fn reason_status(reason: &str) -> &'static str {
    match reason {
        "solved" => "solved",
        "timeout" => "timeout",
        "node_budget_exhausted" => "node_budget_exhausted",
        _ => "no_path",
    }
}

fn path_json(
    problem: &str,
    mode: &str,
    found: &Found,
    stats: &Stats,
    status: &str,
    shortest: usize,
) -> Value {
    json!({
        "schema": "cra-mmp-search-path-v1", "path_id": format!("mmp-search-{problem}-{mode}"),
        "problem_id": problem, "mode": mode, "status": status,
        "steps": found.steps.iter().map(|(op, from, to)| json!({
            "op": op.code(), "op_text": op.text(), "from": from, "to": to, "cost": op.cost()
        })).collect::<Vec<_>>(),
        "length": found.steps.len(), "cost": found.cost, "shortest_length": shortest,
        "optimal_length": found.steps.len() == shortest,
        "search": {"nodes": stats.nodes, "dedup": stats.dedup, "equivalent_states_merged": stats.merged,
                   "cycle_hits": stats.cycles, "max_depth": stats.max_depth,
                   "timeout": status == "timeout"},
        "verification": {"status": "UNVERIFIED", "independent": true},
    })
}

fn main() -> Result<()> {
    let args = std::env::args().skip(1).collect::<Vec<_>>();
    let mut timeout_ms = TIMEOUT_MS;
    let mut positional = Vec::new();
    let mut index = 0;
    while index < args.len() {
        if args[index] == "--timeout-ms" {
            let value = args.get(index + 1).ok_or("--timeout-ms requires a value")?;
            timeout_ms = value.parse()?;
            index += 2;
        } else {
            positional.push(args[index].clone());
            index += 1;
        }
    }
    let [out] = positional.as_slice() else {
        return Err("usage: mmp-search [--timeout-ms N] NEW_OUTPUT_DIR".into());
    };
    let out = Path::new(out);
    if out.exists() {
        return Err("refusing to overwrite existing output".into());
    }
    fs::create_dir(out)?;
    let mut problems = BufWriter::new(File::create(out.join("search-problems.jsonl"))?);
    let mut paths = BufWriter::new(File::create(out.join("search-paths.jsonl"))?);
    let mut failures = BufWriter::new(File::create(out.join("search-failures.jsonl"))?);
    let mut seed: u64 = 2026120601;
    let mut next = || {
        seed = seed.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = seed;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    };
    let mut counts = std::collections::BTreeMap::<String, usize>::new();
    let mut total = 0usize;
    let build = |source: &str, start: i64, target: i64, construction: Vec<Value>| {
        (source.to_string(), start, target, construction)
    };
    let mut sample = Vec::<(String, i64, i64, Vec<Value>)>::new();
    for index in 0..25usize {
        let start = 1 + (next() % 40) as i64;
        let mut state = start;
        let mut trace = Vec::new();
        for _ in 0..(3 + index % 4) {
            let op = ops()[(next() % ops().len() as u64) as usize];
            if let Some(value) = op.apply(state) {
                if value.abs() < 10_000 {
                    trace.push(json!({"op": op.code(), "from": state, "to": value}));
                    state = value;
                }
            }
        }
        if state != start {
            sample.push(build("forward_generation", start, state, trace));
        }
    }
    for index in 0..25usize {
        let target = 20 + (next() % 160) as i64;
        let mut state = target;
        let mut trace = Vec::new();
        for _ in 0..(3 + index % 4) {
            let op = ops()[(next() % ops().len() as u64) as usize].inverse();
            if let Some(value) = op.apply(state) {
                if value.abs() < 10_000 {
                    trace.push(json!({"inverse_op": op.code(), "from": state, "to": value}));
                    state = value;
                }
            }
        }
        if state != target {
            sample.push(build("reverse_generation", state, target, trace));
        }
    }
    for _ in 0..10usize {
        let start = 1 + (next() % 40) as i64;
        let target = -60 + (next() % 120) as i64;
        if start != target {
            sample.push(build("random_control", start, target, Vec::new()));
        }
    }
    for (index, (source, start, target, construction)) in sample.iter().enumerate() {
        let problem_id = format!("mmp-search-{index:04}");
        let limit = Duration::from_millis(timeout_ms);
        let (forward, fstats, freason) = forward_bfs(*start, *target, limit);
        let (reverse, rstats, rreason) = reverse_bfs(*start, *target, limit);
        let (bidir, bstats, breason) = bidirectional(*start, *target, limit);
        let shortest = [&forward, &reverse, &bidir]
            .into_iter()
            .filter_map(|found| found.as_ref().map(|found| found.steps.len()))
            .min();
        let answer = shortest.map(|value| value as i64).unwrap_or(-1);
        let text = format!(
            "Starting from {start}, you may repeatedly add, subtract, multiply by, or divide exactly by one of 2, 3, 5. \
             Find a shortest sequence that reaches {target}. Report the minimum number of operations, or -1 if none exists within 8 operations."
        );
        writeln!(
            problems,
            "{}",
            json!({
                "schema": "cra-mmp-search-problem-v1", "problem_id": problem_id,
                "start": start, "target": target, "constants": CONSTANTS,
                "answer": answer.to_string(), "answer_kind": "scalar", "text": text, "source": source,
                "construction": construction,
                "budgets": {"depth": DEPTH_LIMIT, "nodes": NODE_BUDGET, "cost": COST_BUDGET,
                            "branch_width": BRANCH_OPS, "timeout_ms": timeout_ms},
            })
        )?;
        for (mode, found, stats, reason) in [
            ("forward", &forward, &fstats, freason),
            ("reverse", &reverse, &rstats, rreason),
            ("bidirectional", &bidir, &bstats, breason),
        ] {
            let status = reason_status(reason);
            *counts.entry(format!("{mode}:{status}")).or_default() += 1;
            match found {
                Some(found) => {
                    let shortest = shortest.unwrap_or(found.steps.len());
                    writeln!(
                        paths,
                        "{}",
                        path_json(&problem_id, mode, found, stats, status, shortest)
                    )?;
                }
                None => {
                    writeln!(
                        failures,
                        "{}",
                        json!({
                            "problem_id": problem_id, "mode": mode, "status": status,
                            "reason": reason, "search": {"nodes": stats.nodes, "dedup": stats.dedup, "max_depth": stats.max_depth},
                        })
                    )?;
                }
            }
        }
        total += 1;
    }
    problems.flush()?;
    paths.flush()?;
    failures.flush()?;
    let report = json!({
        "schema": "cra-mmp-search-report-v1", "problems": total,
        "budgets": {"depth": DEPTH_LIMIT, "nodes": NODE_BUDGET, "cost": COST_BUDGET,
                    "branch_width": BRANCH_OPS, "timeout_ms": timeout_ms},
        "status_counts": counts,
        "limits": ["exact integer states only; division requires exact divisibility",
                   "state equivalence is exact integer equality, not algebraic equivalence",
                   "reverse construction traces are recorded and independently replayed",
                   "timeouts are wall-clock records and are not mathematical proofs"],
    });
    fs::write(
        out.join("search-report.json"),
        serde_json::to_string_pretty(&report)? + "\n",
    )?;
    println!("{}", json!({"problems": total, "paths": counts}));
    Ok(())
}

const BRANCH_OPS: usize = BRANCH_LIMIT;
