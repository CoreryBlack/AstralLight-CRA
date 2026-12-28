use crate::ir::Task;
use crate::value::{Value, add, checked_add, checked_mul_add, mod_positive, mul, sub};

pub fn ints(text: &str) -> Vec<i64> {
    let bytes = text.as_bytes();
    let mut out = Vec::new();
    let mut i = 0;
    while i < bytes.len() {
        let signed = bytes[i] == b'-' && i + 1 < bytes.len() && bytes[i + 1].is_ascii_digit();
        let start = if signed || bytes[i].is_ascii_digit() {
            i
        } else {
            i += 1;
            continue;
        };
        let mut j = if bytes[start] == b'-' {
            start + 1
        } else {
            start
        };
        while j < bytes.len() && bytes[j].is_ascii_digit() {
            j += 1;
        }
        if let Ok(value) = text[start..j].parse::<i64>() {
            out.push(value);
        }
        i = j;
    }
    out
}

fn value_of(task: &Task, id: &str) -> Result<Value, String> {
    task.nodes
        .iter()
        .find(|n| n.id == id)
        .map(|n| n.value.clone())
        .ok_or_else(|| format!("missing input {id}"))
}

pub fn verify(task: &Task) -> Result<(), String> {
    let mut values = std::collections::BTreeMap::<String, Value>::new();
    for node in &task.nodes {
        let inputs = node
            .inputs
            .iter()
            .map(|id| {
                values
                    .get(id)
                    .cloned()
                    .ok_or_else(|| format!("forward input {id}"))
            })
            .collect::<Result<Vec<_>, _>>()?;
        let expected = match node.op {
            "initial" | "source" | "target" | "set_literal" | "matrix_literal"
            | "vector_literal" | "input_relation" => node.value.clone(),
            "scale" => Value::Int(checked_mul_add(inputs[0].require_int()?, node.params[0])?),
            "shift" => Value::Int(checked_add(inputs[0].require_int()?, node.params[0])?),
            "dist" => Value::Int(
                (inputs[0].require_int()? - node.params[0])
                    .checked_abs()
                    .ok_or("distance overflow")?,
            ),
            "percent" => {
                let scaled = checked_mul_add(inputs[0].require_int()?, node.params[0])?;
                if scaled % 100 != 0 {
                    return Err("inexact percent".into());
                }
                Value::Int(scaled / 100)
            }
            "share" => {
                let total = node.params[0] + node.params[1];
                let scaled = checked_mul_add(inputs[0].require_int()?, node.params[0])?;
                if scaled % total != 0 {
                    return Err("inexact share".into());
                }
                Value::Int(scaled / total)
            }
            "modsq" | "state_step" => {
                let x = inputs[0].require_int()?;
                let square = checked_mul_add(x, x)?;
                let shifted = checked_add(square, node.params[0])?;
                Value::Int(mod_positive(shifted, node.params[1])?)
            }
            "multiples" => {
                let x = inputs[0].require_int()?;
                if x < 0 {
                    return Err("negative multiple count".into());
                }
                Value::Int(x / node.params[0])
            }
            "maxc" => Value::Int(inputs[0].require_int()?.max(node.params[0])),
            "minc" => Value::Int(inputs[0].require_int()?.min(node.params[0])),
            "branch" => {
                let x = inputs[0].require_int()?;
                let t = node.params[0];
                Value::Int(if x >= t { x - t } else { checked_add(x, t)? })
            }
            "combine_add" => add(&inputs[0], &inputs[1])?,
            "combine_sub" => sub(&inputs[0], &inputs[1])?,
            "combine_mul" => mul(&inputs[0], &inputs[1])?,
            "intersect" | "union" | "difference" => {
                let (Value::Set(a), Value::Set(b)) = (&inputs[0], &inputs[1]) else {
                    return Err("set operation without sets".into());
                };
                let a = a.iter().copied().collect::<std::collections::BTreeSet<_>>();
                let b = b.iter().copied().collect::<std::collections::BTreeSet<_>>();
                let count = match node.op {
                    "intersect" => a.intersection(&b).count(),
                    "union" => a.union(&b).count(),
                    _ => a.difference(&b).count(),
                } as i64;
                Value::Int(count)
            }
            "count_interval_excluding_multiples" => {
                let [low, high, divisor] = [node.params[0], node.params[1], node.params[2]];
                if high < low || high - low > 10_000 || divisor == 0 {
                    return Err("bad interval bounds".into());
                }
                Value::Int((low..=high).filter(|x| x % divisor != 0).count() as i64)
            }
            "power_sum" => power_sum(
                node.params[0],
                node.params[1],
                node.params[2],
                node.params[3] != 0,
            )?,
            "solve_quadratic_and_substitute" => {
                let (p, q) = (node.params[0], node.params[1]);
                let x = Value::rational(p, q)?;
                let inverse = Value::rational(q, p)?;
                let given = if node.params[3] != 0 {
                    sub(&x, &inverse)?
                } else {
                    add(&x, &inverse)?
                };
                if given != value_of(task, "given")? {
                    return Err("root pair does not satisfy the given relation".into());
                }
                power_sum_value(given, node.params[2], node.params[3] != 0)?
            }
            "matmul2" => {
                let (Value::Mat2(a), Value::Mat2(b)) = (&inputs[0], &inputs[1]) else {
                    return Err("matmul expects matrices".into());
                };
                Value::Mat2([
                    [
                        a[0][0] * b[0][0] + a[0][1] * b[1][0],
                        a[0][0] * b[0][1] + a[0][1] * b[1][1],
                    ],
                    [
                        a[1][0] * b[0][0] + a[1][1] * b[1][0],
                        a[1][0] * b[0][1] + a[1][1] * b[1][1],
                    ],
                ])
            }
            "matvec2" => {
                let (Value::Mat2(m), Value::Pair(x, y)) = (&inputs[0], &inputs[1]) else {
                    return Err("matvec expects a matrix and a pair".into());
                };
                Value::Pair(m[0][0] * x + m[0][1] * y, m[1][0] * x + m[1][1] * y)
            }
            other => return Err(format!("unverified operation {other}")),
        };
        if expected != node.value {
            return Err(format!(
                "node {} value mismatch: recomputed {:?}, stored {:?}",
                node.id, expected, node.value
            ));
        }
        values.insert(node.id.clone(), expected);
    }
    let target = values.get(&task.target).ok_or("missing target")?;
    if target != &task.answer {
        return Err("target differs from answer".into());
    }
    for check in &task.checks {
        if !values.contains_key(check) {
            return Err(format!("check {check} has no value"));
        }
    }
    for node in task.nodes.iter().filter(|n| {
        n.kind == "op" && !matches!(n.op, "power_sum" | "solve_quadratic_and_substitute")
    }) {
        if !task.problem.contains(&node.clause) && node.clause.len() > 3 {
            return Err(format!("clause for {} missing from problem text", node.id));
        }
    }
    for node in task
        .nodes
        .iter()
        .filter(|n| n.kind == "op" && task.problem.contains(&n.clause))
    {
        let Some(output) = task.problem.find(&node.clause) else {
            continue;
        };
        for input in &node.inputs {
            let Some(input_node) = task.nodes.iter().find(|x| x.id == *input) else {
                return Err("annotation input missing".into());
            };
            let Some(position) = task.problem.find(&input_node.clause) else {
                return Err("annotation uses an input that is not visible".into());
            };
            if position > output {
                return Err("annotation uses a future input".into());
            }
        }
    }
    match task.recipe {
        "dag" => verify_dag(task)?,
        "sets" => verify_sets(task)?,
        "interval" => verify_interval(task)?,
        "multipath" => verify_multipath(task)?,
        "recurrence" => verify_recurrence(task)?,
        "matrix" => verify_matrix(task)?,
        "chain" | "tree" => verify_chain_text(task)?,
        other => return Err(format!("unknown recipe {other}")),
    }
    Ok(())
}

fn verify_dag(task: &Task) -> Result<(), String> {
    let mut edges = Vec::new();
    for line in task.problem.lines() {
        let Some((left, rest)) = line.split_once(" -> ") else {
            continue;
        };
        let Some((right, weight)) = rest.split_once(" (") else {
            continue;
        };
        let weight = weight
            .strip_suffix(')')
            .and_then(|w| w.parse::<i64>().ok())
            .ok_or("bad edge weight")?;
        edges.push((left.trim().to_owned(), right.trim().to_owned(), weight));
    }
    if edges.len() != task.edges.len() {
        return Err("edge text count mismatch".into());
    }
    let count_routes = task.problem.contains("Ask: route count.");
    if count_routes && task.problem.contains("Ask: minimum weight.") {
        return Err("ambiguous DAG target".into());
    }
    if task.problem.contains("minimum total weight")
        || task.problem.contains("smallest possible total weight")
        || task.problem.contains("minimum total weight?")
    {
        // shortest path with Bellman-Ford relaxation
        let mut distance = std::collections::BTreeMap::<String, i64>::new();
        distance.insert("S".into(), 0);
        for _ in 0..edges.len() {
            for (a, b, w) in &edges {
                if let Some(d) = distance.get(a).copied() {
                    let candidate = d + w;
                    if distance.get(b).is_none_or(|current| candidate < *current) {
                        distance.insert(b.clone(), candidate);
                    }
                }
            }
        }
        let best = distance.get("T").copied().ok_or("no route to T")?;
        if task.answer != Value::Int(best) {
            return Err("Bellman-Ford disagrees with answer".into());
        }
    } else if count_routes {
        let routes = count_paths(&edges, "S", "T")?;
        if task.answer != Value::Int(routes) {
            return Err("route count disagrees".into());
        }
    }
    Ok(())
}

fn count_paths(edges: &[(String, String, i64)], source: &str, target: &str) -> Result<i64, String> {
    let mut indegree = std::collections::BTreeMap::<String, usize>::new();
    for (a, b, _) in edges {
        indegree.entry(a.clone()).or_default();
        *indegree.entry(b.clone()).or_default() += 1;
    }
    let mut ready = indegree
        .iter()
        .filter(|(_, degree)| **degree == 0)
        .map(|(node, _)| node.clone())
        .collect::<Vec<_>>();
    let mut count = std::collections::BTreeMap::<String, i64>::new();
    count.insert(source.to_owned(), 1);
    let mut seen = 0usize;
    while let Some(node) = ready.pop() {
        seen += 1;
        for (a, b, _) in edges {
            if a != &node {
                continue;
            }
            if let Some(n) = count.get(&node).copied() {
                *count.entry(b.clone()).or_default() += n;
            }
            let degree = indegree.get_mut(b).ok_or("missing indegree")?;
            *degree -= 1;
            if *degree == 0 {
                ready.push(b.clone());
            }
        }
    }
    if seen != indegree.len() {
        return Err("route count on a cyclic graph".into());
    }
    Ok(count.get(target).copied().unwrap_or(0))
}

fn verify_sets(task: &Task) -> Result<(), String> {
    let a_start = task.problem.find("A = {").ok_or("missing A")?;
    let b_start = task.problem.find("B = {").ok_or("missing B")?;
    let parse = |start: usize| -> Result<Vec<i64>, String> {
        let rest = &task.problem[start..];
        let end = rest.find('}').ok_or("unterminated set")?;
        Ok(ints(&rest[..end]))
    };
    let a = parse(a_start)?
        .into_iter()
        .collect::<std::collections::BTreeSet<_>>();
    let b = parse(b_start)?
        .into_iter()
        .collect::<std::collections::BTreeSet<_>>();
    let expected = if task.problem.contains("A ∩ B") {
        a.intersection(&b).count()
    } else if task.problem.contains("A ∪ B") {
        a.union(&b).count()
    } else {
        a.difference(&b).count()
    };
    if task.answer != Value::Int(expected as i64) {
        return Err("set recalculation disagrees".into());
    }
    Ok(())
}

fn verify_interval(task: &Task) -> Result<(), String> {
    let low = task.problem.find("x ≥ ").ok_or("missing lower bound")?;
    let high = task.problem.find("x ≤ ").ok_or("missing upper bound")?;
    let divisor = task.problem.find("multiple of ").ok_or("missing divisor")?;
    let low_value = ints(&task.problem[low..task.problem.len().min(low + 48)])[0];
    let high_value = ints(&task.problem[high..task.problem.len().min(high + 48)])[0];
    let divisor_value = ints(&task.problem[divisor..task.problem.len().min(divisor + 48)])[0];
    if high_value - low_value > 10_000 {
        return Err("unbounded verification range".into());
    }
    let count = (low_value..=high_value)
        .filter(|x| x % divisor_value != 0)
        .count() as i64;
    if task.answer != Value::Int(count) {
        return Err("interval recount disagrees".into());
    }
    Ok(())
}

fn verify_multipath(task: &Task) -> Result<(), String> {
    let plus = task
        .problem
        .find("x + 1/x = ")
        .map(|start| (start, "x + 1/x = "))
        .or_else(|| {
            task.problem
                .find("x - 1/x = ")
                .map(|start| (start, "x - 1/x = "))
        });
    let (position, marker) = plus.ok_or("missing relation")?;
    let start = position + marker.len();
    let values = ints(&task.problem[start..task.problem.len().min(start + 48)]);
    let (n, d) = (values[0], values[1]);
    let k = Value::rational(n, d)?;
    let expected = if marker == "x + 1/x = " {
        let mut previous = Value::Int(2);
        let mut current = k.clone();
        for _ in 1..task_power(task)? {
            let next = sub(&mul(&k, &current)?, &previous)?;
            previous = current;
            current = next;
        }
        current
    } else {
        add(&mul(&k, &k)?, &Value::Int(2))?
    };
    if task.answer != expected {
        return Err("identity recalculation disagrees".into());
    }
    Ok(())
}

fn verify_recurrence(task: &Task) -> Result<(), String> {
    let anchor = "Let s(0) = ";
    let start_position = task.problem.find(anchor).ok_or("missing start")? + anchor.len();
    let start = ints(&task.problem[start_position..task.problem.len().min(start_position + 32)])[0];
    let add_marker = "^2 + ";
    let add_position = task
        .problem
        .find(add_marker)
        .ok_or("missing additive term")?
        + add_marker.len();
    let add = ints(&task.problem[add_position..task.problem.len().min(add_position + 24)])[0];
    let modulus_position = task.problem.find(" mod ").ok_or("missing modulus")?;
    let modulus =
        ints(&task.problem[modulus_position..task.problem.len().min(modulus_position + 24)])[0];
    let question = task
        .problem
        .find("What is s(")
        .ok_or("missing target step")?;
    let steps = ints(&task.problem[question..task.problem.len().min(question + 24)])[0] as usize;
    let mut value = start;
    for _ in 0..steps {
        value = mod_positive(value * value + add, modulus)?;
    }
    if task.answer != Value::Int(value) {
        return Err("recurrence recalculation disagrees".into());
    }
    Ok(())
}

fn power_sum(n: i64, d: i64, power: i64, difference: bool) -> Result<Value, String> {
    let k = Value::rational(n, d)?;
    power_sum_value(k, power, difference)
}

fn power_sum_value(k: Value, power: i64, difference: bool) -> Result<Value, String> {
    if difference {
        return add(&mul(&k, &k)?, &Value::Int(2));
    }
    if !(1..=8).contains(&power) {
        return Err("unsupported power".into());
    }
    let base = k.clone();
    let mut previous = Value::Int(2);
    let mut current = k;
    for _ in 1..power {
        let next = sub(&mul(&current, &base)?, &previous)?;
        previous = current;
        current = next;
    }
    Ok(current)
}

fn task_power(task: &Task) -> Result<u8, String> {
    let marker = "What is x^";
    let start = task.problem.find(marker).ok_or("missing power")? + marker.len();
    let digits = task.problem[start..]
        .chars()
        .take_while(|c| c.is_ascii_digit())
        .collect::<String>();
    digits.parse::<u8>().map_err(|_| "bad power".into())
}

fn verify_matrix(task: &Task) -> Result<(), String> {
    let values = ints(&task.problem);
    if values.len() < 10 {
        return Err("matrix problem has too few numbers".into());
    }
    let m = [[values[0], values[1]], [values[2], values[3]]];
    let n = [[values[4], values[5]], [values[6], values[7]]];
    let v = [values[8], values[9]];
    let p = [
        [
            m[0][0] * n[0][0] + m[0][1] * n[1][0],
            m[0][0] * n[0][1] + m[0][1] * n[1][1],
        ],
        [
            m[1][0] * n[0][0] + m[1][1] * n[1][0],
            m[1][0] * n[0][1] + m[1][1] * n[1][1],
        ],
    ];
    let expected = (
        p[0][0] * v[0] + p[0][1] * v[1],
        p[1][0] * v[0] + p[1][1] * v[1],
    );
    if task.answer != Value::Pair(expected.0, expected.1) {
        return Err("matrix recalculation disagrees".into());
    }
    Ok(())
}

fn verify_chain_text(task: &Task) -> Result<(), String> {
    let allowed = task
        .nodes
        .iter()
        .flat_map(|n| {
            n.params
                .iter()
                .copied()
                .chain(std::iter::once(n.value.value() as i64))
        })
        .chain(ints(&task.question))
        .chain(ints(&task.irrelevant.join(" ")))
        .chain(std::iter::once(task.answer.value() as i64))
        .collect::<std::collections::BTreeSet<_>>();
    let problem_numbers = ints(&task.problem);
    for number in &problem_numbers {
        if !allowed.contains(number) {
            return Err(format!("problem text contains unexplained number {number}"));
        }
    }
    let cleaned_solution = task
        .solution
        .lines()
        .map(|line| {
            line.split_once(". ")
                .filter(|(head, _)| !head.is_empty() && head.bytes().all(|b| b.is_ascii_digit()))
                .map(|(_, rest)| rest.to_owned())
                .unwrap_or_else(|| line.to_owned())
        })
        .collect::<Vec<_>>()
        .join("\n");
    let solution_numbers = ints(&cleaned_solution);
    for number in &solution_numbers {
        if !allowed.contains(number)
            && !task
                .nodes
                .iter()
                .filter(|n| n.kind == "op")
                .any(|n| n.marker.contains(&number.to_string()))
        {
            return Err(format!(
                "solution text contains unexplained number {number}"
            ));
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::recipes::{ChainPlan, chain};

    #[test]
    fn rejects_tampered_nodes() {
        let plan = ChainPlan::random(
            5,
            3,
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
        let mut task = chain(&plan, 5, "c", 0).unwrap();
        if let Err(error) = verify(&task) {
            panic!(
                "valid chain rejected: {error}\nproblem={}\nsolution={}",
                task.problem, task.solution
            );
        }
        task.nodes[1].value = Value::Int(999_999);
        assert!(verify(&task).is_err());
    }
}
