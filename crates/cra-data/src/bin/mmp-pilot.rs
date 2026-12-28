#![forbid(unsafe_code)]

use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use std::collections::{BTreeMap, BTreeSet};
use std::fs::{self, File};
use std::io::{BufWriter, Write};
use std::path::Path;

#[path = "mmp-pilot/counterfactual.rs"]
mod counterfactual;

type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;

const PROBLEMS_PER_FAMILY: usize = 300;
const PRIMES: [i64; 43] = [
    43, 47, 53, 59, 61, 67, 71, 73, 79, 83, 89, 97, 101, 103, 107, 109, 113, 127, 131, 137, 139,
    149, 151, 157, 163, 167, 173, 179, 181, 191, 193, 197, 199, 211, 223, 227, 229, 233, 239, 241,
    251, 257, 263,
];

struct Rng {
    state: u64,
}

impl Rng {
    fn new(seed: u64) -> Self {
        Self { state: seed }
    }
    fn next(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }
    fn range(&mut self, low: i64, high: i64) -> i64 {
        low + (self.next() % (high - low + 1) as u64) as i64
    }
}

fn sha(text: &str) -> String {
    format!("{:x}", Sha256::digest(text.as_bytes()))
}

fn gcd(mut a: i128, mut b: i128) -> i128 {
    a = a.abs();
    b = b.abs();
    while b != 0 {
        let t = a % b;
        a = b;
        b = t;
    }
    a.max(1)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Rat {
    num: i128,
    den: i128,
}

impl Rat {
    fn new(num: i128, den: i128) -> Self {
        assert!(den != 0, "division by zero is a contract violation");
        let sign = if den < 0 { -1 } else { 1 };
        let g = gcd(num, den);
        Self {
            num: num / g * sign,
            den: den / g * sign,
        }
    }
    fn int(value: i64) -> Self {
        Self {
            num: value as i128,
            den: 1,
        }
    }
    fn text(self) -> String {
        if self.den == 1 {
            self.num.to_string()
        } else {
            format!("{}/{}", self.num, self.den)
        }
    }
    fn value(self) -> Value {
        if self.den == 1 {
            json!(self.num as i64)
        } else {
            json!({"num": self.num as i64, "den": self.den as i64})
        }
    }
}

fn eea(a: i64, m: i64) -> (i64, i64, i64) {
    // returns (g, x, y) with a*x + m*y = g
    if m == 0 {
        (a.abs(), if a < 0 { -1 } else { 1 }, 0)
    } else {
        let (g, x, y) = eea(m, a.rem_euclid(m));
        (g, y, x - (a / m) * y)
    }
}

fn mod_pow(mut base: i128, mut exp: i128, modulus: i128) -> i128 {
    let mut result = 1 % modulus;
    base = base.rem_euclid(modulus);
    while exp > 0 {
        if exp & 1 == 1 {
            result = (result * base).rem_euclid(modulus);
        }
        base = (base * base).rem_euclid(modulus);
        exp >>= 1;
    }
    result
}

fn lcm(a: i64, b: i64) -> i64 {
    a / gcd(a as i128, b as i128) as i64 * b
}

fn is_prime(n: i64) -> bool {
    if n < 2 {
        return false;
    }
    let mut d = 2;
    while d * d <= n {
        if n % d == 0 {
            return false;
        }
        d += 1;
    }
    true
}

#[derive(Clone)]
struct Node {
    id: String,
    kind: &'static str,
    label: String,
    value: Value,
    value_type: &'static str,
    primitive: &'static str,
    theorem: Option<&'static str>,
    clause: String,
    step: usize,
}

impl Node {
    fn value_text(&self) -> String {
        match self.value_type {
            "rational" => match (self.value["num"].as_i64(), self.value["den"].as_i64()) {
                (Some(n), Some(d)) if d != 1 => format!("{n}/{d}"),
                (Some(n), _) => n.to_string(),
                _ => self.value.to_string(),
            },
            _ => self.value.to_string(),
        }
    }
}

#[derive(Clone)]
struct StrategyPath {
    strategy_id: &'static str,
    cluster: &'static str,
    theorem_ids: Vec<&'static str>,
    primitive_ids: Vec<&'static str>,
    nodes: Vec<Node>,
    edges: Vec<(String, String, &'static str)>,
    target: String,
    answer: String,
    cost: Value,
    proof_status: &'static str,
}

fn representation_class(cluster: &str) -> &'static str {
    match cluster {
        "ALG-IDENTITY-CLUSTER" => "algebraic_identity",
        "ROOT-CONSTRUCTION-CLUSTER" => "root_construction",
        "SUBSTITUTION-CLUSTER" | "ELIMINATION-CLUSTER" => "algebraic_linear",
        "DETERMINANT-CLUSTER" => "determinant_representation",
        "COUNTING-IE-CLUSTER" | "COUNTING-RESIDUE-CLUSTER" => "counting_formula",
        "COUNTING-ENUM-CLUSTER" => "explicit_enumeration",
        "MOD-INVERSE-BEZOUT-CLUSTER" | "MOD-INVERSE-FERMAT-CLUSTER" => "modular_inverse",
        _ => "unclassified",
    }
}

impl StrategyPath {
    fn render(&self, problem: &str, answer: &str) -> String {
        let mut out = String::new();
        out.push_str("Problem: ");
        out.push_str(problem);
        out.push_str("\nSolution (");
        out.push_str(self.strategy_id);
        out.push_str("):\n");
        for node in &self.nodes {
            if node.kind == "given" {
                continue;
            }
            out.push_str(&format!(
                "{}. {}: {} = {}.\n",
                node.step,
                node.clause,
                node.label,
                node.value_text()
            ));
        }
        out.push_str("Answer: ");
        out.push_str(answer);
        out.push('\n');
        out
    }

    fn signatures(&self, solution_text: &str, variable_free: &str) -> Value {
        let values = self
            .nodes
            .iter()
            .filter(|node| node.kind != "given")
            .map(|node| node.value_text())
            .collect::<Vec<_>>()
            .join("|");
        let structure = self
            .nodes
            .iter()
            .map(|node| format!("{}:{}", node.kind, node.id))
            .collect::<Vec<_>>()
            .join(",");
        let mut core = self.cluster.to_string();
        let mut theorems = self.theorem_ids.clone();
        theorems.sort_unstable();
        core.push_str(&theorems.join(","));
        let types = self
            .nodes
            .iter()
            .map(|node| node.value_type)
            .collect::<BTreeSet<_>>()
            .into_iter()
            .collect::<Vec<_>>()
            .join(",");
        core.push('|');
        core.push_str(&types);
        json!({
            "P0": sha(solution_text),
            "P1": sha(&values),
            "P2": sha(variable_free),
            "P3": sha(&self.primitive_ids.join(">")),
            "P4": sha(&format!("{structure}#{}", self.target)),
            "P5": sha(&core),
            "P6": sha(&format!("p6:{}", representation_class(self.cluster)))
        })
    }
}

fn node(
    id: &str,
    kind: &'static str,
    label: &str,
    value: Value,
    value_type: &'static str,
    primitive: &'static str,
    theorem: Option<&'static str>,
    clause: &str,
    step: usize,
) -> Node {
    Node {
        id: id.to_string(),
        kind,
        label: label.to_string(),
        value,
        value_type,
        primitive,
        theorem,
        clause: clause.to_string(),
        step,
    }
}

fn edge(from: &str, to: &str, relation: &'static str) -> (String, String, &'static str) {
    (from.to_string(), to.to_string(), relation)
}

fn problem_text(family: &str, p: &BTreeMap<&str, String>) -> String {
    match family {
        "sym_sq" => format!(
            "Two numbers have sum {} and product {}. Find the sum of their squares.",
            p["s"], p["prod"]
        ),
        "linear_system" => format!(
            "Solve the system {}x + {}y = {} and {}x + {}y = {}. Then compute {}x + {}y.",
            p["a"], p["b"], p["e"], p["c"], p["d"], p["f"], p["alpha"], p["beta"]
        ),
        "interval_count" => format!(
            "Count the integers n with {} <= n <= {} that are divisible by exactly one of {} and {}.",
            p["low"], p["high"], p["a"], p["b"]
        ),
        _ => format!(
            "Find the modular inverse of {} modulo {}. Give the canonical residue in [0, {}).",
            p["a"], p["prime"], p["prime"]
        ),
    }
}

fn sym_paths(x: i64, y: i64, _include_difference: bool) -> Vec<StrategyPath> {
    let s = Rat::int(x + y);
    let p = Rat::int(x * y);
    let answer = Rat::int(x * x + y * y);
    let mut paths = Vec::new();
    let s2 = Rat::int((x + y) * (x + y));
    let two_p = Rat::int(2 * x * y);
    let identity_nodes = vec![
        node(
            "n0",
            "given",
            "s",
            s.value(),
            "int",
            "AR-ADD",
            None,
            "given sum",
            0,
        ),
        node(
            "n1",
            "given",
            "p",
            p.value(),
            "int",
            "AR-MUL",
            None,
            "given product",
            0,
        ),
        node(
            "n2",
            "derived",
            "s_sq",
            s2.value(),
            "int",
            "AR-POW",
            None,
            "square the sum",
            1,
        ),
        node(
            "n3",
            "derived",
            "two_p",
            two_p.value(),
            "int",
            "AR-MUL",
            None,
            "double the product",
            2,
        ),
        node(
            "n4",
            "target",
            "answer",
            answer.value(),
            "int",
            "AR-SUB",
            Some("THM-SUM-OF-SQUARES"),
            "subtract",
            3,
        ),
    ];
    let mut cost: Value;
    for (strategy, theorem, value) in [("identity_route", "THM-SUM-OF-SQUARES", answer)] {
        let mut nodes = identity_nodes.clone();
        nodes[4].theorem = Some(theorem);
        let edges = vec![
            edge("n0", "n2", "derives"),
            edge("n1", "n3", "derives"),
            edge("n2", "n4", "derives"),
            edge("n3", "n4", "derives"),
        ];
        cost = json!({
            "primitive_calls": 3, "derivation_steps": 3, "dependency_depth": 2, "branch_count": 0,
            "arithmetic_ops": 3, "max_intermediate_size": nodes.iter().map(|n| n.value_text().len()).max().unwrap_or(0),
            "expression_complexity": 3, "verification_ops": 3, "nl_tokens": null, "strategy_switch_cost": 0
        });
        paths.push(StrategyPath {
            strategy_id: strategy,
            cluster: "ALG-IDENTITY-CLUSTER",
            theorem_ids: vec![theorem],
            primitive_ids: vec![
                "AR-ADD",
                "AR-POW",
                "AR-MUL",
                "AR-SUB",
                "ALG-SUM-SQ-IDENTITY",
            ],
            nodes,
            edges,
            target: "n4".into(),
            answer: value.text(),
            cost,
            proof_status: "asserted_unverified",
        });
    }
    let d_sq = Rat::int((x - y) * (x - y));
    let d_nodes = vec![
        node(
            "n0",
            "given",
            "s",
            s.value(),
            "int",
            "AR-ADD",
            None,
            "given sum",
            0,
        ),
        node(
            "n1",
            "given",
            "p",
            p.value(),
            "int",
            "AR-MUL",
            None,
            "given product",
            0,
        ),
        node(
            "n2",
            "derived",
            "s_sq",
            s2.value(),
            "int",
            "AR-POW",
            None,
            "square the sum",
            1,
        ),
        node(
            "n3",
            "derived",
            "four_p",
            Rat::int(4 * x * y).value(),
            "int",
            "AR-MUL",
            None,
            "quadruple the product",
            2,
        ),
        node(
            "n4",
            "derived",
            "d_sq",
            d_sq.value(),
            "int",
            "AR-SUB",
            Some("THM-DIFFERENCE-SQUARE"),
            "form the difference square",
            3,
        ),
        node(
            "n5",
            "target",
            "answer",
            answer.value(),
            "int",
            "AR-DIV",
            Some("THM-SUM-SQUARES-HALF"),
            "average the two squares",
            4,
        ),
    ];
    let d_edges = vec![
        edge("n0", "n2", "derives"),
        edge("n1", "n3", "derives"),
        edge("n2", "n4", "derives"),
        edge("n3", "n4", "derives"),
        edge("n2", "n5", "derives"),
        edge("n4", "n5", "derives"),
    ];
    cost = json!({
        "primitive_calls": 6, "derivation_steps": 4, "dependency_depth": 3, "branch_count": 0,
        "arithmetic_ops": 5, "max_intermediate_size": d_nodes.iter().map(|n| n.value_text().len()).max().unwrap_or(0),
        "expression_complexity": 4, "verification_ops": 4, "nl_tokens": null, "strategy_switch_cost": 0
    });
    paths.push(StrategyPath {
        strategy_id: "difference_square_route",
        cluster: "ALG-IDENTITY-CLUSTER",
        theorem_ids: vec!["THM-DIFFERENCE-SQUARE", "THM-SUM-SQUARES-HALF"],
        primitive_ids: vec![
            "AR-ADD",
            "AR-POW",
            "AR-MUL",
            "AR-SUB",
            "ALG-DIFF-SQ-IDENTITY",
            "AR-DIV",
        ],
        nodes: d_nodes,
        edges: d_edges,
        target: "n5".into(),
        answer: answer.text(),
        cost,
        proof_status: "asserted_unverified",
    });
    let disc = (x - y) * (x - y);
    let r1 = Rat::int(x.max(y));
    let r2 = Rat::int(x.min(y));
    let root_nodes = vec![
        node(
            "n0",
            "given",
            "s",
            s.value(),
            "int",
            "AR-ADD",
            None,
            "given sum",
            0,
        ),
        node(
            "n1",
            "given",
            "p",
            p.value(),
            "int",
            "AR-MUL",
            None,
            "given product",
            0,
        ),
        node(
            "n2",
            "derived",
            "s_sq",
            s2.value(),
            "int",
            "AR-POW",
            None,
            "square the sum",
            1,
        ),
        node(
            "n3",
            "derived",
            "four_p",
            Rat::int(4 * x * y).value(),
            "int",
            "AR-MUL",
            None,
            "quadruple the product",
            2,
        ),
        node(
            "n4",
            "derived",
            "disc",
            Rat::int(disc).value(),
            "int",
            "AR-SUB",
            None,
            "form the discriminant",
            3,
        ),
        node(
            "n5",
            "derived",
            "root_1",
            r1.value(),
            "int",
            "ALG-VIETA-QUADRATIC",
            Some("THM-QUADRATIC-FORMULA"),
            "take the first integer root",
            4,
        ),
        node(
            "n6",
            "derived",
            "root_2",
            r2.value(),
            "int",
            "ALG-VIETA-QUADRATIC",
            Some("THM-VIETA"),
            "take the second integer root",
            5,
        ),
        node(
            "n7",
            "target",
            "answer",
            answer.value(),
            "int",
            "AR-POW",
            None,
            "sum the root squares",
            6,
        ),
    ];
    let root_edges = vec![
        edge("n0", "n2", "derives"),
        edge("n1", "n3", "derives"),
        edge("n2", "n4", "derives"),
        edge("n3", "n4", "derives"),
        edge("n4", "n5", "derives"),
        edge("n4", "n6", "derives"),
        edge("n5", "n7", "derives"),
        edge("n6", "n7", "derives"),
    ];
    cost = json!({
        "primitive_calls": 5, "derivation_steps": 6, "dependency_depth": 5, "branch_count": 0,
        "arithmetic_ops": 7, "max_intermediate_size": root_nodes.iter().map(|n| n.value_text().len()).max().unwrap_or(0),
        "expression_complexity": 6, "verification_ops": 6, "nl_tokens": null, "strategy_switch_cost": 0
    });
    paths.push(StrategyPath {
        strategy_id: "quadratic_roots_route",
        cluster: "ROOT-CONSTRUCTION-CLUSTER",
        theorem_ids: vec!["THM-VIETA", "THM-QUADRATIC-FORMULA"],
        primitive_ids: vec![
            "AR-ADD",
            "AR-POW",
            "AR-SUB",
            "AR-SQRT-CHECK",
            "ALG-VIETA-QUADRATIC",
        ],
        nodes: root_nodes,
        edges: root_edges,
        target: "n7".into(),
        answer: answer.text(),
        cost,
        proof_status: "asserted_unverified",
    });
    paths
}

fn linear_paths(
    a: i64,
    b: i64,
    c: i64,
    d: i64,
    e: i64,
    f: i64,
    alpha: i64,
    beta: i64,
) -> Vec<StrategyPath> {
    let det = a * d - b * c;
    assert!(det != 0);
    let x = Rat::new((e * d - b * f) as i128, det as i128);
    let y = Rat::new((a * f - e * c) as i128, det as i128);
    let answer = Rat::new(
        (alpha * (e * d - b * f) + beta * (a * f - e * c)) as i128,
        det as i128,
    );
    let det_rat = Rat::int(det);
    let mut paths = Vec::new();
    let det_node = node(
        "n0",
        "derived",
        "det",
        det_rat.value(),
        "int",
        "ALG-DET-2X2",
        None,
        "compute the determinant",
        1,
    );
    let cramer_nodes = vec![
        det_node.clone(),
        node(
            "n1",
            "derived",
            "x",
            x.value(),
            "rational",
            "ALG-CRAMER-2X2",
            Some("THM-CRAMER-2X2"),
            "apply Cramer to x",
            2,
        ),
        node(
            "n2",
            "derived",
            "y",
            y.value(),
            "rational",
            "ALG-CRAMER-2X2",
            Some("THM-CRAMER-2X2"),
            "apply Cramer to y",
            3,
        ),
        node(
            "n3",
            "target",
            "answer",
            answer.value(),
            "rational",
            "AR-ADD",
            None,
            "evaluate the requested combination",
            4,
        ),
    ];
    let cramer_edges = vec![
        edge("n0", "n1", "derives"),
        edge("n0", "n2", "derives"),
        edge("n1", "n3", "derives"),
        edge("n2", "n3", "derives"),
    ];
    paths.push(StrategyPath {
        strategy_id: "cramer_route",
        cluster: "DETERMINANT-CLUSTER",
        theorem_ids: vec!["THM-CRAMER-2X2"],
        primitive_ids: vec!["ALG-DET-2X2", "ALG-CRAMER-2X2", "AR-DIV", "AR-MUL", "AR-SUB"],
        nodes: cramer_nodes,
        edges: cramer_edges,
        target: "n3".into(),
        answer: answer.text(),
        cost: json!({"primitive_calls": 5, "derivation_steps": 3, "dependency_depth": 2, "branch_count": 0, "arithmetic_ops": 8, "max_intermediate_size": 8, "expression_complexity": 3, "verification_ops": 3, "nl_tokens": null, "strategy_switch_cost": 0}),
        proof_status: "asserted_unverified",
    });
    // substitution route (requires b != 0)
    if b != 0 {
        let y_sub = Rat::new((a * f - c * e) as i128, det as i128);
        let sub_nodes = vec![
            node(
                "n0",
                "derived",
                "y",
                y_sub.value(),
                "rational",
                "ALG-SUBSTITUTION-LINEAR",
                None,
                "solve the second equation for y",
                0,
            ),
            node(
                "n1",
                "derived",
                "x",
                x.value(),
                "rational",
                "ALG-SUBSTITUTION-LINEAR",
                None,
                "substitute back for x",
                1,
            ),
            node(
                "n2",
                "target",
                "answer",
                answer.value(),
                "rational",
                "AR-ADD",
                None,
                "evaluate the requested combination",
                2,
            ),
        ];
        paths.push(StrategyPath {
            strategy_id: "substitution_route",
            cluster: "SUBSTITUTION-CLUSTER",
            theorem_ids: vec!["THM-ELIMINATION"],
            primitive_ids: vec!["ALG-SUBSTITUTION-LINEAR", "AR-DIV", "AR-MUL", "AR-ADD"],
            nodes: sub_nodes,
            edges: vec![edge("n0", "n1", "derives"), edge("n1", "n2", "derives")],
            target: "n2".into(),
            answer: answer.text(),
            cost: json!({"primitive_calls": 4, "derivation_steps": 2, "dependency_depth": 1, "branch_count": 0, "arithmetic_ops": 6, "max_intermediate_size": 8, "expression_complexity": 2, "verification_ops": 2, "nl_tokens": null, "strategy_switch_cost": 0}),
            proof_status: "asserted_unverified",
        });
    }
    // elimination route
    let elim_y = Rat::new((c * e - a * f) as i128, (b * c - a * d) as i128);
    let elim_nodes = vec![
        node(
            "n0",
            "derived",
            "eliminated_y",
            elim_y.value(),
            "rational",
            "ALG-ELIMINATION",
            Some("THM-ELIMINATION"),
            "eliminate x by combining rows",
            1,
        ),
        node(
            "n1",
            "derived",
            "x",
            x.value(),
            "rational",
            "ALG-ELIMINATION",
            None,
            "back-substitute for x",
            2,
        ),
        node(
            "n2",
            "target",
            "answer",
            answer.value(),
            "rational",
            "AR-ADD",
            None,
            "evaluate the requested combination",
            3,
        ),
    ];
    paths.push(StrategyPath {
        strategy_id: "elimination_route",
        cluster: "ELIMINATION-CLUSTER",
        theorem_ids: vec!["THM-ELIMINATION"],
        primitive_ids: vec!["ALG-ELIMINATION", "AR-MUL", "AR-SUB", "AR-DIV", "AR-ADD"],
        nodes: elim_nodes,
        edges: vec![edge("n0", "n1", "derives"), edge("n1", "n2", "derives")],
        target: "n2".into(),
        answer: answer.text(),
        cost: json!({"primitive_calls": 5, "derivation_steps": 2, "dependency_depth": 1, "branch_count": 0, "arithmetic_ops": 7, "max_intermediate_size": 8, "expression_complexity": 2, "verification_ops": 2, "nl_tokens": null, "strategy_switch_cost": 0}),
        proof_status: "asserted_unverified",
    });
    paths
}

fn interval_count(low: i64, high: i64, a: i64, b: i64) -> (i64, i64) {
    let mut exactly_one = 0;
    let mut neither = 0;
    for n in low..=high {
        let da = n % a == 0;
        let db = n % b == 0;
        if da ^ db {
            exactly_one += 1;
        }
        if !da && !db {
            neither += 1;
        }
    }
    (exactly_one, neither)
}

fn interval_paths(low: i64, high: i64, a: i64, b: i64) -> Vec<StrategyPath> {
    let span = high - low + 1;
    let (answer, _) = interval_count(low, high, a, b);
    let l = lcm(a, b);
    let total = span;
    let multiples = |m: i64| high.div_euclid(m) - (low - 1).div_euclid(m);
    let ca = multiples(a);
    let cb = multiples(b);
    let cab = multiples(l);
    let ie_answer = ca + cb - 2 * cab;
    assert_eq!(ie_answer, answer);
    let mut paths = Vec::new();
    let ie_nodes = vec![
        node(
            "n0",
            "given",
            "total",
            Rat::int(total).value(),
            "int",
            "AR-ADD",
            None,
            "count the interval",
            0,
        ),
        node(
            "n1",
            "derived",
            "div_a",
            Rat::int(ca).value(),
            "int",
            "NUM-COUNT-EXCLUSION-IE",
            None,
            "count multiples of a",
            1,
        ),
        node(
            "n2",
            "derived",
            "div_b",
            Rat::int(cb).value(),
            "int",
            "NUM-COUNT-EXCLUSION-IE",
            None,
            "count multiples of b",
            2,
        ),
        node(
            "n3",
            "derived",
            "div_lcm",
            Rat::int(cab).value(),
            "int",
            "NUM-LCM-GCD-EUCLID",
            None,
            "count multiples of the lcm",
            3,
        ),
        node(
            "n4",
            "target",
            "answer",
            Rat::int(answer).value(),
            "int",
            "NUM-COUNT-EXCLUSION-IE",
            Some("THM-INCLUSION-EXCLUSION-2"),
            "apply inclusion-exclusion",
            4,
        ),
    ];
    paths.push(StrategyPath {
        strategy_id: "inclusion_exclusion_route",
        cluster: "COUNTING-IE-CLUSTER",
        theorem_ids: vec!["THM-INCLUSION-EXCLUSION-2", "THM-EUCLID-GCD"],
        primitive_ids: vec!["NUM-COUNT-EXCLUSION-IE", "NUM-LCM-GCD-EUCLID", "NUM-DIVISIBLE"],
        nodes: ie_nodes,
        edges: vec![edge("n1", "n4", "derives"), edge("n2", "n4", "derives"), edge("n3", "n4", "derives")],
        target: "n4".into(),
        answer: answer.to_string(),
        cost: json!({"primitive_calls": 3, "derivation_steps": 4, "dependency_depth": 2, "branch_count": 0, "arithmetic_ops": 5, "max_intermediate_size": total.to_string().len(), "expression_complexity": 4, "verification_ops": 4, "nl_tokens": null, "strategy_switch_cost": 0}),
        proof_status: "asserted_unverified",
    });
    let mut enum_nodes = vec![node(
        "n0",
        "given",
        "interval",
        json!({"low": low, "high": high}),
        "int",
        "NUM-COUNT-ENUMERATION",
        None,
        "scan the explicit interval",
        0,
    )];
    let mut enum_edges = Vec::new();
    let mut count: i64 = 0;
    for n in low..=high {
        let da = n % a == 0;
        let db = n % b == 0;
        if da ^ db {
            count += 1;
            let step = count as usize;
            let id = format!("n{step}");
            enum_nodes.push(node(
                &id,
                "derived",
                &format!("hit_{}", step - 1),
                Rat::int(n).value(),
                "int",
                "NUM-DIVISIBLE",
                None,
                "member passes the exact test",
                step,
            ));
            enum_edges.push(edge("n0", &id, "checks"));
            if step > 1 {
                let prev = format!("n{}", step - 1);
                enum_edges.push(edge(&prev, &id, "reuses"));
            }
        }
    }
    assert_eq!(count, answer);
    let target_id = format!("n{}", enum_nodes.len());
    enum_nodes.push(node(
        &target_id,
        "target",
        "answer",
        Rat::int(count).value(),
        "int",
        "NUM-COUNT-ENUMERATION",
        None,
        "count the witnesses",
        enum_nodes.len(),
    ));
    let last = enum_nodes[enum_nodes.len().saturating_sub(2)].id.clone();
    enum_edges.push(edge(&last, &target_id, "derives"));
    paths.push(StrategyPath {
        strategy_id: "enumeration_route",
        cluster: "COUNTING-ENUM-CLUSTER",
        theorem_ids: vec!["THM-INCLUSION-EXCLUSION-2"],
        primitive_ids: vec!["NUM-COUNT-ENUMERATION", "NUM-DIVISIBLE"],
        nodes: enum_nodes,
        edges: enum_edges,
        target: target_id,
        answer: count.to_string(),
        cost: json!({"primitive_calls": 2, "derivation_steps": count + 1, "dependency_depth": count, "branch_count": 0, "arithmetic_ops": span, "max_intermediate_size": high.to_string().len(), "expression_complexity": 1, "verification_ops": span, "nl_tokens": null, "strategy_switch_cost": 0}),
        proof_status: "asserted_unverified",
    });
    if span > 60 {
        // Bounded enumeration is not rendered when its witness list would exceed the context budget.
        paths.pop();
    }
    // residue block route
    let mut block_hits = 0;
    for r in 0..l {
        let da = r % a == 0;
        let db = r % b == 0;
        if da ^ db {
            block_hits += 1;
        }
    }
    let full = span / l;
    let rem = span % l;
    let offset = low.rem_euclid(l);
    let mut rem_hits = 0;
    for r in 0..rem {
        let residue = (offset + r) % l;
        let da = residue % a == 0;
        let db = residue % b == 0;
        if da ^ db {
            rem_hits += 1;
        }
    }
    let block_answer = full * block_hits + rem_hits;
    assert_eq!(block_answer, answer);
    let block_nodes = vec![
        node(
            "n0",
            "derived",
            "period",
            Rat::int(l).value(),
            "int",
            "NUM-LCM-GCD-EUCLID",
            None,
            "compute the period",
            1,
        ),
        node(
            "n1",
            "derived",
            "hits_per_block",
            Rat::int(block_hits).value(),
            "int",
            "NUM-COUNT-RESIDUE-BLOCK",
            None,
            "count hits in one period",
            2,
        ),
        node(
            "n2",
            "derived",
            "full_blocks",
            Rat::int(full).value(),
            "int",
            "NUM-COUNT-RESIDUE-BLOCK",
            None,
            "count complete periods",
            3,
        ),
        node(
            "n3",
            "derived",
            "remainder_hits",
            Rat::int(rem_hits).value(),
            "int",
            "NUM-COUNT-RESIDUE-BLOCK",
            None,
            "scan the partial period",
            4,
        ),
        node(
            "n4",
            "target",
            "answer",
            Rat::int(block_answer).value(),
            "int",
            "NUM-COUNT-RESIDUE-BLOCK",
            Some("THM-RESIDUE-PERIODICITY"),
            "combine blocks and remainder",
            5,
        ),
    ];
    paths.push(StrategyPath {
        strategy_id: "residue_block_route",
        cluster: "COUNTING-RESIDUE-CLUSTER",
        theorem_ids: vec!["THM-RESIDUE-PERIODICITY"],
        primitive_ids: vec!["NUM-COUNT-RESIDUE-BLOCK", "NUM-LCM-GCD-EUCLID", "NUM-DIVISIBLE"],
        nodes: block_nodes,
        edges: vec![edge("n0", "n1", "derives"), edge("n0", "n2", "derives"), edge("n0", "n3", "derives"), edge("n1", "n4", "derives"), edge("n2", "n4", "derives"), edge("n3", "n4", "derives")],
        target: "n4".into(),
        answer: answer.to_string(),
        cost: json!({"primitive_calls": 3, "derivation_steps": 4, "dependency_depth": 2, "branch_count": 2, "arithmetic_ops": l + rem + 4, "max_intermediate_size": 8, "expression_complexity": 4, "verification_ops": 4, "nl_tokens": null, "strategy_switch_cost": 0}),
        proof_status: "asserted_unverified",
    });
    paths
}

fn inverse_paths(a: i64, p: i64) -> Vec<StrategyPath> {
    assert!(is_prime(p) && a % p != 0);
    let (g, x, _) = eea(a, p);
    assert_eq!(g, 1);
    let inv = x.rem_euclid(p);
    assert_eq!((a * inv).rem_euclid(p), 1);
    let fermat = mod_pow(a as i128, p as i128 - 2, p as i128) as i64;
    assert_eq!(fermat, inv);
    vec![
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
            cost: json!({"primitive_calls": 4, "derivation_steps": 2, "dependency_depth": 1, "branch_count": 0, "arithmetic_ops": 6, "max_intermediate_size": 4, "expression_complexity": 2, "verification_ops": 2, "nl_tokens": null, "strategy_switch_cost": 0}),
            proof_status: "asserted_unverified",
        },
        StrategyPath {
            strategy_id: "fermat_route",
            cluster: "MOD-INVERSE-FERMAT-CLUSTER",
            theorem_ids: vec!["THM-FERMAT-LITTLE"],
            primitive_ids: vec!["NUM-FERMAT-INVERSE", "NUM-MOD-MUL", "AR-POW"],
            nodes: vec![
                node(
                    "n0",
                    "derived",
                    "exponent",
                    Rat::int(p - 2).value(),
                    "int",
                    "NUM-FERMAT-INVERSE",
                    Some("THM-FERMAT-LITTLE"),
                    "use the Fermat exponent",
                    1,
                ),
                node(
                    "n1",
                    "derived",
                    "power",
                    Rat::int(fermat).value(),
                    "int",
                    "NUM-MOD-MUL",
                    None,
                    "exponentiate modulo p",
                    2,
                ),
                node(
                    "n2",
                    "target",
                    "inverse",
                    Rat::int(fermat).value(),
                    "int",
                    "NUM-FERMAT-INVERSE",
                    None,
                    "read the canonical residue",
                    3,
                ),
            ],
            edges: vec![edge("n0", "n1", "derives"), edge("n1", "n2", "derives")],
            target: "n2".into(),
            answer: fermat.to_string(),
            cost: json!({"primitive_calls": 3, "derivation_steps": 3, "dependency_depth": 2, "branch_count": 0, "arithmetic_ops": 2 * (p as i64).ilog2() as i64 + 2, "max_intermediate_size": 4, "expression_complexity": 3, "verification_ops": 3, "nl_tokens": null, "strategy_switch_cost": 0}),
            proof_status: "asserted_unverified",
        },
    ]
}

fn main() -> Result<()> {
    let args = std::env::args().skip(1).collect::<Vec<_>>();
    let [seed, out] = args.as_slice() else {
        return Err("usage: mmp-pilot SEED NEW-OUTPUT-DIR".into());
    };
    let seed: u64 = seed.parse()?;
    let out = Path::new(out);
    if out.exists() {
        let mut entries = fs::read_dir(out)?;
        if !out.is_dir() || entries.next().is_some() {
            return Err("refusing to overwrite an existing non-empty output directory".into());
        }
    } else {
        fs::create_dir(out)?;
    }
    let mut rng = Rng::new(seed);
    let mut problems = BufWriter::new(File::create(out.join("problem-ir.jsonl"))?);
    let mut paths_out = BufWriter::new(File::create(out.join("solution-graphs.jsonl"))?);
    let mut sidecars = BufWriter::new(File::create(out.join("relation-sidecars.jsonl"))?);
    let mut counterfactuals = BufWriter::new(File::create(out.join("counterfactuals.jsonl"))?);
    let mut clusters_out = BufWriter::new(File::create(out.join("problem-clusters.jsonl"))?);
    let mut cluster_splits = Vec::new();
    let mut seen_texts = BTreeSet::new();
    let mut bases: Vec<counterfactual::BaseInfo> = Vec::new();
    let mut emitted = 0usize;
    let mut paths_total = 0usize;
    let mut dropped = 0usize;
    let mut family_stats = BTreeMap::<String, Value>::new();

    for family in ["sym_sq", "linear_system", "interval_count", "mod_inverse"] {
        let mut family_rows = 0usize;
        let mut family_paths = 0usize;
        for index in 0..PROBLEMS_PER_FAMILY {
            let (params, text, answer, paths) = match family {
                "sym_sq" => {
                    let base = 3 + index as i64 * 2 + rng.range(0, 5);
                    let x = if index % 23 == 0 { -base } else { base };
                    let y = if index % 5 == 0 {
                        -2
                    } else {
                        2 + (index as i64 % 17)
                    };
                    let (x, y) = if index % 31 == 0 {
                        (0, y)
                    } else if index % 25 == 0 {
                        (x, 0)
                    } else if index % 40 == 0 {
                        (-y, y)
                    } else {
                        (x, y)
                    };
                    let s = x + y;
                    let p = x * y;
                    let mut map = BTreeMap::new();
                    map.insert("x", x.to_string());
                    map.insert("y", y.to_string());
                    map.insert("s", s.to_string());
                    map.insert("prod", p.to_string());
                    let text = problem_text(family, &map);
                    let answer = (x * x + y * y).to_string();
                    (map, text, answer, sym_paths(x, y, true))
                }
                "linear_system" => {
                    let x0 = 1 + index as i64;
                    let y0 = 2 + (index as i64 * 3) % 7;
                    let a = 2 + (index as i64 % 5);
                    let b = 1 + ((index as i64 * 3) % 6);
                    let c = 1 + ((index as i64 * 2) % 5);
                    let d = 2 + ((index as i64 * 5 + 1) % 6);
                    let det = a * d - b * c;
                    if det == 0 {
                        dropped += 1;
                        continue;
                    }
                    let e = a * x0 + b * y0;
                    let f = c * x0 + d * y0;
                    let alpha = 2;
                    let beta = 3;
                    let mut map = BTreeMap::new();
                    for (k, v) in [
                        ("a", a),
                        ("b", b),
                        ("c", c),
                        ("d", d),
                        ("e", e),
                        ("f", f),
                        ("alpha", alpha),
                        ("beta", beta),
                    ] {
                        map.insert(k, v.to_string());
                    }
                    let text = problem_text(family, &map);
                    let ans = Rat::int(alpha * x0 + beta * y0).text();
                    (map, text, ans, linear_paths(a, b, c, d, e, f, alpha, beta))
                }
                "interval_count" => {
                    let span = 25 + ((index as i64 * 3) % 150);
                    let low = -40 + index as i64;
                    let high = low + span;
                    let a = 2 + (index as i64 % 3);
                    let b = if index % 20 == 0 {
                        2 * a
                    } else {
                        2 + ((index as i64 * 3 + 1) % 4)
                    };
                    let mut map = BTreeMap::new();
                    for (k, v) in [("low", low), ("high", high), ("a", a), ("b", b)] {
                        map.insert(k, v.to_string());
                    }
                    let text = problem_text(family, &map);
                    let (count, _) = interval_count(low, high, a, b);
                    (
                        map,
                        text,
                        count.to_string(),
                        interval_paths(low, high, a, b),
                    )
                }
                _ => {
                    let p = PRIMES[index % PRIMES.len()];
                    let a = 2 + (index as i64 * 7 + p) % (p - 2);
                    let mut map = BTreeMap::new();
                    map.insert("a", a.to_string());
                    map.insert("prime", p.to_string());
                    let text = problem_text(family, &map);
                    let inv = eea(a, p).1.rem_euclid(p);
                    (map, text, inv.to_string(), inverse_paths(a, p))
                }
            };
            if !seen_texts.insert(text.clone()) {
                dropped += 1;
                continue;
            }
            let problem_id = format!("mmp-{family}-{index:04}");
            let bucket = rng.next() % 100;
            let mut tags: Vec<&str> = Vec::new();
            if family == "sym_sq" && (params["s"] == "0" || params["prod"] == "0") {
                tags.push("composition_ood");
            }
            if family == "interval_count" {
                let a = params["a"].parse::<i64>()?;
                let b = params["b"].parse::<i64>()?;
                if b % a == 0 || a % b == 0 {
                    tags.push("composition_ood");
                }
            }
            let mut split = if tags.contains(&"composition_ood") {
                "dev-composition-ood"
            } else if family == "linear_system" {
                if bucket < 55 {
                    "train"
                } else if bucket < 67 {
                    "dev-iid"
                } else if bucket < 85 {
                    "research"
                } else {
                    "dev-strategy-ood"
                }
            } else if bucket < 70 {
                "train"
            } else if bucket < 82 {
                "dev-iid"
            } else if bucket < 97 {
                "research"
            } else {
                dropped += 1;
                continue;
            };
            if split != "dev-composition-ood" {
                let structure_tag = if family == "mod_inverse" {
                    Some("structure_category_ood")
                } else if family == "interval_count" {
                    let low = params["low"].parse::<i64>()?;
                    let high = params["high"].parse::<i64>()?;
                    let a = params["a"].parse::<i64>()?;
                    let b = params["b"].parse::<i64>()?;
                    let span = high - low + 1;
                    let (count, _) = interval_count(low, high, a, b);
                    if span <= 60 {
                        if count >= 6 {
                            tags.push("structure_depth_ood");
                        }
                        Some("structure_branch_ood")
                    } else {
                        None
                    }
                } else {
                    None
                };
                if let Some(tag) = structure_tag {
                    split = "dev-structure-ood";
                    tags.push(tag);
                }
            }
            if family == "linear_system" && split == "dev-strategy-ood" && bucket >= 93 {
                split = "dev-structure-ood";
                tags.push("structure_branch_ood");
            }
            if family == "linear_system" && matches!(split, "research" | "dev-strategy-ood") {
                tags.push("strategy_combination_ood");
            }
            let cluster = format!("mmp-cluster-{family}-{index:04}");
            let collect_base =
                index % 10 == 0 || (family == "linear_system" && split == "dev-strategy-ood");
            if collect_base && bases.iter().filter(|b| b.family == family).count() < 40 {
                bases.push(counterfactual::BaseInfo {
                    family,
                    params: params.clone(),
                    answer: answer.clone(),
                    split,
                    cluster: cluster.clone(),
                    problem_id: problem_id.clone(),
                });
            }
            let strategy_rows = if matches!(split, "train" | "dev-iid") {
                paths
                    .iter()
                    .filter(|p| p.strategy_id != "cramer_route")
                    .cloned()
                    .collect::<Vec<_>>()
            } else {
                paths
            };
            let cluster_split = split;
            let mut cluster_paths = Vec::new();
            for path in &strategy_rows {
                let path_id = format!("mmp-path-{family}-{index:04}-{}", path.strategy_id);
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
                let row = json!({
                    "schema": "cra-mmp-solution-graph-v1", "path_id": path_id, "problem_id": problem_id,
                    "strategy_id": path.strategy_id, "strategy_cluster": path.cluster,
                    "theorem_ids": path.theorem_ids, "primitive_ids": path.primitive_ids,
                    "nodes": nodes, "edges": edges, "target_node": path.target,
                    "answer": path.answer, "cost": cost, "signatures": sigs,
                    "verification": {"status": "UNVERIFIED", "method": "pending independent Python replay", "independent": true},
                    "solution_text": solution,
                });
                writeln!(paths_out, "{}", row)?;
                family_paths += 1;
                paths_total += 1;
                // relation sidecar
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
                let sidecar = json!({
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
                });
                writeln!(sidecars, "{}", sidecar)?;
                cluster_paths.push(json!({"path_id": path_id, "strategy_id": path.strategy_id, "strategy_cluster": path.cluster, "cost": cost}));
            }
            if !cluster_paths.is_empty() {
                let problem = json!({
                    "schema": "cra-mmp-problem-ir-v1", "problem_id": problem_id, "family": family,
                    "known": params.iter().map(|(k, v)| json!({"name": k, "type": "int", "value": v.parse::<i64>().unwrap_or(0)})).collect::<Vec<_>>(),
                    "constraints": [], "unknown": [{"name": "answer", "type": "int", "quantity": "requested value"}],
                    "goal": {"target": "answer", "relation": "evaluate", "output_type": "int"},
                    "answer": answer, "answer_kind": "scalar", "text": text,
                    "source": "forward_generation", "split": cluster_split,
                });
                writeln!(problems, "{}", problem)?;
                writeln!(
                    clusters_out,
                    "{}",
                    json!({
                        "cluster_id": cluster, "problem_id": problem_id, "family": family, "split": cluster_split,
                        "tags": tags, "path_ids": cluster_paths.iter().map(|p| p["path_id"].clone()).collect::<Vec<_>>(),
                    })
                )?;
                cluster_splits.push((
                    cluster.clone(),
                    cluster_split.to_string(),
                    family.to_string(),
                    tags.clone(),
                ));
                emitted += 1;
                family_rows += 1;
            }
        }
        family_stats.insert(
            family.to_string(),
            json!({"problems": family_rows, "paths": family_paths}),
        );
    }
    counterfactual::emit_variants(
        &bases,
        &mut problems,
        &mut paths_out,
        &mut sidecars,
        &mut clusters_out,
        &mut counterfactuals,
        &seen_texts,
        &mut paths_total,
        &mut emitted,
    )?;
    problems.flush()?;
    paths_out.flush()?;
    sidecars.flush()?;
    counterfactuals.flush()?;
    clusters_out.flush()?;
    let report = json!({
        "schema": "cra-mmp-generation-log-v1", "seed": seed,
        "problems": emitted, "paths": paths_total, "dropped": dropped, "counterfactuals": "NOT_RUN in v0 (placeholder removed; requires real verified variants)",
        "family_stats": family_stats,
        "limits": ["v1 uses strategy templates and bounded verification, not a general state-space search",
                   "counterfactuals and transitions are emitted by Rust and independently verified by Python",
                   "strategy-equivalence review is pending; effective multi-solution counts are not claimed",
                   "structure-OOD, packing, scorer and reverse generation are not implemented in v1"],
    });
    fs::write(
        out.join("generation-log.json"),
        serde_json::to_string_pretty(&report)? + "\n",
    )?;
    Ok(())
}
