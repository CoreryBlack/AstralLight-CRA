use crate::value::Value;
use serde_json::{Value as Json, json};
use sha2::{Digest, Sha256};

pub fn sha(bytes: impl AsRef<[u8]>) -> String {
    format!("{:x}", Sha256::digest(bytes.as_ref()))
}

#[derive(Clone, Debug)]
pub struct Node {
    pub id: String,
    pub kind: &'static str,
    pub op: &'static str,
    pub inputs: Vec<String>,
    pub value: Value,
    pub params: Vec<i64>,
    pub clause: String,
    pub marker: String,
    pub state_update: bool,
}

#[derive(Clone, Debug)]
pub struct Edge {
    pub from: String,
    pub to: String,
    pub relation: &'static str,
}

#[derive(Clone, Debug)]
pub struct Path {
    pub id: &'static str,
    pub ops: Vec<String>,
    pub kind: &'static str,
}

#[derive(Clone, Debug, Default)]
pub struct Dims {
    pub e: u64,
    pub r: u64,
    pub d: u64,
    pub w: u64,
    pub u: u64,
    pub l: u64,
    pub n: u64,
    pub c: u64,
    pub s: u64,
    pub h: u64,
    pub v: u64,
    pub k: u64,
}

#[derive(Clone, Debug)]
pub struct Task {
    pub id: String,
    pub cluster: String,
    pub recipe: &'static str,
    pub category: &'static str,
    pub renderer: &'static str,
    pub template_id: &'static str,
    pub stratum: &'static str,
    pub seed: u64,
    pub nodes: Vec<Node>,
    pub edges: Vec<Edge>,
    pub target: String,
    pub answer: Value,
    pub checks: Vec<String>,
    pub dims: Dims,
    pub paths: Vec<Path>,
    pub problem: String,
    pub solution: String,
    pub answer_text: String,
    pub question: String,
    pub irrelevant: Vec<String>,
    pub pair: Option<(String, &'static str)>,
    pub aux_entity_spans: Vec<(String, usize, usize)>,
    pub aux_candidates: Vec<Vec<String>>,
    pub aux_state: Vec<(String, String, String)>,
}

impl Task {
    pub fn canonical_ir(&self) -> Json {
        json!({
            "schema":"cra-hv-ir-v1",
            "recipe":self.recipe,
            "category":self.category,
            "renderer":self.renderer,
            "template_id":self.template_id,
            "stratum":self.stratum,
            "nodes":self.nodes.iter().map(|n|json!({"id":n.id,"kind":n.kind,"op":n.op,"inputs":n.inputs,"value":n.value.to_json(),"params":n.params,"state_update":n.state_update,"clause":n.clause})).collect::<Vec<_>>(),
            "edges":self.edges.iter().map(|e|json!({"from":e.from,"to":e.to,"relation":e.relation})).collect::<Vec<_>>(),
            "target":self.target,
            "answer":self.answer.to_json(),
            "checks":self.checks,
            "paths":self.paths.iter().map(|p|json!({"id":p.id,"ops":p.ops,"kind":p.kind})).collect::<Vec<_>>(),
            "irrelevant":self.irrelevant,
        })
    }

    pub fn composition_key(&self) -> String {
        let mut ops = self
            .nodes
            .iter()
            .filter(|n| n.kind == "op")
            .map(|n| n.op)
            .collect::<Vec<_>>();
        ops.sort_unstable();
        ops.dedup();
        format!("{}|{}", self.recipe, ops.join("+"))
    }

    pub fn to_json(&self) -> Json {
        json!({
            "id":self.id,
            "cluster_id":self.cluster,
            "recipe":self.recipe,
            "category":self.category,
            "renderer":self.renderer,
            "template_id":self.template_id,
            "stratum":self.stratum,
            "seed":self.seed,
            "ir":self.canonical_ir(),
            "dimensions":{"E":self.dims.e,"R":self.dims.r,"D":self.dims.d,"W":self.dims.w,"U":self.dims.u,"L":self.dims.l,"N":self.dims.n,"C":self.dims.c,"S":self.dims.s,"H":self.dims.h,"V":self.dims.v,"K":self.dims.k},
            "problem_sha256":sha(self.problem.as_bytes()),
            "problem_bytes":self.problem.len(),
            "solution_bytes":self.solution.len(),
            "answer_text":self.answer_text,
            "pair":self.pair.as_ref().map(|(id,kind)|json!({"with":id,"kind":kind})),
        })
    }

    pub fn aux_json(&self) -> Json {
        json!({
            "id":self.id,
            "entity_spans":self.aux_entity_spans.iter().map(|(id,s,e)|json!({"entity":id,"byte_start":s,"byte_end":e})).collect::<Vec<_>>(),
            "relation_annotations":self.nodes.iter().filter(|n|n.kind=="op").filter_map(|n|{
                let output = self.problem.find(&n.clause)?;
                let inputs = n.inputs.iter().map(|id|{
                    self.nodes.iter().find(|x|x.id==*id)
                        .and_then(|x|self.problem.find(&x.clause))
                        .map(|p|json!({"node":id,"visible_at":p}))
                        .unwrap_or_else(||json!({"node":id,"visible_at":null}))
                }).collect::<Vec<_>>();
                let causal = inputs.iter().all(|input|input["visible_at"].as_u64().is_some_and(|p|p<=output as u64));
                Some(json!({"node":n.id,"op":n.op,"inputs":inputs,
                    "output_visible_at":output,"causal_legal":causal,
                    "rule":"every annotated operand must appear in the problem at or before the relation sentence"}))
            }).collect::<Vec<_>>(),
            "legal_relation_candidates":self.aux_candidates,
            "state_transitions":self.aux_state.iter().map(|(a,b,op)|json!({"from":a,"to":b,"op":op})).collect::<Vec<_>>(),
            "irrelevant_facts":self.irrelevant,
            "note":"Auxiliary annotations are stored outside model-facing text; they are not part of the training document.",
        })
    }
}

pub fn compute_dims(task: &mut Task, novelty: u64, constraints: u64) {
    let mut consumers = std::collections::BTreeMap::<&str, u64>::new();
    for node in &task.nodes {
        for input in &node.inputs {
            *consumers.entry(input).or_default() += 1;
        }
    }
    let mut depth = std::collections::BTreeMap::<String, u64>::new();
    for node in &task.nodes {
        let value = node
            .inputs
            .iter()
            .map(|i| depth.get(i).copied().unwrap_or(0))
            .max()
            .unwrap_or(0);
        depth.insert(node.id.clone(), value + u64::from(node.kind == "op"));
    }
    let d = depth.values().copied().max().unwrap_or(0);
    let w = consumers.values().copied().max().unwrap_or(0);
    let u = consumers.values().filter(|c| **c >= 2).count() as u64;
    let mut ops = task
        .nodes
        .iter()
        .filter(|n| n.kind == "op")
        .map(|n| n.op)
        .collect::<Vec<_>>();
    ops.sort_unstable();
    ops.dedup();
    let l = task
        .nodes
        .iter()
        .filter(|n| n.kind == "op")
        .filter_map(|n| {
            let out = task.problem.find(&n.clause)?;
            let inputs = n
                .inputs
                .iter()
                .filter_map(|i| {
                    task.nodes
                        .iter()
                        .find(|x| &x.id == i)
                        .and_then(|x| task.problem.find(&x.clause))
                })
                .max()?;
            Some(out.saturating_sub(inputs) as u64)
        })
        .max()
        .unwrap_or(0);
    task.dims = Dims {
        e: task
            .nodes
            .iter()
            .filter(|n| n.kind == "const" || n.kind == "entity")
            .count() as u64,
        r: task.nodes.iter().filter(|n| n.kind == "op").count() as u64,
        d,
        w,
        u,
        l,
        n: task.irrelevant.len() as u64,
        c: constraints,
        s: task.paths.len() as u64,
        h: task.nodes.iter().filter(|n| n.state_update).count() as u64,
        v: ops.len() as u64,
        k: novelty,
    };
}
