#![forbid(unsafe_code)]

#[path = "formal-math-v1-relation-exam/recurrence.rs"]
mod recurrence;

use std::collections::{BTreeMap, BTreeSet};
use std::fs::{self, OpenOptions};
use std::io::Write;
use std::path::Path;

use serde_json::{Value, json};
use sha2::{Digest, Sha256};

type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;
const SEED: &str = "cra-math-v1-relational-controls/20261202";
const GROUPS: usize = 64;
const LABELS: [&str; 7] = ["A", "B", "C", "D", "E", "F", "G"];
const PARENT: [usize; 6] = [0, 1, 0, 3, 4, 5];
const SHORT: [usize; 6] = [0, 1, 0, 3, 4, 2];
const ORDER: [usize; 6] = [0, 1, 2, 3, 4, 5];
const REORDER: [usize; 6] = [5, 1, 4, 0, 3, 2];

#[derive(Clone, Copy)]
enum Op {
    Add,
    Subtract,
    Multiply,
}

impl Op {
    fn symbol(self) -> &'static str {
        match self {
            Self::Add => "+",
            Self::Subtract => "-",
            Self::Multiply => "*",
        }
    }
    fn apply(self, x: i64, y: i64) -> i64 {
        match self {
            Self::Add => x + y,
            Self::Subtract => x - y,
            Self::Multiply => x * y,
        }
    }
    fn coefficients(self, operand: i64) -> (i64, i64) {
        match self {
            Self::Add => (1, operand),
            Self::Subtract => (1, -operand),
            Self::Multiply => (operand, 0),
        }
    }
}

#[derive(Clone, Copy)]
struct Problem {
    base: i64,
    operands: [i64; 6],
    ops: [Op; 6],
    parent: [usize; 6],
    order: [usize; 6],
    // Off-ancestry value, rendered either as an unrelated or a tempting same-field fact.
    auxiliary: i64,
    tempting: bool,
}

struct Verified {
    result: i64,
    path: Vec<usize>,
    steps: Vec<String>,
}

impl Problem {
    fn run(self) -> Result<Verified> {
        let mut values = [0; 7];
        values[0] = self.base;
        for (i, p) in self.parent.into_iter().enumerate() {
            if p > i {
                return Err("invalid relation reference".into());
            }
            values[i + 1] = self.ops[i].apply(values[p], self.operands[i]);
        }
        let mut node = 6;
        let mut path = Vec::new();
        let (mut scale, mut offset) = (1, 0);
        while node > 0 {
            path.push(node);
            let edge = node - 1;
            let (a, b) = self.ops[edge].coefficients(self.operands[edge]);
            offset += scale * b;
            scale *= a;
            node = self.parent[edge];
        }
        let composed = scale * self.base + offset;
        if composed != values[6] {
            return Err("forward replay and backward affine composition disagree".into());
        }
        path.reverse();
        let steps = path
            .iter()
            .map(|&edge| {
                let i = edge - 1;
                format!(
                    "{} = {} {} {} = {}.",
                    LABELS[edge],
                    values[self.parent[i]],
                    self.ops[i].symbol(),
                    self.operands[i],
                    values[edge]
                )
            })
            .collect();
        Ok(Verified {
            result: composed,
            path,
            steps,
        })
    }

    fn prompt(self) -> String {
        let mut text = format!(
            "Evaluate the current value of G from the equations below. All letters are integers; '*' means multiplication. The note is from a different run and is not an equation.\n\nA = {}\n",
            self.base
        );
        for i in self.order {
            text.push_str(&format!(
                "{} = {} {} {}\n",
                LABELS[i + 1],
                LABELS[self.parent[i]],
                self.ops[i].symbol(),
                self.operands[i]
            ));
        }
        text.push_str(&format!(
            "Note: Old run {} was {}.\nGive one integer.",
            if self.tempting { 'G' } else { 'H' },
            self.auxiliary
        ));
        text
    }

    fn mathematical_key(self, proof: &Verified) -> String {
        let active: Vec<_> = proof
            .path
            .iter()
            .map(|&node| (self.ops[node - 1].symbol(), self.operands[node - 1]))
            .collect();
        format!("{}:{active:?}", self.base)
    }
}

fn hash(bytes: impl AsRef<[u8]>) -> String {
    format!("{:x}", Sha256::digest(bytes))
}

fn base(split: &str, code: &str, i: usize) -> Problem {
    let bytes = Sha256::digest(format!("{SEED}/{split}/{code}/{i}"));
    Problem {
        base: 10 + i64::from(bytes[0] % 23),
        operands: std::array::from_fn(|k| 2 + i64::from(bytes[k + 1] % 7)),
        ops: [
            Op::Add,
            Op::Subtract,
            Op::Add,
            Op::Multiply,
            Op::Subtract,
            Op::Add,
        ],
        parent: PARENT,
        order: ORDER,
        auxiliary: 40 + i64::from(bytes[7] % 50),
        tempting: false,
    }
}

#[derive(Default)]
struct Rows {
    prompts: Vec<Value>,
    refs: Vec<Value>,
    index: Vec<Value>,
}

impl Rows {
    fn add(
        &mut self,
        split: &str,
        code: &str,
        group: &str,
        arm: &str,
        problem: Problem,
        proof: Verified,
    ) {
        let prompt = problem.prompt();
        let id = hash(&prompt);
        let normalized = prompt.split_whitespace().collect::<Vec<_>>().join(" ");
        let statement_position = |node: usize| problem.order.iter().position(|&i| i + 1 == node);
        let span = proof
            .path
            .windows(2)
            .map(|w| {
                statement_position(w[0])
                    .unwrap()
                    .abs_diff(statement_position(w[1]).unwrap())
            })
            .sum::<usize>();
        self.index.push(json!({"id":id,"split":split,"e_code":code,"match_group_id":group,"arm":arm,
            "normalized_question_sha256":hash(normalized),"canonical_instance_sha256":hash(problem.mathematical_key(&proof)),
            "relation_topology_sha256":hash(format!("{:?}",problem.parent)),"relation_composition_sha256":hash(format!("{:?}:{:?}",problem.parent,problem.ops.map(Op::symbol))),
            "depth":proof.path.len(),"entities_in_equations":7,"equations_after_base":6,"irrelevant_fact_count":1,
            "dependency_line_span_sum":span,"prompt_bytes":prompt.len(),
            "shared_template":"ordered-integer-equations-v1","source":"cra-relational-controls-v1"}));
        self.refs.push(json!({"id":id,"answer":proof.result,"worked_reference":proof.steps,"validator":"canonical_integer_exact_v1"}));
        self.prompts.push(json!({"id":id,"prompt":prompt}));
    }
}

fn choose(code: &str, control: Problem) -> Problem {
    let mut variant = control;
    match code {
        "E5" => variant.order = REORDER,
        "E6" => variant.ops.swap(2, 3),
        "E7" => variant.parent = SHORT,
        "E8" => variant.tempting = true,
        _ => unreachable!(),
    }
    variant
}

fn split_rows(split: &str, seen: &mut BTreeSet<String>) -> Result<Rows> {
    let mut rows = Rows::default();
    for code in ["E5", "E6", "E7", "E8"] {
        let mut accepted = 0;
        for trial in 0..16 * GROUPS {
            let control = base(split, code, trial);
            let variant = choose(code, control);
            let p = control.run()?;
            let q = variant.run()?;
            let same_answer = p.result == q.result;
            if control.prompt().len() != variant.prompt().len()
                || matches!(code, "E5" | "E8") != same_answer
                || (code == "E7" && (p.path.len(), q.path.len()) != (4, 3))
                || p.result.to_string().len() != q.result.to_string().len()
                || p.result == control.auxiliary
                || q.result == control.auxiliary
            {
                continue;
            }
            let ckey = control.mathematical_key(&p);
            let vkey = variant.mathematical_key(&q);
            if seen.contains(&ckey) || seen.contains(&vkey) {
                continue;
            }
            seen.insert(ckey);
            seen.insert(vkey);
            let group = hash(format!("{SEED}/group/{split}/{code}/{trial}"));
            rows.add(split, code, &group, "control", control, p);
            rows.add(split, code, &group, "variant", variant, q);
            accepted += 1;
            if accepted == GROUPS {
                break;
            }
        }
        if accepted != GROUPS {
            return Err(
                format!("relational matched group shortfall: {split}/{code}/{accepted}").into(),
            );
        }
    }
    Ok(rows)
}

fn jsonl(rows: &[Value]) -> Result<Vec<u8>> {
    let mut bytes = Vec::new();
    for row in rows {
        serde_json::to_writer(&mut bytes, row)?;
        bytes.push(b'\n');
    }
    Ok(bytes)
}

fn artifacts() -> Result<BTreeMap<String, Vec<u8>>> {
    let mut files = BTreeMap::new();
    let mut seen = BTreeSet::new();
    let mut exclusions = Vec::new();
    let mut prompts = BTreeSet::new();
    for split in ["development", "research-v1"] {
        let rows = split_rows(split, &mut seen)?;
        for row in &rows.prompts {
            if !prompts.insert(
                row["id"]
                    .as_str()
                    .ok_or("missing prompt identity")?
                    .to_owned(),
            ) {
                return Err("prompt duplicated between relational groups".into());
            }
        }
        files.insert(format!("{split}/prompts.jsonl"), jsonl(&rows.prompts)?);
        files.insert(format!("{split}/references.jsonl"), jsonl(&rows.refs)?);
        exclusions.extend(rows.index);
    }
    files.insert("exclusion-index.jsonl".into(), jsonl(&exclusions)?);
    let manifest = json!({"schema":"cra-relational-controls-v1","status":"public_candidate_not_formal","blind":false,
        "formal_ready":false,"seed":SEED,"points_per_split":GROUPS*8,"groups_per_split_and_code":GROUPS,
        "scope":"Fixed named integer dependency equations: forward value replay independently checked by backward affine composition. No model outputs used.",
        "controls":{
            "E5":"same equations and answer; shuffle statement order to change relation distance and reading order, not a new mathematical graph",
            "E6":"same graph/parameters/operator multiset; swap positions of add and multiply on the active path, so answer changes; operator exposure as text is controlled, formal train-native composition novelty unverified",
            "E7":"one parent reference changes; total equations, entities, operators, prompt bytes fixed; active path 4 vs 3, active-path operator mix not held fixed",
            "E8":"same equations/answer/note position/digits, change prior-run note from unrelated symbol H to queried symbol G; symbol salience rather than number of distractors"
        },"counts":{"development":GROUPS*8,"research-v1":GROUPS*8,"unique_equation_instance_keys":seen.len(),"unique_prompt_ids":prompts.len()},
        "limits":["closed equations test bounded dependence, not unbounded recurrence or measured model capability","public candidate, not independent custody or formal OOD against a frozen train","answered matched points are not independent; analyze by group","equation key does not rule out arbitrary paraphrase or cross-schema equivalence"],
        "files":files.iter().map(|(name,b)|(name,json!({"sha256":hash(b),"bytes":b.len()}))).collect::<BTreeMap<_,_>>()});
    let mut bytes = serde_json::to_vec_pretty(&manifest)?;
    bytes.push(b'\n');
    files.insert("manifest.json".into(), bytes);
    Ok(files)
}

fn main() -> Result<()> {
    let args = std::env::args_os().skip(1).collect::<Vec<_>>();
    let [mode, out] = args.as_slice() else {
        return Err("usage: formal-math-v1-relation-exam --build|--verify|--build-recurrence|--verify-recurrence <out-dir>".into());
    };
    let (build, files) = match mode.to_str() {
        Some("--build") => (true, artifacts()?),
        Some("--verify") => (false, artifacts()?),
        Some("--build-recurrence") => (true, recurrence::artifacts()?),
        Some("--verify-recurrence") => (false, recurrence::artifacts()?),
        _ => return Err("unknown relational exam mode".into()),
    };
    let out = Path::new(out);
    if build {
        fs::create_dir(out)?;
        for split in ["development", "research-v1"] {
            fs::create_dir(out.join(split))?;
        }
        for (name, bytes) in &files {
            OpenOptions::new()
                .create_new(true)
                .write(true)
                .open(out.join(name))?
                .write_all(bytes)?;
        }
    }
    for (name, bytes) in &files {
        if &fs::read(out.join(name))? != bytes {
            return Err(format!("relational candidate replay mismatch: {name}").into());
        }
    }
    println!(
        "{}",
        std::str::from_utf8(&files["manifest.json"])?.trim_end()
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn backward_and_forward_agree_for_a_noncommutative_path() {
        let mut p = base("development", "E6", 0);
        p.base = 10;
        p.operands = [2; 6];
        assert_eq!(p.run().unwrap().result, 24);
        let q = choose("E6", p);
        assert_eq!(q.run().unwrap().result, 22);
    }

    #[test]
    fn candidate_count_and_reproducibility() {
        assert_eq!(artifacts().unwrap(), artifacts().unwrap());
        let rows = split_rows("development", &mut BTreeSet::new()).unwrap();
        assert_eq!(rows.index.len(), 512);
        assert!(
            rows.index
                .chunks_exact(2)
                .all(|p| p[0]["match_group_id"] == p[1]["match_group_id"]
                    && p[0]["prompt_bytes"] == p[1]["prompt_bytes"])
        );
    }
}
