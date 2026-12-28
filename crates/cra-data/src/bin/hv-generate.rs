#![forbid(unsafe_code)]

#[path = "hv-generate/ir.rs"]
mod ir;
#[path = "hv-generate/recipes.rs"]
mod recipes;
#[path = "hv-generate/rng.rs"]
mod rng;
#[path = "hv-generate/stages.rs"]
mod stages;
#[path = "hv-generate/value.rs"]
mod value;
#[path = "hv-generate/verify.rs"]
mod verify;

use ir::{Task, sha};
use recipes::{
    ChainPlan, DagPlan, IntervalPlan, MatrixPlan, MultipathPlan, RecurrencePlan, SetsPlan,
    add_irrelevant, chain, chain_variant, dag, interval, matrix, multipath, recurrence, sets,
};
use rng::Rng;
use serde_json::{Value as Json, json};
use stages::Stage;
use std::collections::{BTreeMap, BTreeSet};
use std::fs::{self, OpenOptions};
use std::io::Write;
use std::path::Path;
use value::Value;

const KINDS: [&str; 10] = [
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
];

#[derive(Clone)]
struct Profile {
    seed: u64,
    wide: bool,
    reserved_template: bool,
    max_stages: usize,
    distractor_max: usize,
    stratum: &'static str,
}

impl Profile {
    fn template(&self, rng: &mut Rng) -> &'static str {
        if self.reserved_template {
            rng.choose::<&str>(&recipes::RESERVED_TEMPLATES)
        } else {
            rng.choose::<&str>(&recipes::TRAIN_TEMPLATES)
        }
    }
}

fn bucket(signature: &str) -> u64 {
    u64::from(sha(signature).as_bytes()[0] % 10)
}

fn signature_for(stages: &[Stage]) -> String {
    stages::stage_signature(stages, "chain")
}

fn chain_plan(
    profile: &Profile,
    seed: u64,
    kinds: &[&'static str],
    reserved: bool,
    template: &'static str,
) -> Option<ChainPlan> {
    for attempt in 0..400u64 {
        let mut rng = Rng::new(seed.wrapping_add(attempt.wrapping_mul(0x9e37_79b9)));
        let count = rng.range(1, profile.max_stages as i64) as usize;
        let start = if profile.wide {
            rng.range(31, 90)
        } else {
            rng.range(2, 30)
        };
        let mut stages = Vec::with_capacity(count);
        let mut value = start;
        let mut ok = true;
        for _ in 0..count {
            let kind = *rng.choose(kinds);
            let Some(stage) = Stage::random_bounded(kind, &mut rng, profile.wide) else {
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
        if !ok || stages.is_empty() {
            continue;
        }
        let signature = signature_for(&stages);
        let reserved_bucket = bucket(&signature) >= 6;
        if reserved_bucket != reserved {
            continue;
        }
        return Some(ChainPlan {
            start,
            stages,
            template,
            renderer: if profile.stratum == "expression" {
                "table"
            } else {
                "prose"
            },
        });
    }
    None
}

fn as_table(mut task: Task) -> Task {
    let mut clauses = Vec::new();
    for node in &task.nodes {
        if node.kind == "op" {
            clauses.push(node.clause.clone());
        }
    }
    let anchor = task
        .nodes
        .first()
        .map(|n| n.clause.clone())
        .unwrap_or_default();
    let table = clauses
        .iter()
        .enumerate()
        .map(|(i, clause)| format!("{}. {clause}", i + 1))
        .collect::<Vec<_>>()
        .join("\n");
    task.problem = format!(
        "Problem: A process uses whole numbers only. {anchor}\nOperation table:\n{table}\n{}",
        task.question
    );
    task
}

fn irrelevant_facts(_profile: &Profile, rng: &mut Rng, count: usize) -> Vec<String> {
    let mut facts = Vec::new();
    for _ in 0..count {
        let value = rng.range(2, 99);
        facts.push(match rng.range(0, 3) {
            0 => format!("An unrelated shipment contained {value} crates."),
            1 => format!("A separate counter once reached {value}."),
            2 => format!("Another list recorded {value} entries."),
            _ => format!("A different notebook mentioned {value} pages."),
        });
    }
    facts
}

fn compose_category(profile: &Profile, index: u64, target: &str) -> Option<(Task, Vec<Task>)> {
    let mut rng = Rng::new(profile.seed ^ index.wrapping_mul(0x9e37));
    match target {
        "base" => match rng.range(0, 2) {
            0 => {
                let template = profile.template(&mut rng);
                let kind = *rng.choose(&["scale", "shift", "dist", "maxc"]);
                let plan = chain_plan(profile, profile.seed ^ index, &[kind], false, template)?;
                let mut task = chain(&plan, profile.seed ^ index, &cluster("base", index), 0)?;
                task.category = "base";
                Some((task, Vec::new()))
            }
            1 => {
                let mut plan = SetsPlan::random(profile.seed ^ index);
                plan.template = profile.template(&mut rng);
                let task = sets(
                    &plan,
                    profile.seed ^ index,
                    &cluster("base", index),
                    profile.stratum,
                )?;
                Some((task, Vec::new()))
            }
            _ => {
                let plan = MatrixPlan::random(profile.seed ^ index);
                let task = matrix(
                    &plan,
                    profile.seed ^ index,
                    &cluster("base", index),
                    profile.stratum,
                )?;
                Some((task, Vec::new()))
            }
        },
        "composition" => {
            let template = profile.template(&mut rng);
            if rng.chance(30) && profile.stratum != "composition" {
                let mut plan = recipes::TreePlan::random(
                    profile.seed ^ index,
                    &["scale", "shift", "dist", "percent", "maxc", "minc"],
                    template,
                )?;
                if profile.stratum == "relation" {
                    plan.combine = '-';
                }
                let task = recipes::tree(
                    &plan,
                    profile.seed ^ index,
                    &cluster("composition", index),
                    1,
                )?;
                Some((task, Vec::new()))
            } else {
                let reserved = profile.stratum == "composition" || profile.reserved_template;
                let plan = chain_plan(
                    profile,
                    profile.seed ^ index.wrapping_mul(3),
                    &KINDS,
                    reserved,
                    template,
                )?;
                let mut task = chain(
                    &plan,
                    profile.seed ^ index,
                    &cluster("composition", index),
                    1,
                )?;
                if task.dims.r < 2 {
                    task.category = "base";
                }
                if profile.stratum == "expression" {
                    task = as_table(task);
                }
                Some((task, Vec::new()))
            }
        }
        "recursive" => {
            let template = profile.template(&mut rng);
            let mut plan = RecurrencePlan::random(
                profile.seed ^ index,
                if profile.wide { 9 } else { 3 },
                if profile.wide { 12 } else { 8 },
                if profile.wide { 211 } else { 97 },
            )?;
            plan.template = template;
            let task = recurrence(
                &plan,
                profile.seed ^ index,
                &cluster("recursive", index),
                profile.stratum,
            )?;
            Some((task, Vec::new()))
        }
        "constraint" => {
            if rng.chance(50) {
                let mut plan = DagPlan::random(profile.seed ^ index, true)?;
                plan.template = profile.template(&mut rng);
                let task = dag(
                    &plan,
                    profile.seed ^ index,
                    &cluster("constraint", index),
                    profile.stratum,
                    &[],
                )?;
                Some((task, Vec::new()))
            } else {
                let mut plan = IntervalPlan::random(profile.seed ^ index);
                plan.template = profile.template(&mut rng);
                let task = interval(
                    &plan,
                    profile.seed ^ index,
                    &cluster("constraint", index),
                    profile.stratum,
                )?;
                Some((task, Vec::new()))
            }
        }
        "distance" => {
            let template = profile.template(&mut rng);
            let plan = chain_plan(profile, profile.seed ^ index, &KINDS, false, template)?;
            let mut task = chain(&plan, profile.seed ^ index, &cluster("distance", index), 1)?;
            task.category = "distance";
            let count = rng.range(1, profile.distractor_max as i64) as usize;
            let facts = irrelevant_facts(profile, &mut rng, count);
            let mut task = add_irrelevant(task, &facts);
            task.category = "distance";
            Some((task, Vec::new()))
        }
        "counterfactual" => {
            let template = profile.template(&mut rng);
            let reserved = profile.stratum == "composition";
            let plan = chain_plan(profile, profile.seed ^ index, &KINDS, reserved, template)?;
            let base = chain(
                &plan,
                profile.seed ^ index,
                &cluster("counterfactual", index),
                1,
            )?;
            let mut sensitivity = None;
            for offset in 0..plan.stages.len() {
                let change = (rng.range(0, plan.stages.len() as i64 - 1) as usize + offset)
                    % plan.stages.len();
                let Some(candidate) = chain_variant(
                    &plan,
                    profile.seed ^ index ^ 0x51ed ^ offset as u64,
                    change,
                    &base.cluster,
                ) else {
                    continue;
                };
                if candidate.answer != base.answer {
                    sensitivity = Some(candidate);
                    break;
                }
            }
            let mut sensitivity = sensitivity?;
            sensitivity.category = "counterfactual";
            sensitivity.pair = Some((base.id.clone(), "sensitivity"));
            let facts = irrelevant_facts(profile, &mut rng, 1);
            let mut invariance = add_irrelevant(base.clone(), &facts);
            invariance.category = "counterfactual";
            invariance.pair = Some((base.id.clone(), "invariance"));
            Some((base, vec![sensitivity, invariance]))
        }
        "multipath" => {
            let mut plan = MultipathPlan::random(profile.seed ^ index)?;
            if profile.wide {
                plan.p += 9;
                plan.q += 9;
            }
            let task = multipath(
                &plan,
                profile.seed ^ index,
                &cluster("multipath", index),
                profile.stratum,
            )?;
            Some((task, Vec::new()))
        }
        _ => None,
    }
}

fn cluster(prefix: &str, index: u64) -> String {
    sha(format!("cra-hv-v1/{prefix}/{index}"))
}

fn category_targets(_profile: &Profile, count: usize) -> BTreeMap<&'static str, usize> {
    let shares = [
        ("base", 5),
        ("composition", 40),
        ("recursive", 15),
        ("distance", 10),
        ("constraint", 10),
        ("counterfactual", 12),
        ("multipath", 8),
    ];
    shares
        .iter()
        .map(|(name, share)| (*name, count * share / 100))
        .collect()
}

fn generate(
    profile: &Profile,
    count: usize,
    excluded_instances: &BTreeSet<String>,
    excluded_prompts: &BTreeSet<String>,
) -> Result<Vec<Task>, String> {
    let targets = category_targets(profile, count);
    let mut tasks = Vec::new();
    let mut instances = BTreeMap::<String, String>::new();
    let mut clusters = BTreeSet::<String>::new();
    let mut ids = BTreeSet::<String>::new();
    let mut prompts = BTreeSet::<String>::new();
    let mut slots = Vec::new();
    for (category, target) in &targets {
        for _ in 0..*target {
            slots.push(*category);
        }
    }
    let mut index = 0u64;
    let mut last_error = String::from("none");
    let mut multipath_taken = 0usize;
    for slot in slots {
        let mut accepted = 0;
        let mut attempts = 0;
        while accepted == 0 {
            if slot == "multipath" && multipath_taken >= 600 {
                break;
            }
            attempts += 1;
            if attempts > 60 {
                break;
            }
            index += 1;
            if index > (count as u64) * 400 {
                return Err(format!("generation shortfall in {slot}: {last_error}"));
            }
            let Some((base, variants)) = compose_category(profile, index, slot) else {
                continue;
            };
            let mut batch = vec![(base, false)];
            for variant in variants {
                batch.push((variant, true));
            }
            let mut ok = true;
            let mut batch_prompts = BTreeSet::new();
            for (task, is_variant) in &batch {
                if let Err(error) = verify::verify(task) {
                    last_error = format!("{}: {error}", task.recipe);
                    ok = false;
                    break;
                }
                let prompt = sha(task
                    .problem
                    .split_whitespace()
                    .collect::<Vec<_>>()
                    .join(" ")
                    .as_bytes());
                let instance = sha(task.canonical_ir().to_string());
                if !batch_prompts.insert(prompt.clone()) || prompts.contains(&prompt) {
                    ok = false;
                    break;
                }
                let same_cluster_pair = *is_variant
                    && instances
                        .get(&instance)
                        .is_some_and(|owner| owner == &task.cluster);
                if !same_cluster_pair
                    && (excluded_instances.contains(&instance)
                        || excluded_prompts.contains(&prompt))
                {
                    ok = false;
                    break;
                }
                let instance = task.canonical_ir().to_string();
                if let Some(owner) = instances.get(&instance) {
                    if owner != &task.cluster || !is_variant {
                        ok = false;
                        break;
                    }
                }
                if ids.contains(&task.id) {
                    ok = false;
                    break;
                }
            }
            if !ok {
                continue;
            }
            let batch_len = batch.len();
            for (task, _) in &batch {
                instances.insert(task.canonical_ir().to_string(), task.cluster.clone());
                ids.insert(task.id.clone());
                clusters.insert(task.cluster.clone());
                prompts.insert(sha(task
                    .problem
                    .split_whitespace()
                    .collect::<Vec<_>>()
                    .join(" ")
                    .as_bytes()));
            }
            tasks.extend(batch.into_iter().map(|(mut task, _)| {
                task.stratum = profile.stratum;
                task
            }));
            if slot == "multipath" {
                multipath_taken += 1;
            }
            accepted += 1;
            if tasks.len() % 5000 < batch_len {
                eprintln!("generated {} documents", tasks.len());
            }
        }
    }
    let mut fill_index = index;
    while tasks.len() < count {
        fill_index += 1;
        if fill_index > index.saturating_add(count as u64 * 20) {
            return Err("fill shortfall".into());
        }
        let Some((base, variants)) = compose_category(profile, fill_index, "composition") else {
            continue;
        };
        let mut ok = verify::verify(&base).is_ok();
        let mut batch = vec![(base, false)];
        batch.extend(variants.into_iter().map(|task| (task, true)));
        if ok {
            for (task, _) in &batch {
                if verify::verify(task).is_err() {
                    ok = false;
                    break;
                }
            }
        }
        if !ok {
            continue;
        }
        tasks.extend(batch.into_iter().map(|(task, _)| task));
    }
    Ok(tasks)
}

fn write_jsonl(path: &Path, rows: impl Iterator<Item = Json>) -> Result<String, String> {
    let mut bytes = Vec::new();
    for row in rows {
        serde_json::to_writer(&mut bytes, &row).map_err(|e| e.to_string())?;
        bytes.push(b'\n');
    }
    let mut file = OpenOptions::new()
        .create_new(true)
        .write(true)
        .open(path)
        .map_err(|e| format!("{}: {e}", path.display()))?;
    file.write_all(&bytes).map_err(|e| e.to_string())?;
    Ok(sha(&bytes))
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args = std::env::args().skip(1).collect::<Vec<_>>();
    let mut split = None;
    let mut count = None;
    let mut seed = None;
    let mut root = None;
    let mut out = None;
    let mut stratum_flag: &'static str = "iid";
    let mut exclude_files: Vec<String> = Vec::new();
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--split" => {
                split = Some(args.get(i + 1).cloned().ok_or("--split needs a value")?);
                i += 2;
            }
            "--count" => {
                count = Some(
                    args.get(i + 1)
                        .ok_or("--count needs a value")?
                        .parse::<usize>()?,
                );
                i += 2;
            }
            "--seed" => {
                seed = Some(
                    args.get(i + 1)
                        .ok_or("--seed needs a value")?
                        .parse::<u64>()?,
                );
                i += 2;
            }
            "--stratum" => {
                stratum_flag = Box::leak(
                    args.get(i + 1)
                        .cloned()
                        .ok_or("--stratum needs a value")?
                        .into_boxed_str(),
                );
                i += 2;
            }
            "--root" => {
                root = Some(args.get(i + 1).cloned().ok_or("--root needs a value")?);
                i += 2;
            }
            "--out" => {
                out = Some(args.get(i + 1).cloned().ok_or("--out needs a value")?);
                i += 2;
            }
            "--exclude" => {
                exclude_files.push(args.get(i + 1).cloned().ok_or("--exclude needs a value")?);
                i += 2;
            }
            other => return Err(format!("unknown argument {other}").into()),
        }
    }
    let root = root.ok_or("--root is required")?;
    if !Path::new(&root)
        .join("experiments/corpora/programmatic-math-v2")
        .exists()
    {
        return Err("root does not look like the CRA repository".into());
    }
    let split: &'static str = Box::leak(split.ok_or("--split is required")?.into_boxed_str());
    let out = out.ok_or("--out is required")?;
    let count = count.ok_or("--count is required")?;
    let seed = seed.unwrap_or(20_261_202);
    let profile = match split {
        "train" => Profile {
            seed,
            wide: false,
            reserved_template: false,
            max_stages: 4,
            distractor_max: 2,
            stratum: "iid",
        },
        "dev-iid" => Profile {
            seed,
            wide: false,
            reserved_template: false,
            max_stages: 4,
            distractor_max: 2,
            stratum: "iid",
        },
        "dev-ood" | "research" => Profile {
            seed,
            wide: stratum_flag != "composition" && stratum_flag != "template",
            reserved_template: stratum_flag == "template",
            max_stages: if stratum_flag == "depth" { 6 } else { 4 },
            distractor_max: if stratum_flag == "distractor" { 6 } else { 2 },
            stratum: stratum_flag,
        },
        "blind" => Profile {
            seed,
            wide: false,
            reserved_template: false,
            max_stages: 4,
            distractor_max: 2,
            stratum: "blind-iid",
        },
        _ => return Err("unsupported split".into()),
    };
    let mut excluded_instances = BTreeSet::new();
    let mut excluded_prompts = BTreeSet::new();
    for path in &exclude_files {
        let reader = std::io::BufReader::new(std::fs::File::open(path)?);
        for line in std::io::BufRead::lines(reader) {
            let row: Json = serde_json::from_str(&line?)?;
            if let Some(value) = row["canonical_instance_sha256"].as_str() {
                excluded_instances.insert(value.to_owned());
            }
            if let Some(value) = row["normalized_question_sha256"].as_str() {
                excluded_prompts.insert(value.to_owned());
            }
        }
    }
    let tasks = generate(&profile, count, &excluded_instances, &excluded_prompts)?;
    let dir = Path::new(&out);
    if dir.exists() && fs::read_dir(dir)?.next().is_some() {
        return Err("refusing to overwrite non-empty output directory".into());
    }
    fs::create_dir_all(dir)?;
    let text_rows = tasks
        .iter()
        .map(|t| json!({"id":t.id,"text":format!("{}\n{}",t.problem,t.solution)}));
    let reference_rows = tasks.iter().map(|t| json!({"id":t.id,"answer":t.answer_text,"answer_type":answer_type(&t.answer),"worked_steps":t.checks}));
    let ir_rows = tasks.iter().map(Task::to_json);
    let aux_rows = tasks.iter().map(Task::aux_json);
    let exclusion_rows = tasks.iter().map(|t| json!({
        "id":t.id,"split":split,"recipe":t.recipe,"category":t.category,"cluster_id":t.cluster,"stratum":t.stratum,
        "normalized_question_sha256":sha(t.problem.split_whitespace().collect::<Vec<_>>().join(" ").as_bytes()),
        "canonical_instance_sha256":sha(t.canonical_ir().to_string()),
        "structure_signature":sha(t.recipe.as_bytes().iter().chain(t.nodes.iter().filter(|n|n.kind=="op").flat_map(|n|n.op.as_bytes())).copied().collect::<Vec<_>>()),
        "dependency_signature":sha(format!("{}/D{}/W{}/R{}",t.recipe,t.dims.d,t.dims.w,t.dims.r).as_bytes()),
        "semantic_signature":sha(t.composition_key().as_bytes()),
        "template_id":t.template_id,"source":"cra-hv-v1"
    }));
    let cluster_rows = {
        let mut by_cluster = BTreeMap::<String, Vec<String>>::new();
        for task in &tasks {
            by_cluster
                .entry(task.cluster.clone())
                .or_default()
                .push(task.id.clone());
        }
        by_cluster.into_iter().map(|(cluster, members)| json!({"cluster_id":cluster,"split":split,"members":members,"kind":if members.len()>1{"counterfactual"}else{"single"}}))
    };
    let text_sha = write_jsonl(&dir.join("text.jsonl"), text_rows)?;
    let reference_sha = write_jsonl(&dir.join("references.jsonl"), reference_rows)?;
    let ir_sha = write_jsonl(&dir.join("ir.jsonl"), ir_rows)?;
    let aux_sha = write_jsonl(&dir.join("aux.jsonl"), aux_rows)?;
    let exclusion_sha = write_jsonl(&dir.join("exclusion-index.jsonl"), exclusion_rows)?;
    let cluster_sha = write_jsonl(&dir.join("clusters.jsonl"), cluster_rows)?;
    let mut by_category = BTreeMap::<String, u64>::new();
    let mut by_recipe = BTreeMap::<String, u64>::new();
    let mut by_template = BTreeMap::<String, u64>::new();
    let mut dims = BTreeMap::<String, u64>::new();
    for task in &tasks {
        *by_category.entry(task.category.to_owned()).or_default() += 1;
        *by_recipe.entry(task.recipe.to_owned()).or_default() += 1;
        *by_template.entry(task.template_id.to_owned()).or_default() += 1;
        for (name, value) in [
            ("E", task.dims.e),
            ("D", task.dims.d),
            ("N", task.dims.n),
            ("H", task.dims.h),
            ("K", task.dims.k),
        ] {
            let bucket = format!("{name}{value}");
            *dims.entry(bucket).or_default() += 1;
        }
    }
    let manifest = json!({
        "schema":"cra-hv-split-v1","split":split,"seed":seed,"stratum":profile.stratum,
        "rows":tasks.len(),"clusters":tasks.iter().map(|t|&t.cluster).collect::<BTreeSet<_>>().len(),
        "category_rows":by_category,"recipe_rows":by_recipe,"template_rows":by_template,"dimension_rows":dims,
        "files":{"text.jsonl":text_sha,"references.jsonl":reference_sha,"ir.jsonl":ir_sha,"aux.jsonl":aux_sha,"exclusion-index.jsonl":exclusion_sha,"clusters.jsonl":cluster_sha},
        "model_facing":"text.jsonl only; IR and auxiliary annotations are stored separately and are not part of the document.",
        "verification":"every task passed the crate-local independent IR recomputation before writing",
        "admission":"candidate only; no training, tokenizer fit, or formal release"
    });
    let mut bytes = serde_json::to_vec_pretty(&manifest)?;
    bytes.push(b'\n');
    fs::write(dir.join("manifest.json"), bytes)?;
    println!("{}", serde_json::to_string_pretty(&manifest)?);
    Ok(())
}

fn answer_type(answer: &Value) -> &'static str {
    match answer {
        Value::Int(_) => "integer",
        Value::Rat(_, _) => "fraction",
        Value::Pair(_, _) => "pair",
        Value::Bool(_) => "boolean",
        Value::Set(_) => "set",
        Value::Mat2(_) => "matrix",
    }
}
