//! Read sealed old inputs verbatim. Targets are never given to the individual.
use super::{
    live::{Individual, Response},
    run::Input,
    *,
};
use serde::Serialize;
use sha2::{Digest, Sha256};
use std::collections::{BTreeMap, BTreeSet};
pub(super) type Item = (String, String, Input, String, Vec<usize>, Vec<String>);
const PRIOR: &str = "experiments/verification/cra-number-dynamics-v1";
pub(super) fn cases(seed: u64) -> R<Vec<Item>> {
    let dir = env::var_os("CRA_OLD_PAPER")
        .map(PathBuf::from)
        .unwrap_or_else(|| "experiments/runs/cra-number-dynamics-v1/benchmark".into());
    let name = format!("inputs-{seed}.json");
    let bytes = fs::read(dir.join(&name))?;
    let key = format!("{:x}  grade/{name}", Sha256::digest(&bytes));
    if !fs::read_to_string(format!("{PRIOR}/predictions.sha256"))?
        .lines()
        .any(|s| s == key)
    {
        return Err("paper digest mismatch".into());
    }
    Ok(serde_json::from_slice(&bytes)?)
}
#[derive(Default, Serialize)]
struct Score {
    n: usize,
    correct: usize,
    steps: usize,
    correct_steps: usize,
    full: usize,
    answered: usize,
    order: usize,
    planned: usize,
    plan_exact: usize,
}
impl Score {
    fn record(&mut self, (_, _, _, answer, order, steps): &Item, response: &Response) {
        self.n += 1;
        self.answered += response.answer.is_some() as usize;
        let right = response.answer.as_ref() == Some(answer);
        self.correct += right as usize;
        self.steps += steps.len();
        if !order.is_empty() {
            self.planned += response
                .plan
                .iter()
                .zip(order)
                .filter(|(a, b)| a == b)
                .count();
            self.plan_exact += usize::from(&response.plan == order);
        }
        let mut full = right && response.steps.len() == steps.len();
        for (k, expected) in steps.iter().enumerate() {
            let pos = response.steps.get(k).is_some_and(|(j, _)| *j == order[k]);
            let hit = pos && response.steps[k].1.to_string() == *expected;
            self.order += pos as usize;
            self.correct_steps += hit as usize;
            full &= hit;
        }
        self.full += full as usize;
    }
}
pub(super) fn evaluate(net: &mut Individual, paper: &[Item], ablate: &str) -> R<(Value, Value)> {
    let mut log = vec![];
    let mut metrics = BTreeMap::<String, Score>::new();
    net.host.uses = [0; 12];
    net.host.shared = 0;
    net.host.blocked = if ablate == "no_shared" {
        net.catalog.bodies().iter().find_map(|b| {
            if let cra_general::cognition::Body::Share { source, .. } = b {
                Some(*source)
            } else {
                None
            }
        })
    } else {
        None
    };
    net.invert = ablate == "reverse";
    for (i, c) in paper.iter().enumerate() {
        let (set, sub, input, _, _, _) = c;
        if !ablate.is_empty()
            && !matches!(
                set.as_str(),
                "school-unit"
                    | "v4-chain"
                    | "sequence"
                    | "school-expr"
                    | "v4-transfer"
                    | "mixed"
                    | "nested"
            )
        {
            continue;
        }
        let q = input.words.concat();
        let response = net.solve(input);
        let mut groups = vec![set.clone(), format!("{set}/{sub}")];
        if set.starts_with("v4-")
            && let Some((_, op, _)) = engine::pair(&q)
        {
            groups.push(format!("{set}/op-{}", op as char));
        }
        if set == "school-expr" {
            groups.push(if c.5.iter().any(|z| z.contains('/')) {
                "requires-fractions".into()
            } else {
                "integral-trace".into()
            });
            groups.push(format!("class/{}", input.mode));
        }
        for g in groups {
            metrics.entry(g).or_default().record(c, &response);
        }
        log.push(json!([i, response.answer, response.steps, response.plan]));
    }
    Ok((
        json!({"scores":metrics,"calls":net.host.uses,"shared":net.host.shared,"blocked":net.host.blocked}),
        json!(log),
    ))
}
fn seen(dir: &Path, seed: u64) -> R<BTreeSet<String>> {
    let mut prompts = BTreeSet::new();
    let log: Value = serde_json::from_slice(&fs::read(
        dir.join(format!("discovery/discovery-{seed}.json")),
    )?)?;
    for event in log["history"].as_array().unwrap() {
        let op = event["source"].as_str().unwrap();
        for part in ["train", "review"] {
            let data = event[part].as_array().unwrap();
            for row in data {
                let [a, b]: [i64; 2] = serde_json::from_value(row["input"].clone())?;
                if event["self"] == true {
                    prompts.insert(format!("{}{op}{b}", row["output"][0]));
                } else {
                    prompts.insert(format!("{a}{op}{b}"));
                }
            }
        }
    }
    for &op in runtime::MARKS {
        for y in [-31, 0, 31] {
            prompts.insert(format!("173{}{y}", op as char));
        }
    }
    let log: Value =
        serde_json::from_slice(&fs::read(dir.join(format!("train/grown-{seed}.json")))?)?;
    for x in log["queries"].as_array().unwrap() {
        let [a, b, c]: [i64; 3] = serde_json::from_value(x["input"].clone())?;
        let [l, r]: [char; 2] = serde_json::from_value(x["marks"].clone())?;
        let d = &x["depth"];
        let q = if d[0] == 1 {
            format!("({a}{l}{b}){r}{c}")
        } else if d[1] == 1 {
            format!("{a}{l}({b}{r}{c})")
        } else {
            format!("{a}{l}{b}{r}{c}")
        };
        prompts.insert(q);
    }
    Ok(prompts)
}
pub fn check(src: &Path, phase: &str, out: &Path, seed: u64) -> R<()> {
    let t = Trainer::load_checkpoint(src.join(format!("{phase}/grown-{seed}.ckpt")))?;
    let base = Trainer::load_checkpoint(parent(seed))?;
    let mut paper = cases(seed)?;
    let count = paper.len();
    world::novel(&mut paper, seed);
    let known = seen(src, seed)?;
    let mut overlap = BTreeMap::<String, usize>::new();
    for (set, _, q, ..) in &paper {
        if known.contains(&q.words.concat()) {
            *overlap.entry(set.clone()).or_default() += 1;
        }
    }
    let m = t.model();
    let data: Value = serde_json::from_slice(&fs::read(
        src.join(format!("discovery/discovery-{seed}.json")),
    )?)?;
    let (rows, _) = grow::lesson(base.model(), &data)?;
    let keys = rows.iter().map(|r| r.cue).collect::<Vec<_>>();
    let accuracy = |model: &GeneralCraLm| -> R<usize> {
        Ok(model
            .cognitive_tokens(&keys)?
            .iter()
            .zip(&rows)
            .filter(|(z, r)| **z == r.token)
            .count())
    };
    let mut net = Individual::load(m)?;
    let exact = serde_json::to_value(net.catalog.bodies())? == data["bodies"];
    let base_valid = Individual::load(base.model()).is_ok();
    net.host.old.verify(m)?;
    let mut memory = retention::check(m)?;
    let mut old = retention::check(base.model())?;
    let prior = paper::json_file(format!("{PRIOR}/grade/scores-{seed}.json"))?;
    for (k, v) in old.as_object().unwrap() {
        assert_eq!(v, &prior["measures"]["compact"]["retention"][k]);
    }
    for gap in [8, 32] {
        memory[format!("novel{gap}")] = new_worlds(m, gap, 0xc712_0000)?;
        old[format!("novel{gap}")] = new_worlds(base.model(), gap, 0xc712_0000)?;
    }
    let mut report = json!({"parameters":weights(&t),"seed":seed,"steps":t.step_count(),"before":old,"after":memory,"exact":exact,"parent_valid":base_valid,"keys":[accuracy(base.model())?,accuracy(m)?,rows.len()],"overlap":overlap,"original_questions":count});
    save(
        &out.join(format!("new-{seed}.json")),
        &json!(&paper[count..]),
    )?;
    for arm in ["", "no_shared", "reverse"] {
        let (stats, answers) = evaluate(&mut net, &paper, arm)?;
        let name = if arm.is_empty() { "whole" } else { arm };
        if arm.is_empty() {
            eprintln!(
                "{phase} {seed} V4 {} mul {} div {} expr {} 8 {} 32 {} history {}",
                stats["scores"]["v4-chain"]["correct"],
                stats["scores"]["school-unit/*"]["correct"],
                stats["scores"]["school-unit//"]["correct"],
                stats["scores"]["school-expr"]["correct"],
                report["after"]["gap8"]["correct"],
                report["after"]["gap32"]["correct"],
                report["after"]["history"]["correct"]
            );
        }
        report[name] = stats;
        save(
            &out.join(format!("{name}-{seed}-predictions.json")),
            &answers,
        )?;
    }
    // A deliberate external-memory control, segregated from the tested individual.
    let mut copy = Individual {
        host: live::Bridge::load(base.model())?,
        catalog: cra_general::cognition::Catalog::new(serde_json::from_value(
            data["bodies"].clone(),
        )?)?,
        policy: rows.iter().map(|r| (r.cue, r.token)).collect(),
        invert: false,
    };
    let (stats, answers) = evaluate(&mut copy, &paper, "external")?;
    report["external"] = stats;
    save(
        &out.join(format!("external-{seed}-predictions.json")),
        &answers,
    )?;
    report["controls"] = controls(base.model(), m, &paper, &data)?;
    save(&out.join(format!("scores-{seed}.json")), &report)
}
fn new_worlds(m: &GeneralCraLm, gap: usize, start: u64) -> R<Value> {
    use super::{WorkingMode, earlier};
    use cra_general::{core::evolution::ReadMode, rng::SplitMix64};
    let mut hits = vec![];
    for key in start..start + 24 {
        let w = earlier::World::new(key)?;
        let mut copy = m.clone();
        for (x, y) in &w.support {
            copy.observe(copy.forward_low_memory(x)?, *y)?;
        }
        let mut r = SplitMix64::new(key ^ 0x3314);
        let mut rows = vec![];
        for order in &earlier::ORDERS[4..] {
            for a in 0..8 {
                let v = [a, (a + 1) % 8, (a + 4 + earlier::pick(&mut r, 4)) % 8];
                let mut ids = vec![];
                for &role in order {
                    let ix = w.outcome.iter().position(|&x| x == v[role]).unwrap();
                    ids.extend([8 + role as u32, ix as u32]);
                }
                ids.extend((0..gap).map(|_| 15 + earlier::pick(&mut r, 4) as u32));
                for (cue, &selected) in v[..2].iter().enumerate() {
                    for op in 0..2 {
                        let mut q = ids.clone();
                        q.insert(6 + gap / 2, 11 + cue as u32);
                        q.push(13 + op as u32);
                        rows.push(earlier::Sample {
                            ids: q,
                            y: earlier::apply(selected, op),
                        });
                    }
                }
            }
        }
        let (events, labels) = w.batch(&rows);
        let f = copy.forward_events(&events, ReadMode::Full, WorkingMode::Learned)?;
        for (z, y) in f.logits().data().chunks_exact(30).zip(labels) {
            hits.push(usize::from(
                (0..30).max_by(|&i, &j| z[i].total_cmp(&z[j])).unwrap() as i64 == y,
            ));
        }
    }
    Ok(json!({"n":hits.len(),"correct":hits.iter().sum::<usize>(),"hits":hits}))
}

// Remove the self-generated demonstrations, remove one observation channel,
// reverse the proposal ranking, or withhold the new interface altogether.
fn controls(base: &GeneralCraLm, m: &GeneralCraLm, paper: &[Item], data: &Value) -> R<Value> {
    use cra_general::cognition::{
        Body, Catalog,
        formation::{self, Observation},
    };
    let mut h = live::Bridge::load(base)?;
    let leaves = Catalog::new(vec![Body::Leaf; h.marks.len()])?;
    let mut reversed = leaves.clone();
    let original: Vec<Body<i64>> = serde_json::from_value(data["bodies"].clone())?;
    let rehearsed = Catalog::new(
        original[..data["anonymous_end"].as_u64().ok_or("missing boundary")? as usize].to_vec(),
    )?;
    let mut checks = vec![];
    for e in data["history"].as_array().ok_or("no source episodes")? {
        let mut fit: Vec<Observation> = serde_json::from_value(e["train"].clone())?;
        let mut review: Vec<Observation> = serde_json::from_value(e["review"].clone())?;
        let mut rank: Vec<usize> = serde_json::from_value(e["rank"].clone())?;
        rank.reverse();
        let next = formation::acquire(&mut h, &reversed, &fit, &review, &rank);
        let mut r = json!({"mark":e["source"],"reverse_ok":next.is_ok()});
        if let Ok(cat) = next {
            reversed = cat;
        }
        if e["self"] == false {
            // Identical observations and held reviews for both arms. These
            // panels never select a checkpoint or feed the learner.
            if fit[0].output.len() == 1 {
                let mut panels = vec![];
                for end in [1, 2, 4, 8, 16, 32, 63] {
                    let subset = fit
                        .iter()
                        .filter(|e| (-end - 1..=end).contains(&e.input[0]))
                        .cloned()
                        .collect::<Vec<_>>();
                    let mut outcomes = vec![];
                    for c in [&leaves, &rehearsed] {
                        let next = base.form_unit(&mut h, c, &subset, &review);
                        let shared = next.as_ref().is_ok_and(|(v, _)| {
                            matches!(v.bodies().last(), Some(Body::Share { .. }))
                        });
                        outcomes.push(json!({"accepted":next.is_ok(),"shared":shared}));
                    }
                    panels.push(json!({"end":end,"examples":subset.len(),"no_self":outcomes[0],"self":outcomes[1]}));
                }
                r["panels"] = json!(panels);
            }
            let alone = base.form_unit(&mut h, &leaves, &fit, &review);
            r["without_self"] = json!(alone.is_ok());
            if fit[0].output.len() > 1 {
                for z in fit.iter_mut().chain(&mut review) {
                    z.output.truncate(1);
                }
                let projected = base.form_unit(&mut h, &leaves, &fit, &review);
                r["first_port_only"] = json!(projected.is_ok());
            }
        }
        checks.push(r);
    }
    let rt = runtime::Runtime::load(m, runtime::decode(m)?)?;
    let mut output = json!({});
    for &op in runtime::MARKS {
        let qs = paper
            .iter()
            .filter(|x| x.0 == "school-unit" && x.1 == (op as char).to_string())
            .collect::<Vec<_>>();
        let prompts = qs.iter().map(|q| q.2.words.concat()).collect::<Vec<_>>();
        let y = engine::emit(m, Some(&rt), &prompts)?;
        let right = qs
            .iter()
            .zip(y)
            .filter(|(q, y)| y.as_ref() == Some(&q.3))
            .count();
        output[(op as char).to_string()] = json!([right, qs.len()]);
    }
    Ok(
        json!({"discovery":checks,"old_interface":output,"same_reversed":serde_json::to_value(reversed.bodies())?==data["bodies"]}),
    )
}
