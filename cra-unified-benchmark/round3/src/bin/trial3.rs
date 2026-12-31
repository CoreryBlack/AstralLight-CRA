use cra_general::rng::SplitMix64;
use cra_ucb::{models::Model, *};
use serde_json::{Value, json};
use std::{env, fs, time::Instant};
fn main() -> R<()> {
    let clock = Instant::now();
    let args: Vec<_> = env::args().collect();
    let [root, split, seed, arm, budget, mode, group] = &args[1..] else {
        panic!()
    };
    let s = seed.parse()?;
    let a = arm.chars().next().unwrap();
    let cfg = config();
    let cap = if budget == "feedback" {
        cfg.feedback
    } else {
        cfg.compute
    };
    let dir = format!("{root}/{split}-{seed}-{arm}-{budget}-{mode}-{group}");
    fs::create_dir(&dir)?;
    let parent = prior(split, s, a, budget);
    let sets = cases(split, s);
    let mut m = Model::start(&parent, mode)?;
    let mut stages = vec![];
    let mut rng = SplitMix64::new(s + 91431);
    for j in match group.as_str() {
        "easy" => 0..1,
        "six" => 1..3,
        "hidden" => 3..4,
        "left" => 4..5,
        "right" => 5..6,
        _ => panic!(),
    } {
        let case = &sets[j];
        let t = &case.task;
        let plan = match mode.as_str() {
            "given" => diagram(case.family, case.side, j == 2),
            "wrong" => diagram((case.family + 1) % 3, case.side, j == 2),
            _ => vec![],
        };
        let mut pool: Vec<_> = (0..13).collect();
        let mut spent = 0;
        let mut log = vec![];
        let mut old = parent.clone();
        for i in 0..=13 {
            let b = m.save();
            assert!(b.len() <= cfg.storage);
            let file = format!("{j}-{i}.z");
            put(format!("{dir}/{file}"), &pack(&b, &old));
            old = b;
            let mut r = json!({"file":file,"sha":hash(&old),"bytes":old.len(),"info":m.info(),"spent":spent});
            if i == 13 {
                log.push(r);
                break;
            }
            let q: Vec<_> = pool
                .iter()
                .map(|&k| [t.inputs[k][0], t.inputs[k][1]])
                .collect();
            let ch: Vec<_> = pool.iter().map(|&k| case.channels[k]).collect();
            let wall = Instant::now();
            let pre = meter();
            let (idx, why) = if i < 8 || mode == "fixed" {
                (0, Value::Null)
            } else if mode == "random" {
                (rng.next_u64() as usize % pool.len(), Value::Null)
            } else if j < 3 {
                m.choose(t.code, 2, &q)
            } else {
                m.ask(&q, &ch, mode)
            };
            let id = pool.remove(idx);
            let c = ch[idx];
            let x = &q[idx];
            let sel = meter();
            let p = m.answer(c, x, mode);
            let pred = meter();
            let y = t.inputs[id][2];
            let detail = m.observe3(c, x, y, mode, &plan);
            let tree = if mode == "tree" {
                m.tree(c, x).1
            } else {
                Value::Null
            };
            let end = meter();
            let cost = end[0] - pre[0];
            assert!(p.0.is_finite());
            let ok = spent + cost <= cap;
            r["next"] = json!({"id":id,"pool":q,"channels":ch,"choice":idx,"why":why,"row":t.inputs[id],"prediction":p,"event":detail,"tree":tree,"select":sel[0]-pre[0],"predict":pred[0]-sel[0],"learn":end[0]-pred[0],"cost":cost,"cycles":end[1]-pre[1],"energy":end[3].saturating_sub(pre[3]),"ns":wall.elapsed().as_nanos(),"ok":ok});
            log.push(r);
            if !ok {
                m = Model::restore(&old)?;
                assert_eq!(m.save(), old);
                break;
            }
            spent += cost;
        }
        if budget == "feedback" {
            assert_eq!(log.len(), 14, "feedback cap exceeded {dir} {j}")
        }
        stages.push(json!({"case":j,"rows":log}));
    }
    put(
        format!("{dir}/log.json"),
        &serde_json::to_vec(
            &json!({"parent":hash(&parent),"stages":stages,"meter":meter(),"wall":clock.elapsed().as_secs_f64()}),
        )?,
    );
    Ok(())
}
