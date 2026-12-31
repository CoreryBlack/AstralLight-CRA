//! One process per arm, seed and family. Meter only model work, not disk I/O or scoring.
use cra_ucb::{models::Model, *};
use serde_json::{Value, json};
use std::{env, fs, time::Instant};
fn measured<T>(f: impl FnOnce() -> T) -> (T, [u64; 4]) {
    let clock = Instant::now();
    let a = meter();
    let out = f();
    let b = meter();
    (
        out,
        [
            b[0] - a[0],
            b[1] - a[1],
            b[3].saturating_sub(a[3]),
            clock.elapsed().as_nanos() as u64,
        ],
    )
}
fn step(m: &mut Model, ep: &Episode, pool: &mut Vec<usize>, warm: bool) -> Value {
    let choices: Vec<_> = pool.iter().map(|&i| ep.inputs[i][0]).collect();
    let active = !warm && choices.len() <= 5;
    let ((index, reason), select) = measured(|| {
        if active {
            m.choose(&choices)
        } else {
            (0, Value::Null)
        }
    });
    let id = pool.remove(index);
    let x = choices[index];
    let ((p, route), pred) = measured(|| m.predict(x));
    let y = ep.inputs[id][1];
    let ((grad, rls, detail), update) = measured(|| m.learn(x, y, warm));
    let cost = std::array::from_fn::<_, 4, _>(|i| select[i] + pred[i] + update[i]);
    assert!(p.is_finite());
    json!({"instance":ep.instance,"x":x,"y":y,"pred":p,"active":active,"pool":choices,"choice":index,"reason":reason,"route":route,"grad":grad,"rls":rls,"detail":detail,"counts":m.counts(),"external":m.external_bytes(),"select":select,"predict":pred,"update":update,"cost":cost})
}
fn persist(root: &str, name: &str, m: &Model, cfg: &Config) -> Value {
    let b = m.save();
    assert!(b.len() <= cfg.storage);
    let file = format!("{name}.bin");
    put(format!("{root}/{file}"), &b);
    json!({"file":file,"parameter_hash":m.parameters(),"sha":hash(&b),"bytes":b.len(),"counts":m.counts(),"external":m.external_bytes()})
}
fn main() -> R<()> {
    let start = Instant::now();
    let args: Vec<_> = env::args().collect();
    let a = args[1].chars().next().unwrap();
    let seed = args[2].parse::<u64>()?;
    let t = args[3].parse::<usize>()?;
    let root = format!("{}/{seed}-{t}-{a}", args[4]);
    fs::create_dir(&root)?;
    let cfg = config();
    let train = load(seed, t, "train");
    let mut warm = vec![];
    let mut total = 0;
    let mut reset_cost = vec![];
    let source = if "BCD".contains(a) {
        Some(format!("{}/{seed}-{t}-A", args[4]))
    } else {
        None
    };
    let initial = if let Some(path) = &source {
        let j: Value = serde_json::from_slice(&fs::read(format!("{path}/train.json"))?)?;
        total = j["total"].as_u64().unwrap();
        let b = fs::read(format!("{path}/prepared.bin"))?;
        assert_eq!(hash(&b), j["prepared"]["sha"]);
        Model::from_standard(Model::restore(&b)?, a)
    } else {
        let mut m = Model::init(a, seed, train[0].code)?;
        persist(&root, "initial", &m, &cfg);
        for (k, ep) in train.iter().enumerate() {
            let mut pool = (0..13).collect();
            for i in 1..=13 {
                let mut e = step(&mut m, ep, &mut pool, true);
                total += e["cost"][0].as_u64().unwrap();
                e["snapshot"] = persist(&root, &format!("train-{k}-{i}"), &m, &cfg);
                warm.push(e);
            }
            let (_, cost) = measured(|| m.reset());
            total += cost[0];
            reset_cost.push(cost);
        }
        m
    };
    assert!(total <= cfg.warm, "warm cap exceeded {total}");
    let prepared = persist(&root, "prepared", &initial, &cfg);
    put(
        format!("{root}/train.json"),
        &serde_json::to_vec(
            &json!({"charged_to":source,"total":total,"updates":warm,"resets":reset_cost,"prepared":prepared}),
        )?,
    );
    for split in ["val", "test"] {
        let episodes = load(seed, t, split);
        let ep = &episodes[0];
        let mut m = Model::restore(&initial.save())?;
        assert_eq!(m.save(), initial.save());
        let mut pool = (0..13).collect();
        let mut rows = vec![];
        let mut used = 0;
        for i in 1..=13 {
            let mut e = step(&mut m, ep, &mut pool, false);
            used += e["cost"][0].as_u64().unwrap();
            e["cumulative"] = json!(used);
            e["snapshot"] = persist(&root, &format!("{split}-{i}"), &m, &cfg);
            rows.push(e);
        }
        put(format!("{root}/{split}.json"), &serde_json::to_vec(&rows)?);
    }
    let usage = meter();
    put(
        format!("{root}/resource.json"),
        &serde_json::to_vec(&json!({"meter":usage,"seconds":start.elapsed().as_secs_f64()}))?,
    );
    Ok(())
}
