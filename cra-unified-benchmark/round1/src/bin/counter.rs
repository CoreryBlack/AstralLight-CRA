//! Post hoc, paired frozen-data ablations. No changes to official outcomes.
use cra_general::{NativeCra, train::native::ucb::Stream};
use cra_ucb::{models::Model, *};
use serde_json::{Value, json};
use std::{env, fmt::Write, fs};
fn main() -> R<()> {
    let args = env::args().collect::<Vec<_>>();
    let (root, out) = (&args[1], &args[2]);
    fs::create_dir(out)?;
    let mut table = String::from(
        "seed,family,intervention,correct,graph_called,search,accepted,proposal_exhausted,active_off_fifo\n",
    );
    for &s in &config().seeds {
        for t in 1..=3 {
            let ep = &load(s, t, "test")[0];
            let dir = format!("{root}/{s}-{t}-F");
            let b = fs::read(format!("{dir}/prepared.bin"))?;
            let official: Vec<Value> =
                serde_json::from_slice(&fs::read(format!("{dir}/test.json"))?)?;
            for arm in ["reference", "no_archive", "fifo"] {
                let mut model = if arm == "no_archive" {
                    let (n, h, stream): (Vec<u8>, Vec<u8>, Stream) = bincode::deserialize(&b[1..])?;
                    let mut m = NativeCra::restore(&n)?;
                    m.ucb_archive(Default::default());
                    let mut v = vec![5u8];
                    bincode::serialize_into(&mut v, &(m.snapshot()?, h, stream))?;
                    Model::restore(&v)?
                } else {
                    Model::restore(&b)?
                };
                let mut pool = ep.inputs.clone();
                let (mut search, mut accepted, mut exhausted, mut off) = (0, 0, 0, 0);
                let mut logs = vec![];
                for (i, e) in official.iter().enumerate() {
                    let j = if arm == "fifo" {
                        0
                    } else {
                        e["choice"].as_u64().unwrap() as usize
                    };
                    let [x, y] = pool.remove(j);
                    if i >= 8 && j != 0 {
                        off += 1;
                    }
                    let p = model.predict(x);
                    let (_, _, event) = model.learn(x, y, false);
                    search += usize::from(!event["search"].is_null());
                    accepted += usize::from(event["accepted"] == true);
                    exhausted += usize::from(event["search"]["exhausted"] == true);
                    if arm == "reference" {
                        assert_eq!(event, e["detail"]);
                        assert_eq!(hash(&model.save()), e["snapshot"]["sha"]);
                    }
                    logs.push(json!([x, y, p, event]));
                }
                let mut correct = 0;
                let mut graph = 0;
                let mut results = vec![];
                for &[x, y] in &ep.tests {
                    let (p, route) = model.predict(x);
                    correct += usize::from(p.round() == y);
                    graph += usize::from(route["graph"] == true);
                    results.push(json!([x, y, p, route]));
                }
                writeln!(
                    table,
                    "{s},{t},{arm},{correct},{graph},{search},{accepted},{exhausted},{off}"
                )?;
                put(
                    format!("{out}/{s}-{t}-{arm}.json"),
                    &serde_json::to_vec(&json!({"log":logs,"predictions":results}))?,
                );
                put(format!("{out}/{s}-{t}-{arm}.bin"), &model.save());
            }
        }
    }
    put(format!("{out}/summary.csv"), table.as_bytes());
    Ok(())
}
