//! Reconstruct an archived period using the original training engine. This
//! process only receives the training prefix, boundary and observed step count.
//! No questions, suggestions or scores can be passed back by the reader.
use cra_general::train::ports::PairRule;
use cra_structure::{
    Any, ROWS, batches,
    discover::{Episode, Query, horizon::*},
    hash, put,
};
use serde_json::{Value, json};
use std::{
    fs,
    io::{BufWriter, Write},
    path::Path,
};

fn main() -> Any<()> {
    let args: Vec<_> = std::env::args().collect();
    assert_eq!(args.len(), 5, "prefix boundary plan output");
    let base = Path::new(&args[1]);
    let dir = Path::new(&args[4]);
    fs::create_dir(dir)?;
    let keys: [Vec<u8>; 4] =
        ["pool", "feedback", "x", "y"].map(|s| fs::read(base.join(s)).unwrap());
    let digests = keys.each_ref().map(|b| hash(b));
    let plan: Value = serde_json::from_slice(&fs::read(&args[3])?)?;
    assert_eq!(json!(digests), plan["data"]);
    let method = plan["method"].as_str().unwrap();
    let dense = method == "LongContrastScopeDelayed";
    assert!(
        dense
            || matches!(
                method,
                "LongContrastJointScopeDelayed" | "LongContrastJointLateScopeDelayed"
            )
    );
    let seed = plan["seed"].as_u64().unwrap();
    let n = plan["tail"].as_u64().unwrap() as usize;
    assert!((32..=10_000).contains(&n));
    let entry: Life<<Fused as Learner>::Image> = bincode::deserialize(&fs::read(&args[2])?)?;
    assert_eq!(entry.after, 4);
    let (mut m, mut at, history) =
        entry.open::<Fused>(seed, method, Policy::Delayed, digests.clone())?;
    let before = at.clone();
    let [a, b, x, y] = keys;
    let items: Vec<_> = Query::parse(&a)
        .into_iter()
        .zip(b.chunks_exact(4))
        .map(|(query, observed)| Episode {
            query,
            observed: observed.to_vec(),
        })
        .collect();
    let study = Study::seen(&items);
    let labels = y.into_iter().map(i64::from).collect::<Vec<_>>();
    let groups = batches(&x)?;
    assert_eq!(
        [items.len(), groups.len() * ROWS, labels.len()],
        [1024, 512, 512]
    );
    let stream = Streams {
        input: &groups,
        labels: &labels,
    };
    let mut saved = vec![];
    let mut losses = vec![];
    let mut file = BufWriter::new(fs::File::create_new(dir.join("dense.tmp"))?);
    for i in 0..=n {
        if i > 0 {
            let rate = 0.003 / (1. + ((i - 1) / 8 * 8) as f64 / 192.);
            let step = at.learn(&mut m, Some(&study), Some(&stream), 1, rate, PairRule::Mean)?;
            losses.extend(step.losses);
        }
        let frame = (0..=8).position(|k| i == k * n / 8);
        if dense || frame.is_some() {
            let wire = bincode::serialize(&m.build(&study))?;
            if dense {
                file.write_all(&(wire.len() as u32).to_le_bytes())?;
                file.write_all(&wire)?;
            }
            if let Some(k) = frame {
                put(dir.join(format!("p{k}.ckpt")), &wire)?;
                saved.push(
                    json!({"tick":i,"frame":k,"hash":hash(&wire),"cursor":at,"route":m.mixed()}),
                );
            }
        }
    }
    file.flush()?;
    assert_eq!(saved.len(), 9);
    let state = Life::capture(&m, &at, &history, Policy::Delayed, seed, method, 4, digests);
    let seg = Segment {
        before,
        after: at,
        seen: [1024, 512],
        losses,
    };
    put(dir.join("loss.json"), &serde_json::to_vec(&seg)?)?;
    put(
        dir.join("identities.json"),
        &serde_json::to_vec(&json!({
            "seed":seed,"steps":n,"frames":saved,
            "state":hash(&bincode::serialize(&state.image)?),
            "life":hash(&bincode::serialize(&state)?),
            "history":hash(&serde_json::to_vec(&history)?)
        }))?,
    )?;
    Ok(())
}
