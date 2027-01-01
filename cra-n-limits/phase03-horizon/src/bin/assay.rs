//! Separate post-training intervention, never linked into the adaptive driver.
//! Starting at both sealed late states of a fork, hold topology fixed, run
//! exactly the remaining factual updates on the same prefixes and streams.
//! Accept no test inputs or scores. The two tails are matched in optimizer
//! steps (their instruction counts can differ and are reported separately).
use cra_structure::{
    Any, Cost, ROWS, batches,
    discover::{
        Episode, Evidence, Intervention, Query,
        evolution::{self, State},
    },
    hash, put, resident,
};
use serde_json::{Value, json};
use std::{fs, path::Path};
const LR: f64 = 0.003;
const N: usize = 8;
const LOCK: usize = 5;
fn pack<T: serde::Serialize>(x: &T) -> Vec<u8> {
    bincode::serialize(x).unwrap()
}
fn main() -> Any<()> {
    let args: Vec<_> = std::env::args().collect();
    assert_eq!(
        args.len(),
        7,
        "output learning-dir training-graph training-stream round branch"
    );
    let dst = Path::new(&args[1]);
    fs::create_dir(dst)?;
    let train = Path::new(&args[2]);
    let at: usize = args[5].parse()?;
    let arm: usize = args[6].parse()?;
    assert!(at < N && arm < 2);
    let info: Value = serde_json::from_slice(&fs::read(train.join("fit.json"))?)?;
    assert_eq!(info["budget"], "K");
    assert_eq!(info["method"], "Adaptive");
    assert_eq!(info["arena"], "Free");
    let count: [[usize; 2]; N] = serde_json::from_value(info["steps"].clone())?;
    let read = |i: usize, f: &str| fs::read(Path::new(&args[i]).join(f)).unwrap();
    let raw = [
        read(3, "pool"),
        read(3, "feedback"),
        read(4, "x"),
        read(4, "y"),
    ];
    for (i, f) in raw.iter().enumerate() {
        assert_eq!(hash(f), info["data"][i]);
    }
    let prefix = train.join(format!("e{at:02}"));
    let saved = fs::read(prefix.join(format!("late{arm}.bin")))?;
    let keys: [String; 2] = serde_json::from_slice(&fs::read(prefix.join("late.sha"))?)?;
    assert_eq!(hash(&saved), keys[arm]);
    let mut met = Cost::default();
    let mut a = Vec::new();
    let mut trace = Vec::new();
    let qs = Query::parse(&raw[0]);
    let all = qs
        .into_iter()
        .zip(raw[1].chunks_exact(4))
        .map(|(query, y)| Episode {
            query,
            observed: y.to_vec(),
        })
        .collect::<Vec<_>>();
    assert_eq!(all.len(), 1024);
    let batch = batches(&raw[2])?;
    let labels = raw[3].iter().map(|&e| e as i64).collect::<Vec<_>>();
    let mut past: usize = count[..at].iter().map(|x| x[1]).sum();
    let mut m = met.measure(|| bincode::deserialize::<State>(&saved).unwrap().load())?;
    assert_eq!(pack(&State::save(&m)), saved);
    let mut anchor: Vec<f64> = if at >= LOCK {
        bincode::deserialize(&fs::read(train.join("anchor.bin"))?)?
    } else {
        Vec::new()
    };
    // Verify that this is the exact branch that generated the sealed forecasts.
    let observed = 384 + at * 80 + 16;
    let (fit, s) = m.calibrate(&Evidence::from(&all[..observed]));
    let pred: Vec<Vec<u8>> = all[observed..]
        .iter()
        .map(|x| {
            fit.predict(&s, &x.query, Intervention::Original)
                .0
                .into_iter()
                .map(|p| p[0])
                .collect()
        })
        .collect();
    let window: Value = serde_json::from_slice(&fs::read(prefix.join("forecast.json"))?)?;
    let suffix: Value = serde_json::from_slice(&fs::read(prefix.join("escrow.json"))?)?;
    assert_eq!(json!(&pred[..64]), window[arm]["predictions"]);
    assert_eq!(json!(&pred[64..]), suffix[arm]);
    put(dst.join("before.ckpt"), &pack(&m.picture(Some(fit.read))))?;
    let mut loss = Vec::new();
    for r in at..N {
        let i = 384 + 80 * r;
        let mut graph = |end: usize, steps: usize| -> Any<()> {
            let seq = met.measure(|| {
                let table = Evidence::from(&all[..end]);
                evolution::advance(&mut m, &table, steps, r >= LOCK, LR)
            })?;
            for item in seq {
                loss.extend(item.to_le_bytes());
            }
            Ok(())
        };
        if r > at {
            graph(i, 8)?;
            graph(i + 16, 80)?;
        }
        graph(i + 80, count[r][0])?;
        if r + 1 == LOCK {
            anchor = met.measure(|| m.base.signals());
        }
        for t in past..past + count[r][1] {
            let j = t % batch.len();
            let lr = LR * (1.0 - 0.97 * ((t as f64 / 960. - 0.4) / 0.6).clamp(0., 1.));
            let values = met.measure(|| {
                m.preserve_and_learn(
                    &anchor,
                    &batch[j],
                    &labels[ROWS * j..ROWS * (j + 1)],
                    1.,
                    lr,
                )
            })?;
            for item in values {
                assert!(item.is_finite());
                loss.extend(item.to_le_bytes());
            }
        }
        past += count[r][1];
        a.push(hash(&pack(&State::save(&m))));
        trace.push([
            r as u64,
            m.age as u64,
            past as u64,
            m.base.clock(),
            met.inst,
        ]);
    }
    assert_eq!(past as u64, info["stream_steps"]);
    assert_eq!(m.age as u64, info["age"]);
    let final_net = met.measure(|| m.picture(Some(m.calibrate(&Evidence::from(&all)).0.read)));
    let out = pack(&final_net);
    let state = pack(&State::save(&m));
    put(dst.join("final.ckpt"), &out)?;
    put(dst.join("final.state"), &state)?;
    put(dst.join("loss"), &loss)?;
    let meta = json!({"round":at,"arm":arm,"source":keys[arm],"weights":hash(&out),"optimizer":hash(&state),
         "sequence":a,"cost":met,"trace":trace,"loss":hash(&loss),"rss":resident()});
    put(dst.join("assay.json"), &serde_json::to_vec(&meta)?)?;
    Ok(())
}
