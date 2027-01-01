//! Inference accepts one checkpoint and unlabelled streams only. It never
//! links the environment decoder or loads the optimizer or training ledger.
use cra_structure::{
    Any, Cost, batch, batches,
    discover::{Family, Intervention, Query, joint::JointFile},
    hash, put, resident,
};
use serde_json::json;
use std::{fs, path::Path};
fn raw(s: &str) -> Vec<u8> {
    if s == "-" {
        vec![]
    } else {
        fs::read(s).unwrap()
    }
}
fn main() -> Any<()> {
    let a = std::env::args().collect::<Vec<_>>();
    assert_eq!(
        a.len(),
        7,
        "weights graph-input event-input compound-input intervention output"
    );
    let path = Path::new(&a[6]);
    fs::create_dir(path)?;
    let bytes = fs::read(&a[1])?;
    let q = raw(&a[2]);
    let b = raw(&a[3]);
    let x = raw(&a[4]);
    let mut init = Cost::default();
    let mut m: JointFile = bincode::deserialize(&bytes)?;
    assert_eq!(bincode::serialize(&m)?, bytes);
    let mut window = 40;
    let mut probe = Intervention::Original;
    match a[5].as_str() {
        "normal" => (),
        "short" => window = 5,
        "reset" => probe = Intervention::Reset,
        "cut" => {
            assert_eq!(m.family, Family::Prior);
            m.family = Family::Heads;
        }
        "nolink" => probe = Intervention::NoLink,
        _ => panic!("invalid intervention"),
    }
    let weight = hash(&bincode::serialize(&m.weights)?);
    let model = init.measure(|| m.open())?;
    let mut c = [Cost::default(); 3];
    let mut peak = [0; 2];
    let mut result = std::collections::BTreeMap::new();
    if !q.is_empty() {
        let v = c[0].measure(|| -> Any<_> {
            let mut v = vec![];
            for row in Query::parse(&q) {
                v.extend(model.predict(&row, probe)?.as_flattened());
            }
            Ok(v)
        })?;
        put(path.join("graph"), &v)?;
        result.insert("graph", hash(&v));
    }
    if !b.is_empty() {
        let v = c[1].measure(|| -> Any<_> {
            let mut v = vec![];
            for row in batches(&b)? {
                let (p, cache) = model.recall(&row, window)?;
                peak[0] = peak[0].max(cache);
                v.extend(p);
            }
            Ok(v)
        })?;
        put(path.join("events"), &v)?;
        result.insert("events", hash(&v));
    }
    if !x.is_empty() {
        let v = c[2].measure(|| -> Any<_> {
            let mut input = x.as_slice();
            let mut v = vec![];
            while !input.is_empty() {
                let c = input[0];
                let n = input[1] as usize;
                let len = input[2] as usize;
                assert!((1..=32).contains(&n));
                let end = 3 + 2 * n * len;
                let stream = batch(len, &input[3..end])?;
                let answer = model.compose(c, &stream, window, probe)?;
                peak[1] = peak[1].max(answer.cache);
                v.extend(answer.inputs);
                if let Some(y) = answer.outputs {
                    v.extend(y.as_flattened())
                } else {
                    v.resize(v.len() + 2 * n, 255);
                }
                input = &input[end..];
            }
            Ok(v)
        })?;
        put(path.join("compound"), &v)?;
        result.insert("compound", hash(&v));
    }
    put(
        path.join("run.json"),
        &serde_json::to_vec(&json!({
            "cost":c,"rss":resident(),"cache":peak,"features":model.feature_bytes(),"load":init,
            "checkpoint":hash(&bytes),"weights":weight,"probe":a[5],"window":window,
            "inputs":[hash(&q),hash(&b),hash(&x)],"output":result
        }))?,
    )?;
    Ok(())
}
