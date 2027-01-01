//! Inference receives no labels, task decoder, optimizer or search state.
use cra_structure::{
    Any, Cost, batch, batches,
    discover::{Family, Intervention, Query, horizon::Predictor, joint::JointFile},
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
fn plain(x: &mut Option<cra_structure::discover::Read>) {
    if let Some(g) = x.as_mut().and_then(|v| v.graph_mut()) {
        g.residual = cra_structure::discover::network::Residual::Off;
    }
}
fn main() -> Any<()> {
    let a = std::env::args().collect::<Vec<_>>();
    assert_eq!(
        a.len(),
        9,
        "model math memory combined action out extended-math extended-memory"
    );
    let path = Path::new(&a[6]);
    fs::create_dir(path)?;
    let bytes = fs::read(&a[1])?;
    let mut init = Cost::default();
    let mut probe = Intervention::Original;
    let mut window = 64;
    match a[5].as_str() {
        "normal" | "cut" | "plain" => (),
        "short" => window = 5,
        "reset" => probe = Intervention::Reset,
        "nolink" => probe = Intervention::NoLink,
        "hidden" => probe = Intervention::NoInternal,
        _ => panic!("unknown intervention"),
    }
    let (model, weight): (Box<dyn Predictor>, String) = if bytes.starts_with(b"TFD1") {
        use cra_structure::{
            discover::horizon::Learner,
            transformer::direct::{File, Transformer},
        };
        let mut f: File = bincode::deserialize(&bytes[4..])?;
        assert_eq!(&bincode::serialize(&f)?, &bytes[4..]);
        if a[5] == "plain" {
            plain(&mut f.read)
        }
        let weight = hash(&bincode::serialize(&f.w)?);
        (Box::new(init.measure(|| Transformer::open(f))?), weight)
    } else if bytes.starts_with(b"TFR1") {
        use cra_structure::{
            discover::horizon::Learner,
            transformer::shared::{File, Transformer},
        };
        let mut f: File = bincode::deserialize(&bytes[4..])?;
        assert_eq!(&bincode::serialize(&f)?, &bytes[4..]);
        if a[5] == "plain" {
            plain(&mut f.read)
        }
        let weight = hash(&bincode::serialize(&f.w)?);
        (Box::new(init.measure(|| Transformer::open(f))?), weight)
    } else if bytes.starts_with(b"TFP1") {
        use cra_structure::{
            discover::horizon::Learner,
            transformer::prior::{File, Transformer},
        };
        let mut f: File = bincode::deserialize(&bytes[4..])?;
        assert_eq!(&bincode::serialize(&f)?, &bytes[4..]);
        if a[5] == "plain" {
            plain(&mut f.read)
        }
        let weight = hash(&bincode::serialize(&f.w)?);
        (Box::new(init.measure(|| Transformer::open(f))?), weight)
    } else {
        let mut m: JointFile = bincode::deserialize(&bytes)?;
        assert_eq!(bincode::serialize(&m)?, bytes);
        if a[5] == "plain" {
            plain(&mut m.read)
        }
        if a[5] == "cut" {
            assert_eq!(m.family, Family::Prior);
            m.family = Family::Heads;
        }
        let weight = hash(&bincode::serialize(&m.weights)?);
        (Box::new(init.measure(|| m.open())?), weight)
    };
    let mut c = [Cost::default(); 5];
    let mut peak = [0; 5];
    let mut result = std::collections::BTreeMap::new();
    let mut inputs = vec![];
    for (i, (key, slot)) in [
        ("graph", 2),
        ("events", 3),
        ("compound", 4),
        ("far", 7),
        ("distant", 8),
    ]
    .into_iter()
    .enumerate()
    {
        let x = raw(&a[slot]);
        inputs.push(hash(&x));
        if x.is_empty() {
            continue;
        }
        let v = c[i].measure(|| -> Any<_> {
            let mut v = Vec::new();
            match key {
                "graph" | "far" => {
                    for row in Query::parse(&x) {
                        v.extend(model.solve(&row, probe)?.as_flattened());
                    }
                }
                "events" | "distant" => {
                    for row in batches(&x)? {
                        let (p, cache) = model.respond(&row, window)?;
                        peak[i] = peak[i].max(cache);
                        v.extend(p);
                    }
                }
                _ => {
                    let mut input = x.as_slice();
                    while !input.is_empty() {
                        let context = input[0];
                        let n = input[1] as usize;
                        let len = input[2] as usize;
                        assert!((1..=32).contains(&n));
                        let end = 3 + 2 * n * len;
                        let mut ids = vec![];
                        for seq in input[3..end].chunks(len * 16) {
                            let (out, cache) = model.respond(&batch(len, seq)?, window)?;
                            peak[i] = peak[i].max(cache);
                            ids.extend(out);
                        }
                        assert_eq!(ids.len(), 2 * n);
                        v.extend_from_slice(&ids);
                        if ids.iter().all(|&w| w < 10) {
                            let row = Query {
                                context,
                                frames: ids.as_chunks::<2>().0.to_vec(),
                            };
                            v.extend(model.solve(&row, probe)?.as_flattened());
                        } else {
                            v.resize(v.len() + 2 * n, 255);
                        }
                        input = &input[end..];
                    }
                }
            };
            Ok(v)
        })?;
        put(path.join(key), &v)?;
        result.insert(key, hash(&v));
    }
    put(
        path.join("run.json"),
        &serde_json::to_vec(&json!({
            "cost":c,"rss":resident(),"cache":peak,"features":model.feature_bytes(),"load":init,
            "checkpoint":hash(&bytes),"weights":weight,"probe":a[5],"window":window,
            "inputs":inputs,"output":result
        }))?,
    )?;
    Ok(())
}
