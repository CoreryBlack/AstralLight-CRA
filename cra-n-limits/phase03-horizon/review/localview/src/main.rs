//! Post-study observer. No training code is invoked and no target file is accepted.
//! Use the same graph and request its built-in read-only two-port diagnostics.
use cra_structure::{
    Any,
    discover::{Deploy, Intervention, Query, Read, joint::JointFile},
    hash, put,
};
use serde_json::{Value, json};
use std::{env, fs};
fn study(bytes: &[u8], prompts: &[u8]) -> Any<Vec<Value>> {
    let f: JointFile = bincode::deserialize(bytes)?;
    assert_eq!(bincode::serialize(&f)?, bytes);
    let joint = f.clone().open()?;
    let body = Deploy {
        base: f.weights,
        read: f.read.unwrap(),
        routing_key: f.key,
        family: f.family,
    };
    let features = body.signals();
    let Read::Network(graph, codes) = &body.read;
    assert!(!graph.spec.continuous);
    let mut result = Vec::new();
    for (index, q) in Query::parse(prompts).iter().enumerate() {
        let native = joint.predict(q, Intervention::Original)?;
        let ordinary = body.predict(&features, q, Intervention::Original).0;
        assert_eq!(ordinary, native);
        let mut prior = 0;
        let mut steps = Vec::with_capacity(q.frames.len());
        for (j, &[left, right]) in q.frames.iter().enumerate() {
            let input = [q.context, left, right, prior];
            let (out, ports) = graph.inspect_tick(codes, &features, input);
            assert_eq!(out, native[j]);
            assert_eq!(ports.len(), 2);
            for p in &ports {
                let k = p["target"].as_u64().unwrap() as usize;
                assert_eq!(p["chosen"], json!(out[k]));
                let scores = p["scores"].as_array().unwrap();
                if let Some(chosen) = scores[out[k] as usize].as_f64() {
                    assert!(scores.iter().filter_map(Value::as_f64).all(|s| s <= chosen));
                } else {
                    // An unobserved context can have all prototypes masked.
                    assert!(scores.iter().all(Value::is_null));
                }
            }
            steps.push(json!({"input":input,"response":out,"ports":ports}));
            prior = out[1];
        }
        result.push(json!({"index":index,"steps":steps}));
    }
    Ok(result)
}
fn main() -> Any<()> {
    let a = env::args().skip(1).collect::<Vec<_>>();
    assert_eq!(a.len(), 3, "checkpoint prompts destination");
    let model = fs::read(&a[0])?;
    let prompts = fs::read(&a[1])?;
    let report =
        json!({"model":hash(&model),"prompt":hash(&prompts),"traces":study(&model,&prompts)?});
    put(&a[2], &serde_json::to_vec(&report)?)?;
    Ok(())
}
