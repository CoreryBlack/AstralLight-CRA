//! Read frozen network images after all updates have finished. No training
//! function is called. Store every input/output and two raw readouts per tick.
use cra_structure::{
    Any,
    discover::{Deploy, Intervention, Query, Read, joint::JointFile},
    hash, put,
};
use serde_json::json;
use std::{
    fs,
    io::{BufWriter, Write},
    path::Path,
};
fn main() -> Any<()> {
    let args: Vec<_> = std::env::args().collect();
    assert_eq!(args.len(), 5, "sequence probes tick_count output");
    let bytes = fs::read(&args[1])?;
    let qs = fs::read(&args[2])?;
    let views = Query::parse(&qs);
    assert_eq!(views.len(), 400);
    let mut data = bytes.as_slice();
    let mut states = 0usize;
    let path = Path::new(&args[4]);
    fs::create_dir(path)?;
    let mut results = BufWriter::new(fs::File::create_new(path.join("stream.bin"))?);
    let mut record = BufWriter::new(fs::File::create_new(path.join("ports.jsonl"))?);
    let mut snapshots = Vec::new();
    while !data.is_empty() {
        let n = u32::from_le_bytes(data[..4].try_into()?) as usize;
        let image = &data[4..4 + n];
        data = &data[4 + n..];
        let f: JointFile = bincode::deserialize(image)?;
        let net = f.clone().open()?;
        let body = Deploy {
            base: f.weights,
            read: f.read.unwrap(),
            routing_key: f.key,
            family: f.family,
        };
        let Read::Network(graph, codes) = &body.read;
        let features = body.signals();
        let mut stream = Vec::with_capacity(2000);
        for (idx, q) in views.iter().enumerate() {
            let y = net.predict(q, Intervention::Original)?;
            stream.extend_from_slice(y.as_flattened());
            if matches!(idx, 36 | 63) {
                let [a, b] = q.frames[0];
                let input = [q.context, a, b, 0];
                let (resp, mut ports) = graph.inspect_tick(codes, &features, input);
                assert_eq!(resp, y[0]);
                assert_eq!(ports.len(), 2);
                // The graph can emit the state port first. Identify it from
                // the port tag on each observation, never from its position.
                ports.sort_by_key(|p| p["target"].as_u64().unwrap());
                for (k, p) in ports.iter().enumerate() {
                    assert_eq!(p["chosen"], json!(resp[k]));
                }
                writeln!(
                    record,
                    "{}",
                    json!({"tick":states,"id":idx,"input":input,"response":resp,"scores":[&ports[0]["scores"],&ports[1]["scores"]]})
                )?;
                assert_eq!(ports[0]["target"], 0);
                assert_eq!(ports[1]["target"], 1);
            }
        }
        assert_eq!(stream.len(), 2000);
        results.write_all(&stream)?;
        snapshots.push([hash(image), hash(&stream)]);
        states += 1;
    }
    results.flush()?;
    record.flush()?;
    assert_eq!(states, args[3].parse::<usize>()? + 1);
    put(
        path.join("audit.json"),
        &serde_json::to_vec(&json!({
            "table":snapshots,"probes":hash(&qs),"dense":hash(&bytes)
        }))?,
    )?;
    Ok(())
}
