//! Independent observer for the class masks at both readout ports. Exam-free.
use cra_structure::{
    discover::joint::JointFile,
    transformer::{prior, shared},
};
use std::io::{self, Read, Write};
fn main() {
    let mut data = vec![];
    io::stdin().read_to_end(&mut data).unwrap();
    let mut cur = data.as_slice();
    let mut out = io::BufWriter::new(io::stdout().lock());
    while !cur.is_empty() {
        let n = u32::from_le_bytes(cur[..4].try_into().unwrap()) as usize;
        let ck = &cur[4..4 + n];
        cur = &cur[4 + n..];
        assert!(!ck.starts_with(b"TFD1"));
        let read = if let Some(v) = ck.strip_prefix(b"TFR1") {
            bincode::deserialize::<shared::File>(v).unwrap().read
        } else if let Some(v) = ck.strip_prefix(b"TFP1") {
            bincode::deserialize::<prior::File>(v).unwrap().read
        } else {
            bincode::deserialize::<JointFile>(ck).unwrap().read
        }
        .unwrap();
        assert!(!read.graph().unwrap().spec.continuous);
        let j = serde_json::to_value(&read).unwrap();
        let g = &j["Network"];
        let nodes = g[0]["nodes"].as_array().unwrap();
        let mask = g[1]["seen"].as_array().unwrap();
        assert_eq!(nodes.len(), 2);
        assert_eq!(mask.len(), 40);
        let mut result = [0u16; 4];
        let mut port = [false; 2];
        for (i, node) in nodes.iter().enumerate() {
            let target = node["target"].as_u64().unwrap() as usize;
            assert!(!std::mem::replace(&mut port[target], true));
            for c in 0..2 {
                for k in 0..10 {
                    if mask[(2 * i + c) * 10 + k].as_bool().unwrap() {
                        result[c * 2 + target] |= 1u16 << k;
                    }
                }
            }
        }
        for u in result {
            out.write_all(&u.to_le_bytes()).unwrap();
        }
    }
    out.flush().unwrap();
}
