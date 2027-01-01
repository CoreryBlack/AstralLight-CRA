//! Offline identifiability audit. Receives an immutable checkpoint and the
//! answers already emitted by assess on all anonymous one- and two-tick inputs.
//! No target mapping, training, exam labels, or edits.
use cra_structure::{
    discover::joint::JointFile,
    transformer::{prior, shared},
};
use std::io::{self, Read, Write};
type Table = [[[[u8; 2]; 100]; 10]; 2];
const MISSING: [u8; 2] = [255; 2];

fn enter(table: &mut Table, c: usize, prior: usize, key: usize, y: &[u8]) {
    assert!(y.len() == 2 && y[0] < 10 && y[1] < 10);
    let now = &mut table[c][prior][key];
    if *now == MISSING {
        now.copy_from_slice(y)
    } else {
        assert_eq!(now, y, "non-stationary input")
    }
}

fn observations(short: &[u8], long: &[u8]) -> Table {
    let mut table = [[[MISSING; 100]; 10]; 2];
    assert_eq!((short.len(), long.len()), (400, 80000));
    for c in 0..2 {
        for k in 0..100 {
            let base = 2 * (c * 100 + k);
            enter(&mut table, c, 0, k, &short[base..base + 2]);
        }
        // The two inputs advance in lexicographic order in the independent
        // Rust generator. Inside each word the lower symbol appears first.
        for a in 0..100 {
            for b in 0..100 {
                let first = 10 * (a % 10) + b % 10;
                let second = 10 * (a / 10) + b / 10;
                let base = 4 * (c * 10000 + 100 * a + b);
                let y = &long[base..base + 4];
                enter(&mut table, c, 0, first, &y[..2]);
                enter(&mut table, c, y[1] as usize, second, &y[2..]);
            }
        }
        for prior in 1..10 {
            let direct = table[c][0].iter().any(|v| v[1] as usize == prior);
            for pair in table[c][prior] {
                assert_eq!(pair != MISSING, direct)
            }
        }
    }
    table
}

fn main() {
    let mut all = Vec::new();
    io::stdin().read_to_end(&mut all).unwrap();
    let (ck, pred) = all.split_at(all.len() - 80400);
    assert!(!ck.starts_with(b"TFD1"));
    let read = if let Some(v) = ck.strip_prefix(b"TFR1") {
        bincode::deserialize::<shared::File>(v).unwrap().read
    } else if let Some(v) = ck.strip_prefix(b"TFP1") {
        bincode::deserialize::<prior::File>(v).unwrap().read
    } else {
        bincode::deserialize::<JointFile>(ck).unwrap().read
    }
    .expect("must have an active discrete graph");
    let graph = read.graph().unwrap();
    assert!(!graph.spec.continuous);
    let obs = observations(&pred[..400], &pred[400..]);
    let mut out = io::stdout().lock();
    out.write_all(&graph.mixed().map(u8::from)).unwrap();
    for ctx in obs {
        for port in ctx {
            for y in port {
                out.write_all(&y).unwrap();
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn unreachable() {
        let t = observations(&[0; 400], &[0; 80000]);
        assert_eq!(t[1][1][57], MISSING);
    }
    #[test]
    fn second() {
        let t = observations(&[1; 400], &[1; 80000]);
        assert_eq!(t[0][1][93], [1, 1]);
    }
    #[test]
    #[should_panic]
    fn bad_prefix() {
        observations(&[0; 400], &[1; 80000]);
    }
    #[test]
    #[should_panic]
    fn nonstationary() {
        let mut p = vec![1; 80000];
        p[6] = 2;
        observations(&[1; 400], &p);
    }
    #[test]
    fn wider_vocabulary() {
        let t = observations(&[9; 400], &[9; 80000]);
        assert_eq!(t[0][9][63], [9, 9]);
        assert_eq!(t[1][1][36], MISSING);
    }
    #[test]
    fn pending_prefix() {
        let mut p = [1; 80000];
        for y in p.chunks_exact_mut(4) {
            y[3] = 2;
        }
        let t = observations(&[1; 400], &p);
        assert_eq!(t[0][1][63], [1, 2]);
        assert_eq!(t[0][2][63], MISSING);
    }
}
