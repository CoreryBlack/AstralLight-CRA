//! A content-only, online reference codec. No parent ID, operation name,
//! action, timestamp, fee, or verdict is an input. Predict a read by either
//! literal coding or the shortest indexed description under past co-occurrences.
use super::{ID, Map, SplitMix64, shuffle};
use serde::{Deserialize, Serialize};
pub const FIELDS: usize = 3;
pub type Words = [Map; FIELDS];
pub struct Bus {
    permutation: [usize; FIELDS],
    send: [[Map; 8]; FIELDS],
    receive: [[Map; 8]; 2],
}
fn encode(sub: &[Map; 8], x: Map) -> Map {
    std::array::from_fn(|i| sub[i][x[i] as usize])
}
impl Bus {
    pub fn new(key: u64) -> Self {
        let mut r = SplitMix64::new(key);
        let mut permutation = [0, 1, 2];
        shuffle(&mut permutation, &mut r);
        let mut table = || {
            std::array::from_fn(|_| {
                let mut a = ID;
                shuffle(&mut a, &mut r);
                a
            })
        };
        Self {
            permutation,
            send: std::array::from_fn(|_| table()),
            receive: [table(), table()],
        }
    }
    pub fn put(&self, x: Words) -> Words {
        std::array::from_fn(|f| encode(&self.send[f], x[self.permutation[f]]))
    }
    pub fn read(&self, x: Map, external: bool) -> Map {
        encode(&self.receive[usize::from(external)], x)
    }
}
#[derive(Clone, Copy, Debug, Serialize, Deserialize, PartialEq, Eq)]
pub struct Reference {
    pub index: usize,
    pub field: usize,
}

#[derive(Default)]
struct Frequencies {
    joint: [[[[u32; 8]; 8]; 8]; FIELDS],
    total: [[[u32; 8]; 8]; FIELDS],
}
impl Frequencies {
    fn observe(&mut self, bag: &[Words], read: Map) {
        for x in bag {
            for f in 0..FIELDS {
                for (i, &b) in read.iter().enumerate() {
                    let a = x[f][i] as usize;
                    self.joint[f][i][a][b as usize] += 1;
                    self.total[f][i][a] += 1;
                }
            }
        }
    }
    fn lookup(&self, bag: &[Words], read: Map) -> Option<Reference> {
        // Uniform literal model on eight opaque symbols at each coordinate.
        // A coded reference must also transmit its index and anonymous field.
        let mut best = 8_f64.powi(-8);
        let mut result = None;
        for (index, x) in bag.iter().enumerate() {
            for field in 0..FIELDS {
                let mut q = 1. / (bag.len() * FIELDS) as f64;
                for (i, &v) in read.iter().enumerate() {
                    let a = x[field][i] as usize;
                    let n = self.joint[field][i][a][v as usize];
                    let total = self.total[field][i][a];
                    q *= (1. + n as f64) / (8. + total as f64);
                }
                if q > best {
                    best = q;
                    result = Some(Reference { index, field });
                }
            }
        }
        result
    }
}
#[derive(Default)]
pub struct Codec {
    internal: Frequencies,
    external: Frequencies,
}
#[derive(Clone)]
pub struct Trace {
    words: Vec<Words>,
    pub links: Vec<Option<Reference>>,
}
impl Codec {
    pub fn trace(&mut self, events: &[(Map, Words)]) -> Trace {
        let mut trace = Trace {
            words: vec![],
            links: vec![],
        };
        for &(input, output) in events {
            trace.links.push(self.internal.lookup(&trace.words, input));
            self.internal.observe(&trace.words, input);
            trace.words.push(output);
        }
        trace
    }
    pub fn settle(&mut self, old: &Trace, read: Map) -> Option<Reference> {
        let hit = self.external.lookup(&old.words, read);
        self.external.observe(&old.words, read);
        hit
    }
}
impl Trace {
    pub fn references(&self, mut x: Option<Reference>) -> Vec<usize> {
        let mut ids = vec![];
        while let Some(r) = x {
            ids.push(r.index);
            x = self.links[r.index];
            assert!(x.is_none_or(|next| next.index < r.index));
        }
        ids
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn no_self_reference_or_learning_from_an_unreceived_ticket() {
        let mut codec = Codec::default();
        let trace = codec.trace(&[([4; 8], [[1; 8], [2; 8], [3; 8]])]);
        assert_eq!(trace.links, [None]);
        // At first delivery there has been no evidence about this channel.
        assert_eq!(codec.settle(&trace, [4; 8]), None);
        assert_eq!(codec.settle(&trace, [4; 8]).unwrap().index, 0);
        assert_eq!(
            codec.trace(&[([4; 8], [[1; 8], [2; 8], [3; 8]])]).links,
            [None]
        );
    }

    #[test]
    fn discovers_a_permuted_field_from_unlabelled_bags() {
        for seed in [11, 23, 37] {
            let mut rng = SplitMix64::new(seed);
            let bus = Bus::new(seed);
            let mut c = Codec::default();
            let field = bus.permutation.iter().position(|&x| x == 1).unwrap();
            let mut correct = 0;
            for i in 0..192 {
                let raw: [Words; 3] = std::array::from_fn(|_| {
                    std::array::from_fn(|_| {
                        let mut v = ID;
                        shuffle(&mut v, &mut rng);
                        v
                    })
                });
                let bag = Trace {
                    words: raw.map(|x| bus.put(x)).to_vec(),
                    links: vec![None; 3],
                };
                let index = (rng.next_u64() % 3) as usize;
                let hit = c.settle(&bag, bus.read(raw[index][1], true));
                if i >= 160 && hit == Some(Reference { index, field }) {
                    correct += 1
                }
            }
            assert_eq!(correct, 32);
        }
    }

    #[test]
    fn expansion_skips_a_coactive_sibling() {
        let r = |index| Some(Reference { index, field: 1 });
        let trace = Trace {
            words: vec![[ID; 3]; 4],
            links: vec![None, r(0), r(0), r(1)],
        };
        assert_eq!(trace.references(r(3)), [3, 1, 0]);
        assert!(trace.references(None).is_empty());
    }
}
