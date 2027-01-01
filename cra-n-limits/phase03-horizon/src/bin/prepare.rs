mod env;
use cra_general::rng::{SplitMix64 as Rng, fnv1a64};
use cra_structure::{Any, put};
use env::*;
use std::{collections::BTreeSet, path::Path};
fn final_feedback(k: &Key, w: &str, c: u8, x: &[Pair]) -> Option<Vec<u8>> {
    let ys = if math(w) || w == "product" {
        // Complete integer answer. No continuation state is written to feedback.
        let (a, b) = (integer(x, 0), integer(x, 1));
        let mut v = if w == "product" {
            a * b
        } else if c == 0 {
            a + b
        } else {
            a.checked_sub(b)?
        };
        let mut values = vec![];
        for _ in x {
            values.push((v % 10) as u8);
            v /= 10;
        }
        if v != 0 {
            return None;
        }
        values
    } else {
        k.truth(w, c, x).iter().map(|q| q[1]).collect()
    };
    Some(ys.into_iter().map(|z| k.glyph[z as usize]).collect())
}
fn train(k: &Key, w: &str, d: &Path) -> Any<()> {
    let mut r = Rng::new(k.seed ^ fnv1a64(w) ^ 0x79934);
    let legal = k.allowed(w);
    let early: Vec<_> = legal
        .iter()
        .filter(|p| !k.delayed.contains(*p))
        .copied()
        .collect();
    let mut late: Vec<_> = k.delayed.iter().copied().collect();
    for i in (1..late.len()).rev() {
        late.swap(i, r.next_u64() as usize % (i + 1));
    }
    let mut received = BTreeSet::new();
    let mut ins = vec![];
    let mut out = vec![];
    for i in 0..1024 {
        let c = (i % modes(w) as usize) as u8;
        let (x, y) = loop {
            let pool = if i >= 776 { &legal } else { &early };
            let mut x = if w == "product" {
                vec![draw(&mut r, pool), [0, 0], [0, 0], [0, 0]]
            } else {
                (0..4).map(|_| draw(&mut r, pool)).collect()
            };
            if (512..768).contains(&i) {
                let j = if w == "product" {
                    0
                } else {
                    (r.next_u64() % 4) as usize
                };
                x[j] = draw(&mut r, if i < 640 { &late[..6] } else { &late[6..] });
            }
            if let Some(y) = final_feedback(k, w, c, &x) {
                break (x, y);
            }
        };
        assert!(x.iter().all(|p| !k.held.contains(p)));
        received.extend(x.iter().copied());
        ins.extend(input(k, c, &x));
        out.extend(y);
    }
    // Not every legal pair is guaranteed to occur, never synthesize missing ones.
    assert!(received.iter().all(|p| legal.contains(p)));
    put(d.join("pool"), &ins)?;
    put(d.join("feedback"), &out)
}
struct Bank<'a> {
    w: &'a str,
    k: &'a Key,
    ids: BTreeSet<Vec<u8>>,
    asks: Vec<u8>,
    answers: Vec<u8>,
}
impl Bank<'_> {
    fn record(&mut self, kind: u8, c: u8, x: Vec<Pair>) -> bool {
        let Some(y) = final_feedback(self.k, self.w, c, &x) else {
            return false;
        };
        let p = input(self.k, c, &x);
        if !self.ids.insert(p.clone()) {
            return false;
        }
        let truth = self.k.truth(self.w, c, &x);
        self.asks.extend(p);
        self.answers.extend([kind, c, x.len() as u8]);
        for ((pair, [s, d, t]), b) in x.iter().zip(truth).zip(y) {
            assert_eq!(self.k.glyph[d as usize], b);
            self.answers.extend(*pair);
            self.answers.extend([s, d, t]);
        }
        true
    }
}
fn tests(k: &Key, w: &str, d: &Path) -> Any<()> {
    let mut r = Rng::new(k.seed ^ fnv1a64(w) ^ 0xb6f45);
    let mut b = Bank {
        w,
        k,
        ids: BTreeSet::new(),
        asks: vec![],
        answers: vec![],
    };
    let legal = k.allowed(w);
    let held: Vec<Pair> = k.held.iter().copied().collect();
    if math(w) || w == "machine" {
        for c in 0..2 {
            for s in 0..2 {
                let pre: Vec<_> = legal
                    .iter()
                    .copied()
                    .filter(|&p| k.target(w, c, p, 0)[1] == s)
                    .collect();
                for p in k.all(w) {
                    let kind = if k.held.contains(&p) { 0 } else { 1 };
                    let t = k.target(w, c, p, s)[1];
                    let end: Vec<_> = legal
                        .iter()
                        .copied()
                        .filter(|&p| !math(w) || k.target(w, c, p, t)[1] == 0)
                        .collect();
                    assert!(b.record(kind, c, vec![draw(&mut r, &pre), p, draw(&mut r, &end)]));
                }
            }
            for n in [8, 16, 32] {
                if math(w) {
                    let first: Vec<_> = held
                        .iter()
                        .copied()
                        .filter(|&p| k.target(w, c, p, 0)[1] == 1)
                        .collect();
                    let mid: Vec<_> = held
                        .iter()
                        .copied()
                        .filter(|&p| k.target(w, c, p, 1)[1] == 1 && k.target(w, c, p, 0)[1] == 0)
                        .collect();
                    let last: Vec<_> = held
                        .iter()
                        .copied()
                        .filter(|&p| k.target(w, c, p, 1)[1] == 0)
                        .collect();
                    for _ in 0..24 {
                        assert!((0..10000).any(|_| {
                            let mut x = vec![draw(&mut r, &first)];
                            for _ in 0..n - 2 {
                                x.push(draw(&mut r, &mid))
                            }
                            x.push(draw(&mut r, &last));
                            b.record(2, c, x)
                        }));
                    }
                }
                for kind in [3, 4] {
                    let seq = if kind == 3 { k.all(w) } else { legal.clone() };
                    for _ in 0..16 {
                        assert!((0..10000).any(|_| {
                            let x: Vec<_> = (0..n).map(|_| draw(&mut r, &seq)).collect();
                            let fresh = x.iter().any(|p| k.held.contains(p));
                            fresh == (kind == 3) && b.record(kind, c, x)
                        }));
                    }
                }
            }
        }
    } else {
        for p in k.all(w) {
            let x = if w == "product" {
                vec![p, [0, 0], [0, 0], [0, 0]]
            } else {
                vec![p]
            };
            assert!(b.record(if k.held.contains(&p) { 0 } else { 1 }, 0, x));
        }
    }
    put(d.join("challenge"), &b.asks)?;
    put(d.join("oracle"), &b.answers)
}
fn main() -> Any<()> {
    let a: Vec<_> = std::env::args().collect();
    let seed = a[1].parse()?;
    let base = Path::new(&a[2]);
    std::fs::create_dir(base)?;
    for w in ["first", "machine"] {
        let k = Key::new(seed, w);
        let d = base.join(w);
        std::fs::create_dir(&d)?;
        put(d.join("private.json"), &serde_json::to_vec(&k)?)?;
        train(&k, w, &d)?;
        tests(&k, w, &d)?
    }
    Ok(())
}
