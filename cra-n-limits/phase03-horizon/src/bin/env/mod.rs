//! Independent experimental environment. Do not import this from the learner.
use cra_general::rng::SplitMix64 as Rng;
use serde::Serialize;
use std::collections::BTreeSet;
pub type Pair = [u8; 2];
pub fn draw<T: Copy>(r: &mut Rng, pool: &[T]) -> T {
    pool[r.next_u64() as usize % pool.len()]
}
fn shuffle<T>(r: &mut Rng, p: &mut [T]) {
    for i in (1..p.len()).rev() {
        p.swap(i, r.next_u64() as usize % (i + 1));
    }
}
fn permutation<const N: usize>(r: &mut Rng) -> [u8; N] {
    let mut p = std::array::from_fn(|i| i as u8);
    shuffle(r, &mut p);
    p
}
#[derive(Serialize)]
pub struct Key {
    pub seed: u64,
    pub left: [u8; 10],
    pub right: [u8; 10],
    pub glyph: [u8; 10],
    pub cue: [u8; 2],
    pub held: BTreeSet<Pair>,
    pub delayed: BTreeSet<Pair>,
    pub u: [u8; 10],
    pub v: [u8; 10],
    pub map: Vec<u8>,
}
fn both(set: &mut BTreeSet<Pair>, a: u8, b: u8) {
    set.insert([a, b]);
    set.insert([b, a]);
}
impl Key {
    pub fn new(seed: u64, world: &str) -> Self {
        let mut hold = Rng::new(seed ^ 51931);
        let mut held = BTreeSet::new();
        for [a, b] in [[2, 2], [7, 7], [1, 8], [3, 6], [2, 5], [6, 8]] {
            both(&mut held, a, b);
        }
        let mut pot: Vec<_> = (0..10)
            .flat_map(|a| (a + 1..10).map(move |b| [a, b]))
            .filter(|p| !held.contains(p))
            .collect();
        assert_eq!(pot.len(), 41);
        shuffle(&mut hold, &mut pot);
        for &[a, b] in &pot {
            if held.len() == 22 {
                break;
            }
            if [a, b]
                .iter()
                .all(|j| held.iter().filter(|q| q[0] == *j).count() < 5)
            {
                both(&mut held, a, b);
            }
        }
        assert_eq!(held.len(), 22);
        let mut code = Rng::new(seed ^ 0xd672a2);
        let left = permutation(&mut code);
        let right = permutation(&mut code);
        let tag = match world {
            "same" | "machine" => "first",
            w => w,
        };
        let mut out = Rng::new(seed ^ cra_general::rng::fnv1a64(tag));
        let glyph = permutation(&mut out);
        let cue = permutation(&mut out);
        let mut privs = Rng::new(seed ^ cra_general::rng::fnv1a64(world) ^ 3290);
        let u = permutation(&mut privs);
        let v = permutation(&mut privs);
        let map = (0..100).map(|_| (privs.next_u64() % 10) as u8).collect();
        // A fresh delayed training pool. 00 is available in every first pool.
        let mut delayed = BTreeSet::new();
        let n = if world == "pixels" { 8 } else { 10 };
        let mut pool: Vec<_> = (0..n)
            .flat_map(|a| (0..n).map(move |b| [a, b]))
            .filter(|p| *p != [0, 0] && !held.contains(p))
            .collect();
        shuffle(&mut privs, &mut pool);
        for &p in pool.iter().take(12) {
            delayed.insert(p);
        }
        Self {
            seed,
            left,
            right,
            glyph,
            cue,
            held,
            delayed,
            u,
            v,
            map,
        }
    }
    pub fn encode(&self, p: Pair) -> Pair {
        [self.left[p[0] as usize], self.right[p[1] as usize]]
    }
    pub fn all(&self, w: &str) -> Vec<Pair> {
        let n = if w == "pixels" { 8 } else { 10 };
        (0..n).flat_map(|a| (0..n).map(move |b| [a, b])).collect()
    }
    pub fn allowed(&self, w: &str) -> Vec<Pair> {
        self.all(w)
            .into_iter()
            .filter(|p| !self.held.contains(p))
            .collect()
    }
    pub fn target(&self, w: &str, c: u8, [a, b]: Pair, s: u8) -> [u8; 2] {
        let (u, v) = (self.u[a as usize], self.v[b as usize]);
        match w {
            "first" | "again" | "same" if c == 0 => {
                let z = a + b + s;
                [z % 10, z / 10]
            }
            "first" | "again" | "same" => {
                let z = a + 10 - b - s;
                [z % 10, u8::from(z < 10)]
            }
            "product" => {
                let z = a * b + s;
                [z % 10, z / 10]
            }
            "logic" => [u8::from((u < 5) ^ (v < 5)), 0],
            "machine" => {
                let (trig, read) = if c == 0 { (u < 5, v) } else { (v < 5, u) };
                [read ^ s, s ^ u8::from(trig)]
            }
            "noise" => [self.map[10 * a as usize + b as usize], 0],
            "pixels" => [u8::from(a & b != 0), 0],
            _ => unreachable!(),
        }
    }
    pub fn truth(&self, w: &str, c: u8, x: &[Pair]) -> Vec<[u8; 3]> {
        let mut s = 0;
        x.iter()
            .map(|&p| {
                let [y, t] = self.target(w, c, p, s);
                let v = [s, y, t];
                s = t;
                v
            })
            .collect()
    }
}
pub fn math(w: &str) -> bool {
    matches!(w, "first" | "again" | "same")
}
pub fn modes(w: &str) -> u8 {
    if math(w) || w == "machine" { 2 } else { 1 }
}
pub fn input(k: &Key, c: u8, x: &[Pair]) -> Vec<u8> {
    let mut v = vec![x.len() as u8, k.cue[c as usize]];
    for &p in x {
        v.extend(k.encode(p));
    }
    v
}
pub fn integer(x: &[Pair], j: usize) -> u128 {
    x.iter().rev().fold(0u128, |v, p| 10 * v + p[j] as u128)
}
