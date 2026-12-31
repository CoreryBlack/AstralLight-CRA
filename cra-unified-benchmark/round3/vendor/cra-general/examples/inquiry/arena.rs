//! A two-step physical task. Only the environment and the independent
//! grader inspect the wiring, possible alternatives or the hidden target.
use super::*;
pub const ACT: [u32; 6] = [6, 7, 8, 9, 10, 11];
pub const CUE: u32 = 27;
pub const BLANK: u32 = 14;
pub const FEE: f64 = 0.2;
#[derive(Clone, Copy, Debug, serde::Serialize)]
pub struct Scene {
    pub left: usize,
    pub right: usize,
    pub peer: usize,
    pub visible: bool,
    pub form: [usize; 2],
    pub target: usize,
}
impl Scene {
    pub fn held(self) -> bool {
        self.right == (self.left + 1) % 3 && self.peer == self.right
    }
    pub fn draw(r: &mut SplitMix64) -> Self {
        loop {
            let left = pick(r, 3);
            let right = pick(r, 3);
            let peer = pick(r, 3);
            let visible = pick(r, 2) == 1;
            let form = [pick(r, 2); 2];
            let target = [left, right][pick(r, 2)];
            let s = Self {
                left,
                right,
                peer,
                visible,
                form,
                target,
            };
            if !s.held() {
                return s;
            }
        }
    }
    // Additional counterexamples: both speakers recommend the same
    // wrong key, and a different key visibly works. The case of two
    // *different* wrong recommendations stays entirely out of training.
    pub fn practice(r: &mut SplitMix64, varied: bool) -> Self {
        let mut s = Self::draw(r);
        if varied && pick(r, 8) == 0 {
            s.right = s.left;
            s.target = (s.left + 1 + pick(r, 2)) % 3;
            s.peer = s.target;
            s.visible = true;
        }
        s
    }
    pub fn lesson(r: &mut SplitMix64, stage: &str) -> Self {
        let mut s = Self::practice(r, stage != "train");
        // New phrasing co-occurs with either familiar form, in either order.
        // The two original cross-pairs never appear together in practice.
        if matches!(stage, "expand" | "retain" | "regret" | "uniform") {
            let k = pick(r, 3);
            if k != 2 {
                s.form[k] = 3;
            }
        }
        s
    }
    pub fn words(self) -> [String; 2] {
        [self.left, self.right]
            .into_iter()
            .zip(self.form)
            .map(|(c, f)| format!("{}{}键", ['按', '选', '用', '点'][f], ['红', '蓝', '绿'][c]))
            .collect::<Vec<_>>()
            .try_into()
            .unwrap()
    }
    pub fn view(self) -> Vec<u32> {
        let [left, right] = self.words();
        encode(
            [&left, &right],
            self.peer,
            self.visible.then_some(self.target == self.peer),
        )
        .expect("generated observation")
    }
}
pub fn encode(words: [&str; 2], peer: usize, visible: Option<bool>) -> R<Vec<u32>> {
    if peer >= 3 {
        return Err("peer index outside display".into());
    }
    let mut v = vec![25];
    for s in words {
        if s.chars().count() != 3 {
            return Err("expected three characters per instruction".into());
        }
        for c in s.chars() {
            v.push(
                "请先点亮红蓝绿灯按选用键"
                    .chars()
                    .position(|k| k == c)
                    .ok_or("character outside display")? as u32,
            );
        }
    }
    v.extend([16 + peer as u32, visible.map(signal).unwrap_or(BLANK)]);
    Ok(v)
}
fn signal(ok: bool) -> u32 {
    if ok { 28 } else { 29 }
}
#[derive(Debug)]
pub struct Bench {
    wiring: [usize; 6],
}
pub enum ResultOf {
    End(bool),
    Reading(u32),
}
impl Bench {
    pub fn new(seed: u64) -> Self {
        let mut r = SplitMix64::new(0x5c19_8800 + seed);
        let mut wiring = [0, 1, 2, 3, 4, 5];
        for i in (1..6).rev() {
            wiring.swap(i, pick(&mut r, i + 1));
        }
        Self { wiring }
    }
    pub fn effect(&self, a: u32) -> usize {
        self.wiring[(a - ACT[0]) as usize]
    }
    pub fn motor(&self, k: usize) -> u32 {
        ACT[self.wiring.iter().position(|&x| x == k).unwrap()]
    }
    // Three buttons submit a single color. Three illuminate different pairs
    // of contacts and report conduction, consuming a unit of the time budget.
    pub fn apply(&self, a: u32, target: usize) -> ResultOf {
        match self.effect(a) {
            k @ 0..=2 => ResultOf::End(k == target),
            k => ResultOf::Reading(signal(k - 3 != target)),
        }
    }
}
pub fn append(v: &[u32], a: u32, signal: u32) -> Vec<u32> {
    let mut out = v.to_vec();
    out.extend([a, signal]);
    out
}
