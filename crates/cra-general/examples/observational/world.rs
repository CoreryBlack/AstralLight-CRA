//! Only this environment knows which intervention releases the product.
use super::*;
pub const ACT: [u32; 6] = [0, 1, 2, 3, 4, 5];
pub const YES: u32 = 28;
pub const NO: u32 = 29;
const BLANK: u32 = 14;
const TEXT: &str = "请先点亮红蓝绿灯需要让保持开启记得把";
pub const VIEWS: [&str; 7] = [
    "bare", "peer", "words", "both", "covered", "veil", "teaching",
];
#[derive(Clone, Copy, Debug)]
pub struct Task {
    pub panel: usize,
    pub order: usize,
    pub lights: usize,
    pub noise: usize,
    pub phrasing: usize,
}
#[derive(Clone)]
pub struct Machine {
    switches: [usize; 6],
    gestures: [usize; 6],
    panels: [usize; 6],
    orders: [usize; 6],
}
fn permute(r: &mut SplitMix64, mut a: [usize; 6]) -> [usize; 6] {
    for i in (1..6).rev() {
        a.swap(i, pick(r, i + 1));
    }
    a
}
impl Machine {
    pub fn new(seed: u64) -> Self {
        let mut r = SplitMix64::new(0xa320_0000 + seed);
        let switches = permute(&mut r, [0, 1, 2, 3, 4, 5]);
        let mut gestures = permute(&mut r, [0, 1, 2, 3, 4, 5]);
        while switches.iter().zip(gestures).any(|(&a, b)| a == b) {
            gestures = permute(&mut r, [0, 1, 2, 3, 4, 5]);
        }
        Self {
            switches,
            gestures,
            panels: permute(&mut r, [0, 1, 2, 0, 1, 2]),
            orders: permute(&mut r, [0, 1, 2, 0, 1, 2]),
        }
    }
    // Hold out one context per row and column. Each glyph still occurs in other tasks.
    pub fn held(t: Task) -> bool {
        (t.panel + 2) % 6 == t.order
    }
    pub fn draw(r: &mut SplitMix64) -> Task {
        loop {
            let t = Task {
                panel: pick(r, 6),
                order: pick(r, 6),
                lights: pick(r, 8),
                noise: pick(r, 2),
                phrasing: pick(r, 3),
            };
            if !Self::held(t) {
                return t;
            }
        }
    }
    fn effect(&self, t: Task, k: usize) -> (usize, bool) {
        if k < 3 {
            (t.lights | (1 << k), false)
        } else {
            (
                t.lights,
                k - 3 == self.orders[t.order] && t.lights & (1 << self.panels[t.panel]) != 0,
            )
        }
    }
    pub fn attempt(&self, t: &mut Task, a: u32) -> bool {
        let (v, ok) = self.effect(*t, self.switches[a as usize]);
        t.lights = v;
        ok
    }
    pub fn evidence(&self, t: Task, kind: &str) -> Evidence {
        let mut actor = Task { lights: 0, ..t };
        let hidden = self.panels[t.panel];
        let extra = (hidden + 1 + t.noise) % 3;
        let send = 3 + self.orders[t.order];
        let gesture = |k| 8 + self.gestures.iter().position(|&x| x == k).unwrap() as u32;
        let first = gesture(extra);
        actor.lights = self.effect(actor, extra).0;
        let before = actor.lights;
        actor.lights = self.effect(actor, hidden).0;
        let after = actor.lights;
        assert!(self.effect(actor, send).1);
        let mut e = Evidence::default();
        if matches!(
            kind,
            "peer"
                | "both"
                | "covered"
                | "veil"
                | "teaching"
                | "gesture"
                | "wrong"
                | "swapped"
                | "scene"
                | "full"
        ) {
            e.first = Some(first);
            e.last = Some(gesture(send));
            if kind != "gesture" {
                e.pre = Some(before as u32);
                if kind != "covered" && kind != "veil" {
                    e.post = Some(after as u32);
                }
            }
            if kind == "full" {
                e.missing = Some(gesture(hidden));
            }
        }
        if kind == "scene" {
            e.first = None;
            e.last = None;
        }
        if kind == "swapped" {
            e.last = Some(gesture(3 + (send - 3 + 1) % 3));
        }
        if matches!(kind, "both" | "words" | "covered" | "wrong" | "teaching") {
            e.message = sentence(
                if kind == "wrong" {
                    (hidden + 1) % 3
                } else {
                    hidden
                },
                t.phrasing,
            );
        }
        e
    }
    pub fn judge(&self, t: Task) -> (usize, usize, usize) {
        let switch = self.panels[t.panel];
        let idx = |k| self.switches.iter().position(|&x| x == k).unwrap();
        (switch, idx(switch), idx(3 + self.orders[t.order]))
    }
}
#[derive(Default, Debug, Clone, serde::Serialize)]
pub struct Evidence {
    pub first: Option<u32>,
    pub pre: Option<u32>,
    pub missing: Option<u32>,
    pub post: Option<u32>,
    pub last: Option<u32>,
    pub message: String,
}
fn sentence(color: usize, form: usize) -> String {
    let c = ['红', '蓝', '绿'][color];
    match form {
        0 => format!("请先点亮{c}灯"),
        1 => format!("需要{c}灯亮起"),
        2 => format!("让{c}灯先亮起"),
        _ => format!("记得点亮{c}灯"),
    }
}
pub fn observe(t: Task, e: &Evidence, public: bool) -> Vec<u32> {
    let mut v = vec![26];
    let alphabet = format!("{TEXT}起");
    if e.message.is_empty() {
        v.extend([BLANK; 6]);
    } else {
        assert_eq!(e.message.chars().count(), 6);
        v.extend(
            e.message
                .chars()
                .map(|c| alphabet.chars().position(|k| k == c).unwrap() as u32),
        );
    }
    for a in [e.first, e.pre, e.missing, e.post, e.last] {
        v.push(a.unwrap_or(BLANK));
    }
    v.extend(if public {
        [16 + t.panel as u32, 22 + t.order as u32]
    } else {
        [BLANK; 2]
    });
    v.push(t.lights as u32);
    v
}

impl Machine {
    /// Another shop with new panel and order glyphs. Hardware and the speaker
    /// remain familiar. No motor trajectory is collected from this shop.
    pub fn other(&self, seed: u64) -> Self {
        let mut r = SplitMix64::new(0xf105_0000 + seed);
        Self {
            panels: permute(&mut r, [0, 1, 2, 0, 1, 2]),
            orders: permute(&mut r, [0, 1, 2, 0, 1, 2]),
            ..self.clone()
        }
    }
    pub fn label(t: Task, other: bool) -> [u32; 2] {
        let a = if other { 0 } else { 16 };
        [a + t.panel as u32, a + 6 + t.order as u32]
    }
    pub fn display(&self, t: Task, other: bool) -> Vec<u32> {
        let e = self.evidence(t, if other { "covered" } else { "both" });
        observe(t, &e, true)[1..12].to_vec()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn masked_action_and_its_necessity_are_independently_testable() {
        for seed in SEEDS {
            let w = Machine::new(seed);
            assert!(w.switches.iter().zip(w.gestures).all(|(&a, b)| a != b));
            for panel in 0..6 {
                for order in 0..6 {
                    let t = Task {
                        panel,
                        order,
                        lights: 0,
                        noise: 1,
                        phrasing: 2,
                    };
                    let e = w.evidence(t, "both");
                    assert_eq!(e.missing, None);
                    assert!(e.first.is_some() && e.last.is_some());
                    let (needed, a, b) = w.judge(t);
                    let mut s = t;
                    assert!(!w.attempt(&mut s, b as u32));
                    assert!(!w.attempt(&mut s, a as u32));
                    assert!(w.attempt(&mut s, b as u32));
                    for k in 0..8 {
                        let mut s = Task { lights: k, ..t };
                        assert_eq!(w.attempt(&mut s, b as u32), k & (1 << needed) != 0);
                    }
                }
            }
        }
    }
    #[test]
    fn held_pairs_never_enter_practice_and_hints_are_characters() {
        let mut r = SplitMix64::new(91);
        let w = Machine::new(307);
        for _ in 0..2048 {
            let t = Machine::draw(&mut r);
            assert!(!Machine::held(t));
            assert!(t.phrasing < 3);
            let a = observe(t, &w.evidence(t, "veil"), false);
            let b = observe(t, &w.evidence(t, "covered"), false);
            assert_eq!(a[7..], b[7..]);
            assert_ne!(a[1..7], b[1..7]);
            assert_eq!(b[9], BLANK);
            assert_eq!(b[10], BLANK);
        }
    }
}
