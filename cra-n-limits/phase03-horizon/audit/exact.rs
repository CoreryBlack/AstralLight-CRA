//! Second, standalone scoring path. No dependencies (not linked to a learner).
//! Decodes the verification alphabet and derives answers from the raw prompts.
//! In particular it never consumes the generators' oracle or expected bytes.
use std::{collections::BTreeMap, io::Read};
struct Source<'a>(&'a [u8]);
impl<'a> Source<'a> {
    fn take(&mut self, n: usize) -> &'a [u8] {
        let (a, b) = self.0.split_at(n);
        self.0 = b;
        a
    }
    fn byte(&mut self) -> u8 {
        self.take(1)[0]
    }
    fn chunk(&mut self) -> &'a [u8] {
        let n = u32::from_le_bytes(self.take(4).try_into().unwrap());
        self.take(n as usize)
    }
}
#[derive(Default)]
struct Counts(BTreeMap<&'static str, (usize, usize)>);
impl Counts {
    fn observe(&mut self, name: &'static str, ok: bool) {
        let v = self.0.entry(name).or_default();
        v.0 += usize::from(ok);
        v.1 += 1;
    }
    fn line(&self) -> String {
        self.0
            .iter()
            .map(|(name, (n, d))| format!("{name},{n},{d}"))
            .collect::<Vec<_>>()
            .join(" ")
    }
}
struct World<'a> {
    left: &'a [u8],
    right: &'a [u8],
    op: &'a [u8],
    y: &'a [u8],
    u: &'a [u8],
    v: &'a [u8],
    excluded: &'a [u8],
    initial: u8,
}
fn index(x: &[u8], a: u8) -> u8 {
    x.iter().position(|&k| k == a).unwrap() as u8
}
fn address(events: &[u8]) -> u8 {
    assert_ne!(events[0], events[2]);
    match *events.last().unwrap() {
        v if v == events[0] => events[1],
        v if v == events[2] => events[3],
        _ => panic!("not a valid binding query"),
    }
}
fn recall(mut input: Source, mut pred: Source, distant: bool, out: &mut Counts) {
    while !input.0.is_empty() {
        let n = usize::from(input.byte());
        for _ in 0..8 {
            let a = input.take(n);
            let b = input.take(n);
            assert_eq!(&a[..n - 1], &b[..n - 1]);
            assert_ne!(a[n - 1], b[n - 1]);
            let good = pred.take(2) == [address(a), address(b)];
            if distant {
                out.observe("XR", good)
            } else {
                out.observe(if n > 6 { "R" } else { "Near" }, good)
            }
        }
    }
    assert!(pred.0.is_empty());
}
impl World<'_> {
    fn answers(&self, flag: u8, mut raw: Source, machine: bool) -> (Vec<u8>, usize) {
        let ctx = index(self.op, flag);
        let (mut st, mut held) = (0u8, 0usize);
        let mut y = vec![];
        while !raw.0.is_empty() {
            let a = index(self.left, raw.byte());
            let b = index(self.right, raw.byte());
            held += usize::from(self.excluded.chunks_exact(2).any(|r| r == [a, b]));
            let k = if machine {
                let mut p = self.u[usize::from(a)];
                let mut q = self.v[usize::from(b)];
                if ctx != 0 {
                    std::mem::swap(&mut p, &mut q);
                }
                let out = q ^ st;
                st ^= u8::from(p <= 4);
                out
            } else {
                let x = i16::from(a);
                let h = i16::from(b + st);
                let k = if ctx == 0 { x + h } else { x - h };
                st = u8::from(k.div_euclid(10) != 0);
                k.rem_euclid(10) as u8
            };
            y.push(self.y[usize::from(k)]);
        }
        if !machine {
            assert_eq!(st, 0);
        }
        (y, held)
    }
    fn classify(
        &self,
        mut stream: Source,
        mut pred: Source,
        switch: bool,
        ext: bool,
        out: &mut Counts,
    ) {
        while !stream.0.is_empty() {
            let n = usize::from(stream.byte());
            let c = stream.byte();
            let new = switch && index(self.op, c) != self.initial;
            let (target, missing) = self.answers(c, Source(stream.take(2 * n)), new);
            let answer = pred.take(2 * n);
            let ok = answer.iter().step_by(2).eq(target.iter());
            if ext {
                assert_eq!(missing, n);
                out.observe("X", ok);
                continue;
            }
            if n <= 3 {
                if missing > 0 {
                    assert_eq!(missing, 1);
                    out.observe(
                        if new {
                            "new_H3"
                        } else if switch {
                            "old_H3"
                        } else {
                            "H3"
                        },
                        ok,
                    );
                }
            } else if missing == n {
                assert!(!new);
                out.observe(if switch { "old_L" } else { "L" }, ok);
            } else if missing > 0 {
                out.observe(
                    if new {
                        "new_Mixed"
                    } else if switch {
                        "old_Mixed"
                    } else {
                        "Mixed"
                    },
                    ok,
                );
            }
        }
        assert!(pred.0.is_empty());
    }
    fn coupled(&self, mut stream: Source, mut pred: Source, out: &mut Counts) {
        while !stream.0.is_empty() {
            let c = stream.byte();
            let n = usize::from(stream.byte());
            let len = usize::from(stream.byte());
            let values = (0..2 * n)
                .map(|_| address(stream.take(len)))
                .collect::<Vec<_>>();
            let (target, _) = self.answers(c, Source(&values), false);
            let input = pred.take(n * 2);
            let y = pred.take(n * 2);
            out.observe(
                if n > 3 { "CL" } else { "CH" },
                input == values && y.iter().step_by(2).eq(target.iter()),
            );
        }
        assert!(pred.0.is_empty());
    }
}
fn main() {
    let mut bytes = vec![];
    std::io::stdin().read_to_end(&mut bytes).unwrap();
    let mut src = Source(&bytes);
    let w = World {
        left: src.take(10),
        right: src.take(10),
        op: src.take(2),
        y: src.take(10),
        u: src.take(10),
        v: src.take(10),
        excluded: src.take(44),
        initial: src.byte(),
    };
    let q: [&[u8]; 6] = std::array::from_fn(|_| src.chunk());
    while !src.0.is_empty() {
        let other = src.byte() != 0;
        let mut out = Counts::default();
        for j in 0..5 {
            let y = src.chunk();
            if y.is_empty() {
                continue;
            }
            let x = Source(q[if other && j == 0 { 5 } else { j }]);
            match j {
                0 | 3 => w.classify(x, Source(y), other, j == 3, &mut out),
                1 | 4 => recall(x, Source(y), j == 4, &mut out),
                2 => w.coupled(x, Source(y), &mut out),
                _ => unreachable!(),
            }
        }
        println!("{}", out.line());
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn independent_bindings() {
        assert_eq!(address(&[2, 7, 3, 8, 9, 9, 3]), 8);
        assert_eq!(address(&[3, 1, 2, 9, 3]), 1);
    }
    #[test]
    fn rejects_error_cancellation() {
        let mut n = Counts::default();
        recall(
            Source(&[&[5u8][..], &[10, 2, 11, 7, 10, 10, 2, 11, 7, 11].repeat(8)].concat()),
            Source(&[2, 0].repeat(8)),
            false,
            &mut n,
        );
        assert_eq!(n.line(), "Near,0,8");
    }
}
