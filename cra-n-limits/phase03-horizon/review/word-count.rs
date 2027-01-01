//! Integer path counts for fully observed deployed readers, isolated from the model.
//! Only the observer knows the randomized wire mapping and the reference automaton.
//! Unlike the first (bounded) counter this accepts ten reachable state IDs.
use std::io::{self, Read, Write};
#[derive(Default, Copy, Clone, Eq, PartialEq, Debug)]
struct Big([u64; 7]); // 448 bits, larger than 100^64
impl Big {
    fn one() -> Self {
        Self([1, 0, 0, 0, 0, 0, 0])
    }
    fn plus(&mut self, x: Self, scale: u8) {
        let mut hi = 0u128;
        for (a, b) in self.0.iter_mut().zip(x.0) {
            let v = (*a as u128) + u128::from(b) * u128::from(scale) + hi;
            *a = v as u64;
            hi = v >> 64;
        }
        assert_eq!(hi, 0);
    }
    fn write(&self, w: &mut impl Write) {
        for u in self.0 {
            w.write_all(&u.to_le_bytes()).unwrap();
        }
    }
}
fn truth(c: usize, machine: bool, prior: usize, a: usize, b: usize, k: &[u8]) -> (usize, usize) {
    if machine {
        let l = k[132 + a] as usize;
        let r = k[142 + b] as usize;
        let (e, f) = if c == 0 { (r, l) } else { (l, r) };
        (e ^ prior, prior ^ usize::from(f < 5))
    } else {
        let v = if c == 0 {
            a + b + prior
        } else {
            10 + a - b - prior
        };
        (v % 10, usize::from(if c == 0 { v >= 10 } else { v < 10 }))
    }
}
fn score(k: &[u8], net: &[u8], c: usize, machine: bool, held: bool, out: &mut impl Write) {
    let cue = k[20 + c] as usize;
    let mut w = [[0u8; 22]; 22];
    for a in 0..10 {
        for b in 0..10 {
            if held && k[32 + a * 10 + b] == 0 {
                continue;
            }
            let byte = 2 + 2000 * cue + 2 * (k[a] as usize * 10 + k[10 + b] as usize);
            for t in [0, 1] {
                let (glyph, nxt) = truth(c, machine, t, a, b, k);
                w[20 + t][20 + nxt] += 1;
                for u in 0..10 {
                    let ix = byte + 200 * u;
                    let y = net[ix];
                    if y == 255 {
                        continue;
                    }
                    if y == k[22 + glyph] {
                        w[t * 10 + u][nxt * 10 + net[ix + 1] as usize] += 1
                    }
                }
            }
        }
    }
    let mut paths = [Big::default(); 22];
    paths[0] = Big::one();
    paths[20] = Big::one();
    for _ in 0..64 {
        let mut next = [Big::default(); 22];
        for (r, v) in paths.into_iter().enumerate() {
            if v == Big::default() {
                continue;
            }
            for (j, &f) in w[r].iter().enumerate() {
                if f > 0 {
                    next[j].plus(v, f)
                }
            }
        }
        paths = next;
        let mut success = Big::default();
        let last = if machine { 20 } else { 10 };
        for item in &paths[..last] {
            success.plus(*item, 1)
        }
        let mut legal = paths[20];
        if machine {
            legal.plus(paths[21], 1)
        }
        success.write(out);
        legal.write(out)
    }
}
fn main() {
    let mut bytes = Vec::new();
    io::stdin().read_to_end(&mut bytes).unwrap();
    let (k, all) = bytes.split_at(153);
    assert!(k[152] <= 1);
    assert_eq!(all.len() % 4003, 0);
    let mut w = io::BufWriter::new(io::stdout().lock());
    for row in all.chunks_exact(4003) {
        assert!(row[0] < 2);
        for c in [0, 1] {
            for held in [false, true] {
                score(
                    k,
                    &row[1..],
                    c,
                    row[0] == 1 && c != k[152] as usize,
                    held,
                    &mut w,
                )
            }
        }
    }
    w.flush().unwrap();
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn wide() {
        let mut a = Big::one();
        for _ in 0..64 {
            let mut n = Big::default();
            n.plus(a, 100);
            a = n
        }
        assert!(a.0[6] > 0 && a.0[6] < (1 << 42));
    }
    #[test]
    fn cross() {
        let mut a = Big::default();
        a.0[0] = u64::MAX;
        a.plus(Big::one(), 1);
        assert_eq!(a.0, [0, 1, 0, 0, 0, 0, 0]);
    }
    #[test]
    fn boundary() {
        assert_eq!(truth(1, false, 1, 0, 9, &[]), (0, 1));
        assert_eq!(truth(1, false, 1, 1, 0, &[]), (0, 0));
        assert_eq!(truth(0, false, 1, 4, 5, &[]), (0, 1));
    }
    #[test]
    fn unseen() {
        let mut k = [0; 153];
        k[132 + 2] = 8;
        k[142 + 3] = 1;
        assert_eq!(truth(0, true, 1, 2, 3, &k), (0, 1));
        assert_eq!(truth(1, true, 1, 2, 3, &k), (9, 0));
    }
    #[test]
    #[should_panic]
    fn overflow() {
        let mut a = Big([u64::MAX; 7]);
        a.plus(Big::one(), 1);
    }
}
