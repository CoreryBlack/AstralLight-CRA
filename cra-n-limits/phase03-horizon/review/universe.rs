//! Read-only combinatorial audit of an observed finite transducer.
//! This standalone program is never linked to a model. No answer construction,
//! search, model selection, training interface, or missing-edge imputation.
use std::fmt;
use std::io::{self, Read, Write};
const BASE: u64 = 1_000_000_000;
#[derive(Clone, Copy, Default, PartialEq, Eq, Debug)]
struct Count([u32; 15]); // 135 decimal digits, at most 100^64 prefixes.
impl Count {
    fn one() -> Self {
        let mut n = Self::default();
        n.0[0] = 1;
        n
    }
    fn add(&mut self, x: Self, coeff: u16) {
        if coeff == 0 {
            return;
        }
        assert!(coeff <= 100);
        let mut carry = 0;
        for (k, v) in self.0.iter_mut().zip(x.0) {
            let a = u64::from(*k) + carry + u64::from(coeff) * u64::from(v);
            *k = (a % BASE) as u32;
            carry = a / BASE;
        }
        assert_eq!(carry, 0, "counter capacity");
    }
}
impl fmt::Display for Count {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        let pos = self.0.iter().rposition(|&x| x != 0).unwrap_or(0);
        write!(f, "{}", self.0[pos])?;
        for j in (0..pos).rev() {
            write!(f, "{:09}", self.0[j])?;
        }
        Ok(())
    }
}
#[derive(Clone)]
struct Bank([[[Option<(u8, u8)>; 100]; 2]; 2]);
impl Bank {
    fn empty() -> Self {
        Self([[[None; 100]; 2]; 2])
    }
    fn insert(&mut self, ctx: usize, prior: usize, index: usize, y: u8, after: u8) {
        assert!(y < 10 && after < 2);
        let pair = (y, after);
        if let Some(v) = self.0[ctx][prior][index].replace(pair) {
            assert_eq!(v, pair, "path-dependent readout")
        }
    }
    fn reachable(&self, ctx: usize) -> u8 {
        // 0 all pass, 1 witnessed mismatch, 2 not observed.
        let mut q = vec![(0usize, 0usize)];
        let mut i = 0;
        let mut missing = false;
        while i < q.len() {
            let (a, b) = q[i];
            i += 1;
            for k in 0..100 {
                let (y, m) = reference(ctx, a, k);
                match self.0[ctx][b][k] {
                    None => missing = true,
                    Some((u, _)) if y != u => return 1,
                    Some((_, v)) => {
                        let entry = (m, v as usize);
                        if !q.contains(&entry) {
                            q.push(entry)
                        }
                    }
                }
            }
        }
        if missing { 2 } else { 0 }
    }
}
fn reference(ctx: usize, prior: usize, k: usize) -> (u8, usize) {
    let a = (k / 10) as i32;
    let b = (k % 10 + prior) as i32;
    let raw = if ctx == 0 { a + b } else { a - b };
    (
        raw.rem_euclid(10) as u8,
        usize::from(!(0..=9).contains(&raw)),
    )
}
fn update<const N: usize>(x: [Count; N], w: &[[u16; N]; N]) -> [Count; N] {
    let mut y = [Count::default(); N];
    for i in 0..N {
        for j in 0..N {
            y[j].add(x[i], w[i][j])
        }
    }
    y
}
fn count(bank: &Bank, ctx: usize, mask: &[u8]) -> Vec<[Count; 3]> {
    assert!(mask.len() == 100 && mask.iter().all(|&i| i < 2));
    let mut all = [[0u16; 2]; 2];
    // 3*a+b, a: reference state, b: observed code 0/1 or 2 if an edge was unknown.
    let mut correct = [[0u16; 6]; 6];
    for (key, &on) in mask.iter().enumerate() {
        if on == 0 {
            continue;
        }
        for a in 0..2 {
            let (y, m) = reference(ctx, a, key);
            all[a][m] += 1;
            correct[3 * a + 2][3 * m + 2] += 1;
            for b in 0..2 {
                let target = match bank.0[ctx][b][key] {
                    None => 2,
                    Some((u, c)) if y == u => c as usize,
                    Some(_) => continue,
                };
                correct[3 * a + b][3 * m + target] += 1;
            }
        }
    }
    let mut ok = [Count::default(); 6];
    ok[0] = Count::one();
    let mut each = [Count::one(), Count::default()];
    let mut out = Vec::new();
    for _ in 0..64 {
        ok = update(ok, &correct);
        each = update(each, &all);
        let mut seen = ok[0];
        seen.add(ok[1], 1);
        out.push([seen, ok[2], each[0]]);
    }
    out
}
fn take<'a>(s: &mut &'a [u8], n: usize) -> &'a [u8] {
    let (a, b) = s.split_at(n);
    *s = b;
    a
}
fn index(k: &[u8], v: u8) -> usize {
    k.iter().position(|&a| a == v).unwrap()
}
fn main() {
    let dense = match std::env::args().nth(1).as_deref() {
        Some("suffix") => true,
        Some("exact") => false,
        _ => panic!("exact or suffix"),
    };
    let mut buffer = vec![];
    io::stdin().read_to_end(&mut buffer).unwrap();
    let mut raw = buffer.as_slice();
    let left = take(&mut raw, 10);
    let right = take(&mut raw, 10);
    let cue = take(&mut raw, 2);
    let glyph = take(&mut raw, 10);
    let mask = take(&mut raw, 100);
    assert_eq!(mask.iter().map(|&a| a as usize).sum::<usize>(), 22);
    let bytes = u32::from_le_bytes(take(&mut raw, 4).try_into().unwrap());
    let mut q = take(&mut raw, bytes as usize);
    let mut tokens = vec![];
    while !q.is_empty() {
        let n = take(&mut q, 1)[0] as usize;
        let c = index(cue, take(&mut q, 1)[0]);
        for j in 0..n {
            let k = 10 * index(left, take(&mut q, 1)[0]) + index(right, take(&mut q, 1)[0]);
            tokens.push((c, k, j == 0));
        }
    }
    assert_eq!(tokens.len(), if dense { 1000 } else { 7472 });
    let mut file = io::BufWriter::new(io::stdout().lock());
    while !raw.is_empty() {
        let mut prior = 0;
        let mut bank = Bank::empty();
        for &(c, k, initial) in &tokens {
            if initial {
                prior = 0
            }
            let v = take(&mut raw, 2);
            bank.insert(c, prior, k, index(glyph, v[0]) as u8, v[1]);
            prior = v[1] as usize;
        }
        if dense {
            file.write_all(&[bank.reachable(0), bank.reachable(1)])
                .unwrap();
        } else {
            for c in 0..2 {
                for g in [&[1u8; 100][..], mask] {
                    for [valid, unknown, denom] in count(&bank, c, g) {
                        writeln!(file, "{valid} {unknown} {denom}").unwrap();
                    }
                }
            }
        }
    }
    file.flush().unwrap();
}
#[cfg(test)]
mod tests {
    use super::*;
    fn perfect() -> Bank {
        let mut b = Bank::empty();
        for c in 0..2 {
            for a in 0..2 {
                for k in 0..100 {
                    let (y, t) = reference(c, a, k);
                    b.insert(c, a, k, y, t as u8);
                }
            }
        }
        b
    }
    #[test]
    fn denominator_known() {
        for ctx in 0..2 {
            let v = count(&perfect(), ctx, &[1; 100]);
            for (i, &[y, u, n]) in v.iter().enumerate() {
                assert_eq!(u, Count::default());
                assert_eq!(n, y);
                assert_eq!(
                    n.to_string(),
                    format!("5{}5{}", "0".repeat(i), "0".repeat(i))
                );
            }
        }
    }
    #[test]
    fn one_bad_digit() {
        let mut b = perfect();
        b.0[0][0][63] = Some((0, 1));
        let v = count(&b, 0, &[1; 100]);
        assert_eq!(v[0][0].to_string(), "54");
        assert_eq!(b.reachable(0), 1);
        let mut ok = 0;
        for a in 0..100 {
            for d in 0..100 - a {
                let low = a % 10 + d % 10;
                if a % 10 == 6 && d % 10 == 3 || (low < 10 && a / 10 == 6 && d / 10 == 3) {
                    continue;
                }
                ok += 1;
            }
        }
        assert_eq!(v[1][0].to_string(), ok.to_string());
    }
    #[test]
    fn missing_is_not_a_success() {
        let b = Bank::empty();
        assert_eq!(b.reachable(0), 2);
        for [n, u, d] in count(&b, 0, &[1; 100]) {
            assert_eq!(n, Count::default());
            assert_eq!(u, d)
        }
    }
    #[test]
    fn bad_state_first_affects_next_symbol() {
        let mut b = perfect();
        b.0[0][0][63] = Some((9, 1));
        let v = count(&b, 0, &[1; 100]);
        assert_eq!(v[0][0], v[0][2]);
        assert_ne!(v[1][0], v[1][2]);
        assert_eq!(b.reachable(0), 1);
    }
    #[test]
    fn absent_state_is_ignored_when_unreachable() {
        let mut b = perfect();
        b.0[1][1].fill(None);
        let mut mask = [0; 100];
        mask[0] = 1;
        mask[90] = 1;
        for [n, u, d] in count(&b, 1, &mask) {
            assert_eq!(u, Count::default());
            assert_eq!(n, d)
        }
    }
    #[test]
    #[should_panic]
    fn nonstationarity_fails_closed() {
        perfect().insert(0, 0, 50, 7, 1)
    }
}
