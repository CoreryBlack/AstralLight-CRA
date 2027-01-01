//! Pure audit kernel. Uses only the original recorded outputs. No CRA dependencies.
use std::collections::{BTreeMap, VecDeque};
use std::io::{self, Read};

type Move = (u8, u8);
type Table = BTreeMap<(u8, u8), Move>;
type States = (u8, u8);
#[derive(Default)]
struct Bank {
    model: Table,
    expected: Table,
}
fn put(tab: &mut Table, k: (u8, u8), v: Move) {
    if let Some(old) = tab.insert(k, v) {
        assert_eq!(old, v, "non-stationary observations");
    }
}
#[derive(Debug, Default)]
struct Audit {
    visited: usize,
    checked: usize,
    missing: usize,
    wrong: usize,
    witness: Vec<u8>,
    wrong_at: usize,
    predicted: u8,
    expected: u8,
}
impl Audit {
    fn code(&self) -> &'static str {
        if self.wrong > 0 {
            "mismatch"
        } else if self.missing > 0 {
            "partial"
        } else {
            "complete"
        }
    }
}
fn check(b: &Bank, domain: &[u8], bounded: bool) -> Audit {
    let mut a = Audit::default();
    let mut paths = BTreeMap::from([((0, 0), Vec::<u8>::new())]);
    let mut queue: VecDeque<States> = VecDeque::from([(0, 0)]);
    while let Some((p, q)) = queue.pop_front() {
        a.visited += 1;
        for &i in domain {
            let &(y, t) = b.expected.get(&(p, i)).unwrap();
            let Some(&(u, v)) = b.model.get(&(q, i)) else {
                a.missing += 1;
                continue;
            };
            a.checked += 1;
            if y != u {
                a.wrong += 1;
                if a.witness.is_empty() {
                    let mut path = paths[&(p, q)].clone();
                    a.wrong_at = path.len();
                    path.push(i);
                    if bounded && t != 0 {
                        let suffix = domain
                            .iter()
                            .find(|&&j| b.expected[&(t, j)].1 == 0)
                            .unwrap();
                        path.push(*suffix);
                    }
                    assert!(path.len() <= 64);
                    a.witness = path;
                    a.expected = y;
                    a.predicted = u;
                }
            } else if let std::collections::btree_map::Entry::Vacant(e) = paths.entry((t, v)) {
                // The graph is finite. Only transitions out of as-yet agreeing prefixes matter.
                e.insert(Vec::new());
                let mut path = paths[&(p, q)].clone();
                path.push(i);
                *paths.get_mut(&(t, v)).unwrap() = path;
                queue.push_back((t, v));
            }
        }
    }
    assert_eq!(a.visited * domain.len(), a.checked + a.missing);
    a
}
fn take<'a>(b: &mut &'a [u8], n: usize) -> &'a [u8] {
    let (v, r) = b.split_at(n);
    *b = r;
    v
}
fn main() {
    let mut bytes = vec![];
    io::stdin().read_to_end(&mut bytes).unwrap();
    let mut src = &bytes[..];
    let mut id = 0;
    while !src.is_empty() {
        let bounded = take(&mut src, 1)[0];
        assert!(bounded < 2);
        let mask = take(&mut src, 100);
        assert!(mask.iter().all(|&x| x <= 1));
        assert_eq!(mask.iter().sum::<u8>(), 22);
        let n = u32::from_le_bytes(take(&mut src, 4).try_into().unwrap());
        let mut bank = Bank::default();
        let mut raw_fail = None;
        for j in 0..n {
            let size = take(&mut src, 1)[0] as usize;
            assert!((1..=64).contains(&size));
            let (mut p, mut q) = (0, 0);
            for step in take(&mut src, 7 * size).chunks_exact(7) {
                let [a, b, s, y, t, u, v]: [u8; 7] = step.try_into().unwrap();
                assert!(a < 10 && b < 10 && s < 2 && t < 2 && y < 10 && u < 10);
                assert_eq!(s, p);
                let i = a * 10 + b;
                put(&mut bank.expected, (s, i), (y, t));
                put(&mut bank.model, (q, i), (u, v));
                if u != y && raw_fail.is_none() {
                    raw_fail = Some(j);
                }
                p = t;
                q = v;
            }
            if bounded == 1 {
                assert_eq!(p, 0);
            }
        }
        assert_eq!(bank.expected.len(), 200);
        for code in [2u8, 1, 0] {
            let domain = (0u8..100)
                .filter(|&u| code == 2 || mask[u as usize] == code)
                .collect::<Vec<_>>();
            let a = check(&bank, &domain, bounded == 1);
            if code == 2 && raw_fail.is_some() {
                assert_eq!(a.code(), "mismatch");
            }
            let w = a
                .witness
                .iter()
                .map(|p| format!("{p:02}"))
                .collect::<Vec<_>>()
                .join(".");
            println!(
                "{id} {code} {} {} {} {} {} {} {} {} {} {} {}",
                a.code(),
                bank.model.len(),
                a.visited,
                a.checked,
                a.missing,
                a.wrong,
                raw_fail.map_or(-1, |j| j as i64),
                a.wrong_at,
                a.predicted,
                a.expected,
                if w.is_empty() { "-" } else { &w }
            );
        }
        id += 1;
    }
}
#[cfg(test)]
mod test {
    use super::*;
    fn bank() -> Bank {
        // Identical outputs and dynamics under a nontrivial relabelling.
        let mut b = Bank::default();
        for i in 0..2 {
            for p in 0..2 {
                let t = p ^ i;
                put(&mut b.expected, (p, i), (p, t));
                put(&mut b.model, (5 * p, i), (p, 5 * t));
            }
        }
        b
    }
    #[test]
    fn permutation() {
        let a = check(&bank(), &[0, 1], false);
        assert_eq!(a.code(), "complete");
        assert_eq!(a.visited, 2);
    }
    #[test]
    fn lacks() {
        let mut b = bank();
        b.model.remove(&(5, 1));
        assert_eq!(check(&b, &[0, 1], false).code(), "partial");
    }
    #[test]
    fn failed_prefix() {
        let mut b = bank();
        b.model.insert((5, 0), (9, 5));
        let a = check(&b, &[0, 1], true);
        assert_eq!(a.code(), "mismatch");
        assert_eq!(a.witness, [1, 0, 1]);
        assert_eq!(a.wrong_at, 1);
    }
    #[test]
    fn spurious_state() {
        let mut b = bank();
        b.model.insert((7, 0), (8, 7));
        assert_eq!(check(&b, &[0, 1], true).code(), "complete");
    }
    #[test]
    #[should_panic]
    fn reject_inconsistent() {
        let mut b = bank();
        put(&mut b.model, (5, 1), (3, 4));
    }
}
