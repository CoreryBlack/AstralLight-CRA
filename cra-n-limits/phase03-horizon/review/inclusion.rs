//! Observer only. The models have already committed their predictions.
//! Seek a *legal whole question* in A \ B, not just a differing response.
use std::collections::VecDeque;
use std::io::{Read, Write};
const LOST: usize = 10;
const COUNT: usize = 2 * 10 * 11;
#[derive(Clone, Copy)]
struct Action {
    c: usize,
    machine: bool,
    held: bool,
}
impl Action {
    fn oracle(&self, map: &[u8], p: usize, token: usize) -> (usize, usize) {
        let (a, b) = (token / 10, token % 10);
        if self.machine {
            let (u, v) = (map[132 + a] as usize, map[142 + b] as usize);
            let (i, j) = if self.c == 0 { (v, u) } else { (u, v) };
            return (i ^ p, p ^ usize::from(j < 5));
        }
        let t = if self.c == 0 {
            a + b + p
        } else {
            10 + a - b - p
        };
        (t % 10, usize::from((self.c == 0) == (t >= 10)))
    }
    fn witness(&self, map: &[u8], left: &[u8], right: &[u8]) -> Vec<u8> {
        let channel = map[20 + self.c] as usize;
        let mut seen = [false; COUNT];
        let mut q = VecDeque::from([((0, 0, 0), Vec::new())]);
        seen[0] = true;
        while let Some(((p, u, v), prefix)) = q.pop_front() {
            if prefix.len() == 64 {
                continue;
            }
            for pair in 0..100 {
                if self.held && map[32 + pair] == 0 {
                    continue;
                }
                let (y, t) = self.oracle(map, p, pair);
                let offset = 2
                    + channel * 2000
                    + 2 * (map[pair / 10] as usize * 10 + map[10 + pair % 10] as usize);
                let next = |bank: &[u8], state: usize| {
                    if state == LOST {
                        return LOST;
                    }
                    let at = offset + state * 200;
                    assert!(bank[at] < 10 && bank[at + 1] < 10);
                    if map[22 + y] == bank[at] {
                        bank[at + 1] as usize
                    } else {
                        LOST
                    }
                };
                let a = next(left, u);
                if a == LOST {
                    continue;
                }
                let b = next(right, v);
                let j = t * 110 + a * 11 + b;
                if seen[j] {
                    continue;
                }
                seen[j] = true;
                let mut path = prefix.clone();
                path.push(pair as u8);
                if b == LOST && (self.machine || t == 0) {
                    return path;
                }
                q.push_back(((t, a, b), path));
            }
        }
        Vec::new()
    }
}
fn main() {
    let mut buffer = Vec::new();
    std::io::stdin().read_to_end(&mut buffer).unwrap();
    let (meta, records) = buffer.split_at(153);
    assert!(meta[152] < 2);
    for part in [&meta[..10], &meta[10..20], &meta[22..32]] {
        let mut z = part.to_vec();
        z.sort_unstable();
        assert_eq!(z, (0..10).collect::<Vec<u8>>());
    }
    assert_eq!(meta[32..132].iter().filter(|&&f| f == 1).count(), 22);
    assert_eq!(records.len() % 8007, 0);
    let mut output = std::io::BufWriter::new(std::io::stdout().lock());
    for row in records.chunks_exact(8007) {
        assert!(row[0] < 2 && row[1] < 2 && row[2] < 2);
        let action = Action {
            c: row[0] as usize,
            machine: row[1] == 1,
            held: row[2] == 1,
        };
        if action.machine {
            assert_ne!(action.c, meta[152] as usize);
        }
        let (a, b) = row[3..].split_at(4002);
        for (left, right) in [(a, b), (b, a)] {
            let v = action.witness(meta, left, right);
            let mut emit = [0; 65];
            emit[0] = v.len() as u8;
            emit[1..=v.len()].copy_from_slice(&v);
            output.write_all(&emit).unwrap();
        }
    }
    output.flush().unwrap()
}
#[cfg(test)]
mod tests {
    use super::*;
    const ADD: Action = Action {
        c: 0,
        machine: false,
        held: false,
    };
    fn setup(op: Action) -> (Vec<u8>, Vec<u8>) {
        let mut map = vec![0; 153];
        for i in 0..10 {
            for start in [0, 10, 22, 132, 142] {
                map[start + i] = i as u8
            }
        }
        let mut bank = vec![255; 4002];
        for s in 0..2 {
            for token in 0..100 {
                let (y, t) = op.oracle(&map, s, token);
                let at = 2 + 200 * s + 2 * token;
                bank[at] = y as u8;
                bank[at + 1] = t as u8;
            }
        }
        (map, bank)
    }
    #[test]
    fn same() {
        let (m, a) = setup(ADD);
        assert!(ADD.witness(&m, &a, &a).is_empty())
    }
    #[test]
    fn discharge_overflow() {
        let (mut m, a) = setup(ADD);
        let mut b = a.clone();
        b[2 + 2 * 99] = 0;
        assert_eq!(ADD.witness(&m, &a, &b), [99, 0]);
        assert!(ADD.witness(&m, &b, &a).is_empty());
        let held = Action { held: true, ..ADD };
        m[32 + 99] = 1;
        assert!(held.witness(&m, &a, &b).is_empty());
        m[32 + 2] = 1;
        assert_eq!(held.witness(&m, &a, &b), [99, 2]);
    }
    #[test]
    fn divergent_state_id_can_be_harmless() {
        let (m, a) = setup(ADD);
        let mut b = a.clone();
        b.copy_within(202..402, 1802);
        for t in 0..10 {
            for i in 0..100 {
                let x = 3 + 200 * t + 2 * i;
                if b[x] == 1 {
                    b[x] = 9
                }
            }
        }
        assert!(ADD.witness(&m, &a, &b).is_empty() && ADD.witness(&m, &b, &a).is_empty());
        b[1802] = 4;
        assert_eq!(ADD.witness(&m, &a, &b), [19, 0]);
    }
    #[test]
    fn subtract_requires_valid_extension() {
        let sub = Action { c: 1, ..ADD };
        let (m, a) = setup(sub);
        let mut b = a.clone();
        b[4] = 0;
        assert_eq!(sub.witness(&m, &a, &b), [1, 10]);
    }
    #[test]
    fn no_final_gate_for_machine() {
        let x = Action {
            machine: true,
            ..ADD
        };
        let (m, a) = setup(x);
        let mut b = a.clone();
        b[2] = 9;
        assert_eq!(x.witness(&m, &a, &b), [0]);
    }
    #[test]
    fn both_can_gain() {
        let (m, mut a) = setup(ADD);
        let mut b = a.clone();
        b[2] = 9;
        a[4] = 0;
        assert_eq!(ADD.witness(&m, &a, &b), [0]);
        assert_eq!(ADD.witness(&m, &b, &a), [1])
    }
}
