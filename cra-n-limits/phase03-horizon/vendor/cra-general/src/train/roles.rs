//! Predictive states from continuation collisions. Training only.
//! Same underlying hypothesis as native/sequence/induce.rs, with no
//! numeric decoder, intervention, gap generation or terminal-state labels.
use std::collections::{BTreeMap, BTreeSet};
pub type Transition = [u8; 6]; // context, two ports, old state, output, new state
type Sign = [u8; 3];
const ROOT: Sign = [255; 3];
fn parent(m: &mut BTreeMap<Sign, Sign>, x: Sign) -> Sign {
    let p = *m.entry(x).or_insert(x);
    if p == x {
        x
    } else {
        let r = parent(m, p);
        m.insert(x, r);
        r
    }
}
pub fn induce<'a>(
    contexts: impl Iterator<Item = (u8, &'a [[u8; 2]], &'a [u8])>,
) -> (Vec<Transition>, [usize; 2]) {
    let mut groups: BTreeMap<u8, Vec<Vec<Sign>>> = BTreeMap::new();
    for (c, x, y) in contexts {
        assert_eq!(x.len(), y.len());
        let row = x.iter().zip(y).map(|(p, &d)| [p[0], p[1], d]).collect();
        groups.entry(c).or_default().push(row);
    }
    let mut out = Vec::new();
    let mut lost = 0;
    let mut clash = 0;
    for (ctx, rows) in groups {
        let mut m = BTreeMap::new();
        let mut first = BTreeMap::new();
        for row in &rows {
            let mut prev = ROOT;
            for &f in row {
                let before = *first.entry(f).or_insert(prev);
                let i = parent(&mut m, prev);
                let j = parent(&mut m, before);
                if i != j {
                    m.insert(i.max(j), i.min(j));
                }
                prev = f;
            }
        }
        let mut q = BTreeMap::new();
        let initial = parent(&mut m, ROOT);
        q.insert(initial, 0u8);
        let mut table: BTreeMap<[u8; 3], BTreeSet<[u8; 2]>> = BTreeMap::new();
        for row in rows {
            let mut h = 0;
            // Terminal response is a continuation witness but its successor
            // has no future evidence. Never fabricate a terminal state label.
            for &f in row.iter().take(row.len() - 1) {
                let id = parent(&mut m, f);
                let n = q.len().min(254) as u8;
                let next = *q.entry(id).or_insert(n);
                table
                    .entry([f[0], f[1], h])
                    .or_default()
                    .insert([f[2], next]);
                h = next;
            }
        }
        for ([l, r, h], targets) in table {
            if targets.len() != 1 {
                clash += 1;
                continue;
            }
            let [y, k] = targets.into_iter().next().unwrap();
            if h >= 10 || k >= 10 {
                lost += 1;
                continue;
            }
            out.push([ctx, l, r, h, y, k]);
        }
    }
    (out, [clash, lost])
}
