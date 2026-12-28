//! Induce new state variables and local read/write operations from a stack
//! of incomplete public answer sheets. No examiner, symbol ID, family or
//! seed reaches these functions.
use super::Sheet;
use crate::{
    discovery::{library::partition, public},
    language::digits,
};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

pub(super) type Row = [u8; 4];
const ID: Row = [0, 1, 2, 3];
fn compose(f: Row, g: Row) -> Row {
    g.map(|x| f[x as usize])
}
fn inverse(f: Row) -> Row {
    let mut out = [0; 4];
    for (x, y) in f.into_iter().enumerate() {
        out[y as usize] = x as u8;
    }
    out
}

fn invertible(mut f: Row) -> bool {
    f.sort();
    f == ID
}
// A learned observation can preserve more than one possible state. Compile
// the relation into four write masks, including impossible symbols.
fn support(f: Row) -> Row {
    let mut allowed = [0; 4];
    for (value, label) in f.into_iter().enumerate() {
        allowed[label as usize] |= 1 << value;
    }
    allowed
}

// The four raw fields are the three digits and the output channel.
// Which fields specify an address is inferred separately for storage and
// observation. A projection's entries need not be distinct.
fn addr(mask: u8, x: u8, axis: usize) -> usize {
    let [a, b, c] = digits(x);
    [a, b, c, axis as u8]
        .into_iter()
        .enumerate()
        .fold(0, |i, (j, v)| {
            if mask & (1 << j) == 0 {
                i
            } else {
                i * (if j == 3 { 3 } else { 4 }) + v as usize
            }
        })
}
fn width(mask: u8) -> usize {
    addr(mask, 63, 2) + 1
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Channel {
    pub read: Row,
    pub write: Row,
}
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Representation {
    pub(super) store_fields: u8,
    pub(super) sensor_fields: u8,
    pub(super) slots: usize,
    pub(super) route: Vec<usize>,
    pub(super) channels: Vec<Channel>,
}
impl Representation {
    pub fn slots(&self) -> usize {
        self.slots
    }
    pub fn fields(&self) -> (u8, u8) {
        (self.store_fields, self.sensor_fields)
    }
    pub(super) fn cell(&self, x: u8, axis: usize) -> (usize, &Channel) {
        let slot = self.route[addr(self.store_fields, x, axis)];
        (slot, &self.channels[addr(self.sensor_fields, x, axis)])
    }
    pub(super) fn valid(&self) -> bool {
        if self.store_fields >= 16
            || self.sensor_fields >= 16
            || !(1..144).contains(&self.slots)
            || self.route.len() != width(self.store_fields)
            || self.channels.len() != width(self.sensor_fields)
            || self.route.iter().any(|&s| s >= self.slots)
        {
            return false;
        }
        let mut seen = vec![false; self.slots];
        for &s in &self.route {
            seen[s] = true;
        }
        seen.iter().all(|v| *v)
            && self
                .channels
                .iter()
                .all(|ch| ch.read.iter().all(|&v| v < 4) && ch.write == support(ch.read))
    }
    pub fn distinct_updates(&self) -> usize {
        self.channels
            .iter()
            .map(|c| c.write)
            .collect::<std::collections::BTreeSet<_>>()
            .len()
    }
    fn behavior(&self) -> Vec<(usize, Row)> {
        (0..64)
            .flat_map(|x| {
                (0..3).map(move |i| {
                    let (s, ch) = self.cell(x, i);
                    (s, ch.read)
                })
            })
            .collect()
    }
}

#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Search {
    pub sheets: usize,
    pub unsupported_cells: usize,
    pub partial_cells: usize,
    pub distinct_histories: usize,
    pub variables: usize,
    pub usable_routes: usize,
    pub factorizations: usize,
    pub inconsistent_cycles: usize,
    pub disconnected: usize,
    pub ambiguous: bool,
}
struct Cell {
    x: u8,
    axis: usize,
    slot: usize,
    labels: Row,
}

fn route(mask: u8, cells: &[Cell]) -> Option<Vec<usize>> {
    let mut entries = vec![None; width(mask)];
    for c in cells {
        let e = &mut entries[addr(mask, c.x, c.axis)];
        if e.is_some_and(|v| v != c.slot) {
            return None;
        }
        *e = Some(c.slot)
    }
    entries.into_iter().collect()
}

// A slot has an arbitrary local alphabet, named in order of first
// occurrence. An edge records the observed label of each local class.
// Solve read[channel] o rename[slot] = edge. An inconsistent cycle rules
// out the candidate. Never align disconnected components by accident.
fn align(
    mask: u8,
    cells: &[Cell],
    slots: usize,
    layout: u8,
    route: &[usize],
    log: &mut Search,
) -> Option<Vec<Channel>> {
    let n = width(mask);
    let mut rename = vec![None; slots];
    let mut read = vec![None; n];
    let mut components = vec![None; slots + n];
    for root in 0..slots {
        if rename[root].is_some() {
            continue;
        }
        rename[root] = Some(ID);
        components[root] = Some(root);
        loop {
            let mut progress = false;
            for c in cells {
                if !invertible(c.labels) {
                    continue;
                }
                let d = addr(mask, c.x, c.axis);
                match (rename[c.slot], read[d]) {
                    (None, None) => {}
                    (Some(g), None) => {
                        read[d] = Some(compose(c.labels, inverse(g)));
                        components[slots + d] = components[c.slot];
                        progress = true;
                    }
                    (None, Some(f)) => {
                        rename[c.slot] = Some(compose(inverse(f), c.labels));
                        components[c.slot] = components[slots + d];
                        progress = true;
                    }
                    (Some(g), Some(f)) => {
                        if compose(f, g) != c.labels {
                            log.inconsistent_cycles += 1;
                            return None;
                        }
                    }
                }
            }
            if !progress {
                break;
            }
        }
    }
    // Partial observations constrain a slot but do not determine its
    // naming. Never invert them to align two unrelated components.
    for c in cells.iter().filter(|c| !invertible(c.labels)) {
        let d = addr(mask, c.x, c.axis);
        let f = compose(c.labels, inverse(rename[c.slot]?));
        if read[d].is_some_and(|old| old != f)
            || components[slots + d].is_some() && components[slots + d] != components[c.slot]
        {
            log.inconsistent_cycles += 1;
            return None;
        }
        read[d] = Some(f);
        components[slots + d] = components[c.slot];
    }
    for x in (0..64).filter(|&x| !public(x)) {
        for axis in 0..3 {
            let s = route[addr(layout, x, axis)];
            let d = addr(mask, x, axis);
            if components[s] != components[slots + d] {
                log.disconnected += 1;
                return None;
            }
        }
    }
    read.into_iter()
        .map(|v| {
            v.map(|read| Channel {
                read,
                write: support(read),
            })
        })
        .collect()
}

pub(super) fn infer(sheets: &[&Sheet]) -> (Search, Option<Representation>) {
    let mut log = Search {
        sheets: sheets.len(),
        ..Default::default()
    };
    if sheets.is_empty() {
        return (log, None);
    }
    let mut groups = BTreeMap::new();
    let mut histories = std::collections::BTreeSet::new();
    let mut cells = vec![];
    let mut partial = vec![];
    for x in (0..64).filter(|&x| public(x)) {
        for axis in 0..3 {
            let Some(values) = sheets
                .iter()
                .map(|t| t.get(&x).map(|v| v[axis]))
                .collect::<Option<Vec<_>>>()
            else {
                log.unsupported_cells += 1;
                continue;
            };
            let (signature, labels) = partition(&values);
            histories.insert(values.clone());
            let Ok(labels) = Row::try_from(labels) else {
                partial.push((x, axis, values));
                continue;
            };
            let id = groups.len();
            let slot = *groups.entry(signature).or_insert(id);
            cells.push(Cell {
                x,
                axis,
                slot,
                labels,
            });
        }
    }
    // A coarser sensor must be explained by exactly one witnessed fine
    // variable. Infer its response for all four values from the histories.
    for (x, axis, values) in partial {
        let mut options = groups.iter().filter_map(|(history, &slot)| {
            let mut labels = [None; 4];
            for (&v, &y) in history.iter().zip(&values) {
                let e = &mut labels[v as usize];
                if e.is_some_and(|old| old != y) {
                    return None;
                }
                *e = Some(y);
            }
            Some(Cell {
                x,
                axis,
                slot,
                labels: labels.map(|l| l.expect("fully observed variable")),
            })
        });
        if let Some(cell) = options.next()
            && options.next().is_none()
        {
            cells.push(cell);
            log.partial_cells += 1;
        } else {
            log.unsupported_cells += 1;
        }
    }
    let slots = groups.len();
    log.variables = slots;
    log.distinct_histories = histories.len();
    if log.unsupported_cells != 0 || slots >= cells.len() {
        return (log, None);
    }
    let mut candidates = vec![];
    for store_fields in 0..16 {
        let Some(route) = route(store_fields, &cells) else {
            continue;
        };
        log.usable_routes += 1;
        for sensor_fields in 0..16 {
            let Some(channels) =
                align(sensor_fields, &cells, slots, store_fields, &route, &mut log)
            else {
                continue;
            };
            log.factorizations += 1;
            let size = route.len() + channels.len() * 4;
            candidates.push((
                size,
                Representation {
                    store_fields,
                    sensor_fields,
                    slots,
                    route: route.clone(),
                    channels,
                },
            ));
        }
    }
    candidates.sort_by_key(|c| c.0);
    let Some((best, rep)) = candidates.first() else {
        return (log, None);
    };
    // Require agreement on every unseen address among equally compact
    // descriptions. The gauge of each connected component is canonical.
    if candidates
        .iter()
        .skip(1)
        .take_while(|(size, _)| size == best)
        .any(|(_, other)| other.behavior() != rep.behavior())
    {
        log.ambiguous = true;
        return (log, None);
    }
    (log, Some(rep.clone()))
}
