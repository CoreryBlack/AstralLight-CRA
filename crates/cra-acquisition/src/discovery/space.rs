//! Every view groups the 64 inputs by a tuple of raw or invented features.
//! One conflicting pair invalidates a view for that output. No operator IDs,
//! examples, teacher programs or prescribed sequence of repairs enter here.
use super::library::{CELLS, Feature, Library, NODES, partition};
use super::{latent, library::Binding};
use crate::language::{ORDERS, digits};
use std::borrow::Cow;
use std::collections::{BTreeMap, BTreeSet};

const MAX_FEATURES: usize = 24;
const MAX_VIEWS: usize = 2048;

#[derive(Clone)]
pub(super) struct View {
    pub latent: Option<[u8; 16]>,
    pub args: Vec<Feature>,
    pub shape: Vec<u8>,
    pub index: [u8; 64],
    pub cost: usize,
    pub cells: usize,
}

impl View {
    pub fn compile(&self, memory: &mut Library, outputs: &[u8]) -> Binding {
        if let Some(groups) = self.latent {
            let inner = memory.bind(&self.args[..2], &[4, 4], &groups);
            // Canonicalization may have renamed the intermediate classes.
            let remapped: Vec<_> = inner
                .labels
                .iter()
                .flat_map(|&v| {
                    let pos = 4 * v as usize;
                    outputs[pos..pos + 4].iter().copied()
                })
                .collect();
            memory.bind(&[inner.key, self.args[2].clone()], &self.shape, &remapped)
        } else {
            memory.bind(&self.args, &self.shape, outputs)
        }
    }
    pub fn reused(&self) -> bool {
        self.args.iter().any(|a| matches!(a, Feature::Call { .. }))
    }
}

pub(super) struct Space {
    invent: bool,
    pub views: Vec<View>,
    pub truncated: bool,
}

// A new concept becomes an input to the next search. Try the same
// expression under all coordinate bindings, without its old output names.
fn collect(f: &Feature, all: &mut BTreeSet<Feature>, include_inner: bool) {
    if let Feature::Call { args, .. } = f {
        if include_inner {
            for arg in args {
                collect(arg, all, true)
            }
        }
        for order in ORDERS {
            all.insert(f.rebind(order));
        }
    }
}

struct Column {
    key: Feature,
    width: u8,
    values: [u8; 64],
}

fn extend(columns: &[Column], view: View, out: &mut Vec<View>, limited: &mut bool) {
    let weight = view.cost - view.cells;
    for (i, col) in columns.iter().enumerate() {
        if out.len() >= MAX_VIEWS {
            *limited = true;
            break;
        }
        let cells = view.cells * col.width as usize;
        let nodes = weight + col.key.nodes();
        if cells > CELLS || nodes >= NODES {
            continue;
        }
        let mut seen = 0u64;
        let index = std::array::from_fn(|x| {
            let id = view.index[x] * col.width + col.values[x];
            seen |= 1u64 << id;
            id
        });
        // Exclude correlated tuples with unreachable entries. This also
        // avoids filling holes with fabricated observations.
        if seen.count_ones() as usize != cells {
            continue;
        }
        let mut args = view.args.clone();
        args.push(col.key.clone());
        let mut shape = view.shape.clone();
        shape.push(col.width);
        extend(
            &columns[i + 1..],
            View {
                latent: None,
                args,
                shape,
                index,
                cells,
                cost: cells + nodes,
            },
            out,
            limited,
        );
    }
    out.push(view);
}

impl Space {
    pub fn build(lib: &Library, policy: super::Policy) -> Self {
        let reuse = policy != super::Policy::Raw;
        let mut keys: BTreeSet<_> = (0..3).map(Feature::Axis).collect();
        if reuse {
            for b in lib.chapters.iter().flat_map(|book| book.values().flatten()) {
                collect(&b.key, &mut keys, policy != super::Policy::Roots);
            }
        }
        let mut ordered: Vec<_> = keys.into_iter().collect();
        ordered.sort_by_key(Feature::nodes);
        let mut columns = vec![];
        let mut truncated = false;
        let mut signatures = BTreeSet::new();
        for key in ordered {
            let values = std::array::from_fn(|x| key.eval(lib, digits(x as u8)));
            let (classes, labels) = partition(&values);
            if labels.len() < 2 || !signatures.insert(classes) {
                continue;
            }
            if columns.len() == MAX_FEATURES {
                truncated = true;
                break;
            }
            columns.push(Column {
                key,
                width: labels.len() as u8,
                values,
            });
        }
        let mut views = vec![];
        extend(
            &columns,
            View {
                latent: None,
                args: vec![],
                shape: vec![],
                cost: 1,
                index: [0; 64],
                cells: 1,
            },
            &mut views,
            &mut truncated,
        );
        views.sort_by_key(|v| v.cost);
        // If two tuples always induce the same partition, only their
        // cheapest representative can affect fitting or disagreement.
        let mut unique = BTreeSet::new();
        views.retain(|v| unique.insert(partition(&v.index).0));
        Self {
            views,
            truncated,
            invent: reuse,
        }
    }
    pub fn fit(&self, samples: &BTreeMap<u8, [u8; 3]>, axis: usize) -> Front<'_> {
        let mut fits = vec![];
        'view: for view in &self.views {
            let mut outputs = [None; CELLS];
            for (&x, y) in samples {
                let i = view.index[x as usize] as usize;
                if outputs[i].is_some_and(|v| v != y[axis]) {
                    continue 'view;
                }
                outputs[i] = Some(y[axis]);
            }
            fits.push(Fit {
                view: Cow::Borrowed(view),
                outputs,
            });
        }
        let mut work = latent::Work::default();
        if fits.is_empty() && self.invent {
            fits = latent::invent(samples, axis, &mut work);
        }
        let top = fits
            .iter()
            .take_while(|f| f.view.cost == fits[0].view.cost)
            .count();
        Front { fits, top, work }
    }
}

pub(super) struct Fit<'a> {
    pub view: Cow<'a, View>,
    pub outputs: [Option<u8>; CELLS],
}

impl Fit<'_> {
    /// If nearby cells usually have a different label, test whether the
    /// observed exception survives a change to an omitted input.
    pub fn contrast(&self, x: u8) -> usize {
        // Need a fixed context as well as a varying coordinate. For
        // a unary map this would simply reward globally rare labels.
        if self.view.shape.len() < 2 {
            return 0;
        }
        let index = self.view.index[x as usize] as usize;
        let mut stride = 1;
        let mut changes = 0;
        for &width in self.view.shape.iter().rev() {
            let width = width as usize;
            let start = index - (index / stride % width) * stride;
            for i in 0..width {
                let other = self.outputs[start + i * stride];
                changes += usize::from(other.is_some() && other != self.outputs[index]);
            }
            stride *= width;
        }
        changes
    }
    pub fn predict(&self, x: u8) -> Option<u8> {
        self.outputs[self.view.index[x as usize] as usize]
    }
    pub fn complete(&self) -> Option<Vec<u8>> {
        self.outputs[..self.view.cells].iter().copied().collect()
    }
}

pub(super) struct Front<'a> {
    pub work: latent::Work,
    pub fits: Vec<Fit<'a>>,
    pub top: usize,
}

impl Front<'_> {
    pub fn unresolved(&self, x: u8) -> bool {
        let Some(answer) = self.fits.first().and_then(|f| f.predict(x)) else {
            return true;
        };
        self.fits[1..self.top]
            .iter()
            .any(|f| f.predict(x) != Some(answer))
    }
    /// Unique behaviour, even on unqueryable inputs. Ties between distinct
    /// complete explanations cannot be settled using the certificate.
    pub fn settled(&self) -> bool {
        !self.work.sampled && (0..64).all(|x| !self.unresolved(x))
    }

    // Gini disagreement of predictions, treating an uncovered cell as
    // uniform over the four possible labels. Scaled integer for exact ties.
    pub fn uncertainty(&self, x: u8) -> u64 {
        if self.top == 0 {
            return 0;
        }
        let mut mass = [0u64; 4];
        for f in &self.fits[..self.top] {
            if let Some(y) = f.predict(x) {
                mass[y as usize] += 4
            } else {
                for m in &mut mass {
                    *m += 1
                }
            }
        }
        let total = (4 * self.top as u64).pow(2);
        (10_000 * (total - mass.iter().map(|v| v * v).sum::<u64>()) / total)
            .max(u64::from(self.work.sampled))
    }

    // Look for a distinguishable alternative, including more expensive
    // projections. No extra labels are revealed until ask() is called.
    pub fn dissent(&self, x: u8) -> u64 {
        let Some(first) = self.fits.first() else {
            return 0;
        };
        let prediction = first.predict(x);
        self.fits[self.top..]
            .iter()
            .map(|alt| {
                let impact = match alt.predict(x) {
                    None => 3,
                    Some(v) if Some(v) != prediction => 4,
                    _ => 0,
                };
                impact * 100 / (alt.view.cost as u64)
            })
            .sum()
    }
}
