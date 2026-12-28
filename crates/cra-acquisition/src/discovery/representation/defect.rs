//! Certificates for the empty-library hypothesis class. A raw projection
//! omits at least one input. In a latent cut, a colour is the intermediate
//! value assigned to a pair of inputs. Rows disagreeing in a shared context
//! must have different colours, regardless of how unobserved cells are filled.
use crate::{discovery::public, language::digits};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

type Samples = BTreeMap<u8, [u8; 3]>;
type Graph = [u16; 16];
const LIMIT: u32 = 50_000;

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Defect {
    pub axis: usize,
    // Indexed by the input coordinate serving as the context.
    cuts: [Cut; 3],
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Cut {
    same_row: [u8; 2],
    // Each edge is witnessed by two actual public input IDs.
    same_column: Vec<[u8; 2]>,
    search_nodes: u32,
}

fn valid(samples: &Samples) -> bool {
    samples
        .iter()
        .all(|(&x, y)| public(x) && y.iter().all(|&d| d < 4))
}

fn cell(x: u8, k: usize) -> (usize, u8) {
    let d = digits(x);
    ((4 * d[(k + 1) % 3] + d[(k + 2) % 3]) as usize, d[k])
}

fn link(graph: &mut Graph, a: usize, b: usize) -> bool {
    if a == b || graph[a] & (1 << b) != 0 {
        return false;
    }
    graph[a] |= 1 << b;
    graph[b] |= 1 << a;
    true
}

// Prefer a compact ten-edge certificate when one exists.
fn clique(graph: &Graph, mut options: u16, needed: u32) -> Option<u16> {
    if needed == 0 {
        return Some(0);
    }
    while options.count_ones() >= needed {
        let v = options.trailing_zeros() as usize;
        options &= options - 1;
        if let Some(rest) = clique(graph, options & graph[v], needed - 1) {
            return Some(rest | (1 << v));
        }
    }
    None
}

// None means the node budget was exhausted. Only Some(false) proves a
// contradiction. Branch on the row with the most forbidden colours first.
fn colourable(graph: &Graph, left: u16, classes: [u16; 4], visits: &mut u32) -> Option<bool> {
    if *visits >= LIMIT {
        return None;
    }
    *visits += 1;
    let Some(v) = (0usize..16)
        .filter(|&v| left & (1 << v) != 0)
        .max_by_key(|&v| {
            let saturation = classes.iter().filter(|&&c| c & graph[v] != 0).count();
            (saturation, (graph[v] & left).count_ones())
        })
    else {
        return Some(true);
    };
    for (i, &class) in classes.iter().enumerate() {
        if class & graph[v] != 0 {
            continue;
        }
        let mut next = classes;
        next[i] |= 1 << v;
        if colourable(graph, left & !(1 << v), next, visits)? {
            return Some(true);
        }
        // All unused colour names give equivalent continuations.
        if class == 0 {
            break;
        }
    }
    Some(false)
}

fn refute(graph: &Graph) -> Option<u32> {
    let vertices = graph.iter().fold(0u16, |set, &neighbours| set | neighbours);
    let mut visits = 0;
    (!colourable(graph, vertices, [0; 4], &mut visits)?).then_some(visits)
}

fn cut(samples: &Samples, axis: usize, k: usize) -> Option<Cut> {
    let mut graph = [0; 16];
    let mut same_row = None;
    let mut same_column = Vec::new();
    for (&x, y) in samples {
        let (a, i) = cell(x, k);
        for (&z, w) in samples.range(..x) {
            if w[axis] == y[axis] {
                continue;
            }
            let (b, j) = cell(z, k);
            if a == b {
                same_row.get_or_insert([z, x]);
            } else if i == j && link(&mut graph, a, b) {
                same_column.push([z, x]);
            }
        }
    }
    let same_row = same_row?;
    if let Some(core) = clique(&graph, u16::MAX, 5) {
        graph.fill(0);
        same_column.retain(|&[x, z]| {
            let (a, b) = (cell(x, k).0, cell(z, k).0);
            core & (1 << a) != 0 && core & (1 << b) != 0 && link(&mut graph, a, b)
        });
    }
    Some(Cut {
        same_row,
        same_column,
        search_nodes: refute(&graph)?,
    })
}

/// Failure to obtain a certificate says nothing about representability.
pub(super) fn witness(samples: &Samples) -> Option<Defect> {
    if !valid(samples) {
        return None;
    }
    (0..3).find_map(|axis| {
        Some(Defect {
            axis,
            cuts: [
                cut(samples, axis, 0)?,
                cut(samples, axis, 1)?,
                cut(samples, axis, 2)?,
            ],
        })
    })
}

impl Defect {
    /// Rebuild the three subgraphs only from the cited observations. A
    /// certificate remains valid when further public observations arrive.
    pub(super) fn verify(&self, samples: &Samples) -> bool {
        if self.axis >= 3 || !valid(samples) {
            return false;
        }
        let disagree = |x, z| {
            x < z
                && samples
                    .get(&x)
                    .zip(samples.get(&z))
                    .is_some_and(|(y, w)| y[self.axis] != w[self.axis])
        };
        self.cuts.iter().enumerate().all(|(k, cut)| {
            let [x, z] = cut.same_row;
            if !disagree(x, z) || cell(x, k).0 != cell(z, k).0 || cut.same_column.len() > 120 {
                return false;
            }
            let mut graph = [0; 16];
            for &[x, z] in &cut.same_column {
                if !disagree(x, z) {
                    return false;
                }
                let (a, i) = cell(x, k);
                let (b, j) = cell(z, k);
                if i != j || !link(&mut graph, a, b) {
                    return false;
                }
            }
            refute(&graph) == Some(cut.search_nodes)
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn data() -> Samples {
        (0..64)
            .filter(|&x| public(x))
            .map(|x| {
                let [a, b, c] = digits(x);
                (x, [a, (a * b + b * c + c * a) % 4, c])
            })
            .collect()
    }

    #[test]
    fn three_cuts_are_replayable_and_tamper_evident() {
        let mut s = data();
        let proof = witness(&s).unwrap();
        assert_eq!(proof.axis, 1);
        assert!(proof.verify(&s));
        assert!(proof.cuts.iter().all(|c| c.same_column.len() == 10));
        let json = serde_json::to_vec(&proof).unwrap();
        assert_eq!(serde_json::from_slice::<Defect>(&json).unwrap(), proof);
        let mut changed = proof.clone();
        changed.cuts[2].same_column.pop();
        assert!(!changed.verify(&s));
        changed = proof.clone();
        changed.cuts[1].same_row = [0, 1];
        assert!(!changed.verify(&s));
        s.remove(&proof.cuts[0].same_column[0][0]);
        assert!(!proof.verify(&s));
    }

    #[test]
    fn even_one_valid_cut_prevents_a_claim() {
        let mut s = data();
        for (&x, y) in &mut s {
            let [a, b, c] = digits(x);
            *y = [(a * b) % 4, (a + b * c) % 4, (a + b + c) % 4];
        }
        assert!(cut(&s, 1, 1).is_some());
        assert!(cut(&s, 1, 0).is_none());
        assert!(witness(&s).is_none());
        assert!(witness(&Samples::new()).is_none());
    }

    #[test]
    fn private_and_malformed_observations_invalidate_the_entire_input() {
        let proof = witness(&data()).unwrap();
        for (x, y) in [(0, [0; 3]), (64, [0; 3]), (1, [4; 3])] {
            let mut s = data();
            s.insert(x, y);
            assert!(witness(&s).is_none());
            assert!(!proof.verify(&s));
        }
    }

    #[test]
    fn five_colours_can_be_necessary_even_without_a_five_clique() {
        // Join a two-vertex clique to an odd cycle. Their colours cannot overlap.
        let mut g = [0; 16];
        link(&mut g, 5, 6);
        for i in 0..5 {
            link(&mut g, i, (i + 1) % 5);
            link(&mut g, i, 5);
            link(&mut g, i, 6);
        }
        assert!(clique(&g, u16::MAX, 5).is_none());
        assert!(refute(&g).is_some());
        let mut spent = LIMIT;
        assert_eq!(colourable(&g, 127, [0; 4], &mut spent), None);
        g[0] &= !(1 << 1);
        g[1] &= !1;
        assert!(refute(&g).is_none());
    }
}
