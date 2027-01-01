//! Categorical response graph induction. Only symbol equality and empirical
//! responses enter this module. No token is given a numeric or operator meaning.
use super::*;
pub(super) type Ports = [usize; 2];
pub(super) type Key = [u8; 2];
pub(super) type Fact = ([u8; Q], [u8; Y]);
pub(super) fn key(x: &[u8; Q], a: Ports) -> Key {
    [x[a[0]], x[a[1]]]
}
pub(super) fn group(rows: &[Fact]) -> Option<usize> {
    (0..Q)
        .filter_map(|p| {
            let mut seen = 0u32;
            for (x, _) in rows {
                seen |= 1u32 << x[p]
            }
            let n = seen.count_ones();
            (n > 1).then_some((n, p))
        })
        .min()
        .map(|(_, p)| p)
}
// Source proposals compete on conditional impurity. Distinct-port allocation
// is a second hypothesis, evaluated separately from unrestricted reuse.
pub(super) fn sources(rows: &[Fact], unique: bool) -> Vec<Ports> {
    let mut used = [false; Q];
    let mut path = vec![];
    let mut observed = [false; V * V];
    for t in 0..Y {
        let mut best = None;
        for i in 0..Q {
            for j in i + 1..Q {
                if unique && (used[i] || used[j]) {
                    continue;
                }
                let mut counts = [[0u32; V]; V * V];
                for (x, y) in rows {
                    counts[x[i] as usize * V + x[j] as usize][y[t] as usize] += 1
                }
                let mut cost = 0.;
                let mut bins = 0;
                let mut fresh = 0;
                for (b, c) in counts.into_iter().enumerate() {
                    let n = c.iter().sum::<u32>();
                    if n > 0 {
                        bins += 1;
                        fresh += usize::from(!observed[b]);
                        cost += n as f64
                            - c.iter().map(|&m| (m as f64).powi(2)).sum::<f64>() / n as f64;
                    }
                }
                // Finite sample penalty. For equal empirical quality prefer compression.
                let rank = ((cost * 256.).round() as usize + bins * 24, fresh, i, j);
                if best.is_none_or(|old| rank < old) {
                    best = Some(rank)
                }
            }
        }
        let Some((_, _, i, j)) = best else { break };
        for (x, _) in rows {
            observed[x[i] as usize * V + x[j] as usize] = true;
        }
        path.push([i, j]);
        used[i] = true;
        used[j] = true;
    }
    path
}
#[derive(Default, Clone, Serialize, Deserialize)]
pub(super) struct Machine {
    pub addresses: Vec<Ports>,
    // learned graph edges (input pair, current class) -> (token, next class)
    pub(super) edges: BTreeMap<(Key, u16), (u8, u16)>,
    pub support: usize,
    pub wins: usize,
}
fn root(parent: &mut [usize], mut i: usize) -> usize {
    while parent[i] != i {
        parent[i] = parent[parent[i]];
        i = parent[i]
    }
    i
}
fn signature(x: Key, y: u8) -> usize {
    1 + (x[0] as usize * V + x[1] as usize) * V + y as usize
}
impl Machine {
    fn infer(rows: &[Fact], addr: &[Ports]) -> Option<Self> {
        // A prior local episode is provisionally its own state. Merge histories
        // with a common continuation witness, across output positions. Reject
        // an alias as soon as it requires two different outgoing symbols.
        let mut parent: Vec<_> = (0..=V * V * V).collect();
        let mut history = vec![None; parent.len()];
        for (x, y) in rows {
            let mut anchor = 0;
            for (t, &p) in addr.iter().enumerate() {
                let id = signature(key(x, p), y[t]);
                if let Some(v) = history[id] {
                    let a = root(&mut parent, anchor);
                    let b = root(&mut parent, v);
                    parent[a.max(b)] = a.min(b);
                } else {
                    history[id] = Some(anchor)
                }
                anchor = id;
            }
        }
        let mut edges = BTreeMap::new();
        for (x, y) in rows {
            let mut state = 0;
            for (t, &p) in addr.iter().enumerate() {
                let k = key(x, p);
                let next = root(&mut parent, signature(k, y[t])) as u16;
                if let Some(old) = edges.insert((k, state), (y[t], next))
                    && old.0 != y[t]
                {
                    return None;
                }
                state = next;
            }
        }
        Some(Self {
            addresses: addr.to_vec(),
            edges,
            support: 0,
            wins: 0,
        })
    }
    pub fn fit(rows: &[Fact], hold: &[Fact], tried: &mut usize) -> Self {
        let mut best = Self::default();
        if hold.len() < 16 || rows.len() < 64 {
            return best;
        }
        for unique in [true, false] {
            let a = sources(rows, unique);
            for len in (1..=a.len()).rev() {
                if len <= best.addresses.len() {
                    break;
                }
                *tried += 1;
                let Some(mut m) = Self::infer(rows, &a[..len]) else {
                    continue;
                };
                let mut wrong = 0;
                for (x, y) in hold {
                    if let Some(r) = m.route(x, len - 1, ModeX::Full) {
                        m.support += 1;
                        if r.value == y[len - 1] {
                            m.wins += 1
                        } else {
                            wrong += 1
                        }
                    }
                }
                if wrong == 0 && m.support * 4 >= hold.len() * 3 {
                    // Validate earlier nodes independently too.
                    if (0..len - 1).all(|t| {
                        hold.iter().all(|(x, y)| {
                            m.route(x, t, ModeX::Full).is_none_or(|v| v.value == y[t])
                        })
                    }) {
                        best = m;
                        break;
                    }
                }
            }
        }
        best
    }
    pub fn route(&self, x: &[u8; Q], t: usize, mode: ModeX) -> Option<Route> {
        self.addresses.get(t)?;
        let mut state = 0;
        for (i, &p) in self.addresses.iter().take(t + 1).enumerate() {
            let p = if mode == ModeX::Shuffle {
                [(p[0] + 1) % Q, (p[1] + 1) % Q]
            } else {
                p
            };
            if mode == ModeX::Reset {
                state = 0;
            }
            let (value, next) = *self.edges.get(&(key(x, p), state))?;
            if i == t {
                return Some(Route {
                    ports: p,
                    value,
                    state,
                });
            }
            state = next;
        }
        None
    }
    pub fn describe(&self) -> serde_json::Value {
        let active: std::collections::BTreeSet<_> = self.edges.keys().map(|k| k.1).collect();
        serde_json::json!({"addresses":self.addresses,"edges":self.edges.len(),"classes":active,"validation":[self.wins,self.support]})
    }
}
