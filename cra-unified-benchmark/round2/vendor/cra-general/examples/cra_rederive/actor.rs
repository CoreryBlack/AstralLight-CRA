//! Blind actor. Only the number of ports, its own paths and resource bills cross this boundary.
//! No routing tables, target responses, output comparisons or catalog of equivalences.
use super::{SplitMix64, pick};
use serde::{Deserialize, Serialize};

pub(super) const WIDTH: usize = 12;
pub(super) const SLOTS: usize = 256;
pub(super) type Route = Vec<usize>;

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
pub(super) struct History {
    pub ports: usize,
    pub current: Route,
    pub used: Vec<Route>,
}
impl History {
    pub fn new(ports: usize) -> Self {
        Self {
            ports,
            current: vec![ports - 1],
            used: vec![],
        }
    }
    pub fn advance(&mut self, run: &Run) {
        for a in &run.offers {
            let path = if a.license {
                self.ports += 1;
                vec![self.ports - 1]
            } else {
                a.route.clone()
            };
            self.current = path.clone();
            self.used.push(path);
        }
    }
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Mode {
    Active,
    Recall,
    Random,
    Flat,
    Unguided,
}
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
pub(super) struct Choice {
    pub initial: u16,
    pub route: Route,
    pub bill: u16,
    pub license: bool,
    pub trials: usize,
    pub calls: usize,
    pub found: usize,
}
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
pub(super) struct Run {
    pub offers: Vec<Choice>,
    pub unused: usize,
}
struct Attempt {
    route: Route,
    bill: u16,
}
fn recall(h: &History, r: &mut SplitMix64) -> Route {
    let i = pick(r, h.ports + h.used.len());
    if i < h.ports {
        vec![i]
    } else {
        h.used[i - h.ports].clone()
    }
}
fn propose(h: &History, pool: &[Attempt], r: &mut SplitMix64, mode: Mode) -> Route {
    let action = pick(r, 4);
    if mode == Mode::Recall || (mode != Mode::Random && action == 0) {
        return recall(h, r);
    }
    if mode == Mode::Random || action == 1 {
        return (0..1 + pick(r, WIDTH)).map(|_| pick(r, h.ports)).collect();
    }
    let mut parent = pick(r, pool.len());
    for _ in 0..5 {
        let i = pick(r, pool.len());
        if mode != Mode::Unguided && pool[i].bill < pool[parent].bill {
            parent = i;
        }
    }
    let mut path = pool[parent].route.clone();
    let pos = pick(r, path.len());
    let op = pick(r, h.ports);
    match pick(r, 5) {
        0 => path[pos] = op,
        1 if path.len() > 1 => {
            path.remove(pos);
        }
        2 => {
            let j = pick(r, path.len());
            path.swap(pos, j);
        }
        3 => path.extend(recall(h, r)),
        _ => {
            let j = pick(r, path.len() + 1);
            path.insert(j, op);
        }
    }
    path.truncate(WIDTH);
    path
}

// Each outstanding cost unit competes for a slot. A slot executes a padded
// straight-line program. The actor can leave unused slots on the table.
pub(super) fn deliberate(
    h: &History,
    prices: &[u16],
    seed: u64,
    mode: Mode,
    simulate: impl FnMut(usize, &[usize]) -> u16,
) -> Run {
    with_budget(h, prices, seed, mode, SLOTS, simulate)
}
pub(super) fn with_budget(
    h: &History,
    prices: &[u16],
    seed: u64,
    mode: Mode,
    slots: usize,
    mut simulate: impl FnMut(usize, &[usize]) -> u16,
) -> Run {
    let mut rng = SplitMix64::new(seed);
    let mut attempts: Vec<Vec<Attempt>> = vec![];
    let mut offers: Vec<_> = (0..prices.len())
        .map(|i| {
            let bill = simulate(i, &h.current);
            attempts.push(vec![Attempt {
                route: h.current.clone(),
                bill,
            }]);
            Choice {
                initial: bill,
                route: h.current.clone(),
                bill,
                license: false,
                trials: 0,
                calls: h.current.len(),
                found: 0,
            }
        })
        .collect();
    let mut unused = prices.len() * slots;
    for t in 0..prices.len() * slots {
        let load = offers.iter().map(|c| c.bill as usize).sum();
        let i = if mode == Mode::Flat {
            t % prices.len()
        } else if load == 0 {
            break;
        } else {
            let mut ticket = pick(&mut rng, load);
            offers
                .iter()
                .position(|c| {
                    if ticket < c.bill as usize {
                        true
                    } else {
                        ticket -= c.bill as usize;
                        false
                    }
                })
                .unwrap()
        };
        unused -= 1;
        let route = propose(h, &attempts[i], &mut rng, mode);
        let bill = simulate(i, &route);
        let c = &mut offers[i];
        c.trials += 1;
        c.calls += route.len();
        if bill < c.bill {
            c.bill = bill;
            c.route.clone_from(&route);
            c.found = c.trials;
        }
        attempts[i].push(Attempt { route, bill });
    }
    for (c, &price) in offers.iter_mut().zip(prices) {
        // Ordinary price competition. A tie keeps the incumbent.
        c.license = price < c.bill;
    }
    Run { offers, unused }
}
