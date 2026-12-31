//! CRA-D. Can old executable memories substitute for an opaque new service?
//! Run at repository root with research/cra-v5/replay-rederive.sh.
use cra_general::rng::SplitMix64;
use serde::{Deserialize, Serialize};
use std::{fs, io::Write, path::Path};
#[path = "cra_rederive/actor.rs"]
mod actor;
#[path = "cra_rederive/arithmetic.rs"]
mod arithmetic;
const BUDGETS: [usize; 5] = [16, 64, actor::SLOTS, 1024, 4096];
#[path = "cra_rederive/audit.rs"]
mod audit;
use actor::{History, Mode, Run, deliberate};
const PEOPLE: [usize; 3] = [11, 23, 37];
const ORDERS: usize = 32;
const N: usize = 12;
const ROUNDS: usize = 3;
const SHIFTS: usize = 4;
const PRICE: u16 = 1;
const OLD: &str = concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/../../experiments/verification/cra-d-reach/paired-v1"
);
type Map = [u8; 8];
const ID: Map = [0, 1, 2, 3, 4, 5, 6, 7];
fn pick(r: &mut SplitMix64, n: usize) -> usize {
    (r.next_u64() % n as u64) as usize
}
fn shuffle<T>(x: &mut [T], r: &mut SplitMix64) {
    for i in 1..x.len() {
        x.swap(i, pick(r, i + 1));
    }
}
fn save(dir: &Path, file: &str, v: &impl Serialize) {
    fs::File::create_new(dir.join(file))
        .unwrap()
        .write_all(&serde_json::to_vec(v).unwrap())
        .unwrap()
}
fn read<T: serde::de::DeserializeOwned>(dir: &Path, file: &str) -> T {
    serde_json::from_slice(&fs::read(dir.join(file)).unwrap()).unwrap()
}
// Only the executable graph is deserialized, not its source, scores or search history.
#[derive(Deserialize)]
struct Unit {
    graph: [u8; 12],
    ports: [u8; 3],
    write: usize,
}
impl Unit {
    fn table(&self) -> Map {
        ID.map(|s| {
            let mut reg = [s & 1, s >> 1 & 1, s >> 2, 0, 0, 0, 0];
            for (i, g) in self.graph.chunks_exact(3).enumerate() {
                let (a, b) = (reg[g[1] as usize], reg[g[2] as usize]);
                reg[i + 3] = [a ^ b, a & b, a | b][self.ports[g[0] as usize] as usize];
            }
            reg[self.write] = reg[6];
            reg[0] + 2 * reg[1] + 4 * reg[2]
        })
    }
}
fn books(m: usize) -> Vec<Vec<Map>> {
    let archive: Vec<[Vec<Unit>; 3]> = read(Path::new(OLD), &format!("books-{m}.json"));
    assert_eq!(archive.len(), ORDERS);
    archive
        .into_iter()
        .map(|[_, book, _]| {
            assert_eq!(book.len(), 8);
            book.iter().map(Unit::table).collect()
        })
        .collect()
}
fn execute(lib: &[Map], path: &[usize]) -> Map {
    path.iter().fold(ID, |f, &j| f.map(|s| lib[j][s as usize]))
}

// Each item has multiple acceptable destinations on each shift. The service
// is a feasible assignment. The world returns only total outsourcing cost.
#[derive(Clone, Debug, PartialEq, Eq)]
struct Market {
    masks: [Map; SHIFTS],
}
impl Market {
    fn new(goal: Map, seed: u64) -> Self {
        let mut rng = SplitMix64::new(seed);
        let masks = std::array::from_fn(|_| {
            goal.map(|d| {
                let mut choices = ID;
                choices.swap(d as usize, 7);
                shuffle(&mut choices[..7], &mut rng);
                (1 << d) | (1 << choices[0]) | (1 << choices[1]) | (1 << choices[2])
            })
        });
        Self { masks }
    }
    fn bill(&self, delivered: Map) -> u16 {
        self.masks
            .iter()
            .map(|shift| {
                shift
                    .iter()
                    .zip(delivered)
                    .filter(|(m, d)| **m & (1u8 << d) == 0)
                    .count() as u16
            })
            .sum()
    }
}
fn mix(lib: &[Map], r: &mut SplitMix64, length: usize) -> Map {
    let path: Vec<_> = (0..length).map(|_| pick(r, lib.len())).collect();
    execute(lib, &path)
}
fn stream(original: &[Map], seed: u64) -> [[Map; N]; ROUNDS] {
    let mut r = SplitMix64::new(seed);
    let mut first = std::array::from_fn(|i| match i {
        0..4 => original[pick(&mut r, original.len())],
        4..10 => mix(original, &mut r, i - 2),
        _ => {
            // A change to the formerly fixed state. No class or marker
            // is supplied to the actor. Independent reachability is audited later.
            let mut table = mix(original, &mut r, 3);
            table.swap(0, 1 + pick(&mut r, 7));
            table
        }
    });
    let mut next = std::array::from_fn(|i| match i {
        0..3 => original[pick(&mut r, original.len())],
        3..6 => mix(original, &mut r, i + 1),
        _ => {
            let mut table = mix(original, &mut r, i - 4);
            table.swap(0, 1 + pick(&mut r, 7));
            table
        }
    });
    shuffle(&mut first, &mut r);
    shuffle(&mut next, &mut r);
    let mut revisit = first;
    shuffle(&mut revisit, &mut r);
    [first, next, revisit]
}
fn markets(goals: &[Map], seed: u64) -> Vec<Market> {
    let mut r = SplitMix64::new(seed);
    goals
        .iter()
        .map(|&f| Market::new(f, r.next_u64()))
        .collect()
}
fn decision(h: &History, lib: &[Map], markets: &[Market], key: u64, mode: Mode) -> Run {
    assert_eq!(lib.len(), h.ports);
    deliberate(h, &vec![PRICE; markets.len()], key, mode, |i, p| {
        markets[i].bill(execute(lib, p))
    })
}
fn install(lib: &mut Vec<Map>, h: &mut History, run: &Run, goals: &[Map]) {
    for (c, &u) in run.offers.iter().zip(goals) {
        if c.license {
            lib.push(u);
        }
    }
    h.advance(run);
    assert_eq!(lib.len(), h.ports);
}
#[derive(Deserialize, Serialize, Clone, Debug, PartialEq, Eq)]
struct Batch {
    market_seed: u64,
    key: u64,
    active: Run,
    curve: [Run; 5],
    recall: Run,
    random: Run,
    flat: Run,
    unguided: Run,
    prior: Option<Run>,
}
#[derive(Deserialize, Serialize, Debug, PartialEq, Eq)]
struct Life {
    twins: Twins,
    seed: u64,
    batches: Vec<Batch>,
    aliases: Vec<Run>,
    retained: Vec<Map>,
}
// The same transport contract can be satisfied by two different services.
// No label, destination or acceptance mask is visible to the decision maker.
#[derive(Serialize, Deserialize, Debug, PartialEq, Eq)]
struct Twins {
    shared: Run,
    later: Run,
}
fn twin_contracts(original: &[Map], seed: u64) -> ([Map; 2], Vec<Market>, Vec<Market>) {
    let mut rng = SplitMix64::new(seed ^ 0x68ee);
    let old = mix(original, &mut rng, 3);
    let mut new = old;
    new.swap(0, 1 + pick(&mut rng, 7));
    let mut common = Market::new(old, rng.next_u64());
    for mask in &mut common.masks {
        for (i, z) in mask.iter_mut().enumerate() {
            *z |= 1 << new[i];
            if z.count_ones() > 4 {
                let drop = (*z & !(1 << old[i]) & !(1 << new[i])).trailing_zeros();
                *z &= !(1 << drop);
            }
        }
    }
    let later = markets(&[old, new], rng.next_u64());
    ([old, new], vec![common], later)
}
fn twins(original: &[Map], seed: u64) -> Twins {
    let (_, shared, later) = twin_contracts(original, seed);
    let h = History::new(original.len());
    // Independent, paired calls with the same history, prices and coins.
    let pair = |a: &Market, b: &Market| {
        let run = |j: &Market| decision(&h, original, std::slice::from_ref(j), seed, Mode::Active);
        let x = run(a);
        let y = run(b);
        Run {
            offers: vec![x.offers[0].clone(), y.offers[0].clone()],
            unused: x.unused + y.unused,
        }
    };
    Twins {
        shared: pair(&shared[0], &shared[0]),
        later: pair(&later[0], &later[1]),
    }
}
fn life(original: &[Map], seed: u64) -> Life {
    let mut r = SplitMix64::new(seed ^ 0xd321);
    let mut lib = original.to_vec();
    let mut history = History::new(lib.len());
    let mut batches = vec![];
    let mut prior = None;
    for goals in stream(original, seed) {
        let market_seed = r.next_u64();
        let key = r.next_u64();
        let jobs = markets(&goals, market_seed);
        let run = |mode| decision(&history, &lib, &jobs, key, mode);
        let b = Batch {
            market_seed,
            key,
            active: run(Mode::Active),
            curve: BUDGETS.map(|slots| {
                actor::with_budget(&history, &[PRICE; N], key, Mode::Active, slots, |i, p| {
                    jobs[i].bill(execute(&lib, p))
                })
            }),
            recall: run(Mode::Recall),
            random: run(Mode::Random),
            flat: run(Mode::Flat),
            unguided: run(Mode::Unguided),
            prior: prior
                .as_ref()
                .map(|(h, l): &(History, Vec<Map>)| decision(h, l, &jobs, key, Mode::Active)),
        };
        prior = Some((history.clone(), lib.clone()));
        install(&mut lib, &mut history, &b.active, &goals);
        batches.push(b);
    }
    // The same 4 pre-write snapshots and duplicated offers as the previous control.
    let aliases = (4..8)
        .map(|n| {
            let jobs = markets(&original[..4], r.next_u64());
            decision(
                &History::new(n),
                &original[..n],
                &jobs,
                r.next_u64(),
                Mode::Active,
            )
        })
        .collect();
    Life {
        seed,
        batches,
        aliases,
        retained: lib,
        twins: twins(original, seed),
    }
}
fn main() {
    let args: Vec<_> = std::env::args().collect();
    let d = Path::new(&args[2]);
    match args[1].as_str() {
        "record" => {
            arithmetic::record(d);
            for m in PEOPLE {
                let rows: Vec<_> = books(m)
                    .iter()
                    .enumerate()
                    .map(|(i, b)| life(b, 0xab1310 + m as u64 * 1024 + i as u64))
                    .collect();
                save(d, &format!("life-{m}.json"), &rows);
            }
        }
        "score" => audit::score(d),
        _ => panic!("record|score dir"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn frozen_graphs_preserve_each_bit_column() {
        for m in PEOPLE {
            for b in books(m) {
                for f in b {
                    let mut sorted = f;
                    sorted.sort_unstable();
                    assert_eq!(sorted, ID);
                    assert_eq!(f[0], 0);
                }
            }
        }
    }
    #[test]
    fn service_bill_does_not_test_identity() {
        let original = books(23).remove(0);
        let (pair, common, _) = twin_contracts(&original, 75);
        assert_ne!(pair[0], pair[1]);
        for f in pair {
            assert_eq!(common[0].bill(f), 0);
        }
        for a in common[0].masks.iter().flatten() {
            assert_eq!(a.count_ones(), 4);
        }
        let t = twins(&original, 75);
        assert_eq!(t.shared.offers[0], t.shared.offers[1]);
    }
    #[test]
    fn zero_bill_keeps_attention_idle() {
        let h = History::new(5);
        let r = deliberate(&h, &[1; 3], 14, Mode::Active, |_, _| 0);
        assert_eq!(r.unused, actor::SLOTS * 3);
        assert!(r.offers.iter().all(|c| !c.license && c.route == h.current));
    }
    #[test]
    fn ports_do_not_leak_before_purchase() {
        let lib = books(11).remove(0);
        let mut h = History::new(lib.len());
        let mut b = lib.clone();
        let r = deliberate(&h, &[1; 2], 9, Mode::Active, |i, p| {
            assert!(p.len() <= actor::WIDTH && p.iter().all(|&j| j < lib.len()));
            [0, 3][i]
        });
        assert_eq!(r.offers[0].trials, 0);
        assert_eq!(r.offers[1].trials, actor::SLOTS * 2);
        assert!(h.used.is_empty());
        install(&mut b, &mut h, &r, &[ID, ID]);
        assert_eq!(h.ports, lib.len() + 1);
        assert_eq!(h.used, vec![vec![lib.len() - 1], vec![lib.len()]]);
    }
    #[test]
    fn budget_sweep_uses_the_same_prefix() {
        let mut paths = vec![];
        let mut run = |n| {
            let mut log = vec![];
            actor::with_budget(&History::new(6), &[1; 3], 9, Mode::Active, n, |i, p| {
                log.push((i, p.to_vec()));
                (p.len() + i) as u16
            });
            paths.push(log);
        };
        run(16);
        run(64);
        assert!(paths[1].starts_with(&paths[0]));
    }
    #[test]
    fn aliases_never_change_the_live_book() {
        let lib = books(37).remove(0);
        let l = life(&lib, 441);
        let n: usize = l
            .batches
            .iter()
            .flat_map(|b| &b.active.offers)
            .filter(|c| c.license)
            .count();
        assert_eq!(l.retained.len(), lib.len() + n);
        assert_eq!(l.retained[..lib.len()], lib);
        assert_eq!(l, life(&lib, 441));
    }
}
