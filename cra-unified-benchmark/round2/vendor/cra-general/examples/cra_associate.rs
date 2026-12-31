//! Associative recall on the frozen cra_rederive task stream.
//! Keep the historical actor and executable baseline byte-for-byte unchanged.
use cra_general::rng::SplitMix64;
use serde::{Deserialize, Serialize};
use std::{fs, io::Write, path::Path};
#[path = "cra_rederive/actor.rs"]
mod actor;
#[path = "cra_associate/hnsw.rs"]
mod hnsw;
#[path = "cra_associate/score.rs"]
mod score;
use actor::{History, Mode, Route, Run};
use hnsw::{Cue, Index, K};
const PREFIX: usize = actor::SLOTS - K;
const ARCHIVE: &str = concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/../../experiments/verification/cra-d-rederive/paired-v1"
);
// Frozen wire protocol. The exact original decisions are replayed and checked
// for every snapshot before comparing any search arms.
const PEOPLE: [usize; 3] = [11, 23, 37];
const ORDERS: usize = 32;
const N: usize = 12;
const ROUNDS: usize = 3;
const SHIFTS: usize = 4;
const PRICE: u16 = 1;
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
fn install(lib: &mut Vec<Map>, h: &mut History, run: &Run, goals: &[Map]) {
    for (c, &u) in run.offers.iter().zip(goals) {
        if c.license {
            lib.push(u);
        }
    }
    h.advance(run);
    assert_eq!(lib.len(), h.ports);
}
#[derive(Deserialize)]
struct Frozen {
    seed: u64,
    batches: Vec<Snapshot>,
    retained: Vec<Map>,
}
#[derive(Deserialize)]
struct Snapshot {
    market_seed: u64,
    key: u64,
    active: Run,
}
fn frozen(m: usize) -> Vec<Frozen> {
    read(Path::new(ARCHIVE), &format!("life-{m}.json"))
}
#[derive(Serialize, Deserialize, Default, Clone, Debug, PartialEq, Eq)]
struct Traffic {
    rows: usize,
    build: usize,
    approx: usize,
    exact: usize,
    queries: usize,
    overlap: usize,
    returned: usize,
    from_past: usize,
}
#[derive(Serialize, Deserialize)]
struct Batch {
    traffic: Traffic,
    origin: [Option<bool>; N],
    prefix: Run,
    hnsw: Run,
    scan: Run,
    random: Run,
    shuffled: Run,
    live: Run,
}
struct Memory {
    index: Index,
    routes: Vec<Route>,
}
impl Memory {
    fn new(seed: u64) -> Self {
        Self {
            index: Index::new(seed),
            routes: vec![],
        }
    }
    fn add(&mut self, x: Map, path: &[usize]) {
        self.index.add(x);
        self.routes.push(path.to_vec());
    }
}
type List = [Vec<usize>; N];
// The query is an activation contrast across simulated old paths. A path
// that cost less than this job's average contributes a positive vote.
// No candidate output, offer code or acceptance mask can enter this function.
fn cue(attempts: &[(Map, u16)]) -> Cue {
    let mut q = Cue::default();
    let sum: i64 = attempts.iter().map(|&(_, b)| i64::from(b)).sum();
    for &(x, b) in attempts {
        q.add(x, sum - attempts.len() as i64 * i64::from(b));
    }
    q
}
// Same price, tie break, old path budget and evidence as the original. A
// retrieved route still has to be executed. Distance cannot approve it.
fn finish(mem: &Memory, lib: &[Map], jobs: &[Market], prefix: &Run, lists: &List) -> Run {
    let mut run = prefix.clone();
    run.unused += N * K;
    for (j, c) in run.offers.iter_mut().enumerate() {
        for &id in &lists[j] {
            if c.bill == 0 {
                break;
            }
            let path = &mem.routes[id];
            let bill = jobs[j].bill(execute(lib, path));
            c.trials += 1;
            c.calls += path.len();
            run.unused -= 1;
            if bill < c.bill {
                c.route.clone_from(path);
                c.found = c.trials;
                c.bill = bill;
            }
        }
        c.license = PRICE < c.bill;
    }
    run
}
struct Recall {
    traffic: Traffic,
    origin: [Option<bool>; N],
    prefix: Run,
    hnsw: Run,
    scan: Run,
    random: Run,
    shuffled: Run,
}
fn lookup(mem: &mut Memory, h: &History, lib: &[Map], jobs: &[Market], key: u64) -> Recall {
    let prior = mem.routes.len();
    let build = mem.index.work;
    let mut log: [Vec<(Map, u16)>; N] = std::array::from_fn(|_| vec![]);
    let mut rng = SplitMix64::new(key ^ 0x55a392);
    let prefix = actor::with_budget(h, &[PRICE; N], key, Mode::Active, PREFIX, |i, p| {
        let x = execute(lib, p);
        let b = jobs[i].bill(x);
        log[i].push((x, b));
        // Same independent admission for all retrieval arms, no output deduplication.
        if pick(&mut rng, 2) == 0 {
            mem.add(x, p);
        }
        b
    });
    let mut traffic = Traffic {
        rows: mem.routes.len(),
        build: mem.index.work - build,
        ..Traffic::default()
    };
    let q = log.each_ref().map(|a| cue(a));
    let blank = || std::array::from_fn(|_| vec![]);
    let (mut approx, mut scan, mut random, mut shuffled): (List, List, List, List) =
        (blank(), blank(), blank(), blank());
    let offset = 1 + pick(&mut rng, N - 1);
    for j in 0..N {
        if prefix.offers[j].bill == 0 {
            continue;
        }
        let start = mem.index.work;
        approx[j] = mem.index.search(&q[j]);
        traffic.approx += mem.index.work - start;
        scan[j] = mem.index.exact(&q[j]);
        traffic.exact += mem.routes.len();
        traffic.queries += 1;
        traffic.returned += approx[j].len();
        traffic.overlap += approx[j].iter().filter(|i| scan[j].contains(i)).count();
        traffic.from_past += approx[j].iter().filter(|&&i| i < prior).count();
        shuffled[j] = mem.index.search(&q[(j + offset) % N]);
        let mut order: Vec<_> = (0..mem.routes.len()).collect();
        for t in 0..K.min(order.len()) {
            let k = t + pick(&mut rng, order.len() - t);
            order.swap(k, t);
            random[j].push(order[t]);
        }
    }
    let [hnsw, scan, random, shuffled] =
        [&approx, &scan, &random, &shuffled].map(|l| finish(mem, lib, jobs, &prefix, l));
    // If the retrieval tail improved the accepted path, track the actual
    // source row. true means a previous batch, false means this batch.
    let origin = std::array::from_fn(|j| {
        let c = &hnsw.offers[j];
        if c.found > prefix.offers[j].trials {
            let ix = approx[j][c.found - prefix.offers[j].trials - 1];
            assert_eq!(mem.routes[ix], c.route);
            Some(ix < prior)
        } else {
            None
        }
    });
    Recall {
        origin,
        prefix,
        traffic,
        hnsw,
        scan,
        random,
        shuffled,
    }
}
fn record(f: &Frozen, variant: &str) -> Vec<Batch> {
    // Read only the inherited eight operations. New outcomes are gated by
    // the actual previous decisions, separately for the live and paired arms.
    let init = &f.retained[..8];
    let mut lib = init.to_vec();
    let mut h = History::new(8);
    let mut mem = Memory::new(f.seed);
    let mut alt = lib.clone();
    let mut state = h.clone();
    let mut live_mem = Memory::new(f.seed);
    let diverse = variant != "simple";
    mem.index.temporal = matches!(variant, "temporal" | "chain");
    mem.index.shuffled = variant == "chain";
    live_mem.index.shuffled = mem.index.shuffled;
    live_mem.index.temporal = mem.index.temporal;
    mem.index.diverse = diverse;
    live_mem.index.diverse = diverse;
    let mut rows = vec![];
    for (snap, goals) in f.batches.iter().zip(stream(init, f.seed)) {
        let jobs = markets(&goals, snap.market_seed);
        let check = actor::deliberate(&h, &[PRICE; N], snap.key, Mode::Active, |i, p| {
            jobs[i].bill(execute(&lib, p))
        });
        assert_eq!(check, snap.active);
        let r = lookup(&mut mem, &h, &lib, &jobs, snap.key);
        let live = lookup(&mut live_mem, &state, &alt, &jobs, snap.key).hnsw;
        if rows.is_empty() {
            assert_eq!(r.hnsw, live);
        }
        install(&mut lib, &mut h, &snap.active, &goals);
        install(&mut alt, &mut state, &live, &goals);
        rows.push(Batch {
            traffic: r.traffic,
            origin: r.origin,
            prefix: r.prefix,
            hnsw: r.hnsw,
            scan: r.scan,
            random: r.random,
            shuffled: r.shuffled,
            live,
        });
    }
    assert_eq!(lib, f.retained);
    rows
}
fn main() {
    let args: Vec<_> = std::env::args().collect();
    let dir = Path::new(&args[2]);
    match args[1].as_str() {
        "record" => {
            for m in PEOPLE {
                for variant in ["simple", "diverse", "temporal", "chain"] {
                    let logs: Vec<_> = frozen(m).iter().map(|f| record(f, variant)).collect();
                    assert_eq!(logs.len(), ORDERS);
                    save(dir, &format!("assoc-{m}-{variant}.json"), &logs);
                }
            }
        }
        "score" => score::audit(dir),
        _ => panic!("record|score directory"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn activity_contrast_is_invariant_to_bill_offset() {
        let mut y = ID;
        y.swap(0, 3);
        let a = cue(&[(ID, 2), (y, 6)]);
        let b = cue(&[(ID, 102), (y, 106)]);
        assert_eq!(a.0, b.0);
        assert!(a.0[0][0] > a.0[0][3]);
        assert_eq!(cue(&[(ID, 3), (y, 3)]).0, [[0; 8]; 8]);
    }
    #[test]
    fn old_routes_still_have_to_pay_the_current_bill() {
        let mut mem = Memory::new(3);
        mem.add(ID, &[0]);
        let jobs = vec![
            Market {
                masks: [[0; 8]; SHIFTS]
            };
            N
        ];
        let h = History::new(1);
        let before = actor::with_budget(&h, &[PRICE; N], 1, Mode::Active, PREFIX, |_, _| 32);
        let after = finish(
            &mem,
            &[ID],
            &jobs,
            &before,
            &std::array::from_fn(|_| vec![0]),
        );
        assert!(after.offers.iter().all(|c| c.license && c.bill == 32));
    }
    #[test]
    fn matched_first_step_and_same_resource_limit() {
        let row = frozen(11).remove(0);
        let r = record(&row, "temporal");
        assert_eq!(r[0].live, r[0].hnsw);
        for b in &r {
            assert!(b.traffic.overlap <= b.traffic.returned);
            for arm in [&b.hnsw, &b.scan, &b.random, &b.shuffled] {
                for (before, after) in b.prefix.offers.iter().zip(&arm.offers) {
                    assert!(after.bill <= before.bill);
                    assert!(after.trials - before.trials <= K);
                }
                assert_eq!(
                    arm.offers.iter().map(|c| c.trials).sum::<usize>() + arm.unused,
                    actor::SLOTS * N
                );
            }
        }
    }
}
