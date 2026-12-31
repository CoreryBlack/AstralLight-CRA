//! Delayed delivery from actual prior activity. The private frozen snapshot
//! reader is mirrored from cra_outcomes.rs through job(); old files stay sealed.
use cra_general::rng::SplitMix64;
use serde::{Deserialize, Serialize};
use std::{collections::HashSet, fs, io::Write, path::Path};
#[allow(dead_code)]
#[path = "cra_rederive/actor.rs"]
mod actor;
#[allow(dead_code)]
#[path = "cra_associate/hnsw.rs"]
mod hnsw;
#[allow(dead_code)]
#[path = "cra_open_path/panel.rs"]
mod panel;
#[allow(dead_code)]
#[path = "cra_open_path/search.rs"]
mod search;
use actor::{History, Mode, Route, Run};
use hnsw::{Cue, Index, K};
const PREFIX: usize = actor::SLOTS - K;
const PAST: &str = concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/../../experiments/verification/cra-d-associate/paired-v1"
);
const TASKS: usize = 16;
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
}
fn frozen(m: usize) -> Vec<Frozen> {
    read(Path::new(ARCHIVE), &format!("life-{m}.json"))
}
fn cue(attempts: &[(Map, u16)]) -> Cue {
    let mut q = Cue::default();
    let sum: i64 = attempts.iter().map(|&(_, b)| i64::from(b)).sum();
    for &(x, b) in attempts {
        q.add(x, sum - attempts.len() as i64 * i64::from(b));
    }
    q
}
#[derive(Deserialize)]
struct Prior {
    live: Run,
}
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
struct Episode {
    round: usize,
    job: usize,
    path: Route,
    effect: Map,
}
struct Memory {
    index: Index,
    items: Vec<Episode>,
}
impl Memory {
    fn new(seed: u64) -> Self {
        let mut index = Index::new(seed);
        index.temporal = true;
        index.diverse = true;
        Self {
            index,
            items: vec![],
        }
    }
    fn push(&mut self, round: usize, job: usize, path: &[usize], effect: Map) {
        self.index.add(effect);
        self.items.push(Episode {
            round,
            job,
            path: path.to_vec(),
            effect,
        });
    }
}
// A prefix counts as previously executed even if it was never admitted to the index.
fn observe(lib: &[Map], path: &[usize], seen: &mut HashSet<Map>) -> Map {
    let mut f = ID;
    for &j in path {
        f = f.map(|s| lib[j][s as usize]);
        seen.insert(f);
    }
    f
}
struct Start {
    mem: Memory,
    lib: Vec<Map>,
    seen: HashSet<Map>,
}
fn restore(f: &Frozen, log: &[Prior]) -> Start {
    let initial = &f.retained[..8];
    let mut lib = initial.to_vec();
    let mut h = History::new(8);
    let mut mem = Memory::new(f.seed);
    let mut seen = HashSet::from([ID]);
    assert_eq!((log.len(), f.batches.len()), (ROUNDS, ROUNDS));
    for (t, goals) in stream(initial, f.seed).into_iter().enumerate() {
        let snap = &f.batches[t];
        let jobs = markets(&goals, snap.market_seed);
        let mut rng = SplitMix64::new(snap.key ^ 0x55a392);
        let mut evidence: [Vec<(Map, u16)>; N] = std::array::from_fn(|_| vec![]);
        let mut run =
            actor::with_budget(&h, &[PRICE; N], snap.key, Mode::Active, PREFIX, |i, p| {
                let x = observe(&lib, p, &mut seen);
                let b = jobs[i].bill(x);
                evidence[i].push((x, b));
                if pick(&mut rng, 2) == 0 {
                    mem.push(t, i, p, x);
                }
                b
            });
        run.unused += N * K;
        for (j, c) in run.offers.iter_mut().enumerate() {
            if c.bill == 0 {
                continue;
            }
            for ix in mem.index.search(&cue(&evidence[j])) {
                let p = &mem.items[ix].path;
                let bill = jobs[j].bill(observe(&lib, p, &mut seen));
                c.trials += 1;
                c.calls += p.len();
                run.unused -= 1;
                if bill < c.bill {
                    c.route.clone_from(p);
                    c.bill = bill;
                    c.found = c.trials;
                }
                if c.bill == 0 {
                    break;
                }
            }
            c.license = PRICE < c.bill;
        }
        assert_eq!(run, log[t].live, "frozen live arm changed at batch {t}");
        install(&mut lib, &mut h, &run, &goals);
        seen.extend(lib.iter().copied());
    }
    for row in &mem.items {
        assert_eq!(execute(&lib, &row.path), row.effect);
    }
    Start { lib, mem, seen }
}
fn inputs(m: usize) -> Vec<Start> {
    let past: Vec<Vec<Prior>> = read(Path::new(PAST), &format!("assoc-{m}-temporal.json"));
    let old = frozen(m);
    assert_eq!((old.len(), past.len()), (ORDERS, ORDERS));
    old.iter().zip(&past).map(|(f, l)| restore(f, l)).collect()
}
// Task sampling is independent of the archive, reachable routes, and outcomes.
fn seed(m: usize, i: usize, t: usize) -> u64 {
    let x = 0x6b27a3 + (m * 100000 + i * 100 + t) as u64;
    SplitMix64::new(x).next_u64()
}
fn target(key: u64) -> Map {
    let mut goal = ID;
    shuffle(&mut goal, &mut SplitMix64::new(key ^ 0x11));
    goal
}
fn contract(key: u64, shift: u64) -> Market {
    Market::new(
        target(key),
        SplitMix64::new(key ^ 0x3a6cb)
            .next_u64()
            .wrapping_add(shift),
    )
}
const ROOT: &str = concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/../../experiments/verification/cra-d-recombine"
);
fn compose(x: Map, y: Map) -> Map {
    x.map(|i| y[i as usize])
}
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Panel {
    Random,
    Narrow,
}
impl Panel {
    fn name(self) -> &'static str {
        match self {
            Self::Random => "random",
            Self::Narrow => "narrow",
        }
    }
}
#[allow(dead_code)]
#[path = "cra_outcomes/experience.rs"]
mod experience;
#[allow(dead_code)]
#[path = "cra_outcomes/walk.rs"]
mod walk;
use experience::{Bank, Policy};
use walk::{RunLog, World};
const OLD: &str = concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/../../experiments/verification/cra-d-open-path/paired-v1"
);
const JOBS: usize = 96;

// Replay the actual previous individual's paid observations and submissions.
// Shadow continuations and old diagnosis/score files are deliberately absent.
fn resume(panel: Panel, m: usize) -> Vec<Memory> {
    let lives = panel::lives(panel, m);
    let logs: Vec<Vec<(search::Choice, Vec<search::Step>)>> =
        read(Path::new(OLD), &format!("live-{}-{m}.json", panel.name()));
    assert_eq!(logs.len(), lives.len());
    lives
        .into_iter()
        .zip(logs)
        .map(|((mut s, keys), rows)| {
            assert_eq!(rows.len(), keys.len());
            let mut h = search::History::default();
            for (t, (key, (choice, log))) in keys.into_iter().zip(rows).enumerate() {
                let w = contract(key, 0);
                let mut states = vec![ID];
                let mut best = (u16::MAX, 0);
                for (i, &search::Step(parent, row, fee)) in log.iter().enumerate() {
                    let y = compose(states[parent], s.mem.items[row - 1].effect);
                    assert_eq!(fee, w.bill(y));
                    best = best.min((fee, i + 1));
                    states.push(y);
                }
                assert_eq!(best, (choice.fee, choice.when));
                assert_eq!(choice.route, search::path(&log, choice.when));
                panel::advance(&mut s, &mut h, t, &choice, &log);
            }
            for e in &s.mem.items {
                assert_eq!(execute(&s.lib, &e.path), e.effect);
            }
            s.mem
        })
        .collect()
}
fn job(m: usize, i: usize, t: usize) -> u64 {
    SplitMix64::new(seed(m, i, t) ^ 0xa6b91cc3775).next_u64()
}
#[path = "cra_delayed/audit.rs"]
mod audit;
#[path = "cra_delayed/codec.rs"]
mod codec;
#[path = "cra_delayed/stream.rs"]
mod stream;
const PREVIOUS: &str = concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/../../experiments/verification/cra-d-outcomes/paired-v1"
);

fn prior(panel: Panel, m: usize) -> Vec<(Memory, Vec<RunLog>)> {
    let prev: Vec<Vec<RunLog>> = read(
        Path::new(PREVIOUS),
        &format!("live-{}-{m}.json", panel.name()),
    );
    assert_eq!(prev.len(), ORDERS);
    resume(panel, m)
        .into_iter()
        .zip(prev)
        .enumerate()
        .map(|(i, (mut mem, old))| {
            let mut bank = Bank::default();
            assert_eq!(old.len(), JOBS);
            for (t, r) in old.iter().enumerate() {
                let k = job(m, i, t);
                let w = World::new(k);
                let live =
                    walk::begin(&mut mem, k, &w).run(&mut mem, &w, &bank, Policy::Recall, None);
                assert_eq!(&live, r);
                bank.remember(r);
            }
            (mem, old)
        })
        .collect()
}
fn main() {
    let a: Vec<_> = std::env::args().collect();
    let dir = Path::new(&a[2]);
    let mode = &a[1];
    if mode == "summary" {
        return audit::summary(dir);
    }
    std::thread::scope(|s| {
        for p in [Panel::Random, Panel::Narrow] {
            for m in PEOPLE {
                if a.get(3).is_some_and(|x| x != p.name())
                    || a.get(4).is_some_and(|x| x != &m.to_string())
                {
                    continue;
                }
                s.spawn(move || match mode.as_str() {
                    "record" => stream::record(dir, p, m),
                    "audit" => audit::audit(dir, p, m),
                    _ => panic!("record|audit|summary directory"),
                });
            }
        }
    });
}
