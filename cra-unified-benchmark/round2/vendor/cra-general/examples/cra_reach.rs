//! CRA-D: prospective consolidation of archived graphs, before tasks exist.
//! Run using research/cra-v5/replay-reach.sh. No optimizer or checkpoint writes.
use cra_general::rng::SplitMix64;
use serde::{Deserialize, Serialize};
use std::{
    collections::{BTreeMap, BTreeSet},
    fs,
    io::Write,
    path::Path,
};

#[path = "cra_reach/arithmetic.rs"]
mod arithmetic;
#[path = "cra_reach/exam.rs"]
mod exam;

const SUBJECTS: [usize; 3] = [11, 23, 37];
const ORDERS: usize = 32;
const STEPS: usize = 6;
const OFFERS: usize = 4;
const VIEW: usize = 4;
const WALK: usize = 8;
const WALKS: usize = 48;
const FIRST: usize = 16;
const EXTRA: usize = 96;
const START: usize = 2;
type Behaviour = [u8; 8];
type Probe = [u8; VIEW];
type Panel = [usize; OFFERS];
const ID: Behaviour = [0, 1, 2, 3, 4, 5, 6, 7];

fn pick(r: &mut SplitMix64, n: usize) -> usize {
    (r.next_u64() % n as u64) as usize
}
fn shuffle<T>(a: &mut [T], r: &mut SplitMix64) {
    for i in 1..a.len() {
        a.swap(i, pick(r, i + 1));
    }
}
fn read<T: serde::de::DeserializeOwned>(p: &Path) -> T {
    serde_json::from_slice(&fs::read(p).unwrap()).unwrap()
}
fn save<T: Serialize>(p: &Path, data: &T) {
    fs::File::create_new(p)
        .unwrap()
        .write_all(&serde_json::to_vec(data).unwrap())
        .unwrap();
}

// Import only executable memories. Never read success, reward, future jobs or labels.
#[derive(Deserialize)]
struct Event {
    seed: u64,
    choice: Choice,
}
#[derive(Deserialize)]
struct Choice {
    saved: Option<[u8; 12]>,
}
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
struct Unit {
    source: usize,
    graph: [u8; 12],
    ports: [u8; 3],
    write: usize,
}
impl Unit {
    // cra_foundations::table(false, rng.next_u64()) and trace on three 6-bit words.
    fn run(&self, x: [u8; 3]) -> [u8; 3] {
        let mut a = [0; 7];
        a[..3].copy_from_slice(&x);
        for (i, node) in self.graph.chunks_exact(3).enumerate() {
            let (u, v) = (a[node[1] as usize], a[node[2] as usize]);
            a[i + 3] = match self.ports[node[0] as usize] {
                0 => u ^ v,
                1 => u & v,
                2 => u | v,
                _ => unreachable!(),
            };
        }
        let mut y = x;
        y[self.write] = a[6];
        y
    }
    fn map(&self) -> Behaviour {
        ID.map(|s| {
            let [a, b, c] = self.run([s & 1, (s >> 1) & 1, s >> 2]);
            a + 2 * b + 4 * c
        })
    }
}
fn archive(m: usize) -> Vec<Unit> {
    let path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../experiments/verification/cra-d-foundations/paired-v1")
        .join(format!("events-{m}.json"));
    let events: Vec<Event> = read(&path);
    assert_eq!(events.len(), 4608);
    let mut seen = BTreeSet::from([ID]);
    let mut units = vec![];
    for (source, e) in events.into_iter().enumerate() {
        let Some(graph) = e.choice.saved else {
            continue;
        };
        let mut ports = [0, 1, 2];
        let seed = SplitMix64::new(e.seed).next_u64();
        shuffle(&mut ports, &mut SplitMix64::new(seed));
        for write in 0..3 {
            let u = Unit {
                source,
                graph,
                ports,
                write,
            };
            let f = u.map();
            let mut sorted = f;
            sorted.sort_unstable();
            // A reversible register machine. No filtering on gain or targets.
            if sorted == ID && seen.insert(f) {
                units.push(u);
            }
        }
    }
    assert!(units.len() >= START + STEPS + OFFERS);
    units
}

fn main() {
    let args: Vec<_> = std::env::args().collect();
    let out = Path::new(&args[2]);
    match args[1].as_str() {
        "inventory" => {
            for m in SUBJECTS {
                let v = archive(m);
                println!(
                    "{} {} {:?}",
                    m,
                    v.len(),
                    v.iter().map(Unit::map).collect::<Vec<_>>()
                );
            }
        }
        "record" => record(out),
        "score" => exam::score(out),
        _ => panic!("record|score directory"),
    }
}

// A probe is a short bundle of self-chosen bit patterns. Only four of seven
// nonzero states are active. The actor has no distance, goal or closure oracle.
fn apply(p: Probe, u: &Unit) -> Probe {
    p.map(|s| {
        let [a, b, c] = u.run([s & 1, (s >> 1) & 1, s >> 2]);
        a + 2 * b + 4 * c
    })
}
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
struct Decision {
    extra: Panel,
    live: Panel,
    first: Panel,
    retain: Option<usize>,
}
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
struct Trace {
    input: Probe,
    // All partial outputs, including failed extensions, for a strict transfer audit.
    visited: BTreeSet<Probe>,
    decision: Decision,
}
#[derive(Clone, Copy, PartialEq, Eq)]
enum Mode {
    Active,
    Uniform,
    NoInhibition,
    Shallow,
}
fn contest(units: &[Unit], base: &[usize], offer: Panel, seed: u64, mode: Mode) -> Trace {
    let mut rng = SplitMix64::new(seed);
    let mut signals = ID;
    shuffle(&mut signals[1..], &mut rng);
    let input: Probe = signals[1..1 + VIEW].try_into().unwrap();
    let mut trail = vec![input];

    for _ in 0..WALKS {
        let mut p = input;
        for _ in 0..WALK {
            p = apply(p, &units[base[pick(&mut rng, base.len())]]);
            trail.push(p);
        }
    }
    let (decision, visited) = spread(&trail, base, offer, &mut rng, mode, |p, i, _| {
        Some(apply(p, &units[i]))
    });
    Trace {
        input,
        visited,
        decision,
    }
}

// The same branch competition is used in the arithmetic stress test.
// A second operand can be supplied by the caller, shared across initial offers.
fn spread<P: Ord + Copy>(
    trail: &[P],
    base: &[usize],
    offer: Panel,
    rng: &mut SplitMix64,
    mode: Mode,
    apply: impl Fn(P, usize, usize) -> Option<P>,
) -> (Decision, BTreeSet<P>) {
    let familiar: BTreeSet<_> = trail.iter().copied().collect();
    let mut visited = familiar.clone();
    let mut local: [BTreeSet<P>; OFFERS] = std::array::from_fn(|_| BTreeSet::new());
    let mut live = vec![];
    let mut emit = |j: usize, p: P, live: &mut Vec<(usize, P)>| {
        visited.insert(p);
        // Repeated activity is inhibited within a branch. The only connection
        // to the old circuits is whether this exact trace has already fired.
        if (mode == Mode::NoInhibition || !familiar.contains(&p)) && local[j].insert(p) {
            live.push((j, p));
        }
    };
    // Matched initial exposure. No candidate identifier is used for ranking.
    for t in 0..FIRST {
        let p = trail[pick(rng, trail.len())];
        for (j, &idx) in offer.iter().enumerate() {
            if let Some(q) = apply(p, idx, t) {
                emit(j, q, &mut live);
            }
        }
    }
    let first = std::array::from_fn(|j| live.iter().filter(|(b, _)| *b == j).count());
    let first_len = live.len();
    let mut extra = [0; OFFERS];
    // One pending activation gives one ticket to receive further computation.
    for t in 0..EXTRA {
        if live.is_empty() {
            break;
        }
        let (j, p) = if mode == Mode::Uniform {
            let j = t % OFFERS;
            let active: Vec<_> = live.iter().filter(|(b, _)| *b == j).copied().collect();
            if active.is_empty() {
                // Spend this branch's slot on another initial trial.
                extra[j] += 1;
                let p = trail[pick(rng, trail.len())];
                if let Some(q) = apply(p, offer[j], FIRST + t) {
                    emit(j, q, &mut live);
                }
                continue;
            }
            active[pick(rng, active.len())]
        } else {
            live[pick(
                rng,
                if mode == Mode::Shallow {
                    first_len
                } else {
                    live.len()
                },
            )]
        };
        let b = pick(rng, base.len() + 1);
        let idx = if b == base.len() { offer[j] } else { base[b] };
        extra[j] += 1;
        if let Some(q) = apply(p, idx, FIRST + t) {
            emit(j, q, &mut live);
        }
    }
    let retain = (!live.is_empty()).then(|| live[pick(rng, live.len())].0);
    (
        Decision {
            extra,
            first,
            live: local.each_ref().map(|s| s.len()),
            retain,
        },
        visited,
    )
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
struct Step {
    base: Vec<usize>,
    offer: Panel,
    key: u64,
    thought: Trace,
    // Controls never enter this individual's next state.
    free: Decision,
    uniform: Decision,
    duplicates: Option<Decision>,
    previous: Decision,
    direct: Panel,
    random_base: Vec<usize>,
    random_offer: Panel,
    random_pick: Option<usize>,
}
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
struct Life {
    initial: Vec<usize>,
    steps: Vec<Step>,
    retained: Vec<usize>,
    random_retained: Vec<usize>,
}
fn panel(order: &[usize], known: &[usize]) -> Panel {
    let mut new = order.iter().copied().filter(|x| !known.contains(x));
    std::array::from_fn(|_| new.next().unwrap())
}
fn grow(units: &[Unit], seed: u64) -> Life {
    let mut rng = SplitMix64::new(seed);
    let mut order: Vec<_> = (0..units.len()).collect();
    shuffle(&mut order, &mut rng);
    let initial = order[..START].to_vec();
    let mut base = initial.clone();
    let mut random_base = base.clone();
    let mut steps: Vec<Step> = vec![];
    for _ in 0..STEPS {
        shuffle(&mut order, &mut rng);
        let key = rng.next_u64();
        let random_slot = pick(&mut rng, OFFERS);
        let offer = panel(&order, &base);
        let thought = contest(units, &base, offer, key, Mode::Active);
        let free = contest(units, &base, offer, key, Mode::NoInhibition).decision;
        let old = steps.last().map_or(&base, |s| &s.base);
        let previous = contest(units, old, offer, key, Mode::Active).decision;
        // One-step-only control sees the same probes and stored operations.
        let p = thought.input;
        let mut direct_known = BTreeSet::from([p]);
        for &i in &base {
            direct_known.insert(apply(p, &units[i]));
        }
        let direct = offer.map(|i| usize::from(!direct_known.contains(&apply(p, &units[i]))));
        let random_offer = panel(&order, &random_base);
        let random_pick = thought.decision.retain.map(|_| random_slot);
        // Negative control. All four actions are already callable. Neither
        // full reachability nor shortest path lengths can improve.
        let duplicates = base
            .get(..OFFERS)
            .map(|a| contest(units, &base, a.try_into().unwrap(), key, Mode::Active).decision);
        let step = Step {
            duplicates,
            uniform: contest(units, &base, offer, key, Mode::Uniform).decision,
            base: base.clone(),
            offer,
            key,
            thought,
            free,
            previous,
            direct,
            random_base: random_base.clone(),
            random_offer,
            random_pick,
        };
        if let Some(j) = step.thought.decision.retain {
            base.push(offer[j]);
        }
        if let Some(j) = random_pick {
            random_base.push(random_offer[j]);
        }
        steps.push(step);
    }
    Life {
        initial,
        steps,
        retained: base,
        random_retained: random_base,
    }
}
fn record(dir: &Path) {
    arithmetic::record(dir);
    for m in SUBJECTS {
        let units = archive(m);
        let lives: Vec<_> = (0..ORDERS)
            .map(|i| grow(&units, 0xCE4200 + (m * 1000 + i) as u64))
            .collect();
        save(&dir.join(format!("traces-{m}.json")), &lives);
        // Exam programs are copied here. No transient candidate, event or imagined
        // activation is available to the evaluator's program synthesizer.
        let books: Vec<_> = lives
            .iter()
            .map(|l| {
                [&l.initial, &l.retained, &l.random_retained]
                    .map(|idx| idx.iter().map(|&i| units[i].clone()).collect::<Vec<_>>())
            })
            .collect();
        save(&dir.join(format!("books-{m}.json")), &books);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn recovered_ports_reproduce_archived_answers() {
        for m in SUBJECTS {
            let path = Path::new(env!("CARGO_MANIFEST_DIR"))
                .join("../../experiments/verification/cra-d-foundations/paired-v1")
                .join(format!("events-{m}.json"));
            let events: Vec<serde_json::Value> = read(&path);
            let mut compared = 0;
            for (source, e) in events.iter().enumerate() {
                let c = &e["choice"];
                if c["saved"].is_null() || c["query"].is_null() || c["use_now"] != 0 {
                    continue;
                }
                let mut ports = [0, 1, 2];
                let mut s = SplitMix64::new(e["seed"].as_u64().unwrap());
                shuffle(&mut ports, &mut SplitMix64::new(s.next_u64()));
                let u = Unit {
                    source,
                    ports,
                    graph: serde_json::from_value(c["saved"].clone()).unwrap(),
                    write: 0,
                };
                let x = serde_json::from_value(c["query"]["x"].clone()).unwrap();
                assert_eq!(u.run(x)[0], c["query"]["before"][3].as_u64().unwrap() as u8);
                compared += 1;
            }
            assert!(compared > 100);
        }
    }
    #[test]
    fn empty_frontier_cannot_write() {
        let mut r = SplitMix64::new(7);
        let (d, v) = spread(
            &[3, 7],
            &[0],
            [1, 2, 3, 4],
            &mut r,
            Mode::Active,
            |p, _, _| Some(p),
        );
        assert_eq!(v.len(), 2);
        assert_eq!(d.retain, None);
        assert_eq!(d.extra, [0; 4]);
    }
    #[test]
    fn activity_is_local_and_bounded() {
        let mut r = SplitMix64::new(7);
        let (d, _) = spread(&[1], &[0], [1, 2, 3, 4], &mut r, Mode::Active, |_, i, _| {
            Some(if i == 3 { 2 } else { 1 })
        });
        assert_eq!(d.retain, Some(2));
        assert_eq!(d.extra, [0, 0, EXTRA, 0]);
        assert_eq!(d.live, [0, 0, 1, 0]);
    }
    #[test]
    fn port_renaming_preserves_choice() {
        let mut u = archive(11);
        let a = contest(&u, &[0, 1], [2, 3, 4, 5], 312, Mode::Active);
        u.reverse();
        let b = contest(
            &u,
            &[0, 1].map(|i| u.len() - 1 - i),
            [2, 3, 4, 5].map(|i| u.len() - 1 - i),
            312,
            Mode::Active,
        );
        assert_eq!(a, b);
    }
    #[test]
    fn individual_retains_only_selected_programs() {
        let u = archive(23);
        let a = grow(&u, 78);
        let mut b = a.initial.clone();
        for s in &a.steps {
            assert_eq!(s.base, b);
            assert_eq!(s.thought.decision.first, s.uniform.first);
            assert_eq!(
                s.uniform.extra,
                [s.thought.decision.extra.iter().sum::<usize>() / OFFERS; OFFERS]
            );
            assert!(s.offer.iter().all(|i| !b.contains(i)));
            assert_eq!(s.thought, contest(&u, &b, s.offer, s.key, Mode::Active));
            if let Some(j) = s.thought.decision.retain {
                b.push(s.offer[j]);
            }
        }
        assert_eq!(b, a.retained);
        assert_eq!(a, grow(&u, 78));
        let copy: Life = serde_json::from_slice(&serde_json::to_vec(&a).unwrap()).unwrap();
        assert_eq!(a, copy);
    }
}
