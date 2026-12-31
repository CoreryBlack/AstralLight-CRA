//! Sealed replay only. No parent, winning index, necessity label or
//! intervention is sent to the codec, search, or future memory.
use super::*;
use codec::Codec;
use experience::{ACTS, Act};
use stream::{GAP, N, Record, Store, Ticket};

#[derive(Clone, Copy, Debug, Serialize, Deserialize, PartialEq, Eq)]
struct Bill {
    action: Act,
    invoice: u16,
    exact: bool,
    attempts: usize,
    distances: usize,
}
fn price(k: u64, r: &RunLog, base: Map) -> Bill {
    let mut w = World::new(k);
    w.market = contract(k, 1);
    let elapsed = r.steps.len().saturating_sub(1);
    let y = std::iter::once(base)
        .chain(r.steps.iter().map(|s| s.state))
        .min_by_key(|&x| w.invoice(x, elapsed))
        .unwrap();
    Bill {
        invoice: w.invoice(y, elapsed),
        action: r.events.first().map_or(Act::Submit, |e| e.action),
        exact: y == target(k),
        attempts: r.probes + r.steps.len(),
        distances: r.work,
    }
}
// Independent causal benchmark for an activation. Preserve other attempts,
// elapsed time and the realised environment, withholding the write and only
// subsequent computations that need it. Also run a one-tick-earlier variant.
#[derive(Serialize, Deserialize)]
struct Unit {
    id: usize,
    parent: Option<usize>,
    path: bool,
    addressed: bool,
    without: u16,
    earlier: u16,
    exact_without: bool,
    up: bool,
    sham: bool,
    linked: Option<usize>,
    // Hidden alternative contract, only if the entire receipt is identical.
    twin_without: Option<u16>,
}
#[derive(Serialize, Deserialize)]
struct Vote {
    event: usize,
    task: usize,
    unit: usize,
    actual: Act,
    alternate: Act,
    // Only measured where both first continuations were independently replayed.
    alternate_fee: Option<u16>,
}
#[derive(Serialize, Deserialize)]
struct ResultRow {
    t: usize,
    due: usize,
    stress: bool,
    source: usize,
    hit: Option<usize>,
    noise: Option<usize>,
    initial: u16,
    provisional: usize,
    changed: bool,
    independent: [Bill; 4],
    affected: Option<(usize, Bill, bool)>,
    recall_count: usize,
    tested_votes: usize,
    flips: Vec<Vote>,
    future_use: usize,
    units: Vec<Unit>,
    arms: [Bill; 6],
    fork: Option<[Bill; 3]>,
    extension: [Option<Bill>; 2],
    up: bool,
}
fn lineage(p: &[Option<usize>], mut winner: usize) -> Vec<usize> {
    let mut ids = vec![winner];
    while let Some(j) = p[winner] {
        assert!(j < winner);
        ids.push(j);
        winner = j;
    }
    ids
}
fn intervention(k: u64, start: &walk::Walk, r: &Record) -> (usize, Vec<Unit>) {
    let mut w = World::new(k);
    w.market = contract(k, 1);
    let b = start.steps[..r.run.probes]
        .iter()
        .enumerate()
        .min_by_key(|(_, s)| s.fee)
        .unwrap()
        .0
        + 1;
    assert_eq!(start.steps[b - 1].state, r.base);
    let mut maps = vec![r.base];
    let mut parent = vec![None];
    for s in &r.run.steps {
        maps.push(s.state);
        parent.push(if s.parent == b {
            Some(0)
        } else {
            s.parent.checked_sub(r.run.probes + 1).map(|x| x + 1)
        });
    }
    let elapsed = r.run.steps.len().saturating_sub(1);
    let best = |world: &World, excluded: Option<usize>, time| {
        (0..maps.len())
            .filter(|&i| excluded.is_none_or(|u| !lineage(&parent, i).contains(&u)))
            .min_by_key(|&i| world.invoice(maps[i], time))
            .unwrap()
    };
    let chosen = best(&w, None, elapsed);
    assert_eq!(w.invoice(maps[chosen], elapsed), r.invoice);
    // One independent redraw per job, never chosen on the basis of the effect.
    let mut twin = World::new(k);
    twin.market = contract(k, 2);
    let indistinguishable =
        best(&twin, None, elapsed) == chosen && twin.invoice(maps[chosen], elapsed) == r.invoice;
    let path = lineage(&parent, chosen);
    let mut sham: Vec<_> = (2..maps.len()).collect();
    shuffle(&mut sham, &mut SplitMix64::new(k ^ 0x57a4e2));
    sham.truncate(r.addressed.iter().filter(|&&j| j >= 2).count());
    let units = (2..maps.len())
        .map(|id| {
            let replace = best(&w, Some(id), elapsed);
            let without = w.invoice(maps[replace], elapsed);
            let earlier = w.invoice(maps[best(&w, Some(id), elapsed - 1)], elapsed - 1);
            assert!(without >= r.invoice);
            if !path.contains(&id) {
                assert_eq!(chosen, replace);
            }
            let step = r.run.steps[id - 1];
            let parent_quote = if step.parent == 0 {
                step.fee
            } else if step.parent <= r.run.probes {
                start.steps[step.parent - 1].fee
            } else {
                r.run.steps[step.parent - r.run.probes - 1].fee
            };
            Unit {
                id,
                parent: parent[id],
                path: path.contains(&id),
                addressed: r.addressed.contains(&id),
                without,
                earlier,
                exact_without: maps[replace] == target(k),
                up: step.fee > parent_quote,
                linked: r.links[id].map(|x| x.index),
                twin_without: indistinguishable
                    .then(|| twin.invoice(maps[best(&twin, Some(id), elapsed)], elapsed)),
                sham: sham.contains(&id),
            }
        })
        .collect();
    (chosen, units)
}
// Freeze sampling, every other vote and the tie breaker. Count only strict
// switches, and only when one activation unambiguously supplied the vote.
fn votes(
    run: &RunLog,
    fork: Option<[Bill; 3]>,
    old: &[RunLog],
    life: &[Record],
    order: &[usize],
) -> (usize, Vec<Vote>) {
    let mut tested = 0;
    let mut flips = vec![];
    for (event, e) in run.events.iter().enumerate() {
        let prices = e.cases.map(|j| match j {
            0 => u16::MAX,
            _ if j <= old.len() => old[j - 1].invoice,
            _ => life[order[j - old.len() - 1]].invoice,
        });
        let strict = |p: [u16; 3]| {
            let first = *p.iter().min().unwrap();
            let mut ids = (0..3).filter(|&j| p[j] == first);
            ids.next().filter(|_| ids.next().is_none())
        };
        let Some(actual) = strict(prices) else {
            continue;
        };
        assert_eq!(e.action, ACTS[actual]);
        for a in 0..2 {
            let j = e.cases[a];
            if j <= old.len() {
                continue;
            }
            let task = order[j - old.len() - 1];
            let prior = &life[task];
            if prior.invoice == prior.run.invoice {
                continue;
            }
            let mut ids = prior
                .addressed
                .iter()
                .copied()
                .filter(|&u| u >= 2 && prior.run.events[u - 2].action == ACTS[a]);
            let unit = ids.next().unwrap();
            if ids.next().is_some() {
                continue;
            }
            let mut other = prices;
            other[a] = prior.run.invoice;
            let Some(alt) = strict(other) else { continue };
            tested += 1;
            if alt == actual {
                continue;
            }
            assert!(a == actual || a == alt);
            flips.push(Vote {
                event,
                task,
                unit,
                actual: e.action,
                alternate: ACTS[alt],
                alternate_fee: fork.filter(|_| event == 0).map(|b| b[alt].invoice),
            });
        }
    }
    (tested, flips)
}
pub fn audit(dir: &Path, p: Panel, m: usize) {
    let rows: Vec<Vec<Record>> = read(dir, &format!("live-{}-{m}.json", p.name()));
    let mut all = vec![];
    assert_eq!(rows.len(), ORDERS);
    for (i, ((mut mem, old), life)) in super::prior(p, m).into_iter().zip(rows).enumerate() {
        assert_eq!(life.len(), N);
        // Longitudinal controls. Each continues from the same sealed parent
        // but remembers only its own decisions and later deliveries.
        let independent =
            [Store::All, Store::Last, Store::Permuted, Store::TicketOnly].map(|mode| {
                stream::roll(&mut mem, &old, m, i, mode)
                    .into_iter()
                    .enumerate()
                    .map(|(j, r)| {
                        let b = price(stream::key(m, i, j), &r.run, r.base);
                        assert_eq!(b.invoice, r.invoice);
                        b
                    })
                    .collect::<Vec<_>>()
            });
        let mut banks: [Bank; 5] = std::array::from_fn(|_| stream::bank(&old));
        let mut dict = Codec::default();
        let mut noise = Codec::default();
        let bus = stream::bus(m, i);
        let mut pending: Vec<Option<Ticket>> = vec![];
        let mut order = vec![];
        let mut stats: Vec<ResultRow> = vec![];
        for clock in 0..N + GAP {
            for t in clock.saturating_sub(GAP)..clock.min(N) {
                let k = stream::key(m, i, t);
                if stream::due(k, t) != clock {
                    continue;
                }
                let ticket = pending[t].take().unwrap();
                // Null: fresh independent relabeling of the same opaque bus
                // at every dispatch, so no persistent correspondence exists.
                let mut read = life[t].read;
                let mut rng = SplitMix64::new(k ^ 0x921fc2);
                for x in &mut read {
                    let mut v = ID;
                    shuffle(&mut v, &mut rng);
                    *x = v[*x as usize];
                }
                stats[t].noise = noise.settle(&ticket.trace, read).map(|x| x.index);
                let replay = stream::settle(&mut dict, &bus, t, ticket);
                assert_eq!(replay, life[t]);
                for (b, mode) in [Store::Recall, Store::All, Store::Last, Store::Permuted]
                    .into_iter()
                    .enumerate()
                {
                    stream::append(&mut banks[b], &life[t], mode, k);
                }
                order.push(t);
            }
            if clock >= N {
                continue;
            }
            let t = clock;
            let k = stream::key(m, i, t);
            let w = World::new(k);
            let mut start = walk::begin(&mut mem, k, &w);
            let base = start.steps[..life[t].run.probes]
                .iter()
                .min_by_key(|s| s.fee)
                .unwrap()
                .state;
            let mut end = start.clone();
            let act = end.run(&mut mem, &w, &banks[0], Policy::Recall, None);
            assert_eq!(act, life[t].run);
            let mut recall_count = 0;
            let mut recalled = None;
            for event in &act.events {
                for &j in &event.cases {
                    assert!(j <= old.len() + order.len());
                }
                if event.action == Act::Submit {
                    continue;
                }
                let j = event.cases[event.action as usize];
                if j > old.len() {
                    let from = order[j - old.len() - 1];
                    assert!(life[from].due <= clock);
                    assert!(life[from].addressed.iter().any(|&n|n>=2 && life[from].run.events[n-2].action==event.action));
                    stats[from].future_use += 1;
                    if life[from].invoice != life[from].run.invoice {
                        recalled.get_or_insert(from);
                    }
                    recall_count += 1;
                }
            }
            let live = price(k, &act, base);
            assert_eq!(live.invoice, life[t].invoice);
            let mut arms = [live; 6];
            for b in 1..arms.len() {
                let (bank, policy) = if b == 5 {
                    (&banks[0], Policy::Random)
                } else {
                    (&banks[b], Policy::Recall)
                };
                arms[b] = price(
                    k,
                    &start.clone().run(&mut mem, &w, bank, policy, None),
                    base,
                );
            }
            let fork = start.available().then(|| {
                ACTS.map(|a| {
                    if a == live.action {
                        live
                    } else {
                        price(
                            k,
                            &start
                                .clone()
                                .run(&mut mem, &w, &banks[0], Policy::Recall, Some(a)),
                            base,
                        )
                    }
                })
            });
            let can = end.moves();
            let extension = std::array::from_fn(|j| {
                (act.stopped() && can[j]).then(|| {
                    price(
                        k,
                        &end.clone()
                            .run(&mut mem, &w, &banks[0], Policy::Recall, Some(ACTS[j])),
                        base,
                    )
                })
            });
            // Change just one genuinely recalled delayed invoice back to
            // the previous provisional quote, without changing any trace.
            let affected = recalled.map(|ref_id| {
                let mut replay = stream::bank(&old);
                for &r in &order {
                    let mut same = life[r].clone();
                    if r == ref_id {
                        same.invoice = same.run.invoice;
                    }
                    stream::append(&mut replay, &same, Store::Recall, stream::key(m, i, r));
                }
                let cf = start
                    .clone()
                    .run(&mut mem, &w, &replay, Policy::Recall, None);
                (
                    ref_id,
                    price(k, &cf, base),
                    !cf.events
                        .iter()
                        .map(|x| x.action)
                        .eq(act.events.iter().map(|x| x.action)),
                )
            });
            let (source, units) = intervention(k, &start, &life[t]);
            let (tested_votes, flips) = votes(&act, fork, &old, &life, &order);
            let provisional = if act.best == base {
                0
            } else {
                1 + act.steps.iter().position(|s| s.state == act.best).unwrap()
            };
            stats.push(ResultRow {
                t,
                due: life[t].due,
                stress: w.stress,
                source,
                hit: life[t].reference.map(|r| r.index),
                noise: None,
                initial: life[t].run.invoice,
                provisional,
                changed: provisional != source,
                independent: std::array::from_fn(|j| independent[j][t]),
                affected,
                recall_count,
                tested_votes,
                flips,
                future_use: 0,
                units,
                arms,
                fork,
                extension,
                up: start.uphill(),
            });
            pending.push(Some(stream::capture(k, &start, act, &mem, &bus, &mut dict)));
        }
        assert_eq!(order.len(), N);
        all.push(stats);
    }
    save(dir, &format!("audit-{}-{m}.json", p.name()), &all);
}

fn describe(label: &str, rows: &[&ResultRow]) {
    let count = |f: fn(&ResultRow) -> bool| rows.iter().filter(|r| f(r)).count();
    let sum = |f: fn(&ResultRow) -> usize| rows.iter().map(|r| f(r)).sum::<usize>();
    let by_unit = |f: fn(&ResultRow, &Unit) -> bool| {
        rows.iter()
            .map(|r| r.units.iter().filter(|u| f(r, u)).count())
            .sum::<usize>()
    };
    println!(
        "{} n={} stress={} settled={} chosen={} recovered={} always_base={} noise={} provisional={} changed={} recovered_changed={}",
        label,
        rows.len(),
        count(|r| r.stress),
        count(|r| r.due < N),
        count(|r| r.hit.is_some()),
        count(|r| r.hit == Some(r.source)),
        count(|r| r.source == 0),
        count(|r| r.noise == Some(r.source)),
        count(|r| !r.changed),
        count(|r| r.changed),
        count(|r| r.changed && r.hit == Some(r.source))
    );
    println!(
        "units={} parents={} linked={} correct_link={} path={} path_hit={} addressed={} off_path={} replaceable={} needed={} needed_hit={} needed_sham={}",
        sum(|r| r.units.len()),
        by_unit(|_, u| u.parent.is_some()),
        by_unit(|_, u| u.linked.is_some()),
        by_unit(|_, u| u.parent.is_some() && u.linked == u.parent),
        by_unit(|_, u| u.path),
        by_unit(|_, u| u.path && u.addressed),
        by_unit(|_, u| u.addressed),
        by_unit(|_, u| u.addressed && !u.path),
        by_unit(|r, u| u.addressed && u.path && u.without == r.arms[0].invoice),
        by_unit(|r, u| u.without > r.arms[0].invoice),
        by_unit(|r, u| u.addressed && u.without > r.arms[0].invoice),
        by_unit(|r, u| u.sham && u.without > r.arms[0].invoice)
    );
    println!(
        "indirect_path={} indirect_path_hit={} indirect_needed={} indirect_hit={} uphill_indirect_needed={} uphill_hit={} uphill_sham={} exact_lost_indirect_hit_jobs={} cost_flips_with_time_refund={}",
        by_unit(|r, u| u.path && u.id != r.source),
        by_unit(|r, u| u.path && u.id != r.source && u.addressed),
        by_unit(|r, u| u.id != r.source && u.without > r.arms[0].invoice),
        by_unit(|r, u| u.id != r.source && u.without > r.arms[0].invoice && u.addressed),
        by_unit(|r, u| u.up && u.id != r.source && u.without > r.arms[0].invoice),
        by_unit(|r, u| u.up && u.id != r.source && u.without > r.arms[0].invoice && u.addressed),
        by_unit(|r, u| u.up && u.id != r.source && u.without > r.arms[0].invoice && u.sham),
        count(|r| r.arms[0].exact
            && r.units
                .iter()
                .any(|u| u.id != r.source && u.addressed && !u.exact_without)),
        by_unit(|r, u| u.without > r.arms[0].invoice && u.earlier < r.arms[0].invoice)
    );
    println!(
        "twin_jobs_with_units={} twin_units={} twin_incompatible_jobs={} twin_incompatible_units={} reused_tickets={} reuse_events={} invoice_swaps={} changed_actions={} live_cheaper={} live_dearer={} single_tests={} single_flips={} first_fork_cheaper={} first_fork_dearer={} first_fork_tied={}",
        count(|r| r.units.iter().any(|u| u.twin_without.is_some())),
        by_unit(|_, u| u.twin_without.is_some()),
        count(|r| r.units.iter().any(|u| incompatible(r, u))),
        by_unit(incompatible),
        count(|r| r.future_use > 0),
        sum(|r| r.recall_count),
        count(|r| r.affected.is_some()),
        count(|r| r.affected.is_some_and(|x| x.2)),
        count(|r| r.affected.is_some_and(|x| r.arms[0].invoice < x.1.invoice)),
        count(|r| r.affected.is_some_and(|x| r.arms[0].invoice > x.1.invoice)),
        sum(|r| r.tested_votes),
        sum(|r| r.flips.len()),
        sum(|r| r
            .flips
            .iter()
            .filter(|v| v.alternate_fee.is_some_and(|f| f > r.arms[0].invoice))
            .count()),
        sum(|r| r
            .flips
            .iter()
            .filter(|v| v.alternate_fee.is_some_and(|f| f < r.arms[0].invoice))
            .count()),
        sum(|r| r
            .flips
            .iter()
            .filter(|v| v.alternate_fee == Some(r.arms[0].invoice))
            .count())
    );
    let mut choices = [0; 3];
    let mut good = [0; 2];
    let mut bad = [0; 2];
    for r in rows {
        let a = r.arms[0].action as usize;
        choices[a] += 1;
        if let Some(f) = r.fork
            && r.up
            && a < 2
            && f[0].invoice != f[1].invoice
        {
            if f[a].invoice < f[1 - a].invoice {
                good[a] += 1
            } else {
                bad[a] += 1
            }
        }
    }
    println!(
        "first_actions={choices:?} uphill_right={good:?} uphill_wrong={bad:?} stop_testable={} better_extension={} strictly_best_stop={} exact_gained={}",
        count(|r| r.extension.iter().any(Option::is_some)),
        count(|r| r
            .extension
            .iter()
            .flatten()
            .any(|b| b.invoice < r.arms[0].invoice)),
        count(|r| r.extension.iter().any(Option::is_some)
            && r.extension
                .iter()
                .flatten()
                .all(|b| b.invoice > r.arms[0].invoice)),
        count(|r| !r.arms[0].exact && r.extension.iter().flatten().any(|b| b.exact))
    );
    for (name, idx) in [
        "live",
        "same_all",
        "same_direct",
        "same_sham",
        "same_frozen",
        "same_random",
        "own_all",
        "own_direct",
        "own_sham",
        "own_submit",
    ]
    .iter()
    .zip(0..)
    {
        let (mut cost, mut exact, mut attempts, mut distances, mut win, mut loss) =
            (0usize, 0usize, 0usize, 0usize, 0usize, 0usize);
        for r in rows {
            let b = if idx < 6 {
                r.arms[idx]
            } else {
                r.independent[idx - 6]
            };
            cost += usize::from(b.invoice);
            exact += usize::from(b.exact);
            attempts += b.attempts;
            distances += b.distances;
            win += usize::from(r.arms[0].invoice < b.invoice);
            loss += usize::from(r.arms[0].invoice > b.invoice);
        }
        let n = rows.len() as f64;
        println!(
            "{name} sum={cost} mean={:.5} exact={exact} attempts={:.3} distances={:.3} live_wins={win} live_losses={loss}",
            cost as f64 / n,
            attempts as f64 / n,
            distances as f64 / n
        );
    }
}
fn incompatible(r: &ResultRow, u: &Unit) -> bool {
    u.twin_without
        .is_some_and(|b| (u.without > r.arms[0].invoice) != (b > r.arms[0].invoice))
}
pub fn summary(dir: &Path) {
    for p in [Panel::Random, Panel::Narrow] {
        let mut lives = vec![];
        for m in PEOPLE {
            let block: Vec<Vec<ResultRow>> = read(dir, &format!("audit-{}-{m}.json", p.name()));
            assert_eq!(block.len(), ORDERS);
            describe(
                &format!("{} seed={m}", p.name()),
                &block.iter().flatten().collect::<Vec<_>>(),
            );
            lives.extend(block);
        }
        let mut types = [0; 4]; // irrelevant, substitutable, necessary direct, necessary upstream
        let mut up = 0;
        for life in &lives {
            assert_eq!(life.len(), N);
            for r in life {
                for v in &r.flips {
                    let earlier = &life[v.task];
                    assert!(earlier.due <= r.t);
                    let u = &earlier.units[v.unit - 2];
                    assert_eq!(u.id, v.unit);
                    assert!(u.addressed);
                    let class = if !u.path {
                        0
                    } else if u.without == earlier.arms[0].invoice {
                        1
                    } else if v.unit == earlier.source {
                        2
                    } else {
                        3
                    };
                    types[class] += 1;
                    up += usize::from(class == 3 && u.up);
                }
            }
        }
        println!(
            "{} single_flips_by_source={types:?} uphill_necessary_ancestor={up}",
            p.name()
        );
        let groups: [(&str, fn(&ResultRow) -> bool); 5] = [
            ("early", |r| r.t < 24),
            ("late", |r| r.t >= 72),
            ("stable", |r| !r.stress),
            ("expiring", |r| r.stress),
            ("all", |_| true),
        ];
        for (tag, filter) in groups {
            let rows: Vec<_> = lives.iter().flatten().filter(|r| filter(r)).collect();
            describe(&format!("{} {tag}", p.name()), &rows);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn intervention_disables_only_the_branch_using_a_write() {
        let p = [None, Some(0), Some(1), Some(1), Some(2)];
        assert_eq!(lineage(&p, 4), [4, 2, 1, 0]);
        assert!(!lineage(&p, 3).contains(&2));
        // The delivered write is used but has a same-price substitute.
        let costs = [8, 7, 6, 3, 3];
        let price = |i| {
            (0..p.len())
                .filter(|&j| !lineage(&p, j).contains(&i))
                .map(|j| costs[j])
                .min()
        };
        assert_eq!(price(2), Some(3));
        assert_eq!(price(1), Some(8));
    }
}
