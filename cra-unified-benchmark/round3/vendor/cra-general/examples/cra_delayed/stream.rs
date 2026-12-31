use super::*;
use codec::{Bus, Codec, Reference, Trace};
use experience::Act;
pub const N: usize = 96;
pub const GAP: usize = 14;
pub fn key(m: usize, i: usize, t: usize) -> u64 {
    SplitMix64::new(job(m, i, t) ^ 0x34a1e13c48).next_u64()
}
pub fn due(k: u64, t: usize) -> usize {
    t + 3 + pick(&mut SplitMix64::new(k ^ 0xab41a), 12)
}

// Sensors expose opaque read/write activations, not graph identifiers.
// The startup quote has no associated decision; the first extension is
// common to all policies. Event i>=2 was produced by decision i-2.
pub struct Ticket {
    pub key: u64,
    pub base: Map,
    pub trace: Trace,
    pub run: RunLog,
}
pub fn capture(
    k: u64,
    begin: &walk::Walk,
    r: RunLog,
    m: &Memory,
    bus: &Bus,
    c: &mut Codec,
) -> Ticket {
    let probes = &begin.steps[..r.probes];
    let best = probes.iter().min_by_key(|s| s.fee).unwrap();
    let base = best.state;
    let mut events = vec![(
        bus.read(ID, false),
        bus.put([base, probes[0].state, probes[probes.len() - 1].state]),
    )];
    let mut states: Vec<_> = probes.iter().map(|s| s.state).collect();
    for step in &r.steps {
        let input = step.parent.checked_sub(1).map_or(ID, |i| states[i]);
        let op = m.items[step.row - 1].effect;
        assert_eq!(step.state, compose(input, op));
        events.push((
            bus.read(input, false),
            bus.put([step.state, op, *states.last().unwrap()]),
        ));
        states.push(step.state);
    }
    let trace = c.trace(&events);
    Ticket {
        key: k,
        base,
        trace,
        run: r,
    }
}
impl Ticket {
    pub fn map(&self, i: usize) -> Map {
        if i == 0 {
            self.base
        } else {
            self.run.steps[i - 1].state
        }
    }
    pub fn elapsed(&self) -> usize {
        self.run.steps.len().saturating_sub(1)
    }
    pub fn len(&self) -> usize {
        1 + self.run.steps.len()
    }
    // In the delayed order the receiving party can use any stored offer,
    // not merely the original low bidder. The routing goal is unchanged
    // but acceptable alternatives are independently redrawn.
    pub fn dispatch(&self) -> (usize, u16) {
        let mut w = World::new(self.key);
        w.market = contract(self.key, 1);
        let j = (0..self.len())
            .min_by_key(|&i| w.invoice(self.map(i), self.elapsed()))
            .unwrap();
        (j, w.invoice(self.map(j), self.elapsed()))
    }
}
#[derive(Clone, Serialize, Deserialize, PartialEq, Eq, Debug)]
pub struct Record {
    pub due: usize,
    pub run: RunLog,
    pub base: Map,
    pub read: Map,
    pub invoice: u16,
    pub links: Vec<Option<Reference>>,
    pub reference: Option<Reference>,
    pub addressed: Vec<usize>,
}
pub fn settle(c: &mut Codec, bus: &Bus, t: usize, old: Ticket) -> Record {
    // The environment observes the executing offer; only the changed
    // state on the output bus and the invoice cross back to memory.
    let (j, invoice) = old.dispatch();
    let read = bus.read(old.map(j), true);
    let reference = c.settle(&old.trace, read);
    let addressed = old.trace.references(reference);
    Record {
        due: due(old.key, t),
        run: old.run,
        base: old.base,
        invoice,
        read,
        links: old.trace.links,
        reference,
        addressed,
    }
}
#[derive(Clone, Copy)]
pub enum Store {
    Recall,
    All,
    Last,
    Permuted,
    TicketOnly,
}
pub fn append(bank: &mut Bank, r: &Record, mode: Store, k: u64) {
    let mut selected = r.addressed.clone();
    if matches!(mode, Store::Permuted) {
        let mut alternatives: Vec<_> = (2..=r.run.steps.len()).collect();
        shuffle(&mut alternatives, &mut SplitMix64::new(k ^ 0x57a4e2));
        alternatives.truncate(selected.iter().filter(|&&j| j >= 2).count());
        selected = alternatives;
    }
    if matches!(mode, Store::TicketOnly) {
        selected.clear();
    }
    if matches!(mode, Store::Last) {
        selected.truncate(1);
    }
    // The final submit is the enclosing transaction, identical in all
    // arms. Internal actions are accessible through the stored references.
    let mut entry = r.run.clone();
    entry.invoice = r.invoice;
    entry.events = r
        .run
        .events
        .iter()
        .enumerate()
        .filter(|(i, e)| {
            matches!(mode, Store::All) || e.action == Act::Submit || selected.contains(&(i + 2))
        })
        .map(|(_, e)| e.clone())
        .collect();
    bank.remember(&entry);
}
pub fn bank(prior: &[RunLog]) -> Bank {
    let mut h = Bank::default();
    for r in prior {
        h.remember(r);
    }
    h
}
pub fn bus(m: usize, i: usize) -> Bus {
    Bus::new(key(m, i, 0) ^ 0x11252bd1)
}
pub fn roll(mem: &mut Memory, prior: &[RunLog], m: usize, i: usize, mode: Store) -> Vec<Record> {
    let mut h = bank(prior);
    let mut dict = Codec::default();
    let ports = bus(m, i);
    let mut pending: Vec<Option<Ticket>> = vec![];
    let mut rows: Vec<_> = (0..N).map(|_| None).collect();
    for clock in 0..N + GAP {
        for t in clock.saturating_sub(GAP)..clock.min(N) {
            let k = key(m, i, t);
            if due(k, t) != clock {
                continue;
            }
            let record = settle(&mut dict, &ports, t, pending[t].take().unwrap());
            append(&mut h, &record, mode, k);
            rows[t] = Some(record);
        }
        if clock >= N {
            continue;
        }
        let k = key(m, i, clock);
        let w = World::new(k);
        let start = walk::begin(mem, k, &w);
        let run = start.clone().run(mem, &w, &h, Policy::Recall, None);
        pending.push(Some(capture(k, &start, run, mem, &ports, &mut dict)));
    }
    assert!(pending.iter().all(Option::is_none));
    rows.into_iter().map(Option::unwrap).collect()
}
pub fn record(dir: &Path, p: Panel, m: usize) {
    let rows: Vec<_> = super::prior(p, m)
        .into_iter()
        .enumerate()
        .map(|(i, (mut mem, h))| roll(&mut mem, &h, m, i, Store::Recall))
        .collect();
    save(dir, &format!("live-{}-{m}.json", p.name()), &rows);
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn no_ticket_arrives_at_its_own_decision_and_no_tail_is_lost() {
        let mut seen = [0; N];
        for clock in 0..N + GAP {
            for t in clock.saturating_sub(GAP)..clock.min(N) {
                if due(key(11, 0, t), t) == clock {
                    assert!((3..=GAP).contains(&(clock - t)));
                    seen[t] += 1;
                }
            }
        }
        assert_eq!(seen, [1; N]);
    }
}
