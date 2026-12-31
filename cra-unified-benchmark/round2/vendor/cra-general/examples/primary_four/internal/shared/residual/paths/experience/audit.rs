//! Post-commit estimates at the same prefix, using real randomized receipts.
use super::*;
use state::State;

#[derive(Default, Clone, Copy)]
struct ResultCounts {
    count: usize,
    ahead: usize,
    behind: usize,
    newly_first: usize,
    lost_first: usize,
    first: usize,
    gain: i64,
    reciprocal: f64,
}
impl ResultCounts {
    fn add(&mut self, previous: usize, next: usize) {
        self.count += 1;
        self.ahead += usize::from(next < previous);
        self.behind += usize::from(next > previous);
        self.newly_first += usize::from(next == 1 && previous > 1);
        self.lost_first += usize::from(next > 1 && previous == 1);
        self.first += usize::from(next == 1);
        self.gain += previous as i64 - next as i64;
        self.reciprocal += 1. / next as f64;
    }
    fn summary(&self) -> Value {
        let n = self.count as f64;
        json!({"observations":self.count,"first":self.first,"top1":self.first as f64/n,
            "improved":self.ahead,"worsened":self.behind,"gained_top1":self.newly_first,
            "lost_top1":self.lost_first,"mrr":self.reciprocal/n,"net_passed":self.gain as f64/n})
    }
}
#[derive(Default, Clone, Copy)]
struct Comparison {
    policy: ResultCounts,
    other: ResultCounts,
    higher: usize,
    lower: usize,
    same_question: usize,
    policy_only: usize,
    random_only: usize,
}
impl Comparison {
    fn add(&mut self, before: usize, actual: usize, alt: usize, same: bool) {
        self.policy.add(before, actual);
        self.other.add(before, alt);
        self.higher += usize::from(actual < alt);
        self.lower += usize::from(actual > alt);
        self.same_question += usize::from(same);
        self.policy_only += usize::from(actual == 1 && alt != 1);
        self.random_only += usize::from(actual != 1 && alt == 1);
    }
    fn report(&self) -> Value {
        json!({"prefixes":self.policy.count/5,"learned":self.policy.summary(),"random":self.other.summary(),
        "higher":self.higher,"lower":self.lower,"same_question":self.same_question,
        "learned_only_first":self.policy_only,"random_only_first":self.random_only})
    }
}
pub(in super::super) fn margins(root: &Path) -> Fallible<()> {
    let cases = load_cases(root)?;
    let mut banks = BTreeMap::new();
    for s in [11, 23, 37] {
        let bank: Vec<Prior> = policy::read(&root.join(s.to_string()).join("bank.json"))?;
        banks.insert(s, bank);
    }
    let mut comparisons: BTreeMap<&str, [Comparison; 7]> = BTreeMap::new();
    for r in cases.iter().filter(|c| fault(c)) {
        let bank = &banks[&r.key.seed];
        let c = &r.c;
        let chosen = &c.choices[0].levels;
        let receipt = |id| {
            c.outcomes
                .iter()
                .find(|o| o.id == id)
                .cloned()
                .ok_or("missing matched receipt")
        };
        let mut obs = vec![receipt(c.ids[0])?, receipt(c.ids[1])?];
        for step in 0..6 {
            let id = chosen[step].chosen.ok_or("missing next choice")?;
            let before = rank(&chosen[step], r.key.row);
            let actual = rank(&chosen[step + 1], r.key.row);
            for other in &c.choices[4..] {
                let alt = other
                    .levels
                    .iter()
                    .filter_map(|s| s.chosen)
                    .find(|&a| !obs.iter().any(|o| o.id == a))
                    .ok_or("no matched alternative")?;
                obs.push(receipt(alt)?);
                let t = State::new(bank, &obs);
                let new_rank = if t.scores[t.order[0]] <= t.scores[t.order[1]].max(1e-15) {
                    32
                } else {
                    t.order.iter().position(|&j| j == r.key.row).unwrap() + 1
                };
                obs.pop();
                if id == alt && new_rank != actual {
                    return Err("inconsistent observation".into());
                }
                for name in ["damage", r.key.condition.as_str()] {
                    let group = comparisons.entry(name).or_default();
                    for i in [step, 6] {
                        group[i].add(before, actual, new_rank, id == alt);
                    }
                }
            }
            obs.push(receipt(id)?);
        }
    }
    let mut report = json!({});
    for (k, steps) in comparisons {
        report[k] = json!({"steps":steps[..6].iter().map(Comparison::report).collect::<Vec<_>>(),"pooled":steps[6].report()});
    }
    println!("{}", serde_json::to_string_pretty(&report)?);
    Ok(())
}
