//! Paired scores and work accounting on the same pre-decision memory.
use super::*;
use audit::Case;
use search::{Stop, Trial};
const LABELS: [&str; 9] = [
    "live",
    "continue",
    "prune_rise",
    "static",
    "three_and_12",
    "hide_past_rise",
    "uniform",
    "mask_same_count",
    "three_only",
];
type Pair = (Case, Trial);

fn report(label: &str, rows: &[Pair]) {
    let count = |f: fn(&Case, &Trial) -> bool| rows.iter().filter(|(c, r)| f(c, r)).count();
    let mut ports: Vec<_> = rows
        .iter()
        .filter(|(c, _)| c.exact[0])
        .map(|(c, _)| c.ports)
        .collect();
    ports.sort_unstable();
    println!(
        "\n[{label}] n={} inaccessible={} unseen_exact={} min4_eligible={} min4_exact={} depth4_exact={} max_depth={} over12_exact={} ports_exact_lower_median={} ports_exact_max={}",
        rows.len(),
        count(|c, _| c.shortest.is_none()),
        count(|c, _| c.exact[0] && c.unseen),
        count(|c, _| c.shortest >= Some(4)),
        count(|c, _| c.shortest >= Some(4) && c.exact[0]),
        count(|c, _| c.depth >= 4 && c.exact[0]),
        rows.iter()
            .filter(|(c, _)| c.exact[0])
            .map(|(c, _)| c.depth)
            .max()
            .unwrap_or_default(),
        count(|c, _| c.exact[0] && c.ports > 12),
        ports
            .get(ports.len().saturating_sub(1) / 2)
            .copied()
            .unwrap_or_default(),
        ports.last().copied().unwrap_or_default()
    );
    println!(
        "arm exact false_after_2 continue_only arm_only calls distances candidates expanded_port_work min4_exact"
    );
    for (i, name) in LABELS.iter().enumerate() {
        let mut v = [0u64; 9];
        for (c, r) in rows {
            let w = audit::arms(r)[i].work;
            let fields = [
                c.exact[i] as usize,
                (c.accepted[i] && !c.exact[i]) as usize,
                (c.exact[1] && !c.exact[i]) as usize,
                (!c.exact[1] && c.exact[i]) as usize,
                w.used,
                w.distances,
                w.proposals,
                w.ports,
                (c.shortest >= Some(4) && c.exact[i]) as usize,
            ];
            for (tot, n) in v.iter_mut().zip(fields) {
                *tot += n as u64;
            }
        }
        println!("{} {}", name, v.map(|x| x.to_string()).join(" "));
    }
    println!(
        "exact_with_rise={} delayed_drop_fails={} delayed_new_drop_fails={} prune_missed_rise={} past_rise_exact={} past_rise_hide_missed={} past_rise_reuse_drop_fails={} hidden_exposed={} saved_prefix_work={}",
        count(|c, _| c.exact[0] && !c.rises.is_empty()),
        count(|c, _| c.exact[0]
            && c.rises
                .iter()
                .any(|u| u.next > u.id + 1 && u.drop_fee > PRICE)),
        count(|c, _| c.exact[0]
            && c.rises
                .iter()
                .any(|u| u.next > u.id + 1 && u.drop_fee > PRICE && u.new_state)),
        count(|c, _| c.exact[0] && !c.rises.is_empty() && !c.exact[2]),
        count(|c, _| c.exact[0] && !c.past.is_empty()),
        count(|c, _| c.exact[0] && !c.past.is_empty() && !c.exact[5]),
        count(|c, _| c.exact[0] && c.past.iter().any(|v| v.3 > PRICE)),
        count(|c, _| c.saved_at_start > 0),
        rows.iter().map(|(c, _)| c.expanded_rises).sum::<usize>()
    );
    let reasons = [Stop::Floor, Stop::Opportunity, Stop::Meter, Stop::Exhausted].map(|stop| {
        rows.iter()
            .filter(|(_, r)| r.live.work.reason == stop)
            .count()
    });
    let missed = count(|c, _| c.exact[1] && !c.exact[0]);
    let saved: usize = rows.iter().map(|(c, _)| c.extra).sum();
    let wrong = [1, 2, 3].map(|k| {
        rows.iter()
            .filter(|(c, _)| !c.exact[0] && c.fees[..k].iter().all(|&x| x <= PRICE))
            .count()
    });
    println!(
        "floor_opportunity_meter_exhausted={reasons:?} feedback_saved={saved} lowered_by_continuation={} missed_exact={missed} false_accepts_before_after1_after2={wrong:?} wrong_at_floor={} heldout_failures={}",
        count(|c, _| c.early_gain > 0),
        count(|c, _| c.fees[0] == 0 && !c.exact[0]),
        count(|c, _| c.accepted[0] && c.heldout.iter().any(|&v| v > 0))
    );
    // For each voluntary stop, compare with other cases that were still
    // actively running at that same total number of bills. Descriptive only.
    let mut at_risk = 0.0;
    let mut matched = 0;
    for (_, r) in rows
        .iter()
        .filter(|(_, r)| r.live.work.reason == Stop::Opportunity)
    {
        let t = r.live.work.used;
        let mut risk = 0;
        let mut hit = 0;
        for (a, b) in rows {
            if b.live.work.probes <= t && b.live.work.used > t {
                risk += 1;
                hit += usize::from(a.exact[1]);
            }
        }
        if risk > 0 {
            matched += 1;
            at_risk += hit as f64 / risk as f64;
        }
    }
    println!("time_matched_other_hits={at_risk:.3} matched={matched}");
}

pub fn run(dir: &Path) {
    for panel in [Panel::Random, Panel::Depth, Panel::Narrow] {
        let mut all = vec![];
        for m in PEOPLE {
            let mut rows = vec![];
            let cases: Vec<Vec<Case>> = read(dir, &format!("audit-{}-{m}.json", panel.name()));
            let trials: Vec<Vec<Trial>> = read(dir, &format!("plans-{}-{m}.json", panel.name()));
            assert_eq!((cases.len(), trials.len()), (ORDERS, ORDERS));
            for (a, b) in cases.into_iter().zip(trials) {
                assert_eq!(a.len(), b.len());
                rows.extend(a.into_iter().zip(b));
            }
            report(&format!("{}-{m}", panel.name()), &rows);
            all.extend(rows);
        }
        report(panel.name(), &all);
    }
}
