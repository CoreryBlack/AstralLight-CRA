//! Offline labels cannot participate in candidate search or acquisition.
use super::*;
#[derive(Deserialize)]
struct Label {
    truth: usize,
    target: Map,
    strict: bool,
}
#[derive(Deserialize)]
struct Old {
    batches: Vec<Vec<Label>>,
}
#[derive(Debug, Default, Serialize)]
struct Counts {
    // [n,exact old,incorrect old,buy]
    current: [usize; 4],
    dormant: [usize; 4],
    compose: [usize; 4],
    gap: [usize; 4],
    strict: [usize; 4],
    old_exact: usize,
    wrong: usize,
    paid: usize,
    new_cost: usize,
    attempts: usize,
    calls: usize,
}
fn classify(h: &History, lib: &[Map], goal: Map) -> usize {
    if execute(lib, &h.current) == goal {
        0
    } else if lib.contains(&goal) || h.used.iter().any(|p| execute(lib, p) == goal) {
        1
    }
    // The frozen eight generate all permutations fixing 0. Adding any
    // permutation moving 0 generates all eight-state permutations.
    else if goal[0] == 0 || lib.iter().any(|g| g[0] != 0) {
        2
    } else {
        3
    }
}
impl Counts {
    fn add(
        &mut self,
        c: &actor::Choice,
        lib: &[Map],
        kind: usize,
        strict: bool,
        goal: Map,
        fresh: &[Market],
    ) -> bool {
        let out = execute(lib, &c.route);
        let hit = !c.license && out == goal;
        let k = if c.license {
            3
        } else if hit {
            1
        } else {
            2
        };
        let class = match kind {
            0 => &mut self.current,
            1 => &mut self.dormant,
            2 => &mut self.compose,
            3 => &mut self.gap,
            _ => unreachable!(),
        };
        class[0] += 1;
        class[k] += 1;
        if strict {
            self.strict[0] += 1;
            self.strict[k] += 1;
        }
        self.old_exact += usize::from(hit);
        self.wrong += usize::from(!c.license && !hit);
        self.paid += usize::from(c.license);
        self.new_cost += if c.license {
            PRICE as usize
        } else {
            fresh.iter().map(|j| j.bill(out) as usize).sum()
        };
        self.attempts += c.trials;
        self.calls += c.calls;
        hit
    }
}
#[derive(Default, Serialize)]
struct Report {
    arms: [Counts; 7],
    traffic: Traffic,
    // composable targets, actor vs approximate [both, baseline, approx, neither]
    paired: [usize; 4],
    agreement: usize,
    hit_origin: [usize; 3],
    by_subject: Vec<(usize, usize, usize, usize)>,
}
impl Traffic {
    fn merge(&mut self, v: &Self) {
        self.queries += v.queries;
        self.returned += v.returned;
        self.approx += v.approx;
        self.exact += v.exact;
        self.build += v.build;
        self.overlap += v.overlap;
        self.from_past += v.from_past;
        self.rows = self.rows.max(v.rows);
    }
}
fn grade(dir: &Path, variant: &str) -> Report {
    let mut stats = Report::default();
    for m in PEOPLE {
        let mut sub = [0; 3];
        let rows: Vec<Vec<Batch>> = read(dir, &format!("assoc-{m}-{variant}.json"));
        let eligibility: Vec<Old> = read(Path::new(ARCHIVE), &format!("audit-{m}.json"));
        let base = frozen(m);
        assert_eq!(rows.len(), ORDERS);
        for (i, f) in base.iter().enumerate() {
            let init = &f.retained[..8];
            let mut lib = init.to_vec();
            let mut h = History::new(8);
            let mut alt = lib.clone();
            let mut state = h.clone();
            let mut test_rng = SplitMix64::new(f.seed ^ 0xdaa48c);
            for (t, goals) in stream(init, f.seed).into_iter().enumerate() {
                let line = &rows[i][t];
                let snap = &f.batches[t];
                let jobs = markets(&goals, snap.market_seed);
                stats.traffic.merge(&line.traffic);
                for (j, goal) in goals.iter().copied().enumerate() {
                    let fresh = markets(&[goal; 8], test_rng.next_u64());
                    let lbl = &eligibility[i].batches[t][j];
                    assert_eq!((lbl.truth, lbl.target), (classify(&h, &lib, goal), goal));
                    let mut hits = [false; 7];
                    for (k, run) in [
                        &snap.active,
                        &line.prefix,
                        &line.random,
                        &line.shuffled,
                        &line.scan,
                        &line.hnsw,
                        &line.live,
                    ]
                    .iter()
                    .enumerate()
                    {
                        let c = &run.offers[j];
                        let (book, class) = if k == 6 {
                            (&alt, classify(&state, &alt, goal))
                        } else {
                            (&lib, lbl.truth)
                        };
                        assert_eq!(jobs[j].bill(execute(book, &c.route)), c.bill);
                        assert_eq!(c.license, PRICE < c.bill);
                        hits[k] =
                            stats.arms[k].add(c, book, class, k != 6 && lbl.strict, goal, &fresh);
                    }
                    let a = &line.hnsw.offers[j];
                    let e = &line.scan.offers[j];
                    stats.agreement += usize::from(a.route == e.route && a.license == e.license);
                    if lbl.truth == 2 && hits[5] {
                        let slot = match line.origin[j] {
                            None => 0,
                            Some(false) => 1,
                            Some(true) => 2,
                        };
                        stats.hit_origin[slot] += 1;
                    }
                    if lbl.truth == 2 {
                        stats.paired[2 * usize::from(!hits[0]) + usize::from(!hits[5])] += 1;
                        for (v, k) in sub.iter_mut().zip([0, 5, 4]) {
                            *v += usize::from(hits[k]);
                        }
                    }
                }
                for run in [
                    &line.random,
                    &line.shuffled,
                    &line.scan,
                    &line.hnsw,
                    &line.live,
                ] {
                    assert_eq!(
                        run.offers.iter().map(|c| c.trials).sum::<usize>() + run.unused,
                        N * actor::SLOTS
                    );
                }
                install(&mut lib, &mut h, &snap.active, &goals);
                install(&mut alt, &mut state, &line.live, &goals);
            }
        }
        stats.by_subject.push((m, sub[0], sub[1], sub[2]));
    }
    stats
}
pub(super) fn audit(dir: &Path) {
    for variant in ["simple", "diverse", "temporal", "chain"] {
        let out = grade(dir, variant);
        println!(
            "variant={variant} counts [n, exact reuse, wrong reuse, purchases] {:?}",
            out.traffic
        );
        for (k, name) in [
            "baseline",
            "prefix",
            "random",
            "shifted",
            "exact",
            "hnsw",
            "continuous_hnsw",
        ]
        .iter()
        .enumerate()
        {
            println!("{name} {:?}", out.arms[k]);
        }
        println!(
            "paired[both,base,hnsw,neither]={:?} exact_action_agreement={} subject[m,base,hnsw,exact]={:?}",
            out.paired, out.agreement, out.by_subject
        );
        println!(
            "composed_hit_origin[prefix,same_batch,prior_batch]={:?}",
            out.hit_origin
        );
        save(dir, &format!("audit-{variant}.json"), &out);
    }
}
