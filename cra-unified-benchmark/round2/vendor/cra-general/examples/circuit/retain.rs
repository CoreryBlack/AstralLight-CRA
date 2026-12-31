//! Same D curriculum followed by a new stream with both repeated and changed environments.
use super::{stress::*, *};
use cra_general::reversible::fold::circuit::meta::retain::{Persistent, Retention::*, Session};
use std::time::Instant;
pub(super) fn run(root: &Path) -> R<()> {
    for name in ["E", "recall", "recall_reset"] {
        fs::create_dir_all(root.join(name))?;
    }
    let mut report = vec![];
    for seed in SEEDS {
        let (f, t) = base(seed)?;
        let net = f.compile(t.model())?;
        let mut prior: [Option<Persistent>; 10] = Default::default();
        let mut rng = SplitMix64::new(787800 + seed);
        let mut labels = ASSIGN[0];
        let mut ports = ASSIGN[0];
        for ix in 0..108 {
            let r = seed * 30000 + ix;
            let last = (labels, ports);
            if ix < 36 {
                labels = ASSIGN[ix as usize % 6];
                ports = if ix < 24 {
                    ASSIGN[0]
                } else {
                    ASSIGN[ix as usize / 2 % 6]
                };
            } else if rng.next_u64() % 2 == 0 {
                labels = ASSIGN[rng.next_u64() as usize % 6];
                ports = ASSIGN[rng.next_u64() as usize % 6];
            }
            let mut rows = draw_stream(438900 + r, labels);
            for (_, row) in &mut rows {
                row.input = ports.map(|j| row.input[j]);
            }
            let start = 89000 + r;
            let budget = if ix < 24 {
                fit(&net, Learner::new(Arm::B, start), &rows, usize::MAX)?.1
            } else if ix >= 72 {
                500
            } else {
                1000
            };
            let mut arms = json!({});
            for (index, (name, rule)) in [
                ("carry", Keep),
                ("transfer", Reset),
                ("E", Learned),
                ("on_error", OnError),
                ("zero", Zero),
                ("inverse", Inverted),
                ("recall", Recall),
                ("recall_reset", RecallReset),
                ("recall_keep", RecallKeep),
                ("recall_error", RecallError),
            ]
            .into_iter()
            .enumerate()
            {
                let now = Instant::now();
                let mut s = Session::new(start, budget, rule, prior[index].take());
                let mut correct = 0;
                for &(cue, row) in &rows {
                    correct +=
                        usize::from(same(s.observe(&net, cue, row)?, row.observed[0] as i64));
                }
                let ns = now.elapsed().as_nanos();
                let state = s.snapshot();
                let cost = s.agent.cost.total();
                assert!(cost <= budget);
                let packed = state.pack(&f, t.model())?;
                assert_eq!(
                    packed
                        .weights()
                        .iter()
                        .map(|(_, w)| w.numel())
                        .sum::<usize>(),
                    8478
                );
                let (restored, m) = if ix == 107 && matches!(name, "E" | "recall" | "recall_reset")
                {
                    let dir = root.join(name);
                    let path = dir.join(format!("state-{seed}.ckpt"));
                    Trainer::new(packed, *t.config())?.save_checkpoint(&path)?;
                    let loaded = Trainer::load_checkpoint(path)?;
                    let (st, m) = Persistent::unpack(&f, loaded.model())?;
                    Trainer::new(m.clone(), *t.config())?
                        .save_checkpoint(dir.join(format!("fold-{seed}.ckpt")))?;
                    fs::copy(
                        format!("{BASE}/fold-{seed}.json"),
                        dir.join(format!("fold-{seed}.json")),
                    )?;
                    (st, m)
                } else {
                    Persistent::unpack(&f, &packed)?
                };
                assert_eq!(state, restored);
                let test = score_ports(
                    &restored.state.circuit,
                    &f.compile(&m)?,
                    99500000 + r,
                    labels,
                    ports,
                );
                arms[name] = json!({"test":test,"cost":cost,"ns":ns,"correct":correct,"stats":s.stats,"state":restored,"details":s.agent.cost});
                prior[index] = Some(restored);
            }
            report.push(json!({"seed":seed,"draw":ix,"budget":budget,"repeat":last==(labels,ports),"labels":labels,"ports":ports,"arms":arms}));
        }
    }
    save(&root.join("retain.json"), json!(report))
}
