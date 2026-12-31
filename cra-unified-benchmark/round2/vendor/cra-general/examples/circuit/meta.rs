//! Paired online adaptation. Held-out examples are scored only after packing.
use super::{stress::*, *};
use cra_general::reversible::fold::circuit::meta::{Agent, Mode, State};
use std::time::Instant;
pub(super) fn run(root: &Path) -> R<()> {
    for arm in ["D", "carry", "transfer"] {
        fs::create_dir_all(root.join(arm))?;
    }
    let mut report = vec![];
    for seed in SEEDS {
        let (f, t) = base(seed)?;
        let net = f.compile(t.model())?;
        let mut prior = None;
        let mut carry = None;
        let mut frozen = None;
        let mut previous_c = Circuit::new();
        for ix in 0..36 {
            let labels = ASSIGN[ix % 6];
            let r = seed * 30000 + ix as u64;
            let mut rows = draw_stream(438900 + r, labels);
            let ports = if ix < 24 {
                [0, 1, 2]
            } else {
                ASSIGN[(ix / 2) % 6]
            };
            for (_, row) in &mut rows {
                row.input = ports.map(|j| row.input[j]);
            }
            let start = 89000 + r;
            let (_, budget) = fit(&net, Learner::new(Arm::B, start), &rows, usize::MAX)?;
            let budget = if ix >= 24 { 1000 } else { budget };
            let mut arms = json!({});
            for (name, limit) in [
                ("C", budget),
                ("C_all", budget),
                ("C_carry", budget),
                ("C_free", usize::MAX),
            ] {
                let now = Instant::now();
                let mut c = Learner::new(Arm::C, start);
                if name == "C_carry" {
                    c.circuit = previous_c.clone();
                }
                let mut n = [0; 3];
                let (mut search, mut overhead) = (0, 0);
                for &(k, row) in &rows {
                    n[k] += 1;
                    let cost = c.circuit.lengths()[k] * (1 + n[k]);
                    let charged = if matches!(name, "C_all" | "C_carry") {
                        overhead + cost
                    } else {
                        0
                    };
                    if charged > limit - search {
                        break;
                    }
                    overhead += cost;
                    search += c
                        .observe(&net, k, row, BUDGET.min(limit - search - charged))?
                        .calls;
                }
                let elapsed = now.elapsed().as_nanos();
                if name == "C_carry" {
                    previous_c = c.circuit.clone();
                }
                let (restored, m) = Circuit::unpack(&f, &c.circuit.pack(&f, t.model())?)?;
                arms[name] = json!({"ns":elapsed,"search":search,"cost":search+overhead,"test":score_ports(&restored,&f.compile(&m)?,99500000+r,labels,ports)});
            }
            for (name, mode) in [
                ("transfer", Mode::Full),
                ("carry", Mode::Full),
                ("carry_frozen", Mode::Frozen),
                ("D", Mode::Full),
                ("no_rank", Mode::Frozen),
                ("no_composite", Mode::AtomicOnly),
                ("no_cache", Mode::Forget),
            ] {
                let now = Instant::now();
                let mut a = Agent::new(start, mode, budget);
                if name == "transfer" {
                    if let Some(previous) = &prior {
                        a.inherit_policy(previous);
                    }
                }
                if let Some(state) = match name {
                    "carry" => carry.clone(),
                    "carry_frozen" => frozen.clone(),
                    _ => None,
                } {
                    a.state = state;
                }
                let mut log = vec![];
                let mut profile = 0;
                for &(k, row) in &rows {
                    let before = a.cost.commits + a.cost.revoked;
                    let pred = a.observe(&net, k, row)?;
                    if a.cost.commits + a.cost.revoked != before {
                        let at = Instant::now();
                        log.push((k, row.input, row.observed, pred, a.state.clone()));
                        profile += at.elapsed().as_nanos();
                    }
                }
                let elapsed = now.elapsed().as_nanos() - profile;
                if name == "transfer" {
                    prior = Some(a.state.clone());
                }
                assert!(a.cost.total() <= budget);
                let packed = a.state.pack(&f, t.model())?;
                assert_eq!(
                    packed
                        .weights()
                        .iter()
                        .map(|(_, w)| w.numel())
                        .sum::<usize>(),
                    8478
                );
                let dir = root.join(name);
                let (restored, m) = if (ix == 0 && name == "D")
                    || (ix == 35 && matches!(name, "carry" | "transfer"))
                {
                    let path = dir.join(format!("state-{seed}.ckpt"));
                    Trainer::new(packed, *t.config())?.save_checkpoint(&path)?;
                    let loaded = Trainer::load_checkpoint(path)?;
                    let (s, model) = State::unpack(&f, loaded.model())?;
                    Trainer::new(model.clone(), *t.config())?
                        .save_checkpoint(dir.join(format!("fold-{seed}.ckpt")))?;
                    fs::copy(
                        format!("{BASE}/fold-{seed}.json"),
                        dir.join(format!("fold-{seed}.json")),
                    )?;
                    save(&dir.join(format!("trace-{seed}.json")), json!(log))?;
                    (s, model)
                } else {
                    State::unpack(&f, &packed)?
                };
                assert_eq!(restored, a.state);
                match name {
                    "carry" => carry = Some(restored.clone()),
                    "carry_frozen" => frozen = Some(restored.clone()),
                    _ => (),
                }
                arms[name] = json!({"ns":elapsed,"cost":a.cost.total(),"details":a.cost,"state":restored,"test":score_ports(&restored.circuit,&f.compile(&m)?,99500000+r,labels,ports)});
            }
            report.push(json!({"seed":seed,"draw":ix,"ports":ports,"budget":budget,"arms":arms}));
        }
    }
    save(&root.join("meta.json"), json!(report))
}
