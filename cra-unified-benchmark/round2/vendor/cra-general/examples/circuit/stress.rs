//! Thirty-six environment draws, six different opaque task assignments.
//! No search after the last feedback event. Never reuse an evaluation row for training.
use super::*;

pub(super) const ASSIGN: [[usize; 3]; 6] = [
    [0, 1, 2],
    [0, 2, 1],
    [1, 0, 2],
    [1, 2, 0],
    [2, 0, 1],
    [2, 1, 0],
];

pub(super) fn draw_stream(seed: u64, labels: [usize; 3]) -> Vec<(usize, Receipt)> {
    let mut world = SplitMix64::new(seed);
    let mut rows = vec![];
    for round in 0..24 {
        let order = ASSIGN[world.next_u64() as usize % 6];
        for task in order {
            let mut x = std::array::from_fn(|_| draw(&mut world, -9, 19));
            if task == 2 && round < 4 {
                x[1] = 1
            }
            rows.push((
                labels[task],
                Receipt {
                    input: x.map(p),
                    observed: p(result(task, x)),
                },
            ));
        }
    }
    rows
}

pub(super) fn fit(
    net: &Reader,
    mut learner: Learner,
    rows: &[(usize, Receipt)],
    limit: usize,
) -> R<(Circuit, usize)> {
    let mut calls = 0;
    for &(cue, r) in rows {
        let update = learner.observe(net, cue, r, BUDGET.min(limit - calls))?;
        calls += update.calls;
    }
    assert!(calls <= limit);
    Ok((learner.circuit, calls))
}
pub(super) fn score(c: &Circuit, net: &Reader, seed: u64, labels: [usize; 3]) -> Value {
    score_ports(c, net, seed, labels, [0, 1, 2])
}
pub(super) fn score_ports(
    c: &Circuit,
    net: &Reader,
    seed: u64,
    labels: [usize; 3],
    ports: [usize; 3],
) -> Value {
    let mut rng = SplitMix64::new(seed);
    let mut complete = [0; 4];
    let mut finals = [0; 4];
    let mut steps = [0; 4];
    for family in 0..4 {
        for _ in 0..32 {
            let mut h = draw(&mut rng, 25, 100);
            let mut state = Some(p(h));
            let mut all = true;
            for _ in 0..10 {
                let k = if family == 3 {
                    rng.next_u64() as usize % 3
                } else {
                    family
                };
                let a = if k == 2 {
                    draw(&mut rng, -1, 4)
                } else {
                    draw(&mut rng, -20, 41)
                };
                let b = draw(&mut rng, 10, 43);
                state =
                    state.and_then(|s| c.tick(net, labels[k], ports.map(|j| [s, p(a), p(b)][j])));
                h = result(k, [h, a, b]);
                let good = same(state, h);
                all &= good;
                steps[family] += usize::from(good);
            }
            complete[family] += usize::from(all);
            finals[family] += usize::from(same(state, h));
        }
    }
    json!({"complete":complete,"finals":finals,"steps":steps})
}
pub(super) fn run(root: &Path) -> R<()> {
    let mut report = vec![];
    for seed in SEEDS {
        let (f, t) = base(seed)?;
        let net = f.compile(t.model())?;
        for ix in 0..12 {
            let labels = ASSIGN[ix % 6];
            let r = seed * 30000 + ix as u64;
            let rows = draw_stream(438900 + r, labels);
            let start = 89000 + r;
            let mut oracle = [0; 3];
            for (k, index) in labels.iter().enumerate() {
                oracle[*index] = k + 1
            }
            let mut budget = 0;
            let mut arms = json!({});
            for (name, agent) in [
                ("A", Learner::new(Arm::A, start)),
                ("B", Learner::new(Arm::B, start)),
                ("C_matched", Learner::new(Arm::C, start)),
                ("C", Learner::new(Arm::C, start)),
                ("informed_fixed", Learner::fixed(start, oracle)?),
            ] {
                let (model, calls) = fit(
                    &net,
                    agent,
                    &rows,
                    if name == "C_matched" {
                        budget
                    } else {
                        usize::MAX
                    },
                )?;
                if name == "B" {
                    budget = calls
                }
                let packed = model.pack(&f, t.model())?;
                let (restored, old) = Circuit::unpack(&f, &packed)?;
                assert_eq!(restored, model);
                let reader = f.compile(&old)?;
                arms[name] = json!({"calls":calls,"lengths":model.lengths(),"test":score(&restored,&reader,99500000+r,labels)});
            }
            report.push(json!({"seed":seed,"draw":ix,"labels":labels,"arms":arms}));
        }
    }
    save(&root.join("stress.json"), json!(report))
}
