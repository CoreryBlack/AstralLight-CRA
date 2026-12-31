use super::*;
use cra_general::reversible::fold::circuit::{
    address::{Address, Binding},
    meta::retain::Persistent,
};
const E: &str = "experiments/runs/cra-retain-v1/paired/recall";
pub(super) struct World {
    roles: [usize; 3],
    tasks: [usize; 3],
    n: usize,
}
impl World {
    pub(super) fn new(rng: &mut SplitMix64, n: usize) -> Self {
        let mut ids: Vec<_> = (0..n).collect();
        for i in 0..3 {
            ids.swap(i, i + rng.next_u64() as usize % (n - i));
        }
        Self {
            roles: [ids[0], ids[1], ids[2]],
            tasks: super::stress::ASSIGN[rng.next_u64() as usize % 6],
            n,
        }
    }
    pub(super) fn shift(&mut self, rng: &mut SplitMix64) {
        let i = rng.next_u64() as usize % 3;
        let j = (i + 1 + rng.next_u64() as usize % 2) % 3;
        if rng.next_u64() % 2 == 0 {
            self.roles.swap(i, j)
        } else {
            self.tasks.swap(i, j)
        }
    }
    pub(super) fn answer(&self, c: usize, x: &[f64]) -> f64 {
        result(self.tasks[c], self.roles.map(|i| x[i] as i64)) as f64
    }
    fn input(&self, rng: &mut SplitMix64, x: [i64; 3]) -> Vec<Option<Point>> {
        let mut values: Vec<_> = (0..self.n).map(|_| Some(p(draw(rng, -100, 201)))).collect();
        for (i, id) in self.roles.iter().enumerate() {
            values[*id] = Some(p(x[i]))
        }
        values
    }
}
pub(super) fn test(a: &Address, net: &Reader, b: &Binding, w: &World, seed: u64) -> Value {
    test_with(b, w, seed, |c, input| a.tick(net, b, c, input))
}
pub(super) fn test_with(
    b: &Binding,
    w: &World,
    seed: u64,
    tick: impl Fn(usize, &[Option<Point>]) -> Option<Point>,
) -> Value {
    let mut rng = SplitMix64::new(seed);
    let (mut steps, mut complete, mut finals) = (0, 0, 0);
    for i in 0..128 {
        let mut h = draw(&mut rng, 25, 100);
        let mut state = Some(p(h));
        let mut all = true;
        for _ in 0..10 {
            let c = if i < 96 {
                i / 32
            } else {
                rng.next_u64() as usize % 3
            };
            let k = w.tasks[c];
            let x = [
                h,
                if k == 2 {
                    draw(&mut rng, -1, 4)
                } else {
                    draw(&mut rng, -20, 41)
                },
                draw(&mut rng, 10, 43),
            ];
            let mut input = w.input(&mut rng, x);
            input[w.roles[0]] = state;
            state = state.and_then(|_| tick(c, &input));
            h = result(k, x);
            let ok = same(state, h);
            steps += usize::from(ok);
            all &= ok;
        }
        complete += usize::from(all);
        finals += usize::from(same(state, h));
    }
    let (mut abstain, mut answered, mut irrelevant) = (0, 0, 0);
    for c in 0..3 {
        for j in 0..w.n {
            let mut input = w.input(&mut rng, [7, 3, 13]);
            input[j] = None;
            let y = tick(c, &input);
            let needed = w.roles[..if w.tasks[c] == 0 { 2 } else { 3 }].contains(&j);
            if needed {
                abstain += usize::from(y.is_none());
            } else {
                irrelevant += 1;
                answered += usize::from(same(y, result(w.tasks[c], [7, 3, 13])))
            }
        }
    }
    json!({"steps":steps,"complete":complete,"finals":finals,"abstain":abstain,"answered":answered,"irrelevant":irrelevant,"binding":b})
}
pub(super) fn run(root: &Path) -> R<()> {
    let dir = root.join("F");
    fs::create_dir_all(&dir)?;
    let mut report = vec![];
    let mut previous = vec![];
    for seed in SEEDS {
        let (f, t) = base(seed)?;
        let prev = Trainer::load_checkpoint(format!("{E}/state-{seed}.ckpt"))?;
        let (bank, old) = Persistent::unpack(&f, prev.model())?;
        let net = f.compile(&old)?;
        let mut a = Address::new(bank);
        let mut rng = SplitMix64::new(seed + 881145);
        let mut log = vec![];
        for ix in 0..96 {
            let n = if ix < 48 { 3 } else { 5 };
            let w = World::new(&mut rng, n);
            let e = a.probe(&net, n, |c, x| w.answer(c, x))?;
            let rows: Vec<_> = (0..24)
                .map(|j| {
                    let x: Vec<_> = (0..n).map(|_| draw(&mut rng, -4, 9) as f64).collect();
                    let y = w.answer(j % 3, &x);
                    (j % 3, x, y)
                })
                .collect();
            let loss = a.train(&net, &e, &rows)?;
            log.push((loss, a.weights));
        }
        save(&dir.join(format!("learn-{seed}.json")), json!(log))?;
        let packed = a.pack(&f, &old)?;
        assert_eq!(
            packed
                .weights()
                .iter()
                .map(|(_, w)| w.numel())
                .sum::<usize>(),
            8478
        );
        let path = dir.join(format!("state-{seed}.ckpt"));
        Trainer::new(packed, *t.config())?.save_checkpoint(&path)?;
        let loaded = Trainer::load_checkpoint(path)?;
        let (restored, m) = Address::unpack(&f, loaded.model())?;
        assert_eq!(a, restored);
        let net = f.compile(&m)?;
        Trainer::new(m, *t.config())?.save_checkpoint(dir.join(format!("fold-{seed}.ckpt")))?;
        fs::copy(
            format!("{BASE}/fold-{seed}.json"),
            dir.join(format!("fold-{seed}.json")),
        )?;
        // Post-training replay of E's last evaluation draws, without reading its
        // test outputs. Only the environment can see labels and roles.
        let mut history_rng = SplitMix64::new(787800 + seed);
        let mut labels = stress::ASSIGN[35 % 6];
        let mut ports = stress::ASSIGN[35 / 2 % 6];
        for ix in 36..108 {
            if history_rng.next_u64() % 2 == 0 {
                labels = stress::ASSIGN[history_rng.next_u64() as usize % 6];
                ports = stress::ASSIGN[history_rng.next_u64() as usize % 6];
            }
            if ix < 72 {
                continue;
            }
            let mut calls = 0;
            let e = restored.probe(&net, 3, |c, x| {
                calls += 1;
                let mut raw = [0; 3];
                for j in 0..3 {
                    raw[ports[j]] = x[j] as i64;
                }
                result(labels.iter().position(|&k| k == c).unwrap(), raw) as f64
            })?;
            let binding = restored.bind(&e);
            let mut draws = SplitMix64::new(99500000 + seed * 30000 + ix);
            let (mut steps, mut complete, mut finals) = (0, 0, 0);
            for family in 0..4 {
                for _ in 0..32 {
                    let mut h = draw(&mut draws, 25, 100);
                    let mut state = Some(p(h));
                    let mut all = true;
                    for _ in 0..10 {
                        let k = if family == 3 {
                            draws.next_u64() as usize % 3
                        } else {
                            family
                        };
                        let x = if k == 2 {
                            draw(&mut draws, -1, 4)
                        } else {
                            draw(&mut draws, -20, 41)
                        };
                        let y = draw(&mut draws, 10, 43);
                        state = state.and_then(|s| {
                            restored.tick(
                                &net,
                                &binding,
                                labels[k],
                                &ports.map(|j| Some([s, p(x), p(y)][j])),
                            )
                        });
                        h = result(k, [h, x, y]);
                        let ok = same(state, h);
                        steps += usize::from(ok);
                        all &= ok;
                    }
                    complete += usize::from(all);
                    finals += usize::from(same(state, h));
                }
            }
            previous.push(json!({"seed":seed,"draw":ix,"labels":labels,"ports":ports,"calls":calls,"steps":steps,"complete":complete,"finals":finals}));
        }
        let mut rng = SplitMix64::new(seed + 912413);
        for n in [3, 5, 8] {
            for ix in 0..12 {
                let w = World::new(&mut rng, n);
                let e = restored.probe(&net, n, |c, x| w.answer(c, x))?;
                let shuffled = restored.probe(&net, n, |c, x| w.answer((c + 1) % 3, x))?;
                let mut noise = SplitMix64::new(seed * 750000 + n as u64 * 500 + ix);
                let noisy = restored.probe(&net, n, |c, x| {
                    w.answer(c, x) + draw(&mut noise, -50, 101) as f64 / 100.
                })?;
                let mut arms = json!({});
                for (name, weights) in [
                    ("F", a.weights),
                    ("noisy", a.weights),
                    ("fixed_noisy", [2., -1., -1.]),
                    ("dot", [1., 0., 0.]),
                    ("fixed", [2., -1., -1.]),
                    ("zero", [0.; 3]),
                    ("wrong_feedback", a.weights),
                ] {
                    let mut agent = restored.clone();
                    agent.weights = weights;
                    let b = agent.bind(if name.ends_with("noisy") {
                        &noisy
                    } else if name == "wrong_feedback" {
                        &shuffled
                    } else {
                        &e
                    });
                    arms[name] = test(&agent, &net, &b, &w, seed * 5000 + ix);
                }
                report.push(json!({"seed":seed,"n":n,"draw":ix,"weights":a.weights,"roles":w.roles,"tasks":w.tasks,"arms":arms}));
            }
        }
    }
    save(&root.join("previous.json"), json!(previous))?;
    save(&root.join("address.json"), json!(report))
}
