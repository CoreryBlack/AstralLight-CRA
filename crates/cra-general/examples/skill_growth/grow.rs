use super::{live::Bridge, *};
use cra_general::cognition::{
    Body, Catalog, Host,
    formation::{self, Observation},
    neural,
};
use std::collections::BTreeMap;
// Experience before the formal lessons. The same persistent stimulus is
// applied to every available action, including ones with negative effects.
fn replay(h: &mut Bridge, id: usize, review: bool) -> R<Vec<Observation>> {
    let mut rows = vec![];
    for arg in if review {
        vec![55, -57, 63, 87]
    } else {
        vec![18, -19, 20, -21, 22, -23, 24, 25]
    } {
        let mut x = 0;
        for n in 0..if review { 61 } else { 17 } {
            rows.push(Observation {
                input: [n, arg],
                output: vec![x],
            });
            x = h.leaf(id, [x, arg])?;
        }
    }
    Ok(rows)
}
pub fn discover(dir: &Path, seed: u64) -> R<()> {
    let t = Trainer::load_checkpoint(parent(seed))?;
    assert_eq!(weights(&t), 8478);
    let m = t.model();
    let mut h = Bridge::load(m)?;
    let mut c = Catalog::new(vec![Body::Leaf; h.marks.len()])?;
    let mut labels = BTreeMap::new();
    let mut history = vec![];

    for (id, op) in h.marks.clone().into_iter().enumerate() {
        labels.insert(op, id);
        let fit = replay(&mut h, id, false)?;
        let check = replay(&mut h, id, true)?;
        let (next, rank) = m.form_unit(&mut h, &c, &fit, &check)?;
        let mut scrambled = fit.clone();
        for j in 0..fit.len() {
            scrambled[j].output = fit[(j + 29) % fit.len()].output.clone();
        }
        let false_accept = formation::acquire(&mut h, &c, &scrambled, &check, &rank).is_ok();
        history.push(json!({"source":op as char,"self":true,"train":fit,"review":check,"scrambled":false_accept,"rank":rank}));
        c = next;
    }
    let anonymous = c.bodies().len();
    for &op in runtime::MARKS {
        if labels.contains_key(&op) {
            continue;
        }
        let fit = world::records(op, false);
        let check = world::records(op, true);
        let (next, rank) = m.form_unit(&mut h, &c, &fit, &check)?;
        labels.insert(op, c.bodies().len());
        history
            .push(json!({"source":op as char,"self":false,"train":fit,"review":check,"rank":rank}));
        c = next;
    }
    let rows = neural::consolidate(&c)?;
    eprintln!(
        "seed {seed}: {} addresses {}",
        rows.len(),
        serde_json::to_string(c.bodies())?
    );
    save(
        &dir.join(format!("discovery-{seed}.json")),
        &json!({"seed":seed,"parameters":weights(&t),"steps":t.step_count(),"history":history,"anonymous_end":anonymous,"labels":labels,"bodies":c.bodies()}),
    )
}

pub fn lesson(m: &GeneralCraLm, src: &Value) -> R<(Vec<neural::Decision>, Value)> {
    use neural::Decision;
    let cat = Catalog::new(serde_json::from_value(src["bodies"].clone())?)?;
    let ids: BTreeMap<u8, usize> = serde_json::from_value(src["labels"].clone())?;
    let mut h = Bridge::load(m)?;
    let mut rows = neural::consolidate(&cat)?;
    let mut log = vec![];
    for (&mark, &id) in &ids {
        for (sign, y) in [-31, 0, 31].into_iter().enumerate() {
            let observed = world::result(mark, [173, y]);
            if let Some(output) = &observed {
                let got = cat.run(&mut h, id, [173, y])?;
                if got[..output.len()] != output[..] {
                    return Err("failed domain check".into());
                }
            }
            rows.push(Decision {
                cue: live::binding(mark, sign),
                token: if observed.is_none() { 29 } else { id as i64 },
            });
        }
    }
    // Choose examples where the two possible dependency graphs differ. The
    // program never sees the reference graph. A second question checks the first.
    for mode in 21..=24 {
        for &l in runtime::MARKS {
            for &r in runtime::MARKS {
                for d in [[0, 0], [1, 0], [0, 1]] {
                    let cue = neural::dependency(mode, live::tag(l), live::tag(r), d[0].cmp(&d[1]));
                    let (decision, trials) = neural::infer_dependency(
                        cue,
                        (0..160).map(|i| [131 + 17 * i, 17 + i % 7, 2 + i % 11]),
                        |k, input| cat.run(&mut h, ids[&[l, r][k]], input).ok().map(|p| p[0]),
                        |v, ask| world::demonstrate(mode, l, r, d, v, ask),
                    )?;
                    for t in trials {
                        log.push(json!({"mode":mode,"marks":[l as char,r as char],"depth":d,"input":t.input,"predictions":t.predictions,"end":t.end,"hint":t.hint,"choice":t.choice}));
                    }
                    rows.push(decision);
                }
            }
        }
    }
    Ok((rows, json!(log)))
}
