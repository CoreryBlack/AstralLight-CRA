//! Same held-out worlds as relational_growth. Keep per-query correctness so
//! that gross losses and gains are visible even if their net change is zero.
use super::{
    GeneralCraLm, R, WorkingMode, association, earlier, experience::Record, generate, read,
};
use cra_general::{core::evolution::ReadMode, rng::SplitMix64};
use serde_json::{Value, json};
use std::collections::BTreeMap;
fn memory(m: &GeneralCraLm, gap: usize) -> R<Value> {
    let mut hits = vec![];
    for key in 0x7200_0000..0x7200_000c {
        let w = earlier::World::new(key)?;
        let mut p = m.clone();
        for (x, y) in &w.support {
            p.observe(p.forward_low_memory(x)?, *y)?;
        }
        let mut r = SplitMix64::new(key ^ 0xb26e);
        let mut rows = vec![];
        for order in &earlier::ORDERS[4..] {
            for a in 0..8 {
                let v = [a, (a + 1) % 8, (a + 4 + earlier::pick(&mut r, 4)) % 8];
                let mut ids = vec![];
                for &role in order {
                    let ix = w.outcome.iter().position(|&x| x == v[role]).unwrap();
                    ids.extend([8 + role as u32, ix as u32]);
                }
                ids.extend((0..gap).map(|_| 15 + earlier::pick(&mut r, 4) as u32));
                for (cue, &selected) in v[..2].iter().enumerate() {
                    for op in 0..2 {
                        let mut q = ids.clone();
                        q.insert(6 + gap / 2, 11 + cue as u32);
                        q.push(13 + op as u32);
                        rows.push(earlier::Sample {
                            ids: q,
                            y: earlier::apply(selected, op),
                        });
                    }
                }
            }
        }
        let (events, labels) = w.batch(&rows);
        let f = p.forward_events(&events, ReadMode::Full, WorkingMode::Learned)?;
        for (z, y) in f.logits().data().chunks_exact(30).zip(labels) {
            hits.push(usize::from(
                (0..30).max_by(|&i, &j| z[i].total_cmp(&z[j])).unwrap() as i64 == y,
            ));
        }
    }
    Ok(json!({"correct":hits.iter().sum::<usize>(),"n":hits.len(),"hits":hits}))
}

pub fn check(m: &GeneralCraLm) -> R<Value> {
    let mut result = BTreeMap::new();
    for tag in [
        "history",
        "lesson-a",
        "lesson-b",
        "probe-a",
        "probe-b",
        "chain",
        "unassisted",
    ] {
        let rows = read(tag)?;
        let prompts: Vec<_> = rows.iter().map(|x| x.prompt.as_str()).collect();
        let answers = generate(m, &prompts, WorkingMode::Learned)?;
        let hits: Vec<_> = rows
            .iter()
            .zip(&answers)
            .map(|(q, p)| usize::from(q.answer == *p))
            .collect();
        result.insert(tag,json!({"n":rows.len(),"correct":hits.iter().sum::<usize>(),"hits":hits,"outputs":answers}));
    }
    for (tag, n) in [("gap8", 8), ("gap32", 32)] {
        result.insert(tag, memory(m, n)?);
    }
    let mut beams = BTreeMap::new();
    let mut hits = vec![];
    for (source, targets) in read("lesson-b")?
        .iter()
        .zip(read("probe-b")?.chunks_exact(3))
    {
        let record = Record::parse(&format!("{}{}", source.prompt, source.answer))?;
        if !beams.contains_key(&record.symbols) {
            beams.insert(record.symbols.clone(), association::decode(m, &record)?);
        }
        for target in targets {
            let text = format!("{}{}", target.prompt, target.answer);
            hits.push(usize::from(
                beams[&record.symbols]
                    .iter()
                    .any(|(k, _)| record.render(k).as_ref() == Some(&text)),
            ));
        }
    }
    result.insert(
        "relation16",
        json!({"n":hits.len(),"correct":hits.iter().sum::<usize>(),"hits":hits}),
    );
    Ok(json!(result))
}
