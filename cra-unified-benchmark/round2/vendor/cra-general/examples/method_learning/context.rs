//! Learn a larger edit from archived feedback only. The labels contain no
//! operator index, intermediate query, candidate program or priority class.
use super::{
    Example, Pool, R, Trainer, WorkingMode,
    association::Trajectories,
    earlier,
    edit::{self, Sample},
    experience::Experience,
    generate, read, save, train, weights,
};
use cra_general::rng::SplitMix64;
use serde_json::{Value, json};
use std::{collections::BTreeMap, fs, path::Path};
pub const DATA: &str = "experiments/verification/cra-method-learning-v1";
pub const ARMS: [&str; 2] = ["context", "practice"];
pub fn mode(world: &str) -> R<u32> {
    match world {
        "A" => Ok(22),
        "B" => Ok(23),
        "C" => Ok(24),
        _ => Err("unknown course".into()),
    }
}
pub type Lesson = (String, String, [i64; 2], Option<[i64; 2]>);
pub fn lessons(seed: u64) -> R<Vec<Lesson>> {
    Ok(serde_json::from_slice(&fs::read(format!(
        "{DATA}/course-{seed}.json"
    ))?)?)
}

// An edit may also erase one neighbouring token on either side. The network
// must select both its query and its footprint. The codebook is independent
// of the alphabet and has no notion of brackets or precedence.
pub fn action(n: usize, l: usize, r: usize) -> u32 {
    if l + r == 0 {
        edit::SKIP + n as u32
    } else {
        (3 * (n - 2) + 2 * l + r - 1) as u32
    }
}
pub fn span(token: u32) -> Option<(usize, usize, usize)> {
    match token as usize {
        t @ 22..=29 => Some((t - 20, 0, 0)),
        t @ 0..=17 => {
            let bits = t % 3 + 1;
            Some((t / 3 + 2, bits / 2, bits % 2))
        }
        _ => None,
    }
}
fn grounded(
    w: &[String],
    end: [i64; 2],
    hint: Option<[i64; 2]>,
    known: &BTreeMap<Vec<String>, String>,
) -> Vec<(usize, usize, usize, usize)> {
    let mut options = vec![];
    if end[1] != 1 {
        return options;
    }
    for i in 0..w.len() {
        for j in i + 1..=w.len() {
            let Some(y) = known.get(&w[i..j]) else {
                continue;
            };
            if hint.is_some_and(|v| v[1] != 1 || v[0].to_string() != *y) {
                continue;
            }
            for l in 0..=i.min(1) {
                for r in 0..=(w.len() - j).min(1) {
                    let mut z = w.to_vec();
                    z.splice(i - l..j + r, [y.clone()]);
                    if known.get(&z) == Some(&end[0].to_string()) {
                        options.push((i, j - i, l, r));
                    }
                }
            }
        }
    }
    options
}
fn examples(t: &Trainer, seed: u64, bank: &[Example]) -> R<(Vec<Sample>, Value)> {
    let prompts = bank.iter().map(|e| e.prompt.as_str()).collect::<Vec<_>>();
    let ys = generate(t.model(), &prompts, WorkingMode::Learned)?;
    let mut known = BTreeMap::new();
    for (e, p) in bank.iter().zip(ys) {
        if p == e.answer {
            known.insert(edit::lex(e.prompt.trim_end_matches('=')), p);
        }
    }
    let mut accepted = vec![];
    let mut rows = vec![];
    for (world, text, end, hint) in lessons(seed)? {
        let w = edit::lex(&text);
        let opts = grounded(&w, end, hint, &known);
        if let &[(start, n, l, r)] = opts.as_slice() {
            accepted.push(json!([world, text, start, n, l, r]));
            for i in 0..w.len() {
                let label = if i == start {
                    action(n, l, r)
                } else {
                    edit::SKIP
                };
                rows.push((edit::view(&w, i, mode(&world)?), label as i64));
            }
            // After the first edit the remaining verified record is a further example.
            let mut rest = w.clone();
            rest.splice(
                start - l..start + n + r,
                [known[&w[start..start + n]].clone()],
            );
            for i in 0..rest.len() {
                rows.push((
                    edit::view(&rest, i, mode(&world)?),
                    if i == 0 {
                        action(rest.len(), 0, 0)
                    } else {
                        edit::SKIP
                    } as i64,
                ));
            }
        }
    }
    if rows.is_empty() {
        return Err("no verifiable feedback".into());
    }
    Ok((rows, json!(accepted)))
}

pub fn grow(start: &Path, out: &Path, arm: &str, seed: u64) -> R<()> {
    let mut t = Trainer::load_checkpoint(start.join(format!("induced-{seed}.ckpt")))?;
    assert_eq!((weights(&t), t.step_count()), (8478, 29950));
    let old = read("history")?;
    let (base, _) = edit::discover(t.model(), &old)?;
    let (novel, accepted) = examples(&t, seed, &old)?;
    if arm == "context" {
        save(&out.join(format!("accepted-{seed}.json")), &accepted)?;
    }
    let assoc = Trajectories::new(&Experience::collect(t.model(), &old)?.pairs)?;
    let facts = Pool::new(&old)?;
    let recent = Pool::new(&train::recent(seed)?)?;
    let [
        mut old_rng,
        mut new_rng,
        mut assoc_rng,
        mut task_rng,
        mut novel_rng,
    ] = [0x9611, 0x9622, 0x9633, 0x9644, 0x9655].map(|x| SplitMix64::new(x + seed));
    let mut history = vec![];
    let mut loss = 0.;
    for i in 0..6400 {
        let lr = 0.00032 * (1. - 0.9 * i as f64 / 6400.);
        match i % 8 {
            1 => {
                train::practice(&mut t, &base, &mut task_rng, lr)?;
            }
            5 => {
                loss += train::practice(
                    &mut t,
                    if arm == "context" { &novel } else { &base },
                    &mut novel_rng,
                    lr,
                )?
            }
            2 => {
                assoc.update(&mut t, &mut assoc_rng, lr)?;
            }
            3 => {
                recent.update(&mut t, &mut new_rng, lr)?;
            }
            _ => {
                facts.update(&mut t, &mut old_rng, lr)?;
            }
        }
        if i % 4 == 3 {
            let (w, b, y) = earlier::train(0x7930_0000 + i / 4, 40, true)?;
            t.train_events(&w.support, &b, &y, WorkingMode::Learned, lr)?;
        }
        if i % 800 == 799 {
            history.push(loss / 100.);
            loss = 0.;
        }
    }
    t.save_checkpoint(out.join(format!("{arm}-{seed}.ckpt")))?;
    eprintln!("{arm} {seed} {} {:?}", t.step_count(), history);
    save(
        &out.join(format!("{arm}-{seed}.json")),
        &json!({"steps":t.step_count(),"loss":history,"parameters":weights(&t)}),
    )
}

// Induce substitutable symbols from agreement of all *observed* views that
// differ at just one site. An observed conflicting decision vetoes a pair.
// Apply one substitution at a time. No values or new arithmetic labels.
pub fn variations(rows: &[Sample], protect_boundary: bool) -> (Vec<Sample>, Vec<(u32, u32)>) {
    use std::collections::BTreeSet;
    let unique: BTreeSet<_> = rows.iter().cloned().collect();
    let mut agree = BTreeSet::new();
    let mut disagree = BTreeSet::new();
    for (a, y) in &unique {
        for (b, z) in &unique {
            let mut dif = a.iter().zip(b).filter(|(x, w)| x != w);
            if let Some((&x, &w)) = dif.next() {
                if dif.next().is_none() {
                    (if y == z { &mut agree } else { &mut disagree }).insert((x, w));
                }
            }
        }
    }
    let pairs: Vec<_> = agree
        .difference(&disagree)
        .copied()
        .filter(|&(x, y)| !protect_boundary || (x != edit::PAD && y != edit::PAD))
        .collect();
    let mut out = BTreeSet::new();
    for (row, y) in &unique {
        for &(x, z) in &pairs {
            for (i, &v) in row.iter().enumerate() {
                if v == x {
                    let mut a = row.clone();
                    a[i] = z;
                    if !unique.iter().any(|(b, _)| *b == a) {
                        out.insert((a, *y));
                    }
                }
            }
        }
    }
    // Ignore ambiguous new views.
    let mut seen = BTreeMap::new();
    for (x, _) in &out {
        *seen.entry(x.clone()).or_insert(0) += 1;
    }
    (
        out.into_iter().filter(|(a, _)| seen[a] == 1).collect(),
        pairs,
    )
}
pub const FINAL: [&str; 3] = ["varied", "stable", "lexical"];
pub fn consolidate(start: &Path, out: &Path, arm: &str, seed: u64) -> R<()> {
    let mut t = Trainer::load_checkpoint(start.join(format!("context-{seed}.ckpt")))?;
    assert_eq!((weights(&t), t.step_count()), (8478, 37950));
    let old = read("history")?;
    let (base, _) = edit::discover(t.model(), &old)?;
    let (novel, accepted) = examples(&t, seed, &old)?;
    let (var, pairs) = variations(&base, arm == "lexical");
    if var.is_empty() {
        return Err("no supported substitutions".into());
    }
    let assoc = Trajectories::new(&Experience::collect(t.model(), &old)?.pairs)?;
    let facts = Pool::new(&old)?;
    let recent = Pool::new(&train::recent(seed)?)?;
    let [
        mut old_rng,
        mut new_rng,
        mut assoc_rng,
        mut task_rng,
        mut novel_rng,
        mut var_rng,
        mut r,
    ] = [0xa671, 0xa682, 0xa693, 0xa6a4, 0xa6b5, 0xa6c6, 0xa6d7].map(|x| SplitMix64::new(x + seed));
    let mut history = vec![];
    let mut loss = 0.;
    for i in 0..6400 {
        let lr = 0.00027 * (1. - 0.88 * i as f64 / 6400.);
        match i % 16 {
            1 => {
                train::practice(&mut t, &base, &mut task_rng, lr)?;
            }
            9 => {
                loss += train::practice(
                    &mut t,
                    if arm != "stable" { &var } else { &base },
                    &mut var_rng,
                    lr,
                )?
            }
            5 | 13 => {
                train::practice(&mut t, &novel, &mut novel_rng, lr)?;
            }
            2 | 10 => {
                assoc.update(&mut t, &mut assoc_rng, lr)?;
            }
            3 | 11 => {
                recent.update(&mut t, &mut new_rng, lr)?;
            }
            _ => {
                facts.update(&mut t, &mut old_rng, lr)?;
            }
        }
        if i % 4 == 3 {
            let (w, mut b, y) = earlier::train(0x7a40_0000 + i / 4, 40, true)?;
            // Only new training worlds. Extend some experiences without changing the
            // original cues or terminal labels. Leave the two scored gaps out.
            if i % 8 == 7 {
                let gap = [5, 7, 11, 15, 19, 23, 27, 31, 35, 39][earlier::pick(&mut r, 10)];
                for _ in b.steps.len() - 8..gap {
                    let index = 6 + earlier::pick(&mut r, b.steps.len() - 6);
                    let distractors = (0..8)
                        .flat_map(|_| {
                            let a = 15 + earlier::pick(&mut r, 4) as u32;
                            let b = 15 + earlier::pick(&mut r, 4) as u32;
                            let c = 15 + earlier::pick(&mut r, 4) as u32;
                            [a, b, b, c, c]
                        })
                        .collect();
                    b.steps.insert(index, distractors);
                }
            }
            t.train_events(&w.support, &b, &y, WorkingMode::Learned, lr)?;
        }
        if i % 1600 == 1599 {
            history.push(loss / 100.);
            loss = 0.;
        }
    }
    t.save_checkpoint(out.join(format!("{arm}-{seed}.ckpt")))?;
    eprintln!(
        "{arm} {seed} {} views {} {pairs:?}",
        t.step_count(),
        var.len()
    );
    save(
        &out.join(format!("{arm}-{seed}.json")),
        &json!({"steps":t.step_count(),"accepted":accepted,"variations":var.len(),"pairs":pairs,"loss":history,"parameters":weights(&t)}),
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn edit_codes_do_not_assume_a_particular_operation_or_width() {
        for n in 2..=9 {
            for l in 0..=1 {
                for r in 0..=1 {
                    if l + r == 0 || n <= 7 {
                        assert_eq!(span(action(n, l, r)), Some((n, l, r)));
                    }
                }
            }
        }
        assert_eq!(span(edit::SKIP), None);
    }

    #[test]
    fn observations_decide_direction_even_for_fictitious_symbols_and_results() {
        let lex = edit::lex;
        let w = lex("3?4!5");
        let facts = BTreeMap::from([
            (lex("3?4"), "6".to_owned()),
            (lex("6!5"), "72".to_owned()),
            (lex("4!5"), "9".to_owned()),
            (lex("3?9"), "20".to_owned()),
        ]);
        assert_eq!(grounded(&w, [72, 1], None, &facts), vec![(0, 3, 0, 0)]);
        assert_eq!(grounded(&w, [20, 1], None, &facts), vec![(2, 3, 0, 0)]);
        assert!(grounded(&w, [20, 1], Some([6, 1]), &facts).is_empty());
        assert_eq!(
            grounded(&lex("3?{4!5}"), [20, 1], None, &facts),
            vec![(3, 3, 1, 1)]
        );
        assert!(grounded(&w, [99, 1], None, &facts).is_empty());
    }

    #[test]
    fn conflicting_contexts_veto_a_substitution() {
        let rows = vec![
            (vec![10, 10], 20),
            (vec![10, 11], 20),
            (vec![12, 10], 20),
            (vec![12, 11], 23),
        ];
        let (_, pairs) = variations(&rows, true);
        assert!(!pairs.contains(&(10, 11)));
        assert!(!pairs.contains(&(11, 10)));
    }
}
