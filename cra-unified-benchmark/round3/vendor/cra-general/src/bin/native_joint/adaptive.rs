//! Paired intervention with held-out combinations, using training IDX only.
use super::*;
use cra_general::multimodal::Policy;

fn ordered(ids: &[usize], rng: &mut SplitMix64, hold: bool) -> Vec<usize> {
    // Each row is ordered by class. Rotate two neighbouring
    // copies. Every class occurs equally often at both query locations.
    let mut rows = ids.chunks_exact(10).collect::<Vec<_>>();
    shuffle(&mut rows, rng);
    let offsets: &[usize] = if hold {
        &[1, 2, 8, 9]
    } else {
        &[3, 4, 5, 6, 7]
    };
    let mut out = Vec::new();
    for (i, row) in rows.iter().enumerate() {
        let shift = offsets[(rng.next_u64() as usize) % offsets.len()];
        for c in 0..10 {
            out.push([row[c], rows[(i + 1) % rows.len()][(c + shift) % 10]]);
        }
    }
    shuffle(&mut out, rng);
    out.into_iter().flatten().collect()
}

fn train(data: &Data, seed: u64, dir: &Path) -> Any<()> {
    let cfg = Config {
        mixer: Mixer::Adaptive(4),
        width: D,
        ff: 48,
        layers: 2,
        patch_width: P,
        context: 128,
    };
    let model = Decoder::new(cfg, seed)?;
    let params = model.parameters();
    let mut trainer = model.trainer(AdamWConfig::new(0.9, 0.98, 1e-8, 0.01, 1.)?)?;
    let mut cursor = [Cursor::new(18), Cursor::new(19), Cursor::new(20)];
    let mut rng = SplitMix64::new(19);
    let mut pool = Vec::new();
    let mut times = [0.; 3];
    let mut losses = [0.; 3];
    for i in 0..STEPS {
        let k = i % 3;
        let (batch, y) = match k {
            0 => data.vision(cursor[0].next(data, 1280, k), false),
            1 => {
                if pool.is_empty() {
                    pool = ordered(&data.train, &mut rng, false);
                }
                let row = pool.split_off(pool.len() - B);
                data.vision(&row, true)
            }
            _ => text_batch(&data.text, cursor[2].next(data, 2048, k)),
        };
        let now = Instant::now();
        losses[k] += trainer.train(&batch, &y, 0.003)?;
        times[k] += now.elapsed().as_secs_f64();
    }
    fs::File::create_new(dir.join(format!("adaptive-{seed}.json")))?
        .write_all(trainer.decoder().to_json()?.as_bytes())?;
    println!(
        "{}",
        json!({"seed":seed,"cfg":cfg,"params":params,"steps":STEPS,"train_s":times,"mean_dual_nll":losses.map(|x|x*3./STEPS as f64)})
    );
    Ok(())
}

fn best(row: &[f64]) -> usize {
    (0..256).max_by(|&i, &j| row[i].total_cmp(&row[j])).unwrap()
}

fn evaluate(data: &Data, model: &Decoder, seed: u64, kind: usize) -> Any<()> {
    let mut rng = SplitMix64::new(815);
    let ids = match kind {
        0 => data.dev.clone(),
        1 => ordered(&data.dev, &mut rng, true),
        _ => (0..(data.held.len() - 1) / T).collect(),
    };
    let name = ["image", "unseen_pair", "text"][kind];
    let policies = [
        ("off", Policy::Off),
        ("always", Policy::Always),
        ("checked", Policy::Checked),
        ("margin", Policy::Adaptive { gap: 1.5 }),
        ("dynamic", Policy::default()),
    ];
    let mut results = Vec::new();
    let mut times = vec![0.; policies.len()];
    for (i, chunk) in ids.chunks_exact(B).enumerate() {
        let (batch, y) = if kind == 2 {
            text_batch(&data.held, chunk)
        } else {
            data.vision(chunk, kind == 1)
        };
        let mut outputs = Vec::new();
        for j in 0..policies.len() {
            let a = (i + j) % policies.len();
            let now = Instant::now();
            let out = model.routed(&batch, policies[a].1)?;
            times[a] += now.elapsed().as_secs_f64();
            outputs.push(out);
        }
        outputs.rotate_right(i % policies.len());
        for (j, &target) in y.iter().enumerate() {
            let mut row = Vec::new();
            for out in &outputs {
                let scores = &out.logits.data()[j * 256..j * 256 + 256];
                let winner = best(scores);
                let bits = (scores[winner] - scores[target as usize]
                    + scores
                        .iter()
                        .map(|x| (x - scores[winner]).exp())
                        .sum::<f64>()
                        .ln())
                    / std::f64::consts::LN_2;
                row.push((winner == target as usize, bits, out.decisions[j]));
            }
            results.push(row);
        }
    }
    for (a, (label, _)) in policies.iter().enumerate() {
        let count =
            |f: fn(bool, bool) -> bool| results.iter().filter(|r| f(r[0].0, r[a].0)).count();
        let n = results.len();
        let correct = count(|_, c| c);
        let opened = results.iter().filter(|r| r[a].2.slot_count > 0).count();
        let missed = results
            .iter()
            .filter(|r| !r[0].0 && r[1].0 && r[a].2.slot_count == 0)
            .count();
        let mut record = json!({"task":name,"seed":seed,"policy":label,"outputs":n,"correct":correct,
            "bits":results.iter().map(|r|r[a].1).sum::<f64>()/n as f64,"fix":count(|b,c|!b&&c),"harm":count(|b,c|b&&!c),"missed":missed,
            "open":opened,"merge":results.iter().filter(|r|r[a].2.merged).count(),"writes":results.iter().map(|r|r[a].2.slot_writes).sum::<usize>(),"ms":times[a]*1000.});
        let rate = opened as f64 / n as f64;
        record["random_expected_correct"] = json!(
            (1. - rate) * results.iter().filter(|r| r[0].0).count() as f64
                + rate * results.iter().filter(|r| r[1].0).count() as f64
        );
        if kind == 1 {
            record["both"] = json!(
                results
                    .chunks_exact(2)
                    .filter(|p| p[0][a].0 && p[1][a].0)
                    .count()
            );
            for (j, key) in ["left", "right"].into_iter().enumerate() {
                let side = || results.iter().skip(j).step_by(2);
                record[key] = json!({"correct":side().filter(|r|r[a].0).count(),"open":side().filter(|r|r[a].2.slot_count>0).count()});
            }
        }
        println!("{record}");
    }
    Ok(())
}

pub(super) fn probe(data: &mut Data, dir: &Path, training: bool) -> Any<()> {
    if training {
        fs::create_dir(dir)?;
    }
    for seed in [101, 211, 307, 401] {
        if training {
            train(data, seed, dir)?;
        }
        let model = Decoder::from_json(&fs::read_to_string(
            dir.join(format!("adaptive-{seed}.json")),
        )?)?;
        for kind in 0..3 {
            evaluate(data, &model, seed, kind)?;
        }
        if !training {
            compose(data, &model, seed)?;
        }
    }
    Ok(())
}

// Each query uses a fresh structured world. A random permutation followed
// by a many-to-one relation makes separate hypotheses able to converge.
fn compose(data: &Data, model: &Decoder, seed: u64) -> Any<()> {
    use cra_general::{multimodal::Knowledge, relation::CompiledReader};
    let reader = CompiledReader::from_json(&fs::read_to_string(
        "experiments/verification/cra-relation-reader-v1/factored-w8-seed101.json",
    )?)?;
    let mut ids = Vec::new();
    let cycle = [0, 1, 3, 2];
    for row in data.dev.chunks_exact(10) {
        for k in 0..4 {
            ids.extend([row[cycle[k]], row[cycle[(k + 1) % 4]]]);
        }
    }
    let mut keys = Tensor::zeros(vec![12, 7])?;
    for i in 0..12 {
        keys.data_mut()[i * 7 + i / 3] = 1.;
        keys.data_mut()[i * 7 + 4 + i % 3] = 1.;
    }
    let paths = [
        Tensor::from_vec(vec![3], vec![1., 0., 0.])?,
        Tensor::from_vec(vec![3], vec![0., 1., 0.])?,
    ];
    for (name, policy) in [
        ("off", Policy::Off),
        ("always", Policy::Always),
        ("dynamic", Policy::default()),
    ] {
        let mut rng = SplitMix64::new(49950);
        let mut correct = [0; 4];
        let mut counts = [0; 4];
        let mut times = [0.; 4];
        let mut decoder_ms = 0.;
        let mut open = 0;
        for chunk in ids.chunks_exact(B) {
            let (batch, y) = data.vision(chunk, true);
            let now = Instant::now();
            let out = model.routed(&batch, policy)?;
            decoder_ms += now.elapsed().as_secs_f64() * 1000.;
            open += out.decisions.iter().filter(|d| d.slot_count != 0).count();
            for (row, label) in out.logits.data().chunks_exact(256).zip(y) {
                let mut table = [[0, 1, 2, 3]; 3];
                for relation in &mut table {
                    shuffle(relation, &mut rng);
                }
                let collision = rng.next_u64() as usize % 4;
                table[1][collision] = table[1][(collision + 1) % 4];
                let target = 48 + table[1][table[0][(label - b'0') as usize]];
                let mut values = Tensor::zeros(vec![12, 4])?;
                for i in 0..12 {
                    values.data_mut()[i * 4 + table[i % 3][i / 3]] = 1.;
                }
                let mut bank = Knowledge {
                    reader: &reader,
                    values: &values,
                    keys: &keys,
                    steps: &paths,
                    alphabet: b"0123",
                };
                // Prior, single best, marginal, and wrong-path control.
                let wrong = [paths[1].clone(), paths[0].clone()];
                for a in 0..4 {
                    let mut scores = row.to_vec();
                    if a == 3 {
                        bank.steps = &wrong;
                    }
                    let now = Instant::now();
                    if a != 0 {
                        counts[a] += bank.merge(&mut scores, if a == 1 { 0.001 } else { 0.95 })?;
                    }
                    times[a] += now.elapsed().as_secs_f64() * 1000.;
                    correct[a] += usize::from(best(&scores) == target);
                }
            }
        }
        println!(
            "{}",
            json!({"seed":seed,"composition":name,"outputs":ids.len(),"open":open,"order":["prior","one","coverage95","reversed"],"correct":correct,"paths":counts,"decoder_ms":decoder_ms,"merge_ms":times})
        );
    }
    Ok(())
}

#[cfg(test)]
#[test]
fn pair_splits_exclude_reverse_and_preserve_both_marginals() {
    let ids = (0..320).collect::<Vec<_>>();
    for hold in [false, true] {
        let pairs = ordered(&ids, &mut SplitMix64::new(815), hold);
        for pair in pairs.chunks_exact(2) {
            let gap = (pair[0] % 10).abs_diff(pair[1] % 10);
            assert!(gap > 0);
            assert_eq!(gap.min(10 - gap) <= 2, hold);
        }
        for side in 0..2 {
            let mut actual = pairs
                .iter()
                .skip(side)
                .step_by(2)
                .copied()
                .collect::<Vec<_>>();
            actual.sort_unstable();
            assert_eq!(actual, ids);
        }
    }
}
