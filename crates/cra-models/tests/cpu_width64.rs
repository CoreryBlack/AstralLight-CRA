use cra_models::{Arm, CausalTargets, Config, Decoder, Input};
use std::hint::black_box;
use std::time::{Duration, Instant};

const S1: Config = Config {
    width: 64,
    heads: 1,
    ffn: 192,
    context: 64,
    ..Config::CANDIDATE_45M
};

fn sample(offset: usize) -> Vec<Option<Input>> {
    (0..S1.context)
        .map(|row| {
            (row % 11 != 3).then_some(Input {
                token: (row * 241 + 13 + offset) % S1.vocab,
                segment: if row % 5 < 3 { 4 } else { 8 },
            })
        })
        .collect()
}

#[test]
fn all_width64_arms_match_cache_and_preserve_packed_prefix() {
    let first = sample(0);
    let second = sample(37);
    let batch = [first.as_slice(), second.as_slice()];
    let targets = CausalTargets::new(&batch, S1.vocab).unwrap();
    let watched = 20;
    let mut changed_first = first.clone();
    for (index, row) in changed_first.iter_mut().enumerate() {
        if index > watched || row.is_some_and(|x| x.segment != 4) {
            if let Some(row) = row {
                row.token = (row.token + 401) % S1.vocab;
            }
        }
    }
    let changed_second = sample(101);
    for arm in Arm::ALL {
        let decoder = Decoder::new(S1, arm, 42).unwrap();
        let full = decoder.forward(&batch).unwrap();
        assert_eq!(
            decoder.stages().len(),
            if arm == Arm::Loop { 15 } else { 12 }
        );
        for (input, expected) in batch.iter().zip(&full) {
            let mut stream = decoder.stream().unwrap();
            for (&token, logits) in input.iter().zip(expected) {
                assert_eq!(&stream.push(token).unwrap(), logits, "{arm:?}");
            }
            let valid = input.iter().flatten().count();
            assert!(
                stream
                    .cached_rows_per_stage()
                    .iter()
                    .all(|rows| rows == &[valid])
            );
        }
        let changed = decoder.forward(&[&changed_first, &changed_second]).unwrap();
        for (index, row) in first[..=watched].iter().enumerate() {
            if row.is_some_and(|x| x.segment == 4) {
                assert_eq!(full[0][index], changed[0][index], "{arm:?} row {index}");
            }
        }
        assert_ne!(full[1], changed[1]);
        let (loss, gradient) = targets.loss_and_gradient(&full).unwrap();
        assert!(loss.mean().is_finite() && loss.mean() > 0.0);
        for (labels, rows) in targets.labels().iter().zip(&gradient) {
            for (label, row) in labels.iter().zip(rows) {
                if let Some(label) = *label {
                    assert!(row[label] < 0.0);
                    assert!(row.iter().sum::<f64>().abs() < 1e-14);
                } else {
                    assert!(row.iter().all(|&v| v == 0.0));
                }
            }
        }
        eprintln!(
            "{arm:?} width=64 context=64 batch=2 params={} supervised={} loss={:.9}",
            decoder.parameter_count(),
            loss.supervised_tokens,
            loss.mean(),
        );
    }
}

#[test]
#[ignore = "explicit single-threaded CPU release benchmark"]
fn width64_cpu_throughput() {
    const WARMUP: usize = 3;
    const REPEATS: usize = 15;
    let input = [sample(0), sample(37)];
    let batch = input.each_ref().map(Vec::as_slice);
    let active = batch
        .iter()
        .flat_map(|sample| sample.iter())
        .flatten()
        .count();
    let packed = batch.iter().map(|sample| sample.len()).sum::<usize>();
    let models = Arm::ALL.map(|arm| Decoder::new(S1, arm, 42).unwrap());
    let mut forward = [Vec::new(), Vec::new(), Vec::new()];
    let mut decode = [Vec::new(), Vec::new(), Vec::new()];
    for repeat in 0..WARMUP + REPEATS {
        for j in 0..models.len() {
            let index = (j + repeat) % models.len();
            let model = &models[index];
            let started = Instant::now();
            drop(black_box(model.forward(black_box(&batch)).unwrap()));
            let batch_time = started.elapsed();
            let started = Instant::now();
            for sample in batch {
                let mut cache = model.stream().unwrap();
                for &token in sample {
                    drop(black_box(cache.push(black_box(token)).unwrap()));
                }
            }
            let decode_time = started.elapsed();
            if repeat >= WARMUP {
                forward[index].push(batch_time);
                decode[index].push(decode_time);
            }
        }
    }
    for (i, arm) in Arm::ALL.into_iter().enumerate() {
        for (phase, samples) in [
            ("batch_forward", &mut forward[i]),
            ("serial_kv", &mut decode[i]),
        ] {
            let elapsed = samples.iter().sum::<Duration>().as_secs_f64();
            samples.sort_unstable();
            let p50 = samples[(samples.len() - 1) / 2].as_secs_f64() * 1e3;
            let p95 = samples[(95 * samples.len()).div_ceil(100) - 1].as_secs_f64() * 1e3;
            let samples_ms = samples
                .iter()
                .map(|d| d.as_secs_f64() * 1e3)
                .collect::<Vec<_>>();
            println!(
                "CPU width=64 context=64 samples=2 vocab=8192 precision=fp64 arm={arm:?} phase={phase} warmup={WARMUP} repeats={REPEATS} active_per_repeat={active} packed_per_repeat={packed} active_tok_s={:.2} packed_positions_s={:.2} p50_ms={p50:.3} p95_ms={p95:.3} samples_ms={samples_ms:?}",
                (active * REPEATS) as f64 / elapsed,
                (packed * REPEATS) as f64 / elapsed
            );
        }
    }
}
