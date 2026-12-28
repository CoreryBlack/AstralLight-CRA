use super::*;
use crate::core::{Batch, GeneralCra};
use crate::rng::SplitMix64;

fn batch() -> RelationBatch {
    let mut rng = SplitMix64::new(74);
    let mut random = |shape: Vec<usize>| {
        let mut t = Tensor::zeros(shape).unwrap();
        for x in t.data_mut() {
            *x = rng.uniform(1.);
        }
        t
    };
    RelationBatch {
        keys: random(vec![2, 4, 5]),
        values: random(vec![2, 4, 3]),
        start: random(vec![2, 3]),
        steps: vec![random(vec![2, 2]), random(vec![2, 2]), random(vec![2, 2])],
    }
}

fn model(mode: ReadMode) -> RelationReader {
    RelationReader::new(CoreConfig::new(8, 7, 1, 2, 5).unwrap(), 3, mode, 70).unwrap()
}

fn close(x: &[f64], y: &[f64], tol: f64) {
    assert_eq!(x.len(), y.len());
    for (&a, &b) in x.iter().zip(y) {
        assert!((a - b).abs() <= tol, "{a} vs {b}");
    }
}

#[test]
fn full_final_query_matches_causal_core_and_all_parameter_gradients() -> Result<()> {
    let mut data = batch();
    data.steps.truncate(1);
    let reader = RelationReader::new(CoreConfig::new(8, 7, 2, 3, 5)?, 3, ReadMode::Full, 74)?;
    let mut rows = Vec::new();
    for i in 0..2 {
        for j in i * 4..i * 4 + 4 {
            rows.extend_from_slice(&data.keys.data()[j * 5..j * 5 + 5]);
            rows.extend_from_slice(&data.values.data()[j * 3..j * 3 + 3]);
        }
        rows.extend_from_slice(&data.start.data()[i * 3..i * 3 + 3]);
        rows.extend_from_slice(&data.steps[0].data()[i * 2..i * 2 + 2]);
        rows.extend([0.; 3]);
    }
    let core = GeneralCra::new(reader.core, reader.weights.clone())?;
    let forward = core.forward(
        &Batch::new(Tensor::from_vec(vec![2, 5, 8], rows)?, None),
        true,
    )?;
    let graph = reader.graph(&data)?;
    let mut seed = Tensor::zeros(vec![2, 5, 8])?;
    for (i, row) in graph
        .tape
        .node_value(graph.logits)
        .data()
        .chunks_exact(3)
        .enumerate()
    {
        let offset = (i + 1) * 40 - 3;
        close(row, &forward.output().data()[offset..offset + 3], 1e-14);
        let mut grad = math::softmax_forward(row)?;
        grad[i] -= 1.;
        for (j, x) in grad.iter().enumerate() {
            seed.data_mut()[offset + j] = x / 2.;
        }
    }
    let expected = forward.backward(&seed)?;
    let (_, actual) = graph.loss_and_gradients(&[0, 1])?;
    assert_eq!(actual.len(), 27);
    for (name, g) in actual {
        close(&g, expected.param(&name).unwrap(), 1e-13);
    }
    Ok(())
}

#[test]
fn shared_multihop_gradient_matches_central_differences() -> Result<()> {
    let mut data = batch();
    // Activate a relation coordinate only on hop one. A detached feedback
    // edge would give its query column a zero gradient.
    for step in &mut data.steps[1..] {
        step.data_mut()[0] = 0.;
        step.data_mut()[2] = 0.;
    }
    for mode in [ReadMode::Position, ReadMode::Factored, ReadMode::Full] {
        let mut reader = model(mode);
        for x in reader
            .weights
            .tensor_mut("output.weight")
            .unwrap()
            .data_mut()
        {
            *x *= 3000.;
        }
        let loss = |r: &RelationReader| r.graph(&data)?.loss_and_gradients(&[2, 0]);
        let (_, grad) = loss(&reader)?;
        let cols = reader
            .weights
            .tensor("position_query_x.weight")
            .unwrap()
            .shape()[1];
        let first = (3..7)
            .map(|row| row * cols + 3)
            .max_by(|&i, &j| {
                grad["position_query_x.weight"][i]
                    .abs()
                    .total_cmp(&grad["position_query_x.weight"][j].abs())
            })
            .unwrap();
        assert!(grad["position_query_x.weight"][first].abs() > 1e-10);
        for (name, index) in [
            ("position_query_x.weight", first),
            ("content.weight", 0),
            ("address.weight", 1),
            ("output.weight", 1),
        ] {
            let value = reader.weights.tensor(name).unwrap().data()[index];
            let mut evaluate = |delta| -> Result<f64> {
                reader.weights.tensor_mut(name).unwrap().data_mut()[index] = value + delta;
                Ok(loss(&reader)?.0)
            };
            let eps = 1e-5;
            let numerical = (evaluate(eps)? - evaluate(-eps)?) / (2. * eps);
            reader.weights.tensor_mut(name).unwrap().data_mut()[index] = value;
            close(&[numerical], &[grad[name][index]], 1e-9);
        }
    }
    Ok(())
}

#[test]
fn folded_reader_matches_updates_and_keeps_its_snapshot() -> Result<()> {
    for mode in [ReadMode::Position, ReadMode::Factored] {
        let data = batch();
        let mut trainer = model(mode).trainer(AdamWConfig::new(0.9, 0.95, 1e-8, 0.01, 1.)?)?;
        let before = trainer.reader().compile_position()?;
        let original = before.logits(&data)?;
        for _ in 0..20 {
            trainer.train_step(&data, &[2, 0], 0.02)?;
        }
        let reader = trainer.reader();
        let y = reader.logits(&data)?;
        assert_ne!(y, original);
        assert_eq!(before.logits(&data)?, original);
        let fast = reader.compile_position()?;
        close(y.data(), fast.logits(&data)?.data(), 1e-11);
        let mut other = data.clone();
        other.values.data_mut()[..12].fill(0.);
        close(&y.data()[3..], &fast.logits(&other)?.data()[3..], 1e-11);
        let mut reordered = data.clone();
        reordered.keys.data_mut()[..20].rotate_left(5);
        reordered.values.data_mut()[..12].rotate_left(3);
        close(y.data(), reader.logits(&reordered)?.data(), 1e-11);
        if mode == ReadMode::Factored {
            for (name, t) in reader.weights().iter() {
                let mut restricted = t.clone();
                restrict_address(name, 7, 3, restricted.data_mut());
                assert_eq!(t, &restricted);
            }
        }
    }
    Ok(())
}

#[test]
fn rejects_invalid_inputs_without_updating() -> Result<()> {
    assert!(model(ReadMode::Full).compile_position().is_err());
    let mut trainer =
        model(ReadMode::Factored).trainer(AdamWConfig::new(0.9, 0.95, 1e-8, 0., 1.)?)?;
    let fast = trainer.reader().compile_position()?;
    let mut data = batch();
    let before = trainer.reader().logits(&data)?;
    assert!(trainer.train_step(&data, &[3, 0], 0.01).is_err());
    assert_eq!(before, trainer.reader().logits(&data)?);
    data.start.data_mut()[0] = f64::NAN;
    assert!(fast.logits(&data).is_err());
    assert!(trainer.reader().logits(&data).is_err());
    data.start.data_mut()[0] = 0.;
    data.steps.clear();
    assert!(fast.logits(&data).is_err());
    assert!(trainer.reader().logits(&data).is_err());
    Ok(())
}

#[test]
fn exported_snapshot_round_trips_and_rejects_bad_shapes() -> Result<()> {
    let fast = model(ReadMode::Factored).compile_position()?;
    let bytes = fast.to_json()?;
    let restored = CompiledReader::from_json(&bytes)?;
    assert_eq!(fast.logits(&batch())?, restored.logits(&batch())?);
    let mut malformed: serde_json::Value = serde_json::from_str(&bytes).unwrap();
    malformed["slot"] = serde_json::json!([]);
    assert!(CompiledReader::from_json(&malformed.to_string()).is_err());
    assert!(CompiledReader::from_json(&bytes.replace("\"version\":1", "\"version\":2")).is_err());
    Ok(())
}

#[test]
fn greedy_matches_manual_one_hop_rollout() -> Result<()> {
    let reader = model(ReadMode::Factored).compile_position()?;
    let data = batch();
    let mut step = data.clone();
    for (i, relation) in data.steps.iter().enumerate() {
        step.steps = vec![relation.clone()];
        let scores = reader.logits(&step)?;
        if i + 1 == data.steps.len() {
            assert_eq!(reader.greedy_logits(&data)?, scores);
        } else {
            step.start.data_mut().fill(0.);
            for (b, row) in scores.data().chunks_exact(3).enumerate() {
                let best = row.iter().copied().fold(f64::NEG_INFINITY, f64::max);
                let id = row.iter().position(|&x| x == best).unwrap();
                step.start.data_mut()[b * 3 + id] = 1.;
            }
        }
    }
    Ok(())
}
