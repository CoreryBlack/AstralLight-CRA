use std::collections::BTreeMap;

use cra_models::{CausalTargets, Input, PackedStream, Packing, StreamCheckpoint};

fn packing(context: usize, rows_per_batch: usize) -> Packing {
    Packing {
        context,
        rows_per_batch,
        vocab: 64,
    }
}

fn token(token: usize, segment: u32) -> Option<Input> {
    Some(Input { token, segment })
}

#[test]
fn long_document_replays_the_last_token_but_not_the_last_transition() {
    let docs = [vec![0, 1, 2, 3, 4, 5, 6, 7]];
    let mut stream = PackedStream::new(&docs, packing(4, 1), 42).unwrap();
    assert_eq!(
        stream.next_batch().unwrap()[0],
        (0..4).map(|id| token(id, 0)).collect::<Vec<_>>()
    );
    assert_eq!(
        stream.next_batch().unwrap()[0],
        (3..7).map(|id| token(id, 0)).collect::<Vec<_>>()
    );
    assert_eq!(
        stream.next_batch().unwrap()[0],
        [token(6, 0), token(7, 0), None, None]
    );
    assert!(stream.next_batch().is_none());
}

#[test]
fn each_next_token_edge_is_supervised_once_for_every_packing() {
    let docs = [
        vec![0, 1, 2, 3, 4, 5, 6, 7],
        vec![8, 9],
        vec![10, 11, 12],
        vec![13, 13, 14, 13, 14],
        vec![15, 16],
    ];
    let mut expected = BTreeMap::new();
    for pair in docs.iter().flat_map(|doc| doc.windows(2)) {
        *expected.entry((pair[0], pair[1])).or_insert(0) += 1;
    }
    for context in 2..=10 {
        for rows in [1, 2, 4, 9] {
            for seed in [0, 42, 43, u64::MAX] {
                let mut stream = PackedStream::new(&docs, packing(context, rows), seed).unwrap();
                let mut seen = BTreeMap::new();
                while let Some(batch) = stream.next_batch() {
                    assert!((1..=rows).contains(&batch.len()));
                    assert!(batch.iter().all(|row| row.len() == context));
                    let refs = batch.iter().map(Vec::as_slice).collect::<Vec<_>>();
                    let targets = CausalTargets::new(&refs, 64).unwrap();
                    for (row, labels) in batch.iter().zip(targets.labels()) {
                        assert!(row.iter().skip_while(|x| x.is_some()).all(|x| x.is_none()));
                        for (&input, &label) in row.iter().zip(labels) {
                            if let Some(label) = label {
                                *seen.entry((input.unwrap().token, label)).or_insert(0) += 1;
                            }
                        }
                    }
                }
                assert_eq!(seen, expected, "{context}/{rows}/{seed}");
            }
        }
    }
}

#[test]
fn deserialized_cursor_replays_every_remaining_batch_and_end() {
    let docs = [
        vec![16, 15, 14, 13, 12, 11, 10],
        vec![2, 3],
        vec![4, 5, 6],
        vec![0, 1],
    ];
    let cfg = packing(3, 2);
    let mut stream = PackedStream::new(&docs, cfg, 42).unwrap();
    let mut states = vec![stream.checkpoint()];
    let mut expected = Vec::new();
    while let Some(batch) = stream.next_batch() {
        expected.push(batch);
        states.push(stream.checkpoint());
    }
    assert!(expected.len() > 1);
    for (start, state) in states.iter().enumerate() {
        let wire = serde_json::to_vec(state).unwrap();
        let restored: StreamCheckpoint = serde_json::from_slice(&wire).unwrap();
        assert_eq!(&restored, state);
        let mut replay = PackedStream::new(&docs, cfg, 42).unwrap();
        replay.restore(&restored).unwrap();
        let batches = std::iter::from_fn(|| replay.next_batch()).collect::<Vec<_>>();
        assert_eq!(batches, expected[start..]);
        assert_eq!(replay.checkpoint(), *states.last().unwrap());
    }
    let mut other = PackedStream::new(&docs, cfg, 43).unwrap();
    assert_ne!(
        std::iter::from_fn(|| other.next_batch()).collect::<Vec<_>>(),
        expected
    );
}

#[test]
fn invalid_data_or_mismatched_cursor_cannot_move_the_stream() {
    let docs = [vec![0, 1, 2, 3, 4], vec![5, 6, 7]];
    let cfg = packing(3, 1);
    let mut stream = PackedStream::new(&docs, cfg, 42).unwrap();
    stream.next_batch().unwrap();
    let saved = stream.checkpoint();
    let changed = [vec![0, 1, 2, 3, 8], vec![5, 6, 7]];
    for mut other in [
        PackedStream::new(&changed, cfg, 42).unwrap(),
        PackedStream::new(&docs, packing(4, 1), 42).unwrap(),
        PackedStream::new(&docs, packing(3, 2), 42).unwrap(),
        PackedStream::new(&docs, Packing { vocab: 65, ..cfg }, 42).unwrap(),
        PackedStream::new(&docs, cfg, 43).unwrap(),
    ] {
        let untouched = other.checkpoint();
        assert!(other.restore(&saved).is_err());
        assert_eq!(other.checkpoint(), untouched);
    }
    let mut corrupted = serde_json::to_value(&saved).unwrap();
    corrupted["document"] = 0.into();
    corrupted["offset"] = 3.into();
    let corrupted = serde_json::from_value(corrupted).unwrap();
    assert!(stream.restore(&corrupted).is_err());
    assert_eq!(stream.checkpoint(), saved);
    assert!(PackedStream::new(&[], cfg, 0).is_err());
    assert!(PackedStream::new(&[vec![0]], cfg, 0).is_err());
    assert!(PackedStream::new(&[vec![0, 64]], cfg, 0).is_err());
    assert!(PackedStream::new(&docs, packing(1, 1), 0).is_err());
    assert!(PackedStream::new(&docs, packing(3, 0), 0).is_err());
}
