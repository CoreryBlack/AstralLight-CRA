use cra_models::{Arm, Config, Decoder, Input};

fn token(token: usize, segment: u32) -> Option<Input> {
    Some(Input { token, segment })
}

#[test]
fn cached_full_and_prefix_decodes_match_for_all_arms() {
    let cfg = Config {
        width: 8,
        heads: 2,
        ffn: 16,
        blocks: 4,
        vocab: 29,
        context: 9,
        selected: [1, 2, 4],
        relation: 3,
        slot_width: 4,
        slots: 3,
        shortlist: 3,
        pair_cap: 4,
        rounds: 2,
    };
    let original = [
        token(2, 5),
        None,
        token(7, 5),
        token(3, 9),
        token(8, 5),
        token(9, 5),
        token(2, 9),
        token(10, 5),
        None,
    ];
    let modified = [
        token(2, 5),
        None,
        token(7, 5),
        token(20, 9),
        token(8, 5),
        token(9, 5),
        token(25, 9),
        token(10, 5),
        None,
    ];
    for seed in [42, 43, 44] {
        for (arm, stages) in [(Arm::Transformer, 4), (Arm::Loop, 7), (Arm::Cra, 4)] {
            let model = Decoder::new(cfg, arm, seed).unwrap();
            let full = model.forward(&[&original, &modified]).unwrap();
            let mut left = model.stream().unwrap();
            let mut right = model.stream().unwrap();
            assert_eq!(
                left.cached_rows_per_stage(),
                vec![vec![0; cfg.heads]; stages]
            );
            let mut cached = 0;
            for (i, (&a, &b)) in original.iter().zip(&modified).enumerate() {
                assert!(left.push(token(cfg.vocab, 100)).is_err());
                let a_logits = left.push(a).unwrap();
                let b_logits = right.push(b).unwrap();
                assert_eq!(a_logits, full[0][i], "{arm:?}/{seed}/{i}");
                assert_eq!(b_logits, full[1][i], "{arm:?}/{seed}/{i}");
                let prefix = model.forward(&[&original[..=i]]).unwrap();
                assert_eq!(a_logits, prefix[0][i]);
                if a.is_none_or(|row| row.segment == 5) {
                    assert_eq!(a_logits, b_logits);
                }
                cached += usize::from(a.is_some());
                assert_eq!(
                    left.cached_rows_per_stage(),
                    vec![vec![cached; cfg.heads]; stages]
                );
                assert_eq!(left.cached_rows_per_stage(), right.cached_rows_per_stage());
            }
            assert!(left.push(None).is_err());
        }
    }
}
