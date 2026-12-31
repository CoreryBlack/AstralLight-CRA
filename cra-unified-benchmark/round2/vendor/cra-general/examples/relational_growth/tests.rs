use super::{
    experience::{Record, shuffle, unpack},
    study::read,
    transfer::compose,
};
use cra_general::rng::SplitMix64;
use std::{collections::BTreeSet, path::Path};

#[test]
fn identities_are_local_and_do_not_encode_size_or_truth() {
    let a = Record::parse("7*9=63").unwrap();
    let b = Record::parse("14*3=802").unwrap();
    assert_eq!(a.symbols, b.symbols);
    let rename = a.relative(&Record::parse("63/9=7").unwrap());
    assert_eq!(b.render(&rename).as_deref(), Some("802/3=14"));
    let absent = a.relative(&Record::parse("63/2=7").unwrap());
    assert!(a.render(&absent).is_none());
    assert_ne!(Record::parse("7*7=49").unwrap().symbols, a.symbols);
    assert!(unpack("7*9=").is_err());
    assert!(unpack("7*9=63=9").is_err());
}

#[test]
fn shuffle_preserves_source_order_and_target_multiset_per_length() {
    let pairs: Vec<_> = (0..80)
        .map(|i| {
            (
                vec![i; 2 + i as usize % 2],
                vec![80 - i; 3 + i as usize % 3],
            )
        })
        .collect();
    let mut shuffled = pairs.clone();
    shuffle(&mut shuffled, &mut SplitMix64::new(23));
    assert_ne!(pairs, shuffled);
    for ((x, y), (u, v)) in pairs.iter().zip(&shuffled) {
        assert_eq!(x, u);
        assert_eq!(y.len(), v.len());
    }
    let by_size = |p: &[super::experience::Pair]| {
        let mut t = p
            .iter()
            .map(|(x, y)| (x.len(), y.clone()))
            .collect::<Vec<_>>();
        t.sort();
        t
    };
    assert_eq!(by_size(&pairs), by_size(&shuffled));
}

#[test]
fn feedback_probes_and_composed_queries_are_disjoint() {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../experiments/verification/cra-relational-growth-v1");
    let rows = |name: &str| read(&dir.join(format!("{name}.txt"))).unwrap();
    let history = rows("history");
    let mut seen = BTreeSet::new();
    let mut old_groups = BTreeSet::new();
    for (tag, n) in [
        ("history", 743),
        ("lesson-a", 1),
        ("lesson-b", 12),
        ("probe-a", 3),
        ("probe-b", 36),
        ("chain", 110),
        ("unassisted", 200),
    ] {
        let entries = rows(tag);
        assert_eq!(entries.len(), n);
        for q in entries {
            let mut names = Record::parse(&format!("{}{}", q.prompt, q.answer))
                .unwrap()
                .names;
            names.sort();
            if tag == "history" {
                old_groups.insert(names);
            } else if tag.starts_with("lesson") || tag.starts_with("probe") {
                assert!(!old_groups.contains(&names));
            }
            assert!(seen.insert(q.prompt));
        }
    }
    for (tag, expected) in [("lesson-b", [38, 37]), ("probe-b", [108, 109])] {
        let related = rows(tag);
        for (items, n) in [
            compose(&related, &history).unwrap(),
            compose(&history, &related).unwrap(),
        ]
        .into_iter()
        .zip(expected)
        {
            assert_eq!(items.len(), n);
            for x in items {
                assert!(seen.insert(x.prompt));
            }
        }
    }
}

#[test]
fn composition_copies_observed_outcome_even_when_mathematically_false() {
    let first = [unpack("2+5=8").unwrap()];
    let second = [unpack("8-1=4").unwrap(), unpack("7-1=3").unwrap()];
    let paths = compose(&first, &second).unwrap();
    assert_eq!(paths.len(), 1);
    assert_eq!(
        (&paths[0].prompt[..], &paths[0].answer[..]),
        ("2+5-1=", "4")
    );
}

#[test]
fn archived_rehearsals_are_model_outputs_and_never_include_independent_tests() {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../experiments/verification/cra-relational-growth-v1");
    let mut blocked = BTreeSet::new();
    for set in ["history", "lesson-a", "lesson-b", "unassisted", "chain"] {
        for e in read(&dir.join(format!("{set}.txt"))).unwrap() {
            blocked.insert(e.prompt);
        }
    }
    for schedule in ["mixed", "literal"] {
        for arm in super::study::ARMS {
            for seed in super::SEEDS {
                let path = dir.join(schedule).join(format!("{arm}-{seed}.json"));
                let log: Vec<serde_json::Value> =
                    serde_json::from_slice(&std::fs::read(path).unwrap()).unwrap();
                let mut seen = blocked.clone();
                for stage in log {
                    let h = &stage["hypotheses"];
                    if arm == "direct" {
                        assert!(h.is_null());
                        continue;
                    }
                    let generated = h["proposals"]
                        .as_array()
                        .unwrap()
                        .iter()
                        .flat_map(|p| p["candidates"].as_array().unwrap())
                        .filter(|c| c["pass"] == true)
                        .map(|c| {
                            assert!(c["support"].as_u64().unwrap() >= 2);
                            assert_eq!(c["conflicts"], 0);
                            c["text"].as_str().unwrap()
                        })
                        .collect::<BTreeSet<_>>();
                    for row in h["promoted"].as_array().unwrap() {
                        let raw = row.as_str().unwrap();
                        assert!(generated.contains(raw));
                        assert!(seen.insert(unpack(raw).unwrap().prompt));
                    }
                }
            }
        }
    }
}
