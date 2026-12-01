use std::path::PathBuf;

use super::*;

fn corpus() -> Corpus {
    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../data/quarantine/retired-theorem-seed-v0.1");
    Corpus::load(&root).unwrap()
}

fn problem(corpus: &Corpus, level: Difficulty, id: &str) -> usize {
    corpus.problems[&level]
        .iter()
        .position(|row| row.id == id)
        .unwrap()
}

#[test]
fn shipped_seed_has_seven_domains_and_five_levels() {
    let corpus = corpus();
    assert_eq!(corpus.theorems.len(), 25);
    assert_eq!(
        corpus
            .theorems
            .iter()
            .map(|t| t.domain)
            .collect::<BTreeSet<_>>()
            .len(),
        7
    );
    assert_eq!(corpus.problems.len(), LEVELS.len());
    for level in LEVELS {
        assert_eq!(corpus.problems[&level].len(), 8);
    }
}

#[test]
fn validation_rejects_wrong_level_missing_theorem_repeats_and_invisible_text() {
    let mut corpus = corpus();
    let rows = corpus.problems.get_mut(&Difficulty::L1).unwrap();
    rows[0].difficulty = Difficulty::L2;
    assert!(
        corpus
            .validate()
            .unwrap_err()
            .to_string()
            .contains("training shard")
    );
    let rows = corpus.problems.get_mut(&Difficulty::L1).unwrap();
    rows[0].difficulty = Difficulty::L1;
    rows[0].theorems[0] = "TH-999".into();
    assert!(
        corpus
            .validate()
            .unwrap_err()
            .to_string()
            .contains("unknown theorem")
    );
    let rows = corpus.problems.get_mut(&Difficulty::L1).unwrap();
    rows[0].theorems[0] = "TH-001".into();
    rows[1].prompt = rows[0].prompt.clone();
    assert!(
        corpus
            .validate()
            .unwrap_err()
            .to_string()
            .contains("duplicate problem")
    );
    let rows = corpus.problems.get_mut(&Difficulty::L1).unwrap();
    rows[0].answer.push('\u{200b}');
    assert!(
        corpus
            .validate()
            .unwrap_err()
            .to_string()
            .contains("invisible formatting")
    );
}

#[test]
fn arithmetic_spot_checks_against_independent_constructions() {
    let corpus = corpus();
    let answer = |level, id| {
        corpus.problems[&level][problem(&corpus, level, id)]
            .answer
            .as_str()
    };
    // L2-01: substitute the two claimed roots, using doubled coordinates.
    let twice_roots = [1_i32, 6];
    assert!(twice_roots.into_iter().all(|u| u * u - 7 * u + 6 == 0));
    let numerator = twice_roots.into_iter().map(|u| u.pow(2)).sum::<i32>();
    assert_eq!(
        answer(Difficulty::L2, "P-L2-01"),
        format!("有两个不同实根；平方和为 {numerator}/4。")
    );

    // L3-03: enumerate a common denominator of 60 outcomes, then express
    // both weighted variance terms over 1200 without rounding.
    let (a_red, a_total, b_red, b_total) = (12_i32, 20, 18, 40);
    assert_eq!((a_red + b_red) * 2, a_total + b_total);
    assert_eq!(a_red * 5, (a_red + b_red) * 2);
    let within = a_red * (a_total - a_red) + b_red * (b_total - b_red) / 2;
    let between = 1_200 / 4 - within;
    assert_eq!(within % 6, 0);
    assert_eq!(between % 6, 0);
    assert_eq!(
        answer(Difficulty::L3, "P-L3-03"),
        format!(
            "平均组内方差 {}/200，组均值方差 {}/200。",
            within / 6,
            between / 6
        )
    );

    // L4-02: expand in x independently and integrate each monomial, with
    // denominator 15 to keep all endpoint contributions exact.
    let antiderivative_num: i32 = [(1_u32, 4), (2, -8), (3, 8), (4, -4), (5, 1)]
        .into_iter()
        .map(|(k, a)| {
            let n = 15 * a * 2_i32.pow(k + 1);
            assert_eq!(n % (k + 1) as i32, 0);
            n / (k + 1) as i32
        })
        .sum();
    assert_eq!(
        answer(Difficulty::L4, "P-L4-02"),
        format!("{antiderivative_num}/15。")
    );

    // L5-07: construct the four outcomes explicitly.
    let outcomes = [-3_i32, -1, 1, 3];
    assert_eq!(outcomes.iter().sum::<i32>(), 0);
    assert_eq!(outcomes.iter().map(|n| n * n).sum::<i32>() / 4, 5);
    assert_eq!(outcomes[1] - outcomes[0], 2);
    assert_eq!(outcomes[3] - outcomes[2], 2);
    let a = (outcomes[0] + outcomes[1]) / 2;
    let b = (outcomes[2] + outcomes[3]) / 2;
    assert_eq!(
        answer(Difficulty::L5, "P-L5-07"),
        format!(
            "两个均值为 −{} 和 {b}；组均值波动贡献 {}。",
            -a,
            (a * a + b * b) / 2
        )
    );
}
