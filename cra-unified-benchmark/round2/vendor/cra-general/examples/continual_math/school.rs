//! Only this environment evaluates arithmetic. The learner sees symbol strings.
use super::{Example, Lesson};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Part {
    Train,
    Dev,
    Test,
}

// Reproduce the old primary_four partitions, grouping reversals and inverses.
fn partition(product: bool, x: u32, y: u32) -> Part {
    match (product, x.min(y), x.max(y)) {
        (false, 0, 4)
        | (false, 1, 5)
        | (false, 2, 7)
        | (false, 3, 4)
        | (true, 0, 4)
        | (true, 1, 6)
        | (true, 2, 8)
        | (true, 3, 8)
        | (true, 4, 9)
        | (true, 6, 7) => Part::Dev,
        (false, 0, 8)
        | (false, 1, 4)
        | (false, 2, 6)
        | (false, 3, 6)
        | (false, 4, 5)
        | (true, 0, 7)
        | (true, 1, 8)
        | (true, 2, 6)
        | (true, 3, 6)
        | (true, 4, 5)
        | (true, 5, 8)
        | (true, 7, 9) => Part::Test,
        _ => Part::Train,
    }
}

fn pair(set: &mut Vec<Example>, a: u32, b: u32, product: bool) {
    if product {
        set.push(Example::new(format!("{a}*{b}="), a * b));
        if b > 0 {
            set.push(Example::new(format!("{}/{b}=", a * b), a));
        }
    } else {
        set.push(Example::new(format!("{a}+{b}="), a + b));
        set.push(Example::new(format!("{}-{b}=", a + b), a));
    }
}

pub fn single(part: Part, product: bool) -> Vec<Example> {
    let mut v = Vec::new();
    for i in 0..=10 {
        for j in 0..=10 {
            if (if product {
                i <= 9 && j <= 9
            } else {
                i + j <= 10
            }) && partition(product, i, j) == part
            {
                pair(&mut v, i, j, product);
            }
        }
    }
    v
}

pub fn transfer() -> Vec<Example> {
    let mut v = Vec::new();
    for a in 10..20 {
        for b in 1..=5 {
            pair(&mut v, a, b, false);
            pair(&mut v, a, b, true);
        }
    }
    v
}

// Both local transitions must be in the training partition. Hold out entire
// paths with their reversals. Never put a held-out basic fact inside training.
fn allowed(x: u32, y: u32) -> bool {
    x != y && partition(false, x.min(y), x.abs_diff(y)) == Part::Train
}
fn sign(x: u32, y: u32) -> String {
    format!("{:+}", y as i32 - x as i32)
}
pub fn chains(held: bool) -> Vec<Example> {
    let mut v = Vec::new();
    for x in 0..=10 {
        for y in 0..=10 {
            for z in 0..=10 {
                if !allowed(x, y) || !allowed(y, z) {
                    continue;
                }
                let key = 121 * x.min(z) + 11 * y + x.max(z);
                if (cra_general::rng::SplitMix64::new(0xa531 + u64::from(key)).next_u64() % 5 == 0)
                    == held
                {
                    v.push(Example::new(format!("{x}{}{}=", sign(x, y), sign(y, z)), z));
                }
            }
        }
    }
    v
}
pub fn lessons() -> Vec<Lesson> {
    vec![
        Lesson {
            name: "sum",
            questions: single(Part::Train, false),
            updates: 1200,
        },
        Lesson {
            name: "product",
            questions: single(Part::Train, true),
            updates: 2400,
        },
        Lesson {
            name: "chain",
            questions: chains(false),
            updates: 2400,
        },
    ]
}

// Three transitions, a length never used for arithmetic training.
pub fn long() -> Vec<Example> {
    let mut v = vec![];
    for a in 0..=10 {
        for b in 0..=10 {
            if !allowed(a, b) {
                continue;
            }
            for c in 0..=10 {
                if !allowed(b, c) {
                    continue;
                }
                for d in 0..=10 {
                    if allowed(c, d) {
                        v.push(Example::new(
                            format!("{a}{}{}{}=", sign(a, b), sign(b, c), sign(c, d)),
                            d,
                        ));
                    }
                }
            }
        }
    }
    v
}

// New compositions in which exactly one transition comes from the teaching
// partition. Neither the original lessons nor later corrections show the path.
pub fn bridge(new_first: bool) -> Vec<Example> {
    let mut rows = vec![];
    let taught = |x: u32, y: u32| x != y && partition(false, x.min(y), x.abs_diff(y)) == Part::Dev;
    for x in 0..=10 {
        for y in 0..=10 {
            for z in 0..=10 {
                if (new_first && taught(x, y) && allowed(y, z))
                    || (!new_first && allowed(x, y) && taught(y, z))
                {
                    rows.push(Example::new(format!("{x}{}{}=", sign(x, y), sign(y, z)), z));
                }
            }
        }
    }
    rows
}
