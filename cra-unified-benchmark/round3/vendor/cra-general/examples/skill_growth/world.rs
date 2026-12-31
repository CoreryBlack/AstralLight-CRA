//! Only the demonstration and evaluation environment has arithmetic semantics.
//! Division follows the School integer exercise convention, including negatives.
use cra_general::cognition::formation::Observation;
pub fn result(op: u8, [a, b]: [i64; 2]) -> Option<Vec<i64>> {
    Some(match op {
        b'+' => vec![a.checked_add(b)?],
        b'-' => vec![a.checked_sub(b)?],
        b'*' => vec![a.checked_mul(b)?],
        b'/' if b > 0 => vec![a.div_euclid(b), a.rem_euclid(b)],
        _ => return None,
    })
}
pub fn records(op: u8, review: bool) -> Vec<Observation> {
    let mut rows = vec![];
    // Same stimuli across glyphs. Vary the stream sign, boundary and context.
    for y in if review {
        vec![31, -33, 42, 77, -89, 113]
    } else {
        vec![16, -17, 19, 23, -25, 28]
    } {
        let ns = if review {
            vec![151, 677, 1013, 1792, 3901, 9811, 12515, 99018, 412357]
        } else {
            (0..64).collect()
        };
        for n in ns {
            for a in [n, !n] {
                let input = [a, y];
                if let Some(output) = result(op, input) {
                    rows.push(Observation { input, output });
                }
            }
        }
    }
    rows
}

// Only this isolated environment chooses the convention. Observation is
// a terminal value, optionally followed by one numerical demonstration.
pub fn demonstrate(
    mode: u32,
    l: u8,
    r: u8,
    depth: [usize; 2],
    v: [i64; 3],
    hint: bool,
) -> Option<(i64, Option<i64>)> {
    let priority = |mark| match (mode, mark) {
        (22, b'*' | b'/') | (23, b'+' | b'-') => 1,
        _ => 0,
    };
    let first = if depth[0] != depth[1] {
        depth[0] > depth[1]
    } else {
        mode != 24 && priority(l) >= priority(r)
    };
    let [a, b, c] = v;
    let mid = if first {
        result(l, [a, b])?[0]
    } else {
        result(r, [b, c])?[0]
    };
    let end = if first {
        result(r, [mid, c])?[0]
    } else {
        result(l, [a, mid])?[0]
    };
    Some((end, hint.then_some(mid)))
}

// Extra labels are isolated here. No model feedback or program construction.
pub fn novel(out: &mut Vec<super::audit::Item>, seed: u64) {
    use super::run::Input;
    use cra_general::rng::SplitMix64;
    let mut r = SplitMix64::new(0x98e3_1234 + seed);
    let mut value = || 100 + (r.next_u64() % 800) as i64;
    for _ in 0..256 {
        let [a, b, c, d, e] = [0; 5].map(|_| value());
        for mode in 22..=24 {
            let mut x = Input::plain(&format!("{a}+{b}*({c}-{d})+{e}"));
            x.mode = mode;
            let delta = c - d;
            let (order, ys) = match mode {
                22 => (
                    vec![2, 1, 0, 3],
                    vec![delta, b * delta, a + b * delta, a + b * delta + e],
                ),
                23 => (
                    vec![0, 2, 3, 1],
                    vec![a + b, delta, delta + e, (a + b) * (delta + e)],
                ),
                _ => (
                    vec![2, 3, 1, 0],
                    vec![delta, delta + e, b * (delta + e), a + b * (delta + e)],
                ),
            };
            let steps = ys.iter().map(ToString::to_string).collect::<Vec<_>>();
            out.push((
                "nested".into(),
                mode.to_string(),
                x,
                steps.last().unwrap().clone(),
                order,
                steps,
            ));
        }
    }

    // Exact quotients in longer, unfamiliar paths. Randomize the divisor,
    // the quotient and the last operand independently of all course values.
    for _ in 0..256 {
        let [a, b, c, d, e] = [0; 5].map(|_| value());
        let numerator = (a + b) * c;
        let x = Input::plain(&format!("({numerator}/{c}-{b})*{d}+{e}"));
        let steps = [a + b, a, a * d, a * d + e].map(|z| z.to_string()).to_vec();
        out.push((
            "mixed".into(),
            "exact".into(),
            x,
            steps[3].clone(),
            vec![0, 1, 2, 3],
            steps,
        ));
    }
}
