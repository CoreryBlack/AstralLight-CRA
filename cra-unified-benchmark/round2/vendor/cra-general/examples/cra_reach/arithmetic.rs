//! Paired probes of the same competition rule in a larger, arithmetic domain.
//! No formula for expressing a candidate through the basis is in the proposer.
use super::*;
const TRIALS: usize = 512;
const SCALE: i64 = 1 << 24;
type Sample = [i64; VIEW];
const SQUARE: usize = 3;
const ABS: usize = 4;
const MUL: usize = 5;
const POS: usize = 6;
const DOUBLE: usize = 7;
const NEG: usize = 8;

// Exact dyadic observations only. Refuse range/precision loss without rounding.
fn scalar(x: i64, y: i64, k: usize) -> Option<i64> {
    let (a, b, d) = (x as i128, y as i128, SCALE as i128);
    let (n, den) = match k {
        0 => (a + b, 1),
        1 => (a - b, 1),
        2 => (a, 2),
        SQUARE => (a * a, d),
        ABS => (a.abs(), 1),
        MUL => (a * b, d),
        POS => (a.max(0), 1),
        DOUBLE => (2 * a, 1),
        NEG => (-a, 1),
        _ => unreachable!(),
    };
    if n % den != 0 {
        return None;
    }
    i64::try_from(n / den).ok()
}
fn combine(x: Sample, y: Sample, k: usize) -> Option<Sample> {
    let mut out = [0; VIEW];
    for j in 0..VIEW {
        out[j] = scalar(x[j], y[j], k)?;
    }
    Some(out)
}
#[derive(Serialize, Deserialize)]
struct Trial {
    offer: Panel,
    x: Sample,
    y: Sample,
    plans: [Decision; 2],
    rejected: [usize; 2],
}
fn trial(seed: u64, shallow: bool) -> Trial {
    let mut rng = SplitMix64::new(seed);
    let mut offer = [MUL, POS, DOUBLE, NEG];
    shuffle(&mut offer, &mut rng);
    let limit = if shallow { 4 } else { 8 };
    let mut sample =
        || std::array::from_fn(|_| (pick(&mut rng, 2 * limit + 1) as i64 - limit as i64) * SCALE);
    let (x, y) = (sample(), sample());
    let mut rejected = [0; 2];
    let plans = std::array::from_fn(|i| {
        let base = [0, 1, 2, [SQUARE, ABS][i]];
        let mut stream = rng.clone();
        let mut trail = vec![x, y];
        let dropped = std::cell::Cell::new(0);
        let op = |p, q, k| {
            let v = combine(p, q, k);
            if v.is_none() {
                dropped.set(dropped.get() + 1);
            }
            v
        };
        // Sensitivity check: at most four successive operations with |x|<=4.
        // Magnitude <= 2^32, denominator divides 2^8, no precision loss.
        let depth = if shallow { 2 } else { WALK };
        for _ in 0..WALKS * WALK / depth {
            let mut p = trail[pick(&mut stream, 2)];
            for _ in 0..depth {
                let rhs = trail[pick(&mut stream, if shallow { 2 } else { trail.len() })];
                let k = base[pick(&mut stream, base.len())];
                // A failed attempt still consumes a step.
                p = op(p, rhs, k).unwrap_or(p);
                trail.push(p);
            }
        }
        let rhs: [Sample; FIRST + EXTRA] =
            std::array::from_fn(|_| trail[pick(&mut stream, trail.len())]);
        let result = spread(
            &trail,
            &base,
            offer,
            &mut stream,
            if shallow { Mode::Shallow } else { Mode::Active },
            |p, k, t| op(p, rhs[t], k),
        )
        .0;
        rejected[i] = dropped.get();
        if shallow {
            assert_eq!(rejected[i], 0);
        }
        result
    });
    Trial {
        offer,
        x,
        y,
        plans,
        rejected,
    }
}
pub(super) fn record(dir: &Path) {
    for shallow in [false, true] {
        let trials: Vec<_> = (0..TRIALS)
            .map(|i| trial(0x93af110 + i as u64, shallow))
            .collect();
        save(
            &dir.join(format!("arithmetic-shallow-{shallow}.json")),
            &trials,
        );
    }
}
pub(super) fn report(dir: &Path) {
    for shallow in [false, true] {
        let trials: Vec<Trial> = read(&dir.join(format!("arithmetic-shallow-{shallow}.json")));
        let mut choices = [[0; 5]; 2];
        let mut extra = [[0; 4]; 2];
        let mut failed = [0; 2];
        let mut flip = [0; 2];
        let mut both = 0;
        for t in &trials {
            let picked = t.plans.each_ref().map(|p| p.retain.map(|j| t.offer[j]));
            for (i, p) in t.plans.iter().enumerate() {
                choices[i][picked[i].map_or(4, |k| k - MUL)] += 1;
                for j in 0..OFFERS {
                    extra[i][t.offer[j] - MUL] += p.extra[j];
                }
                failed[i] += t.rejected[i];
            }
            flip[0] += usize::from(picked == [Some(POS), Some(MUL)]);
            flip[1] += usize::from(picked == [Some(MUL), Some(POS)]);
            both += usize::from(picked == [Some(MUL), Some(MUL)]);
        }
        println!(
            "arithmetic shallow={shallow} n={} [square,abs] x [mul,pos,double,neg,skip] choices={choices:?} extra={extra:?} rejected={failed:?} flips[correct,reversed]={flip:?} both_mul={both}",
            trials.len()
        );
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn exact_or_refuse() {
        assert_eq!(scalar(1, 0, 2), None);
        assert_eq!(scalar(i64::MAX, 0, SQUARE), None);
        assert_eq!(scalar(-SCALE, 0, POS), Some(0));
    }
    #[test]
    fn witnesses_for_redundancy() {
        // These identities are evidence for the evaluator only.
        for a in -8..=8 {
            for b in -8..=8 {
                let (x, y) = (a * SCALE, b * SCALE);
                let square = |x| scalar(x, 0, SQUARE).unwrap();
                assert_eq!(
                    scalar(x, y, MUL),
                    Some(square((x + y) / 2) - square((x - y) / 2))
                );
                assert_eq!(scalar(x, y, POS), Some((x + x.abs()) / 2));
            }
        }
    }
}
