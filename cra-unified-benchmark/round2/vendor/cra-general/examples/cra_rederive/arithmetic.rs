//! Separate paired stress probe. Same actor, stack arithmetic and interval bills.
//! The agent sees only the number of ports and the cost of a proposed path.
use super::*;
const D: i64 = 1 << 24;
const PAIRS: usize = 128;
const K: usize = 4;
const SAMPLES: usize = 24;
// Stack begins with x. Ports push x/y, add, subtract, halve, square or abs.
// Invalid or unrepresentable programs fail the service, without rounding.
fn execute_math(path: &[usize], square: bool, x: i64, y: i64) -> Option<i64> {
    let mut a = [0i64; actor::WIDTH + 1];
    let mut n = 1;
    a[0] = x;
    for &op in path {
        match op {
            0 | 1 => {
                a[n] = if op == 0 { x } else { y };
                n += 1;
            }
            2 | 3 => {
                if n < 2 {
                    return None;
                }
                let (p, q) = (a[n - 2], a[n - 1]);
                a[n - 2] = if op == 2 {
                    p.checked_add(q)?
                } else {
                    p.checked_sub(q)?
                };
                n -= 1;
            }
            4 => {
                if a[n - 1] % 2 != 0 {
                    return None;
                }
                a[n - 1] /= 2;
            }
            5 if square => {
                let z = i128::from(a[n - 1]).pow(2);
                if z % i128::from(D) != 0 {
                    return None;
                }
                a[n - 1] = i64::try_from(z / i128::from(D)).ok()?;
            }
            5 => a[n - 1] = a[n - 1].checked_abs()?,
            _ => unreachable!(),
        }
    }
    Some(a[n - 1])
}
fn output(k: usize, x: i64, y: i64) -> i64 {
    match k {
        0 => x + x,
        1 => -x,
        2 => x.max(0),
        3 => i64::try_from((x as i128) * (y as i128) / D as i128).unwrap(),
        _ => unreachable!(),
    }
}
#[derive(Serialize, Deserialize)]
struct Pair {
    order: [usize; K],
    main: [Run; 2],
    larger: [Run; 2],
}
pub(super) fn record(dir: &Path) {
    let rows: Vec<_> = (0..PAIRS)
        .map(|id| {
            let mut rng = SplitMix64::new(0x52bd302 + id as u64);
            let mut order = [0, 1, 2, 3];
            shuffle(&mut order, &mut rng);
            let tests = order.map(|k| {
                std::array::from_fn::<_, SAMPLES, _>(|_| {
                    let x = (pick(&mut rng, 13) as i64 - 6) * D;
                    let y = (pick(&mut rng, 13) as i64 - 6) * D;
                    let lo = output(k, x, y) - pick(&mut rng, 3) as i64 * D;
                    (x, y, lo..=lo + 2 * D)
                })
            });
            let key = rng.next_u64();
            let mut h = History::new(6);
            h.current = vec![0];
            let play = |slots| {
                [true, false].map(|square| {
                    actor::with_budget(&h, &[PRICE; K], key, Mode::Active, slots, |j, path| {
                        tests[j]
                            .iter()
                            .filter(|(x, y, range)| {
                                !execute_math(path, square, *x, *y)
                                    .is_some_and(|v| range.contains(&v))
                            })
                            .count() as u16
                    })
                })
            };
            Pair {
                order,
                main: play(actor::SLOTS),
                larger: play(4096),
            }
        })
        .collect();
    save(dir, "math.json", &rows)
}
// Includes values outside the offers and half-integers. Passing is a grid
// result, not a symbolic proof of equality on the reals.
fn grid(path: &[usize], square: bool, k: usize) -> bool {
    (-18..=18).all(|a| {
        (-18..=18).all(|b| {
            let (x, y) = (a * D / 2, b * D / 2);
            execute_math(path, square, x, y) == Some(output(k, x, y))
        })
    })
}
pub(super) fn score(dir: &Path) {
    let rows: Vec<Pair> = read(dir, "math.json");
    let mut counts = [[[[0; 3]; K]; 2]; 2];
    for p in &rows {
        for (n, runs) in [&p.main, &p.larger].iter().enumerate() {
            for (i, run) in runs.iter().enumerate() {
                for (j, c) in run.offers.iter().enumerate() {
                    let k = p.order[j];
                    let index = if c.license {
                        2
                    } else if grid(&c.route, i == 0, k) {
                        0
                    } else {
                        1
                    };
                    counts[n][i][k][index] += 1;
                }
            }
        }
    }
    for (n, stats) in counts.iter().enumerate() {
        println!(
            "arithmetic slots={} [square,abs] x [double,neg,pos,mul] x [old_grid_pass,old_grid_fail,license] {:?}",
            [actor::SLOTS, 4096][n],
            stats
        )
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn formulas_fit_in_actor_budget() {
        // Independent reachability witnesses. Neither path is provided at decision time.
        assert!(grid(&[0, 2], true, 0));
        assert!(grid(&[0, 3, 0, 3], false, 1));
        assert!(grid(&[0, 5, 2, 4], false, 2));
        assert!(grid(&[1, 2, 4, 5, 0, 1, 3, 4, 5, 3], true, 3));
    }
    #[test]
    fn impossible_and_invalid_are_different() {
        assert_eq!(execute_math(&[2], true, 1, 2), None);
        assert_eq!(execute_math(&[4], false, 1, 2), None);
        assert!(!grid(&[1, 2, 4, 5, 0, 1, 3, 4, 5, 3], false, 3));
    }
}
