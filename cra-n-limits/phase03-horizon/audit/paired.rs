// No external statistics package. The independent unit is one paired seed.
use std::io::BufRead;
fn random(s: &mut u64) -> usize {
    *s = s.wrapping_add(0x9E3779B97F4A7C15);
    let mut z = *s;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58476D1CE4E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D049BB133111EB);
    (z ^ (z >> 31)) as usize
}
fn exact(d: &[f64]) -> f64 {
    let v: Vec<f64> = d.iter().copied().filter(|v| *v != 0.).collect();
    let obs = v.iter().sum::<f64>().abs();
    if obs <= 1e-12 {
        return 1.;
    }
    let cases = 1usize << v.len();
    let mut extreme = 0usize;
    for signs in 0..cases {
        let mut s = 0.;
        for (i, x) in v.iter().enumerate() {
            s += if (signs >> i) & 1 == 0 { *x } else { -x };
        }
        if s.abs() + 1e-12 >= obs {
            extreme += 1;
        }
    }
    extreme as f64 / cases as f64
}
fn perc(v: &[f64], q: f64) -> f64 {
    let i = (v.len() - 1) as f64 * q;
    let k = i.floor() as usize;
    v[k] + (i - k as f64) * (v[k + 1] - v[k])
}
fn summarize(x: &[f64], draws: usize, seed: u64) -> [f64; 4] {
    assert!(x.len() > 1 && x.iter().all(|v| v.is_finite()));
    if x.iter().all(|v| *v == x[0]) {
        return [x[0], 0., x[0], x[0]];
    }
    let n = x.len() as f64;
    let m = x.iter().sum::<f64>() / n;
    let dev = (x.iter().map(|z| (z - m).powi(2)).sum::<f64>() / (n - 1.)).sqrt();
    let mut s = seed;
    let mut trials = Vec::with_capacity(draws);
    for _ in 0..draws {
        let total = (0..x.len())
            .map(|_| x[random(&mut s) % x.len()])
            .sum::<f64>();
        trials.push(total / n);
    }
    trials.sort_unstable_by(f64::total_cmp);
    [m, dev, perc(&trials, 0.025), perc(&trials, 0.975)]
}
fn main() {
    let args: Vec<_> = std::env::args().collect();
    let seed = args[1].parse::<u64>().unwrap();
    let draws = args[2].parse::<usize>().unwrap();
    for raw in std::io::stdin().lock().lines() {
        let line = raw.unwrap();
        let mut fields = line.split_ascii_whitespace();
        let test = fields.next().unwrap() == "1";
        let x = fields
            .map(|f| f.parse::<f64>().unwrap())
            .collect::<Vec<_>>();
        let [m, s, l, u] = summarize(&x, draws, seed);
        println!("{m},{s},{l},{u},{}", if test { exact(&x) } else { -1. });
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn known_nulls() {
        assert_eq!(exact(&[1., -1.]), 1.);
        assert_eq!(exact(&[0.; 20]), 1.);
        assert_eq!(exact(&[1.; 10]), 2. / 1024.);
        assert_eq!(exact(&[1., 0., 1., 1.]), 0.25);
        assert_eq!(summarize(&[2.; 10], 10000, 42), [2., 0., 2., 2.]);
        assert_eq!(summarize(&[-1., 1.], 10000, 13), [0., 2f64.sqrt(), -1., 1.]);
    }
}
