//! Independent whole-word arithmetic score of anonymous question batches.
//! No transition or hidden-state assumptions. No model dependencies.
use std::io::{self, Read};
fn pop<'a>(src: &mut &'a [u8], n: usize) -> &'a [u8] {
    let (part, rest) = src.split_at(n);
    *src = rest;
    part
}
fn invert<const N: usize>(symbols: &[u8]) -> [usize; N] {
    let mut result = [N; N];
    for (j, &c) in symbols.iter().enumerate() {
        assert_eq!(result[c as usize], N);
        result[c as usize] = j;
    }
    assert!(result.iter().all(|&x| x < N));
    result
}
fn main() {
    let mut message = vec![];
    io::stdin().read_to_end(&mut message).unwrap();
    let mut raw = message.as_slice();
    let a = invert::<10>(pop(&mut raw, 10));
    let b = invert::<10>(pop(&mut raw, 10));
    let code = invert::<2>(pop(&mut raw, 2));
    let glyph = invert::<10>(pop(&mut raw, 10));
    let held = pop(&mut raw, 100);
    assert_eq!(held.iter().map(|&x| x as u32).sum::<u32>(), 22);
    let n = pop(&mut raw, 1)[0] as usize;
    assert!((1..=3).contains(&n));
    let size = 10usize.pow(n as u32);
    let mut done = vec![false; 2 * size * size];
    let mut denom = [[0u32; 2]; 2];
    let mut correct = [[0u32; 2]; 2];
    let mut words = pop(&mut raw, 2 * size * size * (2 + 2 * n));
    let mut result = pop(&mut raw, 4 * n * size * size);
    assert!(raw.is_empty());
    while !words.is_empty() {
        let width = pop(&mut words, 1)[0] as usize;
        assert_eq!(width, n);
        let c = code[pop(&mut words, 1)[0] as usize];
        let x = pop(&mut words, 2 * n);
        let y = pop(&mut result, 2 * n);
        let mut left = 0;
        let mut right = 0;
        let mut shown = 0;
        let mut missing = true;
        for j in (0..n).rev() {
            let l = a[x[2 * j] as usize];
            let r = b[x[2 * j + 1] as usize];
            left = 10 * left + l;
            right = 10 * right + r;
            shown = 10 * shown + glyph[y[2 * j] as usize];
            missing &= held[l * 10 + r] == 1;
        }
        let key = (c * size + left) * size + right;
        assert!(!std::mem::replace(&mut done[key], true));
        let real = if c == 0 {
            left as i32 + right as i32
        } else {
            left as i32 - right as i32
        };
        if (0..size as i32).contains(&real) {
            for group in 0..=usize::from(missing) {
                denom[c][group] += 1;
                correct[c][group] += u32::from(real == shown as i32);
            }
        }
    }
    assert!(result.is_empty() && done.iter().all(|&x| x));
    for c in 0..=1 {
        assert_eq!(denom[c][0] as usize, size * (size + 1) / 2);
        for g in 0..=1 {
            println!("{} {} {} {}", c, g, correct[c][g], denom[c][g]);
        }
    }
}
