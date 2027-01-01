//! Independent post-hoc scorer. No crate import, learning code, answer generation,
//! weights or transition table. The model has already committed every prediction.
//! Input = count of task packets (u32 LE), each packet has a glyph permutation,
//! a length-prefixed private outcome tape, then any number of prediction tapes.
//! Output = 12 bytes per question, detailed in reports/FORMAT.md.
use std::io::{Read, Write};
struct Input<'a>(&'a [u8]);
impl<'a> Input<'a> {
    fn take(&mut self, k: usize) -> &'a [u8] {
        let (h, t) = self.0.split_at(k);
        self.0 = t;
        h
    }
    fn n(&mut self) -> usize {
        u32::from_le_bytes(self.take(4).try_into().unwrap()) as usize
    }
    fn blob(&mut self) -> &'a [u8] {
        let size = self.n();
        self.take(size)
    }
}
fn score(packet: &mut Input, results: &mut Vec<u8>) {
    let glyph = packet.take(10);
    let mut decode = [255; 10];
    for (i, &k) in glyph.iter().enumerate() {
        assert_eq!(decode[k as usize], 255);
        decode[k as usize] = i as u8;
    }
    let tape = packet.blob();
    for _ in 0..packet.n() {
        let reset = packet.take(1)[0] != 0;
        let aliases = packet.take(20);
        let mut raw = Input(packet.blob());
        let mut gold = Input(tape);
        while !gold.0.is_empty() {
            let h = gold.take(3);
            let g = h[0];
            let op = h[1] as usize;
            let len = h[2] as usize;
            assert!(g <= 4 && op < 2 && (1..=32).contains(&len));
            let mut old = 0usize;
            let mut wins = 0u8;
            let mut exit = len as u8;
            let mut detail = [0u8; 5];
            let mut mask = 0u32;
            let mut state_hits = 0u8;
            for j in 0..len {
                let target = gold.take(5);
                let out = raw.take(2);
                let sym = decode[out[0] as usize];
                assert!(out[1] < 10 || out[1] == 255);
                let map = |value: usize| {
                    if value < 10 {
                        aliases[10 * op + value]
                    } else {
                        254
                    }
                };
                let s = map(if reset { 0 } else { old });
                let t = map(out[1] as usize);
                let hit = sym == target[3];
                if hit {
                    wins += 1;
                    mask |= 1u32 << j;
                } else if j < (exit as usize) {
                    exit = j as u8;
                }
                let ok = s == target[2] && t == target[4];
                state_hits += u8::from(ok);
                if j == usize::from(len == 3) {
                    detail = [s, sym, t, u8::from(hit), u8::from(hit && ok)];
                }
                old = out[1] as usize;
            }
            results.extend([wins, exit, state_hits]);
            results.extend(detail);
            results.extend(mask.to_le_bytes());
        }
        assert_eq!(raw.0.len(), 0);
    }
}
fn main() {
    let mut data = vec![];
    std::io::stdin().read_to_end(&mut data).unwrap();
    let mut packets = Input(&data);
    let mut out = vec![];
    for _ in 0..packets.n() {
        score(&mut packets, &mut out);
    }
    assert!(packets.0.is_empty());
    std::io::stdout().lock().write_all(&out).unwrap();
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn hidden_trajectory_mismatch() {
        let glyph = [3, 1, 2, 0, 4, 5, 6, 7, 8, 9];
        let mut p = glyph.to_vec();
        p.extend(18u32.to_le_bytes());
        p.extend([0, 0, 3, 1, 2, 0, 0, 1, 0, 1, 1, 3, 1, 2, 1, 1, 1, 0]);
        p.extend(3u32.to_le_bytes());
        for (i, seq) in [[3, 1, 0, 1, 1, 0], [3, 1, 0, 1, 1, 0], [3, 0, 0, 1, 2, 0]]
            .iter()
            .enumerate()
        {
            p.push(u8::from(i == 1));
            p.extend(0u8..20);
            p.extend(6u32.to_le_bytes());
            p.extend(seq);
        }
        let mut o = vec![];
        score(&mut Input(&p), &mut o);
        assert_eq!(&o[..12], &[3, 3, 3, 1, 3, 1, 1, 1, 7, 0, 0, 0]);
        assert_eq!(&o[12..24], &[3, 3, 1, 0, 3, 1, 1, 0, 7, 0, 0, 0]);
        assert_eq!(&o[24..], &[2, 2, 1, 0, 3, 1, 1, 0, 3, 0, 0, 0]);
    }
}
