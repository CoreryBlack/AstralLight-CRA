//! Blind question material. No alphabets, operators, answers or weights.
use std::{fs, io::Write, path::PathBuf};
fn main() {
    let dest = PathBuf::from(std::env::args().nth(1).unwrap());
    fs::create_dir(&dest).unwrap();
    for n in 1..=3 {
        let radix = 10u32.pow(n);
        let mut bytes = Vec::new();
        let mut j = 0;
        let mut count = 0;
        for c in 0..=1 {
            for a in 0..radix {
                for b in 0..radix {
                    let (mut x, mut y) = (a, b);
                    bytes.extend([n as u8, c]);
                    for _ in 0..n {
                        bytes.extend([(x % 10) as u8, (y % 10) as u8]);
                        x /= 10;
                        y /= 10;
                    }
                    count += 1;
                    if count % 20000 == 0 || count == 2 * radix * radix {
                        let file = dest.join(format!("p{n}-{j:03}"));
                        fs::File::create_new(file)
                            .unwrap()
                            .write_all(&bytes)
                            .unwrap();
                        bytes.clear();
                        j += 1;
                    }
                }
            }
        }
        assert_eq!(count, 2 * radix * radix);
        assert!(bytes.is_empty());
    }
}
