//! Text and display codec only. All learned decisions come from one frozen CPU checkpoint.
//! No math crate, scorer, candidate generation, or answer field.
use cra_general::{
    lm::{port_cell::events, working::EventBatch},
    train::native::discover::{Intervention, Pair, Query, joint::JointFile},
};
use cra_structure::{
    discover::horizon::{Learner, Predictor},
    transformer::{direct, prior, shared},
};
use serde::Deserialize;
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use std::{
    fs,
    io::{self, BufRead},
    path::Path,
};
type Any<T> = Result<T, Box<dyn std::error::Error>>;
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Codec {
    checkpoint: String,
    shared_alphabet: bool,
    arithmetic_only: bool,
    cue: [u8; 2],
    left: [u8; 10],
    right: [u8; 10],
    glyph: [u8; 10],
    symbols: [u8; 15],
}
#[derive(Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
enum Task {
    Frames {
        cue: u8,
        frames: Vec<Pair>,
    },
    Calculate {
        left: String,
        op: String,
        right: String,
    },
    Remember {
        a: u8,
        b: u8,
        delay: usize,
    },
    Read {
        streams: Vec<Vec<usize>>,
    },
    Delayed {
        a: [String; 2],
        b: [String; 2],
        ask: String,
        op: String,
        delay: usize,
    },
    Bound {
        cue: u8,
        streams: Vec<Vec<usize>>,
    },
}
fn streams(x: &[Vec<usize>]) -> Any<EventBatch> {
    if x.is_empty()
        || x.len() > 64
        || x[0].is_empty()
        || x[0].len() > 64
        || x.iter()
            .any(|r| r.len() != x[0].len() || r.iter().any(|v| *v >= 15))
    {
        return Err(
            "expected 1 to 64 equal-length sequences, 1 to 64 symbols, alphabet 0..14".into(),
        );
    }
    Ok(events(x)?)
}
fn indexed(map: &[u8], code: u8) -> Option<usize> {
    map.iter().position(|&x| x == code)
}
fn verify(table: &[u8]) -> Any<()> {
    let mut t = table.to_vec();
    t.sort_unstable();
    if t.iter().enumerate().any(|(i, &v)| v as usize != i) {
        return Err("invalid display alphabet".into());
    }
    Ok(())
}
fn task(c: &Codec, model: &dyn Predictor, t: Task) -> Any<Value> {
    let show = |y: &[Pair]| -> Any<Value> {
        let values = y
            .iter()
            .rev()
            .map(|step| indexed(&c.glyph, step[0]).map(|j| (b'0' + j as u8) as char))
            .collect::<Option<String>>()
            .ok_or("invalid answer symbol")?;
        Ok(json!({"display":values,"glyph_and_state_low_first":y}))
    };
    if !c.arithmetic_only
        && matches!(
            &t,
            Task::Calculate { .. } | Task::Delayed { .. } | Task::Bound { .. }
        )
    {
        return Err(
            "switch and late contain unlabelled operations. Use frames, read or remember".into(),
        );
    }
    match t {
        Task::Frames { cue, frames } => {
            if cue > 1
                || !(1..=64).contains(&frames.len())
                || frames.iter().flatten().any(|x| *x >= 10)
            {
                return Err("expected cue 0/1 and 1..64 encoded pairs".into());
            }
            let y = model.solve(
                &Query {
                    context: cue,
                    frames,
                },
                Intervention::Original,
            )?;
            Ok(json!({"glyph_and_state_low_first":y}))
        }
        Task::Calculate { left, op, right } => {
            if left.len() != right.len()
                || !(1..=64).contains(&left.len())
                || ![&left, &right]
                    .iter()
                    .all(|s| s.bytes().all(|v| v.is_ascii_digit()))
            {
                return Err("use two digit strings of equal width, 1 to 64 digits, including leading zeroes".into());
            }
            let context = match op.as_str() {
                "+" => c.cue[0],
                "-" => c.cue[1],
                _ => return Err("expected '+' or '-'".into()),
            };
            let frames = left
                .bytes()
                .rev()
                .zip(right.bytes().rev())
                .map(|(a, b)| [c.left[(a - b'0') as usize], c.right[(b - b'0') as usize]])
                .collect();
            show(&model.solve(&Query { context, frames }, Intervention::Original)?)
        }
        Task::Remember { a, b, delay } => {
            if a >= 10 || b >= 10 || delay > 59 {
                return Err("values must be 0..9 and delay 0..59".into());
            }
            let seq = |x: usize| {
                [10, a as usize, 11, b as usize]
                    .into_iter()
                    .chain((0..delay).map(|i| 12 + i % 3))
                    .chain([x])
                    .map(|j| c.symbols[j] as usize)
                    .collect::<Vec<_>>()
            };
            let (out, _) = model.respond(&streams(&[seq(10), seq(11)])?, 64)?;
            Ok(
                json!({"retrieved":out.iter().map(|&v|indexed(&c.symbols[..10],v)).collect::<Vec<_>>(),"raw":out}),
            )
        }
        Task::Read { streams: x } => {
            let ids = model.respond(&streams(&x)?, 64)?.0;
            Ok(json!({"raw":ids}))
        }
        Task::Delayed {
            a,
            b,
            ask,
            op,
            delay,
        } => {
            // Encode BOTH choices. Never select or supply the requested operand
            // to the arithmetic interface. The only queries are the last tags.
            let n = a[0].len();
            if !(1..=32).contains(&n)
                || delay > 59
                || a.iter()
                    .chain(&b)
                    .any(|v| v.len() != n || !v.bytes().all(|x| x.is_ascii_digit()))
                || ask.len() != 2
                || !ask.bytes().all(|x| matches!(x, b'A' | b'B'))
            {
                return Err("use equal width digits, ask AA, AB, BA or BB, delay 0..59".into());
            }
            let cue = match op.as_str() {
                "+" => c.cue[0],
                "-" => c.cue[1],
                _ => return Err("expected '+' or '-'".into()),
            };
            let mut x = Vec::with_capacity(2 * n);
            for i in (0..n).rev() {
                for (k, map) in [&c.left, &c.right].into_iter().enumerate() {
                    let digit = |v: &str| map[(v.as_bytes()[i] - b'0') as usize];
                    let mut row = vec![c.symbols[10], digit(&a[k]), c.symbols[11], digit(&b[k])];
                    row.extend((0..delay).map(|j| c.symbols[12 + (i + k + j) % 3]));
                    row.push(c.symbols[10 + (ask.as_bytes()[k] - b'A') as usize]);
                    x.push(row.into_iter().map(usize::from).collect());
                }
            }
            task(c, model, Task::Bound { cue, streams: x })
        }
        Task::Bound { cue, streams: x } => {
            if !c.shared_alphabet {
                return Err(
                    "this checkpoint has independent alphabets, use calculate or remember".into(),
                );
            }
            if cue > 1 || x.len() % 2 != 0 {
                return Err("expected cue 0/1 and two queries per frame".into());
            }
            // Exactly the same read-then-apply interface and batch order as assess.rs.
            if x.is_empty() || x.len() > 64 || x.iter().any(|r| r.len() != x[0].len()) {
                return Err("expected 1 to 32 equal-width paired streams".into());
            }
            let mut inputs = Vec::with_capacity(x.len());
            for rows in x.chunks(16) {
                inputs.extend(model.respond(&streams(rows)?, 64)?.0);
            }
            let outputs = if inputs.iter().all(|r| *r < 10) {
                let frames = inputs.as_chunks::<2>().0.to_vec();
                Some(model.solve(
                    &Query {
                        context: cue,
                        frames,
                    },
                    Intervention::Original,
                )?)
            } else {
                None
            };
            let recovered = |k: usize, map: &[u8]| {
                inputs
                    .chunks_exact(2)
                    .rev()
                    .map(|p| indexed(map, p[k]).map_or('?', |j| (b'0' + j as u8) as char))
                    .collect::<String>()
            };
            let y = outputs.as_ref().map(|y| show(y)).transpose()?;
            Ok(
                json!({"read_raw":inputs,"read_left":recovered(0,&c.left),"read_right":recovered(1,&c.right),
                "operation":if cue==c.cue[0]{"+"}else{"-"},"result":y}),
            )
        }
    }
}
fn main() -> Any<()> {
    let argv = std::env::args().collect::<Vec<_>>();
    if !(2..=3).contains(&argv.len()) {
        return Err("usage: cra-horizon-demo MODEL_DIRECTORY [TASKS.jsonl]".into());
    }
    let p = Path::new(&argv[1]);
    let c: Codec = serde_json::from_slice(&fs::read(p.join("codec.json"))?)?;
    for t in [&c.left[..], &c.right, &c.glyph, &c.cue, &c.symbols] {
        verify(t)?
    }
    if c.shared_alphabet {
        verify(&c.symbols[..10])?;
    }
    let raw = fs::read(p.join("model.ckpt"))?;
    if raw.len() > 32768 || format!("{:x}", Sha256::digest(&raw)) != c.checkpoint {
        return Err("wrong checkpoint for codec".into());
    }
    let model: Box<dyn Predictor> = match &raw.get(..4) {
        Some(b"TFR1") => Box::new(shared::Transformer::open(bincode::deserialize(&raw[4..])?)?),
        Some(b"TFP1") => Box::new(prior::Transformer::open(bincode::deserialize(&raw[4..])?)?),
        Some(b"TFD1") => Box::new(direct::Transformer::open(bincode::deserialize(&raw[4..])?)?),
        _ => Box::new(bincode::deserialize::<JointFile>(&raw)?.open()?),
    };
    drop(raw);
    let input: Box<dyn BufRead> = match argv.get(2) {
        Some(x) => Box::new(io::BufReader::new(fs::File::open(x)?)),
        None => Box::new(io::stdin().lock()),
    };
    for (i, line) in input.lines().enumerate() {
        let query: Task =
            serde_json::from_str(&line?).map_err(|e| format!("line {}: {e}", i + 1))?;
        println!("{}", task(&c, model.as_ref(), query)?);
    }
    Ok(())
}
