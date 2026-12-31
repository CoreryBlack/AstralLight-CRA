//! JSON-lines inference server. The environment supplies only outcomes.
//! A request is either autonomous learning with feedback, or pure prediction.
use cra_general::{
    reversible::fold::{
        Fold,
        circuit::flux::{Flux, Mode},
    },
    train::Trainer,
};
use serde::Deserialize;
use serde_json::json;
use std::{
    env, fs,
    io::{self, BufRead, Write},
};
#[derive(Deserialize)]
struct Request {
    cue: usize,
    input: Vec<f64>,
    learn: bool,
}
fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<_> = env::args().collect();
    if args.len() != 6 {
        return Err("flux LAYOUT STATE OBJECT_COUNT RANDOM_SEED MEMORY_OR_DASH".into());
    }
    let f: Fold = serde_json::from_slice(&fs::read(&args[1])?)?;
    let t = Trainer::load_checkpoint(&args[2])?;
    let (a, m) = Flux::unpack(&f, t.model())?;
    let net = f.compile(&m)?;
    let n = args[3].parse()?;
    let mut state = a.start(n, args[4].parse()?)?;
    if args[5] != "-" {
        state.restore(serde_json::from_slice(&fs::read(&args[5])?)?)?
    }
    let mut lines = io::stdin().lock().lines();
    let mut out = io::stdout().lock();
    while let Some(line) = lines.next() {
        let r: Request = serde_json::from_str(&line?)?;
        if r.input.len() != n || r.cue >= 3 {
            return Err("invalid input shape".into());
        }
        let x: Vec<_> = r.input.iter().map(|&z| Some([z, 1.])).collect();
        let pred = a.tick(&net, &state.binding(), r.cue, &x);
        writeln!(out, "{}", json!({"prediction":pred}))?;
        out.flush()?;
        if r.learn {
            let outcome = serde_json::from_str(&lines.next().ok_or("expected an outcome")??)?;
            let action = a.observe(
                &net,
                &mut state,
                r.cue,
                &r.input,
                outcome,
                Mode::Full,
                |k, x| {
                    let mut exchange = || -> Result<f64, Box<dyn std::error::Error>> {
                        writeln!(out, "{}", json!({"ask":{"cue":k,"input":x}}))?;
                        out.flush()?;
                        Ok(serde_json::from_str(
                            &lines.next().ok_or("expected an outcome")??,
                        )?)
                    };
                    exchange().unwrap_or(f64::NAN)
                },
            )?;
            writeln!(out, "{}", json!({"action":action,"memory":state.memory()}))?;
            out.flush()?;
        }
    }
    Ok(())
}
