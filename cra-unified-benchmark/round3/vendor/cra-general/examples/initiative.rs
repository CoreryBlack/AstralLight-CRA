//! Standalone JSON-lines interface. No task definitions, scoring or optimizer.
use cra_general::{
    reversible::fold::{
        Fold, Point,
        circuit::inquiry::{Choice, Initiative},
    },
    train::Trainer,
};
use serde::Deserialize;
use serde_json::json;
use std::{
    env, fs,
    io::{self, BufRead, Write},
    path::Path,
};
#[derive(Deserialize)]
struct Request {
    cue: usize,
    input: Vec<Option<Point>>,
}
fn main() -> Result<(), Box<dyn std::error::Error>> {
    let a: Vec<_> = env::args().collect();
    if a.len() != 7 || !matches!(a[1].as_str(), "discover" | "recall") {
        return Err("initiative discover|recall LAYOUT STATE N SEED OUTPUT_OR_DASH".into());
    }
    let f: Fold = serde_json::from_slice(&fs::read(&a[2])?)?;
    let t = Trainer::load_checkpoint(&a[3])?;
    let n: usize = a[4].parse()?;
    let seed: u64 = a[5].parse()?;
    let mut lines = io::stdin().lock().lines();
    let mut out = io::stdout().lock();
    let (agent, net, binding) = if a[1] == "discover" {
        let (agent, m) = Initiative::unpack(&f, t.model())?;
        let net = f.compile(&m)?;
        let mut s = agent.start(&net, n, seed, 24)?;
        while let Some(q) = s.ask(Choice::Learned)? {
            writeln!(out, "{}", json!({"ask":q}))?;
            out.flush()?;
            let reply = lines.next().ok_or("missing outcome")??;
            s.observe(serde_json::from_str(&reply)?)?;
        }
        let b = s.binding();
        if b.methods.contains(&None) || b.objects.contains(&None) {
            writeln!(out, "{}", json!({"ready":false}))?;
            return Ok(());
        }
        if a[6] != "-" {
            if Path::new(&a[6]).exists() {
                return Err("use a new checkpoint path".into());
            }
            let bound = agent.consolidate(&f, &m, &s)?;
            Trainer::new(bound, *t.config())?.save_checkpoint(&a[6])?;
        }
        (agent, net, b)
    } else {
        let (agent, m, b) = Initiative::recall(&f, t.model(), n)?;
        (agent, f.compile(&m)?, b)
    };
    writeln!(out, "{}", json!({"ready":true}))?;
    out.flush()?;
    for line in lines {
        let q: Request = serde_json::from_str(&line?)?;
        if q.input.len() != n || q.cue >= 3 {
            return Err("inconsistent object count or cue".into());
        }
        let result = agent.model.tick(&net, &binding, q.cue, &q.input);
        writeln!(out, "{}", json!({"output":result}))?;
        out.flush()?;
    }
    Ok(())
}
