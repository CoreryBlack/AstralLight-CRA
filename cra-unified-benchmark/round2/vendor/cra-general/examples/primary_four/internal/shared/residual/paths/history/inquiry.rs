//! V5.3. The inference process only consumes a stream of experiences.
//! The simulator owns copies of the arithmetic model. A third process scores.
use super::*;
use std::io::{BufRead, BufReader, BufWriter, Write as _};
#[path = "inquiry/eval.rs"]
mod judge;
#[path = "inquiry/learner.rs"]
mod learner;
#[path = "inquiry/views.rs"]
mod views;
#[path = "inquiry/world.rs"]
mod world;
const SIZE: usize = 34;
const LIMIT: usize = 8;
const METHODS: [&str; 5] = ["active", "open", "draw0", "draw1", "draw2"];
#[derive(Serialize, Deserialize, Clone, Debug, PartialEq)]
#[serde(deny_unknown_fields)]
struct Reading {
    write: [f32; 32],
    raw: f64,
    feedback: i64,
    emitted: Option<i64>,
}
impl Reading {
    fn at(&self, i: usize) -> f64 {
        match i {
            0..32 => self.write[i] as f64,
            32 => self.raw,
            33 => self.feedback as f64,
            _ => unreachable!(),
        }
    }
}
#[derive(Serialize, Deserialize, Clone)]
#[serde(deny_unknown_fields)]
struct Experience {
    input: Key,
    past: Reading,
    other: Reading,
}
#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Start {
    memory: Vec<Experience>,
    initial: [Reading; 2],
    lottery: u64,
}
#[derive(Serialize, Deserialize, Debug, Clone, PartialEq)]
struct Design {
    pair: [usize; 2],
    utility: f64,
    witness: usize,
    predicted: [f64; 2],
    alternative: [f64; 2],
    variance: [[f64; 2]; 2],
}
#[derive(Serialize, Deserialize, Clone)]
struct Step {
    evidence: Vec<f64>,
    next: Option<Design>,
}
#[derive(Serialize, Deserialize)]
struct Trial {
    start: Start,
    methods: Vec<Vec<Step>>,
    responses: Vec<Vec<[Reading; 2]>>,
}
#[derive(Serialize, Deserialize)]
struct Private {
    digest: String,
    seed: u64,
    branch: String,
    block: usize,
    kind: String,
    row: usize,
    op: usize,
    hard: bool,
    before: usize,
    now: usize,
    silent: bool,
}
fn send<W: std::io::Write>(w: &mut W, x: &impl Serialize) -> Fallible<()> {
    serde_json::to_writer(&mut *w, x)?;
    w.write_all(b"\n")?;
    w.flush()?;
    Ok(())
}
fn receive<T: serde::de::DeserializeOwned>(r: &mut impl BufRead) -> Fallible<T> {
    let mut s = String::new();
    if r.read_line(&mut s)? == 0 {
        return Err("missing response".into());
    }
    Ok(serde_json::from_str(&s)?)
}
pub(super) fn run(args: &[String]) -> Fallible<()> {
    match args {
        [c] if c == "stream" => learner::stream(),
        [c, base, snap, dest, seed] if matches!(c.as_str(),"simulate"|"fresh"|"confirm") => world::simulate(
            Path::new(base),
            Path::new(snap),
            Path::new(dest),
            seed.parse()?,match c.as_str(){"fresh"=>Some(537091),"confirm"=>Some(539431),_=>None},
        ),
        [c, dir] if c == "score" => judge::score(Path::new(dir)),
        [c, dir] if c == "risk" => judge::risk(Path::new(dir)),
        [c, dir] if c == "views" => judge::views(Path::new(dir)),
        [c, file] if c == "verify" => learner::verify(Path::new(file)),
        _ => Err(
            "trace inquiry simulate/fresh/confirm ROOT SNAPSHOTS NEW SEED | views DIR | stream | verify PUBLIC | score DIR"
                .into(),
        ),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    fn obs() -> Reading {
        Reading {
            write: [0.; 32],
            raw: 2.2,
            feedback: 2,
            emitted: Some(2),
        }
    }

    #[test]
    fn reject_private_fields_in_legal_observations() {
        let mut o = serde_json::to_value(obs()).unwrap();
        assert!(serde_json::from_value::<Reading>(o.clone()).is_ok());
        o["row"] = json!(17);
        assert!(serde_json::from_value::<Reading>(o).is_err());
        let mut x = serde_json::to_value(Start {
            memory: vec![],
            initial: [obs(), obs()],
            lottery: 9,
        })
        .unwrap();
        x["branch"] = json!("located");
        assert!(serde_json::from_value::<Start>(x).is_err());
    }
}
