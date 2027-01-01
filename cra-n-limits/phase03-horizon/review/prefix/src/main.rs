//! Post-hoc prefix replay. The only labels available here are the four
//! development/training streams. This binary never reads an exam or a score.
//! Recreate the candidate learners at every horizon. Only after close and
//! verification will a different process assess the resulting checkpoints.
use cra_general::{lm::working::EventBatch, train::ports::PairRule};
use cra_structure::{
    Any, ROWS, batches,
    discover::{Episode, Query, evolution::Proposal, horizon::*},
    hash, put,
    transformer::{prior, shared},
};
use serde::{Serialize, de::DeserializeOwned};
use serde_json::{Value, json};
use std::{fs, path::Path};

struct Tape {
    q: Vec<Query>,
    items: Vec<Episode>,
    tasks: Vec<EventBatch>,
    y: Vec<i64>,
}
impl Tape {
    fn read(t: &Path, f: &Value) -> Any<Self> {
        let [a, b, x, y] = ["first/pool", "first/feedback", "course/x", "course/y"]
            .map(|p| fs::read(t.join(p)).unwrap());
        assert_eq!(json!([hash(&a), hash(&b), hash(&x), hash(&y)]), f["data"]);
        let q = Query::parse(&a);
        let items = q
            .iter()
            .zip(b.chunks_exact(4))
            .map(|(q, y)| Episode {
                query: q.clone(),
                observed: y.to_vec(),
            })
            .collect();
        Ok(Self {
            q,
            items,
            tasks: batches(&x)?,
            y: y.into_iter().map(i64::from).collect(),
        })
    }
    fn labels(&self, j: usize) -> Streams<'_> {
        Streams {
            input: &self.tasks[..j],
            labels: &self.y[..j * ROWS],
        }
    }
    fn queries(&self, i: usize, j: usize) -> Inputs<'_> {
        Inputs {
            sequences: &self.q[i - 32..i],
            tasks: &self.tasks[j.saturating_sub(2)..j],
        }
    }
}
fn read<T: DeserializeOwned>(root: &Path, name: &str) -> Any<T> {
    Ok(serde_json::from_slice(&fs::read(root.join(name))?)?)
}
fn verify<M: Learner>(source: &Path, out: &Path, f: &Value, t: &Tape, magic: &[u8]) -> Any<()>
where
    M::Image: DeserializeOwned + Serialize,
{
    let times: [usize; 5] = serde_json::from_value(f["times"].clone())?;
    let n: [usize; 5] = serde_json::from_value(f["timeline"].clone())?;
    let schedule: [usize; 6] = serde_json::from_value(f["schedule"].clone())?;
    assert_eq!(f["policy"], "Delayed");
    assert_eq!(f["budget"], "K");
    assert_eq!(schedule[1..], [8, 80, 144, 144, 32]);
    let mut checkpoints = vec![];
    for k in 0..4 {
        let folder = source.join(format!("r{k}"));
        let end = n[k + 1];
        let j = times[k + 1];
        let hist: Cursor = if k == 0 {
            let both = if times[0] > 0 { schedule[0] } else { 0 };
            Cursor {
                math: schedule[0],
                events: both,
                joint: both,
            }
        } else {
            serde_json::from_value(f["rounds"][k - 1]["cursor"].clone())?
        };
        let base = fs::read(folder.join("before.state"))?;
        assert_eq!(hash(&base), f["rounds"][k]["base"].as_str().unwrap());
        let initial: M::Image = bincode::deserialize(&base)?;
        let before = Study::seen(&t.items[..n[k]]);
        let data = Study::seen(&t.items[..end - 64]);
        let after = Study::seen(&t.items[..end - 32]);
        let labels = t.labels(j - 4);
        let continued = t.labels(j - 2);
        let a = t.queries(end - 32, j - 2);
        let b = t.queries(end, j);
        let old = if times[0] > 0 {
            t.queries(n[0] - 32 * k, times[0] - 2 * k)
        } else {
            t.queries(n[k], times[k])
        };
        let measured = old.predict(&M::open(M::resume(&initial)?.build(&before))?)?;
        let saved: Value = read(&folder, "anchor.json")?;
        assert_eq!(json!(measured), saved[0]);
        let commitment: Value = read(&folder, "commit.json")?;
        let edit: Proposal = serde_json::from_value(commitment["proposal"].clone())?;
        // Recover the candidate without using the saved location.
        let drawn = Proposal::interaction(
            M::resume(&initial)?.topology().unwrap(),
            f["seed"].as_u64().unwrap(),
            k,
            &t.q[n[k]..end - 64],
        );
        assert_eq!(drawn.address, edit.address);
        assert_eq!(drawn.coin, edit.coin);
        let a_expected: Value = read(&folder, "a.json")?;
        let b_expected: Value = read(&folder, "b.json")?;
        let shifts = [
            (&before, None, "quick", 8),
            (&data, None, "plus", 80),
            (&data, Some(&labels), "post", 144),
            (&after, Some(&continued), "later", 144),
        ];
        for arm in 0..2 {
            let mut net = M::resume(&initial)?;
            if arm == 1 {
                let mut proposal = drawn.clone();
                net.edit(&mut proposal);
                assert_eq!(json!(proposal), json!(edit));
            }
            let mut cursor = hist.clone();
            for (i, (support, events, label, steps)) in shifts.iter().copied().enumerate() {
                let step = cursor.learn(
                    &mut net,
                    Some(support),
                    events,
                    steps,
                    0.003,
                    PairRule::Mean,
                )?;
                let mut ck = magic.to_vec();
                ck.extend(bincode::serialize(&net.build(support))?);
                let stem = format!("{label}{arm}");
                if i != 1 {
                    let image = bincode::serialize(&net.snapshot())?;
                    assert_eq!(hash(&image), f["rounds"][k][label][arm].as_str().unwrap());
                    assert_eq!(image, fs::read(folder.join(format!("{stem}.state")))?);
                }
                if i > 1 {
                    assert_eq!(ck, fs::read(folder.join(format!("{stem}.ckpt")))?);
                }
                let (probe, expected) = if i == 3 {
                    (&b, &b_expected[arm])
                } else {
                    (&a, &a_expected[arm][i])
                };
                let forecast = probe.probe(&net, support, &old)?;
                assert_eq!(json!(forecast), *expected);
                let path = format!("r{k}-{stem}.ckpt");
                put(out.join(&path), &ck)?;
                checkpoints.push(json!({"name":path,"hash":hash(&ck),"arm":arm,"round":k,
                  "updates":([8,88,232,376][i]),"seen":step.seen,"clock":net.clocks(),"routes":net.mixed()}));
            }
        }
    }
    put(
        out.join("evidence.json"),
        &serde_json::to_vec(&checkpoints)?,
    )?;
    Ok(())
}
fn main() -> Any<()> {
    let args = std::env::args().collect::<Vec<_>>();
    assert_eq!(args.len(), 4, "archive-job four-file-training-dir output");
    let source = Path::new(&args[1]);
    let out = Path::new(&args[3]);
    let cfg: Value = read(source, "fit.json")?;
    let tape = Tape::read(Path::new(&args[2]), &cfg)?;
    fs::create_dir(out)?;
    let m = cfg["method"].as_str().unwrap();
    if m.starts_with("TfPrior") {
        verify::<prior::Transformer>(source, out, &cfg, &tape, b"TFP1")
    } else if m.starts_with("Tf") {
        verify::<shared::Transformer>(source, out, &cfg, &tape, b"TFR1")
    } else {
        verify::<Fused>(source, out, &cfg, &tape, b"")
    }
}
