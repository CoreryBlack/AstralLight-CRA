//! V5.1: passive observation of the real V4 forward passes. Only the scope
//! around Policy::solve enables collection. No scoring or update is in the tap.
use super::*;
use policy::{Attempt, Policy};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::cell::RefCell;
use std::collections::{BTreeMap, BTreeSet};
#[path = "history/blind.rs"]
mod blind;
#[path = "history/inquiry.rs"]
mod inquiry;
#[path = "history/measure.rs"]
mod measure;
#[path = "history/prefix.rs"]
mod prefix;
#[path = "history/store.rs"]
mod store;
const SCHEMA: u32 = 1;
type Key = [i64; 3];
fn key(q: Task) -> Key {
    [q.a, q.op as i64, q.b]
}
fn hash(bytes: &[u8]) -> String {
    format!("{:x}", Sha256::digest(bytes))
}

#[derive(Clone, Serialize, Deserialize)]
struct Packed {
    scale: f32,
    codes: Vec<i8>,
}
impl Packed {
    fn compress(v: &[f64]) -> Self {
        let peak = v.iter().map(|x| x.abs()).fold(0., f64::max);
        let scale = if peak == 0. { 1. } else { (peak / 127.) as f32 };
        let codes = v
            .iter()
            .map(|v| (v / scale as f64).round().clamp(-127., 127.) as i8)
            .collect();
        Self { scale, codes }
    }
    fn values(&self) -> impl Iterator<Item = f64> + '_ {
        self.codes.iter().map(|&q| q as f64 * self.scale as f64)
    }
}
#[derive(Clone, Serialize, Deserialize)]
struct State {
    // Four real slots of the final target, before writing, during reading
    // and after writing. Pooling uses the compact active row, not the token ID.
    pre_rms: [f32; 4],
    read_rms: [f32; 4],
    post_rms: [f32; 4],
    pair_gate: [u8; 4],
    pool: [u8; 4],
    channels: Packed,
    #[serde(skip_serializing_if = "Option::is_none")]
    slot_write: Option<Packed>,
}
#[derive(Clone, Copy, Serialize, Deserialize, PartialEq, Debug)]
enum Input {
    Query { task: Key, start: i64 },
    Judge { signal: f64 },
}
#[derive(Clone, Serialize, Deserialize)]
struct Frame {
    input: Input,
    output: f64,
    state: State,
}
struct Observed {
    frame: Frame,
    // For compression diagnostics. Do not retain the dense state.
    square_error: f64,
    energy: f64,
}
fn summarize(f: &LmForward, input: Input, output: f64) -> Fallible<Observed> {
    let source = |name: &str, n: usize| -> Fallible<&[f64]> {
        let t = f
            .value(name)
            .ok_or_else(|| format!("missing node {name}"))?;
        if t.numel() != n || !t.is_finite() {
            return Err(format!("invalid {name} in V5.1").into());
        }
        Ok(t.data())
    };
    let pre = &source("core.slot_state", 384)?[256..];
    let read = &source("core.read", 384)?[256..];
    let post = &source("core.candidate_state", 256)?[128..];
    let gate = &source("core.pair_gate", 12)?[8..];
    let pool = &source("core.pool_weights", 8)?[4..];
    let rms = |a: &[f64]| {
        std::array::from_fn(|s| {
            let slot = &a[32 * s..32 * s + 32];
            (dot(slot, slot) / 32.).sqrt() as f32
        })
    };
    let unit = |v: &[f64]| std::array::from_fn(|i| (255. * v[i]).round().clamp(0., 255.) as u8);
    let write: [f64; 128] = std::array::from_fn(|i| post[i] - pre[i]);
    let means: [f64; 32] =
        std::array::from_fn(|i| (0..4).map(|s| write[s * 32 + i]).sum::<f64>() / 4.);
    let channels = Packed::compress(&means);
    let square_error = channels
        .values()
        .zip(means)
        .map(|(a, b)| (a - b) * (a - b))
        .sum();
    let state = State {
        pre_rms: rms(pre),
        read_rms: rms(read),
        post_rms: rms(post),
        pair_gate: unit(gate),
        pool: unit(pool),
        channels,
        slot_write: Some(Packed::compress(&write)),
    };
    Ok(Observed {
        frame: Frame {
            input,
            output,
            state,
        },
        square_error,
        energy: dot(&means, &means),
    })
}

thread_local! {
    static TAP: RefCell<Option<Vec<Fallible<Observed>>>> = const {RefCell::new(None)};
}
fn observe(f: &LmForward, input: Input, out: f64) {
    TAP.with(|s| {
        if let Some(log) = s.borrow_mut().as_mut() {
            log.push(summarize(f, input, out));
        }
    });
}
pub(in super::super) fn number(f: &LmForward, q: Task, start: i64, out: f64) {
    observe(
        f,
        Input::Query {
            task: key(q),
            start,
        },
        out,
    );
}
pub(in super::super) fn judgment(f: &LmForward, signal: f64, out: f64) {
    observe(f, Input::Judge { signal }, out);
}
struct Scope;
impl Drop for Scope {
    fn drop(&mut self) {
        TAP.with(|s| {
            s.borrow_mut().take();
        });
    }
}
fn recording<T>(body: impl FnOnce() -> Fallible<T>) -> Fallible<(T, Vec<Observed>)> {
    TAP.with(|s| -> Fallible<()> {
        if s.borrow().is_some() {
            return Err("nested V5 recording".into());
        }
        *s.borrow_mut() = Some(Vec::new());
        Ok(())
    })?;
    let _scope = Scope;
    let value = body()?;
    let frames = TAP
        .with(|s| s.borrow_mut().take().unwrap())
        .into_iter()
        .collect::<Fallible<_>>()?;
    Ok((value, frames))
}

#[derive(Clone, Serialize, Deserialize, Debug)]
enum Role {
    First,
    Review,
    ProposalReview,
    Relation { link: usize, expected: i64 },
    LegacyJudge,
}
#[derive(Clone, Serialize, Deserialize)]
struct Step {
    role: Role,
    source: Option<usize>,
    frame: Frame,
}
#[derive(Clone, Serialize, Deserialize)]
struct Action {
    first: Option<i64>,
    proposal: Option<i64>,
    legacy: Option<i64>,
    intrinsic_only: Option<i64>,
    emitted: Option<i64>,
    conflict: bool,
    adopted: bool,
    steps: Vec<Step>,
}
#[derive(Clone, Serialize, Deserialize)]
struct Receipt {
    source: String,
    observed: i64,
    correct: bool,
    actual_minus_forecast: f64,
    actual_minus_emitted: Option<i64>,
}
#[derive(Clone, Serialize, Deserialize)]
struct Event {
    schema: u32,
    version: String,
    ordinal: usize,
    part: String,
    input: Key,
    forecast: f64,
    action: Action,
    feedback: Option<Receipt>,
}
impl Event {
    fn attach(&mut self, actual: i64, source: &str) -> Fallible<()> {
        if self.feedback.is_some() {
            return Err("feedback already recorded".into());
        }
        self.feedback = Some(Receipt {
            source: source.into(),
            observed: actual,
            correct: self.action.emitted == Some(actual),
            actual_minus_forecast: actual as f64 - self.forecast,
            actual_minus_emitted: self.action.emitted.map(|v| actual - v),
        });
        Ok(())
    }
    fn discard_detail(&mut self) {
        for step in &mut self.action.steps {
            step.frame.state.slot_write = None;
        }
    }
    fn priority(&self) -> (bool, bool, u64) {
        let near = (self.forecast - self.forecast.round()).abs();
        (self.action.conflict, self.action.adopted, near.to_bits())
    }
}
struct Builder {
    left: std::vec::IntoIter<Observed>,
    steps: Vec<Step>,
    error: f64,
    energy: f64,
}
impl Builder {
    fn push(
        &mut self,
        role: Role,
        source: Option<usize>,
        expected: Input,
        out: Option<f64>,
    ) -> Fallible<usize> {
        let o = self.left.next().ok_or("missing forward")?;
        if o.frame.input != expected || out.is_some_and(|n| n.to_bits() != o.frame.output.to_bits())
        {
            return Err("trace misaligned with executed branch".into());
        }
        let i = self.steps.len();
        self.error += o.square_error;
        self.energy += o.energy;
        self.steps.push(Step {
            role,
            source,
            frame: o.frame,
        });
        Ok(i)
    }
    fn review(
        &mut self,
        p: &Policy,
        input: Key,
        z: i64,
        parent: usize,
        e: &relations::Evidence,
    ) -> Fallible<usize> {
        let kind = if parent == 0 {
            Role::Review
        } else {
            Role::ProposalReview
        };
        let base = self.push(
            kind,
            Some(parent),
            Input::Query {
                task: input,
                start: z,
            },
            Some(e.intrinsic),
        )?;
        for c in &e.checks {
            let link = p
                .links
                .iter()
                .position(|r| *r == c.link)
                .ok_or("unbound relation")?;
            let task = [c.input[0], c.link.to as i64, c.input[1]];
            self.push(
                Role::Relation {
                    link,
                    expected: c.expected,
                },
                Some(base),
                Input::Query { task, start: 0 },
                Some(c.prediction),
            )?;
        }
        Ok(base)
    }
}
fn capture(m: &GeneralCraLm, p: &Policy, q: Task) -> Fallible<(Attempt, Event, f64, f64)> {
    let (a, frames) = recording(|| p.solve(m, q))?;
    let mut b = Builder {
        left: frames.into_iter(),
        steps: vec![],
        error: 0.,
        energy: 0.,
    };
    let input = key(q);
    b.push(
        Role::First,
        None,
        Input::Query {
            task: input,
            start: 0,
        },
        Some(a.raw),
    )?;
    if let Some(e) = &a.before {
        let first = b.review(p, input, a.first.ok_or("missing first")?, 0, e)?;
        if let Some(after) = &a.after {
            b.review(
                p,
                input,
                a.proposed.ok_or("missing proposal")?,
                first,
                after,
            )?;
        }
        b.push(
            Role::LegacyJudge,
            Some(first),
            Input::Judge {
                signal: e.intrinsic,
            },
            None,
        )?;
    }
    if b.left.next().is_some() {
        return Err("extra forward".into());
    }
    let action = Action {
        first: a.first,
        proposal: a.proposed,
        legacy: a.old,
        intrinsic_only: a.alone,
        emitted: a.last,
        conflict: a.before.as_ref().is_some_and(|v| v.conflict),
        adopted: a.first != a.last,
        steps: b.steps,
    };
    let event = Event {
        schema: SCHEMA,
        version: p.model.clone(),
        ordinal: 0,
        part: "interactive".into(),
        input,
        forecast: a.raw,
        action,
        feedback: None,
    };
    Ok((a, event, b.error, b.energy))
}

pub(super) fn run(args: &[String]) -> Fallible<()> {
    match args {
        [cmd, rest @ ..] if cmd == "blind" => blind::run(rest),
        [cmd, rest @ ..] if cmd == "inquiry" => inquiry::run(rest),
        [cmd, parent, run, baseline, out, seed, arm] if cmd == "collect" => store::save_snapshot(
            Path::new(parent),
            Path::new(run),
            Path::new(baseline),
            Path::new(out),
            seed,
            arm,
        ),
        [cmd, root] if cmd == "measure" => measure::report(Path::new(root), None),
        [cmd, root, archive] if cmd == "measure" => {
            measure::report(Path::new(root), Some(Path::new(archive)))
        }
        [cmd, dir, a, op, b] if cmd == "get" => {
            let mut r = store::Reader::open(Path::new(dir))?;
            let event = r.get(key(parse_task(a, op, b)?))?;
            println!("{}", serde_json::to_string_pretty(&event)?);
            Ok(())
        }
        [cmd, src, policy_path, a, op, b] if cmd == "ask" => {
            let (t, p) = policy::load_pair(src, policy_path)?;
            let (_, event, _, _) = capture(t.model(), &p, parse_task(a, op, b)?)?;
            println!("{}", serde_json::to_string_pretty(&event)?);
            Ok(())
        }
        _ => Err(concat!(
            "trace collect V3 V4 V4_REPORTS NEW_DIR SEED ARM | measure ROOT [CHANGES] | ",
            "get DIR A OP B | ask CKPT POLICY A OP B"
        )
        .into()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    fn toy() -> Fallible<(GeneralCraLm, Policy)> {
        let cfg = LmConfig::new(V, 32, 4, 4, 7)?;
        let m = GeneralCraLm::new(cfg, init_lm(&cfg, 1234))?;
        Ok((
            m,
            Policy {
                model: "synthetic".into(),
                links: vec![relations::Link {
                    from: 0,
                    to: 1,
                    order: [2, 1, 0],
                }],
                path: Default::default(),
                alone: Default::default(),
            },
        ))
    }
    #[test]
    fn tap_is_scoped_and_cannot_invent_or_overwrite_feedback() -> Fallible<()> {
        let (m, p) = toy()?;
        let q = parse_task("6", "+", "6")?;
        let bare = p.solve(&m, q)?;
        let (a, mut e, _, _) = capture(&m, &p, q)?;
        assert!(e.feedback.is_none());
        assert_eq!(json!(bare), json!(a));
        assert_eq!(e.action.steps[0].frame.output.to_bits(), a.raw.to_bits());
        assert_eq!(e.action.steps[0].frame.state.channels.codes.len(), 32);
        e.attach(12, "test")?;
        assert!(e.attach(13, "new").is_err());
        assert_eq!(e.feedback.unwrap().observed, 12);
        assert_eq!(json!(a), json!(p.solve(&m, q)?));
        Ok(())
    }
    #[test]
    fn nested_and_failed_captures_release_observer() -> Fallible<()> {
        assert!(recording(|| recording(|| Ok(()))).is_err());
        assert!(recording::<()>(|| Err("aborted".into())).is_err());
        assert!(recording(|| Ok(()))?.1.is_empty());
        Ok(())
    }
    #[test]
    fn quantization_is_bounded_and_handles_zero() {
        let v: Vec<_> = (-64..64).map(|n| n as f64 / 13.).collect();
        let p = Packed::compress(&v);
        for (x, y) in v.iter().zip(p.values()) {
            assert!((x - y).abs() < p.scale as f64 * 0.501);
        }
        assert!(Packed::compress(&[0.; 32]).values().all(|v| v == 0.));
    }
    #[test]
    fn review_drift_requires_identical_inputs() {
        let item = (
            Input::Query {
                task: [3, 2, 6],
                start: 17,
            },
            0.3,
        );
        let v = [item, item];
        assert!(prefix::distances(&v, &[item], 0.).is_none());
        let other = (
            Input::Query {
                task: [3, 2, 6],
                start: 18,
            },
            0.3,
        );
        assert!(prefix::distances(&v, &[item, other], 0.).is_none());
        assert_eq!(prefix::distances(&v, &v, 0.).unwrap()[1], 0.);
    }
}
