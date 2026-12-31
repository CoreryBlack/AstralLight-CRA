//! Free-running generation on combinations absent from training. Each
//! condition reuses the exact one-byte evaluation prompts. No intermediate
//! labels, answer masks or stage boundaries enter the feedback policy.
use super::*;
use crate::{binding, data::FASHION_BYTES, names};
use cra_general::multimodal::Session;

const LEN: usize = 1 + names::SIZE;
#[derive(Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
enum Mode {
    /// Keep all past activations, including any previously deferred rows.
    Append,
    /// Only the learned gate and the previous prediction may change state.
    Feedback,
    /// Ignore length differences in the training history, same weights.
    Pooled,
    /// External boundary at byte one. The predicted symbol is still used.
    External,
    /// Main path only. There is no automatic change of state here.
    Off,
}

#[derive(Default, Serialize)]
struct Work {
    opened: usize,
    merged: usize,
    feedback_count: usize,
    external_resets: usize,
    concept_queries: usize,
    bridge_queries: usize,
    writes: usize,
    reads: usize,
    deferred_rows: usize,
    peak_live_cache_bytes: usize,
}

/// Does not receive task or label. All eight emissions compete against 256 bytes.
fn generate(
    state: &mut Session<'_>,
    mode: Mode,
    pixels: &[f64],
    prompt: &[u8],
    work: &mut Work,
) -> Any<[u8; LEN]> {
    let (&last, prefix) = prompt.split_last().ok_or("empty prompt")?;
    let mut byte = last;
    let mut output = [0; LEN];
    state.reset();
    state.prefill(pixels, prefix)?;
    work.peak_live_cache_bytes = work.peak_live_cache_bytes.max(state.cached_bytes());
    for (i, out) in output.iter_mut().enumerate() {
        if mode == Mode::External && i == 1 {
            work.deferred_rows += state.deferred_rows();
            work.external_resets += 1;
            state.reset();
        }
        let scores = if i > 0 && matches!(mode, Mode::Feedback | Mode::Pooled) {
            state.feedback(byte)?
        } else {
            state.byte(byte)?
        };
        byte = winner(&scores);
        *out = byte;
        if let Some(d) = state.decision() {
            work.opened += usize::from(d.slot_count > 0);
            work.merged += usize::from(d.merged);
            work.concept_queries += usize::from(d.concept.is_some());
            work.bridge_queries += d.intermediate;
            work.reads += d.reads;
            work.writes += d.slot_writes;
        }
        work.peak_live_cache_bytes = work.peak_live_cache_bytes.max(state.cached_bytes());
    }
    work.deferred_rows += state.deferred_rows();
    work.feedback_count += state.feedback_count();
    Ok(output)
}

// The lexical convention belongs only to the scorer. Even a valid alias
// from the other alphabet fails the exact criterion.
fn name(id: u8) -> Option<[u8; names::SIZE]> {
    let i = FASHION_BYTES
        .iter()
        .position(|&x| x == id)
        .or_else(|| binding::VALUES.iter().position(|&x| x == id))?;
    Some(names::bytes(Kind::Spell, FASHION_BYTES[i]))
}

#[derive(Default, Serialize)]
struct Scores {
    n: usize,
    first_correct: usize,
    name_correct: usize,
    valid_name: usize,
    coherent: usize,
    exact: usize,
    groups: usize,
    groups_exact: usize,
}
impl Scores {
    fn add(&mut self, predicted: &[[u8; LEN]], labels: &[u8], width: usize) -> Any<()> {
        if predicted.len() != labels.len() || labels.is_empty() || labels.len() % width != 0 {
            return Err("incomplete intervention group".into());
        }
        for (outs, answers) in predicted
            .chunks_exact(width)
            .zip(labels.chunks_exact(width))
        {
            let mut all = true;
            for (out, &label) in outs.iter().zip(answers) {
                let expect = name(label).ok_or("missing evaluation word")?;
                self.n += 1;
                self.first_correct += usize::from(out[0] == label);
                self.valid_name += usize::from(
                    FASHION_BYTES
                        .iter()
                        .any(|&c| names::bytes(Kind::Spell, c) == out[1..]),
                );
                self.name_correct += usize::from(expect == out[1..]);
                self.coherent += usize::from(name(out[0]).is_some_and(|v| v == out[1..]));
                let correct = out[0] == label && expect == out[1..];
                self.exact += usize::from(correct);
                all &= correct;
            }
            self.groups += 1;
            self.groups_exact += usize::from(all);
        }
        Ok(())
    }
}

fn assess(m: &Decoder, data: &Data, k: Kind, mode: Mode, limit: Option<usize>) -> Any<Value> {
    let mut state = if mode == Mode::Off {
        m.routed_session(Policy::Off)?
    } else {
        m.session()
    };
    let width = if k.four() { 4 } else { 2 };
    let mut samples = Sha256::new();
    samples.update(b"joint-lab-eval-v1");
    samples.update([k as u8, 1, 0, 0]);
    let mut predictions = Sha256::new();
    let mut first = Sha256::new();
    let mut scores = Scores::default();
    let mut work = Work::default();
    let mut rng = data.eval_rng(k);
    let mut ids = data.pool(k, Some(true), &mut rng);
    if let Some(n) = limit {
        ids.truncate(n.saturating_mul(width));
    }
    for chunk in ids.chunks(32) {
        let (b, y) = data.batch(k, chunk, Some(true), &mut rng)?;
        evaluation::record_batch(&mut samples, &b, &y);
        let p = b.patches.as_ref().map_or(&[][..], |x| x.data());
        let stride = p.len() / b.size;
        let len = b.text.len() / b.size;
        if len + stride / m.config().patch_width + LEN - 1 > m.config().context {
            return Err("insufficient context for full answer".into());
        }
        let mut outs = Vec::with_capacity(b.size);
        for (row, query) in b.text.chunks_exact(len).enumerate() {
            let out = generate(
                &mut state,
                mode,
                &p[row * stride..(row + 1) * stride],
                query,
                &mut work,
            )?;
            first.update([out[0]]);
            predictions.update(out);
            outs.push(out);
        }
        scores.add(&outs, &y, width)?;
    }
    Ok(
        json!({"task":format!("{}_new",k.name()),"mode":mode,"group_size":width,
    "samples_sha256":format!("{:x}",samples.finalize()),"first_sha256":format!("{:x}",first.finalize()),
    "prediction_sha256":format!("{:x}",predictions.finalize()),
    "output_bytes":scores.n*LEN,"address_and_output_bytes":scores.n*LEN+work.concept_queries+work.bridge_queries,
    "scores":scores,"work":work}),
    )
}

pub fn complete(spec: &Path, cache: &Path, dir: &Path, limit: Option<usize>) -> Any<()> {
    if limit == Some(0) {
        return Err("empty group limit".into());
    }
    for s in load_studies(spec)? {
        let held = s
            .world
            .eval_only
            .iter()
            .filter(|k| k.binding() || k.chain())
            .copied()
            .collect::<Vec<_>>();
        if !s.world.tasks.contains(&Kind::Spell) || held.is_empty() {
            return Err("completion requires spell and held-out binding tasks".into());
        }
        let data = Data::load(cache, s.world.clone(), s.split)?;
        for seed in s.seeds.iter().copied() {
            for arm in &s.arms {
                let (m, hash) = restore(&s, arm, seed, dir)?;
                let pooled = m.clone().pooled_continuation();
                for &k in &held {
                    for mode in [
                        Mode::Feedback,
                        Mode::Pooled,
                        Mode::Append,
                        Mode::External,
                        Mode::Off,
                    ] {
                        if mode == Mode::Off && arm.mixer.workspace().is_none() {
                            continue;
                        }
                        if mode == Mode::Pooled && !m.continuation_enabled() {
                            continue;
                        }
                        let active = if mode == Mode::Pooled { &pooled } else { &m };
                        let mut record = assess(active, &data, k, mode, limit)?;
                        record["study"] = json!(s.id);
                        record["seed"] = json!(seed);
                        record["arm"] = json!(arm.name);
                        record["checkpoint_sha256"] = json!(hash);
                        record["max_groups"] = json!(limit);
                        record["continuation_starts"] = json!(active.continuation_starts());
                        println!("{record}");
                    }
                }
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn scoring_keeps_code_coherence_and_joint_criteria_distinct() -> Any<()> {
        let make = |id: u8, word: u8| {
            let mut row = [id; LEN];
            row[1..].copy_from_slice(&name(word).unwrap());
            row
        };
        let mut s = Scores::default();
        let rows = [
            make(b'0', b'a'),
            make(b'b', b'1'),
            make(b'2', b'c'),
            make(b'd', b'e'),
        ];
        s.add(&rows, b"0bcd", 2)?;
        assert_eq!((s.groups, s.groups_exact), (2, 1));
        assert_eq!(
            (s.first_correct, s.coherent, s.exact, s.name_correct),
            (3, 3, 2, 3)
        );
        assert!(s.add(&rows[..3], b"0bc", 2).is_err());
        assert!(s.add(&rows, b"0b@d", 2).is_err());
        Ok(())
    }
    #[test]
    fn feedback_without_a_verified_proposal_is_exactly_normal_decoding() -> Any<()> {
        let m = Decoder::new(
            Config {
                mixer: Mixer::Carry {
                    groups: 2,
                    slots: 0,
                },
                width: 8,
                ff: 16,
                layers: 1,
                patch_width: 4,
                context: 32,
            },
            42,
        )?
        .with_continuation(true);
        let mut session = m.session();
        let mut w = Work::default();
        let mut first: Option<[u8; LEN]> = None;
        for mode in [Mode::Feedback, Mode::Append, Mode::External] {
            let x = generate(&mut session, mode, &[1.; 4], b"abc?", &mut w)?;
            if let Some(r) = first {
                assert_eq!(r[0], x[0]);
                if mode != Mode::External {
                    assert_eq!(r, x);
                }
            }
            first = Some(x);
        }
        assert_eq!((w.feedback_count, w.external_resets), (0, 1));
        Ok(())
    }
}
