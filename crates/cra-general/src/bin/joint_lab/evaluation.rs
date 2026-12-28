//! One immutable model, independent evaluation conditions and explicit controls.
//! The optimizer, latency benchmark and within-condition reduction stay serial.
use super::super::{binding, names};
use super::*;
use std::sync::atomic::{AtomicUsize, Ordering};

pub(super) fn record_batch(digest: &mut Sha256, b: &Batch, y: &[u8]) {
    for size in [
        b.size,
        b.text.len(),
        b.patches.as_ref().map_or(0, |x| x.numel()),
        y.len(),
    ] {
        digest.update((size as u64).to_le_bytes());
    }
    digest.update(&b.text);
    if let Some(x) = &b.patches {
        for pixel in x.data() {
            digest.update(pixel.to_le_bytes());
        }
    }
    digest.update(y);
}

fn prediction(kind: Kind, scores: &[f64]) -> Option<u8> {
    if !kind.named() {
        return Some(winner(scores));
    }
    let mut output = [0; names::SIZE];
    for (byte, row) in output.iter_mut().zip(scores.chunks_exact(256)) {
        *byte = winner(row);
    }
    kind.classes()
        .iter()
        .copied()
        .find(|&label| names::bytes(kind, label) == output)
}

#[derive(Default, Serialize)]
struct KeyOutcomes {
    both_right: usize,
    key_only: usize,
    answer_only: usize,
    neither: usize,
}

#[derive(Default)]
struct Metrics {
    // Populated only for visual rule queries, reset after each chunk.
    actions: Vec<(bool, Option<u8>)>,
    key: KeyOutcomes,
    prediction_digest: Sha256,
    // Cumulative counts strictly above the listed gain thresholds.
    gain_thresholds: [usize; 9],
    gain_observations: usize,
    valid: usize,
    valid_utf8: usize,
    n: usize,
    correct: usize,
    both: usize,
    all_four: usize,
    even_correct: usize,
    identical_answers: usize,
    bits: f64,
    confusion: Vec<Vec<usize>>,
    opened: usize,
    concepts: usize,
    recomposed: usize,
    regrouped: usize,
    ambiguous: usize,
    transferred: usize,
    renamed: usize,
    deferred: usize,
    feedback: usize,
    inverse: InverseStats,
    suffix_reads: usize,
    suffix_changes: usize,
    selected_links: usize,
    bridge_queries: usize,
    segment_cache: usize,
    merged: usize,
    writes: usize,
    reads: usize,
    elapsed: f64,
    cache: usize,
    peak_live_bytes: usize,
}
impl Metrics {
    /// The table is bijective. Recover the expected key *for scoring only*,
    /// after the model has produced both predictions. No call to the
    /// decoder or the gate has access to this label.
    fn score_keys(&mut self, text: &[u8], y: &[u8], scores: &[f64]) -> Any<()> {
        let width = text.len() / y.len().max(1);
        if self.actions.len() != y.len()
            || ![binding::LEN, binding::CHAIN_LEN].contains(&width)
            || text.len() != width * y.len()
            || scores.len() != 256 * y.len()
        {
            return Err("inconsistent visual binding trace".into());
        }
        for (i, &label) in y.iter().enumerate() {
            let Some(pred) = self.actions[i].1 else {
                continue;
            };
            let start = i * width;
            let mut expected = label;
            for table in text[start..start + width - 1].rchunks_exact(binding::LEN - 1) {
                expected = table
                    .chunks_exact(2)
                    .find(|kv| kv[1] == expected)
                    .ok_or("missing scoring key")?[0];
            }
            let correct = winner(&scores[i * 256..(i + 1) * 256]) == label;
            match (expected == pred, correct) {
                (true, true) => self.key.both_right += 1,
                (true, false) => self.key.key_only += 1,
                (false, true) => self.key.answer_only += 1,
                (false, false) => self.key.neither += 1,
            }
        }
        Ok(())
    }
    fn add(&mut self, kind: Kind, logits: &[f64], y: &[u8]) -> Any<()> {
        let labels = kind.classes();
        let c = labels.len();
        if self.confusion.is_empty() {
            self.confusion = vec![vec![0; c + 1]; c];
        }
        if y.is_empty()
            || !logits.iter().all(|x| x.is_finite())
            || logits.len() != y.len() * kind.outputs() * 256
            || (kind.paired() && y.len() % 2 != 0)
            || (kind.four() && y.len() % 4 != 0)
        {
            return Err("bad evaluation count".into());
        }
        let mut previous = false;
        let mut group_ok = true;
        for (i, (scores, &label)) in logits.chunks_exact(256 * kind.outputs()).zip(y).enumerate() {
            let pred = prediction(kind, scores);
            let correct = pred == Some(label);
            if let Some(id) = pred.filter(|_| !kind.named()) {
                self.prediction_digest.update([id]);
            }
            if kind.four() {
                group_ok &= correct;
                if i % 4 == 3 {
                    self.all_four += usize::from(group_ok);
                    group_ok = true;
                }
            }
            if c > 0 {
                let target = labels
                    .iter()
                    .position(|&b| b == label)
                    .ok_or("invalid evaluation label")?;
                let chosen = labels.iter().position(|&b| Some(b) == pred).unwrap_or(c);
                self.confusion[target][chosen] += 1;
            }
            if i % 2 != 0 {
                if kind.paired() {
                    let stride = 256 * kind.outputs();
                    let prev = &logits[(i - 1) * stride..i * stride];
                    self.identical_answers += usize::from(
                        prev.chunks_exact(256)
                            .map(winner)
                            .eq(scores.chunks_exact(256).map(winner)),
                    );
                }
                self.both += usize::from(correct && previous)
            } else {
                self.even_correct += usize::from(correct)
            }
            if kind.named() {
                self.valid += usize::from(pred.is_some());
                let generated: Vec<_> = scores.chunks_exact(256).map(winner).collect();
                self.prediction_digest.update(&generated);
                self.valid_utf8 += usize::from(std::str::from_utf8(&generated).is_ok());
            } else {
                let pred = pred.unwrap() as usize;
                self.bits += (scores[pred] - scores[label as usize]
                    + scores
                        .iter()
                        .map(|x| (x - scores[pred]).exp())
                        .sum::<f64>()
                        .ln())
                    / std::f64::consts::LN_2;
            }
            self.correct += usize::from(correct);
            self.n += 1;
            previous = correct;
        }
        Ok(())
    }
    fn result(&self, kind: Kind) -> Value {
        let mut r = json!({"correct":self.correct,"n":self.n,"bits":self.bits/self.n as f64,"forward_ms":self.elapsed*1000.,"active":self.opened,"merged":self.merged,"slot_writes":self.writes,"cache_scalars":self.cache});
        if self.inverse.attempted > 0 {
            r["inverse"] = json!(self.inverse);
        }
        r["slot_reads"] = json!(self.reads);
        r["concept_queries"] = json!(self.concepts);
        if self.selected_links > 0 {
            r["selected_links"] = json!(self.selected_links);
        }
        if self.suffix_reads > 0 {
            r["suffix_reads"] = json!(self.suffix_reads);
            r["suffix_changes"] = json!(self.suffix_changes);
        }
        if self.deferred > 0 {
            r["deferred_rows"] = json!(self.deferred);
        }
        if self.feedback > 0 {
            r["feedback_count"] = json!(self.feedback);
        }
        if self.ambiguous > 0 {
            r["ambiguous"] = json!(self.ambiguous);
        }
        if self.renamed > 0 {
            r["renamed"] = json!(self.renamed);
        }
        if self.transferred > 0 {
            r["transferred"] = json!(self.transferred);
        }
        if self.regrouped > 0 {
            r["regrouped"] = json!(self.regrouped);
        }
        if self.segment_cache > 0 {
            r["recomposed"] = json!(self.recomposed);
            r["bridge_queries"] = json!(self.bridge_queries);
            r["peak_segment_cache_bytes"] = json!(self.segment_cache);
        }
        r["prediction_sha256"] = json!(format!("{:x}", self.prediction_digest.clone().finalize()));
        if self.gain_observations > 0 {
            r["gain_counts"] =
                json!({"observed":self.gain_observations,"above":self.gain_thresholds});
        }
        if self.key.both_right + self.key.key_only + self.key.answer_only + self.key.neither > 0 {
            r["key_outcomes"] = json!(self.key);
        }
        let c = self.confusion.len();
        if c > 0 {
            let mut recall = Vec::new();
            let mut f1 = Vec::new();
            for j in 0..c {
                let hits = self.confusion[j][j] as f64;
                let support = self.confusion[j].iter().sum::<usize>();
                let predicted = self.confusion.iter().map(|row| row[j]).sum::<usize>();
                recall.push(hits / support.max(1) as f64);
                f1.push(2. * hits / (support + predicted).max(1) as f64);
            }
            r["recall"] = json!(recall);
            r["macro_f1"] = json!(f1.iter().sum::<f64>() / c as f64);
            r["confusion"] = json!(self.confusion);
        }
        r["peak_live_cache_bytes"] = json!(self.peak_live_bytes);
        r["output_bytes"] = json!(self.n * kind.outputs());
        if kind.named() {
            r.as_object_mut().unwrap().remove("bits");
            r["valid_name"] = json!(self.valid);
            r["valid_utf8"] = json!(self.valid_utf8);
        }
        if kind.paired() {
            r["both"] = json!(self.both);
            r["identical_answers"] = json!(self.identical_answers);
            if kind.four() {
                r["all_four"] = json!(self.all_four);
            }
            if kind.binding() || kind == Kind::Locate {
                r["first"] = json!(self.even_correct);
                r["second"] = json!(self.correct - self.even_correct);
            } else {
                r["left"] = json!(self.even_correct);
                r["right"] = json!(self.correct - self.even_correct);
            }
        }
        r
    }
}

/// Pre-fill each image once per query. Use the same streaming interface
/// for every arm, including scoring bytes under the true prefix.
fn forward(
    model: &Decoder,
    b: &Batch,
    k: Kind,
    m: &mut Metrics,
    policy: Option<Policy>,
) -> Any<Vec<f64>> {
    let mut logits = Vec::with_capacity(b.size * b.positions.len() * k.outputs() * 256);
    let l = b.text.len() / b.size;
    m.actions.clear();
    let now = Instant::now();
    let mut session = match policy {
        None => model.session(),
        Some(p) => model.routed_session(p)?,
    };
    for i in 0..b.size {
        if i > 0 {
            session.reset();
        }
        let patches = if let Some(x) = &b.patches {
            let n = x.numel() / b.size;
            &x.data()[i * n..(i + 1) * n]
        } else {
            &[]
        };
        let row = &b.text[i * l..(i + 1) * l];
        let (prefix, queries) = row.split_at(if k.text() {
            0
        } else if k.raster() {
            b.positions[0]
        } else {
            l - 1
        });
        session.prefill(patches, prefix)?;
        m.peak_live_bytes = m.peak_live_bytes.max(session.cached_bytes());
        for &id in queries {
            let mut token = id;
            for step in 0..k.outputs() {
                let row = if step == 0 {
                    session.byte(token)?
                } else {
                    session.feedback(token)?
                };
                m.peak_live_bytes = m.peak_live_bytes.max(session.cached_bytes());
                if step + 1 < k.outputs() {
                    token = winner(&row);
                }
                logits.extend_from_slice(&row);
                if let Some(r) = session.inverse_read() {
                    m.inverse.record(r);
                }
                if let Some(read) = session.suffix_read() {
                    m.suffix_reads += 1;
                    m.suffix_changes += usize::from(read.changed);
                }
                if k.binding() {
                    let action = session.decision();
                    m.actions.push((
                        action.is_some_and(|d| d.slot_count > 0),
                        action.and_then(|d| d.concept),
                    ));
                }
                if let Some(d) = session.decision() {
                    if let Some(gain) = d.expected_gain {
                        m.gain_observations += 1;
                        for (n, cost) in m
                            .gain_thresholds
                            .iter_mut()
                            .zip([0., 0.12, 0.24, 0.32, 0.4, 0.48, 0.56, 0.64, 0.8])
                        {
                            *n += usize::from(gain > cost);
                        }
                    }
                    m.opened += usize::from(d.slot_count != 0);
                    m.concepts += usize::from(d.concept.is_some());
                    m.recomposed += usize::from(d.segments > 1);
                    m.regrouped += usize::from(d.regrouped);
                    m.ambiguous += usize::from(d.ambiguous);
                    m.transferred += usize::from(d.transferred);
                    m.renamed += usize::from(d.renamed);
                    m.selected_links += d.selected_links;
                    m.bridge_queries += d.intermediate;
                    m.segment_cache = m.segment_cache.max(d.segment_cache_bytes);
                    m.merged += usize::from(d.merged);
                    m.writes += d.slot_writes;
                    m.reads += d.reads;
                }
            }
        }
        m.cache = m.cache.max(session.cached_scalars());
        m.deferred += session.deferred_rows();
        m.feedback += session.feedback_count();
    }
    m.elapsed += now.elapsed().as_secs_f64();
    Ok(logits)
}

/// Give *every* model the same explicit decomposition control, including
/// the plain Transformer. Predict one unrestricted byte per intermediate
/// stage. An optional image and each complete table are separate stages.
#[derive(Default)]
struct Serial {
    final_stage: Metrics,
    first_opened: usize,
    first_bytes: usize,
    first_merged: usize,
    first_writes: usize,
    first_reads: usize,
}
impl Serial {
    fn add(&mut self, model: &Decoder, b: &Batch, k: Kind, y: &[u8]) -> Any<()> {
        if k.binding() != b.patches.is_some() {
            return Err("invalid visual control".into());
        }
        let mut out = Vec::with_capacity(256 * b.size);
        let mut session = model.session();
        let now = Instant::now();
        let m = &mut self.final_stage;
        m.actions.clear();
        for (i, row) in b.text.chunks_exact(b.text.len() / b.size).enumerate() {
            let image = if let Some(t) = &b.patches {
                let n = t.numel() / b.size;
                &t.data()[i * n..(i + 1) * n]
            } else {
                &[]
            };
            let (&query, evidence) = row.split_last().ok_or("empty query")?;
            let (prior, last) = stages(image, evidence);
            let mut concept = query;
            session.reset();
            for (patches, prefix) in prior {
                session.prefill(patches, prefix)?;
                concept = winner(&session.byte(concept)?);
                self.first_bytes += 1;
                if !patches.is_empty() {
                    m.actions.push((true, Some(concept)));
                }
                if let Some(d) = session.decision() {
                    self.first_opened += usize::from(d.slot_count > 0);
                    self.first_merged += usize::from(d.merged);
                    self.first_writes += d.slot_writes;
                    self.first_reads += d.reads;
                }
                m.peak_live_bytes = m.peak_live_bytes.max(session.cached_bytes());
                m.cache = m.cache.max(session.cached_scalars());
                session.reset();
            }
            session.prefill(&[], last)?;
            m.peak_live_bytes = m.peak_live_bytes.max(session.cached_bytes());
            out.extend(session.byte(concept)?);
            m.deferred += session.deferred_rows();
            m.peak_live_bytes = m.peak_live_bytes.max(session.cached_bytes());
            m.cache = m.cache.max(session.cached_scalars());
            if let Some(d) = session.decision() {
                m.opened += usize::from(d.slot_count > 0);
                m.merged += usize::from(d.merged);
                m.writes += d.slot_writes;
                m.reads += d.reads;
                m.ambiguous += usize::from(d.ambiguous);
                m.transferred += usize::from(d.transferred);
                m.selected_links += d.selected_links;
                m.segment_cache = m.segment_cache.max(d.segment_cache_bytes);
            }
        }
        m.elapsed += now.elapsed().as_secs_f64();
        if k.binding() {
            m.score_keys(&b.text, y, &out)?;
        }
        m.add(k, &out, y)
    }
    fn result(&self, k: Kind) -> Value {
        let mut r = self.final_stage.result(k);
        r["intermediate"] = json!({"bytes":self.first_bytes,"active":self.first_opened,
            "merged":self.first_merged,"slot_writes":self.first_writes,"slot_reads":self.first_reads});
        r
    }
}

#[derive(Default)]
struct Audit {
    off: Metrics,
    always: Metrics,
    fixes: usize,
    harms: usize,
    possible_fixes: usize,
    possible_harms: usize,
    missed_closed: usize,
    missed_rejected: usize,
    avoided_closed: usize,
    avoided_rejected: usize,
}
impl Audit {
    fn add(
        &mut self,
        model: &Decoder,
        b: &Batch,
        k: Kind,
        y: &[u8],
        (scores, chosen_metrics): (&[f64], &Metrics),
        canonical: &[u8],
    ) -> Any<()> {
        let off = forward(model, b, k, &mut self.off, Some(Policy::Off))?;
        let always = forward(model, b, k, &mut self.always, Some(Policy::Always))?;
        self.off.add(k, &off, y)?;
        self.always.add(k, &always, y)?;
        if k.binding() {
            self.always.score_keys(canonical, y, &always)?;
        }
        for (i, &label) in y.iter().enumerate() {
            let stride = 256 * k.outputs();
            let r = i * stride..(i + 1) * stride;
            let hit = |x: &[f64]| prediction(k, x) == Some(label);
            let base = &off[r.clone()];
            let candidate = &always[r.clone()];
            let chosen = &scores[r];
            // Greedy multi-byte controls can produce different prefixes
            // after the first byte. Only that first query shares a prefix.
            if chosen[..256] != base[..256] && chosen[..256] != candidate[..256] {
                return Err("route returned neither exit".into());
            }
            let good = hit(base);
            self.fixes += usize::from(!good && hit(chosen));
            self.harms += usize::from(good && !hit(chosen));
            self.possible_fixes += usize::from(!good && hit(candidate));
            self.possible_harms += usize::from(good && !hit(candidate));
            if k.binding() && hit(chosen) == good && hit(candidate) != good {
                let opened = chosen_metrics.actions[i].0;
                match (good, opened) {
                    (false, false) => self.missed_closed += 1,
                    (false, true) => self.missed_rejected += 1,
                    (true, false) => self.avoided_closed += 1,
                    (true, true) => self.avoided_rejected += 1,
                }
            }
        }
        Ok(())
    }
    fn result(&self, k: Kind) -> Value {
        let mut result = json!({"off":self.off.result(k),"always":self.always.result(k),
        "fixes":self.fixes,"harms":self.harms,"possible_fixes":self.possible_fixes,"possible_harms":self.possible_harms});
        if k.binding() {
            result["decisions"] = json!({"missed_closed":self.missed_closed,"missed_rejected":self.missed_rejected,
             "avoided_closed":self.avoided_closed,"avoided_rejected":self.avoided_rejected});
        }
        result
    }
}

#[derive(Clone, Copy)]
struct Condition {
    k: Kind,
    external: bool,
    reword: bool,
    late: bool,
    order: binding::Order,
}
impl Condition {
    fn all(w: &World) -> Vec<Self> {
        let mut todo = vec![];
        for k in w.kinds() {
            let both_orders = k == Kind::Choose && w.role == names::Role::Mixed;
            for variant in 0..if both_orders { 8 } else { 4 } {
                let external = variant & 1 != 0;
                let reword = variant & 2 != 0;
                let late = variant & 4 != 0;
                if (external && !k.text() && !k.raster() && !k.symbolic() && !k.visual_pair())
                    || (reword && k != Kind::Choose)
                {
                    continue;
                }
                use binding::Order::*;
                let base = Self {
                    k,
                    external,
                    reword,
                    late,
                    order: Direct,
                };
                todo.push(base);
                if w.chain_stress && k.chain() && external {
                    for order in [Reversed, Interleaved, Shuffled] {
                        todo.push(Self { order, ..base });
                    }
                }
            }
        }
        // Dispatch the largest visual conditions first. This order cannot
        // affect any RNG, model state or score accumulation.
        todo.sort_by_key(|v| match v.k {
            Kind::WeatherBind | Kind::WeatherChain | Kind::CodeChain => 0,
            Kind::PairBind | Kind::Choose => 1,
            Kind::WeatherName | Kind::Bind => 2,
            _ => 3,
        });
        todo
    }
    fn score(self, model: &Decoder, d: &Data, audit: bool) -> Any<(String, Value)> {
        let Self {
            k,
            external,
            reword,
            late,
            order,
        } = self;
        let mut presentation = SplitMix64::new(0xdf9a45d6);
        let mut rng = d.eval_rng(k);
        let ids = d.pool(k, Some(external), &mut rng);
        let mut m = Metrics::default();
        let mut control =
            (audit && model.config().mixer.workspace().is_some()).then(Audit::default);
        // The serial control is defined on the original two blocks only.
        let mut serial = (audit && (k.binding() || k.chain()) && order == binding::Order::Direct)
            .then(Serial::default);
        let mut digest = Sha256::new();
        digest.update(b"joint-lab-eval-v1");
        digest.update([
            k as u8,
            u8::from(external),
            u8::from(reword),
            u8::from(late),
        ]);
        for chunk in ids.chunks(32) {
            let (mut b, y) = d.batch(k, chunk, Some(external), &mut rng)?;
            if reword || late {
                names::reword(&mut b, reword, late || d.world.role == names::Role::Late)?;
            }
            // Use the original table order for scoring hidden visual keys
            // only, never for model.forward or the input fingerprint.
            let original = (order != binding::Order::Direct).then(|| b.text.clone());
            order.apply(&mut b.text, &mut presentation);
            let canonical = original.as_deref().unwrap_or(&b.text);
            record_batch(&mut digest, &b, &y);
            let scores = forward(model, &b, k, &mut m, None)?;
            m.add(k, &scores, &y)?;
            if k.binding() {
                m.score_keys(canonical, &y, &scores)?;
            }
            if let Some(s) = serial.as_mut() {
                s.add(model, &b, k, &y)?;
            }
            if let Some(c) = control.as_mut() {
                c.add(model, &b, k, &y, (&scores, &m), canonical)?;
            }
        }
        let key = format!(
            "{}{}{}{}{}",
            k.name(),
            if external && k.raster() {
                "_wrong_prompt"
            } else if external {
                "_new"
            } else {
                ""
            },
            if reword { "_reword" } else { "" },
            if late { "_late" } else { "" },
            order.suffix()
        );
        let mut result = m.result(k);
        if k.raster() {
            result["images"] = json!(ids.len());
            let area = if k == Kind::Sky {
                crate::sky::AREA
            } else {
                crate::raster::AREA
            };
            result["bits_per_pixel"] = json!(m.bits / (area * ids.len()) as f64);
        }
        result["samples_sha256"] = json!(format!("{:x}", digest.finalize()));
        if let Some(s) = serial {
            result["serial"] = s.result(k);
        }
        if let Some(c) = control {
            result["routes"] = c.result(k);
        }
        Ok((key, result))
    }
}

pub(super) fn eval_threads() -> Any<usize> {
    let n = match std::env::var("CRA_JOINT_EVAL_THREADS") {
        Ok(s) => s.parse()?,
        Err(std::env::VarError::NotPresent) => 1,
        Err(e) => return Err(e.into()),
    };
    if !(1..=32).contains(&n) {
        return Err("CRA_JOINT_EVAL_THREADS must be in 1..=32".into());
    }
    Ok(n)
}
pub(super) fn evaluate(model: &Decoder, d: &Data, audit: bool) -> Any<Value> {
    let todo = Condition::all(&d.world);
    let threads = eval_threads()?.min(todo.len());
    let mut out = json!({});
    if threads <= 1 {
        for item in todo {
            let (key, result) = item.score(model, d, audit)?;
            out[key] = result;
        }
        return Ok(out);
    }
    let next = AtomicUsize::new(0);
    std::thread::scope(|scope| -> Any<()> {
        let mut workers = Vec::new();
        for _ in 0..threads {
            workers.push(scope.spawn(|| -> Result<_, String> {
                let mut rows = vec![];
                while let Some(item) = todo.get(next.fetch_add(1, Ordering::Relaxed)) {
                    rows.push(item.score(model, d, audit).map_err(|e| e.to_string())?);
                }
                Ok(rows)
            }));
        }
        for worker in workers {
            for (key, result) in worker.join().map_err(|_| "evaluation worker panicked")?? {
                out[key] = result;
            }
        }
        Ok(())
    })?;
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn paired_accuracy_counts_out_of_class_predictions() {
        let mut m = Metrics::default();
        let mut scores = vec![0.; 4 * 256];
        for (row, pred) in scores.chunks_exact_mut(256).zip(*b"123X") {
            row[pred as usize] = 2.;
        }
        m.add(Kind::Pair, &scores, b"1234").unwrap();
        let r = m.result(Kind::Pair);
        assert_eq!(r["both"], 1);
        assert_eq!(r["left"], 2);
        assert_eq!(r["right"], 1);
        assert_eq!(r["confusion"][4][10], 1);
        assert_eq!(r["macro_f1"], 0.3);
        assert!(m.add(Kind::Pair, &scores[..256], b"1").is_err());
        assert!(m.add(Kind::English, &[f64::NAN; 256], b"a").is_err());
        let mut m = Metrics::default();
        m.add(Kind::English, &[0.; 256], b"a").unwrap();
        assert!((m.bits - 8.).abs() < 1e-12);
    }
    #[test]
    fn scoring_keys_are_separate_from_generation() -> Any<()> {
        let mut m = Metrics::default();
        m.actions = vec![
            (false, None),
            (false, Some(b'1')),
            (true, Some(b'7')),
            (true, Some(b'6')),
            (true, Some(b'7')),
        ];
        let b = Batch {
            size: 5,
            positions: vec![20],
            patches: None,
            text: b"0a1b2c3d4e5f6g7h8i9j?".repeat(5),
        };
        let mut scores = vec![0.; 5 * 256];
        for (row, output) in scores.chunks_exact_mut(256).zip(*b"abqak") {
            row[output as usize] = 1.;
        }
        m.score_keys(&b.text, b"abhac", &scores)?;
        assert_eq!(
            [
                m.key.both_right,
                m.key.key_only,
                m.key.answer_only,
                m.key.neither
            ],
            [1, 1, 1, 1]
        );
        Ok(())
    }
}
