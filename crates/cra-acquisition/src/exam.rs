//! Evaluation has access to the answer key. The candidate, memory, model and
//! retrieval interfaces never receive it. Exam results are not used for updates.
use crate::{
    Archive, Executor, World,
    baselines::{Arm, Counts, Memory},
    neural::CraBaseline,
};
use anyhow::Result;
use serde::Serialize;
use sha2::{Digest, Sha256};
use std::collections::BTreeMap;

/// All inputs with third coordinate 3 are held out of the book and probes.
/// Include reversed paths, nested macros and no repeated public test pair.
fn items() -> impl Iterator<Item = (u8, &'static [u8])> {
    const PATHS: [&[u8]; 20] = [
        &[0],
        &[1],
        &[2],
        &[3],
        &[4],
        &[0, 1],
        &[1, 0],
        &[2, 3],
        &[3, 2],
        &[4, 0],
        &[0, 1, 2, 0],
        &[1, 2, 0, 1],
        &[3, 0, 2, 4],
        &[4, 2, 0, 3],
        &[1, 4, 3, 2],
        &[0, 1, 2, 1, 0, 2, 0, 1],
        &[1, 0, 2, 0, 1, 2, 1, 0],
        &[2, 3, 4, 0, 3, 1, 4, 2],
        &[4, 3, 4, 3, 2, 1, 0, 2],
        &[1, 2, 3, 4, 0, 2, 4, 1],
    ];
    (3..64).step_by(4).flat_map(|x| PATHS.map(|word| (x, word)))
}

#[derive(Serialize, Default, Debug, PartialEq, Eq)]
pub struct Outcome {
    pub cases: usize,
    pub attempted: usize,
    pub correct: usize,
    pub exact_prefixes: usize,
    pub factored_attempted: usize,
    pub factored_correct: usize,
    pub factored_exact_prefixes: usize,
    pub clean_accepted: usize,
    pub wrong_last_detected: usize,
    pub wrong_last_repaired: usize,
}
#[derive(Serialize, Debug, PartialEq, Eq)]
pub struct Report {
    pub world: u8,
    pub panel_sha256: String,
    pub memory_sha256: String,
    pub groups: BTreeMap<String, Outcome>,
    pub factored_requests: usize,
    pub factored_forward_calls: usize,
    pub factored_hops: usize,
    pub factored_rows: Vec<Option<u8>>,
    hits: Vec<bool>,
}

impl Report {
    pub(crate) fn contrast(&self, other: &Self, a: &World, b: &World) -> Result<Conflict> {
        anyhow::ensure!(
            self.world == a.id() && other.world == b.id() && a.id() != b.id(),
            "wrong namespace comparison"
        );
        let mut c = Conflict::default();
        for (i, (x, path)) in items().enumerate() {
            let left = a.answer(x, path);
            let right = b.answer(x, path);
            if left != right {
                c.different_answers += 1;
                c.a_as_b += usize::from(self.factored_rows[i] == Some(right));
                c.b_as_a += usize::from(other.factored_rows[i] == Some(left));
                c.both_right += usize::from(
                    self.factored_rows[i] == Some(left) && other.factored_rows[i] == Some(right),
                );
            }
        }
        Ok(c)
    }
    pub fn compare(&self, other: &Self) -> Result<Change> {
        anyhow::ensure!(
            self.world == other.world && self.panel_sha256 == other.panel_sha256,
            "different exams"
        );
        let mut result = Change::default();
        let mut original = self.factored_rows.iter();
        let mut later = other.factored_rows.iter();
        for _ in items() {
            let (Some(a), Some(b)) = (original.next(), later.next()) else {
                anyhow::bail!("different panels")
            };
            result.cases += 1;
            result.prediction_changed += usize::from(a != b);
        }
        for (&a, &b) in self.hits.iter().zip(&other.hits) {
            result.forgotten += usize::from(a && !b);
            result.recovered += usize::from(!a && b);
        }
        anyhow::ensure!(
            original.next().is_none() && later.next().is_none(),
            "unexpected row"
        );
        result.net_correct = other.groups["all"].factored_correct as i64
            - self.groups["all"].factored_correct as i64;
        Ok(result)
    }
}
#[derive(Serialize, Default)]
pub(crate) struct Conflict {
    different_answers: usize,
    a_as_b: usize,
    b_as_a: usize,
    both_right: usize,
}
#[derive(Default, Debug, Serialize)]
pub struct Change {
    pub cases: usize,
    pub prediction_changed: usize,
    pub net_correct: i64,
    pub forgotten: usize,
    pub recovered: usize,
}

impl World {
    /// An ablation using the same ordered examples and public hypothesis class.
    /// No proof bit, persistence, additional queries or neural model.
    pub fn unverified_control(
        &self,
        rows: &[crate::baselines::Exposure],
    ) -> Result<serde_json::Value> {
        self.replay_context(rows, &[])
    }
    pub(crate) fn replay_context(
        &self,
        rows: &[crate::baselines::Exposure],
        library: &[[u8; 2]],
    ) -> Result<serde_json::Value> {
        Memory::default().ingest(rows)?;
        anyhow::ensure!(rows[0].world == self.id(), "wrong control transcript");
        let mut evaluations = 0;
        let predict = crate::inquiry::without_proof(rows, &mut evaluations, library);
        let (mut cases, mut attempted, mut correct) = (0, 0, 0);
        for (x, path) in items() {
            cases += 1;
            if let Some(output) = predict(x, path) {
                attempted += 1;
                correct += i32::from(output == self.answer(x, path));
            }
        }
        Ok(
            serde_json::json!({"cases":cases,"attempted":attempted,"correct":correct,
            "wrong":attempted-correct,"rule_evaluations":evaluations,"proof_calls":0,
            "transcript_sha256":crate::protocol::transcript_id(rows)?}),
        )
    }

    pub fn score(&self, archive: &Archive, reader: &Executor) -> Result<Report> {
        let world = self.id();
        let mut key = Sha256::new();
        let mut stats = Report {
            world,
            panel_sha256: String::new(),
            hits: vec![],
            memory_sha256: archive.fingerprint()?,
            groups: BTreeMap::new(),
            factored_requests: 0,
            factored_forward_calls: 0,
            factored_hops: 0,
            factored_rows: vec![],
        };
        for (input, path) in items() {
            let mut gold = Vec::new();
            let mut direct = vec![];
            let mut read = vec![];
            for n in 1..=path.len() {
                let prefix = &path[..n];
                gold.push(self.answer(input, prefix));
                direct.push(archive.reason(world, input, prefix)?);
                read.push(reader.infer(archive, world, input, prefix)?);
                stats.factored_requests += 1;
                if let Some(steps) = archive.resolve(world, input, prefix)? {
                    stats.factored_forward_calls += 1;
                    stats.factored_hops += steps.len() * 3;
                }
            }
            let final_index = path.len() - 1;
            key.update([input, path.len() as u8]);
            key.update(path);
            key.update(&gold);
            stats
                .hits
                .push(read[final_index] == Some(gold[final_index]));
            let exact =
                |guesses: &[Option<u8>]| guesses.iter().copied().eq(gold.iter().copied().map(Some));
            let clean = archive.review(world, input, path, &gold)?;
            let mut changed = gold.clone();
            changed[final_index] = (changed[final_index] + 1) % 64;
            let check = archive.review(world, input, path, &changed)?;
            let detected = check
                .as_ref()
                .is_some_and(|r| r.first_bad_line == Some(path.len()));
            // Distinguish syntactically new contexts from functions that
            // actually differ from every one-symbol public operation.
            let novel =
                (0..5).all(|op| (0..64).any(|x| self.answer(x, path) != self.answer(x, &[op])));
            let semantic = if novel {
                "new_function"
            } else {
                "one_step_equivalent"
            };
            stats.factored_rows.push(read[final_index]);
            for key in [
                "all".into(),
                format!("depth_{}", path.len()),
                semantic.into(),
            ] {
                let c = stats.groups.entry(key).or_default();
                c.cases += 1;
                c.attempted += usize::from(direct[final_index].is_some());
                c.correct += usize::from(direct[final_index] == Some(gold[final_index]));
                c.exact_prefixes += usize::from(exact(&direct));
                c.factored_attempted += usize::from(read[final_index].is_some());
                c.factored_correct += usize::from(read[final_index] == Some(gold[final_index]));
                c.factored_exact_prefixes += usize::from(exact(&read));
                c.clean_accepted +=
                    usize::from(clean.as_ref().is_some_and(|r| r.first_bad_line.is_none()));
                c.wrong_last_detected += usize::from(detected);
                c.wrong_last_repaired +=
                    usize::from(detected && check.as_ref().is_some_and(|r| r.trace == gold));
            }
        }
        stats.panel_sha256 = format!("{:x}", key.finalize());
        Ok(stats)
    }

    /// Same ordered questions, one full-vocabulary prediction per item.
    pub fn score_neural(
        &self,
        model: &CraBaseline,
        memory: &Memory,
        arm: Arm,
    ) -> Result<BTreeMap<String, Counts>> {
        let mut groups = BTreeMap::<String, Counts>::new();
        for (input, path) in items() {
            let p = memory.predict(model, arm, self.id(), input, path)?;
            let y = self.answer(input, path);
            for key in ["all".into(), format!("depth_{}", path.len())] {
                groups.entry(key).or_default().record(&p, y)?;
            }
        }
        Ok(groups)
    }
}
