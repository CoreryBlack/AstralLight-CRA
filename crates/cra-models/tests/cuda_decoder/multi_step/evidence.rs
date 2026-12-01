//! Numerical summaries and create-new run artifacts.

use super::super::{PairLists, diagnostics::SlotNorm};
use super::runtime::{Contract, Layout, MAX_CHECKPOINT, MAX_GRAD_NORM, l2};
use super::{Runner, StepTrace, batch_key};
use serde::Serialize;
use std::collections::{BTreeMap, BTreeSet};
use std::env;
use std::fmt;
use std::fs::{self, File, OpenOptions};
use std::io::{BufWriter, Read, Write};
use std::path::PathBuf;
use std::time::{SystemTime, UNIX_EPOCH};

struct RunDir {
    path: PathBuf,
    ephemeral: bool,
}

impl RunDir {
    fn create() -> Self {
        if let Some(path) = env::var_os("CRA_DECODER_TRAIN_OUT") {
            assert!(!path.is_empty(), "CRA_DECODER_TRAIN_OUT is empty");
            let path = std::path::absolute(path).unwrap();
            match fs::create_dir(&path) {
                Ok(()) => (),
                Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => (),
                Err(e) => panic!("create output directory {path:?}: {e}"),
            }
            assert!(
                fs::read_dir(&path).unwrap().next().is_none(),
                "output directory must be empty: {path:?}"
            );
            return Self {
                path,
                ephemeral: false,
            };
        }
        let stamp = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let path =
            env::temp_dir().join(format!("cra-decoder-train-{}-{stamp}", std::process::id()));
        fs::create_dir(&path).unwrap();
        Self {
            path,
            ephemeral: true,
        }
    }

    fn new_file(&self, name: &str) -> File {
        OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(self.path.join(name))
            .unwrap_or_else(|e| {
                panic!(
                    "create new evidence file {}: {e}",
                    self.path.join(name).display()
                )
            })
    }

    fn checkpoint_file(&self, name: &str, bytes: &[u8]) {
        let mut file = self.new_file(name);
        file.write_all(bytes).unwrap();
        file.sync_all().unwrap();
    }
}

impl Drop for RunDir {
    fn drop(&mut self) {
        if self.ephemeral {
            if let Err(e) = fs::remove_dir_all(&self.path) {
                eprintln!(
                    "failed to remove temporary decoder artifacts {:?}: {e}",
                    self.path
                );
            }
        }
    }
}

fn parameter_error(reference: &[f32], observed: &[f32]) -> (f64, f64) {
    let mut max = 0.0_f64;
    let delta = l2(reference.iter().zip(observed).map(|(&a, &b)| {
        let d = f64::from(a) - f64::from(b);
        max = max.max(d.abs());
        d
    }));
    let norm = l2(reference.iter().map(|&x| f64::from(x)));
    assert!(
        norm > 0.0,
        "expected a nonzero parameter/moment reference vector"
    );
    (delta / norm, max)
}

fn pair_overlap(p1: &PairLists, p2: &PairLists) -> (usize, usize, Option<f64>) {
    let (mut total, mut exact, mut shared, mut union) = (0, 0, 0, 0);
    for (a, b) in p1.iter().zip(p2) {
        assert_eq!(a.len(), b.len());
        for (a, b) in a.iter().zip(b) {
            total += 1;
            exact += usize::from(a == b);
            let a: BTreeSet<_> = a.iter().collect();
            let b: BTreeSet<_> = b.iter().collect();
            shared += a.intersection(&b).count();
            union += a.union(&b).count();
        }
    }
    (
        total,
        exact,
        (total != 0).then(|| {
            if union == 0 {
                1.0
            } else {
                shared as f64 / union as f64
            }
        }),
    )
}

pub(super) const STATE_NORMS_FILE: &str = "state_norms.jsonl";

pub(super) struct Evidence {
    dir: RunDir,
    log: File,
    steps: BufWriter<File>,
    modules: BufWriter<File>,
    state_norms: BufWriter<File>,
}

impl Evidence {
    pub(super) fn create() -> Self {
        let dir = RunDir::create();
        eprintln!(
            "decoder micro AdamW evidence: {} (temporary: {})",
            dir.path.display(),
            dir.ephemeral
        );
        let log = dir.new_file("train.log");
        let mut steps = BufWriter::new(dir.new_file("steps.csv"));
        let mut modules = BufWriter::new(dir.new_file("modules.csv"));
        let state_norms = BufWriter::new(dir.new_file(STATE_NORMS_FILE));
        writeln!(steps, "arm,step,vocab_shift,lr,p1_loss,p2_loss,param_rel_l2,grad_cosine,p1_grad_norm,p2_grad_norm,p2_p1_grad_norm_ratio,p1_clip,p2_clip,p1_update_l2,p2_update_l2,m_rel_l2,m_max_abs,v_rel_l2,v_max_abs,pair_lists,pair_lists_exact,pair_set_jaccard").unwrap();
        writeln!(
            modules,
            "arm,step,backend,module,scalars,grad_l2,grad_max_abs,zeros,nonfinite,exploding"
        )
        .unwrap();
        Self {
            dir,
            log,
            steps,
            modules,
            state_norms,
        }
    }

    pub(super) fn log(&mut self, event: fmt::Arguments<'_>) {
        writeln!(self.log, "{event}").unwrap();
    }

    pub(super) fn write_checkpoint(&self, name: &str, bytes: &[u8]) {
        self.dir.checkpoint_file(name, bytes);
    }

    pub(super) fn read_checkpoint(&self, name: &str) -> Vec<u8> {
        let mut bytes = Vec::new();
        File::open(self.dir.path.join(name))
            .unwrap()
            .take((MAX_CHECKPOINT + 1) as u64)
            .read_to_end(&mut bytes)
            .unwrap();
        assert!(
            bytes.len() <= MAX_CHECKPOINT,
            "oversized checkpoint: {name}"
        );
        bytes
    }

    pub(super) fn record_state_norms(
        &mut self,
        backend: &str,
        phase: &str,
        step: u32,
        state_norms: &[SlotNorm],
    ) {
        #[derive(Serialize)]
        struct StateNormRow<'a> {
            arm: &'static str,
            backend: &'a str,
            phase: &'a str,
            step: u32,
            state_norms: &'a [SlotNorm],
        }
        serde_json::to_writer(
            &mut self.state_norms,
            &StateNormRow {
                arm: "C0",
                backend,
                phase,
                step,
                state_norms,
            },
        )
        .unwrap();
        writeln!(self.state_norms).unwrap();
    }

    pub(super) fn record(
        &mut self,
        arm: &str,
        layout: &Layout,
        runners: &[Runner; 2],
        pair: &[StepTrace; 2],
    ) {
        let [p1, p2] = pair;
        assert_eq!(
            batch_key(&p1.batch),
            batch_key(&p2.batch),
            "{arm}: paired training batch"
        );
        assert_eq!(
            p1.state.last_lr().to_bits(),
            p2.state.last_lr().to_bits(),
            "{arm}: paired LR"
        );
        let grad_dot: f64 = p1
            .evaluation
            .output
            .gradients
            .iter()
            .zip(&p2.evaluation.output.gradients)
            .map(|(&a, &b)| f64::from(a as f32) * f64::from(b as f32))
            .sum();
        let grad_cos = grad_dot / (p1.update.norm * p2.update.norm);
        assert!(
            grad_cos.is_finite() && grad_cos.abs() <= 1.0 + 1e-12,
            "{arm}: invalid gradient cosine"
        );
        let ratio = p2.update.norm / p1.update.norm;
        let (param_error, _) = parameter_error(p1.state.weights(), p2.state.weights());
        let (m1, v1) = p1.state.moments();
        let (m2, v2) = p2.state.moments();
        let (m_rel, m_max) = parameter_error(m1, m2);
        let (v_rel, v_max) = parameter_error(v1, v2);
        let (lists, exact, overlap) =
            pair_overlap(&p1.evaluation.output.pairs, &p2.evaluation.output.pairs);
        let overlap = overlap.map_or_else(String::new, |x| format!("{x:.17e}"));
        let step = p1.state.step();
        writeln!(self.steps, "{arm},{step},{},{:.9e},{:.17e},{:.17e},{param_error:.17e},{grad_cos:.17e},{:.17e},{:.17e},{ratio:.17e},{:.9e},{:.9e},{:.17e},{:.17e},{m_rel:.17e},{m_max:.17e},{v_rel:.17e},{v_max:.17e},{lists},{exact},{overlap}",
            p1.shift, p1.state.last_lr(), p1.evaluation.output.mean_loss, p2.evaluation.output.mean_loss,
            p1.update.norm, p2.update.norm, p1.update.clip, p2.update.clip, p1.update.update_l2, p2.update.update_l2).unwrap();
        for (runner, trace) in runners.iter().zip(pair) {
            for (module, ranges) in layout.module_ranges() {
                let (mut count, mut squared, mut max, mut zero, mut nonfinite, mut exploding) =
                    (0, 0.0, 0.0_f64, 0, 0, 0);
                for &g in ranges
                    .iter()
                    .flat_map(|range| &trace.evaluation.output.gradients[range.clone()])
                {
                    let g = f64::from(g as f32);
                    count += 1;
                    if g.is_finite() {
                        squared += g * g;
                        max = max.max(g.abs());
                        zero += usize::from(g == 0.0);
                        exploding += usize::from(g.abs() >= MAX_GRAD_NORM);
                    } else {
                        nonfinite += 1;
                    }
                }
                let tag = &runner.backend.tag;
                writeln!(self.modules, "{arm},{step},{tag},{module},{count},{:.17e},{max:.17e},{zero},{nonfinite},{exploding}", squared.sqrt()).unwrap();
            }
        }
    }

    pub(super) fn finish(mut self, report: &serde_json::Value) {
        for writer in [&mut self.steps, &mut self.modules, &mut self.state_norms] {
            writer.flush().unwrap();
            writer.get_ref().sync_all().unwrap();
        }
        self.log.sync_all().unwrap();
        let mut report_file = self.dir.new_file("report.json");
        serde_json::to_writer_pretty(&mut report_file, report).unwrap();
        writeln!(report_file).unwrap();
        report_file.sync_all().unwrap();
    }
}

#[derive(Serialize)]
pub(super) struct Anchor {
    pub(super) step: u32,
    pub(super) p1_loss: f64,
    pub(super) p2_loss: f64,
}

#[derive(Serialize)]
pub(super) struct ArmReport {
    pub(super) contracts: [Contract; 2],
    pub(super) anchors: Vec<Anchor>,
    pub(super) remap_counts: BTreeMap<usize, usize>,
    pub(super) clipped_steps: [usize; 2],
    pub(super) checkpoint_files: [String; 2],
    pub(super) checkpoint_sha256: [String; 2],
    pub(super) final_sha256: [String; 2],
}
