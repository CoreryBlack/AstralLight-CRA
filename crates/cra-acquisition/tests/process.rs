//! Run each phase in a fresh process with no working-directory access to the
//! lesson or generated sources. File transfer is the only shared model state.
use anyhow::{Context, Result};
use serde_json::Value;
use std::{
    fs,
    path::PathBuf,
    process::{self, Command},
    sync::atomic::{AtomicUsize, Ordering},
};

struct Sandbox(PathBuf);
impl Sandbox {
    fn new() -> Result<Self> {
        // Parallel tests can receive the same wall clock timestamp.
        static NEXT: AtomicUsize = AtomicUsize::new(0);
        let dir = std::env::temp_dir().join(format!(
            "cra-rulebook-{}-{}-{}",
            process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)?
                .as_nanos()
        ));
        fs::create_dir(&dir)?;
        Ok(Self(dir))
    }
    fn invoke(&self, args: &[&str]) -> Result<process::Output> {
        Ok(Command::new(env!("CARGO_BIN_EXE_cra-acquisition"))
            .args(args)
            .env_clear()
            .current_dir(&self.0)
            .output()?)
    }
    fn run(&self, args: &[&str]) -> Result<Value> {
        let out = self.invoke(args)?;
        anyhow::ensure!(
            out.status.success(),
            "{:?} {}",
            args,
            String::from_utf8_lossy(&out.stderr)
        );
        serde_json::from_slice(&out.stdout).context("bad child output")
    }
}
impl Drop for Sandbox {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

#[test]
fn cold_restart_revision_and_two_namespaces() -> Result<()> {
    let s = Sandbox::new()?;
    let a = s.run(&["inspect", "0", "17", "16", "active", "a.json"])?;
    assert_eq!(a["optimizer_steps"], 0);
    assert_eq!(a["journal"]["contact_count"], 10);
    assert_eq!(fs::read_dir(&s.0)?.count(), 1);
    assert!(
        !s.invoke(&["inspect", "0", "77", "16", "active", "a.json"])?
            .status
            .success()
    );
    let cold = s.run(&["infer", "a.json", "0", "39", "4312", "27,54,45,29"])?;
    assert_eq!(cold["review"]["first_bad_line"], 4);
    assert_eq!(cold["review"]["trace"], serde_json::json!([27, 54, 45, 30]));
    assert_eq!(cold["factored"], 30);
    assert!(s.run(&["infer", "a.json", "1", "39", "4312"])?["factored"].is_null());
    let ab = s.run(&["inspect", "1", "29", "16", "active", "ab.json", "a.json"])?;
    assert_eq!(ab["optimizer_steps"], 0);
    fs::remove_file(s.0.join("a.json"))?;
    assert_eq!(fs::read_dir(&s.0)?.count(), 1);
    for (world, want) in [("0", 30), ("1", 35)] {
        let result = s.run(&["infer", "ab.json", world, "39", "4312"])?;
        assert_eq!(result["factored"], want);
        assert_eq!(result["rules"], want);
        assert_eq!(result["archive"], ab["memory_sha256"]);
    }
    let revision = s.run(&[
        "inspect", "0", "17", "16", "active", "new.json", "ab.json", "revised",
    ])?;
    assert_eq!(
        revision["journal"]["events"]["decisions"][2]["revoked"],
        serde_json::json!([2, 3, 4])
    );
    let denied = s.run(&[
        "inspect",
        "0",
        "17",
        "16",
        "active",
        "partial.json",
        "-",
        "exception",
    ])?;
    assert_eq!(
        a["journal"]["transcript_sha256"],
        denied["journal"]["transcript_sha256"]
    );
    assert_eq!(denied["journal"]["resolved"], 4);
    assert!(s.run(&["infer", "partial.json", "0", "39", "4312"])?["factored"].is_null());
    assert!(
        !s.invoke(&["infer", "ab.json", "0", "39", "4217"])?
            .status
            .success()
    );
    assert!(!s.invoke(&["train"])?.status.success());
    Ok(())
}

#[test]
fn latent_concept_survives_a_fresh_process_and_a_new_world() -> Result<()> {
    let s = Sandbox::new()?;
    let initial = s.run(&["discover", "isolated", "29", "48", "active", "first.json"])?;
    assert_eq!(initial["optimizer_steps"], 0);
    assert_eq!(initial["journal"]["decisions"][0]["latent_outputs"], 1);
    assert!(
        !s.invoke(&["discover", "isolated", "29", "48", "active", "first.json"])?
            .status
            .success()
    );
    let next = s.run(&[
        "discover",
        "transfer",
        "29",
        "36",
        "active",
        "second.json",
        "first.json",
    ])?;
    fs::remove_file(s.0.join("first.json"))?;
    assert_eq!(fs::read_dir(&s.0)?.count(), 1);
    for (chapter, path, answer) in [("0", "207,207,207", 11), ("1", "207,12,138", 21)] {
        let r = s.run(&["recall", "second.json", chapter, "39", path])?;
        assert_eq!(r["memory_sha256"], next["memory_sha256"]);
        assert_eq!(r["symbolic"], answer);
        assert_eq!(r["factored"], answer);
    }
    assert!(s.run(&["recall", "second.json", "0", "39", "12"])?["factored"].is_null());
    Ok(())
}

#[test]
fn strategy_guard_persists_across_processes_and_reverts() -> Result<()> {
    let s = Sandbox::new()?;
    let published =
        include_bytes!("../../../experiments/verification/cra-math-strategy-v3/methods.json");
    fs::write(s.0.join("live"), published)?;
    let audit = s.run(&["strategy-audit", "live"])?;
    assert_eq!(audit["reproduced"], true);
    let current = s.run(&["strategy-apply", "live", "mixed", "60", "72", "learned"])?;
    assert_eq!(current["method_sha256"], audit["method_sha256"]);
    assert_eq!(current["priority_enabled"], false);
    let reverted = s.run(&["strategy-rollback", "live", "prior"])?;
    let old = s.run(&["strategy-apply", "prior", "mixed", "60", "72", "earlier"])?;
    assert_eq!(old["method_sha256"], reverted["method_sha256"]);
    assert_eq!(old["priority_enabled"], true);
    assert_ne!(current["result"]["transcript"], old["result"]["transcript"]);
    assert!(
        !s.invoke(&["strategy-rollback", "live", "prior"])?
            .status
            .success()
    );
    assert_eq!(fs::read(s.0.join("live"))?, published);
    Ok(())
}

#[test]
fn frozen_operations_replay_after_restart_and_revoke_resumes_parent() -> Result<()> {
    let s = Sandbox::new()?;
    fs::write(
        s.0.join("book"),
        include_bytes!("../../../experiments/verification/cra-math-strategy-v3/methods.json"),
    )?;
    let built = s.run(&["operation-cycle", "book", "operators", "joint"])?;
    assert_eq!(built["approved"], true);
    assert_eq!(built["optimizer_steps"], 0);
    let bytes = fs::read(s.0.join("operators"))?;
    assert_eq!(
        bytes,
        include_bytes!("../../../experiments/verification/cra-math-operations-v4/joint.json")
            .as_slice()
    );
    let checked = s.run(&["operation-audit", "book", "operators"])?;
    assert_eq!(checked["reproduced"], true);
    let live = s.run(&[
        "operation-apply",
        "book",
        "operators",
        "weave",
        "120",
        "28",
        "concepts",
    ])?;
    assert_eq!(live["result"]["verified"], serde_json::json!([17]));
    assert_eq!(live["operations"]["counts"]["completed"], 1);
    let read = s.run(&["recall", "concepts", "0", "0", "17"])?;
    assert!(read["symbolic"].is_number());
    assert_eq!(read["symbolic"], read["factored"]);
    assert!(
        !s.invoke(&["operation-revoke", "operators", "operators"])?
            .status
            .success()
    );
    assert_eq!(bytes, fs::read(s.0.join("operators"))?);
    let revoked = s.run(&["operation-revoke", "operators", "disabled"])?;
    assert!(revoked["active"].is_null());
    let off = s.run(&[
        "operation-apply",
        "book",
        "disabled",
        "mixed",
        "60",
        "68",
        "plain",
    ])?;
    let old = s.run(&["strategy-apply", "book", "mixed", "60", "68", "v3"])?;
    assert_eq!(off["journal"], old["journal"]);
    assert_eq!(fs::read(s.0.join("plain"))?, fs::read(s.0.join("v3"))?);
    assert_eq!(read, s.run(&["recall", "concepts", "0", "0", "17"])?);
    Ok(())
}

#[test]
fn representation_replays_and_old_and_new_readers_survive_a_cold_restart() -> Result<()> {
    let s = Sandbox::new()?;
    let initial = s.run(&["representation-cycle", "loom", "first"])?;
    assert_eq!(initial["active"], true);
    let changed = s.run(&["representation-cycle", "drift", "second", "first"])?;
    assert_eq!(changed["previous"], initial["digest"]);
    assert_eq!(changed["active"], true);
    assert_eq!(
        s.run(&["representation-audit", "second", "first"])?["reproduced"],
        true
    );
    assert!(
        !s.invoke(&["representation-revoke", "first", "first"])?
            .status
            .success()
    );
    let one = s.run(&["representation-apply", "first", "loom", "56", "8", "one"])?;
    assert_eq!(one["chapters"], 1);
    let both = s.run(&[
        "representation-apply",
        "second",
        "drift",
        "136",
        "8",
        "both",
        "one",
    ])?;
    assert_eq!(both["chapters"], 2);
    let off = s.run(&["representation-revoke", "second", "disabled"])?;
    assert_eq!(off["active"], false);
    let log = s.run(&[
        "representation-apply",
        "disabled",
        "drift",
        "137",
        "8",
        "copy",
        "both",
    ])?;
    assert_eq!(log["journal"]["status"], "NoRepresentation");
    assert_eq!(fs::read(s.0.join("both"))?, fs::read(s.0.join("copy"))?);
    for path in ["first", "second", "disabled", "one", "both"] {
        fs::remove_file(s.0.join(path))?;
    }
    for (chapter, y) in [("0", 39), ("1", 58)] {
        let read = s.run(&["representation-recall", "copy", chapter, "0"])?;
        assert_eq!(read["symbolic"], y);
        assert_eq!(read["factored"], y);
    }
    Ok(())
}

#[test]
fn control_cold_switch_revision_and_restore() -> Result<()> {
    let s = Sandbox::new()?;
    s.run(&["control-cycle", "m"])?;
    for (key, y) in [("C", "46"), ("B", "70"), ("A", "26")] {
        assert_eq!(
            s.run(&["control-solve", "m", key, "2*3+4*5"])?["execution"]["answer"],
            y
        );
    }
    assert_eq!(
        s.run(&["control-revise", "m", "A", "B", "n"])?["changed"],
        true
    );
    assert_eq!(
        s.run(&["control-solve", "n", "A", "2*3+4*5"])?["execution"]["answer"],
        "70"
    );
    s.run(&["control-rollback", "n", "A", "r"])?;
    assert_eq!(fs::read(s.0.join("m"))?, fs::read(s.0.join("r"))?);
    Ok(())
}

#[test]
fn paths_replay_without_examiner_or_key() -> Result<()> {
    let s = Sandbox::new()?;
    s.run(&["path-study", "F", "path"])?;
    assert_eq!(s.run(&["path-solve", "path", "8+5-3*2"])?["answer"], "7");
    assert!(!s.invoke(&["path-study", "A", "path"])?.status.success());
    let path = s.0.join("path");
    let mut data = fs::read(&path)?;
    data[20] ^= 1;
    fs::write(path, data)?;
    assert!(
        !s.invoke(&["path-solve", "path", "8+5-3*2"])?
            .status
            .success()
    );
    Ok(())
}

#[test]
fn inquiry_cold_methods_and_replay() -> Result<()> {
    let s = Sandbox::new()?;
    s.run(&["inquiry-study", "D", "prior"])?;
    s.run(&["inquiry-study", "E", "current", "prior"])?;
    fs::remove_file(s.0.join("prior"))?;
    let result = s.run(&["inquiry-predict", "current", "2+3-5*7"])?;
    assert_eq!(result["answer"], "-30");
    let path = s.0.join("current");
    let mut data = fs::read(&path)?;
    data[20] ^= 1;
    fs::write(path, data)?;
    assert!(
        !s.invoke(&["inquiry-predict", "current", "2+3-5*7"])?
            .status
            .success()
    );
    Ok(())
}

#[test]
fn revised_methods_replay_in_new_processes() -> Result<()> {
    let s = Sandbox::new()?;
    let dir = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../experiments/verification/cra-math-inquiry-v8"
    );
    let report = s.run(&["revision-cycle", dir, "methods"])?;
    assert_eq!(report["accepted"], true);
    assert_eq!(
        report["source"]["revised"]["feature"]["Compare"]["outer"],
        "Min"
    );
    assert_eq!(report["source"]["revised"]["threshold"], 3);
    assert_eq!(report["validation"]["reconstructed"]["false_keeps"], 0);
    assert_eq!(report["validation"]["reconstructed"]["false_rejections"], 0);
    assert_eq!(report["transfer"]["paired_revised"]["correct"], 30);
    assert_eq!(report["transfer"]["paired_control"]["trials"], 30);
    assert_eq!(report["transfer"]["paired_control"]["correct"], 23);
    let v = s.run(&["revision-apply", dir, "methods", "E", "2+3-5*7"])?;
    assert_eq!(v["prediction"]["answer"], "-30");
    let path = s.0.join("methods");
    let mut bytes = fs::read(&path)?;
    bytes[35] ^= 1;
    fs::write(path, bytes)?;
    assert!(
        !s.invoke(&["revision-apply", dir, "methods", "E", "2+3-5*7"])?
            .status
            .success()
    );
    Ok(())
}
