use std::path::Path;

#[path = "bundle.rs"]
mod bundle;
#[path = "evidence.rs"]
mod evidence;
#[path = "report.rs"]
mod report;
#[path = "shortcut.rs"]
mod shortcut;
#[path = "verify.rs"]
mod verify;

type AuditResult<T> = Result<T, Box<dyn std::error::Error + Send + Sync>>;

pub fn run(cra_root: &Path, output_dir: &Path) -> AuditResult<()> {
    let evidence = evidence::load(cra_root)?;
    let main = bundle::scan(cra_root, &evidence.base)?;
    let reserve = bundle::scan(cra_root, &evidence.reserve)?;
    evidence::validate_scans(&evidence, &main, &reserve)?;

    let command = format!(
        "cargo run --offline --locked -p cra-data --bin formal-math-v1-audit -- {} {}",
        cra_root.display(),
        output_dir.display()
    );
    let report = report::build(&evidence, &main, &reserve, &command)?;
    report::write(output_dir, &report, &main, &reserve)?;

    println!(
        "Phase 0 audit complete: {} main shortcut rows quarantined; {} reserve-only rare-signature candidates independently checked; admitted=0; publication=none",
        main.shortcut_records.len(),
        reserve.rare_candidates.len()
    );
    Ok(())
}
