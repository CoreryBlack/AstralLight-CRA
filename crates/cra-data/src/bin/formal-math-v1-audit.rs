#![forbid(unsafe_code)]

#[path = "formal-math-v1-audit/audit.rs"]
mod audit;

fn main() -> Result<(), Box<dyn std::error::Error + Send + Sync>> {
    let args = std::env::args_os().skip(1).collect::<Vec<_>>();
    let [cra_root, output_dir] = args.as_slice() else {
        return Err("usage: formal-math-v1-audit <CRA-root> <new-audit-output-directory>".into());
    };
    audit::run(
        std::path::Path::new(cra_root),
        std::path::Path::new(output_dir),
    )
}
