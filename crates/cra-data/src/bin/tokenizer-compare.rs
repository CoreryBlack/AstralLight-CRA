#![forbid(unsafe_code)]

#[cfg(feature = "tokenizer-smoke")]
#[path = "tokenizer-compare/mod.rs"]
mod tokenizer_compare;

#[cfg(feature = "tokenizer-smoke")]
fn main() {
    let code = match tokenizer_compare::run() {
        Ok(outcome) if outcome.comparison_eligible => {
            println!(
                "Tokenizer comparative evidence complete; final_freeze=none selection_pending=true report={}",
                outcome.report_path.display()
            );
            0
        }
        Ok(outcome) => {
            eprintln!(
                "No fair tokenizer comparison; report={} reason={}",
                outcome.report_path.display(),
                outcome.no_winner_reason.as_deref().unwrap_or("unknown")
            );
            3
        }
        Err(error) => {
            eprintln!("tokenizer-compare: {error}");
            1
        }
    };
    if code != 0 {
        std::process::exit(code);
    }
}

#[cfg(not(feature = "tokenizer-smoke"))]
fn main() {
    eprintln!("tokenizer-compare requires the cra-data `tokenizer-smoke` feature");
    std::process::exit(2);
}
