//! Export a training checkpoint to a compact, non-resumable inference bundle.
use std::env;
use std::process::ExitCode;

fn run() -> Result<(), String> {
    const USAGE: &str = "usage: export-inference TRAINING_CHECKPOINT NEW_INFERENCE_BUNDLE";
    let mut args = env::args().skip(1);
    let source = args.next().ok_or(USAGE)?;
    if source == "--help" || source == "-h" {
        println!("{USAGE}");
        return Ok(());
    }
    let destination = args.next().ok_or(USAGE)?;
    if args.next().is_some() {
        return Err(USAGE.into());
    }
    let (model, tokenizer) =
        cra_general::run_checkpoint::load_inference_model_with_tokenizer(source)
            .map_err(|error| error.to_string())?;
    cra_general::inference_checkpoint::save_new(destination, &model, &tokenizer)
        .map_err(|error| error.to_string())
}

fn main() -> ExitCode {
    match run() {
        Ok(()) => ExitCode::SUCCESS,
        Err(error) => {
            eprintln!("error: {error}");
            ExitCode::FAILURE
        }
    }
}
