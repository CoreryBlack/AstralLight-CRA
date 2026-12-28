#![forbid(unsafe_code)]

#[path = "hv2-score/evaluate.rs"]
mod evaluate;
#[path = "hv2-score/math.rs"]
mod math;
#[path = "hv2-score/model.rs"]
mod model;

use std::process::ExitCode;

fn main() -> ExitCode {
    let mut args = std::env::args_os().skip(1);
    let references = args.next();
    let predictions = args.next();
    if references.is_none() || predictions.is_none() || args.next().is_some() {
        println!(
            "{}",
            serde_json::json!({
                "schema": "cra-hv2-score-v1",
                "status": "error",
                "error": "usage: hv2-score <references.jsonl> <predictions.jsonl>"
            })
        );
        return ExitCode::from(2);
    }

    let result = model::load(references.unwrap(), predictions.unwrap()).and_then(evaluate::score);
    match result {
        Ok(report) => {
            println!(
                "{}",
                serde_json::to_string_pretty(&report).unwrap_or_else(|error| {
                    format!(
                        "{{\"schema\":\"cra-hv2-score-v1\",\"status\":\"error\",\"error\":{}}}",
                        serde_json::to_string(&format!("cannot serialize report: {error}"))
                            .unwrap_or_else(|_| "\"serialization failure\"".to_owned())
                    )
                })
            );
            ExitCode::SUCCESS
        }
        Err(error) => {
            println!(
                "{}",
                serde_json::json!({
                    "schema": "cra-hv2-score-v1",
                    "status": "error",
                    "error": error
                })
            );
            ExitCode::from(2)
        }
    }
}

#[cfg(test)]
#[path = "hv2-score/tests.rs"]
mod tests;
