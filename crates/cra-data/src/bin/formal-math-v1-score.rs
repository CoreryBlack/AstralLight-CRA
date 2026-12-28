#![forbid(unsafe_code)]

#[path = "formal-math-v1-score/evaluator.rs"]
mod evaluator;
#[path = "formal-math-v1-score/json.rs"]
mod json;
#[path = "formal-math-v1-score/math.rs"]
mod math;
#[path = "formal-math-v1-score/packet.rs"]
mod packet;

use std::fs::File;
use std::io::{self, Read};
use std::path::PathBuf;
use std::process::ExitCode;

const SCHEMA: &str = include_str!("formal-math-v1-score/schema.json");
const RESULT_SCHEMA: &str = include_str!("formal-math-v1-score/result.schema.json");

fn main() -> ExitCode {
    let mut args = std::env::args().skip(1);
    let mut input_path: Option<PathBuf> = None;
    let mut schema = false;
    let mut result_schema = false;

    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--schema" if !schema && !result_schema && input_path.is_none() => schema = true,
            "--result-schema" if !schema && !result_schema && input_path.is_none() => {
                result_schema = true
            }
            "--input" if !schema && !result_schema && input_path.is_none() => {
                let Some(path) = args.next() else {
                    eprintln!("--input requires a path");
                    return ExitCode::from(2);
                };
                input_path = Some(PathBuf::from(path));
            }
            "--verify-public-integers"
                if !schema && !result_schema && input_path.is_none() && args.len() == 1 =>
            {
                let path = PathBuf::from(args.next().unwrap());
                return match packet::verify_public(&path) {
                    Ok(summary) => {
                        println!("{summary}");
                        ExitCode::SUCCESS
                    }
                    Err(error) => {
                        eprintln!("public reference verification failed: {error}");
                        ExitCode::from(2)
                    }
                };
            }
            "--help" | "-h" if args.len() == 0 => {
                println!(
                    "formal-math-v1-score [--schema | --result-schema | --input PATH | --verify-public-integers REFERENCES.jsonl]\nReads one JSON request from stdin when --input is omitted."
                );
                return ExitCode::SUCCESS;
            }
            _ => {
                eprintln!("invalid arguments; use --help");
                return ExitCode::from(2);
            }
        }
    }

    if schema {
        print!("{SCHEMA}");
        return ExitCode::SUCCESS;
    }
    if result_schema {
        print!("{RESULT_SCHEMA}");
        return ExitCode::SUCCESS;
    }

    let input = match read_bounded(input_path) {
        Ok(input) => input,
        Err(message) => {
            println!("{}", json::stringify(&evaluator::io_error_result(&message)));
            return ExitCode::from(2);
        }
    };

    let result = evaluator::evaluate_request(&input);
    let code = if result.exit_success {
        ExitCode::SUCCESS
    } else {
        ExitCode::from(2)
    };
    println!("{}", json::stringify(&result.value));
    code
}

fn read_bounded(path: Option<PathBuf>) -> Result<String, String> {
    let mut bytes = Vec::new();
    match path {
        Some(path) => File::open(&path)
            .map_err(|error| format!("cannot open input: {error}"))?
            .take((json::MAX_INPUT_BYTES + 1) as u64)
            .read_to_end(&mut bytes)
            .map_err(|error| format!("cannot read input: {error}"))?,
        None => io::stdin()
            .take((json::MAX_INPUT_BYTES + 1) as u64)
            .read_to_end(&mut bytes)
            .map_err(|error| format!("cannot read stdin: {error}"))?,
    };
    if bytes.len() > json::MAX_INPUT_BYTES {
        return Err(format!(
            "input exceeds {} byte limit",
            json::MAX_INPUT_BYTES
        ));
    }
    String::from_utf8(bytes).map_err(|_| "input is not valid UTF-8".to_owned())
}
