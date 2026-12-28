#![forbid(unsafe_code)]

#[path = "hv2-structural/generator.rs"]
mod generator;

use std::env;
use std::fs::{self, OpenOptions};
use std::io::Write;
use std::path::Path;

use serde_json::json;

const DEV_SEED: u64 = 2_026_120_401;
const RESEARCH_SEED: u64 = 2_026_120_402;

fn main() {
    if let Err(error) = run() {
        eprintln!("hv2-structural: {error}");
        std::process::exit(2);
    }
}

fn run() -> Result<(), String> {
    let args: Vec<String> = env::args().skip(1).collect();
    if args.len() == 1 && (args[0] == "--help" || args[0] == "-h") {
        print_help();
        return Ok(());
    }
    if args.len() < 2 || args.len() > 3 {
        return Err(
            "expected: hv2-structural <dev|research> [seed|default] <new-output.jsonl>".into(),
        );
    }

    let cli_split = args[0].as_str();
    let split = match cli_split {
        "dev" => "dev-ood",
        "research" => "research",
        _ => return Err("split must be `dev` or `research`".into()),
    };
    let (seed, output) = if args.len() == 2 {
        (default_seed(cli_split), args[1].as_str())
    } else {
        let seed = if args[1] == "default" {
            default_seed(cli_split)
        } else {
            args[1]
                .parse::<u64>()
                .map_err(|_| "seed must be an unsigned 64-bit integer or `default`".to_string())?
        };
        (seed, args[2].as_str())
    };

    let output_path = Path::new(output);
    if output_path.exists() {
        return Err(format!(
            "refusing to overwrite existing output: {}",
            output_path.display()
        ));
    }

    let rows = generator::generate(split, seed);
    let mut contents = Vec::with_capacity(rows.len() * 512);
    for row in &rows {
        serde_json::to_writer(&mut contents, row).map_err(|error| error.to_string())?;
        contents.push(b'\n');
    }

    let mut file = OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(output_path)
        .map_err(|error| format!("cannot create {}: {error}", output_path.display()))?;
    if let Err(error) = file.write_all(&contents).and_then(|()| file.sync_all()) {
        drop(file);
        let _ = fs::remove_file(output_path);
        return Err(format!(
            "failed writing output; partial file removed: {error}"
        ));
    }

    let binding_rows = rows.iter().filter(|row| row["group"] == "binding").count();
    let binding_clusters = generator::cluster_count(&rows, "binding");
    let width_rows = rows.iter().filter(|row| row["group"] == "width").count();
    let width_clusters = generator::cluster_count(&rows, "width");
    let true_wide_rows = rows
        .iter()
        .filter(|row| {
            row["group"] == "width"
                && row["structure"]["topology"]["max_fan_in"]
                    .as_u64()
                    .unwrap_or(0)
                    >= 3
        })
        .count();

    println!(
        "{}",
        json!({
            "status": "generated",
            "split": split,
            "seed": seed,
            "output": output_path,
            "rows": rows.len(),
            "macro_axes": {
                "binding": {"rows": binding_rows, "clusters": binding_clusters},
                "width": {
                    "rows": width_rows,
                    "clusters": width_clusters,
                    "active_fan_in_ge_3_rows": true_wide_rows
                }
            }
        })
    );
    Ok(())
}

fn default_seed(split: &str) -> u64 {
    if split == "dev" {
        DEV_SEED
    } else {
        RESEARCH_SEED
    }
}

fn print_help() {
    println!("Usage: hv2-structural <dev|research> [seed|default] <new-output.jsonl>");
    println!("       hv2-structural <dev|research> <new-output.jsonl>");
    println!("The output must not already exist. The selected split is generated independently.");
}
