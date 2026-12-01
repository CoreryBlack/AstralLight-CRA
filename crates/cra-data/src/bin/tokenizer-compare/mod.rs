mod fit;
mod input;
mod metrics;

use std::error::Error;
use std::ffi::OsString;
use std::fs::{self, File, OpenOptions};
use std::io::{self, Read, Write};
use std::path::{Path, PathBuf};

use fit::{CONTEXT_TOKENS, SPECIAL_TOKENS, TARGET_SIZES, fit, lossless_probes};
use input::PreparedInput;
use metrics::{SplitMetrics, summarize};
use serde::Serialize;
use sha2::{Digest, Sha256};
use tokenizers::Tokenizer;

const MODEL_WIDTH: usize = 512;
const REFERENCE_VOCAB_SIZE: usize = 8192;
const MAX_INPUT_BYTES: u64 = 64 * 1024 * 1024;
type Result<T> = std::result::Result<T, Box<dyn Error + Send + Sync>>;

struct Args {
    project_root: PathBuf,
    output: PathBuf,
}

struct GateReceipt {
    input_path: PathBuf,
    input_sha256: String,
    split_index_sha256: String,
    fit_rows: usize,
    validation_rows: usize,
}

pub(super) struct Outcome {
    pub comparison_eligible: bool,
    pub no_winner_reason: Option<String>,
    pub report_path: PathBuf,
}

#[derive(Serialize)]
struct EmbeddingCost {
    width: usize,
    tied_input_output_weights: bool,
    parameters: usize,
    parameter_delta_vs_8192_vocab: isize,
    fp32_weight_bytes: usize,
    bf16_weight_bytes: usize,
}

#[derive(Serialize)]
struct CandidateReport {
    model: String,
    sha256: String,
    requested_vocab_size: usize,
    effective_vocab_size: usize,
    size_reached: bool,
    byte_alphabet_size: usize,
    special_token_count: usize,
    learned_merge_count: usize,
    tied_embedding_cost: EmbeddingCost,
    fit: SplitMetrics,
    validation: SplitMetrics,
    lossless_probes: Vec<serde_json::Value>,
}

pub(super) fn run() -> Result<Outcome> {
    let args = Args::parse_from(std::env::args_os().skip(1))?;
    let approved = cra_data::formal_fit::check(&args.project_root)?;
    let receipt = GateReceipt {
        input_path: approved.input_path,
        input_sha256: approved.input_sha256,
        split_index_sha256: approved.split_index_sha256,
        fit_rows: approved.fit_rows,
        validation_rows: approved.validation_rows,
    };
    run_approved(args, receipt)
}

fn run_approved(args: Args, receipt: GateReceipt) -> Result<Outcome> {
    validate_digest(&receipt.input_sha256, "approved input SHA-256")?;
    validate_digest(&receipt.split_index_sha256, "split index SHA-256")?;
    let mut input_bytes = Vec::new();
    File::open(&receipt.input_path)?
        .take(MAX_INPUT_BYTES + 1)
        .read_to_end(&mut input_bytes)?;
    if input_bytes.len() as u64 > MAX_INPUT_BYTES {
        return Err(invalid("approved input exceeds the 64 MiB bound").into());
    }
    let actual_input_sha256 = hash(&input_bytes);
    if !actual_input_sha256.eq_ignore_ascii_case(&receipt.input_sha256) {
        return Err(invalid("approved input changed after formal-fit admission check").into());
    }
    let prepared = PreparedInput::parse(&input_bytes)?;
    if prepared.fit.len() != receipt.fit_rows
        || prepared.validation.len() != receipt.validation_rows
    {
        return Err(invalid("approved input row counts differ from the formal-fit receipt").into());
    }

    tokenizers::utils::parallelism::set_parallelism(false);
    let alphabet_size = tokenizers::pre_tokenizers::byte_level::ByteLevel::alphabet().len();
    let mut candidates = Vec::with_capacity(TARGET_SIZES.len());
    let mut artifacts = Vec::with_capacity(TARGET_SIZES.len());
    for requested_vocab_size in TARGET_SIZES {
        let fitted = fit(&prepared.fit, requested_vocab_size)?;
        let serialized = fitted.to_string(false)?;
        let tokenizer = Tokenizer::from_bytes(serialized.as_bytes())?;
        let effective_vocab_size = tokenizer.get_vocab_size(true);
        let actual_merges =
            effective_vocab_size.saturating_sub(alphabet_size + SPECIAL_TOKENS.len());
        let model = format!("byte-bpe-{requested_vocab_size}.json");
        let candidate = CandidateReport {
            model: model.clone(),
            sha256: hash(serialized.as_bytes()),
            requested_vocab_size,
            effective_vocab_size,
            size_reached: effective_vocab_size == requested_vocab_size,
            byte_alphabet_size: alphabet_size,
            special_token_count: SPECIAL_TOKENS.len(),
            learned_merge_count: actual_merges,
            tied_embedding_cost: embedding_cost(effective_vocab_size),
            fit: summarize(
                &tokenizer,
                &prepared.fit,
                prepared.fit_family_count,
                CONTEXT_TOKENS,
            )?,
            validation: summarize(
                &tokenizer,
                &prepared.validation,
                prepared.validation_family_count,
                CONTEXT_TOKENS,
            )?,
            lossless_probes: lossless_probes(&tokenizer)?,
        };
        candidates.push(candidate);
        artifacts.push((model, serialized));
    }

    let comparison_eligible = candidates.iter().all(|candidate| candidate.size_reached);
    let selection_state = if comparison_eligible {
        "no_predeclared_tradeoff"
    } else {
        "one_or_more_requested_vocabulary_sizes_not_reached"
    };
    let no_winner_reason = (!comparison_eligible).then(|| selection_state.to_owned());
    let candidates_json = serde_json::to_value(&candidates)?;
    let report_value = serde_json::json!({
        "schema_version": 1,
        "status": "admitted_candidate_comparison",
        "formal_result_ready": false,
        "formal_result_note": "The corpus manifest binds the approved metadata and input bytes. All candidates remain unfrozen pending a reviewed vocabulary versus capacity trade-off.",
        "admission": {
            "checker": "cra_data::formal_fit::check",
            "input_sha256": actual_input_sha256,
            "split_index_sha256": receipt.split_index_sha256,
            "fit_rows": prepared.fit.len(),
            "validation_rows": prepared.validation.len(),
            "fit_families": prepared.fit_family_count,
            "validation_families": prepared.validation_family_count,
            "fit_id_set_sha256": prepared.fit_id_sha256,
            "validation_id_set_sha256": prepared.validation_id_sha256,
            "fit_family_set_sha256": prepared.fit_family_sha256,
            "validation_family_set_sha256": prepared.validation_family_sha256,
            "fit_content_set_sha256": prepared.fit_content_sha256,
            "validation_content_set_sha256": prepared.validation_content_sha256,
            "fit_ordered_rows_sha256": prepared.fit_sha256,
            "validation_ordered_rows_sha256": prepared.validation_sha256,
            "fit_utf8_bytes": prepared.fit_utf8_bytes,
            "validation_utf8_bytes": prepared.validation_utf8_bytes,
            "ids_disjoint": true,
            "families_disjoint": true,
            "normalized_content_disjoint": true,
            "test_exam_and_quarantine_exclusion": "the checker verifies recorded split identities and approved paths and hashes; semantic exclusion must be established by corpus review",
        },
        "fit_policy": "fit only on approved fit rows; never use validation selection rows for merges",
        "selection_policy": {
            "data": "approved validation rows only",
            "state": selection_state,
            "final_freeze": null,
            "comparison_eligible": comparison_eligible,
        },
        "capacity": {
            "requested_vocab_sizes": TARGET_SIZES,
            "all_requested_sizes_reached": comparison_eligible,
            "context_tokens": CONTEXT_TOKENS,
        },
        "trainer": {
            "algorithm": "ByteLevel BPE",
            "tokenizers_version": "0.22.2",
            "normalization": "none",
            "prefix_space": false,
            "trim_offsets": false,
            "regex_pretokenization": true,
            "special_tokens": SPECIAL_TOKENS,
            "parallelism": false,
            "serialization": "tokenizers JSON, reloaded before measurement",
        },
        "metrics": {
            "compression": "utf8_bytes_per_token and tokens_per_utf8_byte",
            "fragmentation": "per-row token quantiles plus context-1024 overflows and required fragments, including two boundary tokens",
            "effective_size": "effective vocabulary includes byte alphabet and three special tokens; learned merges are reported separately",
        },
        "candidates": candidates_json,
    });
    let mut report_bytes = serde_json::to_vec_pretty(&report_value)?;
    report_bytes.push(b'\n');

    fs::create_dir(&args.output)?;
    for (name, serialized) in artifacts {
        write_new(&args.output.join(name), serialized.as_bytes())?;
    }
    let report_path = args.output.join("report.json");
    write_new(&report_path, &report_bytes)?;
    Ok(Outcome {
        comparison_eligible,
        no_winner_reason,
        report_path,
    })
}

impl Args {
    fn parse_from(args: impl IntoIterator<Item = OsString>) -> Result<Self> {
        let mut project_root = None;
        let mut output = None;
        let mut args = args.into_iter();
        while let Some(flag) = args.next() {
            match flag.to_str() {
                Some("--project-root") if project_root.is_none() => {
                    project_root = Some(PathBuf::from(
                        args.next().ok_or("missing value for --project-root")?,
                    ));
                }
                Some("--output") if output.is_none() => {
                    output = Some(PathBuf::from(
                        args.next().ok_or("missing value for --output")?,
                    ));
                }
                _ => {
                    return Err(
                        "usage: tokenizer-compare --project-root <CRA-root> --output <new-dir>"
                            .into(),
                    );
                }
            }
        }
        let project_root = project_root.ok_or("missing --project-root")?;
        let output = output.ok_or("missing --output")?;
        Ok(Self {
            project_root,
            output,
        })
    }
}

fn embedding_cost(vocab: usize) -> EmbeddingCost {
    let parameters = MODEL_WIDTH * vocab;
    EmbeddingCost {
        width: MODEL_WIDTH,
        tied_input_output_weights: true,
        parameters,
        parameter_delta_vs_8192_vocab: parameters as isize
            - (MODEL_WIDTH * REFERENCE_VOCAB_SIZE) as isize,
        fp32_weight_bytes: parameters * 4,
        bf16_weight_bytes: parameters * 2,
    }
}

fn validate_digest(value: &str, name: &str) -> io::Result<()> {
    if value.len() != 64 || !value.bytes().all(|byte| byte.is_ascii_hexdigit()) {
        return Err(invalid(format!(
            "{name} must contain exactly 64 hexadecimal characters"
        )));
    }
    Ok(())
}

fn hash(bytes: &[u8]) -> String {
    format!("{:x}", Sha256::digest(bytes))
}

fn invalid(message: impl Into<String>) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, message.into())
}

fn write_new(path: &Path, bytes: &[u8]) -> io::Result<()> {
    let mut file = OpenOptions::new().write(true).create_new(true).open(path)?;
    file.write_all(bytes)?;
    file.sync_all()
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::ffi::OsString;

    #[test]
    fn command_requires_project_root_and_new_output_path() {
        let parsed = Args::parse_from([
            OsString::from("--project-root"),
            OsString::from("/cra"),
            OsString::from("--output"),
            OsString::from("/tmp/out"),
        ])
        .unwrap();
        assert_eq!(parsed.project_root, PathBuf::from("/cra"));
        assert_eq!(parsed.output, PathBuf::from("/tmp/out"));
        assert!(
            Args::parse_from([OsString::from("--output"), OsString::from("/tmp/out")]).is_err()
        );
    }

    #[test]
    fn digest_validation_rejects_short_and_non_hex_values() {
        assert!(validate_digest(&"a".repeat(64), "sha").is_ok());
        assert!(validate_digest("abc", "sha").is_err());
        assert!(validate_digest(&"z".repeat(64), "sha").is_err());
    }

    #[test]
    fn tiny_fit_saturates_and_replays_identical_candidate_reports() {
        let temp = std::env::temp_dir().join(format!(
            "cra-comparison-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos(),
        ));
        fs::create_dir(&temp).unwrap();
        struct Cleanup(PathBuf);
        impl Drop for Cleanup {
            fn drop(&mut self) {
                let _ = fs::remove_dir_all(&self.0);
            }
        }
        let _cleanup = Cleanup(temp.clone());
        let input = br#"{"schema_version":1,"admission":"approved","fit":[{"id":"a","family":"fit","text":"Integral of x, e.g. 0123456789"}],"validation":[{"id":"b","family":"dev","text":"The uniform limit"}]}"#;
        let path = temp.join("input.json");
        fs::write(&path, input).unwrap();
        let run = |name: &str, input_sha256: String| {
            run_approved(
                Args {
                    project_root: temp.clone(),
                    output: temp.join(name),
                },
                GateReceipt {
                    input_path: path.clone(),
                    input_sha256,
                    split_index_sha256: "c".repeat(64),
                    fit_rows: 1,
                    validation_rows: 1,
                },
            )
        };
        assert!(run("mismatch", "a".repeat(64)).is_err());
        assert!(!temp.join("mismatch").exists());
        let first = run("first", hash(input)).unwrap();
        let second = run("second", hash(input)).unwrap();
        assert!(!first.comparison_eligible);
        let report = fs::read(&first.report_path).unwrap();
        assert_eq!(report, fs::read(&second.report_path).unwrap());
        let report: serde_json::Value = serde_json::from_slice(&report).unwrap();
        assert!(report["selection_policy"]["final_freeze"].is_null());
        for (candidate, size) in report["candidates"]
            .as_array()
            .unwrap()
            .iter()
            .zip(TARGET_SIZES)
        {
            assert_eq!(candidate["requested_vocab_size"], size);
            assert_eq!(candidate["size_reached"], false);
            let name = candidate["model"].as_str().unwrap();
            assert_eq!(
                fs::read(temp.join("first").join(name)).unwrap(),
                fs::read(temp.join("second").join(name)).unwrap()
            );
        }
    }
}
