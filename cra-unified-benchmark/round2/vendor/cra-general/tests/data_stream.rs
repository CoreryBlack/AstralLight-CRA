use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

use cra_general::data::{
    BatchConfig, BpeSampleStrategy, BytePairTokenizer, DataError, DocumentFormat, LmBatchStream,
    MAX_BPE_VOCAB_SIZE, TextTokenizer,
};
use cra_general::{BYTE_VOCAB_SIZE, ByteTokenizer};

struct TempFiles {
    root: PathBuf,
}

impl TempFiles {
    fn new() -> Self {
        static NEXT_DIRECTORY: AtomicU64 = AtomicU64::new(0);
        let nonce = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .expect("clock after Unix epoch")
            .as_nanos();
        let sequence = NEXT_DIRECTORY.fetch_add(1, Ordering::Relaxed);
        let root = std::env::temp_dir().join(format!(
            "cra-general-data-{}-{nonce}-{sequence}",
            std::process::id()
        ));
        fs::create_dir(&root).expect("create temp directory");
        Self { root }
    }

    fn write(&self, name: &str, contents: &str) -> PathBuf {
        let path = self.root.join(name);
        fs::write(&path, contents).expect("write temp file");
        path
    }
}

impl Drop for TempFiles {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.root);
    }
}

fn config(batch_size: usize, seq_len: usize) -> BatchConfig {
    BatchConfig::new(batch_size, seq_len).expect("valid batch config")
}

fn path_ref(path: &Path) -> &Path {
    path
}

fn collect_rows(stream: &mut LmBatchStream, seq_len: usize) -> Vec<(Vec<i64>, Vec<bool>)> {
    let mut rows = Vec::new();
    while let Some(batch) = stream.next() {
        let batch = batch.expect("read batch");
        for row in 0..batch.shape[0] {
            let start = row * seq_len;
            rows.push((
                batch.ids[start..start + seq_len].to_vec(),
                batch.valid.data()[start..start + seq_len].to_vec(),
            ));
        }
    }
    rows
}

fn reference_text_rows(text: &str, seq_len: usize) -> Vec<(Vec<i64>, Vec<bool>)> {
    let mut rows = Vec::new();
    let stride = seq_len - 1;
    for raw_line in text.split_inclusive('\n') {
        let document = raw_line.trim_end_matches(['\n', '\r']);
        if document.trim().is_empty() {
            continue;
        }
        let tokens = document.as_bytes();
        let mut start = 0;
        while start < tokens.len().saturating_sub(1) {
            let end = start.saturating_add(seq_len).min(tokens.len());
            let mut ids = tokens[start..end]
                .iter()
                .map(|&byte| i64::from(byte))
                .collect::<Vec<_>>();
            let mut valid = vec![true; ids.len()];
            ids.resize(seq_len, 0);
            valid.resize(seq_len, false);
            rows.push((ids, valid));
            start = start.saturating_add(stride);
        }
    }
    rows
}

#[test]
fn byte_tokenizer_uses_utf8_bytes_and_fixed_vocabulary() {
    let tokenizer = ByteTokenizer;
    assert_eq!(BYTE_VOCAB_SIZE, 256);
    let ids = tokenizer.encode("A你");
    assert_eq!(ids, vec![65, 228, 189, 160]);
    assert_eq!(tokenizer.decode(&ids).expect("decode valid UTF-8"), "A你");
    assert!(tokenizer.decode(&[256]).is_err());
}

#[test]
fn bpe_ties_are_deterministic_and_unicode_round_trips_without_loss() {
    let files = TempFiles::new();
    let path = files.write("bpe.txt", "abababab\nacacacac\n你你好你好\n");
    let bpe = BytePairTokenizer::train_from_paths(
        [&path],
        DocumentFormat::Auto,
        "text",
        BYTE_VOCAB_SIZE + 1,
        128,
    )
    .expect("fit one BPE merge");
    let tokenizer = TextTokenizer::Bpe(bpe);
    assert_eq!(tokenizer.encode("ab"), vec![BYTE_VOCAB_SIZE as i64]);

    let text = "ab 你好🙂";
    let bytes = tokenizer
        .decode_bytes(&tokenizer.encode(text))
        .expect("decode byte-pair IDs");
    assert_eq!(String::from_utf8(bytes).expect("valid UTF-8"), text);
}

#[test]
fn bpe_text_fit_uses_a_bounded_prefix_but_validates_the_complete_long_line() {
    let files = TempFiles::new();
    let prefix = "abab".repeat(16);
    let long_line = format!("{prefix}{}\r\r\n", "cd".repeat(1_000_000));
    let long_path = files.write("long-line.txt", &long_line);
    let prefix_path = files.write("prefix.txt", &prefix[..64]);
    let long_fit = BytePairTokenizer::train_from_paths(
        [&long_path],
        DocumentFormat::Text,
        "text",
        BYTE_VOCAB_SIZE + 1,
        64,
    )
    .expect("fit from a bounded prefix of a multi-megabyte line");
    let prefix_fit = BytePairTokenizer::train_from_paths(
        [&prefix_path],
        DocumentFormat::Text,
        "text",
        BYTE_VOCAB_SIZE + 1,
        64,
    )
    .expect("fit from the same sample as a short source");
    assert_eq!(long_fit, prefix_fit);

    let invalid_path = files.root.join("invalid-after-sample.txt");
    let mut invalid = b"abababab".to_vec();
    invalid.resize(invalid.len() + 4096, b'x');
    invalid.push(0xff);
    invalid.push(b'\n');
    fs::write(&invalid_path, invalid).expect("write malformed UTF-8 after sample");
    let error = BytePairTokenizer::train_from_paths(
        [&invalid_path],
        DocumentFormat::Text,
        "text",
        BYTE_VOCAB_SIZE + 1,
        4,
    )
    .expect_err("malformed UTF-8 remains an error after the sampled prefix");
    assert!(matches!(
        error,
        DataError::Io { source, .. } if source.kind() == std::io::ErrorKind::InvalidData
    ));
}

#[test]
fn bpe_jsonl_fit_uses_bounded_decoded_text_and_validates_the_complete_record() {
    let files = TempFiles::new();
    let prefix = "abab".repeat(16);
    let long_text = format!("{prefix}{}", "cd".repeat(1_000_000));
    let jsonl = files.write(
        "long-record.jsonl",
        &format!(
            "{{\"prompt\":{}}}\n",
            serde_json::to_string(&long_text).unwrap()
        ),
    );
    let prefix_text = files.write("prefix.txt", &prefix);
    let jsonl_fit = BytePairTokenizer::train_from_paths(
        [&jsonl],
        DocumentFormat::Auto,
        "prompt",
        BYTE_VOCAB_SIZE + 1,
        64,
    )
    .expect("fit from a bounded prefix of a multi-megabyte JSONL string");
    let prefix_fit = BytePairTokenizer::train_from_paths(
        [&prefix_text],
        DocumentFormat::Text,
        "text",
        BYTE_VOCAB_SIZE + 1,
        64,
    )
    .expect("fit from the same decoded text prefix");
    assert_eq!(jsonl_fit, prefix_fit);

    let malformed = files.write(
        "invalid-after-sample.jsonl",
        "{\"prompt\":\"abab\",\"ignored\":\"\\uDC00\"}\n",
    );
    let error = BytePairTokenizer::train_from_paths(
        [&malformed],
        DocumentFormat::Jsonl,
        "prompt",
        BYTE_VOCAB_SIZE + 1,
        4,
    )
    .expect_err("malformed ignored strings remain errors after filling the sample");
    assert!(matches!(error, DataError::Record { line: 1, .. }));
}

#[test]
fn bpe_reservoir_is_deterministic_samples_late_files_and_keeps_document_boundaries() {
    let files = TempFiles::new();
    let first = files.write("first.txt", &"aa\n".repeat(1024));
    let last = files.write("last.txt", &"zz\n".repeat(1024));
    let fit = || {
        BytePairTokenizer::train_from_paths_with_strategy(
            [&first, &last],
            DocumentFormat::Text,
            "text",
            BYTE_VOCAB_SIZE + 2,
            2048,
            BpeSampleStrategy::Reservoir,
        )
        .expect("fit a deterministic corpus-wide document reservoir")
    };
    let sampled_bpe = fit();
    assert_eq!(sampled_bpe, fit(), "fixed-seed reservoir repeats exactly");
    let sampled = TextTokenizer::Bpe(sampled_bpe);
    assert_eq!(sampled.encode("aa").len(), 1);
    assert_eq!(
        sampled.encode("zz").len(),
        1,
        "documents in a later file participate in fitting"
    );

    let prefix = TextTokenizer::Bpe(
        BytePairTokenizer::train_from_paths(
            [&first, &last],
            DocumentFormat::Text,
            "text",
            BYTE_VOCAB_SIZE + 2,
            2048,
        )
        .expect("fit the historical ordered prefix"),
    );
    assert_eq!(prefix.encode("aa").len(), 1);
    assert_eq!(prefix.encode("zz").len(), 2);

    let boundary = files.write("boundary.txt", "a\nb\n");
    let no_cross_document_merge = BytePairTokenizer::train_from_paths_with_strategy(
        [&boundary],
        DocumentFormat::Text,
        "text",
        BYTE_VOCAB_SIZE + 1,
        4096,
        BpeSampleStrategy::Reservoir,
    )
    .expect("fit two one-byte documents independently");
    assert_eq!(no_cross_document_merge.merge_count(), 0);
}

#[test]
fn bpe_reservoir_bounds_long_document_prefix_and_validates_the_full_source() {
    let files = TempFiles::new();
    let long = format!("{}\n", "abab".repeat(500_000));
    let long_path = files.write("long.txt", &long);
    let prefix_path = files.write("prefix.txt", &"abab".repeat(2048));
    let reservoir = TextTokenizer::Bpe(
        BytePairTokenizer::train_from_paths_with_strategy(
            [&long_path],
            DocumentFormat::Text,
            "text",
            BYTE_VOCAB_SIZE + 4,
            8192,
            BpeSampleStrategy::Reservoir,
        )
        .expect("one selected document can use the complete byte budget"),
    );
    let prefix = TextTokenizer::Bpe(
        BytePairTokenizer::train_from_paths(
            [&prefix_path],
            DocumentFormat::Text,
            "text",
            BYTE_VOCAB_SIZE + 4,
            8192,
        )
        .expect("fit the same bounded document prefix"),
    );
    assert_eq!(reservoir, prefix);

    let mut invalid = b"abababab".to_vec();
    invalid.resize(64 * 1024, b'x');
    invalid.push(0xff);
    invalid.push(b'\n');
    let invalid_path = files.root.join("invalid-tail.txt");
    fs::write(&invalid_path, invalid).expect("write invalid UTF-8 beyond the sample");
    let error = BytePairTokenizer::train_from_paths_with_strategy(
        [&invalid_path],
        DocumentFormat::Text,
        "text",
        BYTE_VOCAB_SIZE + 1,
        4096,
        BpeSampleStrategy::Reservoir,
    )
    .expect_err("reservoir scan validates every byte beyond sampled prefixes");
    assert!(matches!(
        error,
        DataError::Io { source, .. } if source.kind() == std::io::ErrorKind::InvalidData
    ));
}

#[test]
fn bpe_reservoir_jsonl_preserves_last_duplicate_text_key() {
    let files = TempFiles::new();
    let record = files.write(
        "duplicate.jsonl",
        &format!(
            "{{\"text\":{},\"text\":{}}}\n",
            serde_json::to_string(&"aa".repeat(64)).unwrap(),
            serde_json::to_string(&"zz".repeat(64)).unwrap(),
        ),
    );
    let tokenizer = TextTokenizer::Bpe(
        BytePairTokenizer::train_from_paths_with_strategy(
            [&record],
            DocumentFormat::Jsonl,
            "text",
            BYTE_VOCAB_SIZE + 1,
            4096,
            BpeSampleStrategy::Reservoir,
        )
        .expect("fit the last matching duplicate field"),
    );
    assert_eq!(tokenizer.encode("zz").len(), 1);
    assert_eq!(tokenizer.encode("aa").len(), 2);

    let malformed = files.write(
        "invalid-ignored.jsonl",
        "{\"text\":\"zz\",\"ignored\":\"\\uDC00\"}\n",
    );
    let error = BytePairTokenizer::train_from_paths_with_strategy(
        [&malformed],
        DocumentFormat::Jsonl,
        "text",
        BYTE_VOCAB_SIZE + 1,
        16,
        BpeSampleStrategy::Reservoir,
    )
    .expect_err("reservoir sampling validates malformed ignored JSON strings");
    assert!(matches!(error, DataError::Record { line: 1, .. }));
}

#[test]
fn bpe_reservoir_small_budget_keeps_three_and_four_byte_utf8_prefixes() {
    let files = TempFiles::new();
    for (name, character) in [("three-byte.txt", "你"), ("four-byte.txt", "🙂")] {
        let path = files.write(
            name,
            &format!("{}\n", format!("{character}{character}").repeat(300)),
        );
        let tokenizer = BytePairTokenizer::train_from_paths_with_strategy(
            [&path],
            DocumentFormat::Text,
            "text",
            BYTE_VOCAB_SIZE + 1,
            1024,
            BpeSampleStrategy::Reservoir,
        )
        .expect("a small per-document quota must retain a complete UTF-8 code point");
        assert_eq!(tokenizer.merge_count(), 1);
    }
}

#[test]
fn incremental_bpe_fit_accepts_large_vocab_without_full_scan_budget() {
    let files = TempFiles::new();
    let corpus = "ab".repeat(32_768);
    let path = files.write("sample.txt", &corpus);
    let bpe = BytePairTokenizer::train_from_paths(
        [&path],
        DocumentFormat::Text,
        "text",
        4096,
        corpus.len(),
    )
    .expect("incremental fitting avoids the full-scan work limit");
    let tokenizer = TextTokenizer::Bpe(bpe);
    assert_eq!(
        tokenizer.decode_bytes(&tokenizer.encode(&corpus)).unwrap(),
        corpus.as_bytes()
    );
}

#[test]
fn bpe_fit_accepts_32k_request_and_rejects_above_explicit_cap() {
    let files = TempFiles::new();
    let corpus = "ab".repeat(4096);
    let path = files.write("sample-32k.txt", &corpus);
    let bpe = BytePairTokenizer::train_from_paths(
        [&path],
        DocumentFormat::Text,
        "text",
        MAX_BPE_VOCAB_SIZE,
        16 * 1024,
    )
    .expect("a 32K vocabulary request is within the bounded fitting limits");
    assert!(bpe.merge_count() > 0);
    assert!(BYTE_VOCAB_SIZE + bpe.merge_count() <= MAX_BPE_VOCAB_SIZE);
    let tokenizer = TextTokenizer::Bpe(bpe);
    assert_eq!(
        tokenizer.decode_bytes(&tokenizer.encode(&corpus)).unwrap(),
        corpus.as_bytes()
    );

    let error = BytePairTokenizer::train_from_paths(
        [&path],
        DocumentFormat::Text,
        "text",
        MAX_BPE_VOCAB_SIZE + 1,
        16,
    )
    .expect_err("vocabulary caps remain explicit");
    assert!(error.to_string().contains(&MAX_BPE_VOCAB_SIZE.to_string()));
}

#[test]
#[ignore = "fits a maximum-size high-entropy sample and uses about 200 MiB of RAM"]
fn bpe_fit_one_mib_sample_supports_32k_vocabulary() {
    let files = TempFiles::new();
    let mut state = 0x7a5b_3c1d_9e8f_6042_u64;
    let mut corpus = String::with_capacity(1024 * 1024);
    while corpus.len() < 1024 * 1024 {
        state = state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        corpus.push(char::from(b' ' + ((state >> 32) % 95) as u8));
    }
    let path = files.write("sample-32k-scale.txt", &corpus);
    let bpe = BytePairTokenizer::train_from_paths(
        [&path],
        DocumentFormat::Text,
        "text",
        MAX_BPE_VOCAB_SIZE,
        1024 * 1024,
    )
    .expect("the bounded fitter accepts 32K vocab over a 1 MiB UTF-8 sample");
    eprintln!(
        "requested_vocab={MAX_BPE_VOCAB_SIZE} actual_vocab={}",
        BYTE_VOCAB_SIZE + bpe.merge_count()
    );
    assert_eq!(BYTE_VOCAB_SIZE + bpe.merge_count(), MAX_BPE_VOCAB_SIZE);
    let tokenizer = TextTokenizer::Bpe(bpe);
    // Exercise the largest legal token ID, not only common prefix tokens.
    assert!(
        !tokenizer
            .decode_bytes(&[(MAX_BPE_VOCAB_SIZE - 1) as i64])
            .unwrap()
            .is_empty()
    );
    assert!(
        tokenizer
            .decode_bytes(&[MAX_BPE_VOCAB_SIZE as i64])
            .is_err()
    );
    let prefix = &corpus[..1024];
    assert_eq!(
        tokenizer.decode_bytes(&tokenizer.encode(prefix)).unwrap(),
        prefix.as_bytes()
    );
}

#[test]
fn bpe_identity_is_kept_in_data_cursors_and_restores_streaming() {
    let files = TempFiles::new();
    let path = files.write("cursor.txt", "abababab\nacacacac\n");
    let bpe = BytePairTokenizer::train_from_paths(
        [&path],
        DocumentFormat::Auto,
        "text",
        BYTE_VOCAB_SIZE + 1,
        64,
    )
    .unwrap();
    let tokenizer = TextTokenizer::Bpe(bpe);
    let options = config(1, 2);
    let mut stream =
        LmBatchStream::from_paths_with_tokenizer([&path], options.clone(), tokenizer.clone())
            .unwrap();
    let first = stream.next().unwrap().unwrap();
    let cursor = stream.cursor().unwrap();
    let encoded = cursor.to_bytes().unwrap();
    let decoded = cra_general::LmBatchCursor::from_bytes(&encoded).unwrap();
    assert_eq!(decoded.tokenizer(), &tokenizer);
    assert!(
        first
            .ids
            .iter()
            .all(|id| (*id as usize) < tokenizer.vocab_size())
    );

    let expected = stream.next().unwrap().unwrap();
    let mut resumed = LmBatchStream::resume_with(decoded, [&path], &options).unwrap();
    let actual = resumed.next().unwrap().unwrap();
    assert_eq!(actual, expected);
}

#[test]
fn bpe_text_stream_matches_whole_document_across_large_merge_and_resumes_each_window() {
    let files = TempFiles::new();
    let training = "a".repeat(65_536);
    let training_path = files.write("bpe-fit.txt", &training);
    let bpe = BytePairTokenizer::train_from_paths(
        [&training_path],
        DocumentFormat::Text,
        "text",
        BYTE_VOCAB_SIZE + 32,
        training.len(),
    )
    .expect("fit nested large BPE merges");
    let tokenizer = TextTokenizer::Bpe(bpe);

    let mut document = String::new();
    for _ in 0..8 {
        document.push_str(&"a".repeat(32_768));
        document.push('b');
    }
    let path = files.write("bpe-stream.txt", &document);
    let seq_len = 4;
    let tokens = tokenizer.encode(&document);
    let stride = seq_len - 1;
    let expected = (0..tokens.len().saturating_sub(1))
        .step_by(stride)
        .map(|start| tokens[start..(start + seq_len).min(tokens.len())].to_vec())
        .collect::<Vec<_>>();

    let options = config(1, seq_len);
    let mut stream = LmBatchStream::from_paths_with_tokenizer([&path], options.clone(), tokenizer)
        .expect("create BPE stream");
    let mut actual = Vec::new();
    while let Some(batch) = stream.next() {
        let batch = batch.expect("stream BPE window");
        let valid = batch
            .valid
            .data()
            .iter()
            .take(seq_len)
            .take_while(|&&value| value)
            .count();
        actual.push(batch.ids[..valid].to_vec());

        // Resume from every yielded window. The serialized state contains only
        // one model window plus a bounded raw suffix, not the full document.
        let encoded_cursor = stream.cursor().unwrap().to_bytes().unwrap();
        assert!(
            encoded_cursor.len() < 512 * 1024,
            "cursor grew to {} bytes",
            encoded_cursor.len()
        );
        let cursor = cra_general::LmBatchCursor::from_bytes(&encoded_cursor).unwrap();
        stream = LmBatchStream::resume_with(cursor, [&path], &options).unwrap();
    }
    assert!(
        tokens.len() < document.len() / 100,
        "test tokenizer did not create a large merge token"
    );
    assert_eq!(
        actual, expected,
        "chunked BPE windows differ from whole-document encoding"
    );
}

#[test]
fn bpe_windows_are_packed_as_token_ranges_without_crossing_documents() {
    let files = TempFiles::new();
    let path = files.write("bpe-windows.txt", "abababab\nacacacac\n");
    let bpe = BytePairTokenizer::train_from_paths(
        [&path],
        DocumentFormat::Auto,
        "text",
        BYTE_VOCAB_SIZE + 1,
        128,
    )
    .expect("fit one BPE merge");
    let tokenizer = TextTokenizer::Bpe(bpe);
    assert_eq!(tokenizer.encode("abababab"), vec![256; 4]);

    let mut stream = LmBatchStream::from_paths_with_tokenizer([&path], config(3, 3), tokenizer)
        .expect("create BPE stream");
    let batch = stream
        .next()
        .expect("first packed batch")
        .expect("read BPE windows");
    assert_eq!(batch.shape, vec![3, 3]);
    assert_eq!(batch.ids, vec![256, 256, 256, 256, 256, 0, 97, 99, 97]);
    assert_eq!(
        batch.valid.data(),
        &[true, true, true, true, true, false, true, true, true]
    );
}

#[test]
fn text_stream_keeps_documents_separate_and_covers_every_adjacent_pair() {
    let files = TempFiles::new();
    let path = files.write("docs.txt", "abcde\nx\nYZ\n\n");
    let mut stream = LmBatchStream::from_path(path, config(4, 3)).expect("create stream");
    let batch = stream.next().expect("one batch").expect("read batch");

    assert_eq!(batch.shape, vec![3, 3]);
    assert_eq!(batch.ids, vec![97, 98, 99, 99, 100, 101, 89, 90, 0]);
    assert_eq!(
        batch.valid.data(),
        &[true, true, true, true, true, true, true, true, false]
    );
    let supervised = batch
        .valid
        .data()
        .chunks_exact(3)
        .map(|row| usize::from(row[0] && row[1]) + usize::from(row[1] && row[2]))
        .sum::<usize>();
    assert_eq!(supervised, 5);
    assert!(stream.next().is_none());
}

#[test]
fn byte_text_windows_match_line_reference_across_utf8_and_buffer_boundaries() {
    let files = TempFiles::new();
    let mut text = "a".repeat(8191);
    text.push_str("你🙂xyz\r\n\u{2003}\r\nlast\r\r\nshort\n");
    let path = files.write("chunk-boundary.txt", &text);
    let mut stream = LmBatchStream::from_path(path, config(7, 64)).expect("create stream");
    assert_eq!(
        collect_rows(&mut stream, 64),
        reference_text_rows(&text, 64),
        "streamed byte windows must preserve UTF-8 bytes, blank-line handling, and CR stripping"
    );
}

#[test]
fn large_byte_document_cursor_stays_small_and_resumes_at_same_window() {
    let files = TempFiles::new();
    let path = files.root.join("large.txt");
    let mut contents = vec![b'x'; 2 * 1024 * 1024];
    contents.push(b'\n');
    fs::write(&path, contents).expect("write large document");
    let options = config(1, 32);
    let mut stream = LmBatchStream::from_path(&path, options.clone()).expect("create stream");
    let first = stream
        .next()
        .expect("first window")
        .expect("read first window");
    assert_eq!(&first.ids[..3], &[120, 120, 120]);
    let cursor = stream.cursor().expect("snapshot bounded cursor");
    let encoded = cursor.to_bytes().expect("encode cursor");
    assert!(
        encoded.len() < 4096,
        "cursor grew to {} bytes",
        encoded.len()
    );
    let cursor = cra_general::LmBatchCursor::from_bytes(&encoded).expect("decode cursor");
    let expected = collect_rows(&mut stream, 32);
    let mut resumed = LmBatchStream::resume_with(cursor, [&path], &options).expect("resume");
    assert_eq!(collect_rows(&mut resumed, 32), expected);
}

#[test]
fn jsonl_stream_extracts_custom_field_and_decodes_unicode_escapes() {
    let files = TempFiles::new();
    let path = files.write(
        "records.jsonl",
        "\n{\"meta\":{\"a\":[1,true,null,\"x\"]},\"prompt\":\"A\\u4F60\\u597D\"}\n",
    );
    let mut options = config(2, 4);
    options.text_key = "prompt".to_owned();
    let mut stream = LmBatchStream::from_path(path, options).expect("create JSONL stream");
    let batch = stream.next().expect("one batch").expect("parse batch");
    assert_eq!(batch.shape, vec![2, 4]);
    assert_eq!(batch.ids, vec![65, 228, 189, 160, 160, 229, 165, 189]);
    assert_eq!(batch.valid.data(), &[true; 8]);
    assert!(stream.next().is_none());
}

#[test]
fn jsonl_errors_include_path_and_line_number() {
    let files = TempFiles::new();
    let malformed = files.write("bad.jsonl", "{\"text\":\"ok\"}\nnot-json\n");
    let mut stream =
        LmBatchStream::from_path(malformed.clone(), config(1, 2)).expect("create stream lazily");
    let first = stream
        .next()
        .expect("first record")
        .expect("valid first row");
    assert_eq!(first.ids, vec![111, 107]);
    match stream.next().expect("error item") {
        Err(DataError::Record { path, line, .. }) => {
            assert_eq!(path, malformed);
            assert_eq!(line, 2);
        }
        other => panic!("expected line-numbered JSON error, got {other:?}"),
    }
    assert!(stream.next().is_none());

    let missing_text = files.write("missing.jsonl", "{\"other\":\"value\"}\n");
    let error = LmBatchStream::from_path(missing_text, config(1, 2))
        .expect("create stream")
        .next()
        .expect("error item")
        .expect_err("missing text field must fail");
    assert!(
        error
            .to_string()
            .contains("field \"text\" must be a string")
    );
}

#[test]
fn short_documents_are_skipped_and_padding_mask_marks_only_real_tokens() {
    let files = TempFiles::new();
    let path = files.write("short.txt", "q\nrs\n");
    let mut stream = LmBatchStream::from_path(path, config(4, 4)).expect("create stream");
    let batch = stream.next().expect("one batch").expect("read batch");
    assert_eq!(batch.shape, vec![1, 4]);
    assert_eq!(batch.ids, vec![114, 115, 0, 0]);
    assert_eq!(batch.valid.data(), &[true, true, false, false]);
}

#[test]
fn final_partial_batch_can_be_kept_or_dropped() {
    let files = TempFiles::new();
    let path = files.write("docs.txt", "ab\ncd\n");
    let kept = LmBatchStream::from_path(path_ref(&path), config(3, 4))
        .expect("create stream")
        .next()
        .expect("partial batch")
        .expect("read partial batch");
    assert_eq!(kept.shape, vec![2, 4]);

    let mut options = config(3, 4);
    options.drop_last = true;
    let mut dropped = LmBatchStream::from_path(path, options).expect("create stream");
    assert!(dropped.next().is_none());
}

#[test]
fn explicit_jsonl_format_and_lazy_io_errors_are_supported() {
    let files = TempFiles::new();
    let path = files.write("records.data", "{\"text\":\"hi\"}\n");
    let mut options = config(1, 2);
    options.file_format = DocumentFormat::Jsonl;
    let batch = LmBatchStream::from_path(path, options)
        .expect("create stream")
        .next()
        .expect("one batch")
        .expect("read JSONL batch");
    assert_eq!(batch.ids, vec![104, 105]);

    let absent = files.root.join("absent.txt");
    let mut lazy = LmBatchStream::from_path(&absent, config(1, 2))
        .expect("opening is deferred until iteration");
    assert!(matches!(lazy.next(), Some(Err(DataError::Io { .. }))));
}

#[test]
fn invalid_batch_configuration_is_rejected() {
    assert!(BatchConfig::new(0, 4).is_err());
    assert!(BatchConfig::new(2, 1).is_err());
    assert!(BatchConfig::new(usize::MAX, 2).is_err());
    assert!(LmBatchStream::from_paths::<&Path, _>([], config(1, 2)).is_err());

    let mut mutated = config(1, 2);
    mutated.batch_size = usize::MAX;
    assert!(LmBatchStream::from_paths([PathBuf::from("unused")], mutated).is_err());
}
