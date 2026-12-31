//! Streaming local-text input for the native CRA language model.
//!
//! The default tokenizer maps UTF-8 bytes directly to IDs `0..=255`; optional
//! byte-level BPE adds deterministic merges with the same byte fallback. Text
//! files use one non-empty line per document; JSONL files use one object per
//! line and a configurable top-level string field (default `text`). Documents
//! are encoded and windowed independently. Windows overlap by one token,
//! keeping every adjacent next-token target without joining documents.

use std::error::Error as StdError;
use std::fmt;
use std::fs::{self, File, OpenOptions};
use std::io::{self, BufRead, BufReader, Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::UNIX_EPOCH;

use serde::ser::SerializeStruct;
use serde::{Deserialize, Serialize, Serializer};

use crate::error::Error as CraError;
use crate::lm::TokenBatch;
use crate::tensor::Mask;

mod bpe_fast;
mod bpe_sparse;
mod bpe_train;
mod jsonl_stream;
mod shuffle;

pub use shuffle::{
    BatchShuffleConfig, MAX_SHUFFLE_BUFFER_BATCHES, MAX_SHUFFLE_BUFFER_BYTES,
    MAX_SHUFFLE_CURSOR_BYTES, TrainingBatchStream,
};

/// Stable vocabulary size of [`ByteTokenizer`].
pub const BYTE_VOCAB_SIZE: usize = 256;

/// Default maximum amount of source text used to fit a byte-pair vocabulary.
pub const DEFAULT_BPE_SAMPLE_BYTES: usize = 256 * 1024;
/// Hard cap for tokenizer fitting so accidental CLI values cannot read a corpus into memory.
pub const MAX_BPE_SAMPLE_BYTES: usize = 1024 * 1024;
/// Hard cap on the number of entries in a tokenizer vocabulary.
pub const MAX_BPE_VOCAB_SIZE: usize = 32_768;
const MAX_BPE_DECODE_BYTES: usize = 64 * 1024 * 1024;
const BPE_STREAM_CHUNK_BYTES: usize = 8 * 1024;
/// Mixed-ASCII stream-only benchmarks showed a consistent 4x+ improvement at
/// 8K, 16K and 32K vocabularies; smaller tables keep the legacy transducer.
const SPARSE_BPE_MIN_MERGES: usize = 8_192;
const BPE_RESERVOIR_DOCUMENTS: usize = 1_024;
const BPE_RESERVOIR_MIN_UTF8_BYTES: usize = 4;
const BPE_RESERVOIR_SEED: u64 = 0x4352_412d_4250_4531;

/// Corpus region used when fitting a BPE tokenizer.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum BpeSampleStrategy {
    /// Preserve the historical sample: a bounded prefix of files in argument order.
    #[default]
    Prefix,
    /// Deterministically reservoir-sample documents across the complete corpus.
    Reservoir,
}

#[derive(Debug)]
struct BpeReservoirDocument {
    document_index: u64,
    bytes: Vec<u8>,
}

/// Stateless UTF-8 byte tokenizer.
#[derive(Debug, Clone, Copy, Default)]
pub struct ByteTokenizer;

impl ByteTokenizer {
    /// Encode text into its UTF-8 bytes, represented as token IDs `0..=255`.
    pub fn encode(&self, text: &str) -> Vec<i64> {
        text.as_bytes()
            .iter()
            .map(|byte| i64::from(*byte))
            .collect()
    }

    /// Decode byte-token IDs as UTF-8, replacing malformed byte sequences.
    pub fn decode(&self, token_ids: &[i64]) -> Result<String, DataError> {
        let mut bytes = Vec::with_capacity(token_ids.len());
        for &token_id in token_ids {
            if !(0..BYTE_VOCAB_SIZE as i64).contains(&token_id) {
                return Err(DataError::Config(format!(
                    "byte token ID {token_id} is outside [0, {})",
                    BYTE_VOCAB_SIZE
                )));
            }
            bytes.push(token_id as u8);
        }
        Ok(String::from_utf8_lossy(&bytes).into_owned())
    }
}

/// Tokenizer used by native text training and inference.
///
/// The default byte mode keeps all 256 byte IDs. BPE mode adds deterministic
/// byte-pair merges and keeps those byte IDs as a fallback, so every UTF-8
/// string remains representable without an unknown-token ID.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, Default)]
pub enum TextTokenizer {
    /// Stateless UTF-8 byte encoding.
    #[default]
    Byte,
    /// Byte-level BPE with 256 fallback byte IDs.
    Bpe(BytePairTokenizer),
}

/// A deterministic byte-pair tokenizer. The merge at index `i` creates token
/// ID `256 + i`; merge operands can only refer to earlier IDs.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct BytePairTokenizer {
    merges: Vec<(u32, u32)>,
}

impl TextTokenizer {
    /// Vocabulary size, including the 256 byte fallback tokens.
    pub fn vocab_size(&self) -> usize {
        match self {
            Self::Byte => BYTE_VOCAB_SIZE,
            Self::Bpe(tokenizer) => BYTE_VOCAB_SIZE + tokenizer.merges.len(),
        }
    }

    /// Stable name used by the training CLI.
    pub fn kind(&self) -> &'static str {
        match self {
            Self::Byte => "byte",
            Self::Bpe(_) => "bpe",
        }
    }

    /// Encode UTF-8 text as byte IDs or byte-pair IDs.
    pub fn encode(&self, text: &str) -> Vec<i64> {
        match self {
            Self::Byte => ByteTokenizer.encode(text),
            Self::Bpe(tokenizer) => tokenizer.encode(text),
        }
    }

    /// Decode token IDs to their original bytes without loss.
    ///
    /// The result for generated IDs can be invalid UTF-8, just as arbitrary
    /// sampled byte tokens can be. Callers that require text should validate
    /// the bytes with `String::from_utf8`; inference CLIs can write them as-is.
    pub fn decode_bytes(&self, token_ids: &[i64]) -> Result<Vec<u8>, DataError> {
        match self {
            Self::Byte => {
                let mut bytes = Vec::with_capacity(token_ids.len());
                for &token_id in token_ids {
                    if !(0..BYTE_VOCAB_SIZE as i64).contains(&token_id) {
                        return Err(DataError::Config(format!(
                            "byte token ID {token_id} is outside [0, {})",
                            BYTE_VOCAB_SIZE
                        )));
                    }
                    bytes.push(token_id as u8);
                }
                Ok(bytes)
            }
            Self::Bpe(tokenizer) => tokenizer.decode_bytes(token_ids),
        }
    }

    /// Validate the BPE merge table before using a deserialized tokenizer.
    pub fn validate(&self) -> Result<(), DataError> {
        if let Self::Bpe(tokenizer) = self {
            tokenizer.validate()?;
        }
        Ok(())
    }
}

impl BytePairTokenizer {
    /// Train a byte-pair vocabulary from a bounded sample of text or JSONL.
    ///
    /// Samples up to `sample_bytes` of document text. A linked-sequence pair
    /// counter fits the ordered merges over the bounded sample. Sample size is
    /// capped at 1 MiB and vocabulary size at 32,768 to bound fitting memory.
    /// Plain-text lines are validated in chunks while retaining only the
    /// sampled prefix. Pair-frequency ties select the smallest pair.
    pub fn train_from_paths<P, I>(
        paths: I,
        format: DocumentFormat,
        text_key: &str,
        vocab_size: usize,
        sample_bytes: usize,
    ) -> Result<Self, DataError>
    where
        P: AsRef<Path>,
        I: IntoIterator<Item = P>,
    {
        Self::train_from_paths_with_strategy(
            paths,
            format,
            text_key,
            vocab_size,
            sample_bytes,
            BpeSampleStrategy::Prefix,
        )
    }

    /// Train a byte-pair vocabulary with an explicit bounded corpus sample strategy.
    ///
    /// Reservoir mode scans all records and keeps deterministic document samples,
    /// with at most 1,024 prefixes and a total source-text budget of `sample_bytes`.
    pub fn train_from_paths_with_strategy<P, I>(
        paths: I,
        format: DocumentFormat,
        text_key: &str,
        vocab_size: usize,
        sample_bytes: usize,
        strategy: BpeSampleStrategy,
    ) -> Result<Self, DataError>
    where
        P: AsRef<Path>,
        I: IntoIterator<Item = P>,
    {
        if text_key.is_empty() {
            return Err(DataError::Config("text_key must be non-empty".to_owned()));
        }
        if !(BYTE_VOCAB_SIZE..=MAX_BPE_VOCAB_SIZE).contains(&vocab_size) {
            return Err(DataError::Config(format!(
                "BPE vocabulary size must be between {BYTE_VOCAB_SIZE} and {MAX_BPE_VOCAB_SIZE}"
            )));
        }
        if sample_bytes == 0 || sample_bytes > MAX_BPE_SAMPLE_BYTES {
            return Err(DataError::Config(format!(
                "BPE sample size must be between 1 and {MAX_BPE_SAMPLE_BYTES} bytes"
            )));
        }
        let paths: Vec<PathBuf> = paths
            .into_iter()
            .map(|path| path.as_ref().to_path_buf())
            .collect();
        if paths.is_empty() {
            return Err(DataError::Config(
                "at least one training source is required".into(),
            ));
        }
        let documents = match strategy {
            BpeSampleStrategy::Prefix => {
                collect_bpe_prefix_sample(&paths, format, text_key, sample_bytes)?
            }
            BpeSampleStrategy::Reservoir => {
                collect_bpe_reservoir_sample(&paths, format, text_key, sample_bytes)?
            }
        };
        let sampled_bytes = documents.iter().map(Vec::len).sum::<usize>();
        if documents.is_empty() || sampled_bytes == 0 {
            return Err(DataError::Config(
                "no text was available to fit the BPE tokenizer".into(),
            ));
        }
        let requested_merges = vocab_size - BYTE_VOCAB_SIZE;
        let tokenizer = Self {
            merges: bpe_train::fit(&documents, requested_merges),
        };
        tokenizer.validate()?;
        Ok(tokenizer)
    }

    /// Number of byte-pair merges in this tokenizer.
    pub fn merge_count(&self) -> usize {
        self.merges.len()
    }

    fn encode(&self, text: &str) -> Vec<i64> {
        bpe_fast::encode(text.as_bytes(), &self.merges)
    }

    fn decode_bytes(&self, token_ids: &[i64]) -> Result<Vec<u8>, DataError> {
        let expansion_lengths = self.expansion_lengths()?;
        let vocab_size = BYTE_VOCAB_SIZE + self.merges.len();
        let mut decoded_size = 0usize;
        for &token in token_ids {
            if token < 0 || token as usize >= vocab_size {
                return Err(DataError::Config(format!(
                    "BPE token ID {token} is outside [0, {vocab_size})"
                )));
            }
            let expansion_len = if token < BYTE_VOCAB_SIZE as i64 {
                1
            } else {
                expansion_lengths[token as usize - BYTE_VOCAB_SIZE]
            };
            decoded_size = decoded_size
                .checked_add(expansion_len)
                .ok_or_else(|| DataError::Config("decoded byte length overflows usize".into()))?;
            if decoded_size > MAX_BPE_DECODE_BYTES {
                return Err(DataError::Config(format!(
                    "decoded BPE output exceeds the {MAX_BPE_DECODE_BYTES}-byte safety limit"
                )));
            }
        }
        let mut bytes = Vec::new();
        let mut pending = Vec::new();
        for &token in token_ids {
            pending.push(token as u32);
            while let Some(id) = pending.pop() {
                if id < BYTE_VOCAB_SIZE as u32 {
                    bytes.push(id as u8);
                } else {
                    let (left, right) = self.merges[(id as usize) - BYTE_VOCAB_SIZE];
                    pending.push(right);
                    pending.push(left);
                }
            }
        }
        Ok(bytes)
    }

    fn validate(&self) -> Result<(), DataError> {
        self.expansion_lengths().map(|_| ())
    }

    fn expansion_lengths(&self) -> Result<Vec<usize>, DataError> {
        if BYTE_VOCAB_SIZE + self.merges.len() > MAX_BPE_VOCAB_SIZE {
            return Err(DataError::Config(format!(
                "BPE vocabulary exceeds the maximum size {MAX_BPE_VOCAB_SIZE}"
            )));
        }
        let mut lengths: Vec<usize> = Vec::with_capacity(self.merges.len());
        for (index, &(left, right)) in self.merges.iter().enumerate() {
            let next_id = (BYTE_VOCAB_SIZE + index) as u32;
            if left >= next_id || right >= next_id {
                return Err(DataError::Config(format!(
                    "BPE merge {index} refers to a token that has not been defined"
                )));
            }
            let left_len = if left < BYTE_VOCAB_SIZE as u32 {
                1
            } else {
                lengths[(left as usize) - BYTE_VOCAB_SIZE]
            };
            let right_len = if right < BYTE_VOCAB_SIZE as u32 {
                1
            } else {
                lengths[(right as usize) - BYTE_VOCAB_SIZE]
            };
            let expansion_len = left_len.checked_add(right_len).ok_or_else(|| {
                DataError::Config(format!(
                    "BPE merge {index} expansion length overflows usize"
                ))
            })?;
            if expansion_len > MAX_BPE_SAMPLE_BYTES {
                return Err(DataError::Config(format!(
                    "BPE merge {index} expands beyond the {MAX_BPE_SAMPLE_BYTES}-byte token safety limit"
                )));
            }
            lengths.push(expansion_len);
        }
        Ok(lengths)
    }
}

/// How input files are interpreted.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum DocumentFormat {
    /// Infer JSONL from a `.jsonl` suffix; treat other files as line-oriented text.
    Auto,
    /// Each non-empty line is one document.
    Text,
    /// Each non-empty line is a JSON object containing a string document field.
    Jsonl,
}

/// Options for building fixed-width batches from local text files.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct BatchConfig {
    /// Maximum number of document windows in a batch.
    pub batch_size: usize,
    /// Tokens per window, including the token being predicted at the next position.
    pub seq_len: usize,
    /// Input interpretation; defaults to suffix-based detection.
    pub file_format: DocumentFormat,
    /// Top-level text field when reading JSONL; defaults to `text`.
    pub text_key: String,
    /// Value written into masked padding positions. It is ignored by the LM mask.
    pub pad_token_id: i64,
    /// Drop a final batch with fewer than `batch_size` windows.
    pub drop_last: bool,
}

impl BatchConfig {
    /// Build a config with automatic file-format detection and zero padding.
    pub fn new(batch_size: usize, seq_len: usize) -> Result<Self, DataError> {
        validate_batch_dimensions(batch_size, seq_len)?;
        Ok(Self {
            batch_size,
            seq_len,
            file_format: DocumentFormat::Auto,
            text_key: "text".to_owned(),
            pad_token_id: 0,
            drop_last: false,
        })
    }
}

/// Errors produced while opening or streaming local training data.
#[derive(Debug)]
pub enum DataError {
    /// Invalid batch or tokenizer configuration.
    Config(String),
    /// File access or UTF-8 decoding error, with the path that failed.
    Io { path: PathBuf, source: io::Error },
    /// Malformed JSONL record, including file path and one-based line number.
    Record {
        path: PathBuf,
        line: usize,
        message: String,
    },
    /// Construction error returned by the existing CRA mask or token-batch API.
    Batch(CraError),
}

impl fmt::Display for DataError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Config(message) => formatter.write_str(message),
            Self::Io { path, source } => write!(formatter, "{}: {source}", path.display()),
            Self::Record {
                path,
                line,
                message,
            } => write!(formatter, "{}:{line}: {message}", path.display()),
            Self::Batch(error) => write!(formatter, "failed to construct token batch: {error}"),
        }
    }
}

impl StdError for DataError {
    fn source(&self) -> Option<&(dyn StdError + 'static)> {
        match self {
            Self::Io { source, .. } => Some(source),
            Self::Batch(error) => Some(error),
            Self::Config(_) | Self::Record { .. } => None,
        }
    }
}

impl From<CraError> for DataError {
    fn from(error: CraError) -> Self {
        Self::Batch(error)
    }
}

/// Lazy iterator yielding `TokenBatch` values from text or JSONL sources.
///
/// Plain-text byte tokenizers and long BPE documents are scanned and windowed
/// directly from the file. JSONL records are validated in full, then the last
/// selected text field is decoded into a private temporary spool and windowed
/// with bounded memory. Long JSONL spool state is reconstructed from the
/// validated source record when resuming a cursor; it is never embedded in the
/// cursor. Short BPE documents use the bounded heap encoder. The entire corpus
/// is never loaded. The sequence mask is `true` for document tokens and
/// `false` for padding.
pub struct LmBatchStream {
    paths: Vec<PathBuf>,
    next_path: usize,
    reader: Option<BufReader<File>>,
    current_path: Option<PathBuf>,
    current_format: DocumentFormat,
    line_number: usize,
    config: BatchConfig,
    tokenizer: TextTokenizer,
    source_stamps: Vec<Option<SourceStamp>>,
    document_ids: Vec<i64>,
    next_window: usize,
    yielded_batches: u64,
    exhausted: bool,
    streaming_text: Option<StreamingTextDocument>,
    streaming_jsonl: Option<StreamingJsonlDocument>,
    jsonl_spool: Option<jsonl_stream::TemporarySpool>,
    streaming_tokens: Vec<i64>,
    bpe_pending_tokens: Vec<Option<u32>>,
    bpe_mode: Option<bpe_sparse::BpeStreamMode>,
    bpe_sparse: Option<bpe_sparse::SparseTransducer>,
    bpe_flush_rank: Option<usize>,
    bpe_input_buffer: Vec<u8>,
    bpe_input_offset: usize,
    legacy_cursor_document: bool,
}

/// Byte offsets for the active text document. The payload end excludes the
/// line terminator and trailing CR bytes, matching the former line reader.
#[derive(Debug, Clone, Serialize, Deserialize)]
struct StreamingTextDocument {
    start: u64,
    payload_end: u64,
    after_line: u64,
}

/// JSONL documents use a decoded temporary spool while the source reader
/// remains parked after the fully validated physical record.
#[derive(Debug, Clone, Serialize, Deserialize)]
struct StreamingJsonlDocument {
    start: u64,
    end: u64,
    after_line: u64,
    decoded_len: u64,
    spool_offset: u64,
}

enum StreamingWindow {
    Window(Vec<i64>),
    Legacy,
    End,
}

/// Exact stream position for resuming between yielded batches.
///
/// Cursor files bind the position to the ordered input paths, their size and
/// modification timestamp, and every batching option. These checks detect
/// ordinary corpus edits and accidental configuration drift before resuming.
/// Keep the input files immutable while a run is active. Version 2 cursors
/// store byte-text window state, version 3 adds per-rank BPE transducer state,
/// version 4 adds resumable JSONL spool positions, and version 5 adds an
/// explicit long-document BPE engine and a resumable sparse
/// event stack. Older active BPE documents continue with their original rank
/// transducer until that document ends.
#[derive(Debug, Clone, Deserialize)]
pub struct LmBatchCursor {
    version: u32,
    /// Underlying streaming cursor version when `version == 6` wraps it in
    /// shuffle state. This preserves legacy BPE continuation semantics.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    source_version: Option<u32>,
    paths: Vec<PathBuf>,
    source_stamps: Vec<SourceStamp>,
    config: BatchConfig,
    #[serde(default)]
    tokenizer: TextTokenizer,
    next_path: usize,
    current_path_index: Option<usize>,
    current_format: DocumentFormat,
    line_number: u64,
    reader_offset: Option<u64>,
    document_ids: Vec<i64>,
    next_window: usize,
    yielded_batches: u64,
    exhausted: bool,
    #[serde(default)]
    streaming_text: Option<StreamingTextDocument>,
    #[serde(default)]
    streaming_jsonl: Option<StreamingJsonlDocument>,
    #[serde(default)]
    streaming_tokens: Vec<i64>,
    #[serde(default)]
    bpe_pending_tokens: Vec<Option<u32>>,
    #[serde(default)]
    #[serde(skip_serializing_if = "Option::is_none")]
    bpe_mode: Option<bpe_sparse::BpeStreamMode>,
    #[serde(default)]
    #[serde(skip_serializing_if = "Vec::is_empty")]
    bpe_work_stack: Vec<bpe_sparse::BpeWorkItem>,
    #[serde(default)]
    bpe_flush_rank: Option<usize>,
    #[serde(default)]
    bpe_input_pending: Vec<u8>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    shuffle: Option<shuffle::BatchShuffleCursor>,
}

impl Serialize for LmBatchCursor {
    fn serialize<S>(&self, serializer: S) -> std::result::Result<S::Ok, S::Error>
    where
        S: Serializer,
    {
        let mut state = serializer
            .serialize_struct("LmBatchCursor", cursor_serialized_field_count(self, true))?;
        serialize_cursor_fields(&mut state, self, true)?;
        state.end()
    }
}

fn serialize_cursor_fields<T>(
    state: &mut T,
    cursor: &LmBatchCursor,
    include_shuffle: bool,
) -> std::result::Result<(), T::Error>
where
    T: SerializeStruct,
{
    state.serialize_field("version", &cursor.version)?;
    if let Some(value) = &cursor.source_version {
        state.serialize_field("source_version", value)?;
    }
    state.serialize_field("paths", &cursor.paths)?;
    state.serialize_field("source_stamps", &cursor.source_stamps)?;
    state.serialize_field("config", &cursor.config)?;
    state.serialize_field("tokenizer", &cursor.tokenizer)?;
    state.serialize_field("next_path", &cursor.next_path)?;
    state.serialize_field("current_path_index", &cursor.current_path_index)?;
    state.serialize_field("current_format", &cursor.current_format)?;
    state.serialize_field("line_number", &cursor.line_number)?;
    state.serialize_field("reader_offset", &cursor.reader_offset)?;
    state.serialize_field("document_ids", &cursor.document_ids)?;
    state.serialize_field("next_window", &cursor.next_window)?;
    state.serialize_field("yielded_batches", &cursor.yielded_batches)?;
    state.serialize_field("exhausted", &cursor.exhausted)?;
    state.serialize_field("streaming_text", &cursor.streaming_text)?;
    state.serialize_field("streaming_jsonl", &cursor.streaming_jsonl)?;
    state.serialize_field("streaming_tokens", &cursor.streaming_tokens)?;
    state.serialize_field("bpe_pending_tokens", &cursor.bpe_pending_tokens)?;
    if let Some(value) = &cursor.bpe_mode {
        state.serialize_field("bpe_mode", value)?;
    }
    if !cursor.bpe_work_stack.is_empty() {
        state.serialize_field("bpe_work_stack", &cursor.bpe_work_stack)?;
    }
    state.serialize_field("bpe_flush_rank", &cursor.bpe_flush_rank)?;
    state.serialize_field("bpe_input_pending", &cursor.bpe_input_pending)?;
    if include_shuffle {
        if let Some(value) = &cursor.shuffle {
            state.serialize_field("shuffle", value)?;
        }
    }
    Ok(())
}

fn cursor_serialized_field_count(cursor: &LmBatchCursor, include_shuffle: bool) -> usize {
    let mut count = 24;
    if cursor.source_version.is_none() {
        count -= 1;
    }
    if cursor.bpe_mode.is_none() {
        count -= 1;
    }
    if cursor.bpe_work_stack.is_empty() {
        count -= 1;
    }
    if !include_shuffle || cursor.shuffle.is_none() {
        count -= 1;
    }
    count
}

struct CursorWithoutShuffle<'a>(&'a LmBatchCursor);

impl Serialize for CursorWithoutShuffle<'_> {
    fn serialize<S>(&self, serializer: S) -> std::result::Result<S::Ok, S::Error>
    where
        S: Serializer,
    {
        let mut state = serializer.serialize_struct(
            "LmBatchCursor",
            cursor_serialized_field_count(self.0, false),
        )?;
        serialize_cursor_fields(&mut state, self.0, false)?;
        state.end()
    }
}

fn write_streaming_cursor_json<W: Write>(
    writer: &mut W,
    cursor: &LmBatchCursor,
) -> std::result::Result<(), serde_json::Error> {
    let mut trimmed = TrimClosingBrace::new(writer);
    serde_json::to_writer(&mut trimmed, &CursorWithoutShuffle(cursor))?;
    let (writer, closing) = trimmed.into_parts();
    if closing != Some(b'}') {
        return Err(serde_json::Error::io(io::Error::new(
            io::ErrorKind::InvalidData,
            "serialized cursor object is missing its closing brace",
        )));
    }
    match &cursor.shuffle {
        Some(shuffle) => {
            writer
                .write_all(b",\"shuffle\":")
                .map_err(serde_json::Error::io)?;
            shuffle
                .write_streaming_json(writer)
                .map_err(serde_json::Error::io)?;
        }
        None => {}
    }
    writer.write_all(b"}").map_err(serde_json::Error::io)
}

struct TrimClosingBrace<W> {
    inner: W,
    pending: Option<u8>,
}

impl<W> TrimClosingBrace<W> {
    fn new(inner: W) -> Self {
        Self {
            inner,
            pending: None,
        }
    }

    fn into_parts(self) -> (W, Option<u8>) {
        (self.inner, self.pending)
    }
}

impl<W: Write> Write for TrimClosingBrace<W> {
    fn write(&mut self, bytes: &[u8]) -> io::Result<usize> {
        if bytes.is_empty() {
            return Ok(0);
        }
        if let Some(pending) = self.pending.take() {
            self.inner.write_all(&[pending])?;
        }
        if bytes.len() == 1 {
            self.pending = Some(bytes[0]);
            return Ok(1);
        }
        self.inner.write_all(&bytes[..bytes.len() - 1])?;
        self.pending = bytes.last().copied();
        Ok(bytes.len())
    }

    fn flush(&mut self) -> io::Result<()> {
        if let Some(pending) = self.pending.take() {
            self.inner.write_all(&[pending])?;
        }
        self.inner.flush()
    }
}

/// A validated, two-pass serialization plan used when a run checkpoint writes
/// a cursor directly into its checksummed output stream.
pub(crate) struct LmBatchCursorWrite<'a> {
    cursor: &'a LmBatchCursor,
    payload_len: u64,
    payload_checksum: u64,
    encoded_len: u64,
}

impl LmBatchCursorWrite<'_> {
    pub(crate) fn encoded_len(&self) -> u64 {
        self.encoded_len
    }

    pub(crate) fn write_to<W: Write>(&self, writer: &mut W) -> Result<u64, DataError> {
        writer
            .write_all(LmBatchCursor::MAGIC)
            .map_err(cursor_write_error)?;
        writer
            .write_all(&self.payload_checksum.to_le_bytes())
            .map_err(cursor_write_error)?;

        let buffered = io::BufWriter::with_capacity(64 * 1024, writer);
        let mut payload = CursorPayloadWriter::new(buffered);
        write_streaming_cursor_json(&mut payload, self.cursor)
            .map_err(|error| DataError::Config(format!("cannot encode data cursor: {error}")))?;
        let (mut buffered, checksum, length) = payload.into_parts();
        if length != self.payload_len || checksum != self.payload_checksum {
            return Err(DataError::Config(
                "data cursor changed while writing its checkpoint representation".into(),
            ));
        }
        buffered.flush().map_err(cursor_write_error)?;
        Ok(self.encoded_len)
    }
}

struct CursorPayloadWriter<W> {
    inner: W,
    checksum: u64,
    length: u64,
}

struct CursorPayloadReader<R> {
    inner: R,
    checksum: u64,
    bytes: u64,
}

impl<R> CursorPayloadReader<R> {
    fn new(inner: R) -> Self {
        Self {
            inner,
            checksum: 0xcbf2_9ce4_8422_2325,
            bytes: 0,
        }
    }
}

impl<R: Read> Read for CursorPayloadReader<R> {
    fn read(&mut self, buffer: &mut [u8]) -> io::Result<usize> {
        let count = self.inner.read(buffer)?;
        self.bytes = self
            .bytes
            .checked_add(count as u64)
            .ok_or_else(|| io::Error::other("data cursor payload exceeds u64"))?;
        for byte in &buffer[..count] {
            self.checksum ^= u64::from(*byte);
            self.checksum = self.checksum.wrapping_mul(0x0000_0100_0000_01b3);
        }
        Ok(count)
    }
}

impl<W> CursorPayloadWriter<W> {
    fn new(inner: W) -> Self {
        Self {
            inner,
            checksum: 0xcbf2_9ce4_8422_2325,
            length: 0,
        }
    }

    fn into_parts(self) -> (W, u64, u64) {
        (self.inner, self.checksum, self.length)
    }
}

impl<W: Write> Write for CursorPayloadWriter<W> {
    fn write(&mut self, bytes: &[u8]) -> io::Result<usize> {
        let written = self.inner.write(bytes)?;
        self.length = self
            .length
            .checked_add(written as u64)
            .ok_or_else(|| io::Error::other("data cursor payload exceeds u64"))?;
        for byte in &bytes[..written] {
            self.checksum ^= u64::from(*byte);
            self.checksum = self.checksum.wrapping_mul(0x0000_0100_0000_01b3);
        }
        Ok(written)
    }

    fn flush(&mut self) -> io::Result<()> {
        self.inner.flush()
    }
}

fn cursor_write_error(error: io::Error) -> DataError {
    DataError::Config(format!("cannot write data cursor: {error}"))
}

fn cursor_read_error(error: io::Error) -> DataError {
    DataError::Config(format!("cannot read data cursor: {error}"))
}

fn cursor_header_read_error(error: io::Error) -> DataError {
    if error.kind() == io::ErrorKind::UnexpectedEof {
        DataError::Config("data cursor is truncated".to_owned())
    } else {
        cursor_read_error(error)
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
struct SourceStamp {
    length: u64,
    modified_seconds: u64,
    modified_nanos: u32,
}

impl LmBatchStream {
    /// Create a lazy stream over one or more paths.
    ///
    /// Paths are opened only as iteration reaches them. Each input must be a
    /// regular UTF-8 text or JSONL file. In `Auto` mode only the `.jsonl`
    /// suffix selects JSONL.
    pub fn from_paths<P, I>(paths: I, config: BatchConfig) -> Result<Self, DataError>
    where
        P: AsRef<Path>,
        I: IntoIterator<Item = P>,
    {
        Self::from_paths_with_tokenizer(paths, config, TextTokenizer::default())
    }

    /// Create a lazy stream using a saved byte or BPE tokenizer.
    pub fn from_paths_with_tokenizer<P, I>(
        paths: I,
        config: BatchConfig,
        tokenizer: TextTokenizer,
    ) -> Result<Self, DataError>
    where
        P: AsRef<Path>,
        I: IntoIterator<Item = P>,
    {
        validate_batch_dimensions(config.batch_size, config.seq_len)?;
        tokenizer.validate()?;
        if config.text_key.is_empty() {
            return Err(DataError::Config(
                "text_key must be a non-empty string".to_owned(),
            ));
        }
        let paths: Vec<PathBuf> = paths
            .into_iter()
            .map(|path| path.as_ref().to_path_buf())
            .collect();
        if paths.is_empty() {
            return Err(DataError::Config(
                "at least one text source is required".to_owned(),
            ));
        }
        let source_stamps = vec![None; paths.len()];
        Ok(Self {
            paths,
            next_path: 0,
            reader: None,
            current_path: None,
            current_format: DocumentFormat::Auto,
            line_number: 0,
            config,
            tokenizer,
            source_stamps,
            document_ids: Vec::new(),
            next_window: 0,
            yielded_batches: 0,
            exhausted: false,
            streaming_text: None,
            streaming_jsonl: None,
            jsonl_spool: None,
            streaming_tokens: Vec::new(),
            bpe_pending_tokens: Vec::new(),
            bpe_mode: None,
            bpe_sparse: None,
            bpe_flush_rank: None,
            bpe_input_buffer: Vec::new(),
            bpe_input_offset: 0,
            legacy_cursor_document: false,
        })
    }

    /// Snapshot the exact position after the most recently yielded batch.
    ///
    /// Source file sizes and modification times are checked against those
    /// observed when each file was first opened. Unopened files are pinned to
    /// their current metadata in this cursor.
    pub fn cursor(&mut self) -> Result<LmBatchCursor, DataError> {
        let mut source_stamps = Vec::with_capacity(self.paths.len());
        for (index, path) in self.paths.iter().enumerate() {
            let stamp = source_stamp(path)?;
            if let Some(expected) = &self.source_stamps[index] {
                if expected != &stamp {
                    return Err(DataError::Config(format!(
                        "training source changed during the run: {}",
                        path.display()
                    )));
                }
            } else {
                self.source_stamps[index] = Some(stamp.clone());
            }
            source_stamps.push(stamp);
        }
        let current_path_index = match self.current_path.as_ref() {
            Some(current) => {
                let index = self.next_path.checked_sub(1).ok_or_else(|| {
                    DataError::Config("active reader has no preceding path index".to_owned())
                })?;
                if self.paths.get(index) != Some(current) {
                    return Err(DataError::Config(
                        "active reader path does not match stream position".to_owned(),
                    ));
                }
                Some(index)
            }
            None => None,
        };
        let reader_offset = match (&mut self.reader, &self.current_path) {
            (Some(reader), Some(path)) => {
                if let Some(document) = &self.streaming_jsonl {
                    Some(document.after_line)
                } else {
                    Some(reader.stream_position().map_err(|source| DataError::Io {
                        path: path.clone(),
                        source,
                    })?)
                }
            }
            (None, None) => None,
            _ => {
                return Err(DataError::Config(
                    "inconsistent stream reader state".to_owned(),
                ));
            }
        };
        let mut streaming_jsonl = self.streaming_jsonl.clone();
        if let Some(document) = streaming_jsonl.as_mut() {
            if self.jsonl_spool.is_none() {
                return Err(DataError::Config(
                    "active JSONL document has no temporary spool".to_owned(),
                ));
            }
            let reader = self.reader.as_mut().ok_or_else(|| {
                DataError::Config("active JSONL document has no reader".to_owned())
            })?;
            document.spool_offset = reader.stream_position().map_err(|source| DataError::Io {
                path: self
                    .current_path
                    .clone()
                    .expect("active JSONL document has a source path"),
                source,
            })?;
        } else if self.jsonl_spool.is_some() {
            return Err(DataError::Config(
                "temporary JSONL spool has no active document".to_owned(),
            ));
        }
        let bpe_pending_tokens = self
            .bpe_sparse
            .as_ref()
            .map(|transducer| transducer.pending_tokens().to_vec())
            .unwrap_or_else(|| self.bpe_pending_tokens.clone());
        let bpe_work_stack = self
            .bpe_sparse
            .as_ref()
            .map(|transducer| transducer.work_stack().to_vec())
            .unwrap_or_default();
        let sparse_mode = self.bpe_sparse.is_some();
        Ok(LmBatchCursor {
            version: if sparse_mode { 5 } else { 4 },
            source_version: None,
            paths: self.paths.clone(),
            source_stamps,
            config: self.config.clone(),
            tokenizer: self.tokenizer.clone(),
            next_path: self.next_path,
            current_path_index,
            current_format: self.current_format,
            line_number: self.line_number as u64,
            reader_offset,
            document_ids: self.document_ids.clone(),
            next_window: self.next_window,
            yielded_batches: self.yielded_batches,
            exhausted: self.exhausted,
            streaming_text: self.streaming_text.clone(),
            streaming_jsonl,
            streaming_tokens: self.streaming_tokens.clone(),
            bpe_pending_tokens,
            bpe_mode: sparse_mode.then_some(bpe_sparse::BpeStreamMode::SparseV1),
            bpe_work_stack,
            bpe_flush_rank: self.bpe_flush_rank,
            bpe_input_pending: self.bpe_input_buffer[self.bpe_input_offset..].to_vec(),
            shuffle: None,
        })
    }

    /// Restore a stream from a cursor after validating its sources and config.
    pub fn from_cursor(cursor: LmBatchCursor) -> Result<Self, DataError> {
        if !matches!(cursor.version, 1 | 2 | 3 | 4 | 5 | 6) {
            return Err(DataError::Config(format!(
                "unsupported data cursor version {}",
                cursor.version
            )));
        }
        if cursor.version == 6 || cursor.shuffle.is_some() || cursor.source_version.is_some() {
            return Err(DataError::Config(
                "shuffle cursor must be resumed through TrainingBatchStream".to_owned(),
            ));
        }
        validate_batch_dimensions(cursor.config.batch_size, cursor.config.seq_len)?;
        if cursor.config.text_key.is_empty() {
            return Err(DataError::Config(
                "text_key must be a non-empty string".to_owned(),
            ));
        }
        cursor.tokenizer.validate()?;
        if cursor.paths.is_empty()
            || cursor.paths.len() != cursor.source_stamps.len()
            || cursor.next_path > cursor.paths.len()
            || cursor.reader_offset.is_some() != cursor.current_path_index.is_some()
        {
            return Err(DataError::Config("invalid data cursor state".to_owned()));
        }
        if cursor.current_path_index.is_some_and(|index| {
            index >= cursor.paths.len() || index.checked_add(1) != Some(cursor.next_path)
        }) {
            return Err(DataError::Config(
                "invalid active file index in data cursor".to_owned(),
            ));
        }
        for (path, expected) in cursor.paths.iter().zip(&cursor.source_stamps) {
            if source_stamp(path)? != *expected {
                return Err(DataError::Config(format!(
                    "training source no longer matches the saved cursor: {}",
                    path.display()
                )));
            }
        }
        if let (Some(index), Some(offset)) = (cursor.current_path_index, cursor.reader_offset) {
            if offset > cursor.source_stamps[index].length {
                return Err(DataError::Config(
                    "data cursor reader offset exceeds its source length".to_owned(),
                ));
            }
        }
        if cursor
            .document_ids
            .iter()
            .any(|id| !(0..cursor.tokenizer.vocab_size() as i64).contains(id))
        {
            return Err(DataError::Config(
                "data cursor contains a token outside its saved tokenizer vocabulary".to_owned(),
            ));
        }
        if cursor.document_ids.is_empty() && cursor.next_window != 0 {
            return Err(DataError::Config(
                "data cursor has a window offset without a saved document".to_owned(),
            ));
        }
        if !cursor.document_ids.is_empty() {
            let stride = cursor.config.seq_len - 1;
            let final_start = ((cursor.document_ids.len().saturating_sub(2)) / stride) * stride;
            let maximum_next = final_start.saturating_add(stride);
            if cursor.next_window % stride != 0
                || cursor.next_window > maximum_next
                || cursor.current_path_index.is_none() && !cursor.exhausted
                || cursor.document_ids.len() < 2 && (!cursor.exhausted || cursor.next_window != 0)
            {
                return Err(DataError::Config(
                    "invalid saved-document window state in data cursor".to_owned(),
                ));
            }
        }
        if cursor.version < 2
            && (cursor.streaming_text.is_some() || !cursor.streaming_tokens.is_empty())
        {
            return Err(DataError::Config(
                "legacy data cursor contains newer streaming state".to_owned(),
            ));
        }
        if cursor.version < 3
            && (!cursor.bpe_pending_tokens.is_empty()
                || cursor.bpe_flush_rank.is_some()
                || !cursor.bpe_input_pending.is_empty())
        {
            return Err(DataError::Config(
                "legacy data cursor contains version 3 BPE state".to_owned(),
            ));
        }
        if cursor.version < 4 && cursor.streaming_jsonl.is_some() {
            return Err(DataError::Config(
                "legacy data cursor contains version 4 JSONL spool state".to_owned(),
            ));
        }
        let active_bpe_stream = matches!(cursor.tokenizer, TextTokenizer::Bpe(_))
            && (cursor.streaming_text.is_some() || cursor.streaming_jsonl.is_some());
        if cursor.version < 5 {
            if cursor.bpe_mode.is_some() || !cursor.bpe_work_stack.is_empty() {
                return Err(DataError::Config(
                    "legacy data cursor contains version 5 BPE state".to_owned(),
                ));
            }
        } else {
            if !active_bpe_stream || cursor.bpe_mode != Some(bpe_sparse::BpeStreamMode::SparseV1) {
                return Err(DataError::Config(
                    "version 5 cursor must declare an active sparse BPE stream".to_owned(),
                ));
            }
            if !valid_sparse_bpe_cursor_state(&cursor) {
                return Err(DataError::Config(
                    "invalid version 5 sparse BPE continuation state".to_owned(),
                ));
            }
        }
        if let Some(document) = &cursor.streaming_text {
            let Some(index) = cursor.current_path_index else {
                return Err(DataError::Config(
                    "streaming text cursor has no active source".to_owned(),
                ));
            };
            let is_byte = matches!(cursor.tokenizer, TextTokenizer::Byte);
            let is_bpe = matches!(cursor.tokenizer, TextTokenizer::Bpe(_));
            let bpe_merge_count = match &cursor.tokenizer {
                TextTokenizer::Byte => 0,
                TextTokenizer::Bpe(tokenizer) => tokenizer.merges.len(),
            };
            if cursor.version < 2
                || cursor.current_format != DocumentFormat::Text
                || document.start > document.payload_end
                || document.payload_end > document.after_line
                || document.after_line > cursor.source_stamps[index].length
                || !cursor.document_ids.is_empty()
                || cursor.next_window != 0
                || cursor.streaming_tokens.len() > cursor.config.seq_len
                || cursor
                    .streaming_tokens
                    .iter()
                    .any(|id| !(0..cursor.tokenizer.vocab_size() as i64).contains(id))
                || is_byte
                    && (!cursor.bpe_pending_tokens.is_empty()
                        || cursor.bpe_mode.is_some()
                        || !cursor.bpe_work_stack.is_empty()
                        || cursor.bpe_flush_rank.is_some()
                        || !cursor.bpe_input_pending.is_empty())
                || is_bpe && !valid_bpe_cursor_ranks(&cursor, bpe_merge_count)
                || cursor.bpe_input_pending.len() > BPE_STREAM_CHUNK_BYTES
                || cursor.bpe_flush_rank.is_some() && !cursor.bpe_input_pending.is_empty()
            {
                return Err(DataError::Config(
                    "invalid streaming text cursor state".to_owned(),
                ));
            }
            let offset = cursor.reader_offset.ok_or_else(|| {
                DataError::Config("streaming text cursor has no reader offset".to_owned())
            })?;
            let byte_cursor_valid = if is_byte {
                let first_window_end = document
                    .start
                    .checked_add(cursor.config.seq_len as u64)
                    .ok_or_else(|| {
                        DataError::Config("streaming cursor offset overflows".to_owned())
                    })?;
                let stride = (cursor.config.seq_len - 1) as u64;
                cursor.streaming_tokens.len() == 1
                    && offset >= first_window_end
                    && offset <= document.payload_end
                    && (offset - first_window_end) % stride == 0
            } else {
                cursor.version >= 3
                    && offset >= document.start
                    && offset <= document.payload_end
                    && cursor.bpe_flush_rank.is_none_or(|rank| {
                        rank <= bpe_merge_count && offset == document.payload_end
                    })
            };
            if !byte_cursor_valid {
                return Err(DataError::Config(
                    "streaming text cursor reader offset does not match its next window".to_owned(),
                ));
            }
        } else if cursor.streaming_jsonl.is_none()
            && (!cursor.streaming_tokens.is_empty()
                || !cursor.bpe_pending_tokens.is_empty()
                || cursor.bpe_mode.is_some()
                || !cursor.bpe_work_stack.is_empty()
                || cursor.bpe_flush_rank.is_some()
                || !cursor.bpe_input_pending.is_empty())
        {
            return Err(DataError::Config(
                "streaming text tokens have no active document".to_owned(),
            ));
        }
        if let Some(document) = &cursor.streaming_jsonl {
            let Some(index) = cursor.current_path_index else {
                return Err(DataError::Config(
                    "streaming JSONL cursor has no active source".to_owned(),
                ));
            };
            let is_byte = matches!(cursor.tokenizer, TextTokenizer::Byte);
            let merge_count = match &cursor.tokenizer {
                TextTokenizer::Byte => 0,
                TextTokenizer::Bpe(tokenizer) => tokenizer.merges.len(),
            };
            if cursor.version < 4
                || cursor.current_format != DocumentFormat::Jsonl
                || cursor.streaming_text.is_some()
                || document.start > document.end
                || document.end > document.after_line
                || document.after_line > cursor.source_stamps[index].length
                || document.decoded_len == 0
                || document.spool_offset > document.decoded_len
                || cursor.reader_offset != Some(document.after_line)
                || !cursor.document_ids.is_empty()
                || cursor.next_window != 0
                || cursor.streaming_tokens.len() > cursor.config.seq_len
                || cursor
                    .streaming_tokens
                    .iter()
                    .any(|id| !(0..cursor.tokenizer.vocab_size() as i64).contains(id))
                || is_byte
                    && (!cursor.bpe_pending_tokens.is_empty()
                        || cursor.bpe_mode.is_some()
                        || !cursor.bpe_work_stack.is_empty()
                        || cursor.bpe_flush_rank.is_some()
                        || !cursor.bpe_input_pending.is_empty())
                || !is_byte && !valid_bpe_cursor_ranks(&cursor, merge_count)
                || cursor.bpe_input_pending.len() > BPE_STREAM_CHUNK_BYTES
                || is_byte
                    && (cursor.streaming_tokens.len() != 1
                        || document.spool_offset < cursor.config.seq_len as u64
                        || (document.spool_offset - cursor.config.seq_len as u64)
                            % (cursor.config.seq_len - 1) as u64
                            != 0)
                || !is_byte
                    && cursor.bpe_flush_rank.is_some()
                    && (document.spool_offset != document.decoded_len
                        || !cursor.bpe_input_pending.is_empty())
            {
                return Err(DataError::Config(
                    "invalid streaming JSONL cursor state".to_owned(),
                ));
            }
        } else if cursor.current_format == DocumentFormat::Jsonl
            && (!cursor.streaming_tokens.is_empty()
                || !cursor.bpe_pending_tokens.is_empty()
                || cursor.bpe_mode.is_some()
                || !cursor.bpe_work_stack.is_empty()
                || cursor.bpe_flush_rank.is_some()
                || !cursor.bpe_input_pending.is_empty())
        {
            return Err(DataError::Config(
                "streaming JSONL tokens have no active document".to_owned(),
            ));
        }
        let mut jsonl_spool = None;
        let mut reader = match (cursor.current_path_index, cursor.reader_offset) {
            (Some(index), Some(offset)) => {
                if cursor.current_format == DocumentFormat::Auto {
                    return Err(DataError::Config(
                        "active data cursor has unresolved file format".to_owned(),
                    ));
                }
                let path = &cursor.paths[index];
                let mut reader =
                    BufReader::new(File::open(path).map_err(|source| DataError::Io {
                        path: path.clone(),
                        source,
                    })?);
                if let Some(document) = cursor
                    .streaming_text
                    .as_ref()
                    .filter(|_| matches!(cursor.tokenizer, TextTokenizer::Bpe(_)))
                {
                    let pending_len = cursor.bpe_input_pending.len() as u64;
                    let pending_start = offset.checked_sub(pending_len).ok_or_else(|| {
                        DataError::Config(
                            "BPE cursor input suffix precedes its document".to_owned(),
                        )
                    })?;
                    if pending_start < document.start || offset > document.payload_end {
                        return Err(DataError::Config(
                            "BPE cursor input suffix is outside its document".to_owned(),
                        ));
                    }
                    reader
                        .seek(SeekFrom::Start(pending_start))
                        .map_err(|source| DataError::Io {
                            path: path.clone(),
                            source,
                        })?;
                    let mut actual_pending = vec![0; cursor.bpe_input_pending.len()];
                    reader
                        .read_exact(&mut actual_pending)
                        .map_err(|source| DataError::Io {
                            path: path.clone(),
                            source,
                        })?;
                    if actual_pending != cursor.bpe_input_pending {
                        return Err(DataError::Config(
                            "BPE cursor input suffix does not match its source".to_owned(),
                        ));
                    }
                }
                if let Some(document) = cursor.streaming_jsonl.as_ref() {
                    reader
                        .seek(SeekFrom::Start(document.start))
                        .map_err(|source| DataError::Io {
                            path: path.clone(),
                            source,
                        })?;
                    let line_number = usize::try_from(cursor.line_number).map_err(|_| {
                        DataError::Config("data cursor line number exceeds usize".to_owned())
                    })?;
                    let mut rebuilt = jsonl_stream::read_text_spool_line(
                        &mut reader,
                        path,
                        &cursor.config.text_key,
                        line_number,
                    )?
                    .ok_or_else(|| {
                        DataError::Config(
                            "JSONL cursor record no longer exists in its source".to_owned(),
                        )
                    })?;
                    if rebuilt.start != document.start
                        || rebuilt.end != document.end
                        || rebuilt.after_line != document.after_line
                        || rebuilt.decoded_len != document.decoded_len
                        || rebuilt.text_all_whitespace
                    {
                        return Err(DataError::Config(
                            "JSONL cursor record does not match its source".to_owned(),
                        ));
                    }
                    let spool_file = rebuilt
                        .spool
                        .file
                        .as_mut()
                        .expect("rebuilt JSONL spool file is open");
                    if matches!(cursor.tokenizer, TextTokenizer::Bpe(_)) {
                        let pending_len = cursor.bpe_input_pending.len() as u64;
                        let pending_start = document
                            .spool_offset
                            .checked_sub(pending_len)
                            .ok_or_else(|| {
                                DataError::Config(
                                    "JSONL BPE cursor suffix precedes its spool".to_owned(),
                                )
                            })?;
                        spool_file
                            .seek(SeekFrom::Start(pending_start))
                            .map_err(|source| DataError::Io {
                                path: path.clone(),
                                source,
                            })?;
                        let mut actual_pending = vec![0; cursor.bpe_input_pending.len()];
                        spool_file
                            .read_exact(&mut actual_pending)
                            .map_err(|source| DataError::Io {
                                path: path.clone(),
                                source,
                            })?;
                        if actual_pending != cursor.bpe_input_pending {
                            return Err(DataError::Config(
                                "JSONL BPE cursor suffix does not match its source".to_owned(),
                            ));
                        }
                    }
                    spool_file
                        .seek(SeekFrom::Start(document.spool_offset))
                        .map_err(|source| DataError::Io {
                            path: path.clone(),
                            source,
                        })?;
                    let cloned = spool_file.try_clone().map_err(|source| DataError::Io {
                        path: path.clone(),
                        source,
                    })?;
                    let mut spool_reader = BufReader::new(cloned);
                    spool_reader
                        .seek(SeekFrom::Start(document.spool_offset))
                        .map_err(|source| DataError::Io {
                            path: path.clone(),
                            source,
                        })?;
                    jsonl_spool = Some(rebuilt.spool);
                    Some(spool_reader)
                } else {
                    reader
                        .seek(SeekFrom::Start(offset))
                        .map_err(|source| DataError::Io {
                            path: path.clone(),
                            source,
                        })?;
                    Some(reader)
                }
            }
            (None, None) => None,
            _ => unreachable!("cursor state pairing was validated"),
        };
        let current_path = cursor
            .current_path_index
            .map(|index| cursor.paths[index].clone());
        // Keep the stream's buffer explicitly positioned at the saved logical
        // byte offset. `seek` also clears any stale buffered bytes.
        if let Some(reader) = reader.as_mut() {
            reader
                .seek(SeekFrom::Current(0))
                .map_err(|source| DataError::Io {
                    path: current_path.clone().expect("active reader has a path"),
                    source,
                })?;
        }
        let bpe_mode = if cursor.version >= 5 {
            Some(bpe_sparse::BpeStreamMode::SparseV1)
        } else if active_bpe_stream {
            Some(bpe_sparse::BpeStreamMode::LegacyV4)
        } else {
            None
        };
        let bpe_sparse = match (&bpe_mode, &cursor.tokenizer) {
            (Some(bpe_sparse::BpeStreamMode::SparseV1), TextTokenizer::Bpe(tokenizer)) => {
                Some(bpe_sparse::SparseTransducer::from_state(
                    &tokenizer.merges,
                    cursor.bpe_pending_tokens.clone(),
                    cursor.bpe_work_stack.clone(),
                ))
            }
            _ => None,
        };
        let mut bpe_pending_tokens = cursor.bpe_pending_tokens.clone();
        if bpe_sparse.is_some() {
            bpe_pending_tokens.clear();
        }
        // Complete-document cursors exist in v1/v2 BPE and in all JSONL
        // tokenizers. New short-text BPE uses the same bounded legacy state.
        let legacy_cursor_document = !cursor.document_ids.is_empty();
        Ok(Self {
            paths: cursor.paths,
            next_path: cursor.next_path,
            reader,
            current_path,
            current_format: cursor.current_format,
            line_number: usize::try_from(cursor.line_number).map_err(|_| {
                DataError::Config("data cursor line number exceeds usize".to_owned())
            })?,
            config: cursor.config,
            tokenizer: cursor.tokenizer,
            source_stamps: cursor.source_stamps.into_iter().map(Some).collect(),
            document_ids: cursor.document_ids,
            next_window: cursor.next_window,
            yielded_batches: cursor.yielded_batches,
            exhausted: cursor.exhausted,
            streaming_text: cursor.streaming_text,
            streaming_jsonl: cursor.streaming_jsonl,
            jsonl_spool,
            streaming_tokens: cursor.streaming_tokens,
            bpe_pending_tokens,
            bpe_mode,
            bpe_sparse,
            bpe_flush_rank: cursor.bpe_flush_rank,
            bpe_input_buffer: cursor.bpe_input_pending,
            bpe_input_offset: 0,
            legacy_cursor_document,
        })
    }

    /// Restore from a checksummed cursor file.
    pub fn resume_from(path: impl AsRef<Path>) -> Result<Self, DataError> {
        Self::from_cursor(LmBatchCursor::load_from(path)?)
    }

    /// Restore only when ordered source paths and batching options match.
    pub fn resume_with<P, I>(
        cursor: LmBatchCursor,
        paths: I,
        config: &BatchConfig,
    ) -> Result<Self, DataError>
    where
        P: AsRef<Path>,
        I: IntoIterator<Item = P>,
    {
        let requested: Vec<PathBuf> = paths
            .into_iter()
            .map(|path| path.as_ref().to_path_buf())
            .collect();
        if cursor.paths != requested || &cursor.config != config {
            return Err(DataError::Config(
                "resume data paths or batching configuration differ from the saved cursor"
                    .to_owned(),
            ));
        }
        Self::from_cursor(cursor)
    }

    /// Tokenizer whose identity is persisted in every cursor from this stream.
    pub fn tokenizer(&self) -> &TextTokenizer {
        &self.tokenizer
    }

    /// Batching and document-format configuration captured by this cursor.
    pub fn batch_config(&self) -> &BatchConfig {
        &self.config
    }

    /// Number of batches yielded since the beginning of this stream.
    pub fn yielded_batches(&self) -> u64 {
        self.yielded_batches
    }

    /// Create a stream over a single path.
    pub fn from_path(path: impl AsRef<Path>, config: BatchConfig) -> Result<Self, DataError> {
        Self::from_paths([path], config)
    }

    fn ensure_reader(&mut self) -> Result<bool, DataError> {
        if self.reader.is_some() {
            return Ok(true);
        }
        let Some(path) = self.paths.get(self.next_path).cloned() else {
            return Ok(false);
        };
        self.next_path += 1;
        let stamp = source_stamp(&path)?;
        let index = self.next_path - 1;
        if let Some(expected) = &self.source_stamps[index] {
            if expected != &stamp {
                return Err(DataError::Config(format!(
                    "training source changed during the run: {}",
                    path.display()
                )));
            }
        } else {
            self.source_stamps[index] = Some(stamp);
        }
        let file = File::open(&path).map_err(|source| DataError::Io {
            path: path.clone(),
            source,
        })?;
        self.current_format = match self.config.file_format {
            DocumentFormat::Auto if path.extension().is_some_and(|ext| ext == "jsonl") => {
                DocumentFormat::Jsonl
            }
            DocumentFormat::Auto => DocumentFormat::Text,
            explicit => explicit,
        };
        self.line_number = 0;
        self.current_path = Some(path);
        self.reader = Some(BufReader::new(file));
        Ok(true)
    }

    fn read_next_document(&mut self) -> Result<Option<String>, DataError> {
        loop {
            if self.reader.is_none() {
                if let Some(path) = self.paths.get(self.next_path) {
                    let next_format = match self.config.file_format {
                        DocumentFormat::Auto
                            if path.extension().is_some_and(|ext| ext == "jsonl") =>
                        {
                            DocumentFormat::Jsonl
                        }
                        DocumentFormat::Auto => DocumentFormat::Text,
                        explicit => explicit,
                    };
                    if next_format == DocumentFormat::Text {
                        return Ok(None);
                    }
                }
                if !self.ensure_reader()? {
                    return Ok(None);
                }
            }

            let mut line = String::new();
            let read = self
                .reader
                .as_mut()
                .expect("reader was initialized")
                .read_line(&mut line)
                .map_err(|source| DataError::Io {
                    path: self
                        .current_path
                        .clone()
                        .expect("reader path was initialized"),
                    source,
                })?;
            if read == 0 {
                self.reader = None;
                self.current_path = None;
                self.document_ids.clear();
                self.next_window = 0;
                continue;
            }
            self.line_number += 1;
            while matches!(line.as_bytes().last(), Some(b'\n' | b'\r')) {
                line.pop();
            }
            if line.trim().is_empty() {
                continue;
            }
            match self.current_format {
                DocumentFormat::Text => return Ok(Some(line)),
                DocumentFormat::Jsonl => {
                    let path = self
                        .current_path
                        .clone()
                        .expect("reader path was initialized");
                    let document =
                        parse_jsonl_text(&line, &self.config.text_key).map_err(|message| {
                            DataError::Record {
                                path,
                                line: self.line_number,
                                message,
                            }
                        })?;
                    if !document.trim().is_empty() {
                        return Ok(Some(document));
                    }
                }
                DocumentFormat::Auto => unreachable!("auto format is resolved when a file opens"),
            }
        }
    }

    /// Scan a text line without retaining it, then rewind to its first byte so
    /// the byte tokenizer can produce fixed-size windows directly from disk.
    /// A small UTF-8 carry validates chunk boundaries while preserving the
    /// existing `str::trim().is_empty()` document rule.
    fn scan_next_streaming_text_document(
        &mut self,
    ) -> Result<Option<StreamingTextDocument>, DataError> {
        loop {
            if !self.ensure_reader()? {
                return Ok(None);
            }
            if self.current_format != DocumentFormat::Text {
                return Err(DataError::Config(
                    "streaming text scan requested for a non-text source".to_owned(),
                ));
            }
            let path = self.current_path.clone().expect("reader path initialized");
            let reader = self.reader.as_mut().expect("reader initialized");
            let line_start = reader.stream_position().map_err(|source| DataError::Io {
                path: path.clone(),
                source,
            })?;
            let mut offset = line_start;
            let mut payload_end = line_start;
            let mut pending_utf8 = Vec::with_capacity(4);
            let mut all_whitespace = true;
            let mut saw_line = false;

            loop {
                let (consume, segment_len, has_newline) = {
                    let bytes = reader.fill_buf().map_err(|source| DataError::Io {
                        path: path.clone(),
                        source,
                    })?;
                    if bytes.is_empty() {
                        (0, 0, false)
                    } else if let Some(newline) = bytes.iter().position(|&byte| byte == b'\n') {
                        (newline + 1, newline, true)
                    } else {
                        (bytes.len(), bytes.len(), false)
                    }
                };
                if consume == 0 {
                    break;
                }
                saw_line = true;
                {
                    let bytes = reader.fill_buf().map_err(|source| DataError::Io {
                        path: path.clone(),
                        source,
                    })?;
                    let segment = &bytes[..segment_len];
                    for (index, &byte) in segment.iter().enumerate() {
                        if byte != b'\r' {
                            payload_end = offset + index as u64 + 1;
                        }
                    }
                    validate_utf8_chunk(segment, &mut pending_utf8, &mut all_whitespace).map_err(
                        |_| DataError::Io {
                            path: path.clone(),
                            source: io::Error::new(
                                io::ErrorKind::InvalidData,
                                "input is not UTF-8",
                            ),
                        },
                    )?;
                }
                reader.consume(consume);
                offset = offset.checked_add(consume as u64).ok_or_else(|| {
                    DataError::Config("text source byte offset overflows u64".to_owned())
                })?;
                if has_newline {
                    break;
                }
            }

            if !saw_line {
                self.reader = None;
                self.current_path = None;
                return Ok(None);
            }
            if !pending_utf8.is_empty() {
                return Err(DataError::Io {
                    path,
                    source: io::Error::new(io::ErrorKind::InvalidData, "input is not UTF-8"),
                });
            }
            self.line_number = self
                .line_number
                .checked_add(1)
                .ok_or_else(|| DataError::Config("text line number overflows usize".to_owned()))?;
            let after_line = offset;
            if all_whitespace || payload_end == line_start {
                continue;
            }
            let reader = self.reader.as_mut().expect("reader initialized");
            reader
                .seek(SeekFrom::Start(line_start))
                .map_err(|source| DataError::Io {
                    path: path.clone(),
                    source,
                })?;
            return Ok(Some(StreamingTextDocument {
                start: line_start,
                payload_end,
                after_line,
            }));
        }
    }

    /// Decode and validate one JSONL record into a private temporary spool.
    /// The source reader is left immediately after the physical record.
    fn scan_next_streaming_jsonl_document(
        &mut self,
    ) -> Result<Option<jsonl_stream::JsonlTextSpool>, DataError> {
        loop {
            if !self.ensure_reader()? {
                return Ok(None);
            }
            if self.current_format != DocumentFormat::Jsonl {
                return Err(DataError::Config(
                    "streaming JSONL scan requested for a non-JSONL source".to_owned(),
                ));
            }
            let path = self.current_path.clone().expect("reader path initialized");
            let line_number = self
                .line_number
                .checked_add(1)
                .ok_or_else(|| DataError::Config("JSONL line number overflows usize".to_owned()))?;
            let sample = jsonl_stream::read_text_spool_line(
                self.reader.as_mut().expect("reader initialized"),
                &path,
                &self.config.text_key,
                line_number,
            )?;
            let Some(sample) = sample else {
                self.reader = None;
                self.current_path = None;
                return Ok(None);
            };
            self.line_number = line_number;
            if sample.text_all_whitespace {
                continue;
            }
            return Ok(Some(sample));
        }
    }

    fn activate_jsonl_spool(
        &mut self,
        sample: jsonl_stream::JsonlTextSpool,
    ) -> Result<(), DataError> {
        let path = self.current_path.clone().expect("active JSONL path");
        let file = sample
            .spool
            .file
            .as_ref()
            .expect("JSONL spool file is open")
            .try_clone()
            .map_err(|source| DataError::Io {
                path: path.clone(),
                source,
            })?;
        let mut reader = BufReader::new(file);
        reader
            .seek(SeekFrom::Start(0))
            .map_err(|source| DataError::Io { path, source })?;
        self.reader = Some(reader);
        self.streaming_text = None;
        self.streaming_jsonl = Some(StreamingJsonlDocument {
            start: sample.start,
            end: sample.end,
            after_line: sample.after_line,
            decoded_len: sample.decoded_len,
            spool_offset: 0,
        });
        self.jsonl_spool = Some(sample.spool);
        Ok(())
    }

    /// Finish a JSONL stream and reopen its source at the next physical line.
    fn finish_streaming_jsonl_document(&mut self) -> Result<(), DataError> {
        let document = self
            .streaming_jsonl
            .as_ref()
            .expect("active JSONL document exists")
            .clone();
        let path = self.current_path.clone().expect("active JSONL path");
        // Drop the reader before the spool guard so platforms that cannot
        // unlink open files can still remove the temporary file.
        self.reader = None;
        self.jsonl_spool = None;
        let mut reader = BufReader::new(File::open(&path).map_err(|source| DataError::Io {
            path: path.clone(),
            source,
        })?);
        reader
            .seek(SeekFrom::Start(document.after_line))
            .map_err(|source| DataError::Io { path, source })?;
        self.reader = Some(reader);
        self.streaming_jsonl = None;
        Ok(())
    }

    fn next_streaming_text_window(&mut self) -> Result<StreamingWindow, DataError> {
        loop {
            if self.streaming_text.is_some() || self.streaming_jsonl.is_some() {
                let path = self.current_path.clone().expect("active source has path");
                let end = self
                    .streaming_text
                    .as_ref()
                    .map(|document| document.payload_end)
                    .or_else(|| {
                        self.streaming_jsonl
                            .as_ref()
                            .map(|document| document.decoded_len)
                    })
                    .expect("one active document has an end offset");
                while self.streaming_tokens.len() < self.config.seq_len {
                    let position = self
                        .reader
                        .as_mut()
                        .expect("active source has reader")
                        .stream_position()
                        .map_err(|source| DataError::Io {
                            path: path.clone(),
                            source,
                        })?;
                    if position >= end {
                        break;
                    }
                    let remaining =
                        usize::try_from(end.saturating_sub(position)).unwrap_or(usize::MAX);
                    let amount = (self.config.seq_len - self.streaming_tokens.len()).min(remaining);
                    if amount == 0 {
                        break;
                    }
                    let mut bytes = vec![0u8; amount];
                    self.reader
                        .as_mut()
                        .expect("active source has reader")
                        .read_exact(&mut bytes)
                        .map_err(|source| DataError::Io {
                            path: path.clone(),
                            source,
                        })?;
                    self.streaming_tokens
                        .extend(bytes.into_iter().map(i64::from));
                }

                if self.streaming_tokens.len() >= 2 {
                    let window = self.streaming_tokens
                        [..self.streaming_tokens.len().min(self.config.seq_len)]
                        .to_vec();
                    if window.len() == self.config.seq_len {
                        let stride = self.config.seq_len - 1;
                        self.streaming_tokens.drain(..stride);
                    } else {
                        if self.streaming_jsonl.is_some() {
                            self.finish_streaming_jsonl_document()?;
                        } else {
                            let after_line = self
                                .streaming_text
                                .as_ref()
                                .expect("active text document")
                                .after_line;
                            self.reader
                                .as_mut()
                                .expect("active source has reader")
                                .seek(SeekFrom::Start(after_line))
                                .map_err(|source| DataError::Io {
                                    path: path.clone(),
                                    source,
                                })?;
                            self.streaming_text = None;
                        }
                        self.streaming_tokens.clear();
                    }
                    return Ok(StreamingWindow::Window(window));
                }

                if self.streaming_jsonl.is_some() {
                    self.finish_streaming_jsonl_document()?;
                } else {
                    let after_line = self
                        .streaming_text
                        .as_ref()
                        .expect("active text document")
                        .after_line;
                    self.reader
                        .as_mut()
                        .expect("active source has reader")
                        .seek(SeekFrom::Start(after_line))
                        .map_err(|source| DataError::Io {
                            path: path.clone(),
                            source,
                        })?;
                    self.streaming_text = None;
                }
                self.streaming_tokens.clear();
                continue;
            }

            if self.reader.is_none() && self.next_path >= self.paths.len() {
                return Ok(StreamingWindow::End);
            }
            if !self.ensure_reader()? {
                return Ok(StreamingWindow::End);
            }
            match self.current_format {
                DocumentFormat::Text => match self.scan_next_streaming_text_document()? {
                    Some(document) => {
                        self.streaming_text = Some(document);
                        self.streaming_tokens.clear();
                    }
                    None => continue,
                },
                DocumentFormat::Jsonl => match self.scan_next_streaming_jsonl_document()? {
                    Some(sample) => {
                        self.activate_jsonl_spool(sample)?;
                        self.streaming_tokens.clear();
                    }
                    None => continue,
                },
                DocumentFormat::Auto => {
                    return Err(DataError::Config(
                        "active data source has unresolved file format".to_owned(),
                    ));
                }
            }
        }
    }

    /// Feed one token through each ordered merge pass. Every pass holds one
    /// lookahead token, exactly matching its left-to-right non-overlapping
    /// replacement rule; downstream passes only see finalized upstream output.
    fn feed_bpe_stage(&mut self, mut stage: usize, mut token: u32) {
        let merge_count = match &self.tokenizer {
            TextTokenizer::Bpe(tokenizer) => tokenizer.merges.len(),
            TextTokenizer::Byte => unreachable!("BPE token fed to byte tokenizer"),
        };
        loop {
            if stage == merge_count {
                self.streaming_tokens.push(i64::from(token));
                return;
            }
            let (left, right) = match &self.tokenizer {
                TextTokenizer::Bpe(tokenizer) => tokenizer.merges[stage],
                TextTokenizer::Byte => unreachable!("BPE token fed to byte tokenizer"),
            };
            let previous = self.bpe_pending_tokens[stage].take();
            match previous {
                None => {
                    self.bpe_pending_tokens[stage] = Some(token);
                    return;
                }
                Some(previous) if previous == left && token == right => {
                    token = (BYTE_VOCAB_SIZE + stage) as u32;
                    stage += 1;
                }
                Some(previous) => {
                    self.bpe_pending_tokens[stage] = Some(token);
                    token = previous;
                    stage += 1;
                }
            }
        }
    }

    fn flush_bpe_stage(&mut self, stage: usize) {
        if let Some(token) = self.bpe_pending_tokens[stage].take() {
            self.feed_bpe_stage(stage + 1, token);
        }
    }

    fn finish_streaming_bpe_document(&mut self) -> Result<(), DataError> {
        if self.streaming_jsonl.is_some() {
            self.finish_streaming_jsonl_document()?;
        } else {
            let document = self
                .streaming_text
                .as_ref()
                .expect("active BPE document exists")
                .clone();
            let path = self.current_path.clone().expect("active source has path");
            self.reader
                .as_mut()
                .expect("active source has reader")
                .seek(SeekFrom::Start(document.after_line))
                .map_err(|source| DataError::Io { path, source })?;
            self.streaming_text = None;
        }
        self.streaming_tokens.clear();
        self.bpe_pending_tokens.clear();
        self.bpe_mode = None;
        self.bpe_sparse = None;
        self.bpe_flush_rank = None;
        self.bpe_input_buffer.clear();
        self.bpe_input_offset = 0;
        Ok(())
    }

    fn next_streaming_bpe_window(&mut self) -> Result<StreamingWindow, DataError> {
        loop {
            if self.streaming_text.is_none() && self.streaming_jsonl.is_none() {
                if !self.ensure_reader()? {
                    return Ok(StreamingWindow::End);
                }
                let path = self.current_path.clone().expect("active source has path");
                match self.current_format {
                    DocumentFormat::Text => {
                        let Some(document) = self.scan_next_streaming_text_document()? else {
                            continue;
                        };
                        let length = document.payload_end - document.start;
                        if length <= bpe_fast::MAX_FAST_BPE_BYTES as u64 {
                            let amount = usize::try_from(length).map_err(|_| {
                                DataError::Config(
                                    "short BPE document length exceeds usize".to_owned(),
                                )
                            })?;
                            let mut bytes = vec![0; amount];
                            self.reader
                                .as_mut()
                                .expect("active source has reader")
                                .read_exact(&mut bytes)
                                .map_err(|source| DataError::Io {
                                    path: path.clone(),
                                    source,
                                })?;
                            let text =
                                std::str::from_utf8(&bytes).map_err(|source| DataError::Io {
                                    path: path.clone(),
                                    source: io::Error::new(io::ErrorKind::InvalidData, source),
                                })?;
                            self.document_ids = self.tokenizer.encode(text);
                            self.next_window = 0;
                            self.reader
                                .as_mut()
                                .expect("active source has reader")
                                .seek(SeekFrom::Start(document.after_line))
                                .map_err(|source| DataError::Io {
                                    path: path.clone(),
                                    source,
                                })?;
                            if self.document_ids.len() < 2 {
                                self.document_ids.clear();
                                self.next_window = 0;
                                continue;
                            }
                            self.legacy_cursor_document = true;
                            return Ok(StreamingWindow::Legacy);
                        }
                        self.streaming_text = Some(document);
                    }
                    DocumentFormat::Jsonl => {
                        let Some(sample) = self.scan_next_streaming_jsonl_document()? else {
                            continue;
                        };
                        if sample.decoded_len <= bpe_fast::MAX_FAST_BPE_BYTES as u64 {
                            let amount = usize::try_from(sample.decoded_len).map_err(|_| {
                                DataError::Config(
                                    "short JSONL BPE document length exceeds usize".to_owned(),
                                )
                            })?;
                            let mut bytes = vec![0; amount];
                            sample
                                .spool
                                .file
                                .as_ref()
                                .expect("JSONL spool file is open")
                                .read_exact(&mut bytes)
                                .map_err(|source| DataError::Io {
                                    path: path.clone(),
                                    source,
                                })?;
                            let text =
                                std::str::from_utf8(&bytes).map_err(|source| DataError::Io {
                                    path: path.clone(),
                                    source: io::Error::new(io::ErrorKind::InvalidData, source),
                                })?;
                            self.document_ids = self.tokenizer.encode(text);
                            self.next_window = 0;
                            if self.document_ids.len() < 2 {
                                self.document_ids.clear();
                                self.next_window = 0;
                                continue;
                            }
                            self.legacy_cursor_document = true;
                            return Ok(StreamingWindow::Legacy);
                        }
                        self.activate_jsonl_spool(sample)?;
                    }
                    DocumentFormat::Auto => {
                        return Err(DataError::Config(
                            "active data source has unresolved file format".to_owned(),
                        ));
                    }
                }

                self.streaming_tokens.clear();
                let merge_count = match &self.tokenizer {
                    TextTokenizer::Bpe(tokenizer) => tokenizer.merges.len(),
                    TextTokenizer::Byte => {
                        unreachable!("BPE stream selected for byte tokenizer")
                    }
                };
                if merge_count >= SPARSE_BPE_MIN_MERGES {
                    let TextTokenizer::Bpe(tokenizer) = &self.tokenizer else {
                        unreachable!("BPE stream selected for byte tokenizer")
                    };
                    self.bpe_mode = Some(bpe_sparse::BpeStreamMode::SparseV1);
                    self.bpe_sparse = Some(bpe_sparse::SparseTransducer::new(&tokenizer.merges));
                    self.bpe_pending_tokens.clear();
                } else {
                    self.bpe_mode = Some(bpe_sparse::BpeStreamMode::LegacyV4);
                    self.bpe_sparse = None;
                    self.bpe_pending_tokens = vec![None; merge_count];
                }
                self.bpe_flush_rank = None;
                self.bpe_input_buffer.clear();
                self.bpe_input_offset = 0;
            }

            let payload_end = self
                .streaming_text
                .as_ref()
                .map(|document| document.payload_end)
                .or_else(|| {
                    self.streaming_jsonl
                        .as_ref()
                        .map(|document| document.decoded_len)
                })
                .expect("streaming BPE document initialized");
            let path = self.current_path.clone().expect("active source has path");
            let position = self
                .reader
                .as_mut()
                .expect("active source has reader")
                .stream_position()
                .map_err(|source| DataError::Io {
                    path: path.clone(),
                    source,
                })?;

            if self.streaming_tokens.len() >= self.config.seq_len {
                let window = self.streaming_tokens[..self.config.seq_len].to_vec();
                self.streaming_tokens.drain(..self.config.seq_len - 1);
                return Ok(StreamingWindow::Window(window));
            }

            if self.bpe_mode == Some(bpe_sparse::BpeStreamMode::SparseV1) {
                let TextTokenizer::Bpe(tokenizer) = &self.tokenizer else {
                    unreachable!("sparse BPE mode requires a BPE tokenizer")
                };
                while self.streaming_tokens.len() < self.config.seq_len {
                    if let Some(token) = self
                        .bpe_sparse
                        .as_mut()
                        .expect("sparse BPE state initialized")
                        .step(&tokenizer.merges)
                    {
                        self.streaming_tokens.push(i64::from(token));
                        continue;
                    }
                    if self.bpe_input_offset < self.bpe_input_buffer.len() {
                        let byte = self.bpe_input_buffer[self.bpe_input_offset];
                        self.bpe_input_offset += 1;
                        self.bpe_sparse
                            .as_mut()
                            .expect("sparse BPE state initialized")
                            .start_feed(u32::from(byte));
                        continue;
                    }
                    break;
                }
            } else {
                while self.bpe_input_offset < self.bpe_input_buffer.len()
                    && self.streaming_tokens.len() < self.config.seq_len
                {
                    let byte = self.bpe_input_buffer[self.bpe_input_offset];
                    self.bpe_input_offset += 1;
                    self.feed_bpe_stage(0, u32::from(byte));
                }
            }
            if self.bpe_input_offset == self.bpe_input_buffer.len() {
                self.bpe_input_buffer.clear();
                self.bpe_input_offset = 0;
            }
            if self.streaming_tokens.len() >= self.config.seq_len {
                continue;
            }

            if let Some(mut rank) = self.bpe_flush_rank {
                let sparse_mode = self.bpe_mode == Some(bpe_sparse::BpeStreamMode::SparseV1);
                let merge_count = if sparse_mode {
                    match &self.tokenizer {
                        TextTokenizer::Bpe(tokenizer) => tokenizer.merges.len(),
                        TextTokenizer::Byte => unreachable!("sparse BPE mode requires BPE"),
                    }
                } else {
                    self.bpe_pending_tokens.len()
                };
                while rank < merge_count && self.streaming_tokens.len() < self.config.seq_len {
                    if sparse_mode {
                        let TextTokenizer::Bpe(tokenizer) = &self.tokenizer else {
                            unreachable!("sparse BPE mode requires a BPE tokenizer")
                        };
                        if let Some(token) = self
                            .bpe_sparse
                            .as_mut()
                            .expect("sparse BPE state initialized")
                            .step(&tokenizer.merges)
                        {
                            self.streaming_tokens.push(i64::from(token));
                            continue;
                        }
                        self.bpe_sparse
                            .as_mut()
                            .expect("sparse BPE state initialized")
                            .start_flush(rank);
                    } else {
                        self.flush_bpe_stage(rank);
                    }
                    rank += 1;
                    self.bpe_flush_rank = Some(rank);
                }
                if self.streaming_tokens.len() >= self.config.seq_len {
                    continue;
                }
                if sparse_mode
                    && !self
                        .bpe_sparse
                        .as_ref()
                        .expect("sparse BPE state initialized")
                        .work_is_empty()
                {
                    // The final rank may have been popped from the flush
                    // schedule while its event still awaits ordered draining.
                    continue;
                }
                if rank == merge_count {
                    if self.streaming_tokens.len() >= 2 {
                        let window = self.streaming_tokens.clone();
                        self.finish_streaming_bpe_document()?;
                        return Ok(StreamingWindow::Window(window));
                    }
                    self.finish_streaming_bpe_document()?;
                }
                continue;
            }

            if position >= payload_end {
                self.bpe_flush_rank = Some(0);
                continue;
            }

            let remaining = usize::try_from(payload_end - position).unwrap_or(usize::MAX);
            let amount = remaining.min(BPE_STREAM_CHUNK_BYTES);
            self.bpe_input_buffer.resize(amount, 0);
            self.reader
                .as_mut()
                .expect("active source has reader")
                .read_exact(&mut self.bpe_input_buffer)
                .map_err(|source| DataError::Io { path, source })?;
        }
    }

    /// Return token-index bounds for the next window in the current document.
    /// The caller copies this slice directly into its batch buffers, avoiding
    /// per-window token and mask allocations.
    fn next_window_range(&mut self) -> Result<Option<(usize, usize)>, DataError> {
        let stride = self.config.seq_len - 1;
        loop {
            if self.next_window < self.document_ids.len().saturating_sub(1) {
                let start = self.next_window;
                let end = start
                    .saturating_add(self.config.seq_len)
                    .min(self.document_ids.len());
                self.next_window = self.next_window.saturating_add(stride);
                return Ok(Some((start, end)));
            }

            let Some(document) = self.read_next_document()? else {
                return Ok(None);
            };
            self.document_ids = self.tokenizer.encode(&document);
            self.next_window = 0;
            // One-byte documents cannot contribute a next-token target.
        }
    }

    fn next_window_tokens(&mut self) -> Result<Option<Vec<i64>>, DataError> {
        // Version 1 cursors may contain an entire in-flight document. Drain
        // that saved state with its original semantics before using streaming.
        if self.legacy_cursor_document {
            if self.next_window < self.document_ids.len().saturating_sub(1) {
                let stride = self.config.seq_len - 1;
                let start = self.next_window;
                let end = start
                    .saturating_add(self.config.seq_len)
                    .min(self.document_ids.len());
                self.next_window = self.next_window.saturating_add(stride);
                return Ok(Some(self.document_ids[start..end].to_vec()));
            }
            self.document_ids.clear();
            self.next_window = 0;
            self.legacy_cursor_document = false;
        }

        loop {
            match &self.tokenizer {
                TextTokenizer::Byte => match self.next_streaming_text_window()? {
                    StreamingWindow::Window(window) => return Ok(Some(window)),
                    StreamingWindow::End => return Ok(None),
                    StreamingWindow::Legacy => {}
                },
                TextTokenizer::Bpe(_) => match self.next_streaming_bpe_window()? {
                    StreamingWindow::Window(window) => return Ok(Some(window)),
                    StreamingWindow::End => return Ok(None),
                    StreamingWindow::Legacy => {}
                },
            }

            if let Some((start, end)) = self.next_window_range()? {
                return Ok(Some(self.document_ids[start..end].to_vec()));
            }
            if self.reader.is_none() && self.next_path < self.paths.len() {
                // A JSONL source ended and the next path is plain text. Retry
                // through the streaming dispatcher instead of read_line on
                // the next file.
                continue;
            }
            return Ok(None);
        }
    }
}

impl Iterator for LmBatchStream {
    type Item = Result<TokenBatch, DataError>;

    fn next(&mut self) -> Option<Self::Item> {
        if self.exhausted {
            return None;
        }
        let mut ids = Vec::with_capacity(self.config.batch_size * self.config.seq_len);
        let mut valid = Vec::with_capacity(self.config.batch_size * self.config.seq_len);
        let mut rows = 0usize;
        while rows < self.config.batch_size {
            match self.next_window_tokens() {
                Ok(Some(window)) => {
                    let valid_count = window.len();
                    ids.extend_from_slice(&window);
                    ids.resize(
                        ids.len() + self.config.seq_len - valid_count,
                        self.config.pad_token_id,
                    );
                    valid.resize(valid.len() + valid_count, true);
                    valid.resize(valid.len() + self.config.seq_len - valid_count, false);
                    rows += 1;
                }
                Ok(None) => break,
                Err(error) => {
                    self.exhausted = true;
                    return Some(Err(error));
                }
            }
        }
        if rows == 0 || (rows < self.config.batch_size && self.config.drop_last) {
            self.exhausted = true;
            return None;
        }
        let shape = vec![rows, self.config.seq_len];
        let mask = match Mask::new(shape.clone(), valid) {
            Ok(mask) => mask,
            Err(error) => {
                self.exhausted = true;
                return Some(Err(DataError::Batch(error)));
            }
        };
        match TokenBatch::from_i64(shape, ids, Some(mask)) {
            Ok(batch) => {
                let Some(next) = self.yielded_batches.checked_add(1) else {
                    self.exhausted = true;
                    return Some(Err(DataError::Config(
                        "yielded batch counter overflows u64".to_owned(),
                    )));
                };
                self.yielded_batches = next;
                Some(Ok(batch))
            }
            Err(error) => {
                self.exhausted = true;
                Some(Err(DataError::Batch(error)))
            }
        }
    }
}

impl LmBatchCursor {
    const MAGIC: &'static [u8; 8] = b"CRADAT01";

    /// Prepare a bounded-memory streaming write. The first JSON pass computes
    /// the nested checksum and exact length; the second writes it directly.
    pub(crate) fn prepare_streaming_write(&self) -> Result<LmBatchCursorWrite<'_>, DataError> {
        shuffle::validate_cursor_state(self)?;
        let mut payload = CursorPayloadWriter::new(io::sink());
        write_streaming_cursor_json(&mut payload, self)
            .map_err(|error| DataError::Config(format!("cannot encode data cursor: {error}")))?;
        let (_sink, payload_checksum, payload_len) = payload.into_parts();
        let encoded_len = (Self::MAGIC.len() as u64)
            .checked_add(8)
            .and_then(|length| length.checked_add(payload_len))
            .ok_or_else(|| DataError::Config("data cursor byte length exceeds u64".into()))?;
        Ok(LmBatchCursorWrite {
            cursor: self,
            payload_len,
            payload_checksum,
            encoded_len,
        })
    }

    /// Number of batches yielded before this cursor was captured.
    pub fn yielded_batches(&self) -> u64 {
        self.yielded_batches
    }

    /// Tokenizer embedded in this cursor and its run checkpoint.
    pub fn tokenizer(&self) -> &TextTokenizer {
        &self.tokenizer
    }

    /// Batching and document-format configuration saved with this cursor.
    pub fn batch_config(&self) -> &BatchConfig {
        &self.config
    }

    /// Encode the cursor for bundling with a model checkpoint.
    pub fn to_bytes(&self) -> Result<Vec<u8>, DataError> {
        let plan = self.prepare_streaming_write()?;
        let capacity = usize::try_from(plan.encoded_len())
            .map_err(|_| DataError::Config("data cursor byte length exceeds usize".into()))?;
        let mut bytes = Vec::with_capacity(capacity);
        let written = plan.write_to(&mut bytes)?;
        if written != plan.encoded_len() {
            return Err(DataError::Config(
                "data cursor length mismatch while encoding".into(),
            ));
        }
        Ok(bytes)
    }

    /// Decode a checksummed cursor embedded in a combined run checkpoint.
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, DataError> {
        if bytes.len() < Self::MAGIC.len() + 8 {
            return Err(DataError::Config("data cursor is truncated".to_owned()));
        }
        if &bytes[..Self::MAGIC.len()] != Self::MAGIC {
            return Err(DataError::Config("data cursor magic mismatch".to_owned()));
        }
        let expected = u64::from_le_bytes(bytes[8..16].try_into().expect("fixed checksum width"));
        if fnv1a64(&bytes[16..]) != expected {
            return Err(DataError::Config(
                "data cursor checksum mismatch".to_owned(),
            ));
        }
        let cursor: Self = serde_json::from_slice(&bytes[16..])
            .map_err(|error| DataError::Config(format!("invalid data cursor: {error}")))?;
        shuffle::validate_cursor_state(&cursor)?;
        Ok(cursor)
    }

    /// Decode a checksummed cursor from a bounded reader without staging its
    /// complete JSON payload in memory.
    pub(crate) fn from_reader<R: Read>(
        reader: &mut R,
        encoded_len: u64,
    ) -> Result<Self, DataError> {
        if encoded_len < (Self::MAGIC.len() + 8) as u64 {
            return Err(DataError::Config("data cursor is truncated".to_owned()));
        }
        let mut magic = [0u8; 8];
        reader
            .read_exact(&mut magic)
            .map_err(cursor_header_read_error)?;
        if &magic != Self::MAGIC {
            return Err(DataError::Config("data cursor magic mismatch".to_owned()));
        }
        let mut checksum = [0u8; 8];
        reader
            .read_exact(&mut checksum)
            .map_err(cursor_header_read_error)?;
        let expected_checksum = u64::from_le_bytes(checksum);
        let payload_len = encoded_len - (Self::MAGIC.len() + 8) as u64;
        let mut payload = CursorPayloadReader::new(reader.take(payload_len));

        // The byte-slice decoder verifies the payload checksum before parsing
        // JSON. Remember a parse error, drain and hash the full bounded payload,
        // then report checksum errors first to preserve that precedence.
        let decoded = {
            // serde_json's generic reader can request very small reads while
            // parsing strings. Buffer above the hash/length wrapper so large
            // shuffle cursors do not become one system call per byte.
            let mut buffered = BufReader::with_capacity(64 * 1024, &mut payload);
            let decoded = {
                let mut deserializer = serde_json::Deserializer::from_reader(&mut buffered);
                match Self::deserialize(&mut deserializer) {
                    Ok(cursor) => deserializer
                        .end()
                        .map(|()| cursor)
                        .map_err(|error| error.to_string()),
                    Err(error) => Err(error.to_string()),
                }
            };
            io::copy(&mut buffered, &mut io::sink()).map_err(cursor_read_error)?;
            decoded
        };
        if payload.bytes != payload_len {
            return Err(DataError::Config("data cursor is truncated".to_owned()));
        }
        if payload.checksum != expected_checksum {
            return Err(DataError::Config(
                "data cursor checksum mismatch".to_owned(),
            ));
        }
        let cursor =
            decoded.map_err(|error| DataError::Config(format!("invalid data cursor: {error}")))?;
        shuffle::validate_cursor_state(&cursor)?;
        Ok(cursor)
    }

    /// Shuffle configuration saved in this cursor, if the run opted in.
    pub fn batch_shuffle_config(&self) -> Option<BatchShuffleConfig> {
        self.shuffle.as_ref().map(|state| state.config)
    }

    /// Save the cursor atomically as a checksummed JSON envelope.
    pub fn save_to(&self, path: impl AsRef<Path>) -> Result<(), DataError> {
        static NEXT_TEMP: AtomicU64 = AtomicU64::new(0);
        let path = path.as_ref();
        let write_plan = self.prepare_streaming_write()?;
        let parent = path
            .parent()
            .filter(|parent| !parent.as_os_str().is_empty())
            .unwrap_or(Path::new("."));
        let file_name = path
            .file_name()
            .ok_or_else(|| DataError::Config("cursor path must include a file name".to_owned()))?;
        let mut temporary = None;
        for _ in 0..16 {
            let sequence = NEXT_TEMP.fetch_add(1, Ordering::Relaxed);
            let mut name = file_name.to_os_string();
            name.push(format!(".{}.{}.tmp", std::process::id(), sequence));
            let candidate = parent.join(name);
            match OpenOptions::new()
                .write(true)
                .create_new(true)
                .open(&candidate)
            {
                Ok(mut file) => {
                    let result = (|| {
                        let written = write_plan.write_to(&mut file)?;
                        if written != write_plan.encoded_len() {
                            return Err(DataError::Config(
                                "data cursor length mismatch while saving".into(),
                            ));
                        }
                        file.sync_all().map_err(|source| DataError::Io {
                            path: candidate.clone(),
                            source,
                        })
                    })();
                    if let Err(error) = result {
                        drop(file);
                        let _ = fs::remove_file(&candidate);
                        return Err(error);
                    }
                    temporary = Some(candidate);
                    break;
                }
                Err(error) if error.kind() == io::ErrorKind::AlreadyExists => continue,
                Err(source) => {
                    return Err(DataError::Io {
                        path: candidate,
                        source,
                    });
                }
            }
        }
        let temporary = temporary.ok_or_else(|| {
            DataError::Config("cannot allocate a temporary cursor file".to_owned())
        })?;
        if let Err(source) = fs::rename(&temporary, path) {
            let _ = fs::remove_file(&temporary);
            return Err(DataError::Io {
                path: path.to_path_buf(),
                source,
            });
        }
        Ok(())
    }

    /// Load and checksum-validate a cursor file. Source validation occurs when
    /// the cursor is passed to [`LmBatchStream::from_cursor`].
    pub fn load_from(path: impl AsRef<Path>) -> Result<Self, DataError> {
        let path = path.as_ref();
        let bytes = fs::read(path).map_err(|source| DataError::Io {
            path: path.to_path_buf(),
            source,
        })?;
        Self::from_bytes(&bytes)
    }
}

#[derive(Debug)]
struct BoundedTextSampleLine {
    excerpt: Vec<u8>,
    all_whitespace: bool,
    truncated: bool,
}

fn selected_document_format(path: &Path, format: DocumentFormat) -> DocumentFormat {
    match format {
        DocumentFormat::Auto if path.extension().is_some_and(|ext| ext == "jsonl") => {
            DocumentFormat::Jsonl
        }
        DocumentFormat::Auto => DocumentFormat::Text,
        explicit => explicit,
    }
}

fn collect_bpe_prefix_sample(
    paths: &[PathBuf],
    format: DocumentFormat,
    text_key: &str,
    sample_bytes: usize,
) -> Result<Vec<Vec<u32>>, DataError> {
    let mut documents = Vec::new();
    let mut sampled_bytes = 0usize;
    'sources: for path in paths {
        let file = File::open(path).map_err(|source| DataError::Io {
            path: path.clone(),
            source,
        })?;
        let mut reader = BufReader::new(file);
        if selected_document_format(path, format) == DocumentFormat::Text {
            loop {
                let remaining = sample_bytes - sampled_bytes;
                let Some(line) = read_bounded_text_sample_line(&mut reader, path, remaining)?
                else {
                    break;
                };
                if line.all_whitespace {
                    continue;
                }
                sampled_bytes += line.excerpt.len();
                documents.push(line.excerpt.iter().copied().map(u32::from).collect());
                if line.truncated || sampled_bytes == sample_bytes {
                    break 'sources;
                }
            }
            continue;
        }
        let mut line_number = 0usize;
        loop {
            let remaining = sample_bytes - sampled_bytes;
            let Some(line) = jsonl_stream::read_text_sample_line(
                &mut reader,
                path,
                text_key,
                remaining,
                line_number + 1,
            )?
            else {
                break;
            };
            line_number += 1;
            if line.raw_line_whitespace || line.text_all_whitespace {
                continue;
            }
            if sampled_bytes == sample_bytes {
                break 'sources;
            }
            sampled_bytes += line.excerpt.len();
            documents.push(line.excerpt.iter().copied().map(u32::from).collect());
            if line.truncated || sampled_bytes == sample_bytes {
                break 'sources;
            }
        }
    }
    Ok(documents)
}

fn collect_bpe_reservoir_sample(
    paths: &[PathBuf],
    format: DocumentFormat,
    text_key: &str,
    sample_bytes: usize,
) -> Result<Vec<Vec<u32>>, DataError> {
    let capacity = (sample_bytes / BPE_RESERVOIR_MIN_UTF8_BYTES).clamp(1, BPE_RESERVOIR_DOCUMENTS);
    let maximum_documents = capacity;
    let mut rng_state = BPE_RESERVOIR_SEED;
    let mut seen_documents = 0u64;
    let mut reservoir: Vec<Option<BpeReservoirDocument>> = (0..capacity).map(|_| None).collect();

    for path in paths {
        let file = File::open(path).map_err(|source| DataError::Io {
            path: path.clone(),
            source,
        })?;
        let mut reader = BufReader::new(file);
        if selected_document_format(path, format) == DocumentFormat::Text {
            loop {
                let start = reader.stream_position().map_err(|source| DataError::Io {
                    path: path.clone(),
                    source,
                })?;
                let Some(line) = read_bounded_text_sample_line(&mut reader, path, 0)? else {
                    break;
                };
                if line.all_whitespace {
                    continue;
                }
                let document_index = seen_documents;
                let slot = bpe_reservoir_slot(&mut rng_state, &mut seen_documents, capacity)?;
                let Some(slot) = slot else {
                    continue;
                };

                let bytes_per_document = if document_index < maximum_documents as u64 {
                    sample_bytes / (document_index as usize + 1)
                } else {
                    sample_bytes / maximum_documents
                };
                if document_index < maximum_documents as u64 {
                    for document in reservoir.iter_mut().flatten() {
                        truncate_utf8_prefix(&mut document.bytes, bytes_per_document);
                    }
                }
                // Free a replaced sample before retaining this prefix so the
                // reservoir's sampled text never exceeds its byte budget.
                reservoir[slot] = None;
                reader
                    .seek(SeekFrom::Start(start))
                    .map_err(|source| DataError::Io {
                        path: path.clone(),
                        source,
                    })?;
                let sampled = read_bounded_text_sample_line(&mut reader, path, bytes_per_document)?
                    .ok_or_else(|| {
                        DataError::Config(
                            "text source changed while fitting its BPE sample".to_owned(),
                        )
                    })?;
                if sampled.all_whitespace {
                    return Err(DataError::Config(
                        "text source changed while fitting its BPE sample".to_owned(),
                    ));
                }
                reservoir[slot] = Some(BpeReservoirDocument {
                    document_index,
                    bytes: sampled.excerpt,
                });
            }
            continue;
        }

        let mut line_number = 0usize;
        loop {
            let start = reader.stream_position().map_err(|source| DataError::Io {
                path: path.clone(),
                source,
            })?;
            let Some(line) = jsonl_stream::read_text_sample_line(
                &mut reader,
                path,
                text_key,
                0,
                line_number + 1,
            )?
            else {
                break;
            };
            line_number += 1;
            if line.raw_line_whitespace || line.text_all_whitespace {
                continue;
            }
            let document_index = seen_documents;
            let slot = bpe_reservoir_slot(&mut rng_state, &mut seen_documents, capacity)?;
            let Some(slot) = slot else {
                continue;
            };

            let bytes_per_document = if document_index < maximum_documents as u64 {
                sample_bytes / (document_index as usize + 1)
            } else {
                sample_bytes / maximum_documents
            };
            if document_index < maximum_documents as u64 {
                for document in reservoir.iter_mut().flatten() {
                    truncate_utf8_prefix(&mut document.bytes, bytes_per_document);
                }
            }
            // Both reads use the same streaming parser, including its
            // last-matching-duplicate-key rule.
            reservoir[slot] = None;
            reader
                .seek(SeekFrom::Start(start))
                .map_err(|source| DataError::Io {
                    path: path.clone(),
                    source,
                })?;
            let sampled = jsonl_stream::read_text_sample_line(
                &mut reader,
                path,
                text_key,
                bytes_per_document,
                line_number,
            )?
            .ok_or_else(|| {
                DataError::Config("JSONL source changed while fitting its BPE sample".to_owned())
            })?;
            if sampled.raw_line_whitespace || sampled.text_all_whitespace {
                return Err(DataError::Config(
                    "JSONL source changed while fitting its BPE sample".to_owned(),
                ));
            }
            reservoir[slot] = Some(BpeReservoirDocument {
                document_index,
                bytes: sampled.excerpt,
            });
        }
    }

    let mut documents: Vec<_> = reservoir.into_iter().flatten().collect();
    documents.sort_by_key(|document| document.document_index);
    Ok(documents
        .into_iter()
        .map(|document| document.bytes.into_iter().map(u32::from).collect())
        .collect())
}

fn truncate_utf8_prefix(bytes: &mut Vec<u8>, max_bytes: usize) {
    if bytes.len() <= max_bytes {
        return;
    }
    let valid_len = match std::str::from_utf8(&bytes[..max_bytes]) {
        Ok(_) => max_bytes,
        Err(error) => error.valid_up_to(),
    };
    bytes.truncate(valid_len);
}

fn bpe_reservoir_slot(
    rng_state: &mut u64,
    seen_documents: &mut u64,
    capacity: usize,
) -> Result<Option<usize>, DataError> {
    let document_index = *seen_documents;
    *seen_documents = seen_documents
        .checked_add(1)
        .ok_or_else(|| DataError::Config("BPE sample document count overflows u64".into()))?;
    if document_index < capacity as u64 {
        return Ok(Some(document_index as usize));
    }
    let draw = random_below(rng_state, *seen_documents)?;
    Ok((draw < capacity as u64).then_some(draw as usize))
}

/// Deterministic SplitMix64 plus rejection sampling avoids modulo bias in the
/// bounded draw. The sample repeats for the same ordered source documents.
fn random_below(state: &mut u64, upper: u64) -> Result<u64, DataError> {
    if upper == 0 {
        return Err(DataError::Config(
            "BPE reservoir random bound must be positive".to_owned(),
        ));
    }
    let threshold = upper.wrapping_neg() % upper;
    loop {
        *state = state.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut value = *state;
        value = (value ^ (value >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        value = (value ^ (value >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        value ^= value >> 31;
        if value >= threshold {
            return Ok(value % upper);
        }
    }
}

/// Read and validate one text line while retaining at most `max_bytes` from
/// its beginning. The complete line is still consumed before returning so
/// malformed UTF-8 outside the sampled prefix remains an input error.
fn read_bounded_text_sample_line<R: BufRead>(
    reader: &mut R,
    path: &Path,
    max_bytes: usize,
) -> Result<Option<BoundedTextSampleLine>, DataError> {
    let mut prefix = Vec::with_capacity(max_bytes.min(BPE_STREAM_CHUNK_BYTES));
    let mut pending_utf8 = Vec::with_capacity(4);
    let mut all_whitespace = true;
    let mut payload_end = 0u64;
    let mut offset = 0u64;
    let mut saw_line = false;

    loop {
        let (consume, segment_len, has_newline) = {
            let bytes = reader.fill_buf().map_err(|source| DataError::Io {
                path: path.to_path_buf(),
                source,
            })?;
            if bytes.is_empty() {
                (0, 0, false)
            } else if let Some(newline) = bytes.iter().position(|&byte| byte == b'\n') {
                (newline + 1, newline, true)
            } else {
                (bytes.len(), bytes.len(), false)
            }
        };
        if consume == 0 {
            break;
        }
        saw_line = true;
        {
            let bytes = reader.fill_buf().map_err(|source| DataError::Io {
                path: path.to_path_buf(),
                source,
            })?;
            let segment = &bytes[..segment_len];
            let prefix_remaining = max_bytes.saturating_sub(prefix.len());
            let prefix_len = segment.len().min(prefix_remaining);
            prefix.extend_from_slice(&segment[..prefix_len]);
            if let Some(last_non_cr) = segment.iter().rposition(|&byte| byte != b'\r') {
                payload_end = offset.checked_add(last_non_cr as u64 + 1).ok_or_else(|| {
                    DataError::Config("text source byte offset overflows u64".to_owned())
                })?;
            }
            validate_utf8_chunk(segment, &mut pending_utf8, &mut all_whitespace).map_err(|_| {
                DataError::Io {
                    path: path.to_path_buf(),
                    source: io::Error::new(io::ErrorKind::InvalidData, "input is not UTF-8"),
                }
            })?;
        }
        reader.consume(consume);
        offset = offset
            .checked_add(consume as u64)
            .ok_or_else(|| DataError::Config("text source byte offset overflows u64".to_owned()))?;
        if has_newline {
            break;
        }
    }

    if !saw_line {
        return Ok(None);
    }
    if !pending_utf8.is_empty() {
        return Err(DataError::Io {
            path: path.to_path_buf(),
            source: io::Error::new(io::ErrorKind::InvalidData, "input is not UTF-8"),
        });
    }

    // `read_line` used to remove every trailing CR as well as its line feed.
    // `payload_end` points at the final byte that is not a CR, so clipping the
    // prefix here preserves that exact document text without retaining the
    // potentially huge line.
    let payload_prefix_len = usize::try_from(payload_end)
        .unwrap_or(usize::MAX)
        .min(prefix.len());
    prefix.truncate(payload_prefix_len);
    let excerpt_len = match std::str::from_utf8(&prefix) {
        Ok(text) => text.len(),
        Err(error) if error.error_len().is_none() => error.valid_up_to(),
        Err(_) => unreachable!("the full line was validated before sampling"),
    };
    prefix.truncate(excerpt_len);

    Ok(Some(BoundedTextSampleLine {
        truncated: (excerpt_len as u64) < payload_end,
        excerpt: prefix,
        all_whitespace,
    }))
}

#[cfg(test)]
mod bounded_text_fit_tests {
    use super::{DataError, read_bounded_text_sample_line};
    use std::io::{BufReader, Cursor, ErrorKind};
    use std::path::Path;

    #[test]
    fn text_sample_retains_only_the_prefix_and_preserves_trim_and_utf8_rules() {
        let mut bytes = "\u{2003}\r\r\n你xy\nliteral\r\r\n".as_bytes().to_vec();
        bytes.resize(bytes.len() + 2 * 1024 * 1024, b'a');
        bytes.extend_from_slice(b"\r\r\n");
        let mut reader = BufReader::with_capacity(1, Cursor::new(bytes));
        let path = Path::new("bpe.txt");

        let whitespace = read_bounded_text_sample_line(&mut reader, path, 3)
            .unwrap()
            .unwrap();
        assert!(whitespace.all_whitespace);
        assert_eq!(whitespace.excerpt, "\u{2003}".as_bytes());
        assert!(!whitespace.truncated);

        let unicode = read_bounded_text_sample_line(&mut reader, path, 3)
            .unwrap()
            .unwrap();
        assert!(!unicode.all_whitespace);
        assert_eq!(unicode.excerpt, "你".as_bytes());
        assert!(unicode.truncated);

        let trimmed_cr = read_bounded_text_sample_line(&mut reader, path, 8)
            .unwrap()
            .unwrap();
        assert_eq!(trimmed_cr.excerpt, b"literal");
        assert!(!trimmed_cr.truncated);

        let long_line = read_bounded_text_sample_line(&mut reader, path, 11)
            .unwrap()
            .unwrap();
        assert_eq!(long_line.excerpt, b"aaaaaaaaaaa");
        assert!(long_line.truncated);
        assert_eq!(long_line.excerpt.len(), 11);
    }

    #[test]
    fn text_sample_rejects_invalid_utf8_after_the_retained_prefix() {
        let mut reader = BufReader::with_capacity(1, Cursor::new(b"valid\xff\n"));
        let error =
            read_bounded_text_sample_line(&mut reader, Path::new("bpe.txt"), 2).unwrap_err();
        match error {
            DataError::Io { source, .. } => assert_eq!(source.kind(), ErrorKind::InvalidData),
            other => panic!("expected invalid UTF-8 IO error, got {other:?}"),
        }
    }
}

fn validate_utf8_chunk(
    chunk: &[u8],
    pending: &mut Vec<u8>,
    all_whitespace: &mut bool,
) -> Result<(), ()> {
    if pending.is_empty() {
        pending.extend_from_slice(chunk);
    } else {
        let mut combined = std::mem::take(pending);
        combined.extend_from_slice(chunk);
        match std::str::from_utf8(&combined) {
            Ok(text) => {
                *all_whitespace &= text.chars().all(char::is_whitespace);
                return Ok(());
            }
            Err(error) => {
                let valid = std::str::from_utf8(&combined[..error.valid_up_to()])
                    .expect("valid prefix is UTF-8");
                *all_whitespace &= valid.chars().all(char::is_whitespace);
                if error.error_len().is_some() {
                    return Err(());
                }
                pending.extend_from_slice(&combined[error.valid_up_to()..]);
                return Ok(());
            }
        }
    }

    match std::str::from_utf8(pending) {
        Ok(text) => {
            *all_whitespace &= text.chars().all(char::is_whitespace);
            pending.clear();
            Ok(())
        }
        Err(error) => {
            let valid = std::str::from_utf8(&pending[..error.valid_up_to()])
                .expect("valid prefix is UTF-8");
            *all_whitespace &= valid.chars().all(char::is_whitespace);
            if error.error_len().is_some() {
                return Err(());
            }
            let suffix = pending[error.valid_up_to()..].to_vec();
            *pending = suffix;
            Ok(())
        }
    }
}

#[cfg(test)]
mod legacy_cursor_tests {
    use super::{
        BPE_STREAM_CHUNK_BYTES, BYTE_VOCAB_SIZE, BatchConfig, BytePairTokenizer, DataError,
        DocumentFormat, LmBatchCursor, LmBatchStream, SPARSE_BPE_MIN_MERGES, SourceStamp,
        TextTokenizer, bpe_fast, bpe_sparse, fnv1a64,
    };
    use std::fs;
    use std::io::{self, Read};
    use std::path::PathBuf;
    use std::sync::atomic::{AtomicU64, Ordering};

    fn row(batch: crate::lm::TokenBatch) -> (Vec<usize>, Vec<i64>, Vec<bool>) {
        (batch.shape, batch.ids, batch.valid.data().to_vec())
    }

    fn temp_source(prefix: &str, text: &[u8]) -> PathBuf {
        static NEXT: AtomicU64 = AtomicU64::new(0);
        let sequence = NEXT.fetch_add(1, Ordering::Relaxed);
        let path = std::env::temp_dir().join(format!(
            "cra-general-{prefix}-{}-{sequence}.txt",
            std::process::id()
        ));
        fs::write(&path, text).expect("write cursor source");
        path
    }

    fn temp_jsonl(prefix: &str, text: &[u8]) -> PathBuf {
        static NEXT: AtomicU64 = AtomicU64::new(0);
        let sequence = NEXT.fetch_add(1, Ordering::Relaxed);
        let path = std::env::temp_dir().join(format!(
            "cra-general-{prefix}-{}-{sequence}.jsonl",
            std::process::id()
        ));
        fs::write(&path, text).expect("write JSONL source");
        path
    }

    fn collect_windows_with_cursor_resume(
        path: &std::path::Path,
        config: BatchConfig,
        tokenizer: TextTokenizer,
    ) -> Vec<Vec<i64>> {
        let mut stream =
            LmBatchStream::from_paths_with_tokenizer([path], config.clone(), tokenizer).unwrap();
        let mut windows = Vec::new();
        while let Some(batch) = stream.next() {
            let batch = batch.unwrap();
            let valid = batch
                .valid
                .data()
                .iter()
                .take(config.seq_len)
                .take_while(|&&value| value)
                .count();
            windows.push(batch.ids[..valid].to_vec());
            let cursor = stream.cursor().unwrap();
            assert_eq!(cursor.version, 4);
            assert!(cursor.bpe_mode.is_none());
            assert!(cursor.bpe_work_stack.is_empty());
            let cursor_json = serde_json::to_value(&cursor).unwrap();
            assert!(cursor_json.get("bpe_mode").is_none());
            assert!(cursor_json.get("bpe_work_stack").is_none());
            let bytes = cursor.to_bytes().unwrap();
            assert!(bytes.len() < 64 * 1024, "cursor retained a large document");
            let cursor = LmBatchCursor::from_bytes(&bytes).unwrap();
            stream = LmBatchStream::resume_with(cursor, [path], &config).unwrap();
        }
        windows
    }

    fn sparse_long_tokenizer() -> TextTokenizer {
        let merge_count = SPARSE_BPE_MIN_MERGES;
        let mut merges = Vec::with_capacity(merge_count);
        merges.push((u32::from(b'c'), u32::from(b'd')));
        for rank in 1..merge_count - 2 {
            merges.push(((BYTE_VOCAB_SIZE + rank - 1) as u32, u32::from(b'q')));
        }
        merges.push((u32::from(b'a'), u32::from(b'x')));
        merges.push((u32::from(b'b'), u32::from(b'x')));
        TextTokenizer::Bpe(BytePairTokenizer { merges })
    }

    fn sparse_ab_tokenizer() -> TextTokenizer {
        let merge_count = SPARSE_BPE_MIN_MERGES;
        let mut merges = Vec::with_capacity(merge_count);
        merges.push((u32::from(b'a'), u32::from(b'b')));
        for rank in 1..merge_count {
            merges.push(((BYTE_VOCAB_SIZE + rank - 1) as u32, u32::from(b'q')));
        }
        TextTokenizer::Bpe(BytePairTokenizer { merges })
    }

    fn collect_sparse_windows_with_cursor_resume(
        path: &std::path::Path,
        config: BatchConfig,
        tokenizer: TextTokenizer,
        expected: &[Vec<i64>],
        inspect_eof_stack: bool,
    ) {
        let mut stream =
            LmBatchStream::from_paths_with_tokenizer([path], config.clone(), tokenizer).unwrap();
        let mut actual = Vec::new();
        let mut saw_eof_stack = false;
        let mut checked_invalid_cursor = false;
        while let Some(batch) = stream.next() {
            let batch = batch.unwrap();
            let valid = batch
                .valid
                .data()
                .iter()
                .take(config.seq_len)
                .take_while(|&&value| value)
                .count();
            actual.push(batch.ids[..valid].to_vec());
            let cursor = stream.cursor().unwrap();
            if cursor.streaming_text.is_some() || cursor.streaming_jsonl.is_some() {
                assert_eq!(cursor.version, 5);
                assert_eq!(cursor.bpe_mode, Some(bpe_sparse::BpeStreamMode::SparseV1));
                assert_eq!(cursor.streaming_tokens.len(), 1);
            } else {
                assert_eq!(cursor.version, 4);
                assert_eq!(cursor.bpe_mode, None);
                assert!(cursor.bpe_work_stack.is_empty());
            }
            if cursor.bpe_flush_rank == Some(SPARSE_BPE_MIN_MERGES - 1)
                && !cursor.bpe_work_stack.is_empty()
            {
                assert_eq!(cursor.bpe_work_stack[0].rank, SPARSE_BPE_MIN_MERGES);
                saw_eof_stack = true;
                if !checked_invalid_cursor {
                    let mut invalid = cursor.clone();
                    invalid.bpe_mode = None;
                    assert!(LmBatchStream::from_cursor(invalid).is_err());

                    let mut invalid = cursor.clone();
                    invalid.bpe_work_stack[0].rank = SPARSE_BPE_MIN_MERGES + 1;
                    assert!(LmBatchStream::from_cursor(invalid).is_err());

                    let mut invalid = cursor.clone();
                    invalid.bpe_work_stack = vec![
                        bpe_sparse::BpeWorkItem {
                            rank: SPARSE_BPE_MIN_MERGES,
                            token: u32::from(b'a'),
                        },
                        bpe_sparse::BpeWorkItem {
                            rank: 0,
                            token: u32::from(b'z'),
                        },
                    ];
                    assert!(LmBatchStream::from_cursor(invalid).is_err());

                    let mut invalid = cursor.clone();
                    invalid.streaming_tokens.push(i64::from(b'z'));
                    assert!(LmBatchStream::from_cursor(invalid).is_err());

                    let mut invalid = cursor.clone();
                    invalid.bpe_pending_tokens = match &invalid.tokenizer {
                        TextTokenizer::Bpe(tokenizer) => tokenizer
                            .merges
                            .iter()
                            .map(|(left, _)| Some(*left))
                            .collect(),
                        TextTokenizer::Byte => unreachable!(),
                    };
                    invalid.bpe_flush_rank = None;
                    invalid.bpe_work_stack = vec![
                        bpe_sparse::BpeWorkItem {
                            rank: SPARSE_BPE_MIN_MERGES,
                            token: u32::from(b'a'),
                        },
                        bpe_sparse::BpeWorkItem {
                            rank: SPARSE_BPE_MIN_MERGES,
                            token: u32::from(b'b'),
                        },
                    ];
                    assert!(LmBatchStream::from_cursor(invalid).is_err());

                    let mut invalid = cursor.clone();
                    invalid.version = 4;
                    invalid.bpe_mode = None;
                    assert!(LmBatchStream::from_cursor(invalid).is_err());
                    checked_invalid_cursor = true;
                }
            }
            let encoded = cursor.to_bytes().unwrap();
            assert!(encoded.len() < 1024 * 1024);
            let cursor = LmBatchCursor::from_bytes(&encoded).unwrap();
            stream = LmBatchStream::resume_with(cursor, [path], &config).unwrap();
        }
        assert_eq!(actual, expected);
        if inspect_eof_stack {
            assert!(saw_eof_stack, "expected a saved EOF continuation stack");
            assert!(checked_invalid_cursor);
        }
    }

    fn checksum_json_cursor(value: &serde_json::Value) -> Vec<u8> {
        let payload = serde_json::to_vec(value).expect("serialize cursor fixture");
        let mut encoded = Vec::with_capacity(16 + payload.len());
        encoded.extend_from_slice(b"CRADAT01");
        encoded.extend_from_slice(&fnv1a64(&payload).to_le_bytes());
        encoded.extend_from_slice(&payload);
        encoded
    }

    fn expected_windows(tokens: &[i64], seq_len: usize) -> Vec<Vec<i64>> {
        let stride = seq_len - 1;
        (0..tokens.len().saturating_sub(1))
            .step_by(stride)
            .map(|start| tokens[start..(start + seq_len).min(tokens.len())].to_vec())
            .collect()
    }

    #[test]
    fn version_one_cursor_drains_saved_document_then_streams_next_line() {
        static NEXT: AtomicU64 = AtomicU64::new(0);
        let sequence = NEXT.fetch_add(1, Ordering::Relaxed);
        let path = std::env::temp_dir().join(format!(
            "cra-general-v1-cursor-{}-{sequence}.txt",
            std::process::id()
        ));
        let source = "abcdefghij\nklmnopqrstuv\n";
        fs::write(&path, source).expect("write cursor source");
        let config = BatchConfig::new(1, 4).expect("valid config");

        let mut baseline = LmBatchStream::from_path(&path, config.clone()).unwrap();
        let first = row(baseline.next().unwrap().unwrap());
        assert_eq!(first.1, vec![97, 98, 99, 100]);
        let expected_tail = baseline
            .map(|batch| row(batch.unwrap()))
            .collect::<Vec<_>>();

        // This is the state emitted by a version 1 cursor after it yielded the
        // first window from the first complete in-memory document.
        let metadata = fs::metadata(&path).unwrap();
        let modified = metadata
            .modified()
            .unwrap()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap();
        let cursor = LmBatchCursor {
            version: 1,
            source_version: None,
            paths: vec![PathBuf::from(&path)],
            source_stamps: vec![SourceStamp {
                length: metadata.len(),
                modified_seconds: modified.as_secs(),
                modified_nanos: modified.subsec_nanos(),
            }],
            config,
            tokenizer: TextTokenizer::Byte,
            next_path: 1,
            current_path_index: Some(0),
            current_format: DocumentFormat::Text,
            line_number: 1,
            reader_offset: Some("abcdefghij\n".len() as u64),
            document_ids: b"abcdefghij".iter().map(|byte| i64::from(*byte)).collect(),
            next_window: 3,
            yielded_batches: 1,
            exhausted: false,
            streaming_text: None,
            streaming_jsonl: None,
            streaming_tokens: Vec::new(),
            bpe_pending_tokens: Vec::new(),
            bpe_mode: None,
            bpe_work_stack: Vec::new(),
            bpe_flush_rank: None,
            bpe_input_pending: Vec::new(),
            shuffle: None,
        };

        // Remove fields that did not exist in the v1 JSON cursor format.
        let mut old_json = serde_json::to_value(cursor).unwrap();
        let object = old_json.as_object_mut().unwrap();
        object.remove("streaming_text");
        object.remove("streaming_jsonl");
        object.remove("streaming_tokens");
        object.remove("bpe_pending_tokens");
        object.remove("bpe_flush_rank");
        object.remove("bpe_input_pending");
        let payload = serde_json::to_vec(&old_json).unwrap();
        let mut encoded = Vec::with_capacity(16 + payload.len());
        encoded.extend_from_slice(b"CRADAT01");
        encoded.extend_from_slice(&fnv1a64(&payload).to_le_bytes());
        encoded.extend_from_slice(&payload);

        let decoded = LmBatchCursor::from_bytes(&encoded).expect("decode old cursor fixture");
        let resumed = LmBatchStream::from_cursor(decoded).expect("restore old cursor");
        let actual_tail = resumed.map(|batch| row(batch.unwrap())).collect::<Vec<_>>();
        assert_eq!(actual_tail, expected_tail);
        fs::remove_file(path).unwrap();
    }

    #[test]
    fn ranked_bpe_stream_matches_full_encoding_across_chunk_boundary_and_each_resume() {
        let merges = vec![(99, 98), (0, 0), (256, 99), (0, 0), (258, 99), (97, 258)];
        let tokenizer = TextTokenizer::Bpe(BytePairTokenizer { merges });
        let counterexample = "ccbbbbbcbacbcbbacaccbabbbaaabaabbacbccb";
        let mut text = "z".repeat(BPE_STREAM_CHUNK_BYTES - 1);
        text.push_str(counterexample);
        let remaining = bpe_fast::MAX_FAST_BPE_BYTES + 1 - text.len();
        text.push_str(&"z".repeat(remaining));
        assert_eq!(text.len(), bpe_fast::MAX_FAST_BPE_BYTES + 1);
        let path = temp_source("bpe-rank-boundary", format!("{text}\n").as_bytes());
        let tokens = tokenizer.encode(&text);
        assert!(
            tokens.contains(&261),
            "regression input must form token 261"
        );
        let seq_len = 4096;
        let expected = expected_windows(&tokens, seq_len);
        let config = BatchConfig::new(1, seq_len).unwrap();
        let mut stream =
            LmBatchStream::from_paths_with_tokenizer([&path], config.clone(), tokenizer).unwrap();
        let mut actual = Vec::new();
        while let Some(batch) = stream.next() {
            let batch = batch.unwrap();
            let valid = batch
                .valid
                .data()
                .iter()
                .take(seq_len)
                .take_while(|&&value| value)
                .count();
            actual.push(batch.ids[..valid].to_vec());
            let cursor = stream.cursor().unwrap();
            if actual.len() == 1 {
                assert!(!cursor.bpe_input_pending.is_empty());
                let mut invalid = cursor.clone();
                invalid.bpe_pending_tokens[0] = Some(256);
                assert!(LmBatchStream::from_cursor(invalid).is_err());

                let mut invalid = cursor.clone();
                invalid.bpe_input_pending[0] ^= 1;
                assert!(LmBatchStream::from_cursor(invalid).is_err());

                let mut invalid = cursor.clone();
                invalid.bpe_flush_rank = Some(invalid.bpe_pending_tokens.len() + 1);
                assert!(LmBatchStream::from_cursor(invalid).is_err());
            }
            let encoded_cursor = cursor.to_bytes().unwrap();
            assert!(encoded_cursor.len() < 64 * 1024);
            let cursor = LmBatchCursor::from_bytes(&encoded_cursor).unwrap();
            stream = LmBatchStream::resume_with(cursor, [&path], &config).unwrap();
        }
        assert_eq!(actual, expected);
        fs::remove_file(path).unwrap();
    }

    #[test]
    fn sparse_v1_plain_and_jsonl_resume_every_window_through_eof_cascade() {
        let seq_len = 4096;
        let stride = seq_len - 1;
        let pre_eof_tokens = stride * 65;
        let filler_len = pre_eof_tokens - 1;
        assert!(filler_len + 3 > bpe_fast::MAX_FAST_BPE_BYTES);
        let text = format!("{}aba", "z".repeat(filler_len));
        let expected_tokens: Vec<i64> = text
            .as_bytes()
            .iter()
            .map(|byte| i64::from(*byte))
            .collect();
        let expected = expected_windows(&expected_tokens, seq_len);
        let tokenizer = sparse_long_tokenizer();
        let config = BatchConfig::new(1, seq_len).unwrap();

        let plain_path = temp_source("bpe-sparse-v5-long", format!("{text}\n").as_bytes());
        collect_sparse_windows_with_cursor_resume(
            &plain_path,
            config.clone(),
            tokenizer.clone(),
            &expected,
            true,
        );

        let json_path = temp_jsonl(
            "bpe-sparse-v5-jsonl",
            format!("{{\"text\":{}}}\n", serde_json::to_string(&text).unwrap()).as_bytes(),
        );
        let mut json_config = config;
        json_config.file_format = DocumentFormat::Jsonl;
        collect_sparse_windows_with_cursor_resume(
            &json_path,
            json_config,
            tokenizer,
            &expected,
            true,
        );
        fs::remove_file(plain_path).unwrap();
        fs::remove_file(json_path).unwrap();
    }

    #[test]
    fn jsonl_bpe_cursor_rejects_oversized_input_suffix_even_when_source_matches() {
        let text = "z".repeat(bpe_fast::MAX_FAST_BPE_BYTES + 16_384);
        let path = temp_jsonl(
            "bpe-jsonl-oversized-suffix",
            format!("{{\"text\":{}}}\n", serde_json::to_string(&text).unwrap()).as_bytes(),
        );
        let mut config = BatchConfig::new(1, 4096).unwrap();
        config.file_format = DocumentFormat::Jsonl;
        let mut stream =
            LmBatchStream::from_paths_with_tokenizer([&path], config, sparse_long_tokenizer())
                .unwrap();
        // Advance beyond one input chunk: the forged suffix below consists of
        // real decoded source bytes, but is larger than any writer can retain.
        for _ in 0..3 {
            stream.next().unwrap().unwrap();
        }
        let cursor = stream.cursor().unwrap();
        assert!(
            cursor.streaming_jsonl.as_ref().unwrap().spool_offset > BPE_STREAM_CHUNK_BYTES as u64
        );
        assert!(cursor.bpe_work_stack.is_empty());
        for version in [4, 5] {
            let mut invalid = cursor.clone();
            invalid.version = version;
            if version == 4 {
                invalid.bpe_mode = None;
            }
            invalid.bpe_input_pending = vec![b'z'; BPE_STREAM_CHUNK_BYTES + 1];
            match LmBatchStream::from_cursor(invalid) {
                Err(DataError::Config(message)) => {
                    assert!(message.contains("invalid streaming JSONL cursor state"))
                }
                _ => panic!("oversized JSONL BPE input suffix was not rejected"),
            }
        }
        fs::remove_file(path).unwrap();
    }

    #[test]
    fn sparse_v1_real_rank_zero_merge_crosses_stream_chunk_and_matches_full_encode() {
        let pair_count = bpe_fast::MAX_FAST_BPE_BYTES / 2 + 4096;
        let text = format!(
            "{}{}",
            "z".repeat(BPE_STREAM_CHUNK_BYTES - 1),
            "ab".repeat(pair_count)
        );
        assert!(text.len() > bpe_fast::MAX_FAST_BPE_BYTES);
        assert_eq!(text.as_bytes()[BPE_STREAM_CHUNK_BYTES - 1], b'a');
        assert_eq!(text.as_bytes()[BPE_STREAM_CHUNK_BYTES], b'b');

        let tokenizer = sparse_ab_tokenizer();
        let TextTokenizer::Bpe(bpe_tokenizer) = &tokenizer else {
            unreachable!();
        };
        let expected_tokens =
            bpe_fast::encode_full_linked_for_test(text.as_bytes(), &bpe_tokenizer.merges);
        let mut analytical = vec![i64::from(b'z'); BPE_STREAM_CHUNK_BYTES - 1];
        analytical.extend(std::iter::repeat_n(256_i64, pair_count));
        assert_eq!(expected_tokens, analytical);
        let expected = expected_windows(&expected_tokens, 4096);

        let path = temp_source("bpe-sparse-v5-real-merge", format!("{text}\n").as_bytes());
        let config = BatchConfig::new(1, 4096).unwrap();
        collect_sparse_windows_with_cursor_resume(&path, config, tokenizer, &expected, false);
        fs::remove_file(path).unwrap();
    }

    #[test]
    fn sparse_v1_cursor_resumes_stack_and_unread_input_suffix_together() {
        let tokenizer = sparse_long_tokenizer();
        let config = BatchConfig::new(1, 4096).unwrap();
        let text = format!(
            "{}ab{}",
            "z".repeat(4095),
            "z".repeat(bpe_fast::MAX_FAST_BPE_BYTES + BPE_STREAM_CHUNK_BYTES)
        );
        let expected_tokens: Vec<i64> = text
            .as_bytes()
            .iter()
            .map(|byte| i64::from(*byte))
            .collect();
        let expected = expected_windows(&expected_tokens, config.seq_len);
        let path = temp_source(
            "bpe-sparse-v5-stack-and-input",
            format!("{text}\n").as_bytes(),
        );

        let mut stream =
            LmBatchStream::from_paths_with_tokenizer([&path], config.clone(), tokenizer).unwrap();
        let first = stream.next().unwrap().unwrap();
        let valid = first
            .valid
            .data()
            .iter()
            .take(config.seq_len)
            .take_while(|&&value| value)
            .count();
        assert_eq!(valid, config.seq_len);
        assert_eq!(first.ids[..valid], expected[0]);
        let mut actual = vec![first.ids[..valid].to_vec()];
        let cursor = stream.cursor().unwrap();
        assert_eq!(cursor.version, 5);
        assert_eq!(cursor.bpe_mode, Some(bpe_sparse::BpeStreamMode::SparseV1));
        assert_eq!(cursor.bpe_work_stack.len(), 1);
        assert_eq!(cursor.bpe_work_stack[0].rank, SPARSE_BPE_MIN_MERGES - 1);
        assert_eq!(cursor.bpe_work_stack[0].token, u32::from(b'b'));
        assert!(!cursor.bpe_input_pending.is_empty());
        assert!(cursor.bpe_flush_rank.is_none());

        // A rank-zero continuation cannot survive a yielded window: the
        // source byte must already have been consumed by step().
        let mut invalid = cursor.clone();
        invalid.bpe_work_stack[0].rank = 0;
        assert!(LmBatchStream::from_cursor(invalid).is_err());

        // Paused work is a depth-first continuation: every newer item must
        // start strictly after the item below it on the stack.
        let mut invalid = cursor.clone();
        invalid.bpe_work_stack.push(invalid.bpe_work_stack[0]);
        assert!(LmBatchStream::from_cursor(invalid).is_err());

        let bytes = cursor.to_bytes().unwrap();
        let cursor = LmBatchCursor::from_bytes(&bytes).unwrap();
        let mut resumed = LmBatchStream::resume_with(cursor, [&path], &config).unwrap();
        while let Some(batch) = resumed.next() {
            let batch = batch.unwrap();
            let valid = batch
                .valid
                .data()
                .iter()
                .take(config.seq_len)
                .take_while(|&&value| value)
                .count();
            actual.push(batch.ids[..valid].to_vec());
            let bytes = resumed.cursor().unwrap().to_bytes().unwrap();
            let cursor = LmBatchCursor::from_bytes(&bytes).unwrap();
            resumed = LmBatchStream::resume_with(cursor, [&path], &config).unwrap();
        }
        assert_eq!(actual, expected);
        fs::remove_file(path).unwrap();
    }

    #[test]
    fn version_four_large_bpe_cursor_stays_legacy_until_document_end() {
        let seq_len = 4096;
        let stride = seq_len - 1;
        let text_len = 1 + stride * 65;
        assert!(text_len > bpe_fast::MAX_FAST_BPE_BYTES);
        let text = "z".repeat(text_len);
        let path = temp_source("bpe-v4-large-legacy", format!("{text}\n").as_bytes());
        let tokenizer = sparse_long_tokenizer();
        let expected_tokens: Vec<i64> = text
            .as_bytes()
            .iter()
            .map(|byte| i64::from(*byte))
            .collect();
        let expected = expected_windows(&expected_tokens, seq_len);
        let config = BatchConfig::new(1, seq_len).unwrap();
        let mut stream =
            LmBatchStream::from_paths_with_tokenizer([&path], config.clone(), tokenizer).unwrap();
        let mut actual = Vec::new();
        let mut saved = None;
        while let Some(batch) = stream.next() {
            let batch = batch.unwrap();
            let valid = batch
                .valid
                .data()
                .iter()
                .take(seq_len)
                .take_while(|&&value| value)
                .count();
            actual.push(batch.ids[..valid].to_vec());
            let cursor = stream.cursor().unwrap();
            if cursor.streaming_text.is_some()
                && cursor.reader_offset
                    == cursor
                        .streaming_text
                        .as_ref()
                        .map(|document| document.payload_end)
                && cursor.bpe_flush_rank.is_none()
                && cursor.bpe_input_pending.is_empty()
            {
                saved = Some(cursor);
                break;
            }
        }
        assert_eq!(actual, expected);
        let mut legacy_cursor = saved.expect("checkpoint immediately before legacy EOF flush");
        assert_eq!(legacy_cursor.version, 5);
        assert_eq!(
            legacy_cursor.bpe_mode,
            Some(bpe_sparse::BpeStreamMode::SparseV1)
        );
        assert!(legacy_cursor.bpe_work_stack.is_empty());
        // Construct a v4 cursor from this equivalent state to exercise the
        // current reader's legacy-mode migration; this is not a golden file
        // produced by an older binary.
        legacy_cursor.version = 4;
        legacy_cursor.bpe_mode = None;
        legacy_cursor.bpe_work_stack.clear();
        let mut resumed = LmBatchStream::resume_with(legacy_cursor, [&path], &config).unwrap();
        assert_eq!(resumed.bpe_mode, Some(bpe_sparse::BpeStreamMode::LegacyV4));
        assert!(resumed.next().is_none());
        assert!(resumed.bpe_mode.is_none());
        fs::remove_file(path).unwrap();
    }

    #[test]
    fn version_four_high_vocab_cursor_preserves_real_legacy_non_left_pending() {
        let text = "z".repeat(bpe_fast::MAX_FAST_BPE_BYTES + 16_384);
        let path = temp_source("bpe-v4-real-legacy", format!("{text}\n").as_bytes());
        let config = BatchConfig::new(1, 4).unwrap();
        let tokenizer = sparse_long_tokenizer();
        let mut original =
            LmBatchStream::from_paths_with_tokenizer([&path], config.clone(), tokenizer).unwrap();

        // Initialize exactly the old rank-by-rank stream, including pending
        // tokens which are not the left operand of their corresponding rule.
        assert!(original.ensure_reader().unwrap());
        original.streaming_text = original.scan_next_streaming_text_document().unwrap();
        assert!(original.streaming_text.is_some());
        original.bpe_mode = Some(bpe_sparse::BpeStreamMode::LegacyV4);
        original.bpe_pending_tokens = vec![None; SPARSE_BPE_MIN_MERGES];
        original.next().unwrap().unwrap();
        let cursor = original.cursor().unwrap();
        assert_eq!(cursor.version, 4);
        let TextTokenizer::Bpe(tokenizer) = &cursor.tokenizer else {
            unreachable!()
        };
        assert!(
            cursor
                .bpe_pending_tokens
                .iter()
                .zip(&tokenizer.merges)
                .any(|(pending, (left, _))| pending.is_some_and(|token| token != *left))
        );

        let cursor = LmBatchCursor::from_bytes(&cursor.to_bytes().unwrap()).unwrap();
        let mut resumed = LmBatchStream::resume_with(cursor, [&path], &config).unwrap();
        assert_eq!(resumed.bpe_mode, Some(bpe_sparse::BpeStreamMode::LegacyV4));
        for _ in 0..3 {
            assert_eq!(
                row(original.next().unwrap().unwrap()),
                row(resumed.next().unwrap().unwrap())
            );
            assert_eq!(
                original.cursor().unwrap().to_bytes().unwrap(),
                resumed.cursor().unwrap().to_bytes().unwrap()
            );
        }
        fs::remove_file(path).unwrap();
    }

    #[test]
    fn long_jsonl_byte_records_are_spooled_and_resume_between_windows() {
        let text = format!(
            "{}你\\n{}",
            "abcxyz".repeat(25_000),
            "qwerty".repeat(25_000)
        );
        let line = format!("{{\"text\":{}}}\n", serde_json::to_string(&text).unwrap());
        let path = temp_jsonl("jsonl-byte-long", line.as_bytes());
        let mut config = BatchConfig::new(1, 8192).unwrap();
        config.file_format = DocumentFormat::Jsonl;
        let tokenizer = TextTokenizer::Byte;
        let expected = expected_windows(&tokenizer.encode(&text), config.seq_len);
        let actual = collect_windows_with_cursor_resume(&path, config, tokenizer);
        assert_eq!(actual, expected);
        fs::remove_file(path).unwrap();
    }

    #[test]
    fn long_jsonl_bpe_records_resume_and_handle_duplicate_text_keys() {
        let text = "ab".repeat(bpe_fast::MAX_FAST_BPE_BYTES / 2 + 8192);
        let json_text = serde_json::to_string(&text).unwrap();
        // The first value is intentionally much shorter; serde_json::Value
        // keeps the last duplicate field and the spool scanner must do the same.
        let line = format!("{{\"text\":\"ignored\",\"text\":{json_text}}}\n");
        let path = temp_jsonl("jsonl-bpe-long", line.as_bytes());
        let mut config = BatchConfig::new(1, 4096).unwrap();
        config.file_format = DocumentFormat::Jsonl;
        let tokenizer = TextTokenizer::Bpe(BytePairTokenizer {
            merges: vec![(b'a' as u32, b'b' as u32)],
        });
        let expected = expected_windows(&tokenizer.encode(&text), config.seq_len);
        let actual = collect_windows_with_cursor_resume(&path, config, tokenizer);
        assert_eq!(actual, expected);
        fs::remove_file(path).unwrap();
    }

    #[test]
    fn jsonl_empty_and_one_token_records_do_not_join_or_block_following_text() {
        let long = "xy".repeat(bpe_fast::MAX_FAST_BPE_BYTES / 2 + 4096);
        let json = format!(
            "{{\"text\":\"\"}}\n{{\"text\":\"x\"}}\n{{\"text\":{}}}\n",
            serde_json::to_string(&long).unwrap()
        );
        let json_path = temp_jsonl("jsonl-short-before-long", json.as_bytes());
        let text_path = temp_source("jsonl-to-text-boundary", b"zzzzzzzzzzzz\n");
        let mut config = BatchConfig::new(1, 4096).unwrap();
        config.file_format = DocumentFormat::Auto;
        let tokenizer = TextTokenizer::Bpe(BytePairTokenizer {
            merges: vec![(b'x' as u32, b'y' as u32)],
        });
        let mut expected = expected_windows(&tokenizer.encode(&long), config.seq_len);
        expected.extend(expected_windows(
            &tokenizer.encode("zzzzzzzzzzzz"),
            config.seq_len,
        ));
        let mut stream = LmBatchStream::from_paths_with_tokenizer(
            [&json_path, &text_path],
            config.clone(),
            tokenizer,
        )
        .unwrap();
        let mut actual = Vec::new();
        while let Some(batch) = stream.next() {
            let batch = batch.unwrap();
            let valid = batch
                .valid
                .data()
                .iter()
                .take(config.seq_len)
                .take_while(|&&value| value)
                .count();
            actual.push(batch.ids[..valid].to_vec());
            let cursor =
                LmBatchCursor::from_bytes(&stream.cursor().unwrap().to_bytes().unwrap()).unwrap();
            stream = LmBatchStream::resume_with(cursor, [&json_path, &text_path], &config).unwrap();
        }
        assert_eq!(actual, expected);
        fs::remove_file(json_path).unwrap();
        fs::remove_file(text_path).unwrap();
    }

    #[test]
    fn malformed_jsonl_suffix_errors_before_any_training_window() {
        let record = format!("{{\"text\":\"{}\",\"extra\":]}}\n", "x".repeat(40_000));
        let path = temp_jsonl("jsonl-malformed-suffix", record.as_bytes());
        let mut config = BatchConfig::new(1, 1024).unwrap();
        config.file_format = DocumentFormat::Jsonl;
        let mut stream = LmBatchStream::from_path(&path, config).unwrap();
        assert!(stream.next().unwrap().is_err());
        assert!(stream.next().is_none());
        fs::remove_file(path).unwrap();
    }

    #[test]
    fn short_single_token_bpe_document_does_not_force_next_long_line_into_memory() {
        let long_document = "z".repeat(bpe_fast::MAX_FAST_BPE_BYTES + 1);
        let source = format!("ab\n{long_document}\n");
        let path = temp_source("bpe-mixed-length", source.as_bytes());
        let tokenizer = TextTokenizer::Bpe(BytePairTokenizer {
            merges: vec![(97, 98)],
        });
        let seq_len = 4096;
        let config = BatchConfig::new(1, seq_len).unwrap();
        let expected_tokens = tokenizer.encode(&long_document);
        let expected = expected_windows(&expected_tokens, seq_len);
        let mut stream =
            LmBatchStream::from_paths_with_tokenizer([&path], config.clone(), tokenizer).unwrap();
        let first = stream.next().unwrap().unwrap();
        let valid = first
            .valid
            .data()
            .iter()
            .take(seq_len)
            .take_while(|&&value| value)
            .count();
        let mut actual = vec![first.ids[..valid].to_vec()];

        // The one-token short document was skipped. This checkpoint belongs
        // to the following long line's streaming transducer.
        let bytes = stream.cursor().unwrap().to_bytes().unwrap();
        let cursor = LmBatchCursor::from_bytes(&bytes).unwrap();
        assert!(cursor.streaming_text.is_some());
        let mut resumed = LmBatchStream::resume_with(cursor, [&path], &config).unwrap();
        while let Some(batch) = resumed.next() {
            let batch = batch.unwrap();
            let valid = batch
                .valid
                .data()
                .iter()
                .take(seq_len)
                .take_while(|&&value| value)
                .count();
            actual.push(batch.ids[..valid].to_vec());
        }
        assert_eq!(actual, expected);
        fs::remove_file(path).unwrap();
    }

    #[test]
    fn version_two_bpe_cursor_drains_its_saved_document_before_streaming() {
        let path = temp_source("v2-bpe", b"abababab\ncdcdcdcd\n");
        let tokenizer = TextTokenizer::Bpe(BytePairTokenizer {
            merges: vec![(97, 98)],
        });
        let config = BatchConfig::new(1, 3).unwrap();
        let mut baseline =
            LmBatchStream::from_paths_with_tokenizer([&path], config.clone(), tokenizer).unwrap();
        baseline.next().unwrap().unwrap();
        let expected_tail = baseline
            .map(|batch| row(batch.unwrap()))
            .collect::<Vec<_>>();

        let mut source = LmBatchStream::from_path(&path, config.clone()).unwrap();
        source.next().unwrap().unwrap();
        let mut value = serde_json::to_value(source.cursor().unwrap()).unwrap();
        let object = value.as_object_mut().unwrap();
        object.insert("version".to_owned(), serde_json::Value::from(2));
        object.insert(
            "tokenizer".to_owned(),
            serde_json::to_value(TextTokenizer::Bpe(BytePairTokenizer {
                merges: vec![(97, 98)],
            }))
            .unwrap(),
        );
        object.insert(
            "document_ids".to_owned(),
            serde_json::json!([256, 256, 256, 256]),
        );
        object.insert("next_window".to_owned(), serde_json::Value::from(2));
        object.insert("streaming_text".to_owned(), serde_json::Value::Null);
        object.insert("streaming_tokens".to_owned(), serde_json::json!([]));
        object.insert(
            "reader_offset".to_owned(),
            serde_json::Value::from("abababab\n".len() as u64),
        );
        object.remove("bpe_pending_tokens");
        object.remove("bpe_flush_rank");
        object.remove("bpe_input_pending");

        let cursor = LmBatchCursor::from_bytes(&checksum_json_cursor(&value)).unwrap();
        let resumed = LmBatchStream::resume_with(cursor, [&path], &config).unwrap();
        let actual_tail = resumed.map(|batch| row(batch.unwrap())).collect::<Vec<_>>();
        assert_eq!(actual_tail, expected_tail);
        fs::remove_file(path).unwrap();
    }

    #[test]
    fn version_three_bpe_jsonl_cursor_drains_the_saved_record() {
        static NEXT: AtomicU64 = AtomicU64::new(0);
        let sequence = NEXT.fetch_add(1, Ordering::Relaxed);
        let path = std::env::temp_dir().join(format!(
            "cra-general-bpe-jsonl-{}-{sequence}.jsonl",
            std::process::id()
        ));
        fs::write(&path, "{\"text\":\"abababab\"}\n{\"text\":\"cdcdcdcd\"}\n").unwrap();
        let tokenizer = TextTokenizer::Bpe(BytePairTokenizer {
            merges: vec![(97, 98)],
        });
        let config = BatchConfig::new(1, 3).unwrap();
        let mut baseline =
            LmBatchStream::from_paths_with_tokenizer([&path], config.clone(), tokenizer.clone())
                .unwrap();
        baseline.next().unwrap().unwrap();
        let expected_tail = baseline
            .map(|batch| row(batch.unwrap()))
            .collect::<Vec<_>>();

        let mut stream =
            LmBatchStream::from_paths_with_tokenizer([&path], config.clone(), tokenizer).unwrap();
        stream.next().unwrap().unwrap();
        let cursor =
            LmBatchCursor::from_bytes(&stream.cursor().unwrap().to_bytes().unwrap()).unwrap();
        let resumed = LmBatchStream::resume_with(cursor, [&path], &config).unwrap();
        let actual_tail = resumed.map(|batch| row(batch.unwrap())).collect::<Vec<_>>();
        assert_eq!(actual_tail, expected_tail);
        fs::remove_file(path).unwrap();
    }

    #[test]
    fn jsonl_to_long_text_switch_uses_the_bpe_streaming_path() {
        static NEXT: AtomicU64 = AtomicU64::new(0);
        let sequence = NEXT.fetch_add(1, Ordering::Relaxed);
        let jsonl_path = std::env::temp_dir().join(format!(
            "cra-general-bpe-jsonl-switch-{}-{sequence}.jsonl",
            std::process::id()
        ));
        fs::write(&jsonl_path, "{\"text\":\"abababab\"}\n").unwrap();
        let long_document = "z".repeat(bpe_fast::MAX_FAST_BPE_BYTES + 1);
        let text_path = temp_source("bpe-jsonl-switch", format!("{long_document}\n").as_bytes());
        let tokenizer = TextTokenizer::Bpe(BytePairTokenizer {
            merges: vec![(97, 98)],
        });
        let seq_len = 4096;
        let config = BatchConfig::new(1, seq_len).unwrap();
        let mut expected = expected_windows(&tokenizer.encode("abababab"), seq_len);
        expected.extend(expected_windows(&tokenizer.encode(&long_document), seq_len));

        let mut stream = LmBatchStream::from_paths_with_tokenizer(
            [&jsonl_path, &text_path],
            config.clone(),
            tokenizer,
        )
        .unwrap();
        let mut actual = Vec::new();
        let cursor = loop {
            let batch = stream.next().unwrap().unwrap();
            let valid = batch
                .valid
                .data()
                .iter()
                .take(seq_len)
                .take_while(|&&value| value)
                .count();
            actual.push(batch.ids[..valid].to_vec());
            let cursor = stream.cursor().unwrap();
            if cursor.streaming_text.is_some() {
                assert_eq!(cursor.current_path_index, Some(1));
                break cursor;
            }
        };
        let cursor = LmBatchCursor::from_bytes(&cursor.to_bytes().unwrap()).unwrap();
        let mut resumed =
            LmBatchStream::resume_with(cursor, [&jsonl_path, &text_path], &config).unwrap();
        while let Some(batch) = resumed.next() {
            let batch = batch.unwrap();
            let valid = batch
                .valid
                .data()
                .iter()
                .take(seq_len)
                .take_while(|&&value| value)
                .count();
            actual.push(batch.ids[..valid].to_vec());
        }
        assert_eq!(actual, expected);
        fs::remove_file(jsonl_path).unwrap();
        fs::remove_file(text_path).unwrap();
    }

    #[test]
    fn version_two_exhausted_bpe_cursor_accepts_saved_document_without_active_path() {
        static NEXT: AtomicU64 = AtomicU64::new(0);
        let sequence = NEXT.fetch_add(1, Ordering::Relaxed);
        let path = std::env::temp_dir().join(format!(
            "cra-general-v2-exhausted-bpe-{}-{sequence}.jsonl",
            std::process::id()
        ));
        fs::write(&path, "{\"text\":\"abababab\"}\n").unwrap();
        let tokenizer = TextTokenizer::Bpe(BytePairTokenizer {
            merges: vec![(97, 98)],
        });
        let config = BatchConfig::new(1, 3).unwrap();
        let mut stream =
            LmBatchStream::from_paths_with_tokenizer([&path], config.clone(), tokenizer).unwrap();
        stream.next().unwrap().unwrap();
        let mut value = serde_json::to_value(stream.cursor().unwrap()).unwrap();
        let object = value.as_object_mut().unwrap();
        object.insert("version".to_owned(), serde_json::Value::from(2));
        object.insert("exhausted".to_owned(), serde_json::Value::Bool(true));
        object.insert("current_path_index".to_owned(), serde_json::Value::Null);
        object.insert("reader_offset".to_owned(), serde_json::Value::Null);
        object.remove("bpe_pending_tokens");
        object.remove("bpe_flush_rank");
        object.remove("bpe_input_pending");

        let cursor = LmBatchCursor::from_bytes(&checksum_json_cursor(&value)).unwrap();
        let mut resumed = LmBatchStream::resume_with(cursor, [&path], &config).unwrap();
        assert!(resumed.next().is_none());
        fs::remove_file(path).unwrap();
    }

    struct ShortCursorReader<'a> {
        bytes: &'a [u8],
        offset: usize,
        max_chunk: usize,
    }

    impl Read for ShortCursorReader<'_> {
        fn read(&mut self, output: &mut [u8]) -> io::Result<usize> {
            let count = output
                .len()
                .min(self.max_chunk)
                .min(self.bytes.len().saturating_sub(self.offset));
            output[..count].copy_from_slice(&self.bytes[self.offset..self.offset + count]);
            self.offset += count;
            Ok(count)
        }
    }

    #[test]
    fn streaming_cursor_reader_handles_short_reads_and_preserves_checksum_error_order() {
        let path = temp_source("streaming-reader", b"first document\nsecond document\n");
        let config = BatchConfig::new(1, 5).unwrap();
        let mut stream = LmBatchStream::from_path(&path, config).unwrap();
        stream.next().unwrap().unwrap();
        let bytes = stream.cursor().unwrap().to_bytes().unwrap();

        let mut with_trailer = bytes.clone();
        with_trailer.extend_from_slice(b"following-segment");
        let mut reader = ShortCursorReader {
            bytes: &with_trailer,
            offset: 0,
            max_chunk: 7,
        };
        let decoded = LmBatchCursor::from_reader(&mut reader, bytes.len() as u64).unwrap();
        assert_eq!(reader.offset, bytes.len());
        assert_eq!(decoded.to_bytes().unwrap(), bytes);

        let mut short_header = ShortCursorReader {
            bytes: &bytes[..5],
            offset: 0,
            max_chunk: 7,
        };
        let error = LmBatchCursor::from_reader(&mut short_header, bytes.len() as u64)
            .unwrap_err()
            .to_string();
        assert!(error.contains("truncated"), "{error}");

        let mut checksum_bad = bytes.clone();
        checksum_bad[16] = b'!';
        let mut reader = ShortCursorReader {
            bytes: &checksum_bad,
            offset: 0,
            max_chunk: 5,
        };
        let error = LmBatchCursor::from_reader(&mut reader, checksum_bad.len() as u64)
            .unwrap_err()
            .to_string();
        assert!(error.contains("checksum mismatch"), "{error}");

        let mut json_bad = bytes.clone();
        json_bad[16] = b'!';
        let json_checksum = fnv1a64(&json_bad[16..]).to_le_bytes();
        json_bad[8..16].copy_from_slice(&json_checksum);
        let mut reader = ShortCursorReader {
            bytes: &json_bad,
            offset: 0,
            max_chunk: 11,
        };
        let error = LmBatchCursor::from_reader(&mut reader, json_bad.len() as u64)
            .unwrap_err()
            .to_string();
        assert!(error.contains("invalid data cursor"), "{error}");
        fs::remove_file(path).unwrap();
    }
}

fn source_stamp(path: &Path) -> Result<SourceStamp, DataError> {
    let metadata = fs::metadata(path).map_err(|source| DataError::Io {
        path: path.to_path_buf(),
        source,
    })?;
    if !metadata.is_file() {
        return Err(DataError::Config(format!(
            "training source is not a regular file: {}",
            path.display()
        )));
    }
    let modified = metadata.modified().map_err(|source| DataError::Io {
        path: path.to_path_buf(),
        source,
    })?;
    let elapsed = modified.duration_since(UNIX_EPOCH).map_err(|_| {
        DataError::Config(format!(
            "training source has an unsupported modification timestamp: {}",
            path.display()
        ))
    })?;
    Ok(SourceStamp {
        length: metadata.len(),
        modified_seconds: elapsed.as_secs(),
        modified_nanos: elapsed.subsec_nanos(),
    })
}

fn fnv1a64(bytes: &[u8]) -> u64 {
    let mut hash = 0xcbf2_9ce4_8422_2325_u64;
    for byte in bytes {
        hash ^= u64::from(*byte);
        hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
    }
    hash
}

fn validate_batch_dimensions(batch_size: usize, seq_len: usize) -> Result<(), DataError> {
    if batch_size == 0 {
        return Err(DataError::Config(
            "batch_size must be a positive integer".to_owned(),
        ));
    }
    if seq_len < 2 {
        return Err(DataError::Config(
            "seq_len must be an integer of at least 2".to_owned(),
        ));
    }
    if batch_size
        .checked_mul(seq_len)
        .is_none_or(|elements| elements > isize::MAX as usize / std::mem::size_of::<i64>())
    {
        return Err(DataError::Config(
            "batch_size * seq_len exceeds the supported allocation size".to_owned(),
        ));
    }
    Ok(())
}

fn valid_bpe_cursor_ranks(cursor: &LmBatchCursor, merge_count: usize) -> bool {
    if cursor.version < 3
        || cursor.bpe_pending_tokens.len() != merge_count
        || cursor.streaming_tokens.len() != 1
        || cursor
            .bpe_pending_tokens
            .iter()
            .enumerate()
            .any(|(rank, token)| token.is_some_and(|id| id >= (BYTE_VOCAB_SIZE + rank) as u32))
    {
        return false;
    }
    let Some(flush_rank) = cursor.bpe_flush_rank else {
        return true;
    };
    let at_document_end = if let Some(document) = cursor.streaming_jsonl.as_ref() {
        document.spool_offset == document.decoded_len
    } else {
        cursor.reader_offset
            == cursor
                .streaming_text
                .as_ref()
                .map(|document| document.payload_end)
    };
    if flush_rank > merge_count || !at_document_end {
        return false;
    }
    cursor.bpe_pending_tokens[..flush_rank]
        .iter()
        .all(Option::is_none)
}

fn valid_sparse_bpe_cursor_state(cursor: &LmBatchCursor) -> bool {
    let TextTokenizer::Bpe(tokenizer) = &cursor.tokenizer else {
        return false;
    };
    let merge_count = tokenizer.merges.len();
    let pending_count = cursor
        .bpe_pending_tokens
        .iter()
        .filter(|token| token.is_some())
        .count();
    let Some(in_flight_count) = pending_count.checked_add(cursor.bpe_work_stack.len()) else {
        return false;
    };
    if cursor.bpe_mode != Some(bpe_sparse::BpeStreamMode::SparseV1)
        || cursor.bpe_pending_tokens.len() != merge_count
        || cursor.streaming_tokens.len() != 1
        || in_flight_count > merge_count.saturating_add(1)
        || cursor
            .bpe_pending_tokens
            .iter()
            .zip(&tokenizer.merges)
            .any(|(pending, (left, _))| pending.is_some_and(|token| token != *left))
        || cursor.bpe_work_stack.iter().any(|item| {
            item.rank == 0
                || item.rank > merge_count
                || item.token >= (BYTE_VOCAB_SIZE + item.rank) as u32
        })
        || cursor
            .bpe_work_stack
            .windows(2)
            .any(|pair| pair[0].rank >= pair[1].rank)
    {
        return false;
    }
    if let Some(flush_rank) = cursor.bpe_flush_rank {
        if cursor
            .bpe_work_stack
            .iter()
            .any(|item| item.rank < flush_rank)
        {
            return false;
        }
    }
    true
}

fn parse_jsonl_text(line: &str, text_key: &str) -> Result<String, String> {
    let record: serde_json::Value =
        serde_json::from_str(line).map_err(|error| format!("invalid JSONL record: {error}"))?;
    let object = record
        .as_object()
        .ok_or_else(|| "JSONL record must be an object".to_owned())?;
    object
        .get(text_key)
        .and_then(serde_json::Value::as_str)
        .map(str::to_owned)
        .ok_or_else(|| format!("field {text_key:?} must be a string"))
}
