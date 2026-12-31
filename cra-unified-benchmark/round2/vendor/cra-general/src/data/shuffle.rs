//! Bounded, checkpointable shuffling for streamed language-model batches.

use std::io::{self, Write};
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};

use crate::lm::TokenBatch;
use crate::tensor::Mask;

use super::{BatchConfig, DataError, LmBatchCursor, LmBatchStream, TextTokenizer};

/// Maximum number of retained microbatches in a shuffle buffer.
pub const MAX_SHUFFLE_BUFFER_BATCHES: usize = 4_096;
/// Maximum raw token-ID and mask storage retained by the shuffle buffer.
pub const MAX_SHUFFLE_BUFFER_BYTES: usize = 64 * 1024 * 1024;
/// Maximum encoded data-cursor segment for a shuffled run checkpoint.
pub const MAX_SHUFFLE_CURSOR_BYTES: usize = 256 * 1024 * 1024;

/// Configuration for deterministic, bounded batch shuffling.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct BatchShuffleConfig {
    /// Number of pending batches to keep in the shuffle buffer.
    pub buffer_batches: usize,
    /// Base seed; each epoch derives its own deterministic random stream.
    pub seed: u64,
}

impl BatchShuffleConfig {
    /// Validate the count and conservative full-batch memory bound.
    pub fn validate(&self, batch: &BatchConfig) -> Result<(), DataError> {
        if self.buffer_batches == 0 || self.buffer_batches > MAX_SHUFFLE_BUFFER_BATCHES {
            return Err(DataError::Config(format!(
                "shuffle buffer must contain between 1 and {MAX_SHUFFLE_BUFFER_BATCHES} batches"
            )));
        }
        let batch_slots = batch
            .batch_size
            .checked_mul(batch.seq_len)
            .ok_or_else(|| DataError::Config("shuffle batch size overflows usize".into()))?;
        let batch_bytes = batch_slots
            .checked_mul(std::mem::size_of::<i64>() + std::mem::size_of::<bool>())
            .and_then(|bytes| bytes.checked_add(192))
            .ok_or_else(|| {
                DataError::Config("shuffle batch memory estimate overflows usize".into())
            })?;
        let total_bytes = batch_bytes
            .checked_mul(self.buffer_batches)
            .ok_or_else(|| {
                DataError::Config("shuffle buffer memory estimate overflows usize".into())
            })?;
        if total_bytes > MAX_SHUFFLE_BUFFER_BYTES {
            return Err(DataError::Config(format!(
                "shuffle buffer exceeds the {MAX_SHUFFLE_BUFFER_BYTES}-byte memory limit"
            )));
        }
        Ok(())
    }
}

/// The CLI-facing stream that preserves the legacy ordered path unless a
/// shuffle configuration is supplied.
///
/// Ordered streams end at EOF. A shuffled stream automatically starts another
/// epoch for a non-empty source and therefore remains infinite; use `.take(n)`
/// to consume a finite number of batches.
pub enum TrainingBatchStream {
    Ordered(LmBatchStream),
    Shuffled(ShuffledBatchStream),
}

impl TrainingBatchStream {
    /// Create an ordered or shuffled source using the saved tokenizer.
    pub fn from_paths_with_tokenizer<P, I>(
        paths: I,
        config: BatchConfig,
        tokenizer: TextTokenizer,
        shuffle: Option<BatchShuffleConfig>,
    ) -> Result<Self, DataError>
    where
        P: AsRef<Path>,
        I: IntoIterator<Item = P>,
    {
        let paths: Vec<PathBuf> = paths
            .into_iter()
            .map(|path| path.as_ref().to_path_buf())
            .collect();
        let source =
            LmBatchStream::from_paths_with_tokenizer(paths.iter(), config.clone(), tokenizer)?;
        match shuffle {
            Some(shuffle) => Ok(Self::Shuffled(ShuffledBatchStream::new(
                source, paths, config, shuffle,
            )?)),
            None => Ok(Self::Ordered(source)),
        }
    }

    /// Resume only when the explicit shuffle mode and source contract match.
    pub fn resume_with<P, I>(
        cursor: LmBatchCursor,
        paths: I,
        config: &BatchConfig,
        shuffle: Option<BatchShuffleConfig>,
    ) -> Result<Self, DataError>
    where
        P: AsRef<Path>,
        I: IntoIterator<Item = P>,
    {
        let has_shuffle_state = cursor.shuffle.is_some();
        match (shuffle, has_shuffle_state) {
            (None, false) => Ok(Self::Ordered(LmBatchStream::resume_with(
                cursor, paths, config,
            )?)),
            (Some(expected), true) => Ok(Self::Shuffled(ShuffledBatchStream::resume_with(
                cursor, paths, config, expected,
            )?)),
            (Some(_), false) => Err(DataError::Config(
                "cannot enable --shuffle-buffer while resuming a checkpoint saved without shuffle state"
                    .into(),
            )),
            (None, true) => Err(DataError::Config(
                "resuming a shuffled run requires its saved --shuffle-buffer configuration".into(),
            )),
        }
    }

    /// Tokenizer shared by all epochs in this stream.
    pub fn tokenizer(&self) -> &TextTokenizer {
        match self {
            Self::Ordered(stream) => stream.tokenizer(),
            Self::Shuffled(stream) => stream.tokenizer(),
        }
    }

    /// Capture a data cursor and, when enabled, its pending shuffle state.
    pub fn cursor(&mut self) -> Result<LmBatchCursor, DataError> {
        match self {
            Self::Ordered(stream) => stream.cursor(),
            Self::Shuffled(stream) => stream.cursor(),
        }
    }
}

impl Iterator for TrainingBatchStream {
    type Item = Result<TokenBatch, DataError>;

    fn next(&mut self) -> Option<Self::Item> {
        match self {
            Self::Ordered(stream) => stream.next(),
            Self::Shuffled(stream) => stream.next(),
        }
    }
}

/// Serializable state attached to `LmBatchCursor` version 6.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub(super) struct BatchShuffleCursor {
    pub(super) config: BatchShuffleConfig,
    epoch: u64,
    rng_state: u64,
    source_exhausted: bool,
    epoch_has_batch: bool,
    terminal: bool,
    #[serde(with = "shuffle_buffer")]
    buffer: Vec<BatchSnapshot>,
}

impl BatchShuffleCursor {
    pub(super) fn write_streaming_json<W: Write>(&self, writer: &mut W) -> io::Result<()> {
        writer.write_all(b"{\"config\":")?;
        serde_json::to_writer(&mut *writer, &self.config).map_err(io::Error::other)?;
        writer.write_all(b",\"epoch\":")?;
        serde_json::to_writer(&mut *writer, &self.epoch).map_err(io::Error::other)?;
        writer.write_all(b",\"rng_state\":")?;
        serde_json::to_writer(&mut *writer, &self.rng_state).map_err(io::Error::other)?;
        writer.write_all(b",\"source_exhausted\":")?;
        serde_json::to_writer(&mut *writer, &self.source_exhausted).map_err(io::Error::other)?;
        writer.write_all(b",\"epoch_has_batch\":")?;
        serde_json::to_writer(&mut *writer, &self.epoch_has_batch).map_err(io::Error::other)?;
        writer.write_all(b",\"terminal\":")?;
        serde_json::to_writer(&mut *writer, &self.terminal).map_err(io::Error::other)?;
        writer.write_all(b",\"buffer\":\"")?;

        let count = u32::try_from(self.buffer.len())
            .map_err(|_| invalid_data("shuffle batch count exceeds u32"))?;
        let mut hex = StreamingHexWriter::new(writer);
        hex.write_bytes(&count.to_le_bytes())?;
        let mut payload_bytes = 0usize;
        for batch in &self.buffer {
            let expected = batch
                .rows
                .checked_mul(batch.seq_len)
                .ok_or_else(|| invalid_data("shuffle batch shape overflows usize"))?;
            if batch.rows == 0
                || batch.seq_len == 0
                || batch.ids.len() != expected
                || batch.valid.len() != expected
            {
                return Err(invalid_data(
                    "shuffle batch payload does not match its shape",
                ));
            }
            payload_bytes = payload_bytes
                .checked_add(
                    expected
                        .checked_mul(9)
                        .ok_or_else(|| invalid_data("shuffle batch byte count overflows usize"))?,
                )
                .ok_or_else(|| invalid_data("shuffle buffer byte count overflows usize"))?;
            if payload_bytes > MAX_SHUFFLE_BUFFER_BYTES {
                return Err(invalid_data("shuffle buffer exceeds the raw byte limit"));
            }
            let rows = u32::try_from(batch.rows)
                .map_err(|_| invalid_data("shuffle row count exceeds u32"))?;
            let seq_len = u32::try_from(batch.seq_len)
                .map_err(|_| invalid_data("shuffle sequence length exceeds u32"))?;
            hex.write_bytes(&rows.to_le_bytes())?;
            hex.write_bytes(&seq_len.to_le_bytes())?;
            for (&id, &valid) in batch.ids.iter().zip(&batch.valid) {
                hex.write_bytes(&id.to_le_bytes())?;
                hex.write_bytes(&[u8::from(valid)])?;
            }
        }
        hex.finish()?;
        hex.writer.write_all(b"\"}")
    }
}

fn invalid_data(message: &'static str) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, message)
}

struct StreamingHexWriter<'a, W> {
    writer: &'a mut W,
    buffer: [u8; 16 * 1024],
    length: usize,
}

impl<'a, W: Write> StreamingHexWriter<'a, W> {
    fn new(writer: &'a mut W) -> Self {
        Self {
            writer,
            buffer: [0; 16 * 1024],
            length: 0,
        }
    }

    fn write_bytes(&mut self, bytes: &[u8]) -> io::Result<()> {
        const HEX: &[u8; 16] = b"0123456789abcdef";
        for &byte in bytes {
            if self.length + 2 > self.buffer.len() {
                self.flush_buffer()?;
            }
            self.buffer[self.length] = HEX[usize::from(byte >> 4)];
            self.buffer[self.length + 1] = HEX[usize::from(byte & 0x0f)];
            self.length += 2;
        }
        Ok(())
    }

    fn flush_buffer(&mut self) -> io::Result<()> {
        self.writer.write_all(&self.buffer[..self.length])?;
        self.length = 0;
        Ok(())
    }

    fn finish(&mut self) -> io::Result<()> {
        self.flush_buffer()
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct BatchSnapshot {
    rows: usize,
    seq_len: usize,
    ids: Vec<i64>,
    valid: Vec<bool>,
}

mod shuffle_buffer {
    use super::{BatchSnapshot, MAX_SHUFFLE_BUFFER_BATCHES, MAX_SHUFFLE_BUFFER_BYTES};
    use serde::de::{self, Visitor};
    use serde::{Deserializer, Serializer};
    use std::fmt;

    const MAX_BINARY_BYTES: usize =
        MAX_SHUFFLE_BUFFER_BYTES + MAX_SHUFFLE_BUFFER_BATCHES * 8 + std::mem::size_of::<u32>();
    const HEX: &[u8; 16] = b"0123456789abcdef";

    pub fn serialize<S>(batches: &Vec<BatchSnapshot>, serializer: S) -> Result<S::Ok, S::Error>
    where
        S: Serializer,
    {
        if batches.len() > MAX_SHUFFLE_BUFFER_BATCHES {
            return Err(serde::ser::Error::custom(
                "shuffle buffer exceeds the configured batch limit",
            ));
        }
        let mut binary_bytes = std::mem::size_of::<u32>();
        let mut payload_bytes = 0usize;
        for batch in batches {
            let expected = batch
                .rows
                .checked_mul(batch.seq_len)
                .ok_or_else(|| serde::ser::Error::custom("shuffle batch shape overflows usize"))?;
            if batch.rows == 0
                || batch.seq_len == 0
                || batch.ids.len() != expected
                || batch.valid.len() != expected
            {
                return Err(serde::ser::Error::custom(
                    "shuffle batch payload does not match its shape",
                ));
            }
            payload_bytes = payload_bytes
                .checked_add(expected.checked_mul(9).ok_or_else(|| {
                    serde::ser::Error::custom("shuffle batch byte count overflows usize")
                })?)
                .ok_or_else(|| {
                    serde::ser::Error::custom("shuffle buffer byte count overflows usize")
                })?;
            if payload_bytes > MAX_SHUFFLE_BUFFER_BYTES {
                return Err(serde::ser::Error::custom(
                    "shuffle buffer exceeds the raw byte limit",
                ));
            }
            u32::try_from(batch.rows)
                .map_err(|_| serde::ser::Error::custom("shuffle row count exceeds u32"))?;
            u32::try_from(batch.seq_len)
                .map_err(|_| serde::ser::Error::custom("shuffle sequence length exceeds u32"))?;
            binary_bytes = binary_bytes
                .checked_add(8)
                .and_then(|bytes| bytes.checked_add(expected.checked_mul(9)?))
                .ok_or_else(|| {
                    serde::ser::Error::custom("shuffle buffer byte count overflows usize")
                })?;
        }
        if binary_bytes > MAX_BINARY_BYTES {
            return Err(serde::ser::Error::custom(
                "shuffle buffer encoding exceeds the serialized byte limit",
            ));
        }
        let encoded_capacity = binary_bytes
            .checked_mul(2)
            .ok_or_else(|| serde::ser::Error::custom("shuffle hex length overflows usize"))?;
        let mut encoded = String::with_capacity(encoded_capacity);
        push_hex_bytes(&mut encoded, &(batches.len() as u32).to_le_bytes());
        for batch in batches {
            let rows = u32::try_from(batch.rows)
                .map_err(|_| serde::ser::Error::custom("shuffle row count exceeds u32"))?;
            let seq_len = u32::try_from(batch.seq_len)
                .map_err(|_| serde::ser::Error::custom("shuffle sequence length exceeds u32"))?;
            push_hex_bytes(&mut encoded, &rows.to_le_bytes());
            push_hex_bytes(&mut encoded, &seq_len.to_le_bytes());
            for (&id, &valid) in batch.ids.iter().zip(&batch.valid) {
                push_hex_bytes(&mut encoded, &id.to_le_bytes());
                push_hex_bytes(&mut encoded, &[u8::from(valid)]);
            }
        }
        serializer.serialize_str(&encoded)
    }

    pub fn deserialize<'de, D>(deserializer: D) -> Result<Vec<BatchSnapshot>, D::Error>
    where
        D: Deserializer<'de>,
    {
        struct ShuffleBufferVisitor;

        impl Visitor<'_> for ShuffleBufferVisitor {
            type Value = Vec<BatchSnapshot>;

            fn expecting(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
                formatter.write_str("a hexadecimal shuffle buffer string")
            }

            fn visit_str<E: de::Error>(self, encoded: &str) -> Result<Self::Value, E> {
                decode_hex_buffer(encoded)
            }

            fn visit_borrowed_str<E: de::Error>(self, encoded: &'_ str) -> Result<Self::Value, E> {
                decode_hex_buffer(encoded)
            }

            fn visit_string<E: de::Error>(self, encoded: String) -> Result<Self::Value, E> {
                decode_hex_buffer(&encoded)
            }
        }

        deserializer.deserialize_str(ShuffleBufferVisitor)
    }

    fn decode_hex_buffer<E: de::Error>(encoded: &str) -> Result<Vec<BatchSnapshot>, E> {
        if encoded.len() > MAX_BINARY_BYTES.saturating_mul(2) || encoded.len() % 2 != 0 {
            return Err(E::custom(
                "shuffle buffer hex payload exceeds its encoded byte limit",
            ));
        }
        // Validate the complete hexadecimal field before inspecting its binary
        // headers. This preserves the previous decoder's error ordering while
        // avoiding both an owned String and a decoded binary staging vector.
        for &digit in encoded.as_bytes() {
            if hex_value(digit).is_none() {
                return Err(E::custom(
                    "shuffle buffer contains an invalid hexadecimal digit",
                ));
            }
        }
        let decoded_len = encoded.len() / 2;
        if decoded_len < 4 {
            return Err(E::custom("shuffle buffer encoding is truncated"));
        }
        let bytes = encoded.as_bytes();
        let mut offset = 0usize;
        let count = next_hex_u32(bytes, &mut offset)
            .ok_or_else(|| E::custom("shuffle buffer batch count is truncated"))?
            as usize;
        if count > MAX_SHUFFLE_BUFFER_BATCHES {
            return Err(E::custom(
                "shuffle buffer exceeds the configured batch limit",
            ));
        }
        let mut payload_bytes = 0usize;
        let mut batches = Vec::with_capacity(count);
        for _ in 0..count {
            let rows = next_hex_u32(bytes, &mut offset)
                .ok_or_else(|| E::custom("shuffle batch header is truncated"))?
                as usize;
            let seq_len = next_hex_u32(bytes, &mut offset)
                .ok_or_else(|| E::custom("shuffle batch header is truncated"))?
                as usize;
            if rows == 0 || seq_len == 0 {
                return Err(E::custom("shuffle batch dimensions must be positive"));
            }
            let slots = rows
                .checked_mul(seq_len)
                .ok_or_else(|| E::custom("shuffle batch shape overflows usize"))?;
            let batch_bytes = slots
                .checked_mul(9)
                .ok_or_else(|| E::custom("shuffle batch size overflows usize"))?;
            payload_bytes = payload_bytes
                .checked_add(batch_bytes)
                .ok_or_else(|| E::custom("shuffle buffer size overflows usize"))?;
            if payload_bytes > MAX_SHUFFLE_BUFFER_BYTES {
                return Err(E::custom("shuffle buffer exceeds the raw byte limit"));
            }
            let end = offset
                .checked_add(batch_bytes)
                .ok_or_else(|| E::custom("shuffle batch end overflows usize"))?;
            if end > decoded_len {
                return Err(E::custom("shuffle batch payload is truncated"));
            }
            let mut ids = Vec::with_capacity(slots);
            let mut valid = Vec::with_capacity(slots);
            while offset < end {
                let mut token = [0u8; 8];
                for byte in &mut token {
                    *byte = next_hex_byte(bytes, &mut offset)
                        .expect("validated batch extent has complete token bytes");
                }
                let id = i64::from_le_bytes(token);
                let mask = next_hex_byte(bytes, &mut offset)
                    .expect("validated batch extent has complete mask byte");
                if mask > 1 {
                    return Err(E::custom("shuffle mask byte must be 0 or 1"));
                }
                ids.push(id);
                valid.push(mask == 1);
            }
            batches.push(BatchSnapshot {
                rows,
                seq_len,
                ids,
                valid,
            });
        }
        if offset != decoded_len {
            return Err(E::custom("shuffle buffer encoding contains trailing bytes"));
        }
        Ok(batches)
    }

    fn next_hex_byte(encoded: &[u8], offset: &mut usize) -> Option<u8> {
        let start = offset.checked_mul(2)?;
        let end = start.checked_add(2)?;
        let pair = encoded.get(start..end)?;
        let high = hex_value(pair[0])?;
        let low = hex_value(pair[1])?;
        *offset = offset.checked_add(1)?;
        Some((high << 4) | low)
    }

    fn next_hex_u32(encoded: &[u8], offset: &mut usize) -> Option<u32> {
        let mut bytes = [0u8; 4];
        for byte in &mut bytes {
            *byte = next_hex_byte(encoded, offset)?;
        }
        Some(u32::from_le_bytes(bytes))
    }

    fn hex_value(byte: u8) -> Option<u8> {
        match byte {
            b'0'..=b'9' => Some(byte - b'0'),
            b'a'..=b'f' => Some(byte - b'a' + 10),
            b'A'..=b'F' => Some(byte - b'A' + 10),
            _ => None,
        }
    }

    fn push_hex_bytes(encoded: &mut String, bytes: &[u8]) {
        for &byte in bytes {
            encoded.push(char::from(HEX[usize::from(byte >> 4)]));
            encoded.push(char::from(HEX[usize::from(byte & 0x0f)]));
        }
    }
}

/// A deterministic, bounded shuffle stream that restarts at each non-empty epoch.
///
/// Like the training CLI, this iterator is infinite for a non-empty source.
/// Use `take(batches_per_epoch)` when a finite epoch slice is needed.
pub struct ShuffledBatchStream {
    source: LmBatchStream,
    paths: Vec<PathBuf>,
    batch_config: BatchConfig,
    tokenizer: TextTokenizer,
    state: BatchShuffleCursor,
    buffer: Vec<TokenBatch>,
}

impl ShuffledBatchStream {
    fn new(
        source: LmBatchStream,
        paths: Vec<PathBuf>,
        batch_config: BatchConfig,
        config: BatchShuffleConfig,
    ) -> Result<Self, DataError> {
        config.validate(&batch_config)?;
        let tokenizer = source.tokenizer().clone();
        Ok(Self {
            source,
            paths,
            batch_config,
            tokenizer,
            state: BatchShuffleCursor {
                config,
                epoch: 0,
                rng_state: epoch_seed(config.seed, 0),
                source_exhausted: false,
                epoch_has_batch: false,
                terminal: false,
                buffer: Vec::new(),
            },
            buffer: Vec::with_capacity(config.buffer_batches),
        })
    }

    fn resume_with<P, I>(
        mut cursor: LmBatchCursor,
        paths: I,
        batch_config: &BatchConfig,
        config: BatchShuffleConfig,
    ) -> Result<Self, DataError>
    where
        P: AsRef<Path>,
        I: IntoIterator<Item = P>,
    {
        config.validate(batch_config)?;
        let mut state = cursor.shuffle.take().ok_or_else(|| {
            DataError::Config("shuffle state is missing from the run checkpoint".into())
        })?;
        let source_version = cursor
            .source_version
            .take()
            .ok_or_else(|| DataError::Config("shuffle source cursor version is missing".into()))?;
        if cursor.version != 6 || !(1..=5).contains(&source_version) {
            return Err(DataError::Config(
                "shuffle cursor has an unsupported source data version".into(),
            ));
        }
        if state.config != config {
            return Err(DataError::Config(
                "shuffle configuration must match the run checkpoint".into(),
            ));
        }
        validate_shuffle_state(&state, batch_config, cursor.tokenizer().vocab_size())?;
        cursor.version = source_version;
        let source = LmBatchStream::resume_with(cursor, paths, batch_config)?;
        let paths = source.paths.clone();
        let tokenizer = source.tokenizer().clone();
        let snapshots = std::mem::take(&mut state.buffer);
        let buffer = snapshots
            .into_iter()
            .map(|snapshot| restore_batch(snapshot, batch_config, tokenizer.vocab_size()))
            .collect::<Result<Vec<_>, _>>()?;
        state.buffer.clear();
        Ok(Self {
            source,
            paths,
            batch_config: batch_config.clone(),
            tokenizer,
            state,
            buffer,
        })
    }

    /// Tokenizer used by every epoch.
    pub fn tokenizer(&self) -> &TextTokenizer {
        &self.tokenizer
    }

    /// Capture the exact source cursor, PRNG position, epoch and pending batch
    /// buffer in one checksummed data cursor.
    pub fn cursor(&mut self) -> Result<LmBatchCursor, DataError> {
        if self.state.terminal
            && (!self.state.source_exhausted
                || self.state.epoch_has_batch
                || !self.buffer.is_empty())
        {
            return Err(DataError::Config(
                "cannot checkpoint a failed or inconsistent shuffle terminal state".into(),
            ));
        }
        let mut cursor = self.source.cursor()?;
        let mut state = self.state.clone();
        state.buffer = self
            .buffer
            .iter()
            .map(snapshot_batch)
            .collect::<Result<Vec<_>, _>>()?;
        cursor.source_version = Some(cursor.version);
        cursor.version = 6;
        cursor.shuffle = Some(state);
        Ok(cursor)
    }

    fn restart_epoch(&mut self) -> Result<(), DataError> {
        self.state.epoch = self
            .state
            .epoch
            .checked_add(1)
            .ok_or_else(|| DataError::Config("shuffle epoch counter overflows u64".into()))?;
        self.state.rng_state = epoch_seed(self.state.config.seed, self.state.epoch);
        self.state.source_exhausted = false;
        self.state.epoch_has_batch = false;
        self.state.buffer.clear();
        let previous_stamps = self.source.source_stamps.clone();
        let mut source = LmBatchStream::from_paths_with_tokenizer(
            self.paths.iter(),
            self.batch_config.clone(),
            self.tokenizer.clone(),
        )?;
        for (next, previous) in source.source_stamps.iter_mut().zip(previous_stamps) {
            *next = previous;
        }
        self.source = source;
        Ok(())
    }

    fn fail(&mut self) {
        self.state.terminal = true;
        self.buffer.clear();
        self.state.buffer.clear();
    }
}

impl Iterator for ShuffledBatchStream {
    type Item = Result<TokenBatch, DataError>;

    fn next(&mut self) -> Option<Self::Item> {
        if self.state.terminal {
            return None;
        }
        loop {
            while !self.state.source_exhausted
                && self.buffer.len() < self.state.config.buffer_batches
            {
                match self.source.next() {
                    Some(Ok(batch)) => {
                        self.state.epoch_has_batch = true;
                        self.buffer.push(batch);
                    }
                    Some(Err(error)) => {
                        self.fail();
                        return Some(Err(error));
                    }
                    None => self.state.source_exhausted = true,
                }
            }

            if self.buffer.is_empty() {
                if self.state.source_exhausted {
                    if !self.state.epoch_has_batch {
                        self.state.terminal = true;
                        return None;
                    }
                    if let Err(error) = self.restart_epoch() {
                        self.fail();
                        return Some(Err(error));
                    }
                    continue;
                }
                continue;
            }

            if self.state.source_exhausted {
                let index = draw_index(&mut self.state.rng_state, self.buffer.len());
                return Some(Ok(self.buffer.swap_remove(index)));
            }

            match self.source.next() {
                Some(Ok(batch)) => {
                    self.state.epoch_has_batch = true;
                    let index = draw_index(&mut self.state.rng_state, self.buffer.len());
                    return Some(Ok(std::mem::replace(&mut self.buffer[index], batch)));
                }
                Some(Err(error)) => {
                    self.fail();
                    return Some(Err(error));
                }
                None => self.state.source_exhausted = true,
            }
        }
    }
}

pub(super) fn validate_cursor_state(cursor: &LmBatchCursor) -> Result<(), DataError> {
    match (&cursor.shuffle, cursor.version) {
        (Some(state), 6) => {
            if cursor
                .source_version
                .is_none_or(|version| !(1..=5).contains(&version))
            {
                return Err(DataError::Config(
                    "shuffle cursor has an invalid source data version".into(),
                ));
            }
            state.config.validate(&cursor.config)?;
            validate_shuffle_state(state, &cursor.config, cursor.tokenizer.vocab_size())?;
            if state.terminal && !cursor.exhausted {
                return Err(DataError::Config(
                    "terminal shuffle cursor has a nonterminal source cursor".into(),
                ));
            }
            if state.source_exhausted && !cursor.exhausted {
                return Err(DataError::Config(
                    "shuffle source exhaustion disagrees with the data cursor".into(),
                ));
            }
            if cursor.exhausted && !state.source_exhausted && !state.terminal {
                return Err(DataError::Config(
                    "shuffle source cursor is exhausted without shuffle exhaustion state".into(),
                ));
            }
            if state.epoch_has_batch != (cursor.yielded_batches > 0)
                || state.buffer.len() as u64 > cursor.yielded_batches
            {
                return Err(DataError::Config(
                    "shuffle batch counters disagree with the source cursor".into(),
                ));
            }
            Ok(())
        }
        (None, version) if (1..=5).contains(&version) && cursor.source_version.is_none() => Ok(()),
        (None, 6) => Err(DataError::Config(
            "shuffle cursor version 6 is missing its shuffle state".into(),
        )),
        (Some(_), _) => Err(DataError::Config(
            "shuffle state requires data cursor version 6".into(),
        )),
        (None, _) => Err(DataError::Config("unsupported data cursor version".into())),
    }
}

fn validate_shuffle_state(
    state: &BatchShuffleCursor,
    config: &BatchConfig,
    vocab_size: usize,
) -> Result<(), DataError> {
    state.config.validate(config)?;
    if state.buffer.len() > state.config.buffer_batches {
        return Err(DataError::Config("invalid shuffle cursor state".into()));
    }
    if state.terminal && !state.buffer.is_empty() {
        return Err(DataError::Config(
            "terminal shuffle cursor contains pending batches".into(),
        ));
    }
    if state.terminal
        && (!state.source_exhausted || state.epoch_has_batch || !state.buffer.is_empty())
    {
        return Err(DataError::Config(
            "terminal shuffle cursor is not a clean empty-corpus state".into(),
        ));
    }
    if state.source_exhausted && !state.epoch_has_batch && !state.buffer.is_empty() {
        return Err(DataError::Config(
            "empty shuffle epoch contains pending batches".into(),
        ));
    }
    if !state.buffer.is_empty() && !state.epoch_has_batch {
        return Err(DataError::Config(
            "shuffle buffer contains batches from an empty epoch".into(),
        ));
    }
    for snapshot in &state.buffer {
        validate_snapshot(snapshot, config, vocab_size)?;
    }
    Ok(())
}

fn validate_snapshot(
    snapshot: &BatchSnapshot,
    config: &BatchConfig,
    vocab_size: usize,
) -> Result<(), DataError> {
    if snapshot.rows == 0 || snapshot.rows > config.batch_size {
        return Err(DataError::Config(
            "shuffle batch row count is outside the configured batch size".into(),
        ));
    }
    if snapshot.seq_len != config.seq_len {
        return Err(DataError::Config(
            "shuffle batch sequence length does not match its configuration".into(),
        ));
    }
    let count = snapshot
        .rows
        .checked_mul(config.seq_len)
        .ok_or_else(|| DataError::Config("shuffle batch shape overflows usize".into()))?;
    if snapshot.ids.len() != count || snapshot.valid.len() != count {
        return Err(DataError::Config(
            "shuffle batch payload does not match its shape".into(),
        ));
    }
    for row in 0..snapshot.rows {
        let start = row * config.seq_len;
        let mask = &snapshot.valid[start..start + config.seq_len];
        let valid_count = mask.iter().take_while(|valid| **valid).count();
        if valid_count < 2 || mask[valid_count..].iter().any(|valid| *valid) {
            return Err(DataError::Config(
                "shuffle batch mask must contain a valid token prefix of length at least two"
                    .into(),
            ));
        }
        for (offset, &valid) in mask.iter().enumerate() {
            let id = snapshot.ids[start + offset];
            if valid {
                if !(0..vocab_size as i64).contains(&id) {
                    return Err(DataError::Config(
                        "shuffle batch contains a valid token outside the tokenizer vocabulary"
                            .into(),
                    ));
                }
            } else if id != config.pad_token_id {
                return Err(DataError::Config(
                    "shuffle batch padding does not match the configured pad token".into(),
                ));
            }
        }
    }
    Ok(())
}

fn snapshot_batch(batch: &TokenBatch) -> Result<BatchSnapshot, DataError> {
    if batch.shape.len() != 2 || batch.valid.shape() != batch.shape.as_slice() {
        return Err(DataError::Config(
            "cannot checkpoint a shuffle batch with an invalid shape".into(),
        ));
    }
    Ok(BatchSnapshot {
        rows: batch.shape[0],
        seq_len: batch.shape[1],
        ids: batch.ids.clone(),
        valid: batch.valid.data().to_vec(),
    })
}

fn restore_batch(
    snapshot: BatchSnapshot,
    config: &BatchConfig,
    vocab_size: usize,
) -> Result<TokenBatch, DataError> {
    validate_snapshot(&snapshot, config, vocab_size)?;
    let shape = vec![snapshot.rows, config.seq_len];
    let mask = Mask::new(shape.clone(), snapshot.valid)
        .map_err(|error| DataError::Config(error.to_string()))?;
    TokenBatch::from_i64(shape, snapshot.ids, Some(mask))
        .map_err(|error| DataError::Config(error.to_string()))
}

fn epoch_seed(seed: u64, epoch: u64) -> u64 {
    let mut state = seed ^ epoch.wrapping_mul(0xD6E8_FEB8_6659_FD93);
    splitmix_next(&mut state)
}

fn draw_index(state: &mut u64, upper: usize) -> usize {
    let upper = upper as u64;
    let zone = u64::MAX - u64::MAX % upper;
    loop {
        let value = splitmix_next(state);
        if value < zone {
            return (value % upper) as usize;
        }
    }
}

fn splitmix_next(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut value = *state;
    value = (value ^ (value >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    value = (value ^ (value >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    value ^ (value >> 31)
}

#[cfg(test)]
mod tests {
    use super::{BatchShuffleConfig, TrainingBatchStream};
    use crate::data::{
        BYTE_VOCAB_SIZE, BatchConfig, BytePairTokenizer, LmBatchCursor, LmBatchStream,
        SPARSE_BPE_MIN_MERGES, TextTokenizer,
    };
    use serde::{Deserialize, Serialize};
    use std::fs;
    use std::fs::File;
    use std::io::{self, BufWriter, Cursor, Read, Write};
    use std::path::PathBuf;
    use std::sync::atomic::{AtomicU64, Ordering};
    use std::time::{SystemTime, UNIX_EPOCH};

    struct TempFile(PathBuf);

    impl TempFile {
        fn corpus(documents: usize) -> Self {
            static NEXT: AtomicU64 = AtomicU64::new(0);
            let nonce = SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .unwrap()
                .as_nanos();
            let sequence = NEXT.fetch_add(1, Ordering::Relaxed);
            let path = std::env::temp_dir().join(format!(
                "cra-shuffle-{}-{nonce}-{sequence}.txt",
                std::process::id()
            ));
            let source = (0..documents)
                .map(|index| {
                    let byte = b'!' + u8::try_from(index).unwrap();
                    format!("{}{}\n", char::from(byte), char::from(byte))
                })
                .collect::<String>();
            fs::write(&path, source).unwrap();
            Self(path)
        }

        fn from_bytes(bytes: &[u8]) -> Self {
            static NEXT: AtomicU64 = AtomicU64::new(10_000);
            let sequence = NEXT.fetch_add(1, Ordering::Relaxed);
            let path = std::env::temp_dir().join(format!(
                "cra-shuffle-bytes-{}-{sequence}.txt",
                std::process::id()
            ));
            fs::write(&path, bytes).unwrap();
            Self(path)
        }
    }

    impl Drop for TempFile {
        fn drop(&mut self) {
            let _ = fs::remove_file(&self.0);
        }
    }

    fn config() -> BatchConfig {
        BatchConfig::new(1, 2).unwrap()
    }

    fn shuffle() -> BatchShuffleConfig {
        BatchShuffleConfig {
            buffer_batches: 4,
            seed: 123,
        }
    }

    fn batch_id(stream: &mut TrainingBatchStream) -> i64 {
        stream.next().unwrap().unwrap().ids[0]
    }

    fn sparse_tokenizer() -> TextTokenizer {
        let mut merges = Vec::with_capacity(SPARSE_BPE_MIN_MERGES);
        merges.push((u32::from(b'c'), u32::from(b'd')));
        for rank in 1..SPARSE_BPE_MIN_MERGES - 2 {
            merges.push(((BYTE_VOCAB_SIZE + rank - 1) as u32, u32::from(b'q')));
        }
        merges.push((u32::from(b'a'), u32::from(b'x')));
        merges.push((u32::from(b'b'), u32::from(b'x')));
        TextTokenizer::Bpe(BytePairTokenizer { merges })
    }

    #[test]
    fn shuffle_is_deterministic_and_covers_each_batch_once_per_epoch() {
        let corpus = TempFile::corpus(12);
        let config = config();
        let make_stream = || {
            TrainingBatchStream::from_paths_with_tokenizer(
                [&corpus.0],
                config.clone(),
                TextTokenizer::Byte,
                Some(shuffle()),
            )
            .unwrap()
        };

        let mut first = make_stream();
        let first_epoch: Vec<_> = (0..12).map(|_| batch_id(&mut first)).collect();
        let second_epoch: Vec<_> = (0..12).map(|_| batch_id(&mut first)).collect();
        let mut repeated = make_stream();
        let repeated_epochs: Vec<_> = (0..24).map(|_| batch_id(&mut repeated)).collect();

        let mut sorted_first = first_epoch.clone();
        sorted_first.sort_unstable();
        assert_eq!(
            sorted_first,
            (b'!'..b'!' + 12).map(i64::from).collect::<Vec<_>>()
        );
        assert_eq!(
            [first_epoch.as_slice(), second_epoch.as_slice()].concat(),
            repeated_epochs
        );
    }

    #[test]
    fn shuffle_cursor_resumes_remaining_batches_and_preserves_source_version() {
        let corpus = TempFile::corpus(9);
        let config = config();
        let shuffle = shuffle();
        let mut uninterrupted = TrainingBatchStream::from_paths_with_tokenizer(
            [&corpus.0],
            config.clone(),
            TextTokenizer::Byte,
            Some(shuffle),
        )
        .unwrap();
        let prefix: Vec<_> = (0..3)
            .map(|_| uninterrupted.next().unwrap().unwrap())
            .collect();
        let cursor = uninterrupted.cursor().unwrap();
        assert_eq!(cursor.version, 6);
        assert_eq!(cursor.source_version, Some(4));
        let cursor = LmBatchCursor::from_bytes(&cursor.to_bytes().unwrap()).unwrap();
        let expected: Vec<_> = uninterrupted
            .by_ref()
            .take(24)
            .map(Result::unwrap)
            .collect();
        let mut resumed =
            TrainingBatchStream::resume_with(cursor, [&corpus.0], &config, Some(shuffle)).unwrap();
        assert_eq!(
            resumed
                .by_ref()
                .take(24)
                .map(Result::unwrap)
                .collect::<Vec<_>>(),
            expected
        );
        assert_eq!(prefix.len(), 3);
    }

    #[test]
    fn shuffle_cursor_preserves_sparse_bpe_source_version_five() {
        let mut bytes = vec![b'a'; 300 * 1024];
        bytes.push(b'\n');
        let corpus = TempFile::from_bytes(&bytes);
        let config = BatchConfig::new(1, 4).unwrap();
        let shuffle = BatchShuffleConfig {
            buffer_batches: 2,
            seed: 71,
        };
        let mut uninterrupted = TrainingBatchStream::from_paths_with_tokenizer(
            [&corpus.0],
            config.clone(),
            sparse_tokenizer(),
            Some(shuffle),
        )
        .unwrap();
        uninterrupted.next().unwrap().unwrap();
        let cursor = uninterrupted.cursor().unwrap();
        assert_eq!(cursor.version, 6);
        assert_eq!(cursor.source_version, Some(5));
        let cursor = LmBatchCursor::from_bytes(&cursor.to_bytes().unwrap()).unwrap();
        let expected: Vec<_> = uninterrupted.by_ref().take(5).map(Result::unwrap).collect();
        let mut resumed =
            TrainingBatchStream::resume_with(cursor, [&corpus.0], &config, Some(shuffle)).unwrap();
        assert_eq!(
            resumed
                .by_ref()
                .take(5)
                .map(Result::unwrap)
                .collect::<Vec<_>>(),
            expected
        );
    }

    #[test]
    fn shuffle_cannot_be_enabled_midway_through_an_ordered_legacy_run() {
        let corpus = TempFile::corpus(8);
        let config = config();
        let mut ordered = TrainingBatchStream::from_paths_with_tokenizer(
            [&corpus.0],
            config.clone(),
            TextTokenizer::Byte,
            None,
        )
        .unwrap();
        ordered.next().unwrap().unwrap();
        let cursor = ordered.cursor().unwrap();
        let error =
            match TrainingBatchStream::resume_with(cursor, [&corpus.0], &config, Some(shuffle())) {
                Ok(_) => panic!("shuffle cannot be enabled midway through an ordered run"),
                Err(error) => error.to_string(),
            };
        assert!(error.contains("cannot enable --shuffle-buffer"));
    }

    #[test]
    fn empty_corpus_returns_end_without_restarting_epochs() {
        let corpus = TempFile::corpus(0);
        let mut stream = TrainingBatchStream::from_paths_with_tokenizer(
            [&corpus.0],
            config(),
            TextTokenizer::Byte,
            Some(shuffle()),
        )
        .unwrap();
        assert!(stream.next().is_none());
        assert!(stream.next().is_none());
    }

    #[test]
    fn shuffle_memory_limit_rejects_configuration_before_reserving() {
        let large_batch = BatchConfig::new(4_096, 2_048).unwrap();
        let one_batch = BatchShuffleConfig {
            buffer_batches: 1,
            seed: 1,
        };
        assert!(one_batch.validate(&large_batch).is_err());
        let too_many = BatchShuffleConfig {
            buffer_batches: super::MAX_SHUFFLE_BUFFER_BATCHES + 1,
            seed: 1,
        };
        assert!(too_many.validate(&config()).is_err());
    }

    #[test]
    fn shuffle_cursor_rejects_invalid_pending_token_ids() {
        let corpus = TempFile::corpus(8);
        let mut stream = TrainingBatchStream::from_paths_with_tokenizer(
            [&corpus.0],
            config(),
            TextTokenizer::Byte,
            Some(shuffle()),
        )
        .unwrap();
        stream.next().unwrap().unwrap();
        let mut cursor = stream.cursor().unwrap();
        cursor.shuffle.as_mut().unwrap().buffer[0].ids[0] = 300;
        assert!(cursor.to_bytes().is_err());
    }

    #[test]
    fn shuffle_cursor_rejects_invalid_epoch_state_and_version_zero() {
        let corpus = TempFile::corpus(8);
        let mut stream = TrainingBatchStream::from_paths_with_tokenizer(
            [&corpus.0],
            config(),
            TextTokenizer::Byte,
            Some(shuffle()),
        )
        .unwrap();
        stream.next().unwrap().unwrap();
        let mut cursor = stream.cursor().unwrap();

        cursor.shuffle.as_mut().unwrap().terminal = true;
        assert!(cursor.to_bytes().is_err());

        let mut legacy = stream.cursor().unwrap();
        legacy.version = 0;
        assert!(legacy.to_bytes().is_err());
    }

    #[test]
    fn compact_shuffle_decoder_rejects_oversized_shape_before_allocating_ids() {
        let corpus = TempFile::corpus(8);
        let mut stream = TrainingBatchStream::from_paths_with_tokenizer(
            [&corpus.0],
            config(),
            TextTokenizer::Byte,
            Some(shuffle()),
        )
        .unwrap();
        stream.next().unwrap().unwrap();
        let cursor = stream.cursor().unwrap();
        let mut value = serde_json::to_value(cursor).unwrap();
        value["shuffle"]["buffer"] =
            serde_json::Value::String("0100000001000000ffffffff".to_owned());
        let payload = serde_json::to_vec(&value).unwrap();
        let mut bytes = Vec::with_capacity(16 + payload.len());
        bytes.extend_from_slice(b"CRADAT01");
        bytes.extend_from_slice(&checksum(&payload).to_le_bytes());
        bytes.extend_from_slice(&payload);
        assert!(LmBatchCursor::from_bytes(&bytes).is_err());
    }

    fn wrap_cursor_payload(payload: &[u8]) -> Vec<u8> {
        let mut bytes = Vec::with_capacity(16 + payload.len());
        bytes.extend_from_slice(b"CRADAT01");
        bytes.extend_from_slice(&checksum(payload).to_le_bytes());
        bytes.extend_from_slice(payload);
        bytes
    }

    fn decode_cursor_through_both_paths(bytes: &[u8]) -> Result<Vec<u8>, String> {
        let from_bytes = LmBatchCursor::from_bytes(bytes)
            .map(|cursor| cursor.to_bytes().unwrap())
            .map_err(|error| error.to_string());
        let mut reader = Cursor::new(bytes);
        let from_reader = LmBatchCursor::from_reader(&mut reader, bytes.len() as u64)
            .map(|cursor| cursor.to_bytes().unwrap())
            .map_err(|error| error.to_string());
        match (&from_reader, &from_bytes) {
            (Ok(reader_bytes), Ok(slice_bytes)) => assert_eq!(reader_bytes, slice_bytes),
            (Err(reader_error), Err(slice_error)) => {
                // serde_json's reader and slice backends report adjacent
                // columns for duplicate keys, while agreeing on the failure.
                fn without_location(error: &str) -> &str {
                    error
                        .split_once(" at line ")
                        .map_or(error, |(kind, _)| kind)
                }
                assert_eq!(
                    without_location(reader_error),
                    without_location(slice_error)
                );
            }
            (reader_result, slice_result) => {
                panic!("reader and slice results differ: {reader_result:?} vs {slice_result:?}")
            }
        }
        from_reader
    }

    #[test]
    fn legacy_reader_paths_agree_on_shuffle_json_semantics() {
        let corpus = TempFile::corpus(1);
        let mut stream = TrainingBatchStream::from_paths_with_tokenizer(
            [&corpus.0],
            config(),
            TextTokenizer::Byte,
            Some(shuffle()),
        )
        .unwrap();
        stream.next().unwrap().unwrap();
        let cursor = stream.cursor().unwrap();
        let original = legacy_cursor_bytes(&cursor);
        let original_payload = &original[16..];
        let canonical = cursor.to_bytes().unwrap();

        // JSON escapes are decoded before the legacy hex parser sees the
        // string. A bounded reader must preserve that complete string meaning.
        let payload_text = std::str::from_utf8(original_payload).unwrap();
        let hex = serde_json::from_slice::<serde_json::Value>(original_payload).unwrap()["shuffle"]
            ["buffer"]
            .as_str()
            .unwrap()
            .to_owned();
        let escaped_hex = hex
            .bytes()
            .map(|byte| format!("\\u{byte:04x}"))
            .collect::<String>();
        let raw_hex = format!("\"buffer\":\"{hex}\"");
        let escaped_raw_hex = format!("\"buffer\":\"{escaped_hex}\"");
        let escaped_payload = payload_text.replacen(&raw_hex, &escaped_raw_hex, 1);
        assert_ne!(escaped_payload, payload_text);
        assert_eq!(
            decode_cursor_through_both_paths(&wrap_cursor_payload(escaped_payload.as_bytes()))
                .unwrap(),
            canonical
        );

        // serde_json::Value's map order differs from the writer's order. The
        // saved field order is not part of CRADAT01's accepted JSON contract.
        let reordered = serde_json::to_vec(
            &serde_json::from_slice::<serde_json::Value>(original_payload).unwrap(),
        )
        .unwrap();
        assert_eq!(
            decode_cursor_through_both_paths(&wrap_cursor_payload(&reordered)).unwrap(),
            canonical
        );

        // Duplicate fields remain serde errors, even when the later value is
        // itself bad. This checks that an optimization cannot eagerly surface
        // a later buffer error before the map visitor reaches that field.
        let duplicate_payload =
            payload_text.replacen(&raw_hex, &format!("{raw_hex},\"buffer\":\"gg\""), 1);
        let duplicate_error =
            decode_cursor_through_both_paths(&wrap_cursor_payload(duplicate_payload.as_bytes()))
                .unwrap_err();
        assert!(
            duplicate_error.contains("duplicate field"),
            "{duplicate_error}"
        );

        let shuffle_key = ",\"shuffle\":";
        let shuffle_start = payload_text.rfind(shuffle_key).unwrap();
        let shuffle_object =
            &payload_text[shuffle_start + shuffle_key.len()..payload_text.len() - 1];
        let duplicate_shuffle_payload = format!(
            "{},\"shuffle\":{shuffle_object},\"shuffle\":{shuffle_object}}}",
            &payload_text[..shuffle_start]
        );
        let duplicate_shuffle_error = decode_cursor_through_both_paths(&wrap_cursor_payload(
            duplicate_shuffle_payload.as_bytes(),
        ))
        .unwrap_err();
        assert!(
            duplicate_shuffle_error.contains("duplicate field `shuffle`"),
            "{duplicate_shuffle_error}"
        );

        // Error priority follows the JSON field order: earlier invalid fields
        // beat a later invalid hex string; an earlier buffer error beats a
        // later invalid field. Re-serializing Value sorts buffer first.
        let mut later_buffer = payload_text.replace(&raw_hex, "\"buffer\":\"gg\"");
        later_buffer = later_buffer.replace("\"terminal\":false", "\"terminal\":\"bad\"");
        let later_buffer_error =
            decode_cursor_through_both_paths(&wrap_cursor_payload(later_buffer.as_bytes()))
                .unwrap_err();
        assert!(
            later_buffer_error.contains("expected a boolean"),
            "{later_buffer_error}"
        );

        let mut earlier_buffer_value =
            serde_json::from_slice::<serde_json::Value>(original_payload).unwrap();
        earlier_buffer_value["shuffle"]["buffer"] = serde_json::Value::String("gg".into());
        earlier_buffer_value["shuffle"]["terminal"] = serde_json::Value::String("bad".into());
        let earlier_buffer = serde_json::to_vec(&earlier_buffer_value).unwrap();
        let earlier_buffer_error =
            decode_cursor_through_both_paths(&wrap_cursor_payload(&earlier_buffer)).unwrap_err();
        assert!(
            earlier_buffer_error.contains("invalid hexadecimal digit"),
            "{earlier_buffer_error}"
        );

        // Invalid JSON escapes are parser failures, not malformed hex, and a
        // checksum failure must continue to outrank either parse failure.
        let invalid_escape = payload_text.replacen(&raw_hex, "\"buffer\":\"\\q\"", 1);
        let invalid_escape_bytes = wrap_cursor_payload(invalid_escape.as_bytes());
        let invalid_escape_error =
            decode_cursor_through_both_paths(&invalid_escape_bytes).unwrap_err();
        assert!(
            invalid_escape_error.contains("invalid escape"),
            "{invalid_escape_error}"
        );

        let mut bad_checksum = wrap_cursor_payload(invalid_escape.as_bytes());
        bad_checksum[8] ^= 0x01;
        let checksum_error = decode_cursor_through_both_paths(&bad_checksum).unwrap_err();
        assert!(
            checksum_error.contains("checksum mismatch"),
            "{checksum_error}"
        );

        let malformed_payload = &original_payload[..original_payload.len() - 1];
        let malformed_error =
            decode_cursor_through_both_paths(&wrap_cursor_payload(malformed_payload)).unwrap_err();
        assert!(
            malformed_error.contains("invalid data cursor"),
            "{malformed_error}"
        );
    }

    #[derive(Debug, Deserialize)]
    struct EncodedShuffleBuffer(#[serde(with = "super::shuffle_buffer")] Vec<super::BatchSnapshot>);

    #[test]
    fn streaming_hex_decode_preserves_legacy_validation_priority() {
        let decode = |encoded: &str| {
            let json = serde_json::to_string(encoded).unwrap();
            serde_json::from_str::<EncodedShuffleBuffer>(&json)
                .unwrap_err()
                .to_string()
        };
        let error = decode("010000000000000001000000gg");
        assert!(error.contains("invalid hexadecimal digit"), "{error}");

        let error = decode("0100000001000000020000000000000000000002");
        assert!(error.contains("payload is truncated"), "{error}");

        let error = decode("010000000100000001000000000000000000000002");
        assert!(error.contains("mask byte must be 0 or 1"), "{error}");

        let error = decode("0000000000");
        assert!(error.contains("trailing bytes"), "{error}");

        let json = serde_json::to_string(
            "0200000001000000010000002a00000000000000010100000002000000ffffffffffffffff00070000000000000001",
        )
        .unwrap();
        let decoded: EncodedShuffleBuffer = serde_json::from_str(&json).unwrap();
        assert_eq!(decoded.0.len(), 2);
        assert_eq!((decoded.0[0].rows, decoded.0[0].seq_len), (1, 1));
        assert_eq!(decoded.0[0].ids, [42]);
        assert_eq!(decoded.0[0].valid, [true]);
        assert_eq!((decoded.0[1].rows, decoded.0[1].seq_len), (1, 2));
        assert_eq!(decoded.0[1].ids, [-1, 7]);
        assert_eq!(decoded.0[1].valid, [false, true]);
    }

    #[test]
    fn source_errors_cannot_be_checkpointed_as_clean_shuffle_eof() {
        let corpus = TempFile::from_bytes(b"!!\n@@\n##\n\xff\n");
        let mut stream = TrainingBatchStream::from_paths_with_tokenizer(
            [&corpus.0],
            config(),
            TextTokenizer::Byte,
            Some(BatchShuffleConfig {
                buffer_batches: 1,
                seed: 9,
            }),
        )
        .unwrap();
        assert!(stream.next().unwrap().is_ok());
        assert!(stream.next().unwrap().is_ok());
        assert!(stream.next().unwrap().is_err());
        assert!(stream.cursor().is_err());
    }

    #[test]
    fn shuffled_epoch_rejects_a_source_changed_after_the_first_epoch() {
        let corpus = TempFile::corpus(3);
        let mut stream = TrainingBatchStream::from_paths_with_tokenizer(
            [&corpus.0],
            config(),
            TextTokenizer::Byte,
            Some(BatchShuffleConfig {
                buffer_batches: 1,
                seed: 11,
            }),
        )
        .unwrap();
        for _ in 0..3 {
            assert!(stream.next().unwrap().is_ok());
        }
        fs::write(&corpus.0, "changed source\n").unwrap();
        assert!(stream.next().unwrap().is_err());
    }

    fn checksum(bytes: &[u8]) -> u64 {
        let mut hash = 0xcbf2_9ce4_8422_2325_u64;
        for byte in bytes {
            hash ^= u64::from(*byte);
            hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
        }
        hash
    }

    #[derive(Serialize)]
    struct LegacyCursor<'a> {
        version: u32,
        #[serde(skip_serializing_if = "Option::is_none")]
        source_version: Option<&'a u32>,
        paths: &'a [PathBuf],
        source_stamps: &'a [super::super::SourceStamp],
        config: &'a BatchConfig,
        tokenizer: &'a TextTokenizer,
        next_path: usize,
        current_path_index: Option<usize>,
        current_format: &'a super::super::DocumentFormat,
        line_number: u64,
        reader_offset: Option<u64>,
        document_ids: &'a [i64],
        next_window: usize,
        yielded_batches: u64,
        exhausted: bool,
        streaming_text: &'a Option<super::super::StreamingTextDocument>,
        streaming_jsonl: &'a Option<super::super::StreamingJsonlDocument>,
        streaming_tokens: &'a [i64],
        bpe_pending_tokens: &'a [Option<u32>],
        #[serde(skip_serializing_if = "Option::is_none")]
        bpe_mode: Option<&'a super::super::bpe_sparse::BpeStreamMode>,
        #[serde(skip_serializing_if = "slice_is_empty")]
        bpe_work_stack: &'a [super::super::bpe_sparse::BpeWorkItem],
        bpe_flush_rank: Option<usize>,
        bpe_input_pending: &'a [u8],
        #[serde(skip_serializing_if = "Option::is_none")]
        shuffle: Option<&'a super::BatchShuffleCursor>,
    }

    impl<'a> From<&'a LmBatchCursor> for LegacyCursor<'a> {
        fn from(cursor: &'a LmBatchCursor) -> Self {
            Self {
                version: cursor.version,
                source_version: cursor.source_version.as_ref(),
                paths: &cursor.paths,
                source_stamps: &cursor.source_stamps,
                config: &cursor.config,
                tokenizer: &cursor.tokenizer,
                next_path: cursor.next_path,
                current_path_index: cursor.current_path_index,
                current_format: &cursor.current_format,
                line_number: cursor.line_number,
                reader_offset: cursor.reader_offset,
                document_ids: &cursor.document_ids,
                next_window: cursor.next_window,
                yielded_batches: cursor.yielded_batches,
                exhausted: cursor.exhausted,
                streaming_text: &cursor.streaming_text,
                streaming_jsonl: &cursor.streaming_jsonl,
                streaming_tokens: &cursor.streaming_tokens,
                bpe_pending_tokens: &cursor.bpe_pending_tokens,
                bpe_mode: cursor.bpe_mode.as_ref(),
                bpe_work_stack: &cursor.bpe_work_stack,
                bpe_flush_rank: cursor.bpe_flush_rank,
                bpe_input_pending: &cursor.bpe_input_pending,
                shuffle: cursor.shuffle.as_ref(),
            }
        }
    }

    fn slice_is_empty<T>(slice: &&[T]) -> bool {
        slice.is_empty()
    }

    fn legacy_cursor_bytes(cursor: &LmBatchCursor) -> Vec<u8> {
        let payload = serde_json::to_vec(&LegacyCursor::from(cursor)).unwrap();
        let mut bytes = Vec::with_capacity(16 + payload.len());
        bytes.extend_from_slice(b"CRADAT01");
        bytes.extend_from_slice(&checksum(&payload).to_le_bytes());
        bytes.extend_from_slice(&payload);
        bytes
    }

    struct ChecksumWriter<W> {
        inner: W,
        checksum: u64,
        length: u64,
    }

    impl<W> ChecksumWriter<W> {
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

    impl<W: Write> Write for ChecksumWriter<W> {
        fn write(&mut self, bytes: &[u8]) -> io::Result<usize> {
            let written = self.inner.write(bytes)?;
            self.length += written as u64;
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

    fn write_legacy_cursor_file(cursor: &LmBatchCursor, path: &std::path::Path) {
        let mut measured = ChecksumWriter::new(io::sink());
        serde_json::to_writer(&mut measured, &LegacyCursor::from(cursor)).unwrap();
        let (_, checksum, length) = measured.into_parts();

        let mut output = BufWriter::new(File::create(path).unwrap());
        output.write_all(b"CRADAT01").unwrap();
        output.write_all(&checksum.to_le_bytes()).unwrap();
        let mut payload = ChecksumWriter::new(output);
        serde_json::to_writer(&mut payload, &LegacyCursor::from(cursor)).unwrap();
        let (mut output, actual_checksum, actual_length) = payload.into_parts();
        assert_eq!(actual_checksum, checksum);
        assert_eq!(actual_length, length);
        output.flush().unwrap();
    }

    fn assert_files_equal(left: &std::path::Path, right: &std::path::Path) {
        let mut left = File::open(left).unwrap();
        let mut right = File::open(right).unwrap();
        let mut left_chunk = [0u8; 64 * 1024];
        let mut right_chunk = [0u8; 64 * 1024];
        loop {
            let left_len = left.read(&mut left_chunk).unwrap();
            let right_len = right.read(&mut right_chunk).unwrap();
            assert_eq!(left_len, right_len);
            assert_eq!(&left_chunk[..left_len], &right_chunk[..right_len]);
            if left_len == 0 {
                break;
            }
        }
    }

    fn legacy_shuffle_hex(cursor: &LmBatchCursor) -> Option<String> {
        let state = cursor.shuffle.as_ref()?;
        let mut binary = Vec::new();
        binary.extend_from_slice(&(state.buffer.len() as u32).to_le_bytes());
        for batch in &state.buffer {
            binary.extend_from_slice(&(batch.rows as u32).to_le_bytes());
            binary.extend_from_slice(&(batch.seq_len as u32).to_le_bytes());
            for (&id, &valid) in batch.ids.iter().zip(&batch.valid) {
                binary.extend_from_slice(&id.to_le_bytes());
                binary.push(u8::from(valid));
            }
        }
        const HEX: &[u8; 16] = b"0123456789abcdef";
        let mut encoded = String::with_capacity(binary.len() * 2);
        for byte in binary {
            encoded.push(char::from(HEX[usize::from(byte >> 4)]));
            encoded.push(char::from(HEX[usize::from(byte & 0x0f)]));
        }
        Some(encoded)
    }

    fn assert_streaming_write_matches_legacy(cursor: &LmBatchCursor) {
        let expected = legacy_cursor_bytes(cursor);
        assert_eq!(cursor.to_bytes().unwrap(), expected);

        if let Some(expected_hex) = legacy_shuffle_hex(cursor) {
            let json = serde_json::to_value(cursor).unwrap();
            assert_eq!(
                json["shuffle"]["buffer"].as_str(),
                Some(expected_hex.as_str())
            );
        }

        let plan = cursor.prepare_streaming_write().unwrap();
        assert_eq!(plan.encoded_len() as usize, expected.len());
        let mut streamed = Vec::new();
        assert_eq!(plan.write_to(&mut streamed).unwrap(), expected.len() as u64);
        assert_eq!(streamed, expected);
        let decoded = LmBatchCursor::from_bytes(&streamed).unwrap();
        assert_eq!(decoded.to_bytes().unwrap(), expected);
        let mut reader = Cursor::new(expected.as_slice());
        let streamed_decoded =
            LmBatchCursor::from_reader(&mut reader, expected.len() as u64).unwrap();
        assert_eq!(streamed_decoded.to_bytes().unwrap(), expected);
    }

    #[test]
    fn streaming_cursor_write_preserves_legacy_ordered_and_shuffled_bytes() {
        let corpus = TempFile::corpus(12);
        let config = config();
        let mut ordered = LmBatchStream::from_path(&corpus.0, config.clone()).unwrap();
        ordered.next().unwrap().unwrap();
        let ordered_cursor = ordered.cursor().unwrap();
        assert_eq!(ordered_cursor.version, 4);
        for version in 1..=5 {
            let mut legacy_cursor = ordered_cursor.clone();
            legacy_cursor.version = version;
            assert_streaming_write_matches_legacy(&legacy_cursor);
        }

        let mut shuffled = TrainingBatchStream::from_paths_with_tokenizer(
            [&corpus.0],
            config,
            TextTokenizer::Byte,
            Some(shuffle()),
        )
        .unwrap();
        shuffled.next().unwrap().unwrap();
        let shuffled_cursor = shuffled.cursor().unwrap();
        assert_eq!(shuffled_cursor.version, 6);
        assert_streaming_write_matches_legacy(&shuffled_cursor);

        let mut long_document = vec![b'a'; 300 * 1024];
        long_document.push(b'\n');
        let sparse_corpus = TempFile::from_bytes(&long_document);
        let sparse_config = BatchConfig::new(1, 4).unwrap();
        let mut sparse = TrainingBatchStream::from_paths_with_tokenizer(
            [&sparse_corpus.0],
            sparse_config,
            sparse_tokenizer(),
            Some(BatchShuffleConfig {
                buffer_batches: 2,
                seed: 81,
            }),
        )
        .unwrap();
        sparse.next().unwrap().unwrap();
        let sparse_cursor = sparse.cursor().unwrap();
        assert_eq!(sparse_cursor.source_version, Some(5));
        assert_streaming_write_matches_legacy(&sparse_cursor);
    }

    #[test]
    fn streaming_cursor_matches_legacy_bytes_at_the_maximum_shuffle_buffer() {
        const SEQ_LEN: usize = 1_799;
        let corpus = TempFile::corpus(1);
        let mut stream = TrainingBatchStream::from_paths_with_tokenizer(
            [&corpus.0],
            config(),
            TextTokenizer::Byte,
            Some(shuffle()),
        )
        .unwrap();
        stream.next().unwrap().unwrap();
        let mut cursor = stream.cursor().unwrap();

        cursor.paths[0] = PathBuf::from("prefix-\"shuffle\":{\"buffer\":\"decoy\"}");
        cursor.config.seq_len = SEQ_LEN;
        cursor.yielded_batches = super::MAX_SHUFFLE_BUFFER_BATCHES as u64;
        let state = cursor.shuffle.as_mut().unwrap();
        state.config.buffer_batches = super::MAX_SHUFFLE_BUFFER_BATCHES;
        let mut ids = vec![cursor.config.pad_token_id as i64; SEQ_LEN];
        ids[0] = 1;
        ids[1] = 2;
        let mut valid = vec![false; SEQ_LEN];
        valid[0] = true;
        valid[1] = true;
        state.buffer = vec![
            super::BatchSnapshot {
                rows: 1,
                seq_len: SEQ_LEN,
                ids,
                valid,
            };
            super::MAX_SHUFFLE_BUFFER_BATCHES
        ];

        let legacy = TempFile::from_bytes(&[]);
        let streamed = TempFile::from_bytes(&[]);
        let saved = TempFile::from_bytes(&[]);
        fs::remove_file(&saved.0).unwrap();
        write_legacy_cursor_file(&cursor, &legacy.0);
        let plan = cursor.prepare_streaming_write().unwrap();
        let mut output = BufWriter::new(File::create(&streamed.0).unwrap());
        assert_eq!(plan.write_to(&mut output).unwrap(), plan.encoded_len());
        output.flush().unwrap();
        assert_files_equal(&legacy.0, &streamed.0);
        cursor.save_to(&saved.0).unwrap();
        assert_files_equal(&legacy.0, &saved.0);
    }
}
