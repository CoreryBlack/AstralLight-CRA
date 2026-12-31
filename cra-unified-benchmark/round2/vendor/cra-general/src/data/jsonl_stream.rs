//! Bounded-memory JSONL text sampling used while fitting the BPE vocabulary.
//!
//! `serde_json::Value` and a `String` are convenient for short records, but
//! they retain an entire long JSONL record and its text field at once. This
//! reader validates each record with serde_json's streaming deserializer,
//! then scans its strings incrementally and keeps only the requested UTF-8
//! prefix. The second pass is needed because `IgnoredAny` deliberately skips
//! some Unicode string-value validation (for example unpaired surrogates).

use std::fs::{self, File, OpenOptions};
use std::io::{self, BufRead, BufWriter, Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use serde::Deserialize;

use super::{DataError, validate_utf8_chunk};

const MAX_JSON_DEPTH: usize = 127;
static NEXT_SPOOL_ID: AtomicU64 = AtomicU64::new(0);
const FLOAT_OVERFLOW_THRESHOLD: &str = "179769313486231580793728971405303415079934132710037826936173778980444968292764750946649017977587207096330286416692887910946555547851940402630657488671505820681908902000708383676273854845817711531764475730270069855571366959622842914819860834936475292719074168444365510704342711559699508093042880177904174497792";

#[derive(Debug)]
pub(super) struct JsonlTextSample {
    /// The complete physical record contained only Unicode whitespace.
    pub raw_line_whitespace: bool,
    /// The selected `text` field was absent or consisted only of whitespace.
    pub text_all_whitespace: bool,
    /// At most `max_bytes` UTF-8 bytes, ending at a code point boundary.
    pub excerpt: Vec<u8>,
    /// The selected text contained bytes beyond the retained prefix.
    pub truncated: bool,
}

/// A validated JSONL text value decoded to a temporary file. The file is
/// private to this process and removed when the owner is dropped.
pub(super) struct JsonlTextSpool {
    pub start: u64,
    pub end: u64,
    pub after_line: u64,
    pub decoded_len: u64,
    pub text_all_whitespace: bool,
    pub spool: TemporarySpool,
}

pub(super) struct TemporarySpool {
    path: Option<PathBuf>,
    pub file: Option<File>,
}

impl TemporarySpool {
    fn create(source: &Path) -> Result<Self, DataError> {
        loop {
            let id = NEXT_SPOOL_ID.fetch_add(1, Ordering::Relaxed);
            let path = std::env::temp_dir().join(format!(
                "cra-general-jsonl-{}-{id}.spool",
                std::process::id()
            ));
            let mut options = OpenOptions::new();
            options.read(true).write(true).create_new(true);
            #[cfg(unix)]
            {
                use std::os::unix::fs::OpenOptionsExt;
                options.mode(0o600);
            }
            match options.open(&path) {
                Ok(file) => {
                    #[cfg(unix)]
                    {
                        if let Err(error) = fs::remove_file(&path) {
                            drop(file);
                            let _ = fs::remove_file(&path);
                            return Err(DataError::Io {
                                path: source.to_path_buf(),
                                source: error,
                            });
                        }
                        return Ok(Self {
                            path: None,
                            file: Some(file),
                        });
                    }
                    #[cfg(not(unix))]
                    return Ok(Self {
                        path: Some(path),
                        file: Some(file),
                    });
                }
                Err(error) if error.kind() == io::ErrorKind::AlreadyExists => continue,
                Err(source_error) => {
                    return Err(DataError::Io {
                        path: source.to_path_buf(),
                        source: source_error,
                    });
                }
            }
        }
    }
}

impl Drop for TemporarySpool {
    fn drop(&mut self) {
        drop(self.file.take());
        if let Some(path) = self.path.as_ref() {
            let _ = fs::remove_file(path);
        }
    }
}

#[derive(Debug, PartialEq, Eq)]
struct RecordBounds {
    start: u64,
    end: u64,
    after_line: u64,
    all_whitespace: bool,
    nesting_too_deep: bool,
}

/// Bound serde_json's `IgnoredAny` scratch stack before invoking it. Its
/// ignore-value implementation does not enforce Value's recursion limit and
/// otherwise grows a byte per nested container on adversarial records.
#[derive(Default)]
struct NestingTracker {
    depth: usize,
    in_string: bool,
    escaped: bool,
    too_deep: bool,
}

impl NestingTracker {
    fn consume(&mut self, bytes: &[u8]) {
        for &byte in bytes {
            if self.in_string {
                if self.escaped {
                    self.escaped = false;
                } else if byte == b'\\' {
                    self.escaped = true;
                } else if byte == b'"' {
                    self.in_string = false;
                }
            } else {
                match byte {
                    b'"' => self.in_string = true,
                    b'{' | b'[' => {
                        self.depth = self.depth.saturating_add(1);
                        self.too_deep |= self.depth > MAX_JSON_DEPTH;
                    }
                    b'}' | b']' => self.depth = self.depth.saturating_sub(1),
                    _ => {}
                }
            }
        }
    }
}

/// Read one JSONL line without retaining it, validate and decode its selected
/// text field, and retain at most `max_bytes` decoded UTF-8 bytes.
pub(super) fn read_text_sample_line<R: BufRead + Seek>(
    reader: &mut R,
    path: &Path,
    text_key: &str,
    max_bytes: usize,
    line_number: usize,
) -> Result<Option<JsonlTextSample>, DataError> {
    let Some(bounds) = read_record_bounds(reader, path)? else {
        return Ok(None);
    };
    if bounds.all_whitespace {
        return Ok(Some(JsonlTextSample {
            raw_line_whitespace: true,
            text_all_whitespace: true,
            excerpt: Vec::new(),
            truncated: false,
        }));
    }
    if bounds.nesting_too_deep {
        return Err(DataError::Record {
            path: path.to_path_buf(),
            line: line_number,
            message: "invalid JSONL record: JSON nesting limit exceeded".to_owned(),
        });
    }

    let result = (|| -> Result<JsonlTextSample, DataError> {
        reader
            .seek(SeekFrom::Start(bounds.start))
            .map_err(|source| DataError::Io {
                path: path.to_path_buf(),
                source,
            })?;
        validate_json_record(reader, bounds.end - bounds.start, path, line_number)?;

        reader
            .seek(SeekFrom::Start(bounds.start))
            .map_err(|source| DataError::Io {
                path: path.to_path_buf(),
                source,
            })?;
        let mut sink = SampleSink {
            max_bytes,
            capture: None,
        };
        scan_json_record(reader, bounds.end - bounds.start, text_key, &mut sink).map_err(
            |error| match error {
                ScanError::Io(source) => DataError::Io {
                    path: path.to_path_buf(),
                    source,
                },
                ScanError::Invalid(message) => DataError::Record {
                    path: path.to_path_buf(),
                    line: line_number,
                    message: if message == "JSONL record must be an object" {
                        message
                    } else {
                        format!("invalid JSONL record: {message}")
                    },
                },
            },
        )?;
        let Some(capture) = sink.capture else {
            return Err(DataError::Record {
                path: path.to_path_buf(),
                line: line_number,
                message: format!("field {text_key:?} must be a string"),
            });
        };
        Ok(JsonlTextSample {
            raw_line_whitespace: false,
            text_all_whitespace: capture.all_whitespace,
            truncated: capture.total_bytes > capture.excerpt.len() as u64,
            excerpt: capture.excerpt,
        })
    })();

    // Keep subsequent reads aligned even if a malformed record is reported.
    let restore = reader.seek(SeekFrom::Start(bounds.after_line));
    match (result, restore) {
        (Err(error), _) => Err(error),
        (Ok(_), Err(source)) => Err(DataError::Io {
            path: path.to_path_buf(),
            source,
        }),
        (Ok(sample), Ok(_)) => Ok(Some(sample)),
    }
}

/// Validate a complete JSONL record and decode its last top-level `text_key`
/// value into an unlinked temporary file. Memory use stays bounded by the JSON
/// parser and I/O buffers regardless of the field length.
pub(super) fn read_text_spool_line<R: BufRead + Seek>(
    reader: &mut R,
    path: &Path,
    text_key: &str,
    line_number: usize,
) -> Result<Option<JsonlTextSpool>, DataError> {
    let Some(bounds) = read_record_bounds(reader, path)? else {
        return Ok(None);
    };
    if bounds.all_whitespace {
        return Ok(Some(JsonlTextSpool {
            start: bounds.start,
            end: bounds.end,
            after_line: bounds.after_line,
            decoded_len: 0,
            text_all_whitespace: true,
            spool: TemporarySpool::create(path)?,
        }));
    }
    if bounds.nesting_too_deep {
        return Err(DataError::Record {
            path: path.to_path_buf(),
            line: line_number,
            message: "invalid JSONL record: JSON nesting limit exceeded".to_owned(),
        });
    }

    let mut spool = TemporarySpool::create(path)?;
    let result = (|| -> Result<(u64, bool), DataError> {
        reader
            .seek(SeekFrom::Start(bounds.start))
            .map_err(|source| DataError::Io {
                path: path.to_path_buf(),
                source,
            })?;
        validate_json_record(reader, bounds.end - bounds.start, path, line_number)?;

        reader
            .seek(SeekFrom::Start(bounds.start))
            .map_err(|source| DataError::Io {
                path: path.to_path_buf(),
                source,
            })?;
        let mut sink = SpoolSink {
            writer: BufWriter::with_capacity(
                32 * 1024,
                spool.file.as_mut().expect("spool file is open"),
            ),
            length: 0,
            all_whitespace: true,
            present: false,
        };
        scan_json_record(reader, bounds.end - bounds.start, text_key, &mut sink).map_err(
            |error| match error {
                ScanError::Io(source) => DataError::Io {
                    path: path.to_path_buf(),
                    source,
                },
                ScanError::Invalid(message) => DataError::Record {
                    path: path.to_path_buf(),
                    line: line_number,
                    message: if message == "JSONL record must be an object" {
                        message
                    } else {
                        format!("invalid JSONL record: {message}")
                    },
                },
            },
        )?;
        sink.finish().map_err(|error| match error {
            ScanError::Io(source) => DataError::Io {
                path: path.to_path_buf(),
                source,
            },
            ScanError::Invalid(message) => DataError::Record {
                path: path.to_path_buf(),
                line: line_number,
                message: format!("invalid JSONL record: {message}"),
            },
        })?;
        if !sink.present {
            return Err(DataError::Record {
                path: path.to_path_buf(),
                line: line_number,
                message: format!("field {text_key:?} must be a string"),
            });
        }
        let decoded_len = sink.length;
        let text_all_whitespace = sink.all_whitespace;
        drop(sink);
        spool
            .file
            .as_mut()
            .expect("spool file is open")
            .seek(SeekFrom::Start(0))
            .map_err(|source| DataError::Io {
                path: path.to_path_buf(),
                source,
            })?;
        Ok((decoded_len, text_all_whitespace))
    })();

    // Keep subsequent reads aligned even when the record is malformed.
    let restore = reader.seek(SeekFrom::Start(bounds.after_line));
    match (result, restore) {
        (Err(error), _) => Err(error),
        (Ok(_), Err(source)) => Err(DataError::Io {
            path: path.to_path_buf(),
            source,
        }),
        (Ok((decoded_len, text_all_whitespace)), Ok(_)) => Ok(Some(JsonlTextSpool {
            start: bounds.start,
            end: bounds.end,
            after_line: bounds.after_line,
            decoded_len,
            text_all_whitespace,
            spool,
        })),
    }
}

fn read_record_bounds<R: BufRead + Seek>(
    reader: &mut R,
    path: &Path,
) -> Result<Option<RecordBounds>, DataError> {
    let start = reader.stream_position().map_err(|source| DataError::Io {
        path: path.to_path_buf(),
        source,
    })?;
    let mut offset = start;
    let mut saw_bytes = false;
    let mut all_whitespace = true;
    let mut pending_utf8 = Vec::with_capacity(4);
    let mut end = start;
    let mut nesting = NestingTracker::default();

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
        saw_bytes = true;
        {
            let bytes = reader.fill_buf().map_err(|source| DataError::Io {
                path: path.to_path_buf(),
                source,
            })?;
            let segment = &bytes[..segment_len];
            nesting.consume(segment);
            validate_utf8_chunk(segment, &mut pending_utf8, &mut all_whitespace).map_err(|_| {
                DataError::Io {
                    path: path.to_path_buf(),
                    source: io::Error::new(io::ErrorKind::InvalidData, "input is not UTF-8"),
                }
            })?;
            end = offset.checked_add(segment_len as u64).ok_or_else(|| {
                DataError::Config("JSONL source byte offset overflows u64".to_owned())
            })?;
        }
        reader.consume(consume);
        offset = offset.checked_add(consume as u64).ok_or_else(|| {
            DataError::Config("JSONL source byte offset overflows u64".to_owned())
        })?;
        if has_newline {
            break;
        }
    }

    if !saw_bytes {
        return Ok(None);
    }
    if !pending_utf8.is_empty() {
        return Err(DataError::Io {
            path: path.to_path_buf(),
            source: io::Error::new(io::ErrorKind::InvalidData, "input is not UTF-8"),
        });
    }
    Ok(Some(RecordBounds {
        start,
        end,
        after_line: offset,
        all_whitespace,
        nesting_too_deep: nesting.too_deep,
    }))
}

fn validate_json_record<R: BufRead + Seek>(
    reader: &mut R,
    length: u64,
    path: &Path,
    line_number: usize,
) -> Result<(), DataError> {
    let mut limited = (&mut *reader).take(length);
    let result = {
        let mut deserializer = serde_json::Deserializer::from_reader(&mut limited);
        serde::de::IgnoredAny::deserialize(&mut deserializer).and_then(|_| deserializer.end())
    };
    result.map_err(|error| {
        if error.is_io() {
            DataError::Io {
                path: path.to_path_buf(),
                source: error.into(),
            }
        } else {
            DataError::Record {
                path: path.to_path_buf(),
                line: line_number,
                message: format!("invalid JSONL record: {error}"),
            }
        }
    })
}

struct Capture {
    excerpt: Vec<u8>,
    total_bytes: u64,
    all_whitespace: bool,
    prefix_complete: bool,
}

trait TextFieldSink {
    fn begin(&mut self) -> Result<(), ScanError>;
    fn push(&mut self, character: char) -> Result<(), ScanError>;
    fn clear(&mut self) -> Result<(), ScanError>;
    fn present(&self) -> bool;
    fn finish(&mut self) -> Result<(), ScanError> {
        Ok(())
    }
}

struct SampleSink {
    max_bytes: usize,
    capture: Option<Capture>,
}

impl TextFieldSink for SampleSink {
    fn begin(&mut self) -> Result<(), ScanError> {
        self.capture = Some(Capture::new(self.max_bytes));
        Ok(())
    }

    fn push(&mut self, character: char) -> Result<(), ScanError> {
        self.capture
            .as_mut()
            .expect("selected string has an active sample capture")
            .push(character, self.max_bytes)
    }

    fn clear(&mut self) -> Result<(), ScanError> {
        self.capture = None;
        Ok(())
    }

    fn present(&self) -> bool {
        self.capture.is_some()
    }
}

struct SpoolSink<'a> {
    writer: BufWriter<&'a mut File>,
    length: u64,
    all_whitespace: bool,
    present: bool,
}

impl TextFieldSink for SpoolSink<'_> {
    fn begin(&mut self) -> Result<(), ScanError> {
        self.writer.flush().map_err(ScanError::Io)?;
        self.writer
            .seek(SeekFrom::Start(0))
            .map_err(ScanError::Io)?;
        self.writer.get_ref().set_len(0).map_err(ScanError::Io)?;
        self.writer
            .seek(SeekFrom::Start(0))
            .map_err(ScanError::Io)?;
        self.length = 0;
        self.all_whitespace = true;
        self.present = true;
        Ok(())
    }

    fn push(&mut self, character: char) -> Result<(), ScanError> {
        let mut encoded = [0; 4];
        let bytes = character.encode_utf8(&mut encoded).as_bytes();
        self.writer.write_all(bytes).map_err(ScanError::Io)?;
        self.length = self
            .length
            .checked_add(bytes.len() as u64)
            .ok_or_else(|| ScanError::Invalid("decoded text length overflows u64".to_owned()))?;
        self.all_whitespace &= character.is_whitespace();
        Ok(())
    }

    fn clear(&mut self) -> Result<(), ScanError> {
        self.writer.flush().map_err(ScanError::Io)?;
        self.writer
            .seek(SeekFrom::Start(0))
            .map_err(ScanError::Io)?;
        self.writer.get_ref().set_len(0).map_err(ScanError::Io)?;
        self.writer
            .seek(SeekFrom::Start(0))
            .map_err(ScanError::Io)?;
        self.length = 0;
        self.all_whitespace = true;
        self.present = false;
        Ok(())
    }

    fn present(&self) -> bool {
        self.present
    }

    fn finish(&mut self) -> Result<(), ScanError> {
        self.writer.flush().map_err(ScanError::Io)
    }
}

impl Capture {
    fn new(max_bytes: usize) -> Self {
        Self {
            excerpt: Vec::with_capacity(max_bytes.min(8192)),
            total_bytes: 0,
            all_whitespace: true,
            prefix_complete: false,
        }
    }

    fn push(&mut self, character: char, max_bytes: usize) -> Result<(), ScanError> {
        self.total_bytes = self
            .total_bytes
            .checked_add(character.len_utf8() as u64)
            .ok_or_else(|| ScanError::Invalid("decoded text length overflows u64".to_owned()))?;
        self.all_whitespace &= character.is_whitespace();
        if !self.prefix_complete && self.excerpt.len() + character.len_utf8() <= max_bytes {
            let mut encoded = [0; 4];
            self.excerpt
                .extend_from_slice(character.encode_utf8(&mut encoded).as_bytes());
        } else {
            self.prefix_complete = true;
        }
        Ok(())
    }
}

enum ScanError {
    Io(io::Error),
    Invalid(String),
}

struct Scanner<'a, R> {
    reader: &'a mut R,
    remaining: u64,
}

impl<'a, R: BufRead> Scanner<'a, R> {
    fn peek(&mut self) -> Result<Option<u8>, ScanError> {
        if self.remaining == 0 {
            return Ok(None);
        }
        let bytes = self.reader.fill_buf().map_err(ScanError::Io)?;
        bytes.first().copied().map(Some).ok_or_else(|| {
            ScanError::Io(io::Error::new(
                io::ErrorKind::UnexpectedEof,
                "short JSONL record",
            ))
        })
    }

    fn next(&mut self) -> Result<Option<u8>, ScanError> {
        let Some(byte) = self.peek()? else {
            return Ok(None);
        };
        self.reader.consume(1);
        self.remaining -= 1;
        Ok(Some(byte))
    }

    fn require(&mut self, expected: u8) -> Result<(), ScanError> {
        match self.next()? {
            Some(byte) if byte == expected => Ok(()),
            _ => Err(ScanError::Invalid(format!(
                "expected {:?}",
                char::from(expected)
            ))),
        }
    }

    fn whitespace(&mut self) -> Result<(), ScanError> {
        while matches!(self.peek()?, Some(b' ' | b'\t' | b'\r' | b'\n')) {
            self.next()?;
        }
        Ok(())
    }

    fn raw_character(&mut self, first: u8) -> Result<char, ScanError> {
        if first < 0x80 {
            return Ok(char::from(first));
        }
        let length = match first {
            0xC2..=0xDF => 2,
            0xE0..=0xEF => 3,
            0xF0..=0xF4 => 4,
            _ => {
                return Err(ScanError::Invalid(
                    "invalid UTF-8 in JSON string".to_owned(),
                ));
            }
        };
        let mut encoded = [0; 4];
        encoded[0] = first;
        for index in 1..length {
            encoded[index] = self
                .next()?
                .ok_or_else(|| ScanError::Invalid("truncated UTF-8 in JSON string".to_owned()))?;
        }
        let text = std::str::from_utf8(&encoded[..length])
            .map_err(|_| ScanError::Invalid("invalid UTF-8 in JSON string".to_owned()))?;
        text.chars()
            .next()
            .ok_or_else(|| ScanError::Invalid("empty UTF-8 character".to_owned()))
    }

    fn hex_unit(&mut self) -> Result<u16, ScanError> {
        let mut value = 0u16;
        for _ in 0..4 {
            let digit = match self.next()? {
                Some(byte @ b'0'..=b'9') => u16::from(byte - b'0'),
                Some(byte @ b'a'..=b'f') => u16::from(byte - b'a' + 10),
                Some(byte @ b'A'..=b'F') => u16::from(byte - b'A' + 10),
                _ => return Err(ScanError::Invalid("invalid Unicode escape".to_owned())),
            };
            value = (value << 4) | digit;
        }
        Ok(value)
    }

    fn escaped_character(&mut self) -> Result<char, ScanError> {
        let byte = self
            .next()?
            .ok_or_else(|| ScanError::Invalid("truncated escape sequence".to_owned()))?;
        let character = match byte {
            b'"' => '"',
            b'\\' => '\\',
            b'/' => '/',
            b'b' => '\u{0008}',
            b'f' => '\u{000c}',
            b'n' => '\n',
            b'r' => '\r',
            b't' => '\t',
            b'u' => {
                let high = self.hex_unit()?;
                let codepoint = match high {
                    0xD800..=0xDBFF => {
                        self.require(b'\\')?;
                        self.require(b'u')?;
                        let low = self.hex_unit()?;
                        if !(0xDC00..=0xDFFF).contains(&low) {
                            return Err(ScanError::Invalid(
                                "high surrogate is not followed by a low surrogate".to_owned(),
                            ));
                        }
                        (((u32::from(high) - 0xD800) << 10) | (u32::from(low) - 0xDC00)) + 0x1_0000
                    }
                    0xDC00..=0xDFFF => {
                        return Err(ScanError::Invalid("unpaired low surrogate".to_owned()));
                    }
                    _ => u32::from(high),
                };
                char::from_u32(codepoint)
                    .ok_or_else(|| ScanError::Invalid("invalid Unicode scalar value".to_owned()))?
            }
            _ => return Err(ScanError::Invalid("invalid JSON escape".to_owned())),
        };
        Ok(character)
    }

    fn string<F>(&mut self, mut visit: F) -> Result<(), ScanError>
    where
        F: FnMut(char) -> Result<(), ScanError>,
    {
        self.require(b'"')?;
        loop {
            match self
                .next()?
                .ok_or_else(|| ScanError::Invalid("unterminated JSON string".to_owned()))?
            {
                b'"' => return Ok(()),
                b'\\' => visit(self.escaped_character()?)?,
                byte @ 0x00..=0x1F => {
                    return Err(ScanError::Invalid(format!(
                        "unescaped control byte 0x{byte:02x} in JSON string"
                    )));
                }
                first => visit(self.raw_character(first)?)?,
            }
        }
    }

    fn value(&mut self, depth: usize, sink: &mut dyn TextFieldSink) -> Result<(), ScanError> {
        self.whitespace()?;
        match self.peek()? {
            Some(b'"') => self.string(|_| Ok(())),
            Some(b'{') if depth < MAX_JSON_DEPTH => self.object(depth + 1, false, "", sink),
            Some(b'[') if depth < MAX_JSON_DEPTH => self.array(depth + 1, sink),
            Some(b'{') | Some(b'[') => {
                Err(ScanError::Invalid("JSON nesting limit exceeded".to_owned()))
            }
            Some(b'-' | b'0'..=b'9') => self.number(),
            Some(_) => self.primitive(),
            None => Err(ScanError::Invalid("missing JSON value".to_owned())),
        }
    }

    fn primitive(&mut self) -> Result<(), ScanError> {
        while let Some(byte) = self.peek()? {
            if matches!(byte, b' ' | b'\t' | b'\r' | b'\n' | b',' | b']' | b'}') {
                break;
            }
            self.next()?;
        }
        Ok(())
    }

    /// Validate that a numeric value remains finite without retaining an
    /// arbitrarily long numeral. serde_json::Value uses f64 once integer
    /// magnitude overflows u64/i64 and rejects decimal/exponent values that
    /// overflow f64. The exact overflow midpoint has a finite decimal form.
    fn number(&mut self) -> Result<(), ScanError> {
        let mut in_fraction = false;
        let mut in_exponent = false;
        let mut fraction_digits = 0i128;
        let mut exponent = 0i128;
        let mut exponent_negative = false;
        let mut exponent_sign_seen = false;
        let mut exponent_digit_seen = false;
        let mut significant_digits = 0u64;
        let mut significant_prefix = Vec::with_capacity(FLOAT_OVERFLOW_THRESHOLD.len());
        let mut seen_nonzero = false;
        const EXPONENT_LIMIT: i128 = 1_000_000_000;

        while let Some(byte) = self.peek()? {
            if matches!(byte, b' ' | b'\t' | b'\r' | b'\n' | b',' | b']' | b'}') {
                break;
            }
            let byte = self.next()?.expect("peeked numeric byte");
            match byte {
                b'.' if !in_fraction && !in_exponent => in_fraction = true,
                b'e' | b'E' if !in_exponent => in_exponent = true,
                b'+' | b'-' if in_exponent && !exponent_sign_seen && !exponent_digit_seen => {
                    exponent_negative = byte == b'-';
                    exponent_sign_seen = true;
                }
                b'0'..=b'9' if in_exponent => {
                    exponent_digit_seen = true;
                    exponent = exponent
                        .saturating_mul(10)
                        .saturating_add(i128::from(byte - b'0'))
                        .min(EXPONENT_LIMIT);
                }
                b'0'..=b'9' => {
                    if in_fraction {
                        fraction_digits = fraction_digits.saturating_add(1);
                    }
                    let digit = byte - b'0';
                    if digit != 0 || seen_nonzero {
                        seen_nonzero = true;
                        significant_digits = significant_digits.saturating_add(1);
                        if significant_prefix.len() < FLOAT_OVERFLOW_THRESHOLD.len() {
                            significant_prefix.push(digit);
                        }
                    }
                }
                _ => {
                    // serde_json's prior full structural/value pass diagnoses
                    // invalid numeric syntax; this scanner only tracks range.
                }
            }
        }

        if !seen_nonzero {
            return Ok(());
        }
        if exponent_negative {
            exponent = -exponent;
        }
        let decimal_order = i128::from(significant_digits) + exponent - fraction_digits - 1;
        if decimal_order > 308 {
            return Err(ScanError::Invalid(
                "number is outside the finite f64 range".to_owned(),
            ));
        }
        if decimal_order == 308 {
            for (index, threshold_byte) in FLOAT_OVERFLOW_THRESHOLD.bytes().enumerate() {
                let actual = significant_prefix.get(index).copied().unwrap_or(0) + b'0';
                if actual < threshold_byte {
                    return Ok(());
                }
                if actual > threshold_byte {
                    return Err(ScanError::Invalid(
                        "number is outside the finite f64 range".to_owned(),
                    ));
                }
            }
            return Err(ScanError::Invalid(
                "number is outside the finite f64 range".to_owned(),
            ));
        }
        Ok(())
    }

    fn array(&mut self, depth: usize, sink: &mut dyn TextFieldSink) -> Result<(), ScanError> {
        self.require(b'[')?;
        self.whitespace()?;
        if self.peek()? == Some(b']') {
            self.next()?;
            return Ok(());
        }
        loop {
            self.value(depth, sink)?;
            self.whitespace()?;
            match self.next()? {
                Some(b',') => self.whitespace()?,
                Some(b']') => return Ok(()),
                _ => return Err(ScanError::Invalid("expected ',' or ']'".to_owned())),
            }
        }
    }

    fn object(
        &mut self,
        depth: usize,
        top_level: bool,
        text_key: &str,
        sink: &mut dyn TextFieldSink,
    ) -> Result<(), ScanError> {
        self.require(b'{')?;
        self.whitespace()?;
        if self.peek()? == Some(b'}') {
            self.next()?;
            return Ok(());
        }
        loop {
            let mut expected_chars = text_key.chars();
            let mut key_matches = true;
            self.string(|character| {
                if expected_chars.next() != Some(character) {
                    key_matches = false;
                }
                Ok(())
            })?;
            if expected_chars.next().is_some() {
                key_matches = false;
            }
            self.whitespace()?;
            self.require(b':')?;
            self.whitespace()?;
            let selected = top_level && key_matches;
            if selected && self.peek()? == Some(b'"') {
                sink.begin()?;
                self.string(|character| sink.push(character))?;
            } else {
                if selected {
                    // serde_json::Value::Map::insert replaces an earlier
                    // duplicate key, so a later non-string value invalidates
                    // any string value that appeared earlier in the object.
                    sink.clear()?;
                }
                self.value(depth, sink)?;
            }
            self.whitespace()?;
            match self.next()? {
                Some(b',') => self.whitespace()?,
                Some(b'}') => return Ok(()),
                _ => return Err(ScanError::Invalid("expected ',' or '}'".to_owned())),
            }
        }
    }
}

fn scan_json_record<R: BufRead>(
    reader: &mut R,
    length: u64,
    text_key: &str,
    sink: &mut dyn TextFieldSink,
) -> Result<bool, ScanError> {
    let mut scanner = Scanner {
        reader,
        remaining: length,
    };
    scanner.whitespace()?;
    if scanner.peek()? != Some(b'{') {
        return Err(ScanError::Invalid(
            "JSONL record must be an object".to_owned(),
        ));
    }
    scanner.object(1, true, text_key, sink)?;
    scanner.whitespace()?;
    if scanner.remaining != 0 {
        return Err(ScanError::Invalid(
            "trailing characters after JSON object".to_owned(),
        ));
    }
    Ok(sink.present())
}

#[cfg(test)]
mod tests {
    use super::{NestingTracker, RecordBounds, read_text_sample_line, read_text_spool_line};
    use crate::data::DataError;
    use std::io::{BufReader, Cursor, ErrorKind, Read};
    use std::path::Path;

    #[derive(Debug)]
    enum Expected {
        Whitespace,
        Text {
            excerpt: Vec<u8>,
            truncated: bool,
            all_whitespace: bool,
        },
        Error(&'static str),
    }

    #[test]
    fn nesting_guard_is_bounded_and_ignores_quoted_delimiters_across_chunks() {
        let mut tracker = NestingTracker::default();
        let parts: [&[u8]; 3] = [b"{\"text\":\"[\\", b"\"[[[}", b"\"}"];
        for part in parts {
            tracker.consume(part);
        }
        assert!(!tracker.too_deep);

        let mut deep = NestingTracker::default();
        for _ in 0..1_000_000 {
            deep.consume(b"[");
        }
        assert!(deep.too_deep);
        assert!(std::mem::size_of_val(&deep) <= 32);

        let mut record = b"{\"text\":\"x\",\"nested\":".to_vec();
        record.extend(std::iter::repeat_n(b'[', 100_000));
        record.push(b'0');
        record.extend(std::iter::repeat_n(b']', 100_000));
        record.extend_from_slice(b"}\n");
        let mut reader = BufReader::new(Cursor::new(record.clone()));
        assert!(matches!(
            read_text_sample_line(&mut reader, Path::new("deep.jsonl"), "text", 32, 1),
            Err(DataError::Record { .. })
        ));
        // Invalid UTF-8 within the record is still reported as an I/O error,
        // as it was by the original read_line path.
        let newline = record.iter().position(|&byte| byte == b'\n').unwrap();
        record.insert(newline, 0xff);
        let mut reader = BufReader::new(Cursor::new(record));
        assert!(matches!(
            read_text_sample_line(&mut reader, Path::new("deep.jsonl"), "text", 32, 1),
            Err(DataError::Io { .. })
        ));
    }

    fn value_reference(line: &str, key: &str, max_bytes: usize) -> Expected {
        let line = line.trim_end_matches(['\r', '\n']);
        if line.trim().is_empty() {
            return Expected::Whitespace;
        }
        let record: serde_json::Value = match serde_json::from_str(line) {
            Ok(record) => record,
            Err(_) => return Expected::Error("invalid"),
        };
        let Some(object) = record.as_object() else {
            return Expected::Error("object");
        };
        let Some(text) = object.get(key).and_then(serde_json::Value::as_str) else {
            return Expected::Error("field");
        };
        let mut end = max_bytes.min(text.len());
        while !text.is_char_boundary(end) {
            end -= 1;
        }
        Expected::Text {
            excerpt: text.as_bytes()[..end].to_vec(),
            truncated: end < text.len(),
            all_whitespace: text.trim().is_empty(),
        }
    }

    fn compare_with_value_reference(line: &str, key: &str, max_bytes: usize) {
        let expected = value_reference(line, key, max_bytes);
        let mut reader = BufReader::with_capacity(3, Cursor::new(line.as_bytes().to_vec()));
        let actual = read_text_sample_line(&mut reader, Path::new("diff.jsonl"), key, max_bytes, 1);
        match (expected, actual) {
            (Expected::Whitespace, Ok(Some(actual))) => {
                assert!(actual.raw_line_whitespace, "line={line:?}");
            }
            (
                Expected::Text {
                    excerpt,
                    truncated,
                    all_whitespace,
                },
                Ok(Some(actual)),
            ) => {
                assert!(!actual.raw_line_whitespace, "line={line:?}");
                assert_eq!(actual.excerpt, excerpt, "line={line:?}, limit={max_bytes}");
                assert_eq!(
                    actual.truncated, truncated,
                    "line={line:?}, limit={max_bytes}"
                );
                assert_eq!(actual.text_all_whitespace, all_whitespace, "line={line:?}");
            }
            (Expected::Error(expected), Err(DataError::Record { message, .. })) => {
                let actual = if message.starts_with("field ") {
                    "field"
                } else if message == "JSONL record must be an object" {
                    "object"
                } else {
                    "invalid"
                };
                assert_eq!(actual, expected, "line={line:?}");
            }
            (expected, actual) => {
                panic!("oracle mismatch for {line:?}: {expected:?} vs {actual:?}")
            }
        }
    }

    fn sample(
        source: &str,
        key: &str,
        max_bytes: usize,
    ) -> Result<super::JsonlTextSample, DataError> {
        let mut reader = BufReader::with_capacity(2, Cursor::new(source.as_bytes().to_vec()));
        read_text_sample_line(&mut reader, Path::new("fit.jsonl"), key, max_bytes, 1)?
            .ok_or_else(|| DataError::Config("test record missing".into()))
    }

    #[test]
    fn samples_jsonl_text_without_retaining_the_full_line() {
        let prefix = "abc你";
        let source = format!(
            "{{\"meta\":[true,null,{{\"x\":\"ignored\"}}],\"prompt\":\"{prefix}\\nend\"}}\n"
        );
        let sample = sample(&source, "prompt", 6).unwrap();
        assert_eq!(sample.excerpt, "abc你".as_bytes());
        assert!(sample.truncated);
        assert!(!sample.raw_line_whitespace);
        assert!(!sample.text_all_whitespace);
    }

    #[test]
    fn spool_uses_the_last_duplicate_value_and_is_cleaned_up() {
        let line =
            r#"{"text":"discard this long value","text":"last\nvalue \u4f60"}"#.to_owned() + "\n";
        let mut reader = BufReader::with_capacity(7, Cursor::new(line.into_bytes()));
        let sample = read_text_spool_line(&mut reader, Path::new("spool.jsonl"), "text", 1)
            .unwrap()
            .unwrap();
        assert_eq!(sample.decoded_len, "last\nvalue 你".len() as u64);
        assert!(!sample.text_all_whitespace);
        let mut decoded = Vec::new();
        sample
            .spool
            .file
            .as_ref()
            .unwrap()
            .read_to_end(&mut decoded)
            .unwrap();
        assert_eq!(decoded, "last\nvalue 你".as_bytes());
        #[cfg(unix)]
        assert!(sample.spool.path.is_none(), "Unix spool should be unlinked");
        #[cfg(not(unix))]
        let path = sample.spool.path.clone().expect("named spool path");
        drop(sample);
        #[cfg(not(unix))]
        assert!(!path.exists(), "spool file should be removed on drop");
    }

    #[test]
    fn later_non_string_duplicate_invalidates_previous_spooled_text_and_keeps_alignment() {
        let source = b"{\"text\":\"previous\",\"text\":null}\n{\"text\":\"next\"}\n";
        let mut reader = BufReader::with_capacity(5, Cursor::new(source.to_vec()));
        assert!(matches!(
            read_text_spool_line(&mut reader, Path::new("spool.jsonl"), "text", 1),
            Err(DataError::Record { .. })
        ));
        let next = read_text_spool_line(&mut reader, Path::new("spool.jsonl"), "text", 2)
            .unwrap()
            .unwrap();
        let mut decoded = Vec::new();
        next.spool
            .file
            .as_ref()
            .unwrap()
            .read_to_end(&mut decoded)
            .unwrap();
        assert_eq!(decoded, b"next");
    }

    #[test]
    fn escaped_keys_surrogates_and_duplicate_keys_match_value_semantics() {
        let selected = sample(
            r#"{"\u0074ext":"old","text":"wrong","\u0074ext":"A\uD83D\uDE00B"}"#,
            "text",
            6,
        )
        .unwrap();
        assert_eq!(selected.excerpt, "A😀B".as_bytes());
        assert!(!selected.truncated);

        let last_value_not_string =
            sample(r#"{"text":"usable","text":null}"#, "text", 16).unwrap_err();
        assert!(
            last_value_not_string
                .to_string()
                .contains("field \"text\" must be a string")
        );
    }

    #[test]
    fn invalid_json_unicode_and_utf8_fail_even_after_the_sample_prefix() {
        for source in [
            r#"{"text":"ok","text":"\uD800"}"#,
            r#"{"text":"ok","ignored":"\uDC00"}"#,
            r#"{"text":"ok","ignored":1e9999}"#,
            r#"{"text":"ok",}"#,
        ] {
            let expected = serde_json::from_str::<serde_json::Value>(source)
                .ok()
                .is_some_and(|value| {
                    value
                        .get("text")
                        .and_then(serde_json::Value::as_str)
                        .is_some()
                });
            assert_eq!(
                sample(source, "text", 1).is_ok(),
                expected,
                "streaming/oracle parse mismatch for {source}"
            );
        }

        let mut reader = BufReader::with_capacity(1, Cursor::new(b"{\"text\":\"ok\xff\"}\n"));
        match read_text_sample_line(&mut reader, Path::new("bad.jsonl"), "text", 1, 1).unwrap_err()
        {
            DataError::Io { source, .. } => assert_eq!(source.kind(), ErrorKind::InvalidData),
            other => panic!("expected invalid UTF-8 input error, got {other:?}"),
        }
    }

    #[test]
    fn whitespace_and_utf8_prefix_rules_match_trimmed_documents() {
        let mut reader = BufReader::with_capacity(1, Cursor::new("\u{2003}\r\n".as_bytes()));
        let raw = read_text_sample_line(&mut reader, Path::new("fit.jsonl"), "text", 2, 1)
            .unwrap()
            .unwrap();
        assert!(raw.raw_line_whitespace);

        let narrow = sample(r#"{"text":"😀x"}"#, "text", 3).unwrap();
        assert!(narrow.excerpt.is_empty());
        assert!(narrow.truncated);

        let whitespace = sample(r#"{"text":"\n\u2003\t"}"#, "text", 8).unwrap();
        assert!(whitespace.text_all_whitespace);
    }

    #[test]
    fn scanner_bounds_are_byte_offsets_for_crlf_and_unterminated_final_lines() {
        let mut reader = BufReader::new(Cursor::new(b"{\"text\":\"x\"}\r\n{\"text\":\"y\"}"));
        let first = super::read_record_bounds(&mut reader, Path::new("fit.jsonl"))
            .unwrap()
            .unwrap();
        let second = super::read_record_bounds(&mut reader, Path::new("fit.jsonl"))
            .unwrap()
            .unwrap();
        assert_eq!(
            first,
            RecordBounds {
                start: 0,
                end: 13,
                after_line: 14,
                all_whitespace: false,
                nesting_too_deep: false,
            }
        );
        assert_eq!(
            second,
            RecordBounds {
                start: 14,
                end: 26,
                after_line: 26,
                all_whitespace: false,
                nesting_too_deep: false,
            }
        );
    }

    #[test]
    fn nesting_limit_matches_serde_json_value() {
        for depth in [126, 127, 128, 129, 130] {
            let nested = format!("{}0{}", "[".repeat(depth), "]".repeat(depth));
            let source = format!("{{\"text\":\"ok\",\"ignored\":{nested}}}");
            let expected = serde_json::from_str::<serde_json::Value>(&source).is_ok();
            assert_eq!(
                sample(&source, "text", 2).is_ok(),
                expected,
                "streaming/oracle nesting mismatch at depth {depth}"
            );
        }
    }

    #[test]
    fn large_jsonl_text_keeps_only_the_requested_decoded_prefix() {
        let body = "ab".repeat(2 * 1024 * 1024);
        let source = format!("{{\"ignored\":[],\"text\":\"{body}\"}}\n");
        let sample = sample(&source, "text", 32).unwrap();
        assert_eq!(sample.excerpt, b"abababababababababababababababab");
        assert!(sample.truncated);
        assert!(!sample.text_all_whitespace);
    }

    #[test]
    fn numeric_overflow_boundary_matches_serde_json_value() {
        for number in [
            "1e308",
            "1.7976931348623157e308",
            "1.7976931348623158e308",
            "1.7976931348623159e308",
            "179769313486231580793728971405303415079934132710037826936173778980444968292764750946649017977587207096330286416692887910946555547851940402630657488671505820681908902000708383676273854845817711531764475730270069855571366959622842914819860834936475292719074168444365510704342711559699508093042880177904174497792",
            "0e999999",
            "1e-999999",
        ] {
            let source = format!("{{\"text\":\"ok\",\"ignored\":{number}}}");
            let expected = serde_json::from_str::<serde_json::Value>(&source).is_ok();
            assert_eq!(
                sample(&source, "text", 2).is_ok(),
                expected,
                "streaming/oracle numeric mismatch for {number}"
            );
        }
    }

    #[test]
    fn deterministic_randomized_extraction_matches_serde_json_value() {
        let alphabet = [
            'a', 'b', ' ', '\t', '\n', '\r', '"', '\\', '/', '你', '🙂', '\u{2003}', '\u{0001}',
            '\0', '\u{2028}',
        ];
        let mut state = 0xD1B5_4A32_D192_ED03u64;
        let mut next = || {
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            state
        };

        for case in 0..256 {
            let length = (next() % 96) as usize;
            let text: String = (0..length)
                .map(|_| alphabet[(next() as usize) % alphabet.len()])
                .collect();
            let encoded_text = serde_json::to_string(&text).unwrap();
            let encoded_meta = serde_json::to_string(&serde_json::json!({
                "ignored": ["nested", case, { "escape": "\\\"\\n" }],
                "flag": case % 2 == 0,
            }))
            .unwrap();
            let limit = (next() % 112) as usize;

            let source = if case % 4 == 0 {
                format!(
                    "{{\"text\":\"discarded\",\"nested\":{encoded_meta},\"\\u0074ext\":{encoded_text}}}\n"
                )
            } else if case % 4 == 1 {
                format!("{{\"\\u0074ext\":{encoded_text},\"text\":\"last value\"}}\n")
            } else {
                format!("{{\"meta\":{encoded_meta},\"text\":{encoded_text}}}\n")
            };
            compare_with_value_reference(&source, "text", limit);
        }

        let numeric_tokens = [
            "0",
            "-0",
            "1",
            "-9223372036854775809",
            "18446744073709551615",
            "18446744073709551616",
            "1.0",
            "1e308",
            "1e-9999",
            "0e999999",
            "1.7976931348623157e308",
            "1.7976931348623158e308",
            "1.7976931348623159e308",
            "1e9999",
            "-1e9999",
            "01",
            "+1",
            "1.",
            ".1",
            "1e",
            "--1",
        ];
        for (index, number) in numeric_tokens.iter().enumerate() {
            let source = format!("{{\"text\":\"ab你🙂cd\",\"ignored\":{number}}}");
            compare_with_value_reference(&source, "text", index % 9);
        }

        for depth in 0..=132 {
            let nested = format!("{}null{}", "[".repeat(depth), "]".repeat(depth));
            let source = format!("{{\"text\":\"nested\",\"ignored\":{nested}}}");
            compare_with_value_reference(&source, "text", 3);
        }

        for source in [
            "{\"text\":\"abc\",\"text\":false}\n",
            "{\"text\":false,\"\\u0074ext\":\"abc\"}\n",
            "{\"text\":\"abc\",\"nested\":{\"x\":\"\\uDC00\"}}\n",
            "{\"text\":\"\\uD83D\\uDE00x\"}\n",
            "{\"text\":\"a\\q\"}\n",
            "{\"text\":\"a\u{0001}b\"}\n",
            "[]\n",
            "\u{2003}\n",
        ] {
            for max_bytes in [0, 1, 2, 3, 4, 8] {
                compare_with_value_reference(source, "text", max_bytes);
            }
        }
    }
}
