//! Compact, checksummed Rust inference bundles containing weights and tokenizer.
//!
//! These bundles intentionally omit optimizer and data-stream state. They are
//! not training checkpoints; resume training from the original run checkpoint.

use std::collections::BTreeMap;
use std::fs::{self, File, OpenOptions};
use std::io::{self, BufWriter, Read, Seek, SeekFrom, Write};
use std::path::Path;
use std::sync::atomic::{AtomicU64, Ordering};

use crate::LmConfig;
use crate::data::TextTokenizer;
use crate::error::{Error, Result};
use crate::lm::GeneralCraLm;
use crate::tensor::{Tensor, numel};
use crate::weights::{Weights, lm_parameter_count};

const MAGIC: &[u8; 8] = b"CRAINF01";
const MULTILAYER_MAGIC: &[u8; 8] = b"CRAINF02";
const MULTIROUND_MAGIC: &[u8; 8] = b"CRAINF03";
const EVOLVED_MAGIC: &[u8; 8] = b"CRAINF04";
const MAX_TOKENIZER_BYTES: usize = 4 * 1024 * 1024;
const MAX_NAME_BYTES: usize = 512;
const MAX_RANK: usize = 8;
const FNV_OFFSET: u64 = 0xcbf2_9ce4_8422_2325;
const FNV_PRIME: u64 = 0x0000_0100_0000_01b3;

fn io_error(error: io::Error) -> Error {
    Error::Value(format!("inference bundle I/O error: {error}"))
}

struct HashWriter<W> {
    inner: W,
    hash: u64,
}

struct HashReader<R> {
    inner: R,
    hash: u64,
}

impl<R: Read> Read for HashReader<R> {
    fn read(&mut self, bytes: &mut [u8]) -> io::Result<usize> {
        let count = self.inner.read(bytes)?;
        for &byte in &bytes[..count] {
            self.hash = (self.hash ^ u64::from(byte)).wrapping_mul(FNV_PRIME);
        }
        Ok(count)
    }
}

impl<W: Write> Write for HashWriter<W> {
    fn write(&mut self, bytes: &[u8]) -> io::Result<usize> {
        let count = self.inner.write(bytes)?;
        for &byte in &bytes[..count] {
            self.hash = (self.hash ^ u64::from(byte)).wrapping_mul(FNV_PRIME);
        }
        Ok(count)
    }

    fn flush(&mut self) -> io::Result<()> {
        self.inner.flush()
    }
}

fn put_u32(out: &mut impl Write, value: u32) -> Result<()> {
    out.write_all(&value.to_le_bytes()).map_err(io_error)
}

fn put_u64(out: &mut impl Write, value: u64) -> Result<()> {
    out.write_all(&value.to_le_bytes()).map_err(io_error)
}

fn to_u64(value: usize) -> Result<u64> {
    u64::try_from(value).map_err(|_| Error::Overflow("bundle length exceeds u64".into()))
}

/// Export model parameters and tokenizer to a new, atomically published file.
/// An existing destination is never replaced. This file cannot resume training.
pub fn save_new(
    path: impl AsRef<Path>,
    model: &GeneralCraLm,
    tokenizer: &TextTokenizer,
) -> Result<()> {
    let path = path.as_ref();
    model.config().validate()?;
    model
        .weights()
        .validate_lm_with_layers(model.config(), model.layer_count())?;
    tokenizer
        .validate()
        .map_err(|error| Error::Value(error.to_string()))?;
    if tokenizer.vocab_size() != model.config().vocab_size {
        return Err(Error::Value(
            "model and tokenizer vocabularies do not match".into(),
        ));
    }
    let tokenizer_bytes = serde_json::to_vec(tokenizer)
        .map_err(|error| Error::Value(format!("cannot encode tokenizer: {error}")))?;
    if tokenizer_bytes.len() > MAX_TOKENIZER_BYTES {
        return Err(Error::Value(
            "inference tokenizer exceeds byte limit".into(),
        ));
    }
    let parameter_count = lm_parameter_count(model.config(), model.layer_count())?;
    if model.weights().len() != parameter_count {
        return Err(Error::Shape(format!(
            "inference bundle requires {parameter_count} parameters"
        )));
    }
    let parent = path
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or(Path::new("."));
    let name = path
        .file_name()
        .ok_or_else(|| Error::Value("bundle path must include a filename".into()))?;
    static NEXT_TEMP: AtomicU64 = AtomicU64::new(0);
    let (temporary, file) = loop {
        let mut temp_name = name.to_os_string();
        temp_name.push(format!(
            ".inference.{}.{}.tmp",
            std::process::id(),
            NEXT_TEMP.fetch_add(1, Ordering::Relaxed)
        ));
        let temp = parent.join(temp_name);
        match OpenOptions::new().write(true).create_new(true).open(&temp) {
            Ok(file) => break (temp, file),
            Err(error) if error.kind() == io::ErrorKind::AlreadyExists => continue,
            Err(error) => return Err(io_error(error)),
        }
    };
    let written = (|| -> Result<()> {
        let mut out = HashWriter {
            inner: BufWriter::with_capacity(64 * 1024, file),
            hash: FNV_OFFSET,
        };
        let evolved = model.evolution().active();
        let magic = if evolved {
            EVOLVED_MAGIC
        } else if model.round_count() > 1 {
            MULTIROUND_MAGIC
        } else if model.layer_count() == 1 {
            MAGIC
        } else {
            MULTILAYER_MAGIC
        };
        out.write_all(magic).map_err(io_error)?;
        let config = model.config();
        for value in [
            config.vocab_size,
            config.width,
            config.slots,
            config.pair_cap,
            config.max_tokens,
        ] {
            put_u64(&mut out, to_u64(value)?)?;
        }
        if evolved || model.layer_count() > 1 || model.round_count() > 1 {
            put_u64(&mut out, to_u64(model.layer_count())?)?;
        }
        if evolved || model.round_count() > 1 {
            put_u64(&mut out, to_u64(model.round_count())?)?;
        }
        put_u64(&mut out, to_u64(tokenizer_bytes.len())?)?;
        out.write_all(&tokenizer_bytes).map_err(io_error)?;
        put_u32(
            &mut out,
            u32::try_from(parameter_count)
                .map_err(|_| Error::Value("inference parameter count exceeds u32".into()))?,
        )?;
        for (name, tensor) in model.weights().iter() {
            if name.is_empty() || name.len() > MAX_NAME_BYTES || tensor.shape().len() > MAX_RANK {
                return Err(Error::Value("invalid inference parameter metadata".into()));
            }
            if !tensor.is_finite() {
                return Err(Error::NonFiniteParam(name.clone()));
            }
            put_u32(&mut out, name.len() as u32)?;
            out.write_all(name.as_bytes()).map_err(io_error)?;
            put_u32(&mut out, tensor.shape().len() as u32)?;
            for &dimension in tensor.shape() {
                put_u64(&mut out, to_u64(dimension)?)?;
            }
            put_u64(&mut out, to_u64(tensor.numel())?)?;
            for &value in tensor.data() {
                out.write_all(&value.to_bits().to_le_bytes())
                    .map_err(io_error)?;
            }
        }
        if evolved {
            let snapshot = model.snapshot()?;
            put_u64(&mut out, to_u64(snapshot.len())?)?;
            out.write_all(&snapshot).map_err(io_error)?;
        }
        let checksum = out.hash;
        out.inner
            .write_all(&checksum.to_le_bytes())
            .map_err(io_error)?;
        out.inner.flush().map_err(io_error)?;
        out.inner.get_ref().sync_all().map_err(io_error)?;
        Ok(())
    })();
    if let Err(error) = written {
        let _ = fs::remove_file(&temporary);
        return Err(error);
    }
    // hard_link creates the destination only if absent, so another process
    // cannot race an existence check and have its file replaced.
    let published = fs::hard_link(&temporary, path).map_err(io_error);
    let _ = fs::remove_file(&temporary);
    published
}

struct Reader<R> {
    input: R,
    remaining: u64,
}

impl<R: Read> Reader<R> {
    fn read_exact(&mut self, output: &mut [u8]) -> Result<()> {
        if to_u64(output.len())? > self.remaining {
            return Err(Error::Value("inference bundle is truncated".into()));
        }
        self.input.read_exact(output).map_err(io_error)?;
        self.remaining -= output.len() as u64;
        Ok(())
    }
    fn u32(&mut self) -> Result<u32> {
        let mut bytes = [0; 4];
        self.read_exact(&mut bytes)?;
        Ok(u32::from_le_bytes(bytes))
    }
    fn u64(&mut self) -> Result<u64> {
        let mut bytes = [0; 8];
        self.read_exact(&mut bytes)?;
        Ok(u64::from_le_bytes(bytes))
    }
    fn usize(&mut self) -> Result<usize> {
        usize::try_from(self.u64()?)
            .map_err(|_| Error::Overflow("bundle value exceeds usize".into()))
    }
    fn bytes(&mut self, len: usize) -> Result<Vec<u8>> {
        if to_u64(len)? > self.remaining {
            return Err(Error::Value("inference bundle is truncated".into()));
        }
        let mut bytes = Vec::new();
        bytes
            .try_reserve_exact(len)
            .map_err(|_| Error::Value("cannot allocate bundle data".into()))?;
        bytes.resize(len, 0);
        self.read_exact(&mut bytes)?;
        Ok(bytes)
    }
}

/// Load a compact inference bundle, verifying its complete checksum first.
pub fn load(path: impl AsRef<Path>) -> Result<(GeneralCraLm, TextTokenizer)> {
    let mut file = File::open(path.as_ref()).map_err(io_error)?;
    let len = file.metadata().map_err(io_error)?.len();
    if len < 8 + 5 * 8 + 8 + 4 + 8 {
        return Err(Error::Value("inference bundle is truncated".into()));
    }
    let payload_len = len - 8;
    let mut hash = FNV_OFFSET;
    let mut left = payload_len;
    let mut buffer = [0u8; 64 * 1024];
    while left > 0 {
        let count = usize::try_from(left.min(buffer.len() as u64)).expect("bounded chunk");
        file.read_exact(&mut buffer[..count]).map_err(io_error)?;
        for &byte in &buffer[..count] {
            hash = (hash ^ u64::from(byte)).wrapping_mul(FNV_PRIME);
        }
        left -= count as u64;
    }
    let mut checksum = [0; 8];
    file.read_exact(&mut checksum).map_err(io_error)?;
    let expected_checksum = u64::from_le_bytes(checksum);
    if hash != expected_checksum {
        return Err(Error::Value("inference bundle checksum mismatch".into()));
    }
    file.seek(SeekFrom::Start(0)).map_err(io_error)?;
    let mut input = Reader {
        input: io::BufReader::with_capacity(
            64 * 1024,
            HashReader {
                inner: file.take(payload_len),
                hash: FNV_OFFSET,
            },
        ),
        remaining: payload_len,
    };
    let mut magic = [0; 8];
    input.read_exact(&mut magic)?;
    if &magic != MAGIC
        && &magic != MULTILAYER_MAGIC
        && &magic != MULTIROUND_MAGIC
        && &magic != EVOLVED_MAGIC
    {
        return Err(Error::Value("inference bundle magic mismatch".into()));
    }
    let config = LmConfig::new(
        input.usize()?,
        input.usize()?,
        input.usize()?,
        input.usize()?,
        input.usize()?,
    )?;
    let layer_count =
        if &magic == MULTILAYER_MAGIC || &magic == MULTIROUND_MAGIC || &magic == EVOLVED_MAGIC {
            input.usize()?
        } else {
            1
        };
    let round_count = if &magic == MULTIROUND_MAGIC || &magic == EVOLVED_MAGIC {
        input.usize()?
    } else {
        1
    };
    let parameter_count = lm_parameter_count(&config, layer_count)?;
    // Shape construction in model validation includes 3*width and products.
    config
        .width
        .checked_mul(3)
        .and_then(|_| config.width.checked_mul(config.width))
        .and_then(|_| config.vocab_size.checked_mul(config.width))
        .and_then(|_| config.max_tokens.checked_mul(config.width))
        .and_then(|_| config.slots.checked_mul(config.width))
        .ok_or_else(|| Error::Overflow("inference model dimensions overflow".into()))?;
    let tokenizer_len = input.usize()?;
    if tokenizer_len > MAX_TOKENIZER_BYTES {
        return Err(Error::Value(
            "inference tokenizer exceeds byte limit".into(),
        ));
    }
    let tokenizer: TextTokenizer = serde_json::from_slice(&input.bytes(tokenizer_len)?)
        .map_err(|error| Error::Value(format!("invalid inference tokenizer: {error}")))?;
    tokenizer
        .validate()
        .map_err(|error| Error::Value(error.to_string()))?;
    if tokenizer.vocab_size() != config.vocab_size {
        return Err(Error::Value(
            "model and tokenizer vocabularies do not match".into(),
        ));
    }
    if input.u32()? as usize != parameter_count {
        return Err(Error::Value(format!(
            "inference bundle requires {parameter_count} parameters"
        )));
    }
    let mut tensors = BTreeMap::new();
    for _ in 0..parameter_count {
        let name_len = input.u32()? as usize;
        if name_len == 0 || name_len > MAX_NAME_BYTES {
            return Err(Error::Value(
                "invalid inference parameter name length".into(),
            ));
        }
        let name = String::from_utf8(input.bytes(name_len)?)
            .map_err(|_| Error::Value("inference parameter name is not UTF-8".into()))?;
        let rank = input.u32()? as usize;
        if rank > MAX_RANK {
            return Err(Error::Value(
                "inference parameter rank exceeds limit".into(),
            ));
        }
        let mut shape = Vec::with_capacity(rank);
        for _ in 0..rank {
            shape.push(input.usize()?);
        }
        let count = input.usize()?;
        if numel(&shape)? != count || to_u64(count)? > input.remaining / 8 {
            return Err(Error::Shape(format!(
                "invalid inference tensor length for {name}"
            )));
        }
        let mut values = Vec::new();
        values
            .try_reserve_exact(count)
            .map_err(|_| Error::Value("cannot allocate inference tensor".into()))?;
        for _ in 0..count {
            let value = f64::from_bits(input.u64()?);
            if !value.is_finite() {
                return Err(Error::NonFiniteParam(name));
            }
            values.push(value);
        }
        let tensor = Tensor::from_vec(shape, values)?;
        if tensors.insert(name, tensor).is_some() {
            return Err(Error::Shape("duplicate inference parameter".into()));
        }
    }
    let snapshot = if &magic == EVOLVED_MAGIC {
        let bytes = input.usize()?;
        if bytes > crate::core::evolution::LIMIT {
            return Err(Error::Value("oversized native snapshot".into()));
        }
        Some(input.bytes(bytes)?)
    } else {
        None
    };
    if input.remaining != 0 {
        return Err(Error::Value("inference bundle has trailing data".into()));
    }
    if input.input.get_ref().hash != expected_checksum {
        return Err(Error::Value(
            "inference bundle changed during loading".into(),
        ));
    }
    let mut file = input.input.into_inner().inner.into_inner();
    if file.metadata().map_err(io_error)?.len() != len {
        return Err(Error::Value(
            "inference bundle changed during loading".into(),
        ));
    }
    file.seek(SeekFrom::Start(payload_len)).map_err(io_error)?;
    let mut final_checksum = [0u8; 8];
    file.read_exact(&mut final_checksum).map_err(io_error)?;
    if u64::from_le_bytes(final_checksum) != expected_checksum {
        return Err(Error::Value(
            "inference bundle changed during loading".into(),
        ));
    }
    let mut model = GeneralCraLm::new_with_layers_and_rounds(
        config,
        Weights::from_tensors(tensors),
        layer_count,
        round_count,
    )?;
    if let Some(bytes) = snapshot {
        model.restore(&bytes)?;
    }
    Ok((model, tokenizer))
}

/// Accept a compact bundle or an existing training checkpoint for inference.
pub fn load_any(path: impl AsRef<Path>) -> Result<(GeneralCraLm, TextTokenizer)> {
    let mut file = File::open(path.as_ref()).map_err(io_error)?;
    let mut magic = [0; 8];
    file.read_exact(&mut magic).map_err(io_error)?;
    if &magic == MAGIC
        || &magic == MULTILAYER_MAGIC
        || &magic == MULTIROUND_MAGIC
        || &magic == EVOLVED_MAGIC
    {
        load(path)
    } else {
        crate::run_checkpoint::load_inference_model_with_tokenizer(path)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::weights::init_lm;
    use std::sync::atomic::{AtomicU64, Ordering};

    #[test]
    fn recurrent_round_count_survives_inference_bundle_round_trip() {
        static NEXT_PATH: AtomicU64 = AtomicU64::new(0);
        let path = std::env::temp_dir().join(format!(
            "cra-inference-rounds-{}-{}.bin",
            std::process::id(),
            NEXT_PATH.fetch_add(1, Ordering::Relaxed)
        ));
        let config = LmConfig::new(256, 2, 1, 1, 4).unwrap();
        let model = GeneralCraLm::new_with_rounds(config, init_lm(&config, 31), 2).unwrap();
        let tokenizer = TextTokenizer::default();
        save_new(&path, &model, &tokenizer).unwrap();
        let bytes = fs::read(&path).unwrap();
        assert_eq!(&bytes[..8], MULTIROUND_MAGIC);
        let (restored, restored_tokenizer) = load(&path).unwrap();
        assert_eq!(restored.round_count(), 2);
        assert_eq!(restored.layer_count(), 1);
        assert_eq!(restored.weights(), model.weights());
        assert_eq!(restored_tokenizer, tokenizer);
        fs::remove_file(path).unwrap();
    }
}
