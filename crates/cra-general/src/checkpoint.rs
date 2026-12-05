//! Self-contained binary checkpoints for [`Trainer`].
//!
//! A checkpoint stores the LM configuration, the training configuration, the
//! optimizer step, the 31 model tensors, and both AdamW moments. It is a
//! single `std`-only file: an eight-byte magic, a little-endian payload, and a
//! trailing FNV-1a-64 checksum. There are no external dependencies.
//!
//! The format is intentionally strict: unknown versions, truncated files,
//! trailing bytes, non-finite values, shape mismatches, missing moments, and a
//! checksum mismatch all fail closed with [`Error::Value`] or
//! [`Error::Shape`]. Loading rebuilds the model and optimizer through their
//! normal constructors, so a checkpoint cannot bypass key/shape validation.

use std::collections::BTreeMap;
use std::fs;
use std::path::Path;

use crate::error::{Error, Result};
use crate::lm::GeneralCraLm;
use crate::optim::Moments;
use crate::tensor::Tensor;
use crate::train::{TrainConfig, Trainer};
use crate::weights::Weights;

const MAGIC: &[u8; 8] = b"CRAGEN01";
const VERSION: u32 = 1;
const MAX_FILE_BYTES: usize = 256 * 1024 * 1024;
const MAX_PARAMETERS: u32 = 1024;
const MAX_RANK: u32 = 8;
const MAX_NAME_BYTES: u32 = 512;
const MAX_ELEMENTS: usize = 64 * 1024 * 1024;

/// Write a checkpoint for `trainer` to `path`.
pub(crate) fn save(trainer: &Trainer, path: &Path) -> Result<()> {
    let mut out = Vec::new();
    out.extend_from_slice(MAGIC);
    put_u32(&mut out, VERSION);

    let model = trainer.model();
    let config = model.config();
    put_u64(&mut out, config.vocab_size as u64);
    put_u64(&mut out, config.width as u64);
    put_u64(&mut out, config.slots as u64);
    put_u64(&mut out, config.pair_cap as u64);
    put_u64(&mut out, config.max_tokens as u64);

    let training = trainer.config();
    put_f64(&mut out, training.lr);
    put_f64(&mut out, training.beta1);
    put_f64(&mut out, training.beta2);
    put_f64(&mut out, training.epsilon);
    put_f64(&mut out, training.weight_decay);
    put_f64(&mut out, training.max_grad_norm);

    let optimizer = trainer.optimizer();
    put_u64(&mut out, optimizer.step_count());
    let weights = model.weights();
    put_u32(&mut out, weights.len() as u32);
    for (name, tensor) in weights.iter() {
        put_name(&mut out, name)?;
        put_shape(&mut out, tensor.shape())?;
        put_f64s(&mut out, tensor.data())?;
        let moments = optimizer
            .moments()
            .get(name)
            .ok_or_else(|| Error::Shape(format!("optimizer is missing moments for {name}")))?;
        put_f64s(&mut out, &moments.m)?;
        put_f64s(&mut out, &moments.v)?;
    }

    let checksum = fnv1a64(&out);
    put_u64(&mut out, checksum);
    if out.len() > MAX_FILE_BYTES {
        return Err(Error::Value(format!(
            "checkpoint is {} bytes, exceeding the {MAX_FILE_BYTES}-byte limit",
            out.len()
        )));
    }
    fs::write(path, out).map_err(|error| {
        Error::Value(format!(
            "cannot write checkpoint {}: {error}",
            path.display()
        ))
    })
}

/// Read and validate a checkpoint, rebuilding the model and optimizer.
pub(crate) fn load(path: &Path) -> Result<Trainer> {
    let bytes = fs::read(path).map_err(|error| {
        Error::Value(format!(
            "cannot read checkpoint {}: {error}",
            path.display()
        ))
    })?;
    if bytes.len() > MAX_FILE_BYTES {
        return Err(Error::Value(format!(
            "checkpoint is {} bytes, exceeding the {MAX_FILE_BYTES}-byte limit",
            bytes.len()
        )));
    }
    if bytes.len() < MAGIC.len() + 4 + 8 {
        return Err(Error::Value("checkpoint is truncated".to_owned()));
    }
    let (payload, checksum_bytes) = bytes.split_at(bytes.len() - 8);
    let expected = read_u64(checksum_bytes, 0)?;
    if fnv1a64(payload) != expected {
        return Err(Error::Value("checkpoint checksum mismatch".to_owned()));
    }

    let mut reader = Reader::new(payload);
    if reader.take(MAGIC.len())? != MAGIC.as_slice() {
        return Err(Error::Value("checkpoint magic mismatch".to_owned()));
    }
    if reader.u32()? != VERSION {
        return Err(Error::Value("unsupported checkpoint version".to_owned()));
    }

    let config = crate::config::LmConfig::new(
        usize_from(reader.u64()?, "vocab_size")?,
        usize_from(reader.u64()?, "width")?,
        usize_from(reader.u64()?, "slots")?,
        usize_from(reader.u64()?, "pair_cap")?,
        usize_from(reader.u64()?, "max_tokens")?,
    )?;
    let training = TrainConfig {
        lr: reader.f64()?,
        beta1: reader.f64()?,
        beta2: reader.f64()?,
        epsilon: reader.f64()?,
        weight_decay: reader.f64()?,
        max_grad_norm: reader.f64()?,
    };
    let step = reader.u64()?;
    let count = reader.u32()?;
    if count == 0 || count > MAX_PARAMETERS {
        return Err(Error::Value(format!(
            "checkpoint has invalid parameter count {count}"
        )));
    }

    let mut tensors = BTreeMap::new();
    let mut moments = BTreeMap::new();
    for _ in 0..count {
        let name = reader.name()?;
        let rank = reader.u32()?;
        if rank > MAX_RANK {
            return Err(Error::Value(format!(
                "checkpoint parameter {name} has invalid rank {rank}"
            )));
        }
        let mut shape = Vec::with_capacity(rank as usize);
        for _ in 0..rank {
            shape.push(usize_from(reader.u64()?, "shape dimension")?);
        }
        let values = reader.f64s()?;
        let m = reader.f64s()?;
        let v = reader.f64s()?;
        if m.len() != values.len() || v.len() != values.len() {
            return Err(Error::Value(format!(
                "checkpoint parameter {name} has mismatched value/moment lengths"
            )));
        }
        if !m.iter().all(|x| x.is_finite()) || !v.iter().all(|x| x.is_finite() && *x >= 0.0) {
            return Err(Error::Value(format!(
                "checkpoint parameter {name} has non-finite or negative moments"
            )));
        }
        tensors.insert(name.clone(), Tensor::from_vec(shape, values)?);
        moments.insert(name, Moments { m, v });
    }
    if reader.remaining() != 0 {
        return Err(Error::Value("checkpoint has trailing bytes".to_owned()));
    }

    let model = GeneralCraLm::new(config, Weights::from_tensors(tensors))?;
    let mut trainer = Trainer::new(model, training)?;
    trainer.optimizer_mut().restore_state(moments, step)?;
    Ok(trainer)
}

fn put_u32(out: &mut Vec<u8>, value: u32) {
    out.extend_from_slice(&value.to_le_bytes());
}

fn put_u64(out: &mut Vec<u8>, value: u64) {
    out.extend_from_slice(&value.to_le_bytes());
}

fn put_f64(out: &mut Vec<u8>, value: f64) {
    out.extend_from_slice(&value.to_le_bytes());
}

fn put_name(out: &mut Vec<u8>, name: &str) -> Result<()> {
    let bytes = name.as_bytes();
    if bytes.len() > MAX_NAME_BYTES as usize {
        return Err(Error::Value(format!(
            "parameter name is {} bytes, exceeding the {MAX_NAME_BYTES}-byte limit",
            bytes.len()
        )));
    }
    put_u32(out, bytes.len() as u32);
    out.extend_from_slice(bytes);
    Ok(())
}

fn put_shape(out: &mut Vec<u8>, shape: &[usize]) -> Result<()> {
    if shape.len() > MAX_RANK as usize {
        return Err(Error::Value(format!(
            "parameter rank {} exceeds the {MAX_RANK}-dimension limit",
            shape.len()
        )));
    }
    put_u32(out, shape.len() as u32);
    for dimension in shape {
        put_u64(out, *dimension as u64);
    }
    Ok(())
}

fn put_f64s(out: &mut Vec<u8>, values: &[f64]) -> Result<()> {
    if values.len() > MAX_ELEMENTS {
        return Err(Error::Value(format!(
            "tensor has {} elements, exceeding the {MAX_ELEMENTS}-element limit",
            values.len()
        )));
    }
    put_u64(out, values.len() as u64);
    for value in values {
        put_f64(out, *value);
    }
    Ok(())
}

fn fnv1a64(bytes: &[u8]) -> u64 {
    let mut hash = 0xcbf2_9ce4_8422_2325_u64;
    for byte in bytes {
        hash ^= u64::from(*byte);
        hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
    }
    hash
}

fn read_u64(bytes: &[u8], offset: usize) -> Result<u64> {
    let end = offset
        .checked_add(8)
        .ok_or_else(|| Error::Value("checkpoint offset overflow".to_owned()))?;
    let slice = bytes
        .get(offset..end)
        .ok_or_else(|| Error::Value("checkpoint is truncated".to_owned()))?;
    let mut raw = [0u8; 8];
    raw.copy_from_slice(slice);
    Ok(u64::from_le_bytes(raw))
}

fn usize_from(value: u64, field: &str) -> Result<usize> {
    usize::try_from(value)
        .map_err(|_| Error::Value(format!("checkpoint {field} does not fit usize")))
}

struct Reader<'a> {
    bytes: &'a [u8],
    position: usize,
}

impl<'a> Reader<'a> {
    fn new(bytes: &'a [u8]) -> Self {
        Self { bytes, position: 0 }
    }

    fn remaining(&self) -> usize {
        self.bytes.len().saturating_sub(self.position)
    }

    fn take(&mut self, count: usize) -> Result<&'a [u8]> {
        let end = self
            .position
            .checked_add(count)
            .ok_or_else(|| Error::Value("checkpoint offset overflow".to_owned()))?;
        let slice = self
            .bytes
            .get(self.position..end)
            .ok_or_else(|| Error::Value("checkpoint is truncated".to_owned()))?;
        self.position = end;
        Ok(slice)
    }

    fn u32(&mut self) -> Result<u32> {
        let raw = self.take(4)?;
        let mut bytes = [0u8; 4];
        bytes.copy_from_slice(raw);
        Ok(u32::from_le_bytes(bytes))
    }

    fn u64(&mut self) -> Result<u64> {
        let raw = self.take(8)?;
        let mut bytes = [0u8; 8];
        bytes.copy_from_slice(raw);
        Ok(u64::from_le_bytes(bytes))
    }

    fn f64(&mut self) -> Result<f64> {
        let raw = self.take(8)?;
        let mut bytes = [0u8; 8];
        bytes.copy_from_slice(raw);
        Ok(f64::from_le_bytes(bytes))
    }

    fn name(&mut self) -> Result<String> {
        let length = self.u32()?;
        if length == 0 || length > MAX_NAME_BYTES {
            return Err(Error::Value(format!(
                "checkpoint has invalid parameter name length {length}"
            )));
        }
        let bytes = self.take(length as usize)?;
        String::from_utf8(bytes.to_vec())
            .map_err(|_| Error::Value("checkpoint parameter name is not UTF-8".to_owned()))
    }

    fn f64s(&mut self) -> Result<Vec<f64>> {
        let count = usize_from(self.u64()?, "tensor element count")?;
        if count > MAX_ELEMENTS {
            return Err(Error::Value(format!(
                "checkpoint tensor has {count} elements, exceeding the {MAX_ELEMENTS}-element limit"
            )));
        }
        if count > self.remaining() / 8 {
            return Err(Error::Value("checkpoint is truncated".to_owned()));
        }
        let mut values = Vec::with_capacity(count);
        for _ in 0..count {
            values.push(self.f64()?);
        }
        Ok(values)
    }
}
