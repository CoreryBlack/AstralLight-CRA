//! Self-contained binary checkpoints for [`Trainer`].
//!
//! A checkpoint stores the LM configuration, the training configuration, the
//! optimizer step, the model tensors, and both AdamW moments. It is a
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
use std::fs::OpenOptions;
use std::io::{self, Read, Seek, SeekFrom, Write};
use std::marker::PhantomData;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use crate::error::{Error, Result};
use crate::lm::GeneralCraLm;
use crate::optim::Moments;
use crate::tensor::{Tensor, numel};
use crate::train::{CheckpointMoments, TrainConfig, Trainer};
use crate::weights::{MAX_LM_PARAMETER_COUNT, Weights, lm_parameter_count, lm_shapes_with_layers};

const MAGIC: &[u8; 8] = b"CRAGEN01";
const VERSION: u32 = 2;
const LEGACY_VERSION: u32 = 1;
const MULTILAYER_VERSION: u32 = 3;
const MULTIROUND_VERSION: u32 = 4;
const BACKEND_HOST_F64: u32 = 0;
const BACKEND_CUDA_F32: u32 = 1;
const MAX_PARAMETERS: u32 = MAX_LM_PARAMETER_COUNT as u32;
const MAX_RANK: u32 = 8;
const MAX_NAME_BYTES: u32 = 512;
// Bound staging to about 3 MiB (f32 input + f64 output) while avoiding a
// context synchronization for every tiny fraction of a large model tensor.
const MOMENT_CHUNK_ELEMENTS: usize = 256 * 1024;

/// Write a checkpoint for `trainer` to `path`.
pub(crate) fn save(trainer: &Trainer, path: &Path) -> Result<()> {
    write_atomically(path, |file| {
        write_to(trainer, file)?;
        Ok(())
    })
}

fn write_atomically(path: &Path, write: impl FnOnce(&mut fs::File) -> Result<()>) -> Result<()> {
    static NEXT_TEMP: AtomicU64 = AtomicU64::new(0);

    let (temporary, mut file) = loop {
        let temporary = temporary_path(path, NEXT_TEMP.fetch_add(1, Ordering::Relaxed))?;
        match OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&temporary)
        {
            Ok(file) => break (temporary, file),
            Err(error) if error.kind() == io::ErrorKind::AlreadyExists => continue,
            Err(error) => return Err(io_error(&temporary, error)),
        }
    };

    let result = write(&mut file)
        .and_then(|()| file.sync_all().map_err(|error| io_error(&temporary, error)));
    if let Err(error) = result {
        drop(file);
        let _ = fs::remove_file(&temporary);
        return Err(error);
    }
    drop(file);

    if let Err(error) = fs::rename(&temporary, path) {
        let _ = fs::remove_file(&temporary);
        return Err(io_error(path, error));
    }
    Ok(())
}

fn temporary_path(path: &Path, sequence: u64) -> Result<PathBuf> {
    let parent = path
        .parent()
        .filter(|parent| !parent.as_os_str().is_empty())
        .unwrap_or(Path::new("."));
    let file_name = path
        .file_name()
        .ok_or_else(|| Error::Value("checkpoint path must include a file name".to_owned()))?;
    let mut name = file_name.to_os_string();
    name.push(format!(
        ".checkpoint.{}.{}.tmp",
        std::process::id(),
        sequence
    ));
    Ok(parent.join(name))
}

/// Write a trainer checkpoint directly to a writer, without staging model
/// tensors in a second in-memory buffer. Returns the exact encoded byte count.
pub(crate) fn write_to<W: Write>(trainer: &Trainer, writer: &mut W) -> Result<u64> {
    // CPU checkpoints borrow their host moments. CUDA checkpoints stream the
    // authoritative device moments in bounded chunks rather than materializing
    // two model-sized arrays and maps on the host.
    let checkpoint_moments = trainer.checkpoint_moments()?;
    let mut out = FnvWriter::new(writer);
    put_bytes(&mut out, MAGIC)?;
    let model = trainer.model();
    let version = if model.round_count() > 1 {
        MULTIROUND_VERSION
    } else if model.layer_count() == 1 {
        VERSION
    } else {
        MULTILAYER_VERSION
    };
    put_u32(&mut out, version)?;
    put_u32(
        &mut out,
        if trainer.checkpoint_backend_cuda() {
            BACKEND_CUDA_F32
        } else {
            BACKEND_HOST_F64
        },
    )?;

    let config = model.config();
    put_usize(&mut out, config.vocab_size, "vocab_size")?;
    put_usize(&mut out, config.width, "width")?;
    put_usize(&mut out, config.slots, "slots")?;
    put_usize(&mut out, config.pair_cap, "pair_cap")?;
    put_usize(&mut out, config.max_tokens, "max_tokens")?;
    if version == MULTILAYER_VERSION || version == MULTIROUND_VERSION {
        put_usize(&mut out, model.layer_count(), "layer_count")?;
    }
    if version == MULTIROUND_VERSION {
        put_usize(&mut out, model.round_count(), "round_count")?;
    }

    let training = trainer.config();
    put_f64(&mut out, training.lr)?;
    put_f64(&mut out, training.beta1)?;
    put_f64(&mut out, training.beta2)?;
    put_f64(&mut out, training.epsilon)?;
    put_f64(&mut out, training.weight_decay)?;
    put_f64(&mut out, training.max_grad_norm)?;

    let optimizer = trainer.optimizer();
    put_u64(&mut out, optimizer.step_count())?;
    let weights = model.weights();
    let parameter_count = u32::try_from(weights.len())
        .map_err(|_| Error::Value("parameter count exceeds u32".to_owned()))?;
    if parameter_count == 0 || parameter_count > MAX_PARAMETERS {
        return Err(Error::Value(format!(
            "checkpoint has invalid parameter count {parameter_count}"
        )));
    }
    put_u32(&mut out, parameter_count)?;
    for (name, tensor) in weights.iter() {
        put_name(&mut out, name)?;
        put_shape(&mut out, tensor.shape())?;
        put_f64s(&mut out, tensor.data())?;
        put_checkpoint_moment_f64s(
            &mut out,
            &checkpoint_moments,
            name,
            false,
            tensor.data().len(),
        )?;
        put_checkpoint_moment_f64s(
            &mut out,
            &checkpoint_moments,
            name,
            true,
            tensor.data().len(),
        )?;
    }

    let (writer, checksum, payload_bytes) = out.into_parts();
    writer
        .write_all(&checksum.to_le_bytes())
        .map_err(io_error_unknown)?;
    payload_bytes
        .checked_add(8)
        .ok_or_else(|| Error::Overflow("checkpoint byte count overflows u64".to_owned()))
}

/// Return the exact byte length emitted by [`write_to`].
pub(crate) fn encoded_len(trainer: &Trainer) -> Result<u64> {
    trainer.ensure_checkpointable()?;
    let mut length = 8u64 + 4 + 4 + 5 * 8 + 6 * 8 + 8 + 4 + 8;
    // v4 always writes both architecture counts. Earlier formats add only
    // layer_count for untied multi-layer models; rounds=1 keeps their exact
    // historical length.
    let architecture_bytes = if trainer.model().round_count() > 1 {
        16
    } else if trainer.model().layer_count() > 1 {
        8
    } else {
        0
    };
    length = length
        .checked_add(architecture_bytes)
        .ok_or_else(|| Error::Overflow("checkpoint length overflows u64".to_owned()))?;
    let weights = trainer.model().weights();
    if weights.is_empty() || weights.len() > MAX_PARAMETERS as usize {
        return Err(Error::Value(
            "invalid checkpoint parameter count".to_owned(),
        ));
    }
    for (name, tensor) in weights.iter() {
        // Both moment vectors are registered with exactly one value per model
        // parameter. Use the model extent here: CUDA's host moments are only a
        // stale cache between checkpoint writes, and this function needs only
        // lengths. `write_to` validates and serializes the authoritative map.
        let moment_len = tensor.data().len();
        if name.len() > MAX_NAME_BYTES as usize || tensor.shape().len() > MAX_RANK as usize {
            return Err(Error::Value(
                "checkpoint parameter metadata exceeds limit".into(),
            ));
        }
        let vector_bytes = |count: usize| -> Result<u64> {
            let count = u64::try_from(count)
                .map_err(|_| Error::Overflow("tensor length exceeds u64".to_owned()))?;
            count
                .checked_mul(8)
                .and_then(|size| size.checked_add(8))
                .ok_or_else(|| Error::Overflow("checkpoint tensor byte count overflows u64".into()))
        };
        let item = 4u64
            .checked_add(name.len() as u64)
            .and_then(|n| n.checked_add(4 + tensor.shape().len() as u64 * 8))
            .and_then(|n| n.checked_add(vector_bytes(tensor.data().len()).ok()?))
            .and_then(|n| n.checked_add(vector_bytes(moment_len).ok()?))
            .and_then(|n| n.checked_add(vector_bytes(moment_len).ok()?))
            .ok_or_else(|| {
                Error::Overflow("checkpoint parameter byte count overflows u64".into())
            })?;
        length = length
            .checked_add(item)
            .ok_or_else(|| Error::Overflow("checkpoint byte count overflows u64".to_owned()))?;
    }
    Ok(length)
}

/// Read and validate a checkpoint, rebuilding the model and optimizer.
pub(crate) fn load(path: &Path) -> Result<Trainer> {
    let mut file = fs::File::open(path).map_err(|error| io_error(path, error))?;
    let length = file
        .metadata()
        .map_err(|error| io_error(path, error))?
        .len();
    decode_reader(&mut file, length)
}

#[cfg(all(feature = "cuda", unix))]
pub(crate) fn load_cuda(
    path: &Path,
    cuda: &crate::gpu::CudaBackend,
    ptx: &crate::gpu::TrustedGeneralAdamwPtx,
) -> Result<Trainer> {
    let mut file = fs::File::open(path).map_err(|error| io_error(path, error))?;
    let length = file
        .metadata()
        .map_err(|error| io_error(path, error))?
        .len();
    decode_reader_cuda(&mut file, length, cuda, ptx)
}

/// Decode a checkpoint from a bounded position in a seekable reader.
pub(crate) fn decode_reader<R: Read + Seek>(
    reader: &mut R,
    checkpoint_len: u64,
) -> Result<Trainer> {
    decode_reader_internal(reader, checkpoint_len, RestoreBackend::Host(PhantomData))
}

#[cfg(all(feature = "cuda", unix))]
pub(crate) fn decode_reader_cuda<R: Read + Seek>(
    reader: &mut R,
    checkpoint_len: u64,
    cuda: &crate::gpu::CudaBackend,
    ptx: &crate::gpu::TrustedGeneralAdamwPtx,
) -> Result<Trainer> {
    decode_reader_internal(reader, checkpoint_len, RestoreBackend::Cuda { cuda, ptx })
}

enum RestoreBackend<'a> {
    Host(PhantomData<&'a ()>),
    #[cfg(all(feature = "cuda", unix))]
    Cuda {
        cuda: &'a crate::gpu::CudaBackend,
        ptx: &'a crate::gpu::TrustedGeneralAdamwPtx,
    },
}

fn decode_reader_internal<R: Read + Seek>(
    reader: &mut R,
    checkpoint_len: u64,
    restore_backend: RestoreBackend<'_>,
) -> Result<Trainer> {
    let decoded = decode_checkpoint(reader, checkpoint_len, DecodeMode::Restore)?;
    let request_cuda = match &restore_backend {
        RestoreBackend::Host(_) => false,
        #[cfg(all(feature = "cuda", unix))]
        RestoreBackend::Cuda { .. } => true,
    };
    validate_restore_mode(decoded.backend, request_cuda)?;
    let trainer = Trainer::new_restored(
        decoded.model,
        decoded.training,
        decoded
            .moments
            .expect("restore decoder retains validated optimizer moments"),
        decoded.step,
    )?;
    match (decoded.backend, restore_backend) {
        (BACKEND_HOST_F64, RestoreBackend::Host(_)) => Ok(trainer),
        #[cfg(all(feature = "cuda", unix))]
        (BACKEND_HOST_F64, RestoreBackend::Cuda { .. }) => {
            unreachable!("restore mode was validated")
        }
        (BACKEND_CUDA_F32, RestoreBackend::Host(_)) => Err(Error::Value(
            "CUDA FP32 optimizer checkpoint requires explicit CUDA/PTX restore".to_owned(),
        )),
        #[cfg(all(feature = "cuda", unix))]
        (BACKEND_CUDA_F32, RestoreBackend::Cuda { cuda, ptx }) => {
            let mut trainer = trainer;
            trainer.enable_cuda_adamw(cuda, ptx)?;
            Ok(trainer)
        }
        _ => Err(Error::Value(
            "checkpoint optimizer backend and restore mode do not match".to_owned(),
        )),
    }
}

fn validate_restore_mode(backend: u32, request_cuda: bool) -> Result<()> {
    match (backend, request_cuda) {
        (BACKEND_HOST_F64, false) | (BACKEND_CUDA_F32, true) => Ok(()),
        (BACKEND_HOST_F64, true) => Err(Error::Value(
            "host FP64 optimizer checkpoint cannot be resumed as CUDA FP32; explicit migration is required".to_owned(),
        )),
        (BACKEND_CUDA_F32, false) => Err(Error::Value(
            "CUDA FP32 optimizer checkpoint requires explicit CUDA/PTX restore".to_owned(),
        )),
        _ => Err(Error::Value("unsupported optimizer backend".to_owned())),
    }
}

pub(crate) fn decode_model_reader<R: Read + Seek>(
    reader: &mut R,
    checkpoint_len: u64,
) -> Result<GeneralCraLm> {
    Ok(decode_checkpoint(reader, checkpoint_len, DecodeMode::Inference)?.model)
}

pub(crate) fn load_model(path: &Path) -> Result<GeneralCraLm> {
    let mut file = fs::File::open(path).map_err(|error| io_error(path, error))?;
    let length = file
        .metadata()
        .map_err(|error| io_error(path, error))?
        .len();
    decode_model_reader(&mut file, length)
}

struct DecodedCheckpoint {
    model: GeneralCraLm,
    training: TrainConfig,
    step: u64,
    moments: Option<BTreeMap<String, Moments>>,
    backend: u32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum DecodeMode {
    Restore,
    Inference,
}

fn decode_checkpoint<R: Read + Seek>(
    reader: &mut R,
    checkpoint_len: u64,
    mode: DecodeMode,
) -> Result<DecodedCheckpoint> {
    if checkpoint_len < MAGIC.len() as u64 + 4 + 8 {
        return Err(Error::Value("checkpoint is truncated".to_owned()));
    }
    let start = reader.stream_position().map_err(io_error_unknown)?;
    let payload_len = checkpoint_len - 8;
    let mut remaining = payload_len;
    let mut hash = 0xcbf2_9ce4_8422_2325_u64;
    let mut chunk = [0u8; 64 * 1024];
    while remaining > 0 {
        let count = usize::try_from(remaining.min(chunk.len() as u64)).unwrap();
        reader
            .read_exact(&mut chunk[..count])
            .map_err(|_| Error::Value("checkpoint is truncated".to_owned()))?;
        hash = fnv1a64_continue(hash, &chunk[..count]);
        remaining -= count as u64;
    }
    let mut checksum_bytes = [0u8; 8];
    reader
        .read_exact(&mut checksum_bytes)
        .map_err(|_| Error::Value("checkpoint is truncated".to_owned()))?;
    let expected_checksum = u64::from_le_bytes(checksum_bytes);
    if hash != expected_checksum {
        return Err(Error::Value("checkpoint checksum mismatch".to_owned()));
    }
    reader
        .seek(SeekFrom::Start(start))
        .map_err(io_error_unknown)?;

    let mut reader = Reader::new(reader, payload_len);
    if reader.bytes(MAGIC.len())? != MAGIC {
        return Err(Error::Value("checkpoint magic mismatch".to_owned()));
    }
    let version = reader.u32()?;
    if version != VERSION
        && version != LEGACY_VERSION
        && version != MULTILAYER_VERSION
        && version != MULTIROUND_VERSION
    {
        return Err(Error::Value("unsupported checkpoint version".to_owned()));
    }
    let backend = if version == LEGACY_VERSION {
        BACKEND_HOST_F64
    } else {
        reader.u32()?
    };
    if backend != BACKEND_HOST_F64 && backend != BACKEND_CUDA_F32 {
        return Err(Error::Value("unsupported optimizer backend".to_owned()));
    }

    let config = crate::config::LmConfig::new(
        usize_from(reader.u64()?, "vocab_size")?,
        usize_from(reader.u64()?, "width")?,
        usize_from(reader.u64()?, "slots")?,
        usize_from(reader.u64()?, "pair_cap")?,
        usize_from(reader.u64()?, "max_tokens")?,
    )?;
    let layer_count = if version == MULTILAYER_VERSION || version == MULTIROUND_VERSION {
        usize_from(reader.u64()?, "layer_count")?
    } else {
        1
    };
    let round_count = if version == MULTIROUND_VERSION {
        usize_from(reader.u64()?, "round_count")?
    } else {
        1
    };
    let expected_parameter_count = lm_parameter_count(&config, layer_count)?;
    let expected_shapes: BTreeMap<String, Vec<usize>> =
        lm_shapes_with_layers(&config, layer_count)?
            .into_iter()
            .collect();
    if expected_shapes.len() != expected_parameter_count {
        return Err(Error::Shape(
            "checkpoint model parameter shape table is inconsistent".to_owned(),
        ));
    }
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
    if count == 0 || count > MAX_PARAMETERS || count as usize != expected_parameter_count {
        return Err(Error::Value(format!(
            "checkpoint has invalid parameter count {count}"
        )));
    }

    let mut tensors = BTreeMap::new();
    let mut moments = (mode == DecodeMode::Restore).then(BTreeMap::new);
    for _ in 0..count {
        let name = reader.name()?;
        let expected_shape = expected_shapes
            .get(&name)
            .ok_or_else(|| Error::Shape(format!("checkpoint has unexpected parameter {name}")))?;
        if tensors.contains_key(&name) {
            return Err(Error::Shape(format!(
                "checkpoint has duplicate parameter {name}"
            )));
        }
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
        if shape != *expected_shape {
            return Err(Error::Shape(format!(
                "checkpoint parameter {name} has shape {shape:?}, expected {expected_shape:?}"
            )));
        }
        let value_count = numel(expected_shape)?;
        let value_length_error = format!("checkpoint parameter {name} has mismatched value length");
        let values = reader
            .f64s_checked(Some((value_count, &value_length_error)), true, |value| {
                if !value.is_finite() {
                    return Err(Error::NonFiniteParam(name.clone()));
                }
                if backend == BACKEND_CUDA_F32 && !exact_f32_widening(&value) {
                    return Err(Error::Value(format!(
                        "CUDA FP32 checkpoint state for {name} is not an exact widened FP32 value"
                    )));
                }
                Ok(())
            })?
            .expect("model parameter values are retained");
        let retain_moments = mode == DecodeMode::Restore;
        let validate_moment = |value: f64, second: bool| -> Result<()> {
            if !value.is_finite() || second && value < 0.0 {
                return Err(Error::Value(format!(
                    "checkpoint parameter {name} has non-finite or negative moments"
                )));
            }
            if backend == BACKEND_CUDA_F32 && !exact_f32_widening(&value) {
                return Err(Error::Value(format!(
                    "CUDA FP32 checkpoint state for {name} is not an exact widened FP32 value"
                )));
            }
            Ok(())
        };
        let moment_length_error =
            format!("checkpoint parameter {name} has mismatched value/moment lengths");
        let m = reader.f64s_checked(
            Some((values.len(), &moment_length_error)),
            retain_moments,
            |value| validate_moment(value, false),
        )?;
        let v = reader.f64s_checked(
            Some((values.len(), &moment_length_error)),
            retain_moments,
            |value| validate_moment(value, true),
        )?;
        tensors.insert(name.clone(), Tensor::from_vec(shape, values)?);
        if let (Some(m), Some(v)) = (m, v) {
            moments
                .as_mut()
                .expect("restore mode retains validated optimizer moments")
                .insert(name, Moments { m, v });
        }
    }
    if reader.remaining() != 0 {
        return Err(Error::Value("checkpoint has trailing bytes".to_owned()));
    }
    if reader.hash != expected_checksum {
        return Err(Error::Value("checkpoint changed during loading".to_owned()));
    }
    let mut second_checksum_bytes = [0u8; 8];
    reader
        .input
        .read_exact(&mut second_checksum_bytes)
        .map_err(|_| Error::Value("checkpoint changed during loading".to_owned()))?;
    if u64::from_le_bytes(second_checksum_bytes) != expected_checksum {
        return Err(Error::Value("checkpoint changed during loading".to_owned()));
    }

    let model = GeneralCraLm::new_with_layers_and_rounds(
        config,
        Weights::from_tensors(tensors),
        layer_count,
        round_count,
    )?;
    // Validate the serialized training configuration without allocating a
    // second optimizer when this reader is used for inference-only loading.
    crate::train::validate_train_config(training)?;
    let end = start
        .checked_add(checkpoint_len)
        .ok_or_else(|| Error::Overflow("checkpoint end offset overflows u64".to_owned()))?;
    reader
        .input
        .seek(SeekFrom::Start(end))
        .map_err(io_error_unknown)?;
    Ok(DecodedCheckpoint {
        model,
        training,
        step,
        moments,
        backend,
    })
}

fn exact_f32_widening(value: &f64) -> bool {
    if !value.is_finite() {
        return false;
    }
    let narrowed = *value as f32;
    narrowed.is_finite() && f64::from(narrowed).to_bits() == value.to_bits()
}

fn put_bytes<W: Write>(out: &mut W, bytes: &[u8]) -> Result<()> {
    out.write_all(bytes).map_err(io_error_unknown)
}

fn put_u32<W: Write>(out: &mut W, value: u32) -> Result<()> {
    put_bytes(out, &value.to_le_bytes())
}

fn put_u64<W: Write>(out: &mut W, value: u64) -> Result<()> {
    put_bytes(out, &value.to_le_bytes())
}

fn put_usize<W: Write>(out: &mut W, value: usize, field: &str) -> Result<()> {
    let value = u64::try_from(value)
        .map_err(|_| Error::Overflow(format!("checkpoint {field} exceeds u64")))?;
    put_u64(out, value)
}

fn put_f64<W: Write>(out: &mut W, value: f64) -> Result<()> {
    put_bytes(out, &value.to_le_bytes())
}

fn put_name<W: Write>(out: &mut W, name: &str) -> Result<()> {
    let bytes = name.as_bytes();
    if bytes.len() > MAX_NAME_BYTES as usize {
        return Err(Error::Value(format!(
            "parameter name is {} bytes, exceeding the {MAX_NAME_BYTES}-byte limit",
            bytes.len()
        )));
    }
    let length = u32::try_from(bytes.len())
        .map_err(|_| Error::Overflow("parameter name length exceeds u32".to_owned()))?;
    put_u32(out, length)?;
    put_bytes(out, bytes)
}

fn put_shape<W: Write>(out: &mut W, shape: &[usize]) -> Result<()> {
    if shape.len() > MAX_RANK as usize {
        return Err(Error::Value(format!(
            "parameter rank {} exceeds the {MAX_RANK}-dimension limit",
            shape.len()
        )));
    }
    let rank = u32::try_from(shape.len())
        .map_err(|_| Error::Overflow("parameter rank exceeds u32".to_owned()))?;
    put_u32(out, rank)?;
    for dimension in shape {
        put_usize(out, *dimension, "shape dimension")?;
    }
    Ok(())
}

fn put_f64s<W: Write>(out: &mut W, values: &[f64]) -> Result<()> {
    put_usize(out, values.len(), "tensor length")?;
    put_f64_values(out, values)
}

fn put_checkpoint_moment_f64s<W: Write>(
    out: &mut W,
    moments: &CheckpointMoments<'_>,
    name: &str,
    second: bool,
    expected_len: usize,
) -> Result<()> {
    let count = moments.component_len(name, second)?;
    if count != expected_len {
        return Err(Error::Shape(format!(
            "optimizer moment for {name} has {count} values, expected {expected_len}"
        )));
    }
    put_usize(out, count, "tensor length")?;
    moments.for_each_component_chunk(name, second, MOMENT_CHUNK_ELEMENTS, |chunk| {
        put_f64_values(out, chunk)
    })
}

fn put_f64_values<W: Write>(out: &mut W, values: &[f64]) -> Result<()> {
    let mut bytes = [0u8; 8192];
    for chunk in values.chunks(bytes.len() / 8) {
        for (index, value) in chunk.iter().enumerate() {
            bytes[index * 8..index * 8 + 8].copy_from_slice(&value.to_le_bytes());
        }
        put_bytes(out, &bytes[..chunk.len() * 8])?;
    }
    Ok(())
}

fn fnv1a64_continue(mut hash: u64, bytes: &[u8]) -> u64 {
    for byte in bytes {
        hash ^= u64::from(*byte);
        hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
    }
    hash
}

fn usize_from(value: u64, field: &str) -> Result<usize> {
    usize::try_from(value)
        .map_err(|_| Error::Value(format!("checkpoint {field} does not fit usize")))
}

struct Reader<'a, R> {
    input: &'a mut R,
    remaining: u64,
    hash: u64,
}

impl<'a, R: Read> Reader<'a, R> {
    fn new(input: &'a mut R, remaining: u64) -> Self {
        Self {
            input,
            remaining,
            hash: 0xcbf2_9ce4_8422_2325_u64,
        }
    }

    fn remaining(&self) -> u64 {
        self.remaining
    }

    fn bytes(&mut self, count: usize) -> Result<Vec<u8>> {
        let mut bytes = vec![0u8; count];
        self.read_into(&mut bytes)?;
        Ok(bytes)
    }

    fn read_into(&mut self, bytes: &mut [u8]) -> Result<()> {
        if bytes.len() as u64 > self.remaining {
            return Err(Error::Value("checkpoint is truncated".to_owned()));
        }
        self.input
            .read_exact(bytes)
            .map_err(|_| Error::Value("checkpoint is truncated".to_owned()))?;
        self.hash = fnv1a64_continue(self.hash, bytes);
        self.remaining -= bytes.len() as u64;
        Ok(())
    }

    fn u32(&mut self) -> Result<u32> {
        let raw = self.bytes(4)?;
        let mut bytes = [0u8; 4];
        bytes.copy_from_slice(&raw);
        Ok(u32::from_le_bytes(bytes))
    }

    fn u64(&mut self) -> Result<u64> {
        let raw = self.bytes(8)?;
        let mut bytes = [0u8; 8];
        bytes.copy_from_slice(&raw);
        Ok(u64::from_le_bytes(bytes))
    }

    fn f64(&mut self) -> Result<f64> {
        let raw = self.bytes(8)?;
        let mut bytes = [0u8; 8];
        bytes.copy_from_slice(&raw);
        Ok(f64::from_le_bytes(bytes))
    }

    fn name(&mut self) -> Result<String> {
        let length = self.u32()?;
        if length == 0 || length > MAX_NAME_BYTES {
            return Err(Error::Value(format!(
                "checkpoint has invalid parameter name length {length}"
            )));
        }
        let bytes = self.bytes(length as usize)?;
        String::from_utf8(bytes)
            .map_err(|_| Error::Value("checkpoint parameter name is not UTF-8".to_owned()))
    }

    /// Read an f64 tensor in fixed-size chunks, validating each element and
    /// retaining a vector only when the caller needs it for optimizer restore.
    fn f64s_checked(
        &mut self,
        expected_count: Option<(usize, &str)>,
        retain: bool,
        mut validate: impl FnMut(f64) -> Result<()>,
    ) -> Result<Option<Vec<f64>>> {
        let count = usize_from(self.u64()?, "tensor element count")?;
        if let Some((expected, message)) = expected_count {
            if expected != count {
                return Err(Error::Value(message.to_owned()));
            }
        }
        let count_u64 = u64::try_from(count)
            .map_err(|_| Error::Overflow("checkpoint tensor length exceeds u64".into()))?;
        if count_u64 > self.remaining() / 8 {
            return Err(Error::Value("checkpoint is truncated".to_owned()));
        }
        let mut values = if retain {
            let mut values = Vec::new();
            values.try_reserve_exact(count).map_err(|_| {
                Error::Value(format!(
                    "cannot allocate checkpoint tensor buffer for {count} values"
                ))
            })?;
            Some(values)
        } else {
            None
        };
        let mut raw = [0u8; 8192];
        let mut remaining = count;
        while remaining > 0 {
            let elements = remaining.min(raw.len() / 8);
            let byte_count = elements * 8;
            self.read_into(&mut raw[..byte_count])?;
            for item in raw[..byte_count].chunks_exact(8) {
                let value = f64::from_le_bytes(item.try_into().expect("8-byte f64"));
                validate(value)?;
                if let Some(values) = &mut values {
                    values.push(value);
                }
            }
            remaining -= elements;
        }
        Ok(values)
    }
}

struct FnvWriter<'a, W> {
    inner: &'a mut W,
    hash: u64,
    bytes: u64,
}

impl<'a, W> FnvWriter<'a, W> {
    fn new(inner: &'a mut W) -> Self {
        Self {
            inner,
            hash: 0xcbf2_9ce4_8422_2325_u64,
            bytes: 0,
        }
    }

    fn into_parts(self) -> (&'a mut W, u64, u64) {
        (self.inner, self.hash, self.bytes)
    }
}

impl<W: Write> Write for FnvWriter<'_, W> {
    fn write(&mut self, buffer: &[u8]) -> io::Result<usize> {
        let written = self.inner.write(buffer)?;
        self.hash = fnv1a64_continue(self.hash, &buffer[..written]);
        self.bytes = self
            .bytes
            .checked_add(written as u64)
            .ok_or_else(|| io::Error::other("checkpoint output size exceeds u64"))?;
        Ok(written)
    }

    fn flush(&mut self) -> io::Result<()> {
        self.inner.flush()
    }
}

fn io_error(path: &Path, error: io::Error) -> Error {
    Error::Value(format!(
        "checkpoint I/O error at {}: {error}",
        path.display()
    ))
}

fn io_error_unknown(error: io::Error) -> Error {
    Error::Value(format!("checkpoint I/O error: {error}"))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs::OpenOptions;
    use std::sync::atomic::{AtomicU64, Ordering};

    use crate::config::LmConfig;
    use crate::lm::GeneralCraLm;
    use crate::lm::TokenBatch;
    use crate::train::TrainConfig;
    use crate::weights::init_lm;

    #[derive(Default)]
    struct DigestWriter {
        hash: u64,
        bytes: u64,
        max_write: usize,
    }

    impl Write for DigestWriter {
        fn write(&mut self, buffer: &[u8]) -> io::Result<usize> {
            if self.bytes == 0 {
                self.hash = 0xcbf2_9ce4_8422_2325_u64;
            }
            self.hash = fnv1a64_continue(self.hash, buffer);
            self.bytes += buffer.len() as u64;
            self.max_write = self.max_write.max(buffer.len());
            Ok(buffer.len())
        }

        fn flush(&mut self) -> io::Result<()> {
            Ok(())
        }
    }

    fn trainer() -> Trainer {
        let config = LmConfig::new(256, 2, 1, 2, 4).unwrap();
        let model = GeneralCraLm::new(config, init_lm(&config, 4)).unwrap();
        Trainer::new(
            model,
            TrainConfig {
                lr: 0.001,
                beta1: 0.9,
                beta2: 0.95,
                epsilon: 1e-8,
                weight_decay: 0.01,
                max_grad_norm: 1.0,
            },
        )
        .unwrap()
    }

    fn recurrent_trainer(rounds: usize) -> Trainer {
        let config = LmConfig::new(256, 2, 1, 2, 4).unwrap();
        let model = GeneralCraLm::new_with_rounds(config, init_lm(&config, 4), rounds).unwrap();
        Trainer::new(
            model,
            TrainConfig {
                lr: 0.001,
                beta1: 0.9,
                beta2: 0.95,
                epsilon: 1e-8,
                weight_decay: 0.01,
                max_grad_norm: 1.0,
            },
        )
        .unwrap()
    }

    fn checkpoint_bytes(trainer: &Trainer) -> Vec<u8> {
        let mut bytes = Vec::new();
        write_to(trainer, &mut bytes).unwrap();
        bytes
    }

    #[test]
    fn round_count_checkpoint_is_versioned_and_legacy_single_round_stays_v2() {
        let legacy = checkpoint_bytes(&trainer());
        let explicit_single = checkpoint_bytes(&recurrent_trainer(1));
        assert_eq!(legacy, explicit_single);
        assert_eq!(
            u32::from_le_bytes(legacy[8..12].try_into().unwrap()),
            VERSION
        );

        let source = recurrent_trainer(2);
        let bytes = checkpoint_bytes(&source);
        assert_eq!(
            u32::from_le_bytes(bytes[8..12].try_into().unwrap()),
            MULTIROUND_VERSION
        );
        let layer_offset = 8 + 4 + 4 + 5 * 8;
        assert_eq!(
            u64::from_le_bytes(bytes[layer_offset..layer_offset + 8].try_into().unwrap()),
            1
        );
        assert_eq!(
            u64::from_le_bytes(
                bytes[layer_offset + 8..layer_offset + 16]
                    .try_into()
                    .unwrap()
            ),
            2
        );

        let mut cursor = io::Cursor::new(&bytes);
        let restored = decode_reader(&mut cursor, bytes.len() as u64).unwrap();
        assert_eq!(restored.model().round_count(), 2);
        assert_eq!(restored.model().layer_count(), 1);
        assert_eq!(restored.model().weights(), source.model().weights());
        assert_eq!(restored.step_count(), source.step_count());
    }

    #[test]
    fn recurrent_round_checkpoint_resumes_the_next_update_identically() {
        let mut source = recurrent_trainer(2);
        let batch = TokenBatch::from_i64(vec![1, 3], vec![0, 1, 2], None).unwrap();
        source.train_step_low_memory(&batch, 0.001).unwrap();
        let bytes = checkpoint_bytes(&source);
        let mut cursor = io::Cursor::new(&bytes);
        let mut restored = decode_reader(&mut cursor, bytes.len() as u64).unwrap();
        let expected = source.train_step_low_memory(&batch, 0.001).unwrap();
        let actual = restored.train_step_low_memory(&batch, 0.001).unwrap();
        assert_eq!(actual, expected);
        assert_eq!(restored.model().round_count(), 2);
        assert_eq!(restored.model().weights(), source.model().weights());
        assert_eq!(restored.step_count(), source.step_count());
    }

    fn set_backend_and_rechecksum(bytes: &mut [u8], backend: u32) {
        bytes[12..16].copy_from_slice(&backend.to_le_bytes());
        let checksum_offset = bytes.len() - 8;
        let checksum = fnv1a64_continue(0xcbf2_9ce4_8422_2325, &bytes[..checksum_offset]);
        bytes[checksum_offset..].copy_from_slice(&checksum.to_le_bytes());
    }

    fn widen_optimizer_state_as_f32(bytes: &mut [u8]) {
        let mut offset = 8 + 4 + 4 + 5 * 8 + 6 * 8 + 8;
        let count = u32::from_le_bytes(bytes[offset..offset + 4].try_into().unwrap()) as usize;
        offset += 4;
        for _ in 0..count {
            let name_len =
                u32::from_le_bytes(bytes[offset..offset + 4].try_into().unwrap()) as usize;
            offset += 4 + name_len;
            let rank = u32::from_le_bytes(bytes[offset..offset + 4].try_into().unwrap()) as usize;
            offset += 4 + rank * 8;
            for _ in 0..3 {
                let len =
                    u64::from_le_bytes(bytes[offset..offset + 8].try_into().unwrap()) as usize;
                offset += 8;
                for _ in 0..len {
                    let value = f64::from_le_bytes(bytes[offset..offset + 8].try_into().unwrap());
                    let widened = f64::from(value as f32);
                    bytes[offset..offset + 8].copy_from_slice(&widened.to_le_bytes());
                    offset += 8;
                }
            }
        }
        assert_eq!(offset, bytes.len() - 8);
    }

    fn first_parameter_value_offset(bytes: &[u8]) -> usize {
        let mut offset = 8 + 4 + 4 + 5 * 8 + 6 * 8 + 8;
        let count = u32::from_le_bytes(bytes[offset..offset + 4].try_into().unwrap());
        assert!(count > 0);
        offset += 4;
        let name_len = u32::from_le_bytes(bytes[offset..offset + 4].try_into().unwrap()) as usize;
        offset += 4 + name_len;
        let rank = u32::from_le_bytes(bytes[offset..offset + 4].try_into().unwrap()) as usize;
        offset += 4 + rank * 8;
        let len = u64::from_le_bytes(bytes[offset..offset + 8].try_into().unwrap());
        assert!(len > 0);
        offset += 8;
        offset
    }

    fn first_parameter_value_count_offset(bytes: &[u8]) -> usize {
        let mut offset = 8 + 4 + 4 + 5 * 8 + 6 * 8 + 8;
        let count = u32::from_le_bytes(bytes[offset..offset + 4].try_into().unwrap());
        assert!(count > 0);
        offset += 4;
        let name_len = u32::from_le_bytes(bytes[offset..offset + 4].try_into().unwrap()) as usize;
        offset += 4 + name_len;
        let rank = u32::from_le_bytes(bytes[offset..offset + 4].try_into().unwrap()) as usize;
        offset += 4 + rank * 8;
        offset
    }

    fn first_parameter_first_dimension_offset(bytes: &[u8]) -> usize {
        let mut offset = 8 + 4 + 4 + 5 * 8 + 6 * 8 + 8;
        let count = u32::from_le_bytes(bytes[offset..offset + 4].try_into().unwrap());
        assert!(count > 0);
        offset += 4;
        let name_len = u32::from_le_bytes(bytes[offset..offset + 4].try_into().unwrap()) as usize;
        offset += 4 + name_len;
        let rank = u32::from_le_bytes(bytes[offset..offset + 4].try_into().unwrap()) as usize;
        assert!(rank > 0);
        offset + 4
    }

    fn rechecksum(bytes: &mut [u8]) {
        let checksum_offset = bytes.len() - 8;
        let checksum = fnv1a64_continue(0xcbf2_9ce4_8422_2325, &bytes[..checksum_offset]);
        bytes[checksum_offset..].copy_from_slice(&checksum.to_le_bytes());
    }

    fn first_parameter_moment_offsets(bytes: &[u8]) -> (usize, usize, usize, usize) {
        let mut offset = 8 + 4 + 4 + 5 * 8 + 6 * 8 + 8;
        let count = u32::from_le_bytes(bytes[offset..offset + 4].try_into().unwrap());
        assert!(count > 0);
        offset += 4;
        let name_len = u32::from_le_bytes(bytes[offset..offset + 4].try_into().unwrap()) as usize;
        offset += 4 + name_len;
        let rank = u32::from_le_bytes(bytes[offset..offset + 4].try_into().unwrap()) as usize;
        offset += 4 + rank * 8;

        let values_len_offset = offset;
        let values_len = u64::from_le_bytes(bytes[offset..offset + 8].try_into().unwrap()) as usize;
        offset += 8 + values_len * 8;
        let moment1_len_offset = offset;
        let moment1_len =
            u64::from_le_bytes(bytes[offset..offset + 8].try_into().unwrap()) as usize;
        assert_eq!(moment1_len, values_len);
        let moment1_offset = offset + 8;
        offset = moment1_offset + moment1_len * 8;
        let moment2_len_offset = offset;
        let moment2_len =
            u64::from_le_bytes(bytes[offset..offset + 8].try_into().unwrap()) as usize;
        assert_eq!(moment2_len, values_len);
        let moment2_offset = offset + 8;
        assert!(values_len_offset < moment1_len_offset);
        (
            moment1_offset,
            moment2_offset,
            moment1_len_offset,
            moment2_len_offset,
        )
    }

    fn temp_path(label: &str) -> std::path::PathBuf {
        static NEXT: AtomicU64 = AtomicU64::new(0);
        std::env::temp_dir().join(format!(
            "cra-checkpoint-{label}-{}-{}.bin",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ))
    }

    #[test]
    fn optimizer_restore_mode_never_silently_switches_backend() {
        assert!(validate_restore_mode(BACKEND_HOST_F64, false).is_ok());
        assert!(validate_restore_mode(BACKEND_CUDA_F32, true).is_ok());
        assert!(validate_restore_mode(BACKEND_HOST_F64, true).is_err());
        assert!(validate_restore_mode(BACKEND_CUDA_F32, false).is_err());
        assert!(validate_restore_mode(u32::MAX, false).is_err());
        assert!(validate_restore_mode(u32::MAX, true).is_err());
    }

    #[test]
    fn streaming_checkpoint_matches_file_encoding_and_respects_bound() {
        let trainer = trainer();
        let path = temp_path("streaming");

        let mut streamed = DigestWriter::default();
        let streamed_len = write_to(&trainer, &mut streamed).unwrap();
        assert_eq!(streamed_len, streamed.bytes);
        assert!(streamed.max_write <= 8192);

        save(&trainer, &path).unwrap();
        let mut persisted = DigestWriter::default();
        let mut file = fs::File::open(&path).unwrap();
        let persisted_len = io::copy(&mut file, &mut persisted).unwrap();
        assert_eq!(streamed_len, persisted_len);
        assert_eq!(streamed.hash, persisted.hash);

        let _ = fs::remove_file(path);
    }

    #[test]
    fn streaming_decode_stops_at_the_bounded_checkpoint_end() {
        let trainer = trainer();
        let path = temp_path("bounded-read");
        save(&trainer, &path).unwrap();
        let checkpoint_len = fs::metadata(&path).unwrap().len();
        let mut append = OpenOptions::new().append(true).open(&path).unwrap();
        append.write_all(b"AFTER").unwrap();
        drop(append);

        let mut file = fs::File::open(&path).unwrap();
        let decoded = decode_reader(&mut file, checkpoint_len).unwrap();
        assert_eq!(file.stream_position().unwrap(), checkpoint_len);
        let mut trailing = [0u8; 5];
        file.read_exact(&mut trailing).unwrap();
        assert_eq!(&trailing, b"AFTER");
        assert_eq!(
            decoded.optimizer().step_count(),
            trainer.optimizer().step_count()
        );

        let _ = fs::remove_file(path);
    }

    #[test]
    fn model_tensor_name_shape_and_count_are_checked_before_value_allocation() {
        let trainer = trainer();

        let mut wrong_count = checkpoint_bytes(&trainer);
        let count_offset = first_parameter_value_count_offset(&wrong_count);
        wrong_count[count_offset..count_offset + 8].copy_from_slice(&u64::MAX.to_le_bytes());
        rechecksum(&mut wrong_count);
        let error = decode_reader(&mut io::Cursor::new(&wrong_count), wrong_count.len() as u64)
            .err()
            .expect("wrong tensor count is rejected");
        assert!(error.to_string().contains("mismatched value length"));

        let mut wrong_shape = checkpoint_bytes(&trainer);
        let dimension_offset = first_parameter_first_dimension_offset(&wrong_shape);
        wrong_shape[dimension_offset..dimension_offset + 8]
            .copy_from_slice(&u64::MAX.to_le_bytes());
        rechecksum(&mut wrong_shape);
        let error = decode_reader(&mut io::Cursor::new(&wrong_shape), wrong_shape.len() as u64)
            .err()
            .expect("wrong tensor shape is rejected");
        assert!(error.to_string().contains("expected"));
    }

    #[test]
    fn second_parse_pass_rechecks_checkpoint_checksum() {
        struct MutateOnRewind {
            input: io::Cursor<Vec<u8>>,
            value_offset: usize,
            mutated: bool,
        }

        impl Read for MutateOnRewind {
            fn read(&mut self, output: &mut [u8]) -> io::Result<usize> {
                self.input.read(output)
            }
        }

        impl Seek for MutateOnRewind {
            fn seek(&mut self, position: SeekFrom) -> io::Result<u64> {
                let rewind = matches!(position, SeekFrom::Start(0));
                let offset = self.input.seek(position)?;
                if rewind && !self.mutated {
                    self.input.get_mut()[self.value_offset] ^= 1;
                    self.mutated = true;
                }
                Ok(offset)
            }
        }

        let trainer = trainer();
        let bytes = checkpoint_bytes(&trainer);
        let mut changing = MutateOnRewind {
            value_offset: first_parameter_value_offset(&bytes),
            input: io::Cursor::new(bytes),
            mutated: false,
        };
        let checkpoint_len = changing.input.get_ref().len() as u64;
        let error = decode_reader(&mut changing, checkpoint_len)
            .err()
            .expect("payload change after checksum pass must be rejected");
        assert!(changing.mutated);
        assert!(error.to_string().contains("changed during loading"));
    }

    #[cfg(target_pointer_width = "64")]
    #[test]
    fn checkpoint_tensor_buffer_uses_fallible_reservation() {
        struct CountHeaderReader {
            count: [u8; 8],
            position: usize,
        }

        impl Read for CountHeaderReader {
            fn read(&mut self, output: &mut [u8]) -> io::Result<usize> {
                if output.is_empty() {
                    return Ok(0);
                }
                let mut written = 0;
                if self.position < self.count.len() {
                    let count = (self.count.len() - self.position).min(output.len());
                    output[..count]
                        .copy_from_slice(&self.count[self.position..self.position + count]);
                    self.position += count;
                    written += count;
                }
                if written < output.len() {
                    output[written..].fill(0);
                    self.position += output.len() - written;
                    written = output.len();
                }
                Ok(written)
            }
        }

        let count = (isize::MAX as usize / std::mem::size_of::<f64>()) + 1;
        let payload_bytes = (count as u64) * 8;
        let mut input = CountHeaderReader {
            count: (count as u64).to_le_bytes(),
            position: 0,
        };
        let mut reader = Reader::new(&mut input, payload_bytes + 8);
        let error = reader
            .f64s_checked(Some((count, "wrong count")), true, |_| Ok(()))
            .err()
            .expect("impossible vector capacity must return an error");
        assert!(
            error
                .to_string()
                .contains("cannot allocate checkpoint tensor buffer")
        );
        assert_eq!(
            input.position, 8,
            "reservation must fail before reading values"
        );
    }

    #[test]
    fn legacy_v1_checkpoint_still_decodes() {
        let trainer = trainer();
        let mut bytes = checkpoint_bytes(&trainer);
        bytes[8..12].copy_from_slice(&LEGACY_VERSION.to_le_bytes());
        bytes.splice(12..16, []);
        rechecksum(&mut bytes);

        let restored = decode_reader(&mut io::Cursor::new(&bytes), bytes.len() as u64).unwrap();
        assert_eq!(restored.model().weights(), trainer.model().weights());
        assert_eq!(restored.step_count(), trainer.step_count());
    }

    #[test]
    fn cuda_optimizer_checkpoint_requires_explicit_restore_but_loads_for_inference() {
        let trainer = trainer();
        let mut expected_weights = trainer.model().weights().clone();
        let names: Vec<_> = expected_weights
            .iter()
            .map(|(name, _)| name.clone())
            .collect();
        for name in names {
            for value in expected_weights
                .tensor_mut(&name)
                .expect("parameter exists")
                .data_mut()
            {
                *value = f64::from(*value as f32);
            }
        }
        let mut bytes = checkpoint_bytes(&trainer);
        widen_optimizer_state_as_f32(&mut bytes);
        set_backend_and_rechecksum(&mut bytes, BACKEND_CUDA_F32);
        let length = bytes.len() as u64;

        let error = decode_reader(&mut io::Cursor::new(&bytes), length)
            .err()
            .expect("host loading must reject a CUDA optimizer checkpoint");
        assert!(error.to_string().contains("explicit CUDA/PTX restore"));

        let model = decode_model_reader(&mut io::Cursor::new(&bytes), length).unwrap();
        assert_eq!(model.weights(), &expected_weights);
    }

    #[test]
    fn cuda_optimizer_checkpoint_rejects_non_fp32_widened_parameter_state() {
        let trainer = trainer();
        let mut bytes = checkpoint_bytes(&trainer);
        widen_optimizer_state_as_f32(&mut bytes);
        set_backend_and_rechecksum(&mut bytes, BACKEND_CUDA_F32);
        let offset = first_parameter_value_offset(&bytes);
        bytes[offset..offset + 8].copy_from_slice(&0.123_456_789_123_f64.to_le_bytes());
        set_backend_and_rechecksum(&mut bytes, BACKEND_CUDA_F32);

        let error =
            decode_model_reader(&mut io::Cursor::new(&bytes), bytes.len() as u64).unwrap_err();
        assert!(error.to_string().contains("exact widened FP32 value"));
    }

    #[test]
    fn inference_decode_discards_moments_but_restore_decode_retains_them() {
        let trainer = trainer();
        let bytes = checkpoint_bytes(&trainer);
        let mut inference = io::Cursor::new(bytes.as_slice());
        let decoded =
            decode_checkpoint(&mut inference, bytes.len() as u64, DecodeMode::Inference).unwrap();
        assert!(decoded.moments.is_none());
        assert_eq!(decoded.model.weights(), trainer.model().weights());

        let mut restore = io::Cursor::new(bytes.as_slice());
        let decoded =
            decode_checkpoint(&mut restore, bytes.len() as u64, DecodeMode::Restore).unwrap();
        assert_eq!(
            decoded.moments.as_ref(),
            Some(trainer.optimizer().moments())
        );
    }

    #[test]
    fn inference_moment_reader_validates_in_fixed_chunks_without_a_result_vector() {
        struct ReadSizeTracker {
            input: io::Cursor<Vec<u8>>,
            largest_request: usize,
        }

        impl Read for ReadSizeTracker {
            fn read(&mut self, output: &mut [u8]) -> io::Result<usize> {
                self.largest_request = self.largest_request.max(output.len());
                self.input.read(output)
            }
        }

        let count = 5000usize;
        let mut bytes = Vec::with_capacity(8 + count * 8);
        bytes.extend_from_slice(&(count as u64).to_le_bytes());
        for index in 0..count {
            bytes.extend_from_slice(&(index as f64 / 100.0).to_le_bytes());
        }
        let total_bytes = bytes.len() as u64;
        let mut input = ReadSizeTracker {
            input: io::Cursor::new(bytes),
            largest_request: 0,
        };
        let mut reader = Reader::new(&mut input, total_bytes);
        let mut validated = 0usize;
        let values = reader
            .f64s_checked(Some((count, "bad count")), false, |value| {
                assert!(value.is_finite() && value >= 0.0);
                validated += 1;
                Ok(())
            })
            .unwrap();
        assert!(
            values.is_none(),
            "inference must discard the full moments vector"
        );
        assert_eq!(validated, count);
        assert_eq!(reader.remaining(), 0);
        drop(reader);
        assert!(input.largest_request <= 8192);
        assert_eq!(input.input.position(), total_bytes);
    }

    #[test]
    fn inference_decode_rejects_malformed_moment_lengths_and_values() {
        let trainer = trainer();

        let mut wrong_length = checkpoint_bytes(&trainer);
        let (_, _, moment1_len_offset, _) = first_parameter_moment_offsets(&wrong_length);
        let original_len = u64::from_le_bytes(
            wrong_length[moment1_len_offset..moment1_len_offset + 8]
                .try_into()
                .unwrap(),
        );
        wrong_length[moment1_len_offset..moment1_len_offset + 8]
            .copy_from_slice(&(original_len - 1).to_le_bytes());
        set_backend_and_rechecksum(&mut wrong_length, BACKEND_HOST_F64);
        let error = decode_model_reader(
            &mut io::Cursor::new(&wrong_length),
            wrong_length.len() as u64,
        )
        .unwrap_err();
        assert!(
            error
                .to_string()
                .contains("mismatched value/moment lengths")
        );

        let mut non_finite_m = checkpoint_bytes(&trainer);
        let (moment1_offset, _, _, _) = first_parameter_moment_offsets(&non_finite_m);
        non_finite_m[moment1_offset..moment1_offset + 8].copy_from_slice(&f64::NAN.to_le_bytes());
        set_backend_and_rechecksum(&mut non_finite_m, BACKEND_HOST_F64);
        let error = decode_model_reader(
            &mut io::Cursor::new(&non_finite_m),
            non_finite_m.len() as u64,
        )
        .unwrap_err();
        assert!(error.to_string().contains("non-finite or negative moments"));

        let mut negative_v = checkpoint_bytes(&trainer);
        let (_, moment2_offset, _, _) = first_parameter_moment_offsets(&negative_v);
        negative_v[moment2_offset..moment2_offset + 8].copy_from_slice(&(-1.0f64).to_le_bytes());
        set_backend_and_rechecksum(&mut negative_v, BACKEND_HOST_F64);
        let error = decode_model_reader(&mut io::Cursor::new(&negative_v), negative_v.len() as u64)
            .unwrap_err();
        assert!(error.to_string().contains("non-finite or negative moments"));
    }

    #[test]
    fn inference_decode_checks_cuda_moments_exact_fp32_and_accepts_signed_zero() {
        let trainer = trainer();
        let mut bytes = checkpoint_bytes(&trainer);
        widen_optimizer_state_as_f32(&mut bytes);
        set_backend_and_rechecksum(&mut bytes, BACKEND_CUDA_F32);
        let (moment1_offset, moment2_offset, _, _) = first_parameter_moment_offsets(&bytes);

        bytes[moment1_offset..moment1_offset + 8].copy_from_slice(&(-0.0f64).to_le_bytes());
        bytes[moment2_offset..moment2_offset + 8].copy_from_slice(&(-0.0f64).to_le_bytes());
        set_backend_and_rechecksum(&mut bytes, BACKEND_CUDA_F32);
        assert!(decode_model_reader(&mut io::Cursor::new(&bytes), bytes.len() as u64).is_ok());

        bytes[moment1_offset..moment1_offset + 8]
            .copy_from_slice(&0.123_456_789_123_f64.to_le_bytes());
        set_backend_and_rechecksum(&mut bytes, BACKEND_CUDA_F32);
        let error =
            decode_model_reader(&mut io::Cursor::new(&bytes), bytes.len() as u64).unwrap_err();
        assert!(error.to_string().contains("exact widened FP32 value"));

        bytes[moment1_offset..moment1_offset + 8].copy_from_slice(&0.0f64.to_le_bytes());
        bytes[moment2_offset..moment2_offset + 8]
            .copy_from_slice(&0.123_456_789_123_f64.to_le_bytes());
        set_backend_and_rechecksum(&mut bytes, BACKEND_CUDA_F32);
        let error =
            decode_model_reader(&mut io::Cursor::new(&bytes), bytes.len() as u64).unwrap_err();
        assert!(error.to_string().contains("exact widened FP32 value"));
    }

    #[test]
    fn failed_checkpoint_write_preserves_destination_and_cleans_temporary_file() {
        let root = temp_path("atomic-save");
        fs::create_dir(&root).unwrap();
        let path = root.join("model.bin");
        fs::write(&path, b"previous checkpoint").unwrap();

        let result = write_atomically(&path, |file| {
            file.write_all(b"partial checkpoint")
                .map_err(io_error_unknown)?;
            Err(Error::Value("injected write failure".to_owned()))
        });
        assert!(result.is_err());
        assert_eq!(fs::read(&path).unwrap(), b"previous checkpoint");
        assert_eq!(fs::read_dir(&root).unwrap().count(), 1);

        save(&trainer(), &path).unwrap();
        assert!(load(&path).is_ok());
        assert_eq!(fs::read_dir(&root).unwrap().count(), 1);
        fs::remove_dir_all(root).unwrap();
    }
}
