//! Fixed-size, task-independent state between forward passes.
//!
//! Each complete observation contributes two neural readings and one
//! subsequently observed activation. Only centered co-activations and
//! running moments survive. There is no token lookup table, transcript,
//! task identifier, answer list, gradient, optimizer, or mutable parameter.
//! This is a hand-specified, linear associative mechanism. It cannot add
//! an input channel that was unavailable to both readings.

use crate::{Error, Result};
use sha2::{Digest, Sha256};

const HEADER: &[u8; 8] = b"CRAACT01";
const MAX_RANK: usize = 512;
const MAX_EVENTS: u64 = 1 << 53;

/// Relative contribution of each read path can be audited without mutating
/// the state. The single-channel conditions retain the same scale as Both.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Readout {
    Both,
    First,
    Second,
    Off,
}

/// The dimensionality is an explicit memory budget, independent of vocabulary.
/// A tag binds a serialized bank to a particular frozen representation.
#[derive(Debug, Clone)]
pub struct Associations {
    rank: usize,
    tag: [u8; 32],
    n: u64,
    mean: Vec<f64>,
    energy: [f64; 2],
    cross: Vec<f64>,
}

fn finite(values: &[f64]) -> Result<()> {
    if values.iter().any(|x| !x.is_finite()) {
        return Err(Error::NonFinite("experience activation".into()));
    }
    Ok(())
}

/// Fixed orthogonal row compression. The adjoint expands recalled activity
/// to the original hidden width. It has no learned projection parameters.
fn scale(n: usize, rank: usize, i: usize) -> f64 {
    (1.0 + ((n - 1 - i) / rank) as f64).sqrt().recip()
}

fn projected(v: &[f64], rank: usize) -> Result<Vec<f64>> {
    if v.is_empty() {
        return Err(Error::Shape("empty experience activation".into()));
    }
    finite(v)?;
    // Normalize before the sum to avoid overflow on large finite inputs.
    let max = v.iter().map(|x| x.abs()).fold(0.0_f64, f64::max);
    let mut out = vec![0.; rank];
    if max == 0. {
        return Ok(out);
    }
    for (j, x) in v.iter().enumerate() {
        out[j % rank] += x / max;
    }
    for (i, x) in out.iter_mut().take(v.len()).enumerate() {
        *x *= scale(v.len(), rank, i);
    }
    let len = out.iter().map(|x| x * x).sum::<f64>().sqrt();
    if len > 0. {
        for x in &mut out {
            *x /= len;
        }
    }
    finite(&out)?;
    Ok(out)
}

impl Associations {
    pub fn new(rank: usize, tag: [u8; 32]) -> Result<Self> {
        if !(1..=MAX_RANK).contains(&rank) {
            return Err(Error::Config(format!(
                "experience rank outside 1..={MAX_RANK}"
            )));
        }
        Ok(Self {
            rank,
            tag,
            n: 0,
            mean: vec![0.; 3 * rank],
            energy: [0.; 2],
            cross: vec![0.; 2 * rank * rank],
        })
    }

    pub fn observations(&self) -> u64 {
        self.n
    }
    pub fn rank(&self) -> usize {
        self.rank
    }
    pub fn stored_bytes(&self) -> usize {
        8 + 8 + 32 + 8 + (self.mean.len() + 2 + self.cross.len()) * 8 + 32
    }
    pub fn cross_norms(&self) -> [f64; 2] {
        std::array::from_fn(|channel| {
            let block = self.rank * self.rank;
            self.cross[channel * block..(channel + 1) * block]
                .iter()
                .map(|v| v * v)
                .sum::<f64>()
                .sqrt()
        })
    }

    /// Accumulate a complete external observation. Parallel Welford updates
    /// avoid saving individual cases. Validate the entire event before any write.
    pub fn observe(&mut self, cues: [&[f64]; 2], observed: &[f64]) -> Result<()> {
        if self.n >= MAX_EVENTS {
            return Err(Error::Overflow("experience counter exhausted".into()));
        }
        let r = self.rank;
        let mut row = projected(cues[0], r)?;
        row.extend(projected(cues[1], r)?);
        row.extend(projected(observed, r)?);
        self.n += 1;
        let count = self.n as f64;
        let mut delta = Vec::with_capacity(2 * r);
        for (i, (m, &v)) in self.mean.iter_mut().zip(&row).enumerate() {
            let d = v - *m;
            *m += d / count;
            if i < 2 * r {
                delta.push(d);
            }
        }
        for (i, d) in delta.into_iter().enumerate() {
            self.energy[i / r] += d * (row[i] - self.mean[i]);
            for (j, cell) in self.cross[i * r..(i + 1) * r].iter_mut().enumerate() {
                *cell += d * (row[2 * r + j] - self.mean[2 * r + j]);
            }
        }
        Ok(())
    }

    /// Each contribution is C^T (key - mean) / tr(scatter). A constant
    /// reading cannot distinguish cases and contributes zero. Bound the norm
    /// of the combined signal before an unseen input can amplify it.
    pub fn recall(&self, cues: [&[f64]; 2], width: usize, mode: Readout) -> Result<Vec<f64>> {
        if width == 0 || width > isize::MAX as usize / 8 {
            return Err(Error::Shape("invalid experience output width".into()));
        }
        let r = self.rank;
        let mut signal = vec![0.; r];
        for (channel, cue) in cues.iter().enumerate() {
            let q = projected(cue, r)?;
            let use_it = match mode {
                Readout::Both => true,
                Readout::Off => false,
                Readout::First => channel == 0,
                Readout::Second => channel == 1,
            };
            if !use_it || self.energy[channel] <= f64::EPSILON {
                continue;
            }
            for (i, x) in q.into_iter().enumerate() {
                let k = channel * r + i;
                let gain = 0.5 * (x - self.mean[k]) / self.energy[channel];
                for (y, cov) in signal.iter_mut().zip(&self.cross[k * r..(k + 1) * r]) {
                    *y += gain * cov;
                }
            }
        }
        finite(&signal)?;
        let norm = signal.iter().map(|x| x * x).sum::<f64>().sqrt().max(1.);
        Ok((0..width)
            .map(|j| signal[j % r] * scale(width, r, j % r) / norm)
            .collect())
    }

    /// Stable little-endian state. No transient key, sample, or pending answer.
    pub fn snapshot(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(self.stored_bytes());
        out.extend_from_slice(HEADER);
        out.extend_from_slice(&(self.rank as u64).to_le_bytes());
        out.extend_from_slice(&self.tag);
        out.extend_from_slice(&self.n.to_le_bytes());
        for v in self
            .mean
            .iter()
            .chain(self.energy.iter())
            .chain(&self.cross)
        {
            out.extend_from_slice(&v.to_le_bytes());
        }
        out.extend_from_slice(&Sha256::digest(&out));
        out
    }

    /// The expected model identity and rank come from the caller, never
    /// from an unbounded length in the file. A checksum detects corruption.
    pub fn restore(rank: usize, tag: [u8; 32], data: &[u8]) -> Result<Self> {
        let mut b = Self::new(rank, tag)?;
        if data.len() != b.stored_bytes()
            || &data[..8] != HEADER
            || data[8..16] != (rank as u64).to_le_bytes()
            || data[16..48] != tag
        {
            return Err(Error::Value("incompatible experience snapshot".into()));
        }
        let (payload, sum) = data.split_at(data.len() - 32);
        if Sha256::digest(payload)[..] != *sum {
            return Err(Error::Value("experience checksum mismatch".into()));
        }
        b.n = u64::from_le_bytes(payload[48..56].try_into().unwrap());
        for (target, chunk) in b
            .mean
            .iter_mut()
            .chain(b.energy.iter_mut())
            .chain(b.cross.iter_mut())
            .zip(payload[56..].chunks_exact(8))
        {
            *target = f64::from_le_bytes(chunk.try_into().unwrap());
        }
        // A normalized observation has norm at most one. Thus each scatter
        // trace and absolute cross moment is bounded by the event count.
        let bound = (b.n as f64) * (1. + 1e-8);
        if b.n > MAX_EVENTS
            || !b
                .mean
                .iter()
                .all(|x| x.abs() <= 1.00000001 && (b.n != 0 || *x == 0.))
            || !b.energy.iter().all(|x| (0.0..=bound).contains(x))
            || !b.cross.iter().all(|x| x.abs() <= bound)
        {
            return Err(Error::Value("invalid experience moments".into()));
        }
        Ok(b)
    }
}
