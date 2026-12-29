//! Strict-FP32 CUDA building blocks. Not a complete decoder or trainer.

use std::fmt;

mod layout;
pub use layout::{DType, Layout};

#[cfg(unix)]
mod cuda;
#[cfg(unix)]
mod ffi;
#[cfg(unix)]
pub use cuda::{
    CraRead, CraReadVjp, CraSlots, Device, DeviceAdamW, DeviceAdamWConfig, DeviceAdamWStats,
    DeviceBuffer, DeviceGradientNorm, Element, Event, FixedHead, FixedHeadGradients, FixedHeadOps,
    FixedHeadShape, FixedHeadTape, FixedHeadVjp, FixedHeadWeights, FixedRoundTrace, Gemm,
    GlobalPairSelect, GlobalPairSelectF64, GlobalPairSelection, GlobalPairSelectionF64, Matrix,
    PairKernel, PairOutput, PairShape, PoolInput, PoolOutput, PoolShape, PoolVjp,
    ProjectedWriteInput, ProjectedWriteScratch, ProjectedWriteShape, ProjectedWriteWeights,
    RMS_NORM_EPSILON, ReadGradients, ReadInput, ReadOutput, ReadShape, RmsNorm, RmsNormBackward,
    RmsNormShape, Stream, TrustedGeneralAdamwPtx, TrustedGeneralPairPartitionedPtx,
    TrustedGeneralPairPtx, WriteInput, WriteOutput, WriteVjp,
};

#[cfg(all(unix, feature = "v02-parity-probe"))]
pub use cuda::v02_probe;

#[derive(Debug, PartialEq, Eq)]
pub enum Error {
    Unavailable(&'static str),
    Invalid(&'static str),
    Overflow,
    Api { operation: &'static str, code: i32 },
    Cleanup { operation: &'static str, code: i32 },
}

impl fmt::Display for Error {
    fn fmt(&self, out: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Unavailable(what) => write!(out, "unavailable: {what}"),
            Self::Invalid(what) => write!(out, "invalid GPU argument: {what}"),
            Self::Overflow => write!(out, "GPU size arithmetic overflow"),
            Self::Api { operation, code } => write!(out, "{operation} returned status {code}"),
            Self::Cleanup { operation, code } => {
                write!(out, "{operation} failed during cleanup: {code}")
            }
        }
    }
}

impl std::error::Error for Error {}

type Result<T> = std::result::Result<T, Error>;

#[cfg(unix)]
fn check(operation: &'static str, code: i32) -> Result<()> {
    if code == 0 {
        Ok(())
    } else {
        Err(Error::Api { operation, code })
    }
}
