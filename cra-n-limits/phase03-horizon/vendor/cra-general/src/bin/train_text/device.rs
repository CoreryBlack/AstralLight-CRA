//! Explicit execution-device selection for the native text trainer.
use cra_general::data::LmBatchCursor;
use cra_general::lm::TokenBatch;
use cra_general::run_checkpoint::{self, PairSelectorMode, RunSettings};
use cra_general::train::{StepReport, Trainer};
use std::path::Path;

pub enum TrainingDevice {
    Cpu,
    #[cfg(all(feature = "cuda", unix))]
    Cuda(cra_general::gpu::CudaBackend),
}

impl TrainingDevice {
    pub fn open(
        spec: &str,
        budget: usize,
        trusted_pair_select_ptx: Option<&Path>,
        trusted_partitioned_pair_select_ptx: Option<&Path>,
    ) -> Result<Self, String> {
        if trusted_pair_select_ptx.is_some() && trusted_partitioned_pair_select_ptx.is_some() {
            return Err("choose only one trusted pair-selector PTX mode".into());
        }
        if spec == "cpu" {
            if trusted_pair_select_ptx.is_some() || trusted_partitioned_pair_select_ptx.is_some() {
                return Err("trusted pair-selector PTX requires a CUDA device".into());
            }
            return Ok(Self::Cpu);
        }
        let ordinal: i32 = spec
            .strip_prefix("cuda:")
            .ok_or("device must be cpu or cuda:N")?
            .parse()
            .map_err(|_| "invalid CUDA device ordinal")?;
        #[cfg(all(feature = "cuda", unix))]
        {
            let backend = if let Some(path) = trusted_pair_select_ptx {
                let ptx = load_trusted_pair_select_ptx(path)?;
                cra_general::gpu::CudaBackend::open_with_pair_select_ptx(ordinal, budget, &ptx)
            } else if let Some(path) = trusted_partitioned_pair_select_ptx {
                let ptx = load_trusted_partitioned_pair_select_ptx(path)?;
                cra_general::gpu::CudaBackend::open_with_experimental_pair_select_ptx(
                    ordinal, budget, &ptx,
                )
            } else {
                cra_general::gpu::CudaBackend::open(ordinal, budget)
            }
            .map_err(|error| error.to_string())?;
            Ok(Self::Cuda(backend))
        }
        #[cfg(not(all(feature = "cuda", unix)))]
        {
            let _ = (
                ordinal,
                budget,
                trusted_pair_select_ptx,
                trusted_partitioned_pair_select_ptx,
            );
            Err("CUDA requires the cuda feature on a supported Unix host".into())
        }
    }

    /// Load a checkpoint without silently changing its optimizer backend.
    pub fn load_checkpoint(
        &self,
        path: &Path,
        trusted_adamw_ptx: Option<&Path>,
        trusted_pair_select_ptx: Option<&Path>,
        trusted_partitioned_pair_select_ptx: Option<&Path>,
    ) -> Result<(Trainer, LmBatchCursor, RunSettings), String> {
        if trusted_pair_select_ptx.is_some() && trusted_partitioned_pair_select_ptx.is_some() {
            return Err("choose only one trusted pair-selector PTX mode".into());
        }
        match (
            self,
            trusted_adamw_ptx,
            trusted_pair_select_ptx,
            trusted_partitioned_pair_select_ptx,
        ) {
            (Self::Cpu, Some(_), _, _) => Err("--trusted-adamw-ptx requires a CUDA device".into()),
            (Self::Cpu, _, Some(_), _) | (Self::Cpu, _, _, Some(_)) => {
                Err("trusted pair-selector PTX requires a CUDA device".into())
            }
            (Self::Cpu, None, None, None) => {
                let loaded = run_checkpoint::load(path).map_err(|error| error.to_string())?;
                match loaded.2.pair_selector {
                    PairSelectorMode::Host => {}
                    PairSelectorMode::CudaFp64 => return Err(
                        "CUDA pair-selector checkpoint requires --device cuda:N and --trusted-pair-select-ptx".into(),
                    ),
                    PairSelectorMode::CudaFp64Partitioned => return Err(
                        "CUDA pair-selector checkpoint requires --device cuda:N and --trusted-pair-select-partitioned-ptx".into(),
                    ),
                }
                Ok(loaded)
            }
            #[cfg(all(feature = "cuda", unix))]
            (Self::Cuda(cuda), Some(ptx), pair_ptx, partitioned_pair_ptx) => {
                let ptx = load_trusted_adamw_ptx(ptx)?;
                let loaded = run_checkpoint::load_cuda(path, cuda, &ptx)
                    .map_err(|error| error.to_string())?;
                validate_pair_selector_mode(
                    &loaded.2,
                    pair_ptx.is_some(),
                    partitioned_pair_ptx.is_some(),
                )?;
                Ok(loaded)
            }
            #[cfg(all(feature = "cuda", unix))]
            (Self::Cuda(_), None, pair_ptx, partitioned_pair_ptx) => {
                let loaded = run_checkpoint::load(path).map_err(|error| error.to_string())?;
                validate_pair_selector_mode(
                    &loaded.2,
                    pair_ptx.is_some(),
                    partitioned_pair_ptx.is_some(),
                )?;
                Ok(loaded)
            }
        }
    }

    /// Explicitly opt a newly initialized trainer into GPU AdamW.
    pub fn configure_optimizer(
        &self,
        trainer: &mut Trainer,
        trusted_adamw_ptx: Option<&Path>,
    ) -> Result<(), String> {
        #[cfg(not(all(feature = "cuda", unix)))]
        let _ = &trainer;
        match (self, trusted_adamw_ptx) {
            (_, None) => Ok(()),
            (Self::Cpu, Some(_)) => Err("--trusted-adamw-ptx requires a CUDA device".into()),
            #[cfg(all(feature = "cuda", unix))]
            (Self::Cuda(cuda), Some(ptx)) => {
                let ptx = load_trusted_adamw_ptx(ptx)?;
                trainer
                    .enable_cuda_adamw(cuda, &ptx)
                    .map_err(|error| error.to_string())
            }
        }
    }

    pub fn step(
        &self,
        trainer: &mut Trainer,
        batches: impl IntoIterator<Item = cra_general::Result<TokenBatch>>,
        lr: f64,
        low_memory: bool,
    ) -> Result<StepReport, String> {
        match self {
            Self::Cpu => trainer.train_accumulated_stream(batches, lr, low_memory),
            #[cfg(all(feature = "cuda", unix))]
            Self::Cuda(cuda) => {
                trainer.train_accumulated_stream_cuda(batches, lr, cuda, low_memory)
            }
        }
        .map_err(|error| error.to_string())
    }
}

#[cfg(all(feature = "cuda", unix))]
fn validate_pair_selector_mode(
    settings: &RunSettings,
    legacy_ptx_provided: bool,
    partitioned_ptx_provided: bool,
) -> Result<(), String> {
    if legacy_ptx_provided && partitioned_ptx_provided {
        return Err("choose only one trusted pair-selector PTX mode".into());
    }
    let provided = match (legacy_ptx_provided, partitioned_ptx_provided) {
        (true, false) => PairSelectorMode::CudaFp64,
        (false, true) => PairSelectorMode::CudaFp64Partitioned,
        (false, false) => PairSelectorMode::Host,
        (true, true) => unreachable!("both PTX modes were rejected above"),
    };
    if settings.pair_selector == provided {
        return Ok(());
    }
    Err(match settings.pair_selector {
        PairSelectorMode::Host => "pair-selector PTX does not match the run checkpoint".into(),
        PairSelectorMode::CudaFp64 if !legacy_ptx_provided && !partitioned_ptx_provided => {
            "resuming this run requires --trusted-pair-select-ptx".into()
        }
        PairSelectorMode::CudaFp64 if partitioned_ptx_provided => {
            "--trusted-pair-select-partitioned-ptx does not match the run checkpoint".into()
        }
        PairSelectorMode::CudaFp64 => {
            "--trusted-pair-select-ptx does not match the run checkpoint".into()
        }
        PairSelectorMode::CudaFp64Partitioned
            if !legacy_ptx_provided && !partitioned_ptx_provided =>
        {
            "resuming this run requires --trusted-pair-select-partitioned-ptx".into()
        }
        PairSelectorMode::CudaFp64Partitioned if legacy_ptx_provided => {
            "--trusted-pair-select-ptx does not match the run checkpoint".into()
        }
        PairSelectorMode::CudaFp64Partitioned => {
            "--trusted-pair-select-partitioned-ptx does not match the run checkpoint".into()
        }
    })
}

#[cfg(all(feature = "cuda", unix))]
fn load_trusted_pair_select_ptx(
    path: &Path,
) -> Result<cra_general::gpu::TrustedGeneralPairPtx, String> {
    let bytes = std::fs::read(path).map_err(|error| {
        format!(
            "cannot read trusted pair-selector PTX {}: {error}",
            path.display()
        )
    })?;
    let ptx = std::ffi::CString::new(bytes).map_err(|_| "pair-selector PTX contains NUL bytes")?;
    // SAFETY: --trusted-pair-select-ptx is an explicit user assertion that
    // the file was compiled from this repository's FP64 selector kernel with
    // its documented ABI and strict math flags. Arbitrary PTX can execute code.
    Ok(unsafe { cra_general::gpu::TrustedGeneralPairPtx::new(ptx) })
}

#[cfg(all(feature = "cuda", unix))]
fn load_trusted_partitioned_pair_select_ptx(
    path: &Path,
) -> Result<cra_general::gpu::TrustedGeneralPairPartitionedPtx, String> {
    let bytes = std::fs::read(path).map_err(|error| {
        format!(
            "cannot read trusted partitioned pair-selector PTX {}: {error}",
            path.display()
        )
    })?;
    let ptx = std::ffi::CString::new(bytes)
        .map_err(|_| "partitioned pair-selector PTX contains NUL bytes")?;
    // SAFETY: --trusted-pair-select-partitioned-ptx is an explicit user
    // assertion that the module was built from the experimental repository
    // source, exports its documented symbols, and retains the default kernel
    // for its large-cap fallback. Arbitrary PTX can execute code.
    Ok(unsafe { cra_general::gpu::TrustedGeneralPairPartitionedPtx::new(ptx) })
}

#[cfg(all(feature = "cuda", unix))]
fn load_trusted_adamw_ptx(path: &Path) -> Result<cra_gpu::TrustedGeneralAdamwPtx, String> {
    let bytes = std::fs::read(path)
        .map_err(|error| format!("cannot read trusted AdamW PTX {}: {error}", path.display()))?;
    let ptx = std::ffi::CString::new(bytes).map_err(|_| "AdamW PTX contains NUL bytes")?;
    // SAFETY: --trusted-adamw-ptx is an explicit user assertion that the file
    // was compiled from this repository's kernel with its documented ABI and
    // strict math flags. Arbitrary PTX can execute code on the CUDA device.
    Ok(unsafe { cra_gpu::TrustedGeneralAdamwPtx::new(ptx) })
}

#[cfg(all(test, feature = "cuda", unix))]
mod tests {
    use super::*;

    fn settings(mode: PairSelectorMode) -> RunSettings {
        RunSettings {
            accumulation: 1,
            device: if mode.uses_cuda() {
                "cuda:0".into()
            } else {
                "cpu".into()
            },
            low_memory: true,
            tokenizer_vocab_size: None,
            lr_schedule: None,
            pair_selector: mode,
        }
    }

    #[test]
    fn resume_requires_the_exact_pair_selector_ptx_mode() {
        let legacy = settings(PairSelectorMode::CudaFp64);
        assert!(validate_pair_selector_mode(&legacy, true, false).is_ok());
        assert!(validate_pair_selector_mode(&legacy, false, false).is_err());
        assert!(validate_pair_selector_mode(&legacy, false, true).is_err());

        let partitioned = settings(PairSelectorMode::CudaFp64Partitioned);
        assert!(validate_pair_selector_mode(&partitioned, false, true).is_ok());
        assert!(validate_pair_selector_mode(&partitioned, false, false).is_err());
        assert!(validate_pair_selector_mode(&partitioned, true, false).is_err());

        let host = settings(PairSelectorMode::Host);
        assert!(validate_pair_selector_mode(&host, false, false).is_ok());
        assert!(validate_pair_selector_mode(&host, true, false).is_err());
        assert!(validate_pair_selector_mode(&host, false, true).is_err());
        assert!(validate_pair_selector_mode(&host, true, true).is_err());
    }
}
