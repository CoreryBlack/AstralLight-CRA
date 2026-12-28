# cra-gpu

`cra-gpu` contains Rust CUDA driver bindings and project-owned CUDA kernels. Its
building blocks are strict FP32 unless a kernel explicitly documents another
precision. The crate is not yet a complete general CRA language-model trainer.

## Device-resident AdamW

`DeviceAdamW` stores a packed FP32 parameter vector, gradients, and AdamW moments
on one CUDA device. The caller computes CRA gradients with device kernels and
writes them into `gradients_mut()`. Use `zero_gradients()` before accumulating
several gradient contributions; after a successful optimizer step, the
gradient buffer is marked unwritten and must be filled again.

`gradient_norm_and_clip(max_grad_norm)` computes the global L2 norm and clipping
scale without copying gradient values to the host. It uses two CUDA reduction
stages:

1. Each 256 element CTA widens FP32 gradients to FP64 and accumulates a scaled
   sum-of-squares pair. It never squares in FP32, avoiding FP32 square overflow
   and underflow.
2. A final CTA combines the partial pairs, computes the norm and calculates the
   clipping scale on the device.

The Rust wrapper downloads only three FP64 result slots (norm, clipping scale,
and status). The norm reduction uses FP64 arithmetic for numeric range; the
optimizer itself remains FP32. `step_with_global_clip(learning_rate,
max_grad_norm)` combines this reduction with AdamW submission. The optimizer
preflight uses one device status word, reset and checked on the same stream,
before its commit kernel.

The packed interface validates the total element count. It does not retain
named tensor boundaries or per-tensor shapes; callers must keep the checkpoint
manifest and model layout aligned with the packed order. `cra-general` now
connects this optimizer and global norm reduction to its CUDA training path.
The model tape and gradient accumulation still run on the host, and each step
copies gradients to the device and updated parameters back. Full device-resident
training and actual large-model throughput have not been verified here. CUDA
asynchronous runtime faults cannot be transactionally rolled back after a
commit is queued.

## Build PTX and run the device test

From the repository root, compile trusted PTX with strict arithmetic flags:

```sh
nvcc --ptx --fmad=false --ftz=false --prec-div=true --prec-sqrt=true \
  crates/cra-gpu/kernels/general_adamw.cu -o /tmp/general_adamw.ptx
```

Then run the ignored CUDA tests on an approved Linux CUDA device:

```sh
CRA_GPU_GENERAL_ADAMW_PTX=/tmp/general_adamw.ptx \
  cargo test -p cra-gpu --test general_adamw -- --ignored
```

The test compares the device norm against an FP64 host oracle for gradients
whose FP32 squares overflow and underflow, exercises clipping, rejects
non-finite gradients, checks AdamW state, and forces a checkpoint allocation
failure to verify the old device state remains in place. These device tests
must remain ignored when no compatible CUDA host is available.

## Opt-in cleanup fence coalescing

The `cleanup-pending-fence` Cargo feature tracks whether submitted work may
still reference CUDA resources. It skips a resource-release context sync only
after a successful context-wide barrier or the context's unique stream barrier.
Event synchronization does not clear the state because later work may follow
the event. Failed submissions and failed barriers keep cleanup conservative.

This feature is disabled by default; builds without it retain the existing
unconditional context sync before each resource release. Enable it explicitly
with `cargo test -p cra-gpu --features cleanup-pending-fence` (or add the
feature to a dependent crate's `cra-gpu` dependency). Host state tests can run
without a GPU. The ignored lifecycle and numerical test can be requested on an
authorized SM80 Linux CUDA host with:

```sh
cargo test -p cra-gpu --features cleanup-pending-fence --test gemm -- --ignored
```

The opt-in path has not been validated on a CUDA device in this environment;
real-device lifecycle behavior remains unverified and no performance gain is
claimed.
