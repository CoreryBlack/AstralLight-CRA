#![cfg(all(feature = "cuda", unix))]

use cra_general::gpu::{Error, StrictLinear};

fn close(actual: &[f32], expected: &[f32], tolerance: f32, label: &str) {
    assert_eq!(actual.len(), expected.len(), "{label} length");
    for (index, (actual, expected)) in actual.iter().zip(expected).enumerate() {
        let error = (actual - expected).abs();
        assert!(
            error <= tolerance,
            "{label}[{index}] actual={actual}, expected={expected}, error={error}"
        );
    }
}

#[test]
#[ignore = "requires a CUDA-capable Linux host with libcuda and cuBLAS"]
fn strict_cuda_linear_forward_and_vjp_match_reference() {
    let weight = [1.0f32, 2.0, 3.0, -1.0, 0.5, 2.0]; // [out=2, in=3]
    let bias = [0.1f32, -0.2];
    let input = [0.5f32, -1.0, 2.0, 3.0, 0.25, -0.5]; // [rows=2, in=3]
    let grad_output = [0.7f32, -1.0, 0.25, 2.0]; // [rows=2, out=2]

    let mut linear = StrictLinear::open(0, 256 << 20, 3, 2, &weight, Some(&bias))
        .expect("explicit CUDA initialization must succeed on the required test host");
    let (output, tape) = linear.forward(&input, 2).expect("CUDA forward");
    close(&output, &[4.6, 2.8, 2.1, -4.075], 2e-5, "output");

    let gradients = linear.backward(&tape, &grad_output).expect("CUDA VJP");
    close(
        &gradients.input,
        &[1.7, 0.9, 0.1, -1.75, 1.5, 4.75],
        2e-5,
        "grad_input",
    );
    close(
        &gradients.weight,
        &[1.1, -0.6375, 1.275, 5.5, 1.5, -3.0],
        2e-5,
        "grad_weight",
    );
    close(
        gradients.bias.as_deref().expect("bias gradient"),
        &[0.95, 1.0],
        1e-6,
        "grad_bias",
    );

    let mut other = StrictLinear::open(0, 256 << 20, 3, 2, &[0.0; 6], Some(&[0.0; 2]))
        .expect("second CUDA operator");
    assert!(matches!(
        other.backward(&tape, &grad_output),
        Err(cra_general::gpu::Error::Invalid(
            "tape belongs to another operator"
        ))
    ));
    linear
        .set_parameters(&weight, Some(&bias))
        .expect("parameter update");
    assert!(matches!(
        linear.backward(&tape, &grad_output),
        Err(Error::Invalid("stale tape after parameter update"))
    ));
    linear.synchronize().expect("CUDA stream synchronization");
}

#[test]
#[ignore = "requires a CUDA-capable Linux host with libcuda and cuBLAS"]
fn strict_cuda_linear_rejects_invalid_host_shapes_before_launch() {
    // Device construction is intentionally explicit and never silently selects
    // CPU. If CUDA is unavailable this test has no host-only execution path.
    let result = StrictLinear::open(0, 256 << 20, 3, 2, &[1.0, 2.0], None);
    match result {
        Err(Error::Invalid("weight extent")) => {}
        Err(Error::Cuda(error)) => panic!("explicit CUDA initialization failed: {error}"),
        Err(Error::Overflow) => panic!("unexpected size overflow"),
        Err(Error::Invalid(_)) => panic!("unexpected operator error"),
        Ok(_) => panic!("invalid weight shape must be rejected"),
    }
}

#[cfg(not(target_os = "linux"))]
#[test]
fn non_linux_cuda_request_reports_unavailable_without_fallback() {
    let error = match StrictLinear::open(0, 256 << 20, 1, 1, &[1.0], None) {
        Err(error) => error,
        Ok(_) => panic!("non-Linux CUDA must be rejected"),
    };
    match error {
        Error::Cuda(cra_gpu::Error::Unavailable("CUDA needs 64-bit Linux")) => {}
        other => panic!("expected explicit unsupported-platform error, got {other}"),
    }
}
