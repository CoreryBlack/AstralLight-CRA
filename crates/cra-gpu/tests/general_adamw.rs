#![cfg(unix)]

use std::ffi::CString;

use cra_gpu::{
    Device, DeviceAdamW, DeviceAdamWConfig, DeviceBuffer, Error, TrustedGeneralAdamwPtx,
};

fn read(buffer: &DeviceBuffer<f32>) -> Vec<f32> {
    let mut values = vec![0.0; buffer.len()];
    buffer.download(&mut values).unwrap();
    values
}

fn load_ptx() -> TrustedGeneralAdamwPtx {
    let path = std::env::var_os("CRA_GPU_GENERAL_ADAMW_PTX")
        .expect("set CRA_GPU_GENERAL_ADAMW_PTX to strict PTX built from general_adamw.cu");
    let ptx = CString::new(std::fs::read(path).expect("read AdamW PTX")).expect("PTX has no NUL");
    // SAFETY: this ignored hardware test asks for the PTX built from the
    // bundled source with the exact FP32 optimizer ABI and strict math flags.
    unsafe { TrustedGeneralAdamwPtx::new(ptx) }
}

fn oracle_step(
    parameters: &mut [f32],
    gradients: &[f32],
    moment1: &mut [f32],
    moment2: &mut [f32],
    decay: &[bool],
    step: u64,
    lr: f32,
    scale: f32,
    config: DeviceAdamWConfig,
) {
    let (b1, b2, eps, wd) = (
        f64::from(config.beta1),
        f64::from(config.beta2),
        f64::from(config.epsilon),
        f64::from(config.weight_decay),
    );
    let (bias1, bias2) = (1.0 - b1.powf(step as f64), 1.0 - b2.powf(step as f64));
    for index in 0..parameters.len() {
        let (p, g, m, v) = (
            f64::from(parameters[index]),
            f64::from(gradients[index]) * f64::from(scale),
            f64::from(moment1[index]),
            f64::from(moment2[index]),
        );
        let m_next = b1 * m + (1.0 - b1) * g;
        let v_next = b2 * v + (1.0 - b2) * g * g;
        let decay_factor = if decay[index] {
            1.0 - f64::from(lr) * wd
        } else {
            1.0
        };
        parameters[index] = (decay_factor * p
            - f64::from(lr) * (m_next / bias1) / ((v_next / bias2).sqrt() + eps))
            as f32;
        moment1[index] = m_next as f32;
        moment2[index] = v_next as f32;
    }
}

fn close(label: &str, actual: &[f32], expected: &[f32]) {
    assert_eq!(actual.len(), expected.len());
    for (index, (&actual, &expected)) in actual.iter().zip(expected).enumerate() {
        let tolerance = 2.0e-6 * (1.0 + expected.abs());
        assert!(
            actual.is_finite() && (actual - expected).abs() <= tolerance,
            "{label}[{index}] {actual} vs {expected}"
        );
    }
}

fn norm_reference(gradients: &[f32]) -> f64 {
    gradients
        .iter()
        .map(|gradient| f64::from(*gradient).powi(2))
        .sum::<f64>()
        .sqrt()
}

fn assert_norm(actual: f64, expected: f64) {
    let tolerance = 2.0e-14 * expected.max(f64::MIN_POSITIVE);
    assert!(
        (actual - expected).abs() <= tolerance,
        "{actual} vs {expected}"
    );
}

#[test]
#[ignore = "requires Linux CUDA and trusted general AdamW PTX"]
fn packed_device_adamw_matches_reference_and_rejects_nonfinite_gradient_atomically() {
    let device = Device::open_with_budget(0, 64 << 20).expect("CUDA device");
    let ptx = load_ptx();
    let config = DeviceAdamWConfig::new(0.9, 0.99, 1.0e-5, 0.02).unwrap();
    let decay = [true, false, true, false, true, true];
    let initial = [1.0, -2.0, 0.0, 0.5, -0.25, 1.5];
    let mut optimizer = DeviceAdamW::load_trusted(&device, &ptx, &initial, &decay, config)
        .expect("load device AdamW");
    let gradients = [-0.2, 0.4, -0.3, 0.1, 0.7, -0.5];
    optimizer.gradients_mut().copy_from(&gradients).unwrap();
    let stats = optimizer.step(0.01, 0.5).unwrap();
    assert_eq!(stats.step, 1);
    assert_eq!(stats.elements, initial.len());
    optimizer.stream().synchronize().unwrap();

    let mut expected_parameters = initial;
    let mut expected_moment1 = vec![0.0; initial.len()];
    let mut expected_moment2 = vec![0.0; initial.len()];
    oracle_step(
        &mut expected_parameters,
        &gradients,
        &mut expected_moment1,
        &mut expected_moment2,
        &decay,
        1,
        0.01,
        0.5,
        config,
    );
    close(
        "parameter",
        &read(optimizer.parameters()),
        &expected_parameters,
    );
    close(
        "moment1",
        &read(optimizer.first_moment()),
        &expected_moment1,
    );
    close(
        "moment2",
        &read(optimizer.second_moment()),
        &expected_moment2,
    );

    let before = (
        read(optimizer.parameters()),
        read(optimizer.first_moment()),
        read(optimizer.second_moment()),
    );
    let mut bad_gradient = gradients;
    bad_gradient[3] = f32::NAN;
    optimizer.gradients_mut().copy_from(&bad_gradient).unwrap();
    assert!(matches!(
        optimizer.step(0.01, 0.5),
        Err(Error::Invalid(
            "AdamW non-finite gradient or prospective state"
        ))
    ));
    assert_eq!(optimizer.step_count(), 1);
    assert_eq!(read(optimizer.parameters()), before.0);
    assert_eq!(read(optimizer.first_moment()), before.1);
    assert_eq!(read(optimizer.second_moment()), before.2);

    let restored_parameters = [0.25, -0.5, 0.75, -1.0, 1.25, -1.5];
    let restored_moment1 = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5];
    let restored_moment2 = [0.0, 0.01, 0.04, 0.09, 0.16, 0.25];
    assert!(matches!(
        optimizer.restore_checkpoint(
            4,
            &restored_parameters[..1],
            &restored_moment1,
            &restored_moment2
        ),
        Err(Error::Invalid("AdamW checkpoint extent"))
    ));
    assert_eq!(optimizer.step_count(), 1);
    assert_eq!(read(optimizer.parameters()), before.0);
    optimizer
        .restore_checkpoint(
            4,
            &restored_parameters,
            &restored_moment1,
            &restored_moment2,
        )
        .unwrap();
    assert_eq!(optimizer.step_count(), 4);
    assert_eq!(read(optimizer.parameters()), restored_parameters);
    assert_eq!(read(optimizer.first_moment()), restored_moment1);
    assert_eq!(read(optimizer.second_moment()), restored_moment2);
    assert!(matches!(
        optimizer.step(0.01, 0.5),
        Err(Error::Invalid("AdamW input buffer is not initialized"))
    ));
    optimizer.zero_gradients().unwrap();
}

#[test]
#[ignore = "requires Linux CUDA and trusted AdamW PTX; uses a small explicit budget"]
fn failed_checkpoint_allocation_keeps_old_device_state_and_step() {
    let device = Device::open_with_budget(0, 168).expect("small-budget CUDA device");
    let ptx = load_ptx();
    let config = DeviceAdamWConfig::new(0.9, 0.99, 1.0e-5, 0.02).unwrap();
    let parameters = [1.0, -2.0, 0.5, 0.25, -0.75, 1.5];
    let decay = [true, false, true, false, true, true];
    let mut optimizer = DeviceAdamW::load_trusted(&device, &ptx, &parameters, &decay, config)
        .expect("create optimizer within 168-byte explicit allocation budget");
    let before = (
        read(optimizer.parameters()),
        read(optimizer.first_moment()),
        read(optimizer.second_moment()),
    );
    let replacement = [0.0; 6];
    assert!(matches!(
        optimizer.restore_checkpoint(7, &replacement, &replacement, &replacement),
        Err(Error::Invalid("explicit device allocation budget"))
    ));
    assert_eq!(optimizer.step_count(), 0);
    assert_eq!(read(optimizer.parameters()), before.0);
    assert_eq!(read(optimizer.first_moment()), before.1);
    assert_eq!(read(optimizer.second_moment()), before.2);
    assert!(matches!(
        optimizer.step(0.01, 0.5),
        Err(Error::Invalid("AdamW input buffer is not initialized"))
    ));
}

#[test]
#[ignore = "requires Linux CUDA and trusted general AdamW PTX"]
fn device_global_norm_and_clip_survive_fp32_square_overflow_and_underflow() {
    let device = Device::open_with_budget(0, 1 << 20).expect("CUDA device");
    let ptx = load_ptx();
    let config = DeviceAdamWConfig::new(0.9, 0.99, 1.0e-5, 0.0).unwrap();
    let mut optimizer = DeviceAdamW::load_trusted(&device, &ptx, &[0.0; 4], &[false; 4], config)
        .expect("load device AdamW");

    // Squaring these finite gradients in FP32 overflows, while the norm is
    // representable in FP64 and its clipped scale remains representable in FP32.
    let large = [1.0e20f32, -1.0e20, 0.0, 0.0];
    optimizer.gradients_mut().copy_from(&large).unwrap();
    let expected_norm = norm_reference(&large);
    let max_norm = 1.0e10f64;
    let norm = optimizer.gradient_norm_and_clip(max_norm).unwrap();
    assert_norm(norm.l2_norm, expected_norm);
    let expected_clip = (max_norm / expected_norm) as f32;
    assert!((norm.clipping_scale - expected_clip).abs() <= 2.0e-7 * expected_clip);

    let (stats, norm_from_step) = optimizer.step_with_global_clip(0.01, max_norm).unwrap();
    assert_eq!(stats.step, 1);
    assert_norm(norm_from_step.l2_norm, expected_norm);
    assert!(
        (stats.clipping_scale - expected_clip).abs() <= 2.0e-7 * expected_clip,
        "{} vs {expected_clip}",
        stats.clipping_scale
    );

    // FP32 squares of these inputs underflow to zero; widening first preserves
    // their nonzero global norm and computes the expected scale.
    let tiny = [1.0e-23f32; 4];
    optimizer.gradients_mut().copy_from(&tiny).unwrap();
    let tiny_max_norm = 1.0e-24f64;
    let tiny_norm = optimizer.gradient_norm_and_clip(tiny_max_norm).unwrap();
    assert_norm(tiny_norm.l2_norm, norm_reference(&tiny));
    assert!(tiny_norm.clipping_scale > 0.0);

    let bad = [f32::NAN, 0.0, 0.0, 0.0];
    optimizer.gradients_mut().copy_from(&bad).unwrap();
    assert!(matches!(
        optimizer.gradient_norm_and_clip(1.0),
        Err(Error::Invalid(
            "non-finite gradient or unrepresentable clipping scale"
        ))
    ));
    assert_eq!(optimizer.step_count(), 1);

    optimizer.zero_gradients().unwrap();
    let zero = optimizer.gradient_norm_and_clip(1.0).unwrap();
    assert_eq!(zero.l2_norm, 0.0);
    assert_eq!(zero.clipping_scale, 1.0);

    // A nearest-rounded FP32 conversion of this ratio becomes exactly 1.0,
    // which would violate the requested clipping limit. The kernel must round
    // the scale downward to the previous representable f32 value.
    optimizer
        .gradients_mut()
        .copy_from(&[1.0, 0.0, 0.0, 0.0])
        .unwrap();
    let just_below_one = f64::from_bits(1.0f64.to_bits() - 1);
    let clipped = optimizer.gradient_norm_and_clip(just_below_one).unwrap();
    assert_eq!(clipped.clipping_scale, f32::from_bits(1.0f32.to_bits() - 1));
    assert!(f64::from(clipped.clipping_scale) <= just_below_one);
}
