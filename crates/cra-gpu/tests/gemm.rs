#![cfg(unix)]

use cra_gpu::{Device, Gemm, Matrix};

fn matrix(rows: usize, cols: usize, batch: usize, transpose: bool) -> Matrix {
    Matrix {
        rows,
        cols,
        batch,
        transpose,
    }
}

fn close(actual: &[f32], expected: &[f64]) {
    assert_eq!(actual.len(), expected.len());
    for (i, (&got, &want)) in actual.iter().zip(expected).enumerate() {
        let error = (f64::from(got) - want).abs();
        assert!(
            got.is_finite() && error <= 2e-5 + 1e-4 * want.abs(),
            "[{i}] got {got} want {want} error {error}"
        );
    }
}

#[test]
#[ignore = "requires an authorized idle SM80 Linux device with CUDA driver and cuBLAS"]
fn fp32_gemm_forward_vjp_and_batched_reuse_on_sm80() {
    let ordinal = std::env::var("CRA_GPU_DEVICE")
        .map(|s| s.parse().unwrap())
        .unwrap_or(0);
    let device = Device::open_with_budget(ordinal, 1024 * 1024).unwrap();
    assert_eq!(device.compute_capability(), (8, 0));
    let stream = device.stream().unwrap();
    assert!(device.stream().is_err());
    let initial = device.memory_info().unwrap();
    let mut gemm = Gemm::new(&stream).unwrap();
    let xs = [
        0.25, -0.5, 0.75, 1.5, 0.125, -0.25, 0.3, 0.2, -0.9, 0.4, 1.6, 0.8,
    ];
    let ws = [0.03, 0.12, 0.17, -1.2, 3.4, 1.6, 2.1, -3.1, 0.7];
    let gs = [
        0.7, -0.6, 0.8, 0.4, 0.6, 0.3, 0.2, -0.5, 0.4, 1.1, 0.3, -0.9,
    ];
    let x = device.upload(&xs).unwrap();
    let w = device.upload(&ws).unwrap();
    let g = device.upload(&gs).unwrap();
    let mut y = device.allocate::<f32>(12).unwrap();
    let mut dx = device.allocate::<f32>(12).unwrap();
    let mut dw = device.allocate::<f32>(9).unwrap();
    assert!(y.download(&mut [0.0; 12]).is_err());
    assert!(
        gemm.multiply(
            (&x, matrix(2, 3, 2, false)),
            (&w, matrix(3, 3, 1, true)),
            (&mut y, matrix(2, 3, 2, false)),
            1.0,
            1.0
        )
        .is_err()
    );
    let start = stream.record().unwrap();
    gemm.multiply(
        (&x, matrix(2, 3, 2, false)),
        (&w, matrix(3, 3, 1, true)),
        (&mut y, matrix(2, 3, 2, false)),
        1.0,
        0.0,
    )
    .unwrap();
    gemm.multiply(
        (&g, matrix(4, 3, 1, false)),
        (&w, matrix(3, 3, 1, false)),
        (&mut dx, matrix(4, 3, 1, false)),
        1.0,
        0.0,
    )
    .unwrap();
    gemm.multiply(
        (&g, matrix(4, 3, 1, true)),
        (&x, matrix(4, 3, 1, false)),
        (&mut dw, matrix(3, 3, 1, false)),
        1.0,
        0.0,
    )
    .unwrap();
    let end = stream.record().unwrap();
    let elapsed = start.elapsed_ms(&end).unwrap();
    let mut host_y = [0.0; 12];
    let mut host_dx = [0.0; 12];
    let mut host_dw = [0.0; 9];
    y.download(&mut host_y).unwrap();
    dx.download(&mut host_dx).unwrap();
    dw.download(&mut host_dw).unwrap();
    let mut want_y = [0.0; 12];
    let mut want_dx = [0.0; 12];
    let mut want_dw = [0.0; 9];
    for r in 0..4 {
        for o in 0..3 {
            for d in 0..3 {
                let x = f64::from(xs[3 * r + d]);
                let w = f64::from(ws[3 * o + d]);
                let g = f64::from(gs[3 * r + o]);
                want_y[3 * r + o] += x * w;
                want_dx[3 * r + d] += g * w;
                want_dw[3 * o + d] += g * x;
            }
        }
    }
    close(&host_y, &want_y);
    close(&host_dx, &want_dx);
    close(&host_dw, &want_dw);
    let batched_ws = [ws, ws.map(|w| -2.0 * w)].concat();
    let batched_w = device.upload(&batched_ws).unwrap();
    let live = device.explicit_bytes();
    for _ in 0..8 {
        gemm.multiply(
            (&x, matrix(2, 3, 2, false)),
            (&batched_w, matrix(3, 3, 2, true)),
            (&mut y, matrix(2, 3, 2, false)),
            1.0,
            0.0,
        )
        .unwrap();
    }
    stream.synchronize().unwrap();
    y.download(&mut host_y).unwrap();
    close(
        &host_y,
        &std::array::from_fn::<_, 12, _>(|i| want_y[i] * if i < 6 { 1.0 } else { -2.0 }),
    );
    assert_eq!(device.explicit_bytes(), live);
    assert_eq!(device.peak_explicit_bytes(), live);
    assert!(device.allocate::<f32>(1024 * 1024).is_err());
    assert_eq!(device.explicit_bytes(), live);
    drop((y, dx, dw, x, w, g, batched_w));
    assert_eq!(device.explicit_bytes(), 0);
    drop((end, start, gemm));
    stream.synchronize().unwrap();
    let after = device.memory_info().unwrap();
    eprintln!(
        "SM80 GEMM/VJP correctness: event_elapsed_ms={elapsed}, explicit_peak={live}, device_free_before={} after={}",
        initial.0, after.0
    );
}

#[cfg(feature = "cleanup-pending-fence")]
#[test]
#[ignore = "requires an authorized idle SM80 Linux device with CUDA driver and cuBLAS"]
fn event_sync_does_not_release_inputs_used_by_later_gemm() {
    let ordinal = std::env::var("CRA_GPU_DEVICE")
        .map(|s| s.parse().unwrap())
        .unwrap_or(0);
    let device = Device::open_with_budget(ordinal, 4096).unwrap();
    assert_eq!(device.compute_capability(), (8, 0));
    let stream = device.stream().unwrap();
    let mut gemm = Gemm::new(&stream).unwrap();
    let a = device.upload(&[1.0_f32, 2.0, 3.0, 4.0]).unwrap();
    let b = device.upload(&[5.0_f32, 6.0, 7.0, 8.0]).unwrap();
    let mut c = device.allocate::<f32>(4).unwrap();
    let shape = matrix(2, 2, 1, false);

    gemm.multiply((&a, shape), (&b, shape), (&mut c, shape), 1.0, 0.0)
        .unwrap();
    let before_later_gemm = stream.record().unwrap();
    gemm.multiply((&a, shape), (&b, shape), (&mut c, shape), 1.0, 0.0)
        .unwrap();

    // This waits only through the marker above. The second GEMM can still be
    // using `a` and `b`, so releasing either buffer must retain a cleanup fence.
    before_later_gemm.synchronize().unwrap();
    drop((a, b));

    stream.synchronize().unwrap();
    let mut actual = [0.0_f32; 4];
    c.download(&mut actual).unwrap();
    close(&actual, &[19.0, 22.0, 43.0, 50.0]);

    drop((c, before_later_gemm, gemm, stream));
    assert_eq!(device.explicit_bytes(), 0);
}
