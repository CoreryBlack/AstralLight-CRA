#![cfg(unix)]

use cra_gpu::{
    CraSlots, Device, DeviceBuffer, Gemm, ProjectedWriteInput, ProjectedWriteScratch,
    ProjectedWriteShape, ProjectedWriteWeights, WriteOutput,
};
use std::ffi::CString;

fn values(n: usize, scale: f64, salt: usize) -> Vec<f64> {
    (0..n)
        .map(|i| (((i * 17 + salt * 29) as f64) * 0.031).sin() * scale)
        .collect()
}

fn write_reference(
    token: &[f64],
    state: &[f64],
    read: &[f64],
    gate: &[f64],
    bias: &[f64],
    delta: &[f64],
) -> Vec<f64> {
    let features = [token, state, read].concat();
    let dot = |a: &[f64], b: &[f64]| a.iter().zip(b).map(|(x, y)| x * y).sum::<f64>();
    gate.chunks_exact(features.len())
        .zip(delta.chunks_exact(read.len()))
        .zip(state.iter().zip(bias))
        .map(|((w, u), (s, b))| s + dot(u, read) / (1.0 + (-dot(w, &features) - b).exp()))
        .collect()
}

#[test]
#[ignore = "requires approved SM80 and trusted cra_slots PTX"]
fn projected_write_two_device_rounds() {
    let d = Device::open_with_budget(0, 8 * 1024 * 1024).unwrap();
    assert_eq!(d.compute_capability(), (8, 0));
    let stream = d.stream().unwrap();
    let mut gemm = Gemm::new(&stream).unwrap();
    let ptx = CString::new(std::fs::read(std::env::var_os("CRA_GPU_SLOT_PTX").unwrap()).unwrap())
        .unwrap();
    // SAFETY: only the hash-checked PTX built by the device runner is used.
    let slots = unsafe { CraSlots::load(&d, &ptx) }.unwrap();
    let up = |x: &[f64]| {
        d.upload(&x.iter().map(|&v| v as f32).collect::<Vec<_>>())
            .unwrap()
    };
    let down = |x: &DeviceBuffer<f32>| {
        let mut y = vec![0.0; x.len()];
        x.download(&mut y).unwrap();
        y
    };
    for (dt, dh, dv) in [(7, 3, 5), (512, 64, 64)] {
        let n = 4;
        let feature = dt + dh + dv;
        let shape = ProjectedWriteShape {
            rows: n,
            token: dt,
            state: dh,
            value: dv,
        };
        let mut token = values(n * dt, 0.5, 1);
        let mut state = values(n * dh, 0.2, 2);
        let mut first_read = values(n * dv, 0.9, 3);
        let mut second_read = values(n * dv, 0.75, 4);
        for (x, w) in [
            (&mut token, dt),
            (&mut state, dh),
            (&mut first_read, dv),
            (&mut second_read, dv),
        ] {
            x[2 * w..].fill(f64::NAN);
        }
        let gate = values(dh * feature, 0.19, 5);
        let bias = values(dh, 0.4, 6);
        let delta = values(dh * dv, 0.14, 7);
        let (x, h0, read1, read2) = (up(&token), up(&state), up(&first_read), up(&second_read));
        let (g, b, u) = (up(&gate), up(&bias), up(&delta));
        let segments = d.upload(&[8_i32, 9, -1, 9]).unwrap();
        let upstream = d.upload(&[0_i32, 0, 29, 17]).unwrap();
        let mut scratch = ProjectedWriteScratch::allocate(&d, shape).unwrap();
        let mut first = WriteOutput::allocate(&d, n, dh).unwrap();
        let mut second = WriteOutput::allocate(&d, n, dh).unwrap();
        let weights = || ProjectedWriteWeights {
            gate: &g,
            bias: &b,
            delta: &u,
        };
        slots
            .write_projected(
                &stream,
                &mut gemm,
                shape,
                ProjectedWriteInput {
                    token: &x,
                    state: &h0,
                    read: &read1,
                    segments: &segments,
                    status: &upstream,
                },
                weights(),
                &mut scratch,
                &mut first,
            )
            .unwrap();
        slots
            .write_projected(
                &stream,
                &mut gemm,
                shape,
                ProjectedWriteInput {
                    token: &x,
                    state: &first.next,
                    read: &read2,
                    segments: &segments,
                    status: &first.status,
                },
                weights(),
                &mut scratch,
                &mut second,
            )
            .unwrap();
        stream.synchronize().unwrap();

        let mut max_error = 0.0_f64;
        for (out, read) in [(&first, first_read), (&second, second_read)] {
            let actual = down(&out.next);
            let mut status = vec![0; n];
            out.status.download(&mut status).unwrap();
            assert_eq!(status, [0, 0, 0, 17]);
            for row in 0..2 {
                let range = row * dh..(row + 1) * dh;
                let expected = write_reference(
                    &token[row * dt..(row + 1) * dt],
                    &state[range.clone()],
                    &read[row * dv..(row + 1) * dv],
                    &gate,
                    &bias,
                    &delta,
                );
                for (&a, &e) in actual[range.clone()].iter().zip(&expected) {
                    let error = (f64::from(a) - e).abs();
                    assert!(
                        a.is_finite() && error <= 2e-5 + 1e-4 * e.abs(),
                        "row={row}, {a} vs {e}"
                    );
                    max_error = max_error.max(error);
                }
                state[range].copy_from_slice(&expected);
            }
            assert!(actual[2 * dh..3 * dh].iter().all(|v| v.to_bits() == 0));
            assert!(actual[3 * dh..].iter().all(|v| v.is_nan()));
        }
        eprintln!("SM80 projected write {dt}/{dh}/{dv}: two rounds, max abs error={max_error:e}");
    }
}
